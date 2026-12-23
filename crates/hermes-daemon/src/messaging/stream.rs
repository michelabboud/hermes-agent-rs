//! Live reply preview and typing pump for chat turns.
//!
//! A turn streams assistant text while it runs. [`Preview`] is the
//! [`TurnObserver`] that watches it: it keeps the cumulative text of the
//! current segment, removes everything that must never reach a chat,
//! and publishes the safe text on a bounded `watch` channel. A model
//! callback never waits on I/O: the channel holds one value, so a slow
//! pump only ever sees the newest text.
//!
//! [`Pump::run`] is the other half. One future, joined with the turn by
//! its caller (no spawned task is left behind), does three jobs:
//!
//! 1. **Typing.** The indicator is sent at once and then every two
//!    seconds, each call bounded by 1.5 s, until the adapter reports the
//!    verb unsupported. It stops the moment the pump finishes.
//! 2. **Preview.** When streaming is configured and the adapter can edit,
//!    the first safe frame is sent with a cursor and later frames edit
//!    that message in place, spaced by the edit interval or by a burst of
//!    new text. A flood refusal pushes the next frame back and three in a
//!    row end previewing; a definite edit rejection ends it too.
//! 3. **Final.** The final text is authoritative and the preview never
//!    wins over it: the first chunk replaces the preview (no cursor), the
//!    other chunks follow in order, and a rejected edit falls back to one
//!    complete send. An edit whose outcome is unknown is surfaced and
//!    never resent.
//!
//! A reply that only the sender may see
//! ([`private_reply`](PlatformAdapter::private_reply)) has no typing and no
//! preview: the chat would see both. Its final is all that is sent.
//!
//! [`Preview`] also notes which files the media generators of the turn say
//! they made ([`Artifacts`]), so that the final reply can attach them.
//!
//! What is kept out of the preview: reasoning, tool arguments and tool
//! results are never shown; `MEDIA:` lines, `[[audio_as_voice]]` and
//! `[[as_document]]` tags, and `NO_REPLY` are cut, and a half-typed
//! marker at the end of the text is held back until it resolves.
//!
//! Every provider call goes through [`Outbox`], so each one is a durable
//! obligation: `{id}:preview:{n}` for the first frame, `{id}:edit:{n}`
//! for edits, and `{id}:final:{i}` for the chunks the final adds. The
//! index `n` only grows, and a failed obligation is never reused.

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_agent::{CancellationToken, TurnObserver};
use hermes_gateway::messaging::chunks;
use hermes_gateway::{AdapterCapabilities, AdapterError, Event, Limits, PlatformAdapter, Route};
use tokio::sync::{oneshot, watch};

use crate::chat_access::ReplyMode;
use crate::delivery::{Outbox, Part};
use crate::messaging::busy::SteerReceipts;

/// Marker line that attaches a file to a reply.
const MEDIA_TAG: &str = "MEDIA:";
/// Tag that sends attached audio as a voice message.
const VOICE_TAG: &str = "[[audio_as_voice]]";
/// Tag that sends an attachment as a document.
const DOCUMENT_TAG: &str = "[[as_document]]";
/// The result of a pump whose turn was interrupted or stopped.
const CANCELLED: &str = "the turn was cancelled";
/// Reply that means "say nothing".
const SILENCE_TOKEN: &str = "NO_REPLY";
/// Markers that may be half-typed at the end of the text.
const HELD_TOKENS: [&str; 4] = [MEDIA_TAG, VOICE_TAG, DOCUMENT_TAG, SILENCE_TOKEN];

/// Cursor appended to an interim frame.
pub const DEFAULT_CURSOR: &str = " ▉";
/// Time between preview edits.
pub const DEFAULT_EDIT_INTERVAL: Duration = Duration::from_millis(800);
/// New codepoints that make an edit due before the interval ends.
pub const DEFAULT_BUFFER_THRESHOLD: usize = 24;
/// Time between typing indicators.
pub const TYPING_INTERVAL: Duration = Duration::from_secs(2);
/// Longest one typing call may take.
pub const TYPING_TIMEOUT: Duration = Duration::from_millis(1500);
/// Flood refusals in a row after which previewing stops.
pub const MAX_FLOOD_STRIKES: u32 = 3;
/// Backoff after a flood refusal that names no wait.
const DEFAULT_FLOOD_BACKOFF: Duration = Duration::from_secs(2);
/// Longest the removal of an abandoned preview may take.
const CLEANUP_TIMEOUT: Duration = Duration::from_secs(10);

/// The media generators: the tool, the field of its result that names the
/// file, and the only directory of the profile that file may be in.
const GENERATORS: [(&str, &str, &str); 2] = [
    ("image_generate", "image", "cache/generated/images"),
    ("video_generate", "video", "cache/generated/videos"),
];

/// What a turn publishes when it ends.
pub enum Finish {
    /// The authoritative final reply.
    Reply(String),
    /// The authoritative final reply with its attachments, as
    /// [`extract`](super::media::extract) returned them. The text may be
    /// blank.
    Attached(String, Vec<Part>),
    /// The turn chose to stay silent.
    Silent,
    /// The turn failed; the text is the fixed public error to send once
    /// the preview is closed. Partial text is never sent in its place.
    Error(String),
}

impl std::fmt::Debug for Finish {
    /// The kind only: the text belongs to the chat, not to a log.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Reply(_) => "Reply",
            Self::Attached(..) => "Attached",
            Self::Silent => "Silent",
            Self::Error(_) => "Error",
        })
    }
}

/// Streaming settings for one pump.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamConfig {
    /// Whether interim previews are wanted at all.
    pub enabled: bool,
    /// Time between preview edits.
    pub edit_interval: Duration,
    /// New codepoints that make an edit due early.
    pub buffer_threshold: usize,
    /// Cursor appended to an interim frame.
    pub cursor: String,
}

impl Default for StreamConfig {
    /// The platform defaults: previews off, 0.8 s, 24 codepoints.
    fn default() -> Self {
        Self {
            enabled: false,
            edit_interval: DEFAULT_EDIT_INTERVAL,
            buffer_threshold: DEFAULT_BUFFER_THRESHOLD,
            cursor: DEFAULT_CURSOR.to_owned(),
        }
    }
}

impl StreamConfig {
    /// The `streaming` section of a profile's `config.yaml`; what it leaves
    /// out keeps its default. `transport: off` switches previews off, and
    /// `auto` and `edit` both edit a message in place. Any other transport,
    /// native drafts included, is an error, as is a value of the wrong kind.
    pub fn of(config: &serde_json::Value) -> Result<Self, String> {
        use serde_json::Value;
        let section = match config.get("streaming") {
            None | Some(Value::Null) => return Ok(Self::default()),
            Some(Value::Object(section)) => section,
            Some(_) => return Err("streaming is not a mapping".to_owned()),
        };
        let set = |key: &str| section.get(key).filter(|value| !value.is_null());
        let mut this = Self {
            enabled: set("enabled").is_some_and(switched_on),
            ..Self::default()
        };
        match set("transport") {
            None => {}
            // A bare `off` is the boolean in YAML.
            Some(Value::Bool(false)) => this.enabled = false,
            Some(Value::String(name)) => match name.trim().to_lowercase().as_str() {
                "auto" | "edit" => {}
                "off" => this.enabled = false,
                "draft" => {
                    return Err("streaming.transport: draft is not supported; use edit".to_owned());
                }
                _ => return Err("streaming.transport must be auto, edit or off".to_owned()),
            },
            Some(_) => return Err("streaming.transport must be auto, edit or off".to_owned()),
        }
        if let Some(value) = set("edit_interval") {
            this.edit_interval = value
                .as_f64()
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
                .ok_or("streaming.edit_interval must be a number of seconds")?;
        }
        if let Some(value) = set("buffer_threshold") {
            this.buffer_threshold = value
                .as_u64()
                .and_then(|count| usize::try_from(count).ok())
                .ok_or("streaming.buffer_threshold must be a whole number")?;
        }
        if let Some(value) = set("cursor") {
            this.cursor = value
                .as_str()
                .ok_or("streaming.cursor must be text")?
                .to_owned();
        }
        Ok(this)
    }
}

/// A switch as `config.yaml` may spell it.
fn switched_on(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Bool(on) => *on,
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        serde_json::Value::String(word) => {
            let word = word.trim().to_lowercase();
            matches!(word.as_str(), "1" | "true" | "yes" | "on")
        }
        _ => false,
    }
}

/// Source of elapsed time and sleeps, injectable so tests need no
/// real waiting.
#[async_trait]
pub trait Clock: Send + Sync + 'static {
    /// Time since the clock started; never goes backwards.
    fn elapsed(&self) -> Duration;
    /// Complete once `duration` has passed on this clock.
    async fn sleep(&self, duration: Duration);
}

/// The real monotonic clock.
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    /// A clock that starts now.
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Clock for SystemClock {
    fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

/// Count `text` in the adapter's units: UTF-16 code units or scalars.
fn units(text: &str, utf16: bool) -> usize {
    if utf16 {
        text.encode_utf16().count()
    } else {
        text.chars().count()
    }
}

/// The longest prefix of `text` that fits `budget` units, never
/// dividing a scalar.
fn fit(text: &str, budget: usize, utf16: bool) -> &str {
    let mut used = 0;
    for (at, ch) in text.char_indices() {
        let width = if utf16 { ch.len_utf16() } else { 1 };
        if used + width > budget {
            return &text[..at];
        }
        used += width;
    }
    text
}

/// Decides when the next preview frame is due.
///
/// Pure: every input, time included, is a parameter, so the rule is
/// tested with injected durations.
#[derive(Debug, Clone)]
struct Cadence {
    interval: Duration,
    threshold: usize,
    /// When the last attempt started; `None` before the first frame.
    last_at: Option<Duration>,
    /// The last frame that reached the chat.
    shown: String,
    /// Flood refusals in a row.
    strikes: u32,
    /// No attempt before this time.
    backoff_until: Option<Duration>,
}

impl Cadence {
    fn new(interval: Duration, threshold: usize) -> Self {
        Self {
            interval,
            threshold,
            last_at: None,
            shown: String::new(),
            strikes: 0,
            backoff_until: None,
        }
    }

    /// Codepoints of `frame` the chat has not seen.
    fn new_chars(&self, frame: &str) -> usize {
        let total = frame.chars().count();
        if frame.starts_with(&self.shown) {
            total - self.shown.chars().count()
        } else {
            total
        }
    }

    /// Whether `frame` should be sent or edited in at `now`.
    ///
    /// The first nonblank frame goes at once. Later frames go when the
    /// interval has passed, or when `threshold` new codepoints have
    /// piled up. The threshold never overrides a flood backoff, and
    /// while a refusal is being waited out only the interval can fire.
    fn due(&self, now: Duration, frame: &str) -> bool {
        if frame.trim().is_empty() || frame == self.shown {
            return false;
        }
        if self.backoff_until.is_some_and(|until| now < until) {
            return false;
        }
        let Some(last) = self.last_at else {
            return true;
        };
        let spaced = now.saturating_sub(last) >= self.interval;
        let burst = self.strikes == 0 && self.new_chars(frame) >= self.threshold;
        spaced || burst
    }

    /// Time until the interval and any backoff have both passed.
    fn wait(&self, now: Duration) -> Duration {
        let spaced = self
            .last_at
            .map_or(Duration::ZERO, |last| last + self.interval);
        let deadline = spaced.max(self.backoff_until.unwrap_or(Duration::ZERO));
        deadline.saturating_sub(now)
    }
}

/// Text of `raw` that may be shown in a chat while the turn runs.
///
/// Cuts complete voice and document tags, `NO_REPLY`, and everything
/// from `MEDIA:` to the end of its line, then holds back a trailing
/// piece that could still grow into one of those markers. It works on
/// the cumulative text, so a marker split across deltas is recognised.
fn safe_text(raw: &str) -> String {
    let mut text = raw.to_owned();
    for token in [VOICE_TAG, DOCUMENT_TAG, SILENCE_TOKEN] {
        // Removing one occurrence can join the halves of another, so
        // repeat until none is left.
        while text.contains(token) {
            text = text.replace(token, "");
        }
    }
    if text.contains(MEDIA_TAG) {
        let mut kept = String::with_capacity(text.len());
        for line in text.split_inclusive('\n') {
            match line.find(MEDIA_TAG) {
                Some(at) => {
                    kept.push_str(&line[..at]);
                    if line.ends_with('\n') {
                        kept.push('\n');
                    }
                }
                None => kept.push_str(line),
            }
        }
        text = kept;
    }
    let held = HELD_TOKENS
        .iter()
        .flat_map(|token| (1..token.len()).rev().map(move |k| &token[..k]))
        .filter(|prefix| text.ends_with(prefix))
        .map(str::len)
        .max()
        .unwrap_or(0);
    text.truncate(text.len() - held);
    text
}

/// Whether a final text says nothing.
pub(super) fn is_silent(text: &str) -> bool {
    let text = text.trim();
    text.is_empty() || text == SILENCE_TOKEN
}

/// The wait a flood refusal asks for, `retry_after=Ns` in its text.
fn flood_wait(detail: &str) -> Option<Duration> {
    let at = detail.find("retry_after=")? + "retry_after=".len();
    let digits: String = detail[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok().map(Duration::from_secs)
}

/// Whether a delivery failure is a flood (rate limit) refusal.
fn is_flood(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    ["flood", "retry_after", "too many requests", "429"]
        .iter()
        .any(|marker| lower.contains(marker))
}

/// How one provider operation ended, as far as anyone can tell.
enum Outcome {
    /// Delivered; the provider receipt.
    Delivered(String),
    /// Definitely not delivered; the reason.
    Rejected(String),
    /// May or may not have reached the provider; never resent.
    Uncertain(String),
}

/// What one preview segment has collected so far.
struct Segment {
    text: String,
    chars: usize,
}

/// A file a media generator of this turn made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Artifact {
    /// The path as the tool named it, which is how the model knows it.
    pub named: String,
    /// The same file by its canonical path.
    pub path: PathBuf,
}

/// The files the media generators of one turn reported.
///
/// Only a successful result of [`GENERATORS`] is looked at, and in it only
/// the field that names the file. Whatever any other tool returns, and
/// whatever else a result says, never becomes an attachment.
#[derive(Clone, Default)]
pub struct Artifacts(Arc<Mutex<Vec<(&'static str, String)>>>);

impl Artifacts {
    /// Note the file that `result` of tool `name` claims. Nothing is opened
    /// here: this runs inside the turn loop.
    fn observe(&self, name: &str, is_error: bool, result: &str) {
        let Some((_, field, directory)) = GENERATORS.iter().find(|(tool, ..)| *tool == name) else {
            return;
        };
        if is_error {
            return;
        }
        let Ok(result) = serde_json::from_str::<serde_json::Value>(result) else {
            return;
        };
        if result.get("success") != Some(&serde_json::Value::Bool(true)) {
            return;
        }
        // A provider may answer with a URL instead; only a file counts.
        let Some(path) = result.get(field).and_then(serde_json::Value::as_str) else {
            return;
        };
        // A quote or a control character could not be written as one tag.
        if !Path::new(path).is_absolute() || path.contains(|c: char| c == '"' || c.is_control()) {
            return;
        }
        let mut claimed = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !claimed.iter().any(|(_, known)| known == path) {
            claimed.push((directory, path.to_owned()));
        }
    }

    /// The reported files that really are regular files of the generator's
    /// own directory under `home`, oldest first. Reads the file system, so
    /// call it off the reactor.
    pub fn verified(&self, home: &Path) -> Vec<Artifact> {
        let Ok(home) = home.canonicalize() else {
            return Vec::new();
        };
        let claimed = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        claimed
            .into_iter()
            .filter_map(|(directory, named)| {
                let path = Path::new(&named).canonicalize().ok()?;
                let ours = path.starts_with(home.join(directory)) && path.is_file();
                ours.then_some(Artifact { named, path })
            })
            .collect()
    }
}

/// Observer that publishes the safe preview text of a running turn.
///
/// Reasoning and tool arguments are never read, and of tool results only
/// what [`Artifacts`] notes, which is never published. The text
/// of the current segment is cumulative; a tool call starts a new
/// segment. Callbacks only append to a string and write one value into
/// a `watch` channel, so a model callback never waits on I/O or on a
/// slow reader. The pump sees the newest text only, which is the
/// coalescing the channel exists for. It also counts the steers the turn
/// saved, for [`Live`](super::busy::Live) to settle.
pub struct Preview {
    segment: Mutex<Segment>,
    tx: watch::Sender<String>,
    cap: usize,
    receipts: SteerReceipts,
    artifacts: Artifacts,
}

impl Preview {
    /// A preview keeping at most `cap` codepoints of one segment (one
    /// message worth), and the receiver the pump reads.
    pub fn new(cap: usize) -> (Self, watch::Receiver<String>) {
        let (tx, rx) = watch::channel(String::new());
        let segment = Mutex::new(Segment {
            text: String::new(),
            chars: 0,
        });
        let preview = Self {
            segment,
            tx,
            cap,
            receipts: SteerReceipts::default(),
            artifacts: Artifacts::default(),
        };
        (preview, rx)
    }

    /// Record saved steers in `receipts`, the counter of the turn this
    /// preview observes ([`Turn::receipts`](super::busy::Turn::receipts)).
    pub fn with_receipts(mut self, receipts: SteerReceipts) -> Self {
        self.receipts = receipts;
        self
    }

    /// The files this turn's media generators report. Keep a clone: the
    /// turn owns the preview.
    pub fn artifacts(&self) -> Artifacts {
        self.artifacts.clone()
    }

    /// Lock the segment; a panic elsewhere never silences a callback.
    fn lock(&self) -> std::sync::MutexGuard<'_, Segment> {
        self.segment
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Publish `safe` when it differs from what the pump last saw. The
    /// write never blocks and succeeds with no reader attached.
    fn publish(&self, safe: String) {
        self.tx.send_if_modified(|current| {
            if *current == safe {
                false
            } else {
                *current = safe;
                true
            }
        });
    }
}

impl TurnObserver for Preview {
    fn on_text_delta(&self, fragment: &str) {
        let mut segment = self.lock();
        let room = self.cap.saturating_sub(segment.chars);
        if room > 0 {
            let take = fit(fragment, room, false);
            segment.text.push_str(take);
            segment.chars += take.chars().count();
        }
        // Published under the lock so two callbacks cannot reorder.
        self.publish(safe_text(&segment.text));
    }

    fn on_reasoning_delta(&self, _fragment: &str) {
        // Reasoning is private to the model; it never reaches a chat.
    }

    fn on_tool_call_start(&self, _name: &str) {
        let mut segment = self.lock();
        segment.text.clear();
        segment.chars = 0;
        self.publish(String::new());
    }

    fn on_tool_call_args(&self, _name: &str, _fragment: &str) {
        // Arguments can carry commands, paths and secrets.
    }

    fn on_tool_result(&self, _name: &str, _is_error: bool, _preview: &str) {
        // Results can carry file contents and credentials.
    }

    fn on_tool_result_full(
        &self,
        name: &str,
        is_error: bool,
        _preview: &str,
        full_result: &str,
        _arguments: &serde_json::Value,
    ) {
        self.artifacts.observe(name, is_error, full_result);
    }

    fn on_steer_saved(&self, count: usize) {
        self.receipts.saved(count);
    }
}

/// Obligation state the mailbox records for a provider refusal.
const STATE_FAILED: &str = "failed";

/// The durable state of `obligation`, `None` when it was never reserved.
async fn obligation_state(outbox: &Outbox, obligation: &str) -> Result<Option<String>, String> {
    let (mailbox, obligation) = (outbox.mailbox.clone(), obligation.to_owned());
    tokio::task::spawn_blocking(move || mailbox.send_state(&obligation))
        .await
        .map_err(|_| "mailbox task failed".to_owned())?
        .map(|row| row.map(|(state, _)| state))
        .map_err(|e| e.to_string())
}

/// Drives typing and the live preview for one turn.
pub struct Pump {
    config: StreamConfig,
    clock: Arc<dyn Clock>,
}

impl Pump {
    /// A pump on the real clock.
    pub fn new(config: StreamConfig) -> Self {
        Self::with_clock(config, Arc::new(SystemClock::new()))
    }

    /// A pump on `clock`, so tests inject time.
    pub fn with_clock(config: StreamConfig, clock: Arc<dyn Clock>) -> Self {
        Self { config, clock }
    }

    /// Run typing, previews and the final delivery of one turn. A private
    /// reply gets its final delivery only.
    ///
    /// `event` is the event as it was stored.
    /// `frames` is the receiver from [`Preview::new`], `cancel` stops
    /// the turn, and `finish` carries the turn's outcome. `id` names
    /// every obligation (see the module docs); a reused `id` never
    /// sends twice. Returns the provider receipts of the final reply,
    /// in order; a silent turn returns none. A cancelled turn, a turn
    /// that ends without publishing an outcome, and an outcome whose
    /// delivery is uncertain are errors, never converted to success.
    ///
    /// One provider call that is already in flight is awaited to its
    /// end before cancellation or the final is acted on, so no
    /// obligation is ever abandoned half done; the adapters bound
    /// every call.
    #[allow(clippy::too_many_arguments)]
    pub async fn run(
        &self,
        event: &Event,
        outbox: &Outbox,
        mode: ReplyMode,
        id: &str,
        frames: watch::Receiver<String>,
        cancel: CancellationToken,
        finish: oneshot::Receiver<Finish>,
    ) -> Result<Vec<String>, String> {
        let platform = event.msg.platform.as_str();
        let adapter = outbox
            .registry
            .shared(platform)
            .ok_or_else(|| format!("no adapter registered for platform '{platform}'"))?;
        let outbox = outbox.answering(event)?;
        // Typing is for the whole chat to see.
        let quiet = AtomicBool::new(outbox.is_private());
        let mut run = Run::new(
            self,
            event,
            &outbox,
            mode,
            id,
            adapter.clone(),
            cancel.clone(),
        );
        // One future: typing is dropped the moment the turn's work ends.
        tokio::select! {
            biased;
            result = run.drive(frames, cancel, finish, &quiet) => result,
            never = self.keep_typing(&adapter, &event.route, &quiet) => match never {},
        }
    }

    /// Send the typing indicator now and every [`TYPING_INTERVAL`],
    /// each call bounded by [`TYPING_TIMEOUT`]; never returns.
    ///
    /// A definite "unsupported" answer ends it for good. Any other
    /// failure or a timeout only skips that tick: the indicator is a
    /// courtesy, and the next tick tries again on schedule.
    async fn keep_typing(
        &self,
        adapter: &Arc<dyn PlatformAdapter>,
        route: &Route,
        quiet: &AtomicBool,
    ) -> Infallible {
        if !adapter.capabilities().typing {
            return std::future::pending().await;
        }
        loop {
            if quiet.load(Ordering::SeqCst) {
                return std::future::pending().await;
            }
            let started = self.clock.elapsed();
            tokio::select! {
                result = adapter.typing_in(route) => {
                    if let Err(AdapterError::Unsupported { .. }) = result {
                        return std::future::pending().await;
                    }
                }
                () = self.clock.sleep(TYPING_TIMEOUT) => {}
            }
            let spent = self.clock.elapsed().saturating_sub(started);
            self.clock
                .sleep(TYPING_INTERVAL.saturating_sub(spent))
                .await;
        }
    }
}

/// The state of one [`Pump::run`].
struct Run<'a> {
    pump: &'a Pump,
    event: &'a Event,
    outbox: &'a Outbox,
    mode: ReplyMode,
    id: &'a str,
    adapter: Arc<dyn PlatformAdapter>,
    /// Fires when the turn is stopped, also while its final is being sent.
    cancel: CancellationToken,
    caps: AdapterCapabilities,
    limits: Limits,
    cadence: Cadence,
    /// Provider id of the preview message, once it exists.
    message: Option<String>,
    /// Whether interim frames may still be sent.
    previewing: bool,
    /// An edit was definitely refused: none will be tried again.
    edit_dead: bool,
    /// Next obligation index; only grows.
    next_index: u32,
}

impl<'a> Run<'a> {
    fn new(
        pump: &'a Pump,
        event: &'a Event,
        outbox: &'a Outbox,
        mode: ReplyMode,
        id: &'a str,
        adapter: Arc<dyn PlatformAdapter>,
        cancel: CancellationToken,
    ) -> Self {
        let caps = adapter.capabilities();
        let limits = adapter.limits();
        let cursor_units = units(&pump.config.cursor, limits.utf16);
        let previewing = pump.config.enabled
            && !outbox.is_private()
            && caps.edit_message
            && caps.text_send
            && limits.text > cursor_units;
        Self {
            pump,
            event,
            outbox,
            mode,
            id,
            adapter,
            cancel,
            caps,
            limits,
            cadence: Cadence::new(pump.config.edit_interval, pump.config.buffer_threshold),
            message: None,
            previewing,
            edit_dead: false,
            next_index: 0,
        }
    }

    /// The frame for `safe` text: trimmed and short enough that the
    /// cursor still fits the adapter's limit.
    fn frame_of(&self, safe: &str) -> String {
        let budget = self
            .limits
            .text
            .saturating_sub(units(&self.pump.config.cursor, self.limits.utf16));
        fit(safe.trim(), budget, self.limits.utf16)
            .trim_end()
            .to_owned()
    }

    fn take_index(&mut self) -> u32 {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    /// The message a part quotes: the first, all, or none (as
    /// [`Outbox::reply`] does).
    fn anchor_for(&self, index: usize) -> Option<String> {
        let quoted = self
            .event
            .msg
            .message_id
            .as_deref()
            .filter(|m| !m.is_empty());
        match self.mode {
            ReplyMode::First if index == 0 => quoted,
            ReplyMode::All => quoted,
            ReplyMode::First | ReplyMode::Off => None,
        }
        .map(str::to_owned)
    }

    /// Wait for the turn to end, flushing preview frames meanwhile.
    async fn drive(
        &mut self,
        mut frames: watch::Receiver<String>,
        cancel: CancellationToken,
        mut finish: oneshot::Receiver<Finish>,
        quiet: &AtomicBool,
    ) -> Result<Vec<String>, String> {
        let clock = self.pump.clock.clone();
        let mut frame = self.frame_of(&frames.borrow_and_update());
        let mut open = true;
        loop {
            // The turn's end outranks any pending frame, so a burst of
            // replayed deltas ahead of the final never becomes a preview.
            if cancel.is_cancelled() {
                return self.cancelled(quiet).await;
            }
            match finish.try_recv() {
                Ok(done) => return self.finished(done, quiet).await,
                Err(oneshot::error::TryRecvError::Closed) => return self.abandoned(quiet).await,
                Err(oneshot::error::TryRecvError::Empty) => {}
            }

            let mut wait = None;
            if open && self.previewing {
                let now = clock.elapsed();
                if self.cadence.due(now, &frame) {
                    self.flush(&frame, now).await;
                    continue;
                }
                if !frame.is_empty() && frame != self.cadence.shown {
                    wait = Some(self.cadence.wait(now));
                }
            }

            tokio::select! {
                biased;
                () = cancel.cancelled() => return self.cancelled(quiet).await,
                done = &mut finish => {
                    return match done {
                        Ok(done) => self.finished(done, quiet).await,
                        Err(_) => self.abandoned(quiet).await,
                    };
                }
                changed = frames.changed(), if open => match changed {
                    Ok(()) => frame = self.frame_of(&frames.borrow_and_update()),
                    Err(_) => {
                        // The turn dropped its observer: no more text is
                        // coming, so stop typing and previewing.
                        open = false;
                        quiet.store(true, Ordering::SeqCst);
                    }
                },
                () = clock.sleep(wait.unwrap_or_default()), if wait.is_some() => {}
            }
        }
    }

    /// Send the first frame, or edit it in, and record what happened.
    async fn flush(&mut self, frame: &str, now: Duration) {
        let text = format!("{frame}{}", self.pump.config.cursor);
        self.cadence.last_at = Some(now);
        let index = self.take_index();
        let first = self.message.is_none();
        let outcome = match self.message.clone() {
            None => {
                let obligation = format!("{}:preview:{index}", self.id);
                self.attempt(&obligation, self.anchor_for(0), Part::Text(text))
                    .await
            }
            Some(message) => {
                let obligation = format!("{}:edit:{index}", self.id);
                self.attempt(&obligation, None, Part::Edit(message, text))
                    .await
            }
        };
        match outcome {
            Outcome::Delivered(receipt) => {
                if first {
                    self.message = Some(receipt);
                }
                self.cadence.shown = frame.to_owned();
                self.cadence.strikes = 0;
                self.cadence.backoff_until = None;
            }
            Outcome::Rejected(detail) if is_flood(&detail) => {
                self.cadence.strikes += 1;
                let backoff = flood_wait(&detail).unwrap_or(DEFAULT_FLOOD_BACKOFF);
                self.cadence.backoff_until = Some(now + backoff);
                if self.cadence.strikes >= MAX_FLOOD_STRIKES {
                    self.previewing = false;
                }
            }
            Outcome::Rejected(_) => {
                // Edits (or the first send) are refused for good.
                self.previewing = false;
                self.edit_dead = !first;
            }
            Outcome::Uncertain(_) => {
                // The frame may or may not be there; stop poking at it.
                // The final settles what the chat shows.
                self.previewing = false;
            }
        }
    }

    /// One provider operation through the outbox, classified by what
    /// the durable obligation says rather than by error text.
    async fn attempt(&self, obligation: &str, anchor: Option<String>, part: Part) -> Outcome {
        let platform = self.event.msg.platform.as_str();
        let sent = self
            .outbox
            .send(platform, &self.event.route, obligation, anchor, part)
            .await;
        match sent {
            Ok(receipt) => Outcome::Delivered(receipt),
            Err(detail) => match obligation_state(self.outbox, obligation).await {
                // Refused before reservation, or settled as refused.
                Ok(None) => Outcome::Rejected(detail),
                Ok(Some(state)) if state == STATE_FAILED => Outcome::Rejected(detail),
                Ok(Some(_)) => Outcome::Uncertain(detail),
                Err(read) => Outcome::Uncertain(format!("{detail}; state unreadable: {read}")),
            },
        }
    }

    /// The turn ended with `done`.
    async fn finished(&mut self, done: Finish, quiet: &AtomicBool) -> Result<Vec<String>, String> {
        quiet.store(true, Ordering::SeqCst);
        match done {
            Finish::Reply(text) => self.deliver(&text).await,
            Finish::Attached(text, files) => self.deliver_attached(&text, files).await,
            Finish::Silent => {
                self.remove_preview().await;
                Ok(Vec::new())
            }
            Finish::Error(public) => {
                // Close the preview first; when it cannot be removed the
                // error text replaces it, so partial text never stays.
                self.remove_preview().await;
                self.deliver(&public).await
            }
        }
    }

    async fn cancelled(&mut self, quiet: &AtomicBool) -> Result<Vec<String>, String> {
        quiet.store(true, Ordering::SeqCst);
        self.remove_preview().await;
        Err(CANCELLED.to_owned())
    }

    async fn abandoned(&mut self, quiet: &AtomicBool) -> Result<Vec<String>, String> {
        quiet.store(true, Ordering::SeqCst);
        self.remove_preview().await;
        Err("the turn ended without a final reply".to_owned())
    }

    /// Refuse to go on once the turn was stopped: what was sent stays, and
    /// nothing more of it goes out.
    fn still_wanted(&self) -> Result<(), String> {
        if self.cancel.is_cancelled() {
            return Err(CANCELLED.to_owned());
        }
        Ok(())
    }

    /// Deliver `text` and `files` as the authoritative reply: the text
    /// replaces the preview when there is one and is the first file's
    /// caption otherwise.
    async fn deliver_attached(
        &mut self,
        text: &str,
        files: Vec<Part>,
    ) -> Result<Vec<String>, String> {
        let editable = self.message.is_some() && !self.edit_dead && self.caps.media_send;
        if !editable || is_silent(text) {
            let receipts = self
                .outbox
                .reply_with_media(self.event, self.id, self.mode, text, files)
                .await?;
            self.remove_preview().await;
            return Ok(receipts);
        }
        let mut receipts = self.deliver(text).await?;
        self.still_wanted()?;
        // The text already quoted the message where only the first part may.
        let mode = match self.mode {
            ReplyMode::All => ReplyMode::All,
            ReplyMode::First | ReplyMode::Off => ReplyMode::Off,
        };
        receipts.extend(
            self.outbox
                .reply_with_media(self.event, self.id, mode, "", files)
                .await?,
        );
        Ok(receipts)
    }

    /// Deliver `text` as the authoritative reply.
    async fn deliver(&mut self, text: &str) -> Result<Vec<String>, String> {
        if is_silent(text) {
            self.remove_preview().await;
            return Ok(Vec::new());
        }
        let message = self.message.clone().filter(|_| !self.edit_dead);
        let Some(message) = message else {
            // No preview to reuse: one complete reply.
            let receipts = self.reply(text).await?;
            self.remove_preview().await;
            return Ok(receipts);
        };

        let parts = chunks(text, self.limits.text, self.limits.utf16);
        let over_cap = self.limits.max_parts.is_some_and(|max| parts.len() > max);
        if parts.is_empty() || (over_cap && self.caps.media_send) {
            // Unsplittable, or a file upload: the preview cannot carry it.
            let receipts = self.reply(text).await?;
            self.remove_preview().await;
            return Ok(receipts);
        }

        let index = self.take_index();
        let obligation = format!("{}:edit:{index}", self.id);
        let first = Part::Edit(message, parts[0].clone());
        match self.attempt(&obligation, None, first).await {
            Outcome::Delivered(receipt) => {
                // The preview is now the first part of the reply.
                self.message = None;
                let platform = self.event.msg.platform.as_str();
                let mut receipts = vec![receipt];
                for (index, part) in parts.into_iter().enumerate().skip(1) {
                    self.still_wanted()?;
                    let obligation = format!("{}:final:{index}", self.id);
                    let anchor = self.anchor_for(index);
                    let sent = self
                        .outbox
                        .send(
                            platform,
                            &self.event.route,
                            &obligation,
                            anchor,
                            Part::Text(part),
                        )
                        .await?;
                    receipts.push(sent);
                }
                Ok(receipts)
            }
            Outcome::Rejected(_) => {
                // Definitely not edited: the complete reply goes once.
                self.edit_dead = true;
                let receipts = self.reply(text).await?;
                self.remove_preview().await;
                Ok(receipts)
            }
            Outcome::Uncertain(detail) => Err(format!(
                "the final edit has an uncertain outcome and was not resent: {detail}"
            )),
        }
    }

    /// The whole reply as new messages.
    async fn reply(&self, text: &str) -> Result<Vec<String>, String> {
        self.outbox
            .reply(self.event, self.id, self.mode, text)
            .await
    }

    /// Delete the preview message when the adapter can. Returns whether
    /// nothing is left behind. A failed delete is reported on stderr:
    /// it never changes what the turn delivered.
    async fn remove_preview(&mut self) -> bool {
        let Some(message) = self.message.clone() else {
            return true;
        };
        if !self.caps.delete_message {
            return false;
        }
        let chat = self.event.route.chat.clone();
        let outcome = tokio::select! {
            result = self.adapter.delete_message(&chat, &message) => Some(result),
            () = self.pump.clock.sleep(CLEANUP_TIMEOUT) => None,
        };
        match outcome {
            Some(Ok(())) => {
                self.message = None;
                true
            }
            Some(Err(error)) => {
                eprintln!("hermes-daemon stream: could not remove the abandoned preview: {error}");
                false
            }
            None => {
                eprintln!("hermes-daemon stream: removing the abandoned preview timed out");
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use hermes_gateway::{
        AdapterRegistry, InboundMessage, Kind, MediaMessage, MediaSource, OutboundMessage,
        ReceiptId,
    };
    use hermes_store::messaging::Mailbox;
    use serde_json::json;

    use super::*;

    const PLATFORM: &str = "telegram";
    const SECOND: Duration = Duration::from_secs(1);

    /// A clock that moves only when a test advances it.
    struct ManualClock {
        now: Mutex<Duration>,
        wake: tokio::sync::Notify,
        sleepers: Mutex<Vec<Duration>>,
    }

    /// Removes a sleeper's deadline when its future completes or drops.
    struct SleepGuard<'a> {
        clock: &'a ManualClock,
        deadline: Duration,
    }

    impl Drop for SleepGuard<'_> {
        fn drop(&mut self) {
            let mut sleepers = self.clock.sleepers.lock().unwrap();
            if let Some(at) = sleepers.iter().position(|d| *d == self.deadline) {
                sleepers.remove(at);
            }
        }
    }

    impl ManualClock {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                now: Mutex::new(Duration::ZERO),
                wake: tokio::sync::Notify::new(),
                sleepers: Mutex::new(Vec::new()),
            })
        }

        fn advance(&self, by: Duration) {
            *self.now.lock().unwrap() += by;
            self.wake.notify_waiters();
        }

        fn has_sleeper(&self, deadline: Duration) -> bool {
            self.sleepers.lock().unwrap().contains(&deadline)
        }
    }

    #[async_trait]
    impl Clock for ManualClock {
        fn elapsed(&self) -> Duration {
            *self.now.lock().unwrap()
        }

        async fn sleep(&self, duration: Duration) {
            let deadline = self.elapsed() + duration;
            self.sleepers.lock().unwrap().push(deadline);
            let _guard = SleepGuard {
                clock: self,
                deadline,
            };
            loop {
                let woken = self.wake.notified();
                tokio::pin!(woken);
                woken.as_mut().enable();
                if self.elapsed() >= deadline {
                    return;
                }
                woken.await;
            }
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum EditMode {
        Ok,
        Reject,
        Flood,
        Uncertain,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum TypingMode {
        Ok,
        Unsupported,
        Hang,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct Call {
        verb: &'static str,
        text: String,
        target: Option<String>,
        reply_to: Option<String>,
    }

    /// An adapter that records every call and answers from a script.
    struct Recorder {
        caps: AdapterCapabilities,
        limits: Limits,
        edit: Mutex<EditMode>,
        typing: Mutex<TypingMode>,
        log: Mutex<Vec<Call>>,
        sends: AtomicUsize,
        /// Whether answers are for the sender only.
        private: AtomicBool,
    }

    impl Recorder {
        fn push(
            &self,
            verb: &'static str,
            text: &str,
            target: Option<&str>,
            reply_to: Option<&str>,
        ) {
            self.log.lock().unwrap().push(Call {
                verb,
                text: text.to_owned(),
                target: target.map(str::to_owned),
                reply_to: reply_to.map(str::to_owned),
            });
        }

        fn of(&self, verb: &str) -> Vec<Call> {
            self.log
                .lock()
                .unwrap()
                .iter()
                .filter(|c| c.verb == verb)
                .cloned()
                .collect()
        }

        fn all(&self) -> Vec<Call> {
            self.log.lock().unwrap().clone()
        }

        fn count(&self, verb: &str) -> usize {
            self.of(verb).len()
        }

        fn set_edit(&self, mode: EditMode) {
            *self.edit.lock().unwrap() = mode;
        }
    }

    #[async_trait]
    impl PlatformAdapter for Recorder {
        fn platform(&self) -> &str {
            PLATFORM
        }

        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported(PLATFORM, "send"))
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        fn capabilities(&self) -> AdapterCapabilities {
            self.caps
        }

        fn limits(&self) -> Limits {
            self.limits.clone()
        }

        fn private_reply(&self, _event: &Event) -> bool {
            self.private.load(Ordering::SeqCst)
        }

        async fn send_for(
            &self,
            event: &Event,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            if !self.private_reply(event) {
                return self.send_to(&event.route, msg).await;
            }
            self.push("send_for", &msg.text, Some(&event.msg.user_id), None);
            let n = self.sends.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(format!("m{n}"))
        }

        async fn send_to(
            &self,
            _route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.push("send", &msg.text, None, msg.reply_to.as_deref());
            let n = self.sends.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(format!("m{n}"))
        }

        async fn edit_message(
            &self,
            _chat_id: &str,
            message_id: &str,
            content: &str,
        ) -> Result<ReceiptId, AdapterError> {
            self.push("edit", content, Some(message_id), None);
            let platform_error = |message: &str| AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: message.to_owned(),
            };
            let mode = *self.edit.lock().unwrap();
            match mode {
                EditMode::Ok => Ok(message_id.to_owned()),
                EditMode::Reject => Err(platform_error(
                    "HTTP 400: Bad Request: message can't be edited",
                )),
                EditMode::Flood => Err(platform_error(
                    "flood control: retry_after=3s exceeds remaining budget (0s of 60s used)",
                )),
                EditMode::Uncertain => Err(platform_error("request timed out")),
            }
        }

        async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
            let caption = msg.caption.as_deref().unwrap_or_default();
            self.push("media", caption, None, msg.reply_to.as_deref());
            let n = self.sends.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(format!("m{n}"))
        }

        async fn delete_message(
            &self,
            _chat_id: &str,
            message_id: &str,
        ) -> Result<(), AdapterError> {
            self.push("delete", "", Some(message_id), None);
            Ok(())
        }

        async fn typing_in(&self, _route: &Route) -> Result<(), AdapterError> {
            self.push("typing", "", None, None);
            let mode = *self.typing.lock().unwrap();
            match mode {
                TypingMode::Ok => Ok(()),
                TypingMode::Unsupported => Err(AdapterError::unsupported(PLATFORM, "send_typing")),
                TypingMode::Hang => std::future::pending().await,
            }
        }
    }

    struct Rig {
        outbox: Outbox,
        stub: Arc<Recorder>,
        clock: Arc<ManualClock>,
        _home: tempfile::TempDir,
    }

    fn full_caps() -> AdapterCapabilities {
        AdapterCapabilities {
            edit_message: true,
            delete_message: true,
            typing: true,
            ..AdapterCapabilities::text_only()
        }
    }

    fn telegram_limits() -> Limits {
        Limits {
            text: 4096,
            caption: 1024,
            utf16: true,
            max_parts: Some(8),
        }
    }

    fn rig_with(caps: AdapterCapabilities, limits: Limits) -> Rig {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let stub = Arc::new(Recorder {
            caps,
            limits,
            edit: Mutex::new(EditMode::Ok),
            typing: Mutex::new(TypingMode::Ok),
            log: Mutex::new(Vec::new()),
            sends: AtomicUsize::new(0),
            private: AtomicBool::new(false),
        });
        let mut registry = AdapterRegistry::new();
        registry.register_shared(stub.clone()).unwrap();
        Rig {
            outbox: Outbox::new(Arc::new(registry), mailbox),
            stub,
            clock: ManualClock::new(),
            _home: home,
        }
    }

    fn rig() -> Rig {
        rig_with(full_caps(), telegram_limits())
    }

    fn streaming() -> StreamConfig {
        StreamConfig {
            enabled: true,
            ..StreamConfig::default()
        }
    }

    fn event() -> Event {
        Event {
            msg: InboundMessage {
                platform: PLATFORM.to_owned(),
                chat_id: "-8".to_owned(),
                user_id: "42".to_owned(),
                text: "question".to_owned(),
                message_id: Some("in1".to_owned()),
                timestamp: 1.0,
            },
            route: Route {
                chat: "-8".to_owned(),
                kind: Kind::Group,
                thread: None,
                scope: None,
            },
            event_id: "e1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    #[test]
    fn stream_config_reads_the_profile() {
        let of = |section: serde_json::Value| StreamConfig::of(&json!({"streaming": section}));
        for nothing in [json!(null), json!({}), json!({"streaming": null})] {
            assert_eq!(StreamConfig::of(&nothing), Ok(StreamConfig::default()));
        }
        let set = of(json!({
            "enabled": "yes", "transport": "edit", "edit_interval": 1.5,
            "buffer_threshold": 7, "cursor": "_",
        }));
        let expected = StreamConfig {
            enabled: true,
            edit_interval: Duration::from_millis(1500),
            buffer_threshold: 7,
            cursor: "_".to_owned(),
        };
        assert_eq!(set, Ok(expected));
        for off in [json!("off"), json!(false)] {
            let config = of(json!({"enabled": true, "transport": off}));
            assert!(!config.unwrap().enabled);
        }
        for wrong in [
            json!([]),
            json!({"transport": "draft"}),
            json!({"transport": "carrier pigeon"}),
            json!({"transport": true}),
            json!({"edit_interval": -1}),
            json!({"edit_interval": "soon"}),
            json!({"buffer_threshold": 1.5}),
            json!({"cursor": 3}),
        ] {
            assert!(of(wrong.clone()).is_err(), "{wrong}");
        }
    }

    /// Poll `ready` until it holds; a trivial real sleep between polls
    /// lets the blocking mailbox threads run.
    async fn until(what: &str, mut ready: impl FnMut() -> bool) {
        for _ in 0..5000 {
            if ready() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        panic!("timed out waiting for {what}");
    }

    /// Run the pump with `drive` as the turn; returns the pump's result.
    async fn run_pump<F, Fut>(
        rig: &Rig,
        config: StreamConfig,
        mode: ReplyMode,
        drive: F,
    ) -> Result<Vec<String>, String>
    where
        F: FnOnce(Preview, oneshot::Sender<Finish>, CancellationToken) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let (preview, frames) = Preview::new(4096);
        let (finish_tx, finish_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let pump = Pump::with_clock(config, rig.clock.clone());
        let ev = event();
        let (result, ()) = tokio::join!(
            pump.run(
                &ev,
                &rig.outbox,
                mode,
                "t1",
                frames,
                cancel.clone(),
                finish_rx
            ),
            drive(preview, finish_tx, cancel)
        );
        result
    }

    // ---- preview filter -------------------------------------------------

    #[test]
    fn pump_preview_resets_on_tool_start() {
        let (preview, rx) = Preview::new(100);
        preview.on_text_delta("abc");
        assert_eq!(*rx.borrow(), "abc");
        preview.on_text_delta("def");
        assert_eq!(*rx.borrow(), "abcdef", "cumulative within a segment");
        preview.on_tool_call_start("terminal");
        assert_eq!(*rx.borrow(), "", "a tool call starts a new segment");
        preview.on_text_delta("ghi");
        assert_eq!(*rx.borrow(), "ghi");
    }

    #[test]
    fn pump_preview_caps_one_message() {
        let (preview, rx) = Preview::new(10);
        for _ in 0..5 {
            preview.on_text_delta("abcde");
        }
        assert_eq!(rx.borrow().chars().count(), 10);
        assert_eq!(*rx.borrow(), "abcdeabcde");
    }

    #[test]
    fn pump_preview_holds_markers() {
        let cases = [
            ("hello", "hello"),
            ("see MEDIA:/tmp/a.png\nnext", "see \nnext"),
            ("see MEDIA:/tmp/a.p", "see "),
            ("see ME", "see "),
            ("see MEDIA", "see "),
            ("x [[audio_as_voice]] y", "x  y"),
            ("x [[audio_as_v", "x "),
            ("x [[as_document]]", "x "),
            ("x [[", "x "),
            ("NO", ""),
            ("NO_REPL", ""),
            ("NO_REPLY", ""),
            ("answer NO_REPLY", "answer "),
            ("NO_NO_REPLYREPLY", ""),
            ("price: 5 N", "price: 5 "),
            ("MEDIA:/a\nMEDIA:/b\nbye", "\n\nbye"),
        ];
        for (raw, safe) in cases {
            assert_eq!(safe_text(raw), safe, "raw {raw:?}");
        }
    }

    #[test]
    fn pump_preview_safe_prefixes() {
        let stream = "Working on it. MEDIA:/home/user/private/report.png\n\
                      [[audio_as_voice]] NO_REPLY";
        for end in (0..=stream.len()).filter(|i| stream.is_char_boundary(*i)) {
            let safe = safe_text(&stream[..end]);
            for banned in ["MEDIA", "private", "report", "audio_as", "NO_REPLY"] {
                assert!(
                    !safe.contains(banned),
                    "prefix {:?} leaked {banned}: {safe:?}",
                    &stream[..end]
                );
            }
        }
    }

    #[test]
    fn pump_preview_never_blocks() {
        let (preview, rx) = Preview::new(64);
        for i in 0..20_000 {
            preview.on_text_delta("token ");
            preview.on_reasoning_delta("thinking");
            preview.on_tool_call_args("t", "{}");
            if i % 5000 == 0 {
                preview.on_tool_call_start("t");
            }
        }
        drop(rx);
        // Still no panic and no wait with nobody listening.
        preview.on_text_delta("more");
    }

    #[test]
    fn steer_receipts_add_up_and_stay_out_of_the_preview() {
        let receipts = SteerReceipts::default();
        let (preview, rx) = Preview::new(64);
        let preview = preview.with_receipts(receipts.clone());
        preview.on_text_delta("text");
        preview.on_steer_saved(2);
        preview.on_tool_call_start("t");
        preview.on_steer_saved(1);
        assert_eq!(receipts.count(), 3, "a new segment does not reset it");
        assert_eq!(*rx.borrow(), "");
    }

    // ---- cadence --------------------------------------------------------

    #[test]
    fn pump_coalesces() {
        let mut cadence = Cadence::new(DEFAULT_EDIT_INTERVAL, DEFAULT_BUFFER_THRESHOLD);
        assert!(cadence.due(Duration::ZERO, "x"), "first frame goes at once");
        assert!(!cadence.due(Duration::ZERO, "  \n"), "blank is never due");

        cadence.last_at = Some(Duration::ZERO);
        cadence.shown = "x".to_owned();
        let early = Duration::from_millis(100);
        let frame = |extra: usize| format!("x{}", "a".repeat(extra));
        assert!(!cadence.due(early, &frame(23)), "23 new codepoints wait");
        assert!(cadence.due(early, &frame(24)), "24 new codepoints are due");
        assert!(
            cadence.due(early, &format!("x{}", "😀".repeat(24))),
            "codepoints count, not bytes"
        );
        assert!(!cadence.due(Duration::from_millis(799), &frame(1)));
        assert!(cadence.due(Duration::from_millis(800), &frame(1)));
        assert!(!cadence.due(SECOND, "x"), "an unchanged frame is never due");

        // An active flood backoff is never overridden.
        cadence.strikes = 1;
        cadence.backoff_until = Some(3 * SECOND);
        assert!(!cadence.due(early, &frame(24)), "burst cannot beat backoff");
        assert!(
            !cadence.due(2 * SECOND, &frame(1)),
            "interval cannot either"
        );
        assert!(cadence.due(3 * SECOND, &frame(1)));
        cadence.backoff_until = None;
        assert!(!cadence.due(early, &frame(24)), "no burst while striking");
        assert_eq!(cadence.wait(early), Duration::from_millis(700));
    }

    #[tokio::test]
    async fn pump_coalesces_live() {
        let rig = rig();
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("x");
                until("preview send", || stub.count("send") == 1).await;

                preview.on_text_delta(&"a".repeat(23));
                until("pump waiting for the interval", || {
                    clock.has_sleeper(DEFAULT_EDIT_INTERVAL)
                })
                .await;
                assert_eq!(stub.count("edit"), 0, "23 new codepoints do not edit");

                preview.on_text_delta("b");
                until("burst edit", || stub.count("edit") == 1).await;
                let edit = &stub.of("edit")[0];
                assert_eq!(edit.text, format!("x{}b{DEFAULT_CURSOR}", "a".repeat(23)));
                finish.send(Finish::Silent).unwrap();
            },
        )
        .await;
        assert_eq!(result, Ok(Vec::new()));
    }

    // ---- final ----------------------------------------------------------

    #[tokio::test]
    async fn pump_final_once() {
        let rig = rig();
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("hel");
                until("preview send", || stub.count("send") == 1).await;
                finish.send(Finish::Reply("hello".to_owned())).unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m1".to_owned()]));
        let sends = rig.stub.of("send");
        assert_eq!(sends.len(), 1, "one send");
        assert_eq!(sends[0].text, format!("hel{DEFAULT_CURSOR}"));
        let edits = rig.stub.of("edit");
        assert_eq!(edits.len(), 1, "one final edit");
        assert_eq!(edits[0].text, "hello", "no cursor on the final");
        assert_eq!(edits[0].target.as_deref(), Some("m1"));
        let mailbox = &rig.outbox.mailbox;
        assert_eq!(
            mailbox.send_state("t1:preview:0").unwrap(),
            Some(("delivered".to_owned(), Some("m1".to_owned())))
        );
        assert_eq!(
            mailbox.send_state("t1:edit:1").unwrap(),
            Some(("delivered".to_owned(), Some("m1".to_owned())))
        );
    }

    fn picture() -> Part {
        Part::Media(
            MediaMessage {
                chat_id: String::new(),
                source: MediaSource::Bytes(b"png".to_vec()),
                caption: None,
                file_name: Some("cat.png".to_owned()),
                reply_to: None,
            },
            false,
        )
    }

    fn media_rig() -> Rig {
        let caps = AdapterCapabilities {
            media_send: true,
            ..full_caps()
        };
        rig_with(caps, telegram_limits())
    }

    /// Text and files each go once, whatever became of the preview.
    #[tokio::test]
    async fn pump_attached_final() {
        for edit in [EditMode::Ok, EditMode::Reject] {
            let rig = media_rig();
            rig.stub.set_edit(edit);
            let stub = rig.stub.clone();
            let result = run_pump(
                &rig,
                streaming(),
                ReplyMode::First,
                |preview, finish, _| async move {
                    preview.on_text_delta("hel");
                    until("preview send", || stub.count("send") == 1).await;
                    let done = Finish::Attached("hello".to_owned(), vec![picture()]);
                    finish.send(done).unwrap();
                },
            )
            .await;
            assert_eq!(result.unwrap().len(), 2);
            let media = rig.stub.of("media");
            assert_eq!(media.len(), 1);
            assert_eq!(media[0].text, "", "the words stand above it");
            assert_eq!(media[0].reply_to, None, "only the first part quotes");
            let calls = rig.stub.all().into_iter();
            let words = calls.filter(|call| call.text == "hello" && call.verb == "send");
            assert_eq!(words.count(), usize::from(edit == EditMode::Reject));
        }

        // Without a preview the words are the caption.
        let rig = media_rig();
        let result = run_pump(
            &rig,
            StreamConfig::default(),
            ReplyMode::Off,
            |_preview, finish, _| async move {
                let done = Finish::Attached("hello".to_owned(), vec![picture()]);
                finish.send(done).unwrap();
            },
        );
        assert_eq!(result.await, Ok(vec!["m1".to_owned()]));
        assert_eq!(rig.stub.of("media")[0].text, "hello");
        assert_eq!(rig.stub.count("send"), 0);
    }

    #[tokio::test]
    async fn pump_burst_gets_one_final() {
        let rig = rig();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                // A transport that replays everything when the call ends.
                for piece in ["Hel", "lo ", "wor", "ld"] {
                    preview.on_text_delta(piece);
                }
                finish
                    .send(Finish::Reply("Hello world".to_owned()))
                    .unwrap();
            },
        )
        .await;
        assert_eq!(result, Ok(vec!["m1".to_owned()]));
        let sends = rig.stub.of("send");
        assert_eq!(sends.len(), 1, "exactly one message reaches the chat");
        assert_eq!(sends[0].text, "Hello world");
        assert_eq!(rig.stub.count("edit"), 0);
    }

    #[tokio::test]
    async fn pump_fallback() {
        let rig = rig();
        rig.stub.set_edit(EditMode::Reject);
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("hel");
                until("preview send", || stub.count("send") == 1).await;
                finish.send(Finish::Reply("hello".to_owned())).unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m2".to_owned()]));
        let sends = rig.stub.of("send");
        assert_eq!(sends.len(), 2, "preview and one complete final");
        assert_eq!(sends[1].text, "hello", "the complete final text");
        assert_eq!(rig.stub.count("edit"), 1, "the rejected final edit, once");
        assert_eq!(rig.stub.of("delete")[0].target.as_deref(), Some("m1"));
        let log = rig.stub.all();
        let last_send = log.iter().rposition(|c| c.verb == "send").unwrap();
        assert!(
            log[last_send..].iter().all(|c| c.verb != "typing"),
            "no typing after the final: {log:?}"
        );
    }

    #[tokio::test]
    async fn pump_fallback_after_preview_rejection() {
        let rig = rig();
        rig.stub.set_edit(EditMode::Reject);
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("hel");
                until("preview send", || stub.count("send") == 1).await;
                preview.on_text_delta("lo there");
                clock.advance(DEFAULT_EDIT_INTERVAL);
                until("rejected preview edit", || stub.count("edit") == 1).await;
                finish
                    .send(Finish::Reply("hello there".to_owned()))
                    .unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m2".to_owned()]));
        assert_eq!(
            rig.stub.count("edit"),
            1,
            "no edit is tried after a rejection"
        );
        let sends = rig.stub.of("send");
        assert_eq!(sends.len(), 2);
        assert_eq!(sends[1].text, "hello there");
        assert_eq!(rig.stub.count("delete"), 1, "abandoned preview removed");
    }

    #[tokio::test]
    async fn pump_flood_stops_previews() {
        let rig = rig();
        rig.stub.set_edit(EditMode::Flood);
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("one");
                until("preview send", || stub.count("send") == 1).await;
                for round in 1..=3 {
                    preview.on_text_delta(&format!(" more text {round}"));
                    clock.advance(4 * SECOND);
                    until("flooded edit", || stub.count("edit") == round).await;
                }
                // Three refusals: no further preview attempt, however late.
                preview.on_text_delta(" and a fourth piece");
                clock.advance(60 * SECOND);
                stub.set_edit(EditMode::Ok);
                finish.send(Finish::Reply("final text".to_owned())).unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m1".to_owned()]));
        let edits = rig.stub.of("edit");
        assert_eq!(edits.len(), 4, "three flooded previews and the final");
        assert!(edits[..3].iter().all(|e| e.text.ends_with(DEFAULT_CURSOR)));
        assert_eq!(edits[3].text, "final text");
        assert_eq!(rig.stub.count("send"), 1);
    }

    #[tokio::test]
    async fn pump_uncertain_final_is_surfaced() {
        let rig = rig();
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("hel");
                until("preview send", || stub.count("send") == 1).await;
                stub.set_edit(EditMode::Uncertain);
                finish.send(Finish::Reply("hello".to_owned())).unwrap();
            },
        )
        .await;

        let error = result.unwrap_err();
        assert!(error.contains("uncertain"), "{error}");
        assert_eq!(rig.stub.count("send"), 1, "never resent");
        assert_eq!(rig.stub.count("edit"), 1);
        assert_eq!(rig.stub.count("delete"), 0, "the preview may be the reply");
    }

    #[tokio::test]
    async fn pump_final_chunks_in_order() {
        let small = Limits {
            text: 10,
            caption: 5,
            utf16: false,
            max_parts: None,
        };
        for (mode, later_quote) in [
            (ReplyMode::First, None),
            (ReplyMode::All, Some("in1")),
            (ReplyMode::Off, None),
        ] {
            let rig = rig_with(full_caps(), small.clone());
            let stub = rig.stub.clone();
            let result = run_pump(&rig, streaming(), mode, |preview, finish, _| async move {
                preview.on_text_delta("aaaa bbbb cccc");
                until("preview send", || stub.count("send") == 1).await;
                finish
                    .send(Finish::Reply("aaaa bbbb cccc dddd eeee".to_owned()))
                    .unwrap();
            })
            .await;

            assert_eq!(
                result,
                Ok(vec!["m1".into(), "m2".into(), "m3".into()]),
                "{mode:?}"
            );
            let log = rig.stub.all();
            let order: Vec<&str> = log
                .iter()
                .filter(|c| c.verb != "typing")
                .map(|c| c.verb)
                .collect();
            assert_eq!(order, ["send", "edit", "send", "send"]);
            let preview_send = &rig.stub.of("send")[0];
            assert!(
                units(&preview_send.text, false) <= 10,
                "cursor fits the limit"
            );
            let first_quote = match mode {
                ReplyMode::Off => None,
                _ => Some("in1".to_owned()),
            };
            assert_eq!(preview_send.reply_to, first_quote);
            assert_eq!(rig.stub.of("edit")[0].text, "aaaa bbbb ");
            let sends = rig.stub.of("send");
            assert_eq!(sends[1].text, "cccc dddd ");
            assert_eq!(sends[2].text, "eeee");
            for later in &sends[1..] {
                assert_eq!(later.reply_to.as_deref(), later_quote, "{mode:?}");
            }
        }
    }

    // ---- privacy --------------------------------------------------------

    #[tokio::test]
    async fn pump_private() {
        let rig = rig();
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_reasoning_delta("private chain of thought about the shadow file");
                preview.on_text_delta("Working on it. ME");
                until("preview send", || stub.count("send") == 1).await;
                preview.on_text_delta("DIA:/home/user/private/secret-report-final.png\n");
                preview.on_tool_call_start("terminal");
                preview.on_tool_call_args("terminal", "{\"command\":\"cat /etc/shadow\"}");
                preview.on_tool_result("terminal", false, "root:x:0:0:root:/root");
                preview.on_text_delta("NO");
                preview.on_text_delta("_REPLY");
                for _ in 0..5 {
                    clock.advance(SECOND);
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                finish.send(Finish::Reply("NO_REPLY".to_owned())).unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(Vec::new()), "a silent final sends nothing");
        let log = rig.stub.all();
        for call in &log {
            for banned in [
                "MEDIA", "secret", "shadow", "root:", "NO_REPLY", "thought", "report",
            ] {
                assert!(
                    !call.text.contains(banned),
                    "{banned} reached chat: {call:?}"
                );
            }
        }
        assert_eq!(
            rig.stub.of("send")[0].text,
            format!("Working on it.{DEFAULT_CURSOR}")
        );
        assert_eq!(rig.stub.count("edit"), 0);
        assert_eq!(
            rig.stub.of("delete")[0].target.as_deref(),
            Some("m1"),
            "preview removed"
        );
    }

    #[tokio::test]
    async fn pump_private_reply_is_only_the_final() {
        for failed in [false, true] {
            let rig = rig_with(
                AdapterCapabilities {
                    media_send: true,
                    ..full_caps()
                },
                telegram_limits(),
            );
            rig.stub.private.store(true, Ordering::SeqCst);
            let clock = rig.clock.clone();
            let result = run_pump(
                &rig,
                streaming(),
                ReplyMode::First,
                |preview, finish, _| async move {
                    preview.on_text_delta("Your balance is");
                    for _ in 0..5 {
                        clock.advance(SECOND);
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                    let finished = if failed {
                        Finish::Error("It failed.".to_owned())
                    } else {
                        Finish::Attached("Your balance is 3.".to_owned(), vec![picture()])
                    };
                    finish.send(finished).unwrap();
                },
            )
            .await;
            assert_eq!(result, Ok(vec!["m1".to_owned()]));
            let log = rig.stub.all();
            let [only] = log.as_slice() else {
                panic!("more than the final: {log:?}");
            };
            assert_eq!(only.verb, "send_for");
            assert_eq!(only.target.as_deref(), Some("42"), "its sender");
            let text = if failed {
                "It failed."
            } else {
                "Your balance is 3.\nAttachment unavailable."
            };
            assert_eq!(only.text, text);
        }
    }

    // ---- errors, cancellation, switches ---------------------------------

    #[tokio::test]
    async fn pump_error_closes_preview_first() {
        let rig = rig();
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("partial answ");
                until("preview send", || stub.count("send") == 1).await;
                finish
                    .send(Finish::Error(
                        "Agent turn failed. Please try again.".to_owned(),
                    ))
                    .unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m2".to_owned()]));
        let log = rig.stub.all();
        let order: Vec<&str> = log
            .iter()
            .filter(|c| c.verb != "typing")
            .map(|c| c.verb)
            .collect();
        assert_eq!(order, ["send", "delete", "send"], "preview closed first");
        assert_eq!(
            log.iter().rfind(|c| c.verb == "send").unwrap().text,
            "Agent turn failed. Please try again."
        );
    }

    #[tokio::test]
    async fn pump_error_without_delete_overwrites_preview() {
        let caps = AdapterCapabilities {
            delete_message: false,
            ..full_caps()
        };
        let rig = rig_with(caps, telegram_limits());
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("partial answ");
                until("preview send", || stub.count("send") == 1).await;
                finish
                    .send(Finish::Error("Agent turn failed.".to_owned()))
                    .unwrap();
            },
        )
        .await;

        assert_eq!(result, Ok(vec!["m1".to_owned()]));
        assert_eq!(rig.stub.count("send"), 1);
        assert_eq!(rig.stub.of("edit")[0].text, "Agent turn failed.");
    }

    #[tokio::test]
    async fn pump_cancel_removes_preview() {
        let rig = rig();
        let stub = rig.stub.clone();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, cancel| async move {
                preview.on_text_delta("hel");
                until("preview send", || stub.count("send") == 1).await;
                cancel.cancel();
                // Kept alive: dropping either would end the turn another way.
                let _held = (&preview, &finish);
            },
        )
        .await;

        let error = result.unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(rig.stub.count("delete"), 1);
        assert_eq!(rig.stub.count("edit"), 0);
        let log = rig.stub.all();
        let deleted = log.iter().position(|c| c.verb == "delete").unwrap();
        assert!(log[deleted..].iter().all(|c| c.verb != "typing"));
    }

    #[tokio::test]
    async fn pump_closed_channel_without_final_is_an_error() {
        let rig = rig();
        let result = run_pump(
            &rig,
            streaming(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                preview.on_text_delta("hel");
                drop(finish);
                drop(preview);
            },
        )
        .await;
        let error = result.unwrap_err();
        assert!(error.contains("without a final reply"), "{error}");
        assert!(!error.contains("hel"), "no private text in errors: {error}");
    }

    #[tokio::test]
    async fn pump_disabled_sends_only_the_final() {
        let no_edit = AdapterCapabilities {
            edit_message: false,
            ..full_caps()
        };
        let cases = [
            (rig(), StreamConfig::default()),
            (rig_with(no_edit, telegram_limits()), streaming()),
        ];
        for (rig, config) in cases {
            let result = run_pump(
                &rig,
                config,
                ReplyMode::Off,
                |preview, finish, _| async move {
                    preview.on_text_delta("partial");
                    finish.send(Finish::Reply("full".to_owned())).unwrap();
                },
            )
            .await;
            assert_eq!(result, Ok(vec!["m1".to_owned()]));
            assert_eq!(rig.stub.of("send").len(), 1);
            assert_eq!(rig.stub.of("send")[0].text, "full");
            assert_eq!(rig.stub.count("edit"), 0);
        }
    }

    // ---- typing ---------------------------------------------------------

    #[tokio::test]
    async fn pump_typing_cadence() {
        let rig = rig();
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            StreamConfig::default(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                // The observer stays alive: dropping it would end the turn.
                let _held = &preview;
                until("immediate typing", || stub.count("typing") == 1).await;
                until("typing timer", || clock.has_sleeper(TYPING_INTERVAL)).await;
                clock.advance(TYPING_INTERVAL);
                until("second typing", || stub.count("typing") == 2).await;
                finish.send(Finish::Silent).unwrap();
            },
        )
        .await;
        assert_eq!(result, Ok(Vec::new()));
        assert_eq!(rig.stub.count("typing"), 2);
    }

    #[tokio::test]
    async fn pump_typing_timeout() {
        let rig = rig();
        *rig.stub.typing.lock().unwrap() = TypingMode::Hang;
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            StreamConfig::default(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                // The observer stays alive: dropping it would end the turn.
                let _held = &preview;
                until("first typing", || stub.count("typing") == 1).await;
                until("typing timeout", || clock.has_sleeper(TYPING_TIMEOUT)).await;
                clock.advance(TYPING_TIMEOUT);
                // The slow call is abandoned and the next one stays on the
                // two-second schedule.
                until("next tick", || clock.has_sleeper(TYPING_INTERVAL)).await;
                clock.advance(TYPING_INTERVAL - TYPING_TIMEOUT);
                until("second typing", || stub.count("typing") == 2).await;
                finish.send(Finish::Silent).unwrap();
            },
        )
        .await;
        assert_eq!(result, Ok(Vec::new()));
    }

    #[tokio::test]
    async fn pump_typing_stops_when_unsupported() {
        let rig = rig();
        *rig.stub.typing.lock().unwrap() = TypingMode::Unsupported;
        let (stub, clock) = (rig.stub.clone(), rig.clock.clone());
        let result = run_pump(
            &rig,
            StreamConfig::default(),
            ReplyMode::Off,
            |preview, finish, _| async move {
                // The observer stays alive: dropping it would end the turn.
                let _held = &preview;
                until("first typing", || stub.count("typing") == 1).await;
                clock.advance(10 * SECOND);
                tokio::time::sleep(Duration::from_millis(20)).await;
                finish.send(Finish::Silent).unwrap();
            },
        )
        .await;
        assert_eq!(result, Ok(Vec::new()));
        assert_eq!(
            rig.stub.count("typing"),
            1,
            "never retried after unsupported"
        );
    }
}
