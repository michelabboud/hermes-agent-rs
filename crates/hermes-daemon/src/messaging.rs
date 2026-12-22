//! Chat messaging: what sits between the platform adapters and a turn.
//!
//! [`ChatHandler`] holds everything the chats of one profile share. Its
//! [`intake`] half judges each event and gives it its place, and its
//! [`worker`] half runs the stored messages of each chat, one turn at a
//! time.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use hermes_agent::CancellationToken;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_agent::turn_factory::ProfileSecrets;
use hermes_agent::turn_factory::speech::{ChatSpeech, ResolvedStt, resolve_local_stt, resolve_stt};
use hermes_gateway::{Event, FileKind, InboundMessage, MediaMessage, MediaSource};
use hermes_media::ffmpeg::Ffmpeg;
use hermes_media::stt_prepare::transcribe_file;
use hermes_store::messaging::Mailbox;
use hermes_tools::speech_text::prepare_spoken_text;
use hermes_tools::text_to_speech::{
    MAX_SPEECH_ATTACHMENTS_PER_TURN, MAX_SPEECH_BYTES_PER_TURN, SpeechAttachment, SpeechSink,
    TtsToolConfig, text_to_speech_handler,
};
use serde_json::Value;

use crate::commands::OperatorAction;
use crate::commands::settings::{ChatSettings, VoiceMode};
use crate::delivery::{Outbox, Part};
use crate::platforms::{Catalog, isolated_secrets};
use crate::state::RuntimeState;
use crate::supervisor::{InboundHandler, ShutdownReceiver, Work};

pub mod approvals;
pub mod busy;
pub mod intake;
pub mod media;
pub mod stream;
pub mod worker;

/// How many agents of one profile may run at the same time.
pub const ACTIVE_CHATS: usize = 32;

/// State of one admitted event's speech outbox (plan 07 S14a).
struct SpeechOutboxState {
    /// Profile the event was admitted under.
    profile: String,
    /// Platform the event arrived on.
    platform: String,
    /// Chat the event arrived in.
    route_chat: String,
    /// Turn generation the outbox was created for.
    generation: u64,
    /// Attachments accepted so far, in invocation order.
    pending: Vec<SpeechAttachment>,
    /// Sum of pending attachment bytes.
    pending_bytes: usize,
    /// Set once the list has been taken or discarded.
    closed: bool,
}

/// The bounded typed speech outbox of one admitted event (plan 07
/// S14a). The worker creates a new one per admitted event, bound
/// to that event's profile, route, platform, and turn generation;
/// the turn's `text_to_speech` tool exports into it through
/// [`BoundedSpeechOutbox::sink`] alone — never through result
/// text. The list is retained until the worker settles the turn:
/// [`BoundedSpeechOutbox::take`] consumes it exactly once on
/// success (plan 07 S14 delivers what it returns), and
/// [`BoundedSpeechOutbox::discard`] drops it for cancelled or
/// failed turns. Acceptance is all-or-nothing per invocation and
/// bounded by [`MAX_SPEECH_ATTACHMENTS_PER_TURN`] attachments and
/// [`MAX_SPEECH_BYTES_PER_TURN`] pending bytes per turn. There is
/// no socket or process-wide session state: the sink is handed to
/// this turn's registry only.
pub struct BoundedSpeechOutbox {
    state: Arc<Mutex<SpeechOutboxState>>,
}

impl BoundedSpeechOutbox {
    /// A new empty outbox bound to `profile`, `platform`, and
    /// `route_chat` at `generation`.
    pub fn new(
        profile: impl Into<String>,
        platform: impl Into<String>,
        route_chat: impl Into<String>,
        generation: u64,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(SpeechOutboxState {
                profile: profile.into(),
                platform: platform.into(),
                route_chat: route_chat.into(),
                generation,
                pending: Vec::new(),
                pending_bytes: 0,
                closed: false,
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SpeechOutboxState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The arrival platform this outbox is bound to.
    pub fn platform(&self) -> String {
        self.lock().platform.clone()
    }

    /// The `(profile, platform, route chat, generation)` binding
    /// this outbox was created for, so a consumer can verify the
    /// pending list belongs to the event it is about to deliver
    /// for.
    pub fn binding(&self) -> (String, String, String, u64) {
        let state = self.lock();
        (
            state.profile.clone(),
            state.platform.clone(),
            state.route_chat.clone(),
            state.generation,
        )
    }

    /// The [`ChatSpeech`] handed to this turn's `ChatTurn`: the
    /// bound arrival platform and this outbox's sink.
    pub fn chat_speech(&self) -> ChatSpeech {
        ChatSpeech {
            platform: self.platform(),
            sink: self.sink(),
        }
    }

    /// The sink bound into this turn's `text_to_speech`. A batch
    /// is accepted whole or refused whole: refusal (closed outbox
    /// or a breached per-turn bound) rejects the invoking tool
    /// call, which reverts only its own just-created artifacts.
    pub fn sink(&self) -> SpeechSink {
        let state = Arc::clone(&self.state);
        Arc::new(move |items: Vec<SpeechAttachment>| {
            let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                return Err("speech outbox for this turn is closed".to_owned());
            }
            let mut batch_bytes: usize = 0;
            for item in &items {
                batch_bytes = batch_bytes.checked_add(item.bytes.len()).ok_or_else(|| {
                    "speech attachments exceed the per-turn outbox limits".to_owned()
                })?;
            }
            let over_limit = state
                .pending
                .len()
                .checked_add(items.len())
                .is_none_or(|total| total > MAX_SPEECH_ATTACHMENTS_PER_TURN)
                || state
                    .pending_bytes
                    .checked_add(batch_bytes)
                    .is_none_or(|total| total > MAX_SPEECH_BYTES_PER_TURN);
            if over_limit {
                return Err("speech attachments exceed the per-turn outbox limits".to_owned());
            }
            state.pending_bytes += batch_bytes;
            state.pending.extend(items);
            Ok(())
        })
    }

    /// Consume the pending list once and close the outbox: a
    /// second take returns nothing, and the sink refuses further
    /// batches.
    pub fn take(&self) -> Vec<SpeechAttachment> {
        let mut state = self.lock();
        state.closed = true;
        state.pending_bytes = 0;
        std::mem::take(&mut state.pending)
    }

    /// Drop the pending list and close the outbox (cancelled or
    /// failed turns).
    pub fn discard(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.pending_bytes = 0;
        state.pending.clear();
    }

    /// The `(published path, voice)` pairs still pending, without
    /// consuming them, so the answer text can drop the directives
    /// that name them before it is delivered.
    pub fn pending_media(&self) -> Vec<(PathBuf, bool)> {
        let state = self.lock();
        state
            .pending
            .iter()
            .map(|item| (item.path.clone(), item.voice))
            .collect()
    }
}

/// Longest speech file name accepted as the delivered file name.
const MAX_SPEECH_NAME: usize = 128;

/// Obligation segment between a turn's reply id and a speech index.
const SPEECH_SEGMENT: &str = "speech";

/// The file name a speech attachment is delivered under: its own
/// published basename, when it is a plain safe name. Anything with
/// separators, controls, a leading dot, or overlength is refused
/// rather than rewritten, so a delivered name never invents a path.
fn speech_file_name(name: &str) -> Option<String> {
    let plain = !name.is_empty()
        && name.len() <= MAX_SPEECH_NAME
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        && Path::new(name).file_name().is_some_and(|base| base == name);
    plain.then(|| name.to_owned())
}

/// Remove the `MEDIA:` lines and, when a voice item was among them,
/// the `[[audio_as_voice]]` lines of `text` that name a pending
/// speech path exactly. Directives inside fenced code stay, as do
/// tags naming anything else: only emitted speech is dropped here,
/// because [`deliver_speech`] sends those files typed. Returns
/// `text` unchanged when nothing is pending.
pub(crate) fn strip_speech_directives(text: &str, pending: &[(PathBuf, bool)]) -> String {
    if pending.is_empty() {
        return text.to_owned();
    }
    let mut tags: Vec<String> = Vec::with_capacity(pending.len() * 2);
    let mut voice_tags: Vec<String> = Vec::new();
    for (path, voice) in pending {
        let shown = path.display();
        let plain = format!("{MEDIA_TAG_PREFIX}{shown}");
        let quoted = format!("{MEDIA_TAG_PREFIX}\"{shown}\"");
        if *voice {
            voice_tags.push(plain.clone());
            voice_tags.push(quoted.clone());
        }
        tags.push(plain);
        tags.push(quoted);
    }
    let mut fenced = false;
    let mut stripped_voice = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if !fenced && voice_tags.iter().any(|tag| tag == trimmed) {
            stripped_voice = true;
        }
    }
    let mut fenced = false;
    let mut kept: Vec<&str> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            fenced = !fenced;
            kept.push(line);
            continue;
        }
        if !fenced && tags.iter().any(|tag| tag == trimmed) {
            continue;
        }
        if !fenced && stripped_voice && trimmed == VOICE_DIRECTIVE {
            continue;
        }
        kept.push(line);
    }
    kept.join("\n")
}

/// Prefix of an outbound media directive.
const MEDIA_TAG_PREFIX: &str = "MEDIA:";

/// Message-wide directive voicing audio attachments.
const VOICE_DIRECTIVE: &str = "[[audio_as_voice]]";

/// Deliver one completed turn's speech (plan 07 S14) to the event's
/// original route, once, in invocation order.
///
/// The outbox is first checked against `event` under `profile` at
/// `generation`: a mismatch discards the list and refuses by name,
/// delivering nothing. The pending list is then consumed exactly
/// once. Each item goes out as verified bytes under its validated
/// basename to the original chat and topic, quoting the original
/// message, as obligation `"{base_id}:speech:{index}"` through the
/// durable [`Outbox`], which reserves the obligation before the
/// provider is called; a replay answers from the durable row and
/// never uploads again. Voice is native only for a verified voice
/// item on an adapter reporting voice support — an adapter without
/// it takes the same item as plain media under its playable name,
/// decided from its capabilities before any network use. A failed
/// item is reported by name and never retried here: an uncertain
/// receipt may already have reached the platform, so it is not
/// resent as a file. Attachment bytes and names never appear in an
/// error.
#[allow(clippy::too_many_arguments, reason = "one completed turn delivery")]
pub(crate) async fn deliver_speech(
    out: &Outbox,
    outbox: &BoundedSpeechOutbox,
    event: &Event,
    profile: &str,
    generation: u64,
    base_id: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let expected = (
        profile.to_owned(),
        event.msg.platform.clone(),
        event.route.chat.clone(),
        generation,
    );
    if outbox.binding() != expected {
        outbox.discard();
        return Err("speech outbox does not match the event; nothing was delivered".to_owned());
    }
    let platform = event.msg.platform.as_str();
    let Some(adapter) = out.registry.shared(platform) else {
        return Err(format!("no adapter registered for platform '{platform}'"));
    };
    let caps = adapter.capabilities();
    let items = outbox.take();
    if items.is_empty() {
        return Ok(());
    }
    let anchor = event
        .msg
        .message_id
        .clone()
        .filter(|id| !id.trim().is_empty());
    let mut failure: Option<String> = None;
    for (index, item) in items.into_iter().enumerate() {
        if cancel.is_cancelled() {
            failure.get_or_insert_with(|| {
                "speech delivery stopped: the turn was cancelled".to_owned()
            });
            break;
        }
        let Some(file_name) = speech_file_name(&item.name) else {
            failure
                .get_or_insert_with(|| "speech attachment refused: invalid file name".to_owned());
            continue;
        };
        if item.bytes.is_empty() {
            failure.get_or_insert_with(|| "speech attachment refused: empty audio".to_owned());
            continue;
        }
        // Native voice only where the item qualifies and the adapter
        // reports it; otherwise the same bytes go as plain media.
        let voice = item.voice && caps.voice_send;
        if !voice && !caps.media_send {
            failure.get_or_insert_with(|| {
                format!("unsupported operation send_media on platform {platform}")
            });
            continue;
        }
        let message = MediaMessage {
            chat_id: event.route.chat.clone(),
            source: MediaSource::Bytes(item.bytes),
            caption: None,
            file_name: Some(file_name),
            reply_to: None,
        };
        let obligation = format!("{base_id}:{SPEECH_SEGMENT}:{index}");
        if let Err(error) = out
            .send(
                platform,
                &event.route,
                &obligation,
                anchor.clone(),
                Part::Media(message, voice),
            )
            .await
        {
            failure.get_or_insert(error);
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Obligation segment between a turn's reply id and a voice echo index.
const VOICE_ECHO_SEGMENT: &str = "voice-echo";

/// The only words a failed transcription produces for the speech seam.
/// Provider error text (which can echo request material) never leaves
/// [`ResolvedVoiceSpeech::transcribe`].
const STT_CALL_FAILED: &str = "transcription failed";

/// The only words a refused voice echo produces.
const ECHO_FAILED: &str = "voice transcript echo was not delivered";

/// One memoized voice transcript of one admitted event, in clip order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceEntry {
    /// The admitted clip's owned cache file.
    pub path: PathBuf,
    /// The trimmed, nonblank transcript.
    pub transcript: String,
}

/// The transcripts memoized for one admitted event (plan 07 S15).
///
/// One memo per event is shared by the pending and normal paths of
/// media preparation, so a clip referenced twice is transcribed
/// once. Blank transcripts are never recorded, and a repeated cache
/// path keeps its first entry: echo order is first-transcription
/// order. Transcripts live here only; they are never logged.
#[derive(Default)]
pub struct VoiceMemo {
    entries: Mutex<Vec<VoiceEntry>>,
}

impl VoiceMemo {
    /// An empty memo for one admitted event.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<VoiceEntry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record `text` (trimmed) for `path` once; blank text and an
    /// already-recorded path add nothing.
    pub fn record(&self, path: &Path, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let mut entries = self.lock();
        if entries.iter().any(|entry| entry.path == path) {
            return;
        }
        entries.push(VoiceEntry {
            path: path.to_path_buf(),
            transcript: text.to_owned(),
        });
    }

    /// The memoized transcripts, in clip order.
    pub fn transcripts(&self) -> Vec<VoiceEntry> {
        self.lock().clone()
    }
}

/// Production speech-to-text for admitted voice (plan 07 S15): the one
/// STT client resolved for this turn's profile, over
/// [`transcribe_file`]. Each nonblank transcript is memoized for the
/// echo; provider failures collapse to [`STT_CALL_FAILED`], so no
/// vendor body, credential or host path can reach a log or a prompt.
///
/// Plan 07 S18b adds the passive local fallback: when the resolved
/// client is a cloud engine and an already-ready local engine exists
/// (resolved, never installed or downloaded), a failed cloud attempt
/// retries the same clip exactly once with that local engine. A local
/// primary never falls back to cloud, and with no ready local the
/// neutral failure stands unchanged.
pub struct ResolvedVoiceSpeech {
    resolved: Arc<ResolvedStt>,
    /// The already-ready local fallback for [`Self::transcribe`],
    /// present only when the primary is cloud; `None` otherwise.
    fallback: Option<Arc<ResolvedStt>>,
    ffmpeg: Ffmpeg,
    memo: Arc<VoiceMemo>,
}

impl ResolvedVoiceSpeech {
    /// The memo holding this turn's transcripts, for the echo.
    pub fn memo(&self) -> &VoiceMemo {
        &self.memo
    }
}

#[async_trait]
impl media::Speech for ResolvedVoiceSpeech {
    async fn transcribe(&self, path: &Path) -> Result<String, String> {
        // One attempt with the resolved engine; only a cloud primary
        // with a ready local fallback (plan 07 S18b) retries the same
        // clip once locally. Cloud is never tried after a local
        // failure, and no second cloud request is ever made.
        let attempt = transcribe_file(
            self.resolved.provider.as_ref(),
            path,
            &self.resolved.options,
            &self.resolved.prep,
            &self.ffmpeg,
        )
        .await;
        let transcript = match attempt {
            Ok(transcript) => Ok(transcript),
            Err(_) => match &self.fallback {
                Some(fallback) => transcribe_file(
                    fallback.provider.as_ref(),
                    path,
                    &fallback.options,
                    &fallback.prep,
                    &self.ffmpeg,
                )
                .await
                .map_err(|_| STT_CALL_FAILED.to_owned()),
                None => Err(STT_CALL_FAILED.to_owned()),
            },
        }?;
        let text = transcript.text.trim().to_owned();
        self.memo.record(path, &text);
        Ok(text)
    }
}

/// Resolve the one STT client for an admitted turn from the profile's
/// current config and secrets (plan 07 S15, via S09d `resolve_stt`).
///
/// Resolution happens before the first upload and makes no provider
/// call of its own except a pinned DeepInfra catalog lookup inside
/// `resolve_stt`. Disabled STT refuses there before any key is read
/// or any I/O happens, so a disabled profile spends zero provider
/// calls. The error is returned for the caller's fixed-words log
/// line; it names settings, never values, and is never shown to the
/// chat or the model.
///
/// Plan 07 S18b passive fallback: when the resolved client is cloud
/// (`prep.cloud`), an already-ready local engine — if one resolves
/// passively right now — is attached as the one-shot fallback. Nothing
/// is installed or downloaded to become ready, and a local primary
/// never gains a cloud fallback.
pub async fn resolve_voice_speech(
    home: &Path,
    config: &Value,
    secrets: &ProfileSecrets,
) -> Result<ResolvedVoiceSpeech, String> {
    let transport: Arc<dyn hermes_media::HttpTransport> =
        Arc::new(hermes_media::ReqwestTransport::new());
    let resolved = resolve_stt(home, config, Some(secrets), transport).await?;
    let fallback = if resolved.prep.cloud {
        match resolve_local_stt(home, config, Some(secrets)) {
            Ok(Some(local)) if local.provider.name() != resolved.provider.name() => {
                Some(Arc::new(local))
            }
            _ => None,
        }
    } else {
        None
    };
    Ok(ResolvedVoiceSpeech {
        resolved: Arc::new(resolved),
        fallback,
        ffmpeg: Ffmpeg::default(),
        memo: Arc::new(VoiceMemo::new()),
    })
}

/// Whether `event` carries an eligible voice or audio attachment.
pub(crate) fn event_has_voice_audio(event: &Event) -> bool {
    event
        .files
        .iter()
        .any(|file| matches!(file.kind, FileKind::Voice | FileKind::Audio))
}

/// `stt.echo_transcripts` under the same truthiness `stt.enabled`
/// uses (plan 07 S15): missing or null is true (the shipped
/// default), strings are true only for 1/true/yes/on.
pub fn voice_transcription_echo_enabled(config: &Value) -> bool {
    let Some(stt) = config.get("stt").and_then(Value::as_object) else {
        return true;
    };
    let value = stt
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("echo_transcripts"))
        .map(|(_, value)| value);
    match value {
        None | Some(Value::Null) | Some(Value::Bool(true)) => true,
        Some(Value::Bool(false)) => false,
        Some(Value::String(text)) => {
            matches!(
                text.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        }
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Echo one admitted event's memoized transcripts before its turn
/// (plan 07 S15): one ledgered [`Part::Text`] send per clip to the
/// event's original route, quoting the original message, as
/// obligation `"{base_id}:voice-echo:{index}"` through the durable
/// [`Outbox`], so a replay answers from the durable row and never
/// echoes again. Blank, failed and disabled voices memoize nothing
/// and therefore echo nothing. A refusal collapses to
/// [`ECHO_FAILED`]; transcript text never appears in it.
pub(crate) async fn echo_voice_transcripts(
    out: &Outbox,
    event: &Event,
    base_id: &str,
    memo: &VoiceMemo,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let anchor = event
        .msg
        .message_id
        .clone()
        .filter(|id| !id.trim().is_empty());
    for (index, entry) in memo.transcripts().into_iter().enumerate() {
        if cancel.is_cancelled() {
            return Err("voice transcript echo stopped: the turn was cancelled".to_owned());
        }
        let obligation = format!("{base_id}:{VOICE_ECHO_SEGMENT}:{index}");
        out.send(
            event.msg.platform.as_str(),
            &event.route,
            &obligation,
            anchor.clone(),
            Part::Text(entry.transcript),
        )
        .await
        .map_err(|_| ECHO_FAILED.to_owned())?;
    }
    Ok(())
}

/// Obligation segment between a turn's reply id and an automatic voice
/// reply index.
const AUTO_VOICE_SEGMENT: &str = "voice-auto";

/// Durable obligation state of a definitely refused send.
const AUTO_VOICE_STATE_FAILED: &str = "failed";

/// `voice.auto_tts` under the same truthiness `stt.enabled` uses (plan
/// 07 S15b): missing or null is false (the shipped default), strings
/// are true only for 1/true/yes/on.
pub(crate) fn voice_auto_tts_config_enabled(config: &Value) -> bool {
    let Some(voice) = config.get("voice").and_then(Value::as_object) else {
        return false;
    };
    let value = voice
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("auto_tts"))
        .map(|(_, value)| value);
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(Value::String(text)) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Whether automatic voice replies are on for one chat (plan 07
/// S15b): the per-chat `/voice` choice wins — `off` disables, `on` and
/// `tts` enable — and a chat that never chose follows
/// `voice.auto_tts` in the profile config.
pub(crate) fn voice_auto_tts_enabled(config: &Value, settings: &ChatSettings) -> bool {
    match settings.voice() {
        Some(VoiceMode::Off) => false,
        Some(_) => true,
        None => voice_auto_tts_config_enabled(config),
    }
}

/// The automatic voice reply trigger (plan 07 S15b): only an admitted
/// voice input, a successful turn, nonempty spoken text and no
/// explicit media may synthesize a reply. `succeeded` is the turn
/// outcome the caller already settled; a failed or cancelled turn
/// never reaches synthesis.
pub(crate) fn should_auto_voice_reply(
    enabled: bool,
    admitted_voice: bool,
    succeeded: bool,
    spoken_text: &str,
    explicit_media: bool,
) -> bool {
    enabled
        && admitted_voice
        && succeeded
        && !explicit_media
        && !prepare_spoken_text(spoken_text).is_empty()
}

/// How an automatic voice reply attempt ended (plan 07 S15b), so the
/// worker can decide the final text exactly once: a confirmed caption
/// suppresses it, a confirmed captionless voice note is followed by
/// it, a synthesis failure or a definite delivery failure falls back
/// to it, and an uncertain receipt neither resends media nor
/// duplicates text — the durable ledger owns that obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoVoiceOutcome {
    /// The first voice send carried the whole final text as its caption
    /// and was confirmed; no duplicate text follows.
    CaptionConfirmed,
    /// Voice notes were confirmed without a caption (the text did not
    /// fit); the final text still follows once.
    VoiceConfirmed,
    /// Synthesis produced nothing deliverable, or delivery definitely
    /// failed; the final text follows once.
    TextFallback,
    /// A send's outcome is uncertain; nothing is resent or duplicated.
    Uncertain,
}

/// The length of `text` in the units an adapter counts: UTF-16 code
/// units where its limits say so, Unicode scalars otherwise.
fn caption_units(text: &str, utf16: bool) -> usize {
    if utf16 {
        text.encode_utf16().count()
    } else {
        text.chars().count()
    }
}

/// One private artifact directory for one automatic reply, under the
/// profile `cache/audio` root `audio_root`; it expires with the turn
/// (removed by the caller on every path out).
fn auto_voice_artifact_root(audio_root: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(audio_root).map_err(|error| {
        format!(
            "automatic voice reply audio root cannot be created: {}",
            error.kind()
        )
    })?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    for _ in 0..16 {
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = audio_root.join(format!("auto-reply-{}-{next}-{nanos}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(format!(
                    "automatic voice reply artifacts cannot be created: {}",
                    error.kind()
                ));
            }
        }
    }
    Err("automatic voice reply artifacts cannot be created: name collision".to_owned())
}

/// Remove one expired automatic-reply artifact directory. A removal
/// failure is reported in fixed words (never a path) because the
/// directory holds private audio under the profile cache.
fn remove_auto_voice_root(root: &Path) {
    if let Err(error) = std::fs::remove_dir_all(root) {
        eprintln!(
            "hermes-daemon messaging: automatic voice reply artifacts were not removed: {}",
            error.kind()
        );
    }
}

/// The durable state of one obligation, read back after a refused
/// send so the outcome is classified by what the ledger says, not by
/// error text. `Err` means the state itself could not be read.
async fn auto_voice_obligation_state(out: &Outbox, obligation: &str) -> Result<Option<String>, ()> {
    let (mailbox, obligation) = (out.mailbox.clone(), obligation.to_owned());
    match tokio::task::spawn_blocking(move || mailbox.send_state(&obligation)).await {
        Ok(Ok(Some((state, _)))) => Ok(Some(state)),
        Ok(Ok(None)) => Ok(None),
        _ => Err(()),
    }
}

/// Synthesize one automatic voice reply and deliver it once (plan 07
/// S15b): `spoken_text` goes through the same `text_to_speech` handler
/// as a tool call, over `cfg` (the profile's captured TTS config), with
/// a fresh bounded outbox bound to this event and generation and a
/// private artifact directory under the profile `cache/audio` that
/// expires here. No further model call is made. When the whole
/// `caption_text` fits the adapter's caption limit, the first send
/// carries it as its caption; a confirmed receipt of that send is
/// [`AutoVoiceOutcome::CaptionConfirmed`]. Cancellation during
/// synthesis discards the artifact list before any send, and the
/// generation is rechecked with it. A definite refusal stops the
/// attempt for the text fallback; an uncertain receipt stops it too
/// and is never resent — the plan-01 ledger owns that obligation.
/// Spoken text, caption text and audio never appear in any error.
#[allow(clippy::too_many_arguments, reason = "one automatic voice reply")]
pub(crate) async fn synthesize_and_deliver_auto_voice(
    out: &Outbox,
    event: &Event,
    profile: &str,
    generation: u64,
    base_id: &str,
    cancel: &CancellationToken,
    mut cfg: TtsToolConfig,
    spoken_text: &str,
    caption_text: &str,
) -> AutoVoiceOutcome {
    let Ok(artifact_root) = auto_voice_artifact_root(&cfg.audio_root) else {
        return AutoVoiceOutcome::TextFallback;
    };
    let auto_outbox = BoundedSpeechOutbox::new(
        profile,
        event.msg.platform.clone(),
        event.route.chat.clone(),
        generation,
    );
    cfg.audio_root = artifact_root.clone();
    cfg.speech_sink = Some(auto_outbox.sink());
    let handler = text_to_speech_handler(cfg);
    let payload = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            auto_outbox.discard();
            remove_auto_voice_root(&artifact_root);
            return AutoVoiceOutcome::TextFallback;
        }
        done = handler(serde_json::json!({"text": spoken_text})) => done,
    };
    let synthesized = matches!(
        &payload,
        Ok(value) if value.get("success").and_then(Value::as_bool) == Some(true)
    );
    if !synthesized || cancel.is_cancelled() {
        auto_outbox.discard();
        remove_auto_voice_root(&artifact_root);
        return AutoVoiceOutcome::TextFallback;
    }
    // Recheck the binding (profile, platform, chat, generation)
    // before any send; a mismatch discards the artifact list whole.
    let expected = (
        profile.to_owned(),
        event.msg.platform.clone(),
        event.route.chat.clone(),
        generation,
    );
    if auto_outbox.binding() != expected {
        auto_outbox.discard();
        remove_auto_voice_root(&artifact_root);
        return AutoVoiceOutcome::TextFallback;
    }
    let Some(adapter) = out.registry.shared(event.msg.platform.as_str()) else {
        auto_outbox.discard();
        remove_auto_voice_root(&artifact_root);
        return AutoVoiceOutcome::TextFallback;
    };
    let caps = adapter.capabilities();
    let limits = adapter.limits();
    let items = auto_outbox.take();
    if items.is_empty() {
        remove_auto_voice_root(&artifact_root);
        return AutoVoiceOutcome::TextFallback;
    }
    // The caption is the whole final text or nothing: anything cut
    // short would duplicate the remainder as visible text.
    let caption = (!caption_text.trim().is_empty()
        && limits.caption > 0
        && caption_units(caption_text, limits.utf16) <= limits.caption)
        .then(|| caption_text.to_owned());
    let anchor = event
        .msg
        .message_id
        .clone()
        .filter(|id| !id.trim().is_empty());
    let platform = event.msg.platform.as_str();
    let mut completed = true;
    let mut first_confirmed = false;
    for (index, item) in items.into_iter().enumerate() {
        if cancel.is_cancelled() {
            completed = false;
            break;
        }
        let Some(file_name) = speech_file_name(&item.name) else {
            completed = false;
            break;
        };
        if item.bytes.is_empty() {
            completed = false;
            break;
        }
        // Native voice only where the item qualifies and the adapter
        // reports it; otherwise the same bytes go as plain media,
        // within that adapter's caption support.
        let voice = item.voice && caps.voice_send;
        if !voice && !caps.media_send {
            completed = false;
            break;
        }
        let message = MediaMessage {
            chat_id: event.route.chat.clone(),
            source: MediaSource::Bytes(item.bytes),
            caption: if index == 0 { caption.clone() } else { None },
            file_name: Some(file_name),
            reply_to: None,
        };
        let obligation = format!("{base_id}:{AUTO_VOICE_SEGMENT}:{index}");
        match out
            .send(
                platform,
                &event.route,
                &obligation,
                anchor.clone(),
                Part::Media(message, voice),
            )
            .await
        {
            Ok(_) => {
                if index == 0 {
                    first_confirmed = true;
                }
            }
            Err(_) => {
                remove_auto_voice_root(&artifact_root);
                return match auto_voice_obligation_state(out, &obligation).await {
                    // Refused before reservation, or settled as refused.
                    Ok(Some(state)) if state != AUTO_VOICE_STATE_FAILED => {
                        AutoVoiceOutcome::Uncertain
                    }
                    Ok(_) => AutoVoiceOutcome::TextFallback,
                    Err(()) => AutoVoiceOutcome::Uncertain,
                };
            }
        }
    }
    remove_auto_voice_root(&artifact_root);
    if !completed {
        return if first_confirmed && caption.is_some() {
            AutoVoiceOutcome::CaptionConfirmed
        } else {
            AutoVoiceOutcome::TextFallback
        };
    }
    if caption.is_some() {
        AutoVoiceOutcome::CaptionConfirmed
    } else {
        AutoVoiceOutcome::VoiceConfirmed
    }
}

/// The chats of one profile. One coordinator owns all these handles; every
/// chat of the profile works on the same ones, and so does every clone.
#[derive(Clone)]
pub struct ChatHandler {
    /// The profile and its enabled platforms.
    pub catalog: Arc<Catalog>,
    /// The process environment as it was at startup.
    pub env: Arc<ProcessEnvSnapshot>,
    /// Shared daemon state.
    pub state: Arc<RuntimeState>,
    /// The profile's durable routes, settings and waiting messages.
    pub mailbox: Mailbox,
    /// The profile's live chats.
    pub live: Arc<busy::Live>,
    /// Pending tool approvals.
    pub requests: Arc<approvals::Requests>,
    /// Durable delivery over the profile's adapters.
    pub out: Outbox,
    /// Set when the daemon begins to shut down.
    pub shutdown: ShutdownReceiver,
    /// Where a command hands an action to the host.
    pub actions: tokio::sync::mpsc::Sender<OperatorAction>,
    /// How many agents of this profile may run at the same time.
    pub permits: Arc<tokio::sync::Semaphore>,
    /// The profile's `state.db`, open while a turn uses it.
    pub store: Arc<worker::StoreCache>,
}

impl ChatHandler {
    /// The chats of the profile `catalog` was built for, with nothing live
    /// yet. Opens the profile's mailbox; what a previous process left in it
    /// is taken up by [`InboundHandler::recover`].
    pub fn new(
        catalog: Arc<Catalog>,
        env: Arc<ProcessEnvSnapshot>,
        state: Arc<RuntimeState>,
        shutdown: ShutdownReceiver,
        actions: tokio::sync::mpsc::Sender<OperatorAction>,
    ) -> Result<Self, String> {
        let profile = &catalog.profile;
        hermes_home::validate_profile_name(&profile.name)
            .map_err(|_| "the profile of the chats has no valid name".to_owned())?;
        let mailbox = Mailbox::open(&profile.home)
            .map_err(|error| format!("the mailbox of the chats cannot be opened: {error}"))?;
        let grace = busy::followup_grace(&isolated_secrets(profile, &env));
        Ok(Self {
            out: Outbox::new(Arc::clone(&catalog.registry), mailbox.clone()),
            catalog,
            env,
            state,
            mailbox,
            live: Arc::new(busy::Live::new(grace)),
            requests: Arc::new(approvals::Requests::new()),
            shutdown,
            actions,
            permits: Arc::new(tokio::sync::Semaphore::new(ACTIVE_CHATS)),
            store: Arc::default(),
        })
    }
}

#[async_trait]
impl InboundHandler for ChatHandler {
    /// Take in a message that came without an event, and run what it starts
    /// to its end. The clone works on the same live chats.
    async fn handle(&self, msg: InboundMessage) {
        match Arc::new(self.clone()).accept(Event::legacy(msg)).await {
            Ok(Some(work)) => work.await,
            Ok(None) => {}
            Err(reason) => {
                eprintln!("hermes-daemon messaging: a message was not accepted: {reason}");
            }
        }
    }

    async fn accept(self: Arc<Self>, event: Event) -> Result<Option<Work>, &'static str> {
        intake::accept_event(self, event).await
    }

    async fn recover(self: Arc<Self>) -> Vec<Work> {
        intake::recover(self).await
    }

    fn owed(self: Arc<Self>) -> Vec<Work> {
        intake::owed(&self)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use hermes_agent::CancellationToken;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, Download, Event, FileKind,
        InboundMessage, Kind, MediaMessage, OutboundMessage, PlatformAdapter, ReceiptId,
        RemoteFile, Route,
    };
    use hermes_store::messaging::Mailbox;
    use hermes_tools::text_to_speech::{
        MAX_SPEECH_ATTACHMENTS_PER_TURN, MAX_SPEECH_BYTES_PER_TURN, SpeechAttachment,
    };

    use super::{
        AutoVoiceOutcome, BoundedSpeechOutbox, VoiceMemo, deliver_speech, echo_voice_transcripts,
        should_auto_voice_reply, strip_speech_directives, synthesize_and_deliver_auto_voice,
        voice_auto_tts_enabled,
    };
    use crate::commands::settings::ChatSettings;
    use crate::delivery::{Outbox, Part};
    use crate::messaging::media::{self, Speech};

    fn attachment(name: &str, bytes: Vec<u8>) -> SpeechAttachment {
        SpeechAttachment {
            name: name.to_owned(),
            path: PathBuf::from(name),
            bytes,
            voice: false,
        }
    }

    #[test]
    fn speech_outbox_is_bounded_and_consumed_once() {
        let outbox = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 7);
        assert_eq!(
            outbox.binding(),
            (
                "default".to_owned(),
                "telegram".to_owned(),
                "chat-1".to_owned(),
                7
            ),
            "the outbox stays bound to its admitted event"
        );
        let sink = outbox.sink();

        sink(vec![attachment("a.ogg", vec![1, 2, 3])]).expect("first batch accepted");
        let taken = outbox.take();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].name, "a.ogg");
        assert!(outbox.take().is_empty(), "the list is consumed once");
        assert!(
            sink(vec![attachment("b.ogg", vec![4])]).is_err(),
            "a consumed outbox refuses further batches"
        );

        let capped = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 8);
        let capped_sink = capped.sink();
        let batch: Vec<SpeechAttachment> = (0..MAX_SPEECH_ATTACHMENTS_PER_TURN)
            .map(|i| attachment(&format!("part{i}.ogg"), vec![0]))
            .collect();
        capped_sink(batch).expect("a full batch at the cap is accepted");
        assert!(
            capped_sink(vec![attachment("overflow.ogg", vec![0])]).is_err(),
            "one attachment past the per-turn cap is refused whole"
        );
        assert_eq!(
            capped.take().len(),
            MAX_SPEECH_ATTACHMENTS_PER_TURN,
            "the refused batch added nothing"
        );

        let bytes_capped = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 9);
        let bytes_sink = bytes_capped.sink();
        bytes_sink(vec![attachment(
            "full.ogg",
            vec![0; MAX_SPEECH_BYTES_PER_TURN - 1],
        )])
        .expect("bytes just under the cap are accepted");
        assert!(
            bytes_sink(vec![attachment("over.ogg", vec![0, 0])]).is_err(),
            "one byte past the per-turn byte cap is refused whole"
        );
        bytes_capped.discard();
        assert!(
            bytes_sink(vec![attachment("late.ogg", vec![0])]).is_err(),
            "a discarded outbox refuses further batches"
        );
        assert!(bytes_capped.take().is_empty(), "discard drops the list");
    }

    // ------------------------------------------------------- speech wire

    #[derive(Debug, Clone, PartialEq)]
    struct SpeechSeen {
        thread: Option<String>,
        chat_id: String,
        reply_to: Option<String>,
        voice: bool,
        file_name: Option<String>,
        bytes: Vec<u8>,
    }

    #[derive(Default)]
    struct SpeechWire {
        sent: Mutex<Vec<SpeechSeen>>,
    }

    #[async_trait]
    impl PlatformAdapter for SpeechWire {
        fn platform(&self) -> &str {
            "telegram"
        }

        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported("telegram", "send"))
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                media_send: true,
                voice_send: true,
                ..AdapterCapabilities::text_only()
            }
        }

        async fn media_to(
            &self,
            route: &Route,
            msg: &MediaMessage,
            voice: bool,
        ) -> Result<ReceiptId, AdapterError> {
            let hermes_gateway::MediaSource::Bytes(bytes) = &msg.source else {
                panic!("only verified bytes are sent");
            };
            let mut sent = self.sent.lock().unwrap();
            sent.push(SpeechSeen {
                thread: route.thread.clone(),
                chat_id: msg.chat_id.clone(),
                reply_to: msg.reply_to.clone(),
                voice,
                file_name: msg.file_name.clone(),
                bytes: bytes.clone(),
            });
            Ok(format!("s{}", sent.len()))
        }
    }

    fn speech_event() -> Event {
        Event {
            msg: InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: "-8".to_owned(),
                user_id: "42".to_owned(),
                text: "say this".to_owned(),
                message_id: Some("m-1".to_owned()),
                timestamp: 1_000.0,
            },
            route: Route {
                chat: "-8".to_owned(),
                kind: Kind::Thread,
                thread: Some("9".to_owned()),
                scope: None,
            },
            event_id: "e-1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    fn speech_item(name: &str, bytes: &[u8], voice: bool) -> SpeechAttachment {
        SpeechAttachment {
            name: name.to_owned(),
            path: PathBuf::from(format!("/profile/cache/audio/{name}")),
            bytes: bytes.to_vec(),
            voice,
        }
    }

    /// Plan 07 S14: a completed turn's speech reaches the original
    /// chat/topic as ordered native voice then plain media, once.
    #[tokio::test]
    async fn speech_delivers_once_on_original_topic() {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let wire = Arc::new(SpeechWire::default());
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        let out = Outbox::new(Arc::new(registry), mailbox);
        let event = speech_event();
        let cancel = CancellationToken::new();

        // Two separate tool invocations export into the one outbox.
        let speech = BoundedSpeechOutbox::new("default", "telegram", "-8", 7);
        let sink = speech.sink();
        sink(vec![speech_item("voice.ogg", b"OggS-opus", true)]).unwrap();
        sink(vec![speech_item("plain.mp3", b"ID3-plain", false)]).unwrap();

        // The answer text drops only the directives of emitted speech.
        let text = "Listen:\n[[audio_as_voice]]\n\
                    MEDIA:/profile/cache/audio/voice.ogg\n\
                    MEDIA:/profile/cache/audio/plain.mp3\n\
                    MEDIA:/elsewhere/other.mp3\nDone.";
        let stripped = strip_speech_directives(text, &speech.pending_media());
        assert!(
            !stripped.contains("/profile/cache/audio/voice.ogg"),
            "{stripped}"
        );
        assert!(
            !stripped.contains("/profile/cache/audio/plain.mp3"),
            "{stripped}"
        );
        assert!(!stripped.contains("[[audio_as_voice]]"), "{stripped}");
        assert!(
            stripped.contains("MEDIA:/elsewhere/other.mp3"),
            "{stripped}"
        );

        deliver_speech(&out, &speech, &event, "default", 7, "urn:turn-1", &cancel)
            .await
            .unwrap();
        let sent = wire.sent.lock().unwrap().clone();
        assert_eq!(sent.len(), 2, "voice then media, in invocation order");
        assert!(sent[0].voice, "verified Ogg goes as a native voice note");
        assert_eq!(sent[0].file_name.as_deref(), Some("voice.ogg"));
        assert_eq!(sent[0].bytes, b"OggS-opus");
        assert!(!sent[1].voice, "plain MP3 goes as ordinary media");
        assert_eq!(sent[1].file_name.as_deref(), Some("plain.mp3"));
        assert_eq!(sent[1].bytes, b"ID3-plain");
        for seen in &sent {
            assert_eq!(seen.chat_id, "-8", "the original chat");
            assert_eq!(seen.thread.as_deref(), Some("9"), "the original topic");
            assert_eq!(seen.reply_to.as_deref(), Some("m-1"), "the reply anchor");
        }

        // A replay settles from the durable rows and sends nothing again.
        let replay = BoundedSpeechOutbox::new("default", "telegram", "-8", 7);
        let sink = replay.sink();
        sink(vec![speech_item("voice.ogg", b"OggS-opus", true)]).unwrap();
        sink(vec![speech_item("plain.mp3", b"ID3-plain", false)]).unwrap();
        deliver_speech(&out, &replay, &event, "default", 7, "urn:turn-1", &cancel)
            .await
            .unwrap();
        assert_eq!(
            wire.sent.lock().unwrap().len(),
            2,
            "no duplicate after replay"
        );

        // A discarded (cancelled or failed) turn delivers nothing.
        let dropped = BoundedSpeechOutbox::new("default", "telegram", "-8", 7);
        dropped.sink()(vec![speech_item("voice.ogg", b"OggS-opus", true)]).unwrap();
        dropped.discard();
        deliver_speech(&out, &dropped, &event, "default", 7, "urn:turn-2", &cancel)
            .await
            .unwrap();
        assert_eq!(
            wire.sent.lock().unwrap().len(),
            2,
            "nothing for a discarded turn"
        );

        // An outbox bound to another turn is refused whole.
        let foreign = BoundedSpeechOutbox::new("default", "telegram", "-8", 8);
        foreign.sink()(vec![speech_item("voice.ogg", b"OggS-opus", true)]).unwrap();
        assert!(
            deliver_speech(&out, &foreign, &event, "default", 7, "urn:turn-3", &cancel)
                .await
                .is_err(),
            "a binding mismatch delivers nothing"
        );
        assert_eq!(wire.sent.lock().unwrap().len(), 2);
        assert!(foreign.take().is_empty(), "the refused list is discarded");
    }

    // ------------------------------------------------- inbound voice (S15)

    /// Verified Ogg bytes a fake adapter hands back for a voice note.
    const VOICE_OGG: &[u8] = b"OggS\x00\x02fake-opus-frame";

    /// One echo a true adapter received: `(thread, chat, text, reply_to)`.
    type EchoSeen = (Option<String>, String, String, Option<String>);

    /// Fake adapter for admitted voice: counts bounded downloads through
    /// the original adapter verb and records every text it is asked to
    /// send (voice transcript echoes).
    #[derive(Default)]
    struct VoiceWire {
        downloads: Mutex<Vec<String>>,
        texts: Mutex<Vec<EchoSeen>>,
    }

    #[async_trait]
    impl PlatformAdapter for VoiceWire {
        fn platform(&self) -> &str {
            "telegram"
        }

        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported("telegram", "send"))
        }

        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            let mut texts = self.texts.lock().unwrap();
            texts.push((
                route.thread.clone(),
                route.chat.clone(),
                msg.text.clone(),
                msg.reply_to.clone(),
            ));
            Ok(format!("t{}", texts.len()))
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                media_send: true,
                voice_send: true,
                ..AdapterCapabilities::text_only()
            }
        }

        async fn download(&self, file: &RemoteFile, _max: usize) -> Result<Download, AdapterError> {
            self.downloads.lock().unwrap().push(file.id.clone());
            Ok(Download {
                bytes: VOICE_OGG.to_vec(),
                mime: "audio/ogg".to_owned(),
            })
        }
    }

    /// Fake speech-to-text over the same seam production uses: records
    /// every transcription call and memoizes each nonblank success.
    struct FakeVoiceSpeech {
        memo: Arc<VoiceMemo>,
        calls: Mutex<Vec<PathBuf>>,
        result: Result<String, String>,
    }

    #[async_trait]
    impl Speech for FakeVoiceSpeech {
        async fn transcribe(&self, path: &std::path::Path) -> Result<String, String> {
            self.calls.lock().unwrap().push(path.to_path_buf());
            if let Ok(text) = &self.result
                && !text.trim().is_empty()
            {
                self.memo.record(path, text);
            }
            self.result.clone()
        }
    }

    fn voice_event(files: Vec<RemoteFile>) -> Event {
        Event {
            msg: InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: "-8".to_owned(),
                user_id: "42".to_owned(),
                text: "please reply to this".to_owned(),
                message_id: Some("m-1".to_owned()),
                timestamp: 1_000.0,
            },
            route: Route {
                chat: "-8".to_owned(),
                kind: Kind::Thread,
                thread: Some("9".to_owned()),
                scope: None,
            },
            event_id: "e-voice".to_owned(),
            files,
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    fn voice_file() -> RemoteFile {
        RemoteFile {
            id: "voice-1".to_owned(),
            kind: FileKind::Voice,
            name: Some("note.ogg".to_owned()),
            mime: Some("audio/ogg".to_owned()),
            size: Some(VOICE_OGG.len() as u64),
        }
    }

    /// Plan 07 S15: an admitted voice note referenced twice reaches the
    /// prompt once — quoted transcript before the caption, over one
    /// download and one transcription — and echoes once on the original
    /// route. A replay of the echo sends nothing again.
    #[tokio::test]
    async fn admitted_voice_reaches_prompt_and_echo_once() {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let wire = Arc::new(VoiceWire::default());
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        let out = Outbox::new(Arc::new(registry), mailbox);
        let memo = Arc::new(VoiceMemo::new());
        let speech = FakeVoiceSpeech {
            memo: Arc::clone(&memo),
            calls: Mutex::new(Vec::new()),
            result: Ok("hello".to_owned()),
        };
        let cancel = CancellationToken::new();

        // The same authorized Ogg clip is referenced twice, with a caption.
        let event = voice_event(vec![voice_file(), voice_file()]);
        let (prompt, images) = media::prepare_with(
            home.path(),
            &event,
            wire.as_ref(),
            Some(&speech as &dyn Speech),
        )
        .await
        .unwrap();
        assert!(images.is_empty(), "{images:?}");
        let quoted = prompt.find("\"hello\"").unwrap_or(usize::MAX);
        let caption = prompt.find("please reply to this").unwrap_or(usize::MAX);
        assert!(
            quoted < caption,
            "transcript quoted before caption: {prompt}"
        );
        assert!(prompt.contains("[User sent audio: "), "{prompt}");
        assert!(
            prompt.contains("cache/messaging"),
            "owned cache path shown: {prompt}"
        );
        assert_eq!(
            prompt.matches("please reply to this").count(),
            1,
            "caption exactly once: {prompt}"
        );
        assert_eq!(
            prompt.matches("\"hello\"").count(),
            1,
            "transcript quoted once: {prompt}"
        );
        assert_eq!(
            wire.downloads.lock().unwrap().as_slice(),
            ["voice-1"],
            "one bounded download for the twice-referenced clip"
        );
        assert_eq!(
            speech.calls.lock().unwrap().len(),
            1,
            "one transcription upload"
        );

        echo_voice_transcripts(&out, &event, "urn:voice-turn-1", &memo, &cancel)
            .await
            .unwrap();
        {
            let texts = wire.texts.lock().unwrap();
            assert_eq!(texts.len(), 1, "exactly one echo: {texts:?}");
            assert_eq!(texts[0].2, "hello", "the echo carries the transcript");
            assert_eq!(
                texts[0].3.as_deref(),
                Some("m-1"),
                "the echo quotes the original message on its route"
            );
            assert_eq!(texts[0].1, "-8", "the echo goes to the original chat");
            assert_eq!(
                texts[0].0.as_deref(),
                Some("9"),
                "the echo goes to the original topic"
            );
        }

        // A replay settles from the durable row: no new echo, download or
        // transcription.
        echo_voice_transcripts(&out, &event, "urn:voice-turn-1", &memo, &cancel)
            .await
            .unwrap();
        assert_eq!(wire.texts.lock().unwrap().len(), 1, "no duplicate echo");
        assert_eq!(
            wire.downloads.lock().unwrap().len(),
            1,
            "no new download on replay"
        );
        assert_eq!(
            speech.calls.lock().unwrap().len(),
            1,
            "no new transcription on replay"
        );
    }

    /// Plan 07 S15: a provider failure preserves the cached audio and the
    /// caption behind a neutral note, echoes nothing, and never leaks the
    /// provider's error text into the prompt.
    #[tokio::test]
    async fn voice_stt_failure_keeps_audio_and_caption() {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let wire = Arc::new(VoiceWire::default());
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        let out = Outbox::new(Arc::new(registry), mailbox);
        let memo = Arc::new(VoiceMemo::new());
        let speech = FakeVoiceSpeech {
            memo: Arc::clone(&memo),
            calls: Mutex::new(Vec::new()),
            result: Err("vendor exploded vendor-secret-body".to_owned()),
        };
        let cancel = CancellationToken::new();

        let event = voice_event(vec![voice_file()]);
        let (prompt, images) = media::prepare_with(
            home.path(),
            &event,
            wire.as_ref(),
            Some(&speech as &dyn Speech),
        )
        .await
        .unwrap();
        assert!(images.is_empty(), "{images:?}");
        assert!(
            prompt.contains("[voice message could not be transcribed automatically; "),
            "neutral failure note: {prompt}"
        );
        assert!(
            prompt.contains("saved at "),
            "marker names the cache file: {prompt}"
        );
        assert_eq!(
            prompt.matches("please reply to this").count(),
            1,
            "caption preserved once: {prompt}"
        );
        assert!(
            !prompt.contains("vendor-secret-body") && !prompt.contains("vendor exploded"),
            "provider error text never reaches the prompt: {prompt}"
        );
        assert_eq!(
            speech.calls.lock().unwrap().len(),
            1,
            "one attempted upload"
        );
        assert!(memo.transcripts().is_empty(), "no transcript memoized");

        // The downloaded audio stays in the owned messaging cache.
        let cached = prompt
            .split("saved at ")
            .nth(1)
            .and_then(|rest| rest.split(']').next())
            .map(str::trim)
            .unwrap();
        let bytes = std::fs::read(cached).unwrap();
        assert!(
            bytes.starts_with(b"OggS"),
            "typed media reference kept on disk"
        );

        echo_voice_transcripts(&out, &event, "urn:voice-turn-2", &memo, &cancel)
            .await
            .unwrap();
        assert!(
            wire.texts.lock().unwrap().is_empty(),
            "no echo on transcription failure"
        );
    }

    // ------------------------------------ passive local fallback (S18b)

    /// Counting fake STT provider: records every call, then answers
    /// with the canned result. No transport, no network.
    struct CountingStt {
        name: &'static str,
        calls: Arc<Mutex<usize>>,
        answer: Result<String, String>,
    }

    #[async_trait]
    impl hermes_media::SttProvider for CountingStt {
        fn name(&self) -> &str {
            self.name
        }

        async fn transcribe(
            &self,
            _audio: &hermes_media::AudioUpload,
            _opts: &hermes_media::SttOptions,
        ) -> hermes_media::Result<hermes_media::Transcript> {
            *self.calls.lock().unwrap() += 1;
            match &self.answer {
                Ok(text) => Ok(hermes_media::Transcript {
                    text: text.clone(),
                    language: None,
                    provider: self.name.to_owned(),
                    model: String::new(),
                }),
                Err(detail) => Err(hermes_media::MediaError::Transport {
                    provider: self.name.to_owned(),
                    detail: detail.clone(),
                }),
            }
        }
    }

    /// Plan 07 S18b: a failed cloud transcription retries the same
    /// clip once with an already-ready local provider — transcript
    /// memoized once, cloud never asked a second time. With no ready
    /// local the neutral failure stands after one attempt; a failed
    /// local selection never falls through to cloud; disabled STT
    /// refuses at resolution before any provider is touched.
    #[tokio::test]
    async fn failed_cloud_uses_local_once_only_if_already_available() {
        use hermes_agent::turn_factory::speech::ResolvedStt;
        use hermes_media::stt_prepare::SttPrepOptions;

        let home = tempfile::tempdir().unwrap();
        let clip = home.path().join("clip.ogg");
        std::fs::write(&clip, VOICE_OGG).unwrap();

        // Cloud fails once; the ready local answers. No second cloud
        // request, exactly one local attempt, one memoized transcript.
        let cloud_calls = Arc::new(Mutex::new(0));
        let local_calls = Arc::new(Mutex::new(0));
        let cloud = ResolvedStt {
            provider: Arc::new(CountingStt {
                name: "groq",
                calls: Arc::clone(&cloud_calls),
                answer: Err("vendor exploded".to_owned()),
            }),
            options: hermes_media::SttOptions::default(),
            prep: SttPrepOptions {
                cloud: true,
                trim_silence: false,
                ..SttPrepOptions::default()
            },
        };
        let local = ResolvedStt {
            provider: Arc::new(CountingStt {
                name: "local_command",
                calls: Arc::clone(&local_calls),
                answer: Ok("local fallback transcript".to_owned()),
            }),
            options: hermes_media::SttOptions::default(),
            prep: SttPrepOptions {
                cloud: false,
                ..SttPrepOptions::default()
            },
        };
        let speech = super::ResolvedVoiceSpeech {
            resolved: Arc::new(cloud),
            fallback: Some(Arc::new(local)),
            ffmpeg: hermes_media::ffmpeg::Ffmpeg::default(),
            memo: Arc::new(VoiceMemo::new()),
        };
        let text = speech.transcribe(&clip).await.unwrap();
        assert_eq!(text, "local fallback transcript");
        assert_eq!(
            *cloud_calls.lock().unwrap(),
            1,
            "cloud tried once, never retried after the local fallback"
        );
        assert_eq!(
            *local_calls.lock().unwrap(),
            1,
            "the already-ready local was tried once"
        );
        assert_eq!(
            speech.memo().transcripts().len(),
            1,
            "one memoized transcript"
        );
        assert_eq!(
            speech.memo().transcripts()[0].transcript,
            "local fallback transcript"
        );
        // The echo stays single: recording the same clip again (the
        // memo's own dedup) adds nothing.
        speech.memo().record(&clip, "local fallback transcript");
        assert_eq!(speech.memo().transcripts().len(), 1, "no duplicate echo");

        // No ready local: one failed attempt, then the neutral failure
        // words, with nothing memoized.
        let lone_calls = Arc::new(Mutex::new(0));
        let speech = super::ResolvedVoiceSpeech {
            resolved: Arc::new(ResolvedStt {
                provider: Arc::new(CountingStt {
                    name: "local_command",
                    calls: Arc::clone(&lone_calls),
                    answer: Err("vendor exploded".to_owned()),
                }),
                options: hermes_media::SttOptions::default(),
                prep: SttPrepOptions {
                    cloud: false,
                    ..SttPrepOptions::default()
                },
            }),
            fallback: None,
            ffmpeg: hermes_media::ffmpeg::Ffmpeg::default(),
            memo: Arc::new(VoiceMemo::new()),
        };
        let error = speech.transcribe(&clip).await.unwrap_err();
        assert_eq!(error, "transcription failed");
        assert_eq!(
            *lone_calls.lock().unwrap(),
            1,
            "one local attempt; cloud never follows a local selection"
        );
        assert!(speech.memo().transcripts().is_empty());

        // Disabled STT refuses at resolution before either provider
        // could be touched.
        let home = tempfile::tempdir().unwrap();
        let disabled = super::resolve_voice_speech(
            home.path(),
            &serde_json::json!({"stt": {"enabled": false}}),
            &hermes_agent::turn_factory::ProfileSecrets::default(),
        )
        .await;
        match disabled {
            Ok(_) => panic!("disabled STT must refuse resolution"),
            Err(message) => assert!(message.contains("disabled"), "{message}"),
        }
        assert_eq!(
            *cloud_calls.lock().unwrap(),
            1,
            "disabled resolution called nothing"
        );
        assert_eq!(*local_calls.lock().unwrap(), 1);
    }

    // --------------------------------------------- automatic voice (S15b)

    /// One Ogg Opus page (OpusHead) a fake provider can return.
    fn fake_opus() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.push(1);
        packet.push(1);
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&48_000u32.to_le_bytes());
        packet.extend_from_slice(&0i16.to_le_bytes());
        packet.push(0);
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS\x00\x02");
        page.extend_from_slice(&[0u8; 8]);
        page.extend_from_slice(&1u32.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(1);
        page.push(packet.len() as u8);
        page.extend_from_slice(&packet);
        page
    }

    /// How the fake auto-reply adapter answers its next media call.
    #[derive(Clone, Copy)]
    enum AutoStep {
        Ok,
        /// The provider definitely refused: the durable row is `failed`.
        Refuse,
        /// The provider answered unreadably: the row is `uncertain`.
        Garble,
    }

    /// One media send a fake adapter received.
    #[derive(Debug, Clone, PartialEq)]
    struct AutoMedia {
        voice: bool,
        caption: Option<String>,
        file_name: Option<String>,
    }

    /// Fake Telegram adapter for automatic voice replies: records texts
    /// and media (with captions) and answers media calls from a script.
    #[derive(Default)]
    struct AutoWire {
        texts: Mutex<Vec<String>>,
        medias: Mutex<Vec<AutoMedia>>,
        script: Mutex<std::collections::VecDeque<AutoStep>>,
    }

    #[async_trait]
    impl PlatformAdapter for AutoWire {
        fn platform(&self) -> &str {
            "telegram"
        }

        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported("telegram", "send"))
        }

        async fn send_to(
            &self,
            _route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            let mut texts = self.texts.lock().unwrap();
            texts.push(msg.text.clone());
            Ok(format!("text{}", texts.len()))
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                media_send: true,
                voice_send: true,
                ..AdapterCapabilities::text_only()
            }
        }

        fn limits(&self) -> hermes_gateway::Limits {
            hermes_gateway::Limits {
                text: 4096,
                caption: 1024,
                utf16: true,
                max_parts: None,
            }
        }

        async fn media_to(
            &self,
            _route: &Route,
            msg: &MediaMessage,
            voice: bool,
        ) -> Result<ReceiptId, AdapterError> {
            self.medias.lock().unwrap().push(AutoMedia {
                voice,
                caption: msg.caption.clone(),
                file_name: msg.file_name.clone(),
            });
            match self
                .script
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(AutoStep::Ok)
            {
                AutoStep::Ok => Ok(format!("m{}", self.medias.lock().unwrap().len())),
                AutoStep::Refuse => Err(AdapterError::Platform {
                    platform: "telegram".to_owned(),
                    message: "HTTP 400: Bad Request".to_owned(),
                }),
                AutoStep::Garble => Err(AdapterError::Malformed {
                    platform: "telegram".to_owned(),
                    detail: "not json".to_owned(),
                }),
            }
        }
    }

    /// Fake TTS provider counting its synthesis calls; returns one Ogg
    /// Opus page per chunk, or fails every call when `fail` is set.
    struct FakeAutoTts {
        requests: Arc<Mutex<Vec<String>>>,
        fail: bool,
    }

    #[async_trait]
    impl hermes_media::TtsProvider for FakeAutoTts {
        fn name(&self) -> &str {
            "fake"
        }

        async fn synthesize(
            &self,
            req: &hermes_media::TtsRequest,
        ) -> hermes_media::Result<hermes_media::TtsResult> {
            self.requests.lock().unwrap().push(req.text.clone());
            if self.fail {
                return Err(hermes_media::MediaError::InvalidArgument(
                    "fake synthesis failure".to_owned(),
                ));
            }
            Ok(hermes_media::TtsResult {
                audio: fake_opus(),
                format: "ogg".to_owned(),
                provider: "fake".to_owned(),
                model: "fake-model".to_owned(),
            })
        }
    }

    /// A `text_to_speech` config over the fake provider, rooted at the
    /// profile `cache/audio` of `home`, with no chat sink attached: the
    /// automatic-reply path binds its own bounded outbox.
    fn auto_cfg(
        home: &std::path::Path,
        fake: Arc<FakeAutoTts>,
    ) -> hermes_tools::text_to_speech::TtsToolConfig {
        use hermes_tools::text_to_speech::TtsResolveFuture;
        let resolve: Arc<dyn Fn() -> TtsResolveFuture + Send + Sync> = Arc::new(move || {
            let fake = fake.clone();
            Box::pin(async move {
                Ok(hermes_tools::text_to_speech::TtsEngine {
                    provider: fake,
                    speed: None,
                    wants_native_opus: true,
                    voice_opt_in: true,
                    prompt_overhead: 0,
                    preferred_format: None,
                })
            })
        });
        hermes_tools::text_to_speech::TtsToolConfig {
            audio_root: home.join("cache").join("audio"),
            platform: "telegram".to_owned(),
            tts: serde_json::json!({}),
            elevenlabs: false,
            resolve,
            find_voices: None,
            speech_sink: None,
        }
    }

    /// The worker's text rule after an automatic voice attempt: a
    /// confirmed caption and an uncertain receipt send no text, every
    /// other outcome sends the final text once.
    async fn send_fallback_text(
        out: &Outbox,
        event: &Event,
        base_id: &str,
        outcome: AutoVoiceOutcome,
        text: &str,
    ) {
        if matches!(
            outcome,
            AutoVoiceOutcome::TextFallback | AutoVoiceOutcome::VoiceConfirmed
        ) {
            out.send(
                event.msg.platform.as_str(),
                &event.route,
                &format!("{base_id}:final:0"),
                event.msg.message_id.clone(),
                Part::Text(text.to_owned()),
            )
            .await
            .unwrap();
        }
    }

    /// Plan 07 S15b: automatic voice replies fire only for an admitted
    /// voice input with a successful turn, nonempty text and no explicit
    /// media — with `voice.auto_tts` on, exactly one audio reply goes
    /// out; text-only, explicit media, off and failed turns synthesize
    /// nothing. A per-chat `/voice off` beats the config, and `/voice
    /// on` beats a missing config.
    #[tokio::test]
    async fn voice_auto_tts_only_for_voice_without_media() {
        struct Case {
            config: serde_json::Value,
            settings: &'static str,
            voice: bool,
            succeeded: bool,
            explicit_media: bool,
            expect_tts: usize,
        }
        let on = serde_json::json!({"voice": {"auto_tts": true}});
        let off = serde_json::json!({"voice": {"auto_tts": false}});
        let unset = serde_json::json!({});
        let cases = [
            // Admitted voice + successful turn + text + no media: one reply.
            Case {
                config: on.clone(),
                settings: "{}",
                voice: true,
                succeeded: true,
                explicit_media: false,
                expect_tts: 1,
            },
            // Text-only input: no synthesis.
            Case {
                config: on.clone(),
                settings: "{}",
                voice: false,
                succeeded: true,
                explicit_media: false,
                expect_tts: 0,
            },
            // Explicit media in the turn: no synthesis.
            Case {
                config: on.clone(),
                settings: "{}",
                voice: true,
                succeeded: true,
                explicit_media: true,
                expect_tts: 0,
            },
            // Config off, and unset (the false default): no synthesis.
            Case {
                config: off.clone(),
                settings: "{}",
                voice: true,
                succeeded: true,
                explicit_media: false,
                expect_tts: 0,
            },
            Case {
                config: unset.clone(),
                settings: "{}",
                voice: true,
                succeeded: true,
                explicit_media: false,
                expect_tts: 0,
            },
            // Failed turn: no synthesis.
            Case {
                config: on.clone(),
                settings: "{}",
                voice: true,
                succeeded: false,
                explicit_media: false,
                expect_tts: 0,
            },
            // Per-chat /voice off beats the config; /voice on beats a
            // missing config.
            Case {
                config: on.clone(),
                settings: r#"{"voice":"off"}"#,
                voice: true,
                succeeded: true,
                explicit_media: false,
                expect_tts: 0,
            },
            Case {
                config: unset,
                settings: r#"{"voice":"voice_only"}"#,
                voice: true,
                succeeded: true,
                explicit_media: false,
                expect_tts: 1,
            },
        ];
        for (index, case) in cases.into_iter().enumerate() {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: false,
            });
            let final_text = "Here is the reply.";
            let event = if case.voice {
                voice_event(vec![voice_file()])
            } else {
                voice_event(Vec::new())
            };
            let settings = ChatSettings::parse(case.settings).unwrap();
            let enabled = voice_auto_tts_enabled(&case.config, &settings);
            let admitted_voice = super::event_has_voice_audio(&event);
            let cancel = CancellationToken::new();
            if should_auto_voice_reply(
                enabled,
                admitted_voice,
                case.succeeded,
                final_text,
                case.explicit_media,
            ) {
                let outcome = synthesize_and_deliver_auto_voice(
                    &out,
                    &event,
                    "default",
                    7,
                    "urn:auto-case",
                    &cancel,
                    auto_cfg(home.path(), fake.clone()),
                    final_text,
                    final_text,
                )
                .await;
                send_fallback_text(&out, &event, "urn:auto-case", outcome, final_text).await;
            }
            assert_eq!(
                fake.requests.lock().unwrap().len(),
                case.expect_tts,
                "case {index}: synthesis calls"
            );
            assert_eq!(
                wire.medias.lock().unwrap().len(),
                case.expect_tts,
                "case {index}: exactly one audio reply for the voice case, none otherwise"
            );
            if case.expect_tts == 1 {
                assert!(
                    wire.texts.lock().unwrap().is_empty(),
                    "case {index}: the confirmed caption suppresses duplicate text"
                );
                assert!(
                    wire.medias.lock().unwrap()[0].voice,
                    "case {index}: the audio reply is a voice note"
                );
            }
        }
    }

    /// Plan 07 S15b: the first successful Telegram voice send carries
    /// the final text as a caption of at most 1024 units and suppresses
    /// the duplicate text; a definite voice failure, a synthesis failure
    /// or text too long for a caption sends the text once; an uncertain
    /// receipt is neither resent as media nor duplicated as text.
    #[tokio::test]
    async fn voice_reply_caption_preserves_text_on_failure() {
        // -- Short text: caption confirmed, duplicate text suppressed.
        {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: false,
            });
            let event = voice_event(vec![voice_file()]);
            let text = "Here is the reply.";
            let cancel = CancellationToken::new();
            let outcome = synthesize_and_deliver_auto_voice(
                &out,
                &event,
                "default",
                7,
                "urn:caption-ok",
                &cancel,
                auto_cfg(home.path(), fake),
                text,
                text,
            )
            .await;
            assert_eq!(outcome, AutoVoiceOutcome::CaptionConfirmed);
            send_fallback_text(&out, &event, "urn:caption-ok", outcome, text).await;
            let medias = wire.medias.lock().unwrap().clone();
            assert_eq!(medias.len(), 1, "one voice send: {medias:?}");
            assert!(medias[0].voice, "sent as a voice note");
            assert_eq!(
                medias[0].caption.as_deref(),
                Some(text),
                "the first voice send carries the final text"
            );
            assert!(
                medias[0].caption.as_ref().unwrap().encode_utf16().count() <= 1024,
                "caption fits the 1024-unit adapter limit"
            );
            assert!(
                wire.texts.lock().unwrap().is_empty(),
                "no duplicate final text after a confirmed caption"
            );
            let audio_root = home.path().join("cache").join("audio");
            let leftover = std::fs::read_dir(&audio_root)
                .map(|entries| {
                    entries
                        .filter_map(Result::ok)
                        .filter(|entry| {
                            entry
                                .file_name()
                                .to_string_lossy()
                                .starts_with("auto-reply-")
                        })
                        .count()
                })
                .unwrap_or(0);
            assert_eq!(leftover, 0, "the turn artifact directory expired");
        }

        // -- Long text: voice goes out captionless, text follows once.
        {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: false,
            });
            let event = voice_event(vec![voice_file()]);
            let text = "word ".repeat(400);
            let cancel = CancellationToken::new();
            let outcome = synthesize_and_deliver_auto_voice(
                &out,
                &event,
                "default",
                7,
                "urn:caption-long",
                &cancel,
                auto_cfg(home.path(), fake),
                &text,
                &text,
            )
            .await;
            assert_eq!(outcome, AutoVoiceOutcome::VoiceConfirmed, "{text:.40}");
            send_fallback_text(&out, &event, "urn:caption-long", outcome, &text).await;
            let medias = wire.medias.lock().unwrap().clone();
            assert_eq!(medias.len(), 1, "the voice reply still goes out");
            assert_eq!(medias[0].caption, None, "no over-limit caption");
            assert_eq!(
                wire.texts.lock().unwrap().as_slice(),
                [text.as_str()],
                "the long text is sent once"
            );
        }

        // -- Definite delivery failure: text once, no second media try.
        {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            wire.script.lock().unwrap().push_back(AutoStep::Refuse);
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: false,
            });
            let event = voice_event(vec![voice_file()]);
            let text = "Here is the reply.";
            let cancel = CancellationToken::new();
            let outcome = synthesize_and_deliver_auto_voice(
                &out,
                &event,
                "default",
                7,
                "urn:caption-refused",
                &cancel,
                auto_cfg(home.path(), fake),
                text,
                text,
            )
            .await;
            assert_eq!(outcome, AutoVoiceOutcome::TextFallback);
            send_fallback_text(&out, &event, "urn:caption-refused", outcome, text).await;
            assert_eq!(
                wire.medias.lock().unwrap().len(),
                1,
                "one refused attempt, never resent as media"
            );
            assert_eq!(
                wire.texts.lock().unwrap().as_slice(),
                [text],
                "fallback text sent once"
            );
        }

        // -- Uncertain receipt: the ledger owns it; nothing duplicates.
        {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            wire.script.lock().unwrap().push_back(AutoStep::Garble);
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: false,
            });
            let event = voice_event(vec![voice_file()]);
            let text = "Here is the reply.";
            let cancel = CancellationToken::new();
            let outcome = synthesize_and_deliver_auto_voice(
                &out,
                &event,
                "default",
                7,
                "urn:caption-uncertain",
                &cancel,
                auto_cfg(home.path(), fake),
                text,
                text,
            )
            .await;
            assert_eq!(outcome, AutoVoiceOutcome::Uncertain);
            send_fallback_text(&out, &event, "urn:caption-uncertain", outcome, text).await;
            assert_eq!(
                wire.medias.lock().unwrap().len(),
                1,
                "one uncertain attempt, never resent as media"
            );
            assert!(
                wire.texts.lock().unwrap().is_empty(),
                "no duplicate text on an uncertain receipt"
            );
        }

        // -- Synthesis failure: no media, text once.
        {
            let home = tempfile::tempdir().unwrap();
            let mailbox = Mailbox::open(home.path()).unwrap();
            let wire = Arc::new(AutoWire::default());
            let mut registry = AdapterRegistry::new();
            registry.register_shared(wire.clone()).unwrap();
            let out = Outbox::new(Arc::new(registry), mailbox);
            let fake = Arc::new(FakeAutoTts {
                requests: Arc::new(Mutex::new(Vec::new())),
                fail: true,
            });
            let event = voice_event(vec![voice_file()]);
            let text = "Here is the reply.";
            let cancel = CancellationToken::new();
            let outcome = synthesize_and_deliver_auto_voice(
                &out,
                &event,
                "default",
                7,
                "urn:caption-synth-fail",
                &cancel,
                auto_cfg(home.path(), fake.clone()),
                text,
                text,
            )
            .await;
            assert_eq!(outcome, AutoVoiceOutcome::TextFallback);
            assert_eq!(
                fake.requests.lock().unwrap().len(),
                1,
                "synthesis was attempted once"
            );
            send_fallback_text(&out, &event, "urn:caption-synth-fail", outcome, text).await;
            assert!(
                wire.medias.lock().unwrap().is_empty(),
                "no media on synthesis failure"
            );
            assert_eq!(
                wire.texts.lock().unwrap().as_slice(),
                [text],
                "fallback text sent once"
            );
        }
    }

    // ------------------------------------------ vertical fixture (S21)

    /// Plan 07 S21: the offline vertical acceptance fixture. A real
    /// [`ChatHandler`] worker (the plan-01 rig, rebuilt here over a
    /// real Telegram adapter) takes an admitted Telegram voice note
    /// through the real adapter download route, loopback STT, the
    /// scripted model calling `text_to_speech` through the turn's
    /// actual tool registry, loopback TTS returning Ogg Opus, and one
    /// ledgered `sendVoice` on the original topic. A replay and an
    /// unauthorized sender add no calls. A second event whose TTS
    /// answers an undecodable WAV (the converter cannot succeed on it
    /// anywhere) falls back to `sendDocument`, never a second voice.
    use std::collections::{BTreeMap, HashSet};

    use axum::extract::State;
    use axum::http::header;
    use axum::response::IntoResponse;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::admission::PlatformAdmission;
    use serde_json::json;

    use super::ChatHandler;
    use crate::InboundHandler as _;
    use crate::chat_access::{DmRule, ReplyMode};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Binding, Catalog};
    use crate::state::RuntimeState;

    const S21_USER: &str = "71";
    const S21_STRANGER: &str = "99";
    const S21_TRANSCRIPT: &str = "hello spoken words";
    const S21_SPOKEN: &str = "Here is the spoken reply.";
    const S21_FINAL: &str = "Here is the written answer.";

    /// RIFF/WAVE magic over a truncated `fmt ` chunk: the speech
    /// sniff sees WAV, but no demuxer can open the stream, so no
    /// converter can turn it into Opus — with or without native
    /// tooling on the host.
    fn s21_invalid_wav() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes
    }

    async fn s21_serve(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        base
    }

    // ---------------------------------------------------- scripted model

    enum S21Step {
        Say(&'static str),
        Call(&'static str, serde_json::Value),
    }

    #[derive(Default)]
    struct S21Model {
        script: Mutex<std::collections::VecDeque<S21Step>>,
        requests: Mutex<Vec<serde_json::Value>>,
        seen: Mutex<Vec<String>>,
    }

    async fn s21_answer(
        State(model): State<Arc<S21Model>>,
        body: String,
    ) -> axum::response::Response {
        let request: serde_json::Value = serde_json::from_str(&body).unwrap();
        model.requests.lock().unwrap().push(request.clone());
        let rows = request["messages"].as_array().unwrap();
        let asked = rows.iter().rfind(|row| row["role"] == "user").unwrap();
        let asked = asked["content"].as_str().unwrap_or_default().to_owned();
        model.seen.lock().unwrap().push(asked);
        let step = model.script.lock().unwrap().pop_front();
        let (mut message, reason) = match step {
            Some(S21Step::Say(text)) => (json!({"content": text}), "stop"),
            Some(S21Step::Call(name, args)) => {
                let function = json!({"name": name, "arguments": args.to_string()});
                let call =
                    json!({"index": 0, "id": "c1", "type": "function", "function": function});
                (json!({"tool_calls": [call]}), "tool_calls")
            }
            None => (json!({"content": "unscripted"}), "stop"),
        };
        if request["stream"] != true {
            message["role"] = json!("assistant");
            let body = json!({"choices": [{"message": message, "finish_reason": reason}]});
            return axum::Json(body).into_response();
        }
        let delta = json!({"choices": [{"delta": message}]});
        let finish = json!({"choices": [{"delta": {}, "finish_reason": reason}]});
        let body = format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n");
        ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    }

    impl S21Model {
        async fn serve(script: Vec<S21Step>) -> (Arc<Self>, String) {
            let model = Arc::new(Self {
                script: Mutex::new(script.into()),
                ..Self::default()
            });
            let app = axum::Router::new()
                .fallback(s21_answer)
                .with_state(Arc::clone(&model));
            let base = s21_serve(app).await;
            (model, format!("{base}/v1"))
        }

        fn tool_payload(&self, ordinal: usize) -> serde_json::Value {
            let requests = self.requests.lock().unwrap();
            let mut contents: Vec<serde_json::Value> = Vec::new();
            for request in requests.iter() {
                let Some(rows) = request["messages"].as_array() else {
                    continue;
                };
                for row in rows {
                    if row["role"] == "tool" {
                        contents.push(row["content"].clone());
                    }
                }
            }
            // Later turns in this session replay earlier tool rows in
            // their history; identical payloads are one result.
            let mut unique: Vec<serde_json::Value> = Vec::new();
            for content in &contents {
                if !unique.contains(content) {
                    unique.push(content.clone());
                }
            }
            let content = unique
                .get(ordinal)
                .unwrap_or_else(|| panic!("no tool result at ordinal {ordinal} in {unique:?}"));
            // The agent wraps the handler payload as
            // `{"content": …, "is_error": …}`; unwrap one level when
            // the inner value is the payload object itself.
            fn unwrap(value: &serde_json::Value) -> serde_json::Value {
                match value {
                    serde_json::Value::String(text) => match serde_json::from_str(text) {
                        Ok(parsed) => unwrap(&parsed),
                        Err(_) => json!({"raw": text}),
                    },
                    serde_json::Value::Object(_) if value.get("success").is_none() => {
                        match value.get("content") {
                            Some(inner) => unwrap(inner),
                            None => value.clone(),
                        }
                    }
                    other => other.clone(),
                }
            }
            unwrap(content)
        }
    }
    // ------------------------------------------------------- loopback stubs

    #[derive(Default)]
    struct S21Stt {
        paths: Mutex<Vec<String>>,
    }

    async fn s21_stt(
        State(stub): State<Arc<S21Stt>>,
        uri: axum::http::Uri,
        _body: axum::body::Bytes,
    ) -> axum::response::Response {
        stub.paths.lock().unwrap().push(uri.path().to_owned());
        axum::Json(json!({"text": S21_TRANSCRIPT, "language": "en"})).into_response()
    }

    struct S21Tts {
        inputs: Mutex<Vec<String>>,
        wav: Mutex<bool>,
    }

    impl Default for S21Tts {
        fn default() -> Self {
            Self {
                inputs: Mutex::new(Vec::new()),
                wav: Mutex::new(false),
            }
        }
    }

    async fn s21_tts(
        State(stub): State<Arc<S21Tts>>,
        axum::Json(body): axum::Json<serde_json::Value>,
    ) -> axum::response::Response {
        stub.inputs
            .lock()
            .unwrap()
            .push(body["input"].as_str().unwrap_or_default().to_owned());
        if *stub.wav.lock().unwrap() {
            ([(header::CONTENT_TYPE, "audio/wav")], s21_invalid_wav()).into_response()
        } else {
            ([(header::CONTENT_TYPE, "audio/ogg")], fake_opus()).into_response()
        }
    }

    #[derive(Default)]
    struct S21Telegram {
        methods: Mutex<Vec<String>>,
        texts: Mutex<Vec<String>>,
        get_files: Mutex<Vec<String>>,
        file_gets: Mutex<usize>,
        voice_bodies: Mutex<Vec<Vec<u8>>>,
        document_bodies: Mutex<Vec<Vec<u8>>>,
        audio_bodies: Mutex<Vec<Vec<u8>>>,
    }

    fn s21_ok() -> axum::response::Response {
        axum::Json(json!({"ok": true, "result": {"message_id": 9201}})).into_response()
    }

    async fn s21_telegram(
        State(stub): State<Arc<S21Telegram>>,
        uri: axum::http::Uri,
        body: axum::body::Bytes,
    ) -> axum::response::Response {
        let path = uri.path().to_owned();
        let method = path.rsplit('/').next().unwrap_or_default().to_owned();
        stub.methods.lock().unwrap().push(method.clone());
        if path.contains("/file/bot") {
            *stub.file_gets.lock().unwrap() += 1;
            return ([(header::CONTENT_TYPE, "audio/ogg")], fake_opus()).into_response();
        }
        match method.as_str() {
            "getFile" => {
                let request: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let file_id = request["file_id"].as_str().unwrap_or_default().to_owned();
                stub.get_files.lock().unwrap().push(file_id.clone());
                axum::Json(json!({
                    "ok": true,
                    "result": {
                        "file_id": file_id,
                        "file_size": fake_opus().len(),
                        "file_path": "voice/note.ogg"
                    }
                }))
                .into_response()
            }
            "sendMessage" => {
                let request: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                stub.texts
                    .lock()
                    .unwrap()
                    .push(request["text"].as_str().unwrap_or_default().to_owned());
                s21_ok()
            }
            "sendVoice" => {
                stub.voice_bodies.lock().unwrap().push(body.to_vec());
                s21_ok()
            }
            "sendDocument" => {
                stub.document_bodies.lock().unwrap().push(body.to_vec());
                s21_ok()
            }
            "sendAudio" => {
                stub.audio_bodies.lock().unwrap().push(body.to_vec());
                s21_ok()
            }
            _ => s21_ok(),
        }
    }

    // ------------------------------------------------------------ rig

    struct S21Rig {
        _home: tempfile::TempDir,
        chats: Arc<ChatHandler>,
        _stop: crate::ShutdownSender,
        _host: tokio::sync::mpsc::Receiver<crate::commands::OperatorAction>,
        telegram: Arc<S21Telegram>,
        stt: Arc<S21Stt>,
        tts: Arc<S21Tts>,
        model: Arc<S21Model>,
    }

    fn s21_voice_event(id: &str, message_id: &str, user: &str, caption: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: "-8".to_owned(),
            user_id: user.to_owned(),
            text: caption.to_owned(),
            message_id: Some(message_id.to_owned()),
            timestamp: 1_000.0,
        });
        event.event_id = id.to_owned();
        event.route.kind = Kind::Thread;
        event.route.thread = Some("9".to_owned());
        event.files = vec![RemoteFile {
            id: "voice-1".to_owned(),
            kind: FileKind::Voice,
            name: Some("note.ogg".to_owned()),
            mime: Some("audio/ogg".to_owned()),
            size: Some(fake_opus().len() as u64),
        }];
        event
    }

    async fn s21_take(rig: &S21Rig, event: Event) {
        let accepted = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            Arc::clone(&rig.chats).accept(event),
        )
        .await
        .expect("accepting does not wait");
        let work = accepted.expect("accept ok").expect("work to do");
        tokio::time::timeout(std::time::Duration::from_secs(60), tokio::spawn(work))
            .await
            .expect("the work ends")
            .expect("the work lives");
    }
    async fn s21_rig(script: Vec<S21Step>) -> S21Rig {
        let (model, model_base) = S21Model::serve(script).await;
        let stt = Arc::new(S21Stt::default());
        let stt_base = s21_serve(
            axum::Router::new()
                .fallback(s21_stt)
                .with_state(Arc::clone(&stt)),
        )
        .await;
        let tts = Arc::new(S21Tts::default());
        let tts_base = s21_serve(
            axum::Router::new()
                .fallback(s21_tts)
                .with_state(Arc::clone(&tts)),
        )
        .await;
        let telegram = Arc::new(S21Telegram::default());
        let telegram_base = s21_serve(
            axum::Router::new()
                .fallback(s21_telegram)
                .with_state(Arc::clone(&telegram)),
        )
        .await;

        let home = tempfile::tempdir().unwrap();
        let config = format!(
            "stt:\n  provider: openai\n  cloud_trim_silence: false\n  openai:\n    base_url: {stt_base}/v1\n    model: fixture-stt\ntts:\n  provider: openai\n  openai:\n    base_url: {tts_base}/v1\n"
        );
        std::fs::write(home.path().join("config.yaml"), config).unwrap();
        let api_key = ["sk-fixture-", "s21-", "voice-note"].concat();
        let bot_token = format!("{}:{}", "123456", ["fixture-", "bot-", "token"].concat());
        std::fs::write(
            home.path().join(".env"),
            format!(
                "OPENAI_API_KEY={api_key}\nHERMES_LLM_BASE_URL={model_base}\nGATEWAY_ALLOWED_USERS=\n"
            ),
        )
        .unwrap();

        let adapter: Arc<dyn PlatformAdapter> = Arc::new(
            hermes_telegram::TelegramAdapter::with_token_and_base_url(bot_token, telegram_base)
                .unwrap(),
        );
        let mut registry = AdapterRegistry::new();
        registry.register_shared(adapter.clone()).unwrap();
        let binding = Binding {
            adapter: adapter.clone(),
            account: "main".to_owned(),
            webhook: None,
            admission: PlatformAdmission::allow_users([S21_USER]),
            home: None,
            require_mention: false,
            group_users: HashSet::new(),
            dm: DmRule::Pair,
            reply: ReplyMode::Off,
        };
        let catalog = Catalog {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            registry: Arc::new(registry),
            bindings: BTreeMap::from([("telegram".to_owned(), binding)]),
        };
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let state = RuntimeState::new(1, home.path().to_path_buf());
        let (stop, shutdown) = crate::shutdown_pair();
        let (actions, host) = tokio::sync::mpsc::channel(1);
        let chats = ChatHandler::new(
            Arc::new(catalog),
            Arc::new(env),
            Arc::new(state),
            shutdown,
            actions,
        )
        .unwrap();
        S21Rig {
            _home: home,
            chats: Arc::new(chats),
            _stop: stop,
            _host: host,
            telegram,
            stt,
            tts,
            model,
        }
    }

    fn s21_snapshot(rig: &S21Rig) -> (usize, usize, usize, usize, usize, usize) {
        (
            rig.stt.paths.lock().unwrap().len(),
            rig.tts.inputs.lock().unwrap().len(),
            rig.telegram.get_files.lock().unwrap().len(),
            rig.telegram.voice_bodies.lock().unwrap().len(),
            rig.telegram.document_bodies.lock().unwrap().len(),
            rig.model.seen.lock().unwrap().len(),
        )
    }

    /// Plan 07 S21 (daemon half): one admitted Telegram voice note
    /// makes exactly one download, one loopback transcription, one
    /// enriched model prompt, one registry-dispatched
    /// `text_to_speech` over loopback TTS, and one ledgered
    /// `sendVoice` carrying verified Ogg Opus to the original topic.
    /// Replay and an unauthorized sender add no calls; an
    /// undecodable WAV answer falls back to `sendDocument`.
    #[tokio::test]
    async fn speech_voice_note_round_trip() {
        let rig = s21_rig(vec![
            S21Step::Call("text_to_speech", json!({"text": S21_SPOKEN})),
            S21Step::Say(S21_FINAL),
        ])
        .await;
        // Telegram message ids are positive integers; the adapter
        // refuses reply anchors that are not.
        let event = s21_voice_event("s21-voice-1", "101", S21_USER, "please reply to this");
        s21_take(&rig, event.clone()).await;

        assert_eq!(
            rig.telegram.get_files.lock().unwrap().as_slice(),
            ["voice-1"],
            "one bounded download through the real adapter route"
        );
        assert_eq!(*rig.telegram.file_gets.lock().unwrap(), 1);
        assert_eq!(rig.stt.paths.lock().unwrap().len(), 1, "one transcription");
        assert!(
            rig.stt.paths.lock().unwrap()[0].contains("audio/transcriptions"),
            "loopback STT endpoint hit"
        );
        let seen = rig.model.seen.lock().unwrap().clone();
        assert!(seen.len() >= 2, "tool call then final answer: {seen:?}");
        let quoted = format!("\"{S21_TRANSCRIPT}\"");
        let prompt = &seen[0];
        assert_eq!(prompt.matches(&quoted).count(), 1, "{prompt}");
        assert_eq!(
            prompt.matches("please reply to this").count(),
            1,
            "{prompt}"
        );
        assert!(
            prompt.find(&quoted).unwrap() < prompt.find("please reply to this").unwrap(),
            "transcript quoted before caption: {prompt}"
        );

        let payload = rig.model.tool_payload(0);
        assert_eq!(payload["success"], json!(true), "{payload}");
        assert_eq!(payload["voice_compatible"], json!(true), "{payload}");
        assert_eq!(payload["provider"], json!("openai"), "{payload}");
        let file_path = payload["file_paths"][0]
            .as_str()
            .expect("tool file_paths[0]");
        assert!(file_path.ends_with(".ogg"), "{file_path}");
        assert_eq!(
            rig.tts.inputs.lock().unwrap().as_slice(),
            [S21_SPOKEN],
            "one loopback synthesis of the scripted text"
        );

        let voices = rig.telegram.voice_bodies.lock().unwrap().clone();
        assert_eq!(voices.len(), 1, "exactly one sendVoice");
        assert!(
            rig.telegram.document_bodies.lock().unwrap().is_empty(),
            "no document fallback on the Opus leg"
        );
        assert!(rig.telegram.audio_bodies.lock().unwrap().is_empty());
        let body = &voices[0];
        let opus = fake_opus();
        let at = body
            .windows(opus.len())
            .position(|window| window == opus.as_slice())
            .expect("the served Opus bytes ride the multipart body");
        assert!(
            hermes_media::tts_delivery::sniff_audio(&body[at..at + opus.len()]).is_voice_opus(),
            "sent bytes verify as Ogg Opus (S11 sniff)"
        );
        assert!(
            body.windows(b"message_thread_id".len())
                .any(|window| window == b"message_thread_id"),
            "the original topic rides the voice multipart"
        );
        assert!(
            body.windows(2).any(|window| window == b"-8"),
            "the original chat rides the voice multipart"
        );

        let texts = rig.telegram.texts.lock().unwrap().clone();
        assert_eq!(
            texts
                .iter()
                .filter(|text| text.as_str() == S21_TRANSCRIPT)
                .count(),
            1,
            "one transcript echo: {texts:?}"
        );
        assert_eq!(
            texts.iter().filter(|text| text.contains(S21_FINAL)).count(),
            1,
            "final text once: {texts:?}"
        );

        // Duplicate replay and an unauthorized sender: no new calls.
        let before = s21_snapshot(&rig);
        let replay = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            Arc::clone(&rig.chats).accept(event.clone()),
        )
        .await
        .expect("accepting does not wait");
        assert!(
            matches!(replay, Ok(None)),
            "duplicate replay starts no work"
        );
        let stranger = s21_voice_event("s21-voice-stranger", "109", S21_STRANGER, "let me in");
        let denied = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            Arc::clone(&rig.chats).accept(stranger),
        )
        .await
        .expect("accepting does not wait");
        assert!(
            matches!(denied, Ok(None)),
            "unauthorized sender starts no work"
        );
        assert_eq!(
            s21_snapshot(&rig),
            before,
            "no extra calls after replay/denial"
        );

        // Fallback leg: the TTS now answers an undecodable WAV, so no
        // converter can produce voice notes; the file goes out once
        // as a document under the same topic.
        *rig.tts.wav.lock().unwrap() = true;
        rig.model
            .script
            .lock()
            .unwrap()
            .push_back(S21Step::Call("text_to_speech", json!({"text": S21_SPOKEN})));
        rig.model
            .script
            .lock()
            .unwrap()
            .push_back(S21Step::Say("Fallback written answer."));
        let fallback_event = s21_voice_event("s21-voice-2", "102", S21_USER, "again please");
        s21_take(&rig, fallback_event).await;

        assert_eq!(
            rig.stt.paths.lock().unwrap().len(),
            2,
            "one more transcription"
        );
        assert_eq!(
            rig.telegram.get_files.lock().unwrap().len(),
            2,
            "one more bounded download"
        );
        assert_eq!(
            rig.tts.inputs.lock().unwrap().len(),
            2,
            "one more synthesis"
        );
        let payload2 = rig.model.tool_payload(1);
        assert_eq!(payload2["success"], json!(true), "{payload2}");
        assert_eq!(payload2["voice_compatible"], json!(false), "{payload2}");
        let wav_path = payload2["file_paths"][0]
            .as_str()
            .expect("tool file_paths[0]");
        assert!(wav_path.ends_with(".wav"), "{wav_path}");
        let documents = rig.telegram.document_bodies.lock().unwrap().clone();
        assert_eq!(documents.len(), 1, "exactly one sendDocument fallback");
        assert_eq!(
            rig.telegram.voice_bodies.lock().unwrap().len(),
            1,
            "no second voice note"
        );
        assert!(
            documents[0].windows(4).any(|window| window == b"RIFF"),
            "the WAV bytes ride the document multipart"
        );
        assert!(
            documents[0]
                .windows(b"message_thread_id".len())
                .any(|window| window == b"message_thread_id"),
            "the fallback keeps the original topic"
        );
        let seen_all = rig.model.seen.lock().unwrap().clone();
        assert!(
            seen_all.len() >= 4,
            "two model calls per event across both legs: {seen_all:?}"
        );
        assert!(
            seen_all
                .iter()
                .all(|prompt| prompt.matches(&quoted).count() == 1),
            "every request carries the transcript enrichment exactly once: {seen_all:?}"
        );
        let texts2 = rig.telegram.texts.lock().unwrap().clone();
        assert_eq!(
            texts2
                .iter()
                .filter(|text| text.contains("Fallback written answer."))
                .count(),
            1,
            "fallback final text once: {texts2:?}"
        );
    }
}
