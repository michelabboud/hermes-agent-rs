//! Chat messaging: what sits between the platform adapters and a turn.
//!
//! [`ChatHandler`] holds everything the chats of one profile share. Its
//! [`intake`] half judges each event and gives it its place, and its
//! [`worker`] half runs the stored messages of each chat, one turn at a
//! time.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use hermes_agent::CancellationToken;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_agent::turn_factory::ProfileSecrets;
use hermes_agent::turn_factory::speech::{ChatSpeech, ResolvedStt, resolve_stt};
use hermes_gateway::{Event, FileKind, InboundMessage, MediaMessage, MediaSource};
use hermes_media::ffmpeg::Ffmpeg;
use hermes_media::stt_prepare::transcribe_file;
use hermes_store::messaging::Mailbox;
use hermes_tools::text_to_speech::{
    MAX_SPEECH_ATTACHMENTS_PER_TURN, MAX_SPEECH_BYTES_PER_TURN, SpeechAttachment, SpeechSink,
};
use serde_json::Value;

use crate::commands::OperatorAction;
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
pub struct ResolvedVoiceSpeech {
    resolved: Arc<ResolvedStt>,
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
        let transcript = transcribe_file(
            self.resolved.provider.as_ref(),
            path,
            &self.resolved.options,
            &self.resolved.prep,
            &self.ffmpeg,
        )
        .await
        .map_err(|_| STT_CALL_FAILED.to_owned())?;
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
pub async fn resolve_voice_speech(
    home: &Path,
    config: &Value,
    secrets: &ProfileSecrets,
) -> Result<ResolvedVoiceSpeech, String> {
    let transport: Arc<dyn hermes_media::HttpTransport> =
        Arc::new(hermes_media::ReqwestTransport::new());
    let resolved = resolve_stt(home, config, Some(secrets), transport).await?;
    Ok(ResolvedVoiceSpeech {
        resolved: Arc::new(resolved),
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
        BoundedSpeechOutbox, VoiceMemo, deliver_speech, echo_voice_transcripts,
        strip_speech_directives,
    };
    use crate::delivery::Outbox;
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
}
