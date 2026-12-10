//! GPT-Live backend: SDP offer/answer handling, session-config
//! building, and the conversation state machine over an injected
//! transport.
//!
//! Mirrors Python `speech/voice/live.py`: the browser/renderer owns
//! the WebRTC media session; this backend performs the one server-side
//! step — exchanging the SDP offer for an answer at
//! `POST {base}/live/sessions` with the project key (which never
//! leaves the host and is never exposed by this API). The vendor
//! handles VAD/barge-in inside its own full-duplex model; the
//! conversation states here model *our* side of the delegation:
//! `idle → listening → thinking → speaking → (interrupted) → listening`.
//!
//! No network code lives here: [`LiveTransport`] is injected (a fake
//! in tests; a reqwest adapter by the integrator).

use crate::error::{Result, VoiceError};
use serde_json::{Value, json};
use std::collections::VecDeque;

// ── Mode / persona constants (Python parity) ─────────────────────────

/// Voice chat mode selecting the vendor full-duplex frontend.
pub const GPT_LIVE_MODE: &str = "gpt-live";
/// Default chained STT→turn→TTS mode.
pub const CHAINED_MODE: &str = "chained";
/// Default Live model.
pub const DEFAULT_LIVE_MODEL: &str = "gpt-live-1";
/// Default output voice.
pub const DEFAULT_LIVE_VOICE: &str = "marin";
/// Default vendor base URL (no port literal — scheme default).
pub const DEFAULT_LIVE_BASE_URL: &str = "https://api.openai.com/v1";
/// Vendor-listed gpt-live-1 voices (free text stays allowed).
pub const GPT_LIVE_VOICES: [&str; 14] = [
    "marin", "cedar", "quartz", "ripple", "vesper", "willow", "stone", "gleam", "meridian",
    "bossa", "tempo", "beacon", "delta", "cinder",
];

/// Voice-layer persona (short by design; the backend carries the real
/// instructions, tools and memory). Python `LIVE_PERSONA`.
pub const LIVE_PERSONA: &str = "You are Hermes, a calm and friendly voice assistant. Speak naturally at an unhurried pace. Be clear and direct, not overly cheerful. If the user is frustrated, acknowledge it briefly and focus on the next helpful step.\n\nBackchannel policy: Use moderate backchannels. Acknowledge naturally without competing with the main response.\n\nInterruption policy: Stop speaking when the user interrupts. Listen to what they say.\n\nDelegation policy:\nBackend tools:\n- Hermes agent: a full AI agent with tools — it can run commands, read and edit files, browse the web, search, remember things across sessions, schedule tasks, and reason carefully about anything. It is the one who actually does work and knows facts.\n\nDelegate to the backend when:\n- The user asks a question that needs facts, current information, or careful reasoning.\n- The user asks you to do, check, find, make, fix, run or remember anything.\n- A correction changes work already requested.\n\nDo not delegate to the backend when:\n- The user greets you, makes small talk, or asks you to repeat a result already provided.\n- You need a brief clarification to understand the request.\n\nDelegate before giving an answer that depends on backend work. Do not guess the result while waiting; say briefly that you are checking, then wait for the result.";

/// Per-turn model-input note for delegated live turns (Python
/// `VOICE_LIVE_TURN_NOTE`). Never persisted as the user row.
pub const VOICE_LIVE_TURN_NOTE: &str = "[Note: this message is a delegation from a live spoken conversation. The text is a voice transcript (it may contain mis-hearings, hesitations and later corrections; use the latest intent). Your reply will be spoken aloud by a voice model that paraphrases it: answer in plain conversational sentences, keep it short (a few sentences unless the user asked for detail), no markdown, no lists, no code blocks, no URLs read out character by character. Do the work with your tools as usual; only the final facts need to be spoken. Do not claim an action succeeded before it actually did.]";

/// Normalise a configured `voice.voice_chat_mode`: accepts
/// `gpt-live`, `gptlive`, `live` (any case, underscores allowed);
/// everything else is `chained` (Python `voice_chat_mode`).
pub fn voice_chat_mode(raw: Option<&str>) -> &'static str {
    let mode = raw.unwrap_or("").trim().to_lowercase().replace('_', "-");
    match mode.as_str() {
        GPT_LIVE_MODE | "gptlive" | "live" => GPT_LIVE_MODE,
        _ => CHAINED_MODE,
    }
}

/// Persona + optional extra instructions (Python `live_instructions`).
pub fn live_instructions(extra: Option<&str>) -> String {
    match extra.map(str::trim).filter(|e| !e.is_empty()) {
        Some(extra) => format!("{LIVE_PERSONA}\n\n{extra}"),
        None => LIVE_PERSONA.to_string(),
    }
}

/// Per-turn note plus recent spoken context (Python
/// `voice_live_turn_note`). Context trimming to 6000 chars happens at
/// the surface-validation seam, not here.
pub fn voice_live_turn_note(context: &str) -> String {
    let context = context.trim();
    if context.is_empty() {
        VOICE_LIVE_TURN_NOTE.to_string()
    } else {
        format!("{VOICE_LIVE_TURN_NOTE}\n[Recent spoken conversation, newest last:\n{context}]")
    }
}

/// Non-secret readiness verdict (Python `resolve_gpt_live_status`).
/// The API key itself is never returned.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveStatus {
    /// Selected mode (`gpt-live` or `chained`).
    pub mode: String,
    /// True iff a key resolves and mode is gpt-live-capable… parity:
    /// Python reports availability purely from key presence.
    pub available: bool,
    /// Why unavailable, when it is.
    pub reason: Option<String>,
    /// Resolved model name.
    pub model: String,
    /// Resolved output voice.
    pub voice: String,
}

/// Build the readiness status. `api_key_present` is a bool on purpose:
/// callers resolve credentials at their config seam and this function
/// cannot leak the secret.
pub fn live_status(
    mode_raw: Option<&str>,
    api_key_present: bool,
    model: Option<&str>,
    voice: Option<&str>,
) -> LiveStatus {
    LiveStatus {
        mode: voice_chat_mode(mode_raw).to_string(),
        available: api_key_present,
        reason: if api_key_present {
            None
        } else {
            Some("no OpenAI API key (set OPENAI_API_KEY or voice.gpt_live.api_key)".into())
        },
        model: model
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(DEFAULT_LIVE_MODEL)
            .to_string(),
        voice: voice
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(DEFAULT_LIVE_VOICE)
            .to_string(),
    }
}

/// The `session` object for `POST /v1/live/sessions` (Python
/// `build_session_config`): client delegation over WebRTC, so no
/// audio format is pinned — the transport negotiates.
pub fn build_session_config(
    model: Option<&str>,
    voice: Option<&str>,
    extra_instructions: Option<&str>,
    history: Vec<Value>,
) -> Value {
    let mut session = json!({
        "model": model.filter(|m| !m.trim().is_empty()).unwrap_or(DEFAULT_LIVE_MODEL),
        "instructions": live_instructions(extra_instructions),
        "audio": {"output": {"voice": voice.filter(|v| !v.trim().is_empty()).unwrap_or(DEFAULT_LIVE_VOICE)}},
        "delegation": {"type": "client"},
    });
    if !history.is_empty() {
        session["input"] = Value::Array(history);
    }
    session
}

// ── SDP offer builder + answer parser ────────────────────────────────

/// RFC 4566 dummy media port written into the `m=` line. No socket is
/// ever bound to it — ICE consent/DTLS-SRTP carry the real transport,
/// and this crate binds no ports at all.
const SDP_DUMMY_PORT: u16 = 9;

/// Parameters for [`build_sdp_offer`]. ICE credentials and the DTLS
/// fingerprint come from the renderer's WebRTC stack in production;
/// tests inject fixed values for determinism.
#[derive(Debug, Clone, PartialEq)]
pub struct SdpOfferParams {
    /// `o=` session id (use a random u64 in production).
    pub session_id: u64,
    /// ICE username fragment (`a=ice-ufrag`).
    pub ice_ufrag: String,
    /// ICE password (`a=ice-pwd`).
    pub ice_pwd: String,
    /// DTLS fingerprint, e.g. `sha-256 AA:BB:...` (`a=fingerprint`).
    pub fingerprint: String,
}

fn sdp_field_ok(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| !c.is_control() && c != '\r' && c != '\n')
}

/// Build a minimal audio-only SDP offer (Opus + telephone-event,
/// DTLS-SRTP, trickle ICE) with CRLF line endings per RFC 4566.
/// Field values containing CR/LF or controls are rejected (SDP
/// injection guard), as are empty ICE credentials/fingerprint.
pub fn build_sdp_offer(params: &SdpOfferParams) -> Result<String> {
    for (name, value) in [
        ("ice_ufrag", &params.ice_ufrag),
        ("ice_pwd", &params.ice_pwd),
        ("fingerprint", &params.fingerprint),
    ] {
        if !sdp_field_ok(value) {
            return Err(VoiceError::InvalidArgument(format!(
                "SDP {name} must be non-empty without CR/LF/control characters"
            )));
        }
    }
    let lines = [
        "v=0".to_string(),
        format!("o=- {} 2 IN IP4 127.0.0.1", params.session_id),
        "s=hermes-voice".to_string(),
        "c=IN IP4 0.0.0.0".to_string(),
        "t=0 0".to_string(),
        "a=group:BUNDLE 0".to_string(),
        format!("m=audio {SDP_DUMMY_PORT} UDP/TLS/RTP/SAVPF 111 126"),
        "a=rtpmap:111 opus/48000/2".to_string(),
        "a=rtcp-fb:111 transport-cc".to_string(),
        "a=fmtp:111 minptime=10;useinbandfec=1".to_string(),
        "a=rtpmap:126 telephone-event/48000".to_string(),
        format!("a=ice-ufrag:{}", params.ice_ufrag),
        format!("a=ice-pwd:{}", params.ice_pwd),
        "a=ice-options:trickle".to_string(),
        format!("a=fingerprint:{}", params.fingerprint),
        "a=setup:actpass".to_string(),
        "a=mid:0".to_string(),
        "a=sendrecv".to_string(),
    ];
    Ok(lines.join("\r\n") + "\r\n")
}

/// One parsed `m=` section of an SDP document.
#[derive(Debug, Clone, PartialEq)]
pub struct SdpMedia {
    /// Media kind (`audio`, `video`, ...).
    pub kind: String,
    /// Port field from the `m=` line (dummy in offers; vendor-chosen
    /// in answers — still never bound by this crate).
    pub port: u16,
    /// Transport protocol (`UDP/TLS/RTP/SAVPF`, ...).
    pub proto: String,
    /// Payload type numbers.
    pub formats: Vec<String>,
    /// `a=ice-ufrag` when present in this section.
    pub ice_ufrag: Option<String>,
    /// `a=ice-pwd` when present in this section.
    pub ice_pwd: Option<String>,
    /// `a=fingerprint:<algo> <fp>` raw value when present.
    pub fingerprint: Option<String>,
    /// `a=setup:...` when present.
    pub setup: Option<String>,
    /// `a=mid:...` when present.
    pub mid: Option<String>,
    /// All other `a=` lines in the section, in order (`key:value` or
    /// bare `key` for flag attributes).
    pub attributes: Vec<String>,
}

/// A parsed SDP session description.
#[derive(Debug, Clone, PartialEq)]
pub struct SdpSession {
    /// Origin session id (second field of `o=`).
    pub session_id: String,
    /// Session name (`s=` line).
    pub name: String,
    /// Media sections in document order.
    pub media: Vec<SdpMedia>,
}

impl SdpSession {
    /// First audio media section, if any.
    pub fn audio(&self) -> Option<&SdpMedia> {
        self.media.iter().find(|m| m.kind == "audio")
    }
}

fn malformed(line_no: usize, reason: impl Into<String>, line: &str) -> VoiceError {
    VoiceError::malformed_sdp(line_no, reason, line.to_string())
}

/// Parse and validate an SDP document (offer or answer). Accepts CRLF
/// or LF line endings. Rejects, with typed errors: empty documents,
/// oversized documents, control characters, lines that are not
/// `type=value`, a missing/non-zero `v=`, missing `o=`/`s=`/`t=`,
/// malformed origin/timing lines, media lines without port/proto/
/// formats, and documents with no media section.
pub fn parse_sdp(text: &str) -> Result<SdpSession> {
    const MAX_SDP_BYTES: usize = 256 * 1024;
    if text.len() > MAX_SDP_BYTES {
        return Err(malformed(0, "SDP document too large", ""));
    }
    if text
        .chars()
        .any(|c| c.is_control() && c != '\r' && c != '\n' && c != '\t')
    {
        return Err(malformed(0, "SDP contains control characters", ""));
    }
    let normalized = text.replace("\r\n", "\n");
    let mut lines: Vec<&str> = normalized.split('\n').collect();
    while lines.last() == Some(&"") {
        lines.pop();
    }
    if lines.is_empty() {
        return Err(malformed(0, "empty SDP document", ""));
    }
    let mut session_id: Option<String> = None;
    let mut name: Option<String> = None;
    let mut seen_timing = false;
    let mut media: Vec<SdpMedia> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        if line.is_empty() {
            return Err(malformed(line_no, "blank line inside SDP", line));
        }
        let mut chars = line.chars();
        let kind = chars.next().unwrap_or(' ');
        if chars.next() != Some('=') || !kind.is_ascii_alphabetic() {
            return Err(malformed(line_no, "line is not `type=value`", line));
        }
        let value = &line[2..];
        match kind {
            'v' => {
                if idx != 0 {
                    return Err(malformed(line_no, "v= must be the first line", line));
                }
                if value.trim() != "0" {
                    return Err(malformed(line_no, "unsupported SDP version", line));
                }
            }
            'o' => {
                if session_id.is_some() {
                    return Err(malformed(line_no, "duplicate o= line", line));
                }
                let fields: Vec<&str> = value.split_whitespace().collect();
                if fields.len() != 6 {
                    return Err(malformed(line_no, "o= needs 6 fields", line));
                }
                session_id = Some(fields[1].to_string());
            }
            's' => {
                if value.trim().is_empty() {
                    return Err(malformed(line_no, "s= must be non-empty", line));
                }
                name = Some(value.trim().to_string());
            }
            't' => {
                let fields: Vec<&str> = value.split_whitespace().collect();
                if fields.len() != 2 || fields.iter().any(|f| f.parse::<u64>().is_err()) {
                    return Err(malformed(line_no, "t= needs two numeric times", line));
                }
                seen_timing = true;
            }
            'm' => {
                let fields: Vec<&str> = value.split_whitespace().collect();
                if fields.len() < 4 {
                    return Err(malformed(
                        line_no,
                        "m= needs kind, port, proto, >=1 format",
                        line,
                    ));
                }
                let port: u16 = fields[1]
                    .parse()
                    .map_err(|_| malformed(line_no, "m= port is not a number", line))?;
                media.push(SdpMedia {
                    kind: fields[0].to_string(),
                    port,
                    proto: fields[2].to_string(),
                    formats: fields[3..].iter().map(|f| f.to_string()).collect(),
                    ice_ufrag: None,
                    ice_pwd: None,
                    fingerprint: None,
                    setup: None,
                    mid: None,
                    attributes: Vec::new(),
                });
            }
            'a' => {
                if let Some(section) = media.last_mut() {
                    let (key, val) = match value.split_once(':') {
                        Some((k, v)) => (k, Some(v)),
                        None => (value, None),
                    };
                    match key {
                        "ice-ufrag" => section.ice_ufrag = val.map(str::to_string),
                        "ice-pwd" => section.ice_pwd = val.map(str::to_string),
                        "fingerprint" => section.fingerprint = val.map(str::to_string),
                        "setup" => section.setup = val.map(str::to_string),
                        "mid" => section.mid = val.map(str::to_string),
                        _ => section.attributes.push(value.to_string()),
                    }
                }
            }
            _ => {}
        }
    }
    if !lines[0].starts_with('v') {
        return Err(malformed(1, "first line must be v=0", lines[0]));
    }
    let session_id = session_id.ok_or_else(|| malformed(0, "missing o= line", ""))?;
    let name = name.ok_or_else(|| malformed(0, "missing s= line", ""))?;
    if !seen_timing {
        return Err(malformed(0, "missing t= line", ""));
    }
    if media.is_empty() {
        return Err(malformed(0, "SDP has no media section", ""));
    }
    Ok(SdpSession {
        session_id,
        name,
        media,
    })
}

/// Parse a vendor SDP *answer*: a valid SDP document that carries an
/// audio media section.
pub fn parse_sdp_answer(text: &str) -> Result<SdpSession> {
    let session = parse_sdp(text)?;
    if session.audio().is_none() {
        return Err(malformed(0, "SDP answer has no audio media section", ""));
    }
    Ok(session)
}

// ── Transport + session ──────────────────────────────────────────────

/// Injected HTTP transport for the one server-side SDP exchange.
/// Implementations POST `body` as JSON to `url` with bearer auth
/// (the key itself is passed by the session owner, never logged by
/// this crate) and return `(status, parsed_json_body)`.
pub trait LiveTransport {
    /// POST a live-session creation body; returns HTTP status + JSON.
    fn post_live_session(&mut self, url: &str, bearer: &str, body: &Value) -> Result<(u16, Value)>;
}

/// Scripted transport for offline tests: queued `(status, body)`
/// responses (or queued transport errors), requests recorded without
/// the credential (only its presence is noted).
#[derive(Debug, Clone)]
pub struct FakeLiveTransport {
    /// Queued responses: `Ok((status, body))` or `Err(detail)`.
    pub scripted: VecDeque<std::result::Result<(u16, Value), String>>,
    /// `(url, body, had_bearer)` per call.
    pub requests: Vec<(String, Value, bool)>,
}

impl FakeLiveTransport {
    /// Transport replaying `scripted` in order.
    pub fn new(scripted: Vec<std::result::Result<(u16, Value), String>>) -> Self {
        FakeLiveTransport {
            scripted: scripted.into(),
            requests: Vec::new(),
        }
    }

    /// One scripted `200` with a vendor-shaped session body.
    pub fn ok_session(session_id: &str, answer_sdp: &str) -> Self {
        FakeLiveTransport::new(vec![Ok((
            200,
            json!({
                "session": {"id": session_id},
                "transport": {"type": "webrtc", "sdp": answer_sdp},
            }),
        ))])
    }
}

impl LiveTransport for FakeLiveTransport {
    fn post_live_session(&mut self, url: &str, bearer: &str, body: &Value) -> Result<(u16, Value)> {
        self.requests
            .push((url.to_string(), body.clone(), !bearer.is_empty()));
        match self.scripted.pop_front() {
            Some(Ok(resp)) => Ok(resp),
            Some(Err(detail)) => Err(VoiceError::LiveSession { status: 0, detail }),
            None => Err(VoiceError::LiveSession {
                status: 0,
                detail: "fake transport: no scripted response".into(),
            }),
        }
    }
}

/// Conversation state on our side of the delegation.
// idle → listening → thinking → speaking → (interrupted) → listening
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversationState {
    /// No live session created yet (or after `close`).
    Idle,
    /// Session connected; waiting for the user to speak.
    Listening,
    /// A delegated turn is running on Hermes.
    Thinking,
    /// The vendor model is speaking the reply.
    Speaking,
    /// The user interrupted (`session.delegation.created` follow-up).
    Interrupted,
}

/// Result of a successful session creation.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatedSession {
    /// Vendor session id (`session.id`).
    pub id: String,
    /// Parsed SDP answer handed back to the renderer.
    pub answer: SdpSession,
}

/// GPT-Live session handle over an injected transport. Holds the API
/// key privately (no getter — Python parity: the key never leaves
/// the host and is never returned to clients).
pub struct LiveSession<T: LiveTransport> {
    transport: T,
    base_url: String,
    api_key: String,
    state: ConversationState,
    session_id: Option<String>,
}

impl<T: LiveTransport> LiveSession<T> {
    /// New session handle. `base_url` empty → vendor default;
    /// trailing slashes trimmed. `api_key` may be empty (creation
    /// then fails *before* any network call, Python parity).
    pub fn new(transport: T, base_url: Option<&str>, api_key: impl Into<String>) -> Self {
        let base = base_url
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .unwrap_or(DEFAULT_LIVE_BASE_URL)
            .trim_end_matches('/')
            .to_string();
        LiveSession {
            transport,
            base_url: base,
            api_key: api_key.into(),
            state: ConversationState::Idle,
            session_id: None,
        }
    }

    /// Borrow the transport (tests assert recorded requests).
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Borrow the transport mutably (tests script more responses).
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Current conversation state.
    pub fn state(&self) -> ConversationState {
        self.state
    }

    /// Vendor session id once created.
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Whether a vendor session is currently established.
    pub fn is_established(&self) -> bool {
        self.session_id.is_some()
    }

    fn transition(&mut self, to: ConversationState, allowed: &[ConversationState]) -> Result<()> {
        if allowed.contains(&self.state) {
            self.state = to;
            Ok(())
        } else {
            Err(VoiceError::InvalidTransition(format!(
                "{:?} -> {:?} not allowed",
                self.state, to
            )))
        }
    }

    /// Exchange an SDP offer for the vendor answer (the one
    /// server-side step). On success the state moves to `Listening`.
    ///
    /// Errors: missing key (before network), transport failure,
    /// non-2xx vendor status (detail truncated to 600 chars, Python
    /// parity), or a response missing `session.id` / `transport.sdp`
    /// / carrying malformed answer SDP.
    pub fn create_session(
        &mut self,
        offer_sdp: &str,
        model: Option<&str>,
        voice: Option<&str>,
        extra_instructions: Option<&str>,
        history: Vec<Value>,
    ) -> Result<CreatedSession> {
        if self.session_id.is_some() {
            return Err(VoiceError::InvalidTransition(
                "session already created; close() first".into(),
            ));
        }
        if self.api_key.trim().is_empty() {
            return Err(VoiceError::InvalidArgument(
                "GPT-Live needs an OpenAI API key (OPENAI_API_KEY or voice.gpt_live.api_key)"
                    .into(),
            ));
        }
        if offer_sdp.trim().is_empty() {
            return Err(VoiceError::InvalidArgument(
                "SDP offer must be non-empty".into(),
            ));
        }
        let body = json!({
            "session": build_session_config(model, voice, extra_instructions, history),
            "transport": {"type": "webrtc", "sdp": offer_sdp},
        });
        let url = format!("{}/live/sessions", self.base_url);
        let (status, response) = self
            .transport
            .post_live_session(&url, &self.api_key, &body)?;
        if !(200..300).contains(&status) {
            let detail = truncate_detail(&response.to_string());
            return Err(VoiceError::LiveSession { status, detail });
        }
        let id = response
            .get("session")
            .and_then(|s| s.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| VoiceError::LiveSession {
                status,
                detail: "vendor response missing session.id".into(),
            })?
            .to_string();
        let answer_sdp = response
            .get("transport")
            .and_then(|t| t.get("sdp"))
            .and_then(Value::as_str)
            .ok_or_else(|| VoiceError::LiveSession {
                status,
                detail: "vendor response missing transport.sdp".into(),
            })?;
        let answer = parse_sdp_answer(answer_sdp)?;
        self.session_id = Some(id.clone());
        self.state = ConversationState::Listening;
        Ok(CreatedSession { id, answer })
    }

    /// User started speaking / session ready: `Idle→Listening` is only
    /// valid via `create_session`; from `Interrupted`/`Speaking` this
    /// returns to `Listening` (barge-in completion).
    pub fn begin_listening(&mut self) -> Result<()> {
        self.transition(
            ConversationState::Listening,
            &[ConversationState::Interrupted, ConversationState::Speaking],
        )
    }

    /// Delegated turn submitted: `Listening → Thinking`.
    pub fn begin_thinking(&mut self) -> Result<()> {
        self.transition(ConversationState::Thinking, &[ConversationState::Listening])
    }

    /// Reply audio started: `Thinking → Speaking`.
    pub fn begin_speaking(&mut self) -> Result<()> {
        self.transition(ConversationState::Speaking, &[ConversationState::Thinking])
    }

    /// User barged in: `Speaking|Thinking → Interrupted`.
    pub fn interrupt(&mut self) -> Result<()> {
        self.transition(
            ConversationState::Interrupted,
            &[ConversationState::Speaking, ConversationState::Thinking],
        )
    }

    /// The model-input note for a delegated user turn. Valid only
    /// while `Listening` (the renderer submits on delegation-created).
    /// Returns the note; the persisted user row stays the user words.
    pub fn delegation_turn_note(&self, context: &str) -> Result<String> {
        if self.state != ConversationState::Listening {
            return Err(VoiceError::InvalidTransition(format!(
                "delegation turn requires Listening, got {:?}",
                self.state
            )));
        }
        Ok(voice_live_turn_note(context))
    }

    /// Tear down: back to `Idle`, session id forgotten.
    pub fn close(&mut self) {
        self.state = ConversationState::Idle;
        self.session_id = None;
    }
}

fn truncate_detail(detail: &str) -> String {
    const MAX: usize = 600;
    if detail.len() <= MAX {
        detail.to_string()
    } else {
        let mut end = MAX;
        while !detail.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        detail[..end].to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::VoiceError;

    fn offer_params() -> SdpOfferParams {
        SdpOfferParams {
            session_id: 12345,
            ice_ufrag: "abcd1234".into(),
            ice_pwd: "secretpassword123456".into(),
            fingerprint: "sha-256 AA:BB:CC".into(),
        }
    }

    fn answer_sdp() -> String {
        [
            "v=0",
            "o=- 999 2 IN IP4 203.0.113.7",
            "s=-",
            "c=IN IP4 203.0.113.7",
            "t=0 0",
            "a=group:BUNDLE 0",
            "m=audio 9 UDP/TLS/RTP/SAVPF 111",
            "a=rtpmap:111 opus/48000/2",
            "a=ice-ufrag:vendorufrag",
            "a=ice-pwd:vendorpassword1234",
            "a=fingerprint:sha-256 DD:EE:FF",
            "a=setup:active",
            "a=mid:0",
            "a=sendrecv",
        ]
        .join("\r\n")
            + "\r\n"
    }

    #[test]
    fn offer_builds_and_round_trips() {
        let offer = build_sdp_offer(&offer_params()).unwrap();
        assert!(offer.starts_with("v=0\r\n"));
        assert!(offer.contains("m=audio 9 UDP/TLS/RTP/SAVPF 111 126"));
        assert!(offer.contains("a=ice-ufrag:abcd1234"));
        let parsed = parse_sdp_answer(&offer).unwrap();
        assert_eq!(parsed.session_id, "12345");
        assert_eq!(parsed.name, "hermes-voice");
        let audio = parsed.audio().unwrap();
        assert_eq!(audio.formats, vec!["111".to_string(), "126".to_string()]);
        assert_eq!(audio.ice_ufrag.as_deref(), Some("abcd1234"));
        assert_eq!(audio.setup.as_deref(), Some("actpass"));
        assert_eq!(audio.mid.as_deref(), Some("0"));
        assert!(audio.attributes.iter().any(|a| a == "sendrecv"));
    }

    #[test]
    fn offer_builder_rejects_injection_and_empty() {
        let mut p = offer_params();
        p.ice_ufrag = "bad\r\nv=0".into();
        assert!(matches!(
            build_sdp_offer(&p),
            Err(VoiceError::InvalidArgument(_))
        ));
        let mut p = offer_params();
        p.ice_ufrag = String::new();
        assert!(build_sdp_offer(&p).is_err());
        let mut p = offer_params();
        p.fingerprint = "sha-256 AA\ninjected".into();
        assert!(build_sdp_offer(&p).is_err());
    }

    #[test]
    fn parse_answer_extracts_vendor_fields() {
        let parsed = parse_sdp_answer(&answer_sdp()).unwrap();
        assert_eq!(parsed.session_id, "999");
        let audio = parsed.audio().unwrap();
        assert_eq!(audio.ice_pwd.as_deref(), Some("vendorpassword1234"));
        assert_eq!(audio.fingerprint.as_deref(), Some("sha-256 DD:EE:FF"));
        assert_eq!(audio.setup.as_deref(), Some("active"));
        // LF-only input parses too.
        assert!(parse_sdp_answer(&answer_sdp().replace("\r\n", "\n")).is_ok());
    }

    #[test]
    fn malformed_sdp_rejected_with_typed_errors() {
        let cases: Vec<String> = vec![
            String::new(),
            "hello world".into(),
            "v=1\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // missing o=
            "v=0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // missing s=
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // missing t=
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // no media section
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n".into(),
            // m= without formats
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF\r\n".into(),
            // m= non-numeric port
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=audio abc UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // o= wrong field count
            "v=0\r\no=- 1 2 IN IP4\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // v= not first
            "o=- 1 2 IN IP4 0.0.0.0\r\nv=0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // blank line inside
            "v=0\r\n\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
            // control character
            "v=0\x07\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n".into(),
        ];
        for (i, doc) in cases.iter().enumerate() {
            match parse_sdp(doc) {
                Err(VoiceError::MalformedSdp { .. }) => {}
                other => panic!("case {i}: expected MalformedSdp, got {other:?}"),
            }
        }
        // Video-only SDP parses as SDP but is not a valid audio answer.
        let video_only =
            "v=0\r\no=- 1 2 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n";
        assert!(parse_sdp(video_only).is_ok());
        assert!(matches!(
            parse_sdp_answer(video_only),
            Err(VoiceError::MalformedSdp { .. })
        ));
    }

    #[test]
    fn session_config_pins_client_delegation() {
        let cfg = build_session_config(None, None, None, vec![]);
        assert_eq!(cfg["model"], "gpt-live-1");
        assert_eq!(cfg["delegation"], json!({"type": "client"}));
        assert_eq!(cfg["audio"]["output"]["voice"], "marin");
        assert!(
            cfg["instructions"]
                .as_str()
                .unwrap()
                .starts_with("You are Hermes")
        );
        assert!(cfg.get("input").is_none());
        let cfg = build_session_config(
            Some("gpt-live-1"),
            Some("cedar"),
            Some("Extra."),
            vec![json!({"role": "user", "content": "hi"})],
        );
        assert_eq!(cfg["audio"]["output"]["voice"], "cedar");
        assert!(cfg["instructions"].as_str().unwrap().ends_with("Extra."));
        assert_eq!(cfg["input"][0]["content"], "hi");
        // Blank model/voice fall back to defaults.
        let cfg = build_session_config(Some("  "), Some(""), None, vec![]);
        assert_eq!(cfg["model"], "gpt-live-1");
        assert_eq!(cfg["audio"]["output"]["voice"], "marin");
    }

    #[test]
    fn mode_normalisation_and_status() {
        assert_eq!(voice_chat_mode(Some("gpt-live")), "gpt-live");
        assert_eq!(voice_chat_mode(Some("GPT_Live")), "gpt-live");
        assert_eq!(voice_chat_mode(Some("gptlive")), "gpt-live");
        assert_eq!(voice_chat_mode(Some("live")), "gpt-live");
        assert_eq!(voice_chat_mode(Some("chained")), "chained");
        assert_eq!(voice_chat_mode(Some("nonsense")), "chained");
        assert_eq!(voice_chat_mode(None), "chained");
        let st = live_status(None, false, None, None);
        assert!(!st.available);
        assert!(st.reason.unwrap().contains("OPENAI_API_KEY"));
        assert_eq!(st.model, "gpt-live-1");
        let st = live_status(Some("gpt-live"), true, Some("m2"), Some("v2"));
        assert!(st.available);
        assert!(st.reason.is_none());
        assert_eq!(GPT_LIVE_VOICES.len(), 14);
        assert!(GPT_LIVE_VOICES.contains(&"marin"));
    }

    #[test]
    fn turn_note_appends_context() {
        assert_eq!(voice_live_turn_note(""), VOICE_LIVE_TURN_NOTE);
        assert_eq!(voice_live_turn_note("   "), VOICE_LIVE_TURN_NOTE);
        let note = voice_live_turn_note("user: Thursday\nassistant: ok");
        assert!(note.starts_with(VOICE_LIVE_TURN_NOTE));
        assert!(
            note.contains(
                "Recent spoken conversation, newest last:\nuser: Thursday\nassistant: ok"
            )
        );
    }

    #[test]
    fn create_session_exchanges_sdp_and_moves_to_listening() {
        let mut session = LiveSession::new(
            FakeLiveTransport::ok_session("sess_42", &answer_sdp()),
            None,
            "test-key-value",
        );
        assert_eq!(session.state(), ConversationState::Idle);
        let offer = build_sdp_offer(&offer_params()).unwrap();
        let created = session
            .create_session(&offer, None, Some("cedar"), None, vec![])
            .unwrap();
        assert_eq!(created.id, "sess_42");
        assert_eq!(created.answer.session_id, "999");
        assert_eq!(session.state(), ConversationState::Listening);
        assert_eq!(session.session_id(), Some("sess_42"));
        assert!(session.is_established());
        // Recorded request: default URL, bearer present, sdp byte-exact.
        let (url, body, had_bearer) = &session.transport().requests[0];
        assert_eq!(url, "https://api.openai.com/v1/live/sessions");
        assert!(*had_bearer);
        assert_eq!(body["transport"]["type"], "webrtc");
        assert_eq!(body["transport"]["sdp"], offer);
        assert_eq!(body["session"]["delegation"], json!({"type": "client"}));
        assert_eq!(body["session"]["audio"]["output"]["voice"], "cedar");
        // Key never appears in the request body or the created result.
        assert!(!body.to_string().contains("test-key-value"));
        assert!(!format!("{:?}", created).contains("test-key-value"));
        // Second create while established is a typed error.
        assert!(matches!(
            session.create_session(&offer, None, None, None, vec![]),
            Err(VoiceError::InvalidTransition(_))
        ));
    }

    #[test]
    fn create_session_without_key_fails_before_network() {
        let mut session = LiveSession::new(
            FakeLiveTransport::ok_session("s", &answer_sdp()),
            None,
            "  ",
        );
        let offer = build_sdp_offer(&offer_params()).unwrap();
        assert!(matches!(
            session.create_session(&offer, None, None, None, vec![]),
            Err(VoiceError::InvalidArgument(_))
        ));
        assert!(
            session.transport().requests.is_empty(),
            "no network call without a key"
        );
        assert_eq!(session.state(), ConversationState::Idle);
    }

    #[test]
    fn create_session_vendor_reject_and_missing_fields() {
        // Vendor 502 with detail.
        let mut s = LiveSession::new(
            FakeLiveTransport::new(vec![Ok((502, json!({"error": "bad offer"})))]),
            None,
            "k",
        );
        let offer = build_sdp_offer(&offer_params()).unwrap();
        match s.create_session(&offer, None, None, None, vec![]) {
            Err(VoiceError::LiveSession { status, detail }) => {
                assert_eq!(status, 502);
                assert!(detail.contains("bad offer"));
            }
            other => panic!("expected LiveSession 502, got {other:?}"),
        }
        assert_eq!(s.state(), ConversationState::Idle);
        // 200 but missing transport.sdp.
        let mut s = LiveSession::new(
            FakeLiveTransport::new(vec![Ok((200, json!({"session": {"id": "x"}})))]),
            None,
            "k",
        );
        assert!(matches!(
            s.create_session(&offer, None, None, None, vec![]),
            Err(VoiceError::LiveSession { .. })
        ));
        // 200 but malformed answer SDP.
        let bad =
            json!({"session": {"id": "x"}, "transport": {"type": "webrtc", "sdp": "garbage"}});
        let mut s = LiveSession::new(FakeLiveTransport::new(vec![Ok((200, bad))]), None, "k");
        assert!(matches!(
            s.create_session(&offer, None, None, None, vec![]),
            Err(VoiceError::MalformedSdp { .. })
        ));
        // Transport-level failure.
        let mut s = LiveSession::new(
            FakeLiveTransport::new(vec![Err("connection refused".into())]),
            None,
            "k",
        );
        assert!(matches!(
            s.create_session(&offer, None, None, None, vec![]),
            Err(VoiceError::LiveSession { status: 0, .. })
        ));
    }

    #[test]
    fn conversation_state_machine_full_cycle() {
        let mut s = LiveSession::new(
            FakeLiveTransport::ok_session("sess_1", &answer_sdp()),
            None,
            "k",
        );
        // Invalid from Idle.
        assert!(matches!(
            s.begin_thinking(),
            Err(VoiceError::InvalidTransition(_))
        ));
        assert!(matches!(
            s.begin_listening(),
            Err(VoiceError::InvalidTransition(_))
        ));
        assert!(matches!(
            s.delegation_turn_note(""),
            Err(VoiceError::InvalidTransition(_))
        ));
        let offer = build_sdp_offer(&offer_params()).unwrap();
        s.create_session(&offer, None, None, None, vec![]).unwrap();
        assert_eq!(s.state(), ConversationState::Listening);
        // Delegation note valid while listening.
        let note = s.delegation_turn_note("recent words").unwrap();
        assert!(note.contains("recent words"));
        // Speaking before thinking is invalid.
        assert!(s.begin_speaking().is_err());
        s.begin_thinking().unwrap();
        assert_eq!(s.state(), ConversationState::Thinking);
        assert!(s.delegation_turn_note("").is_err());
        s.begin_speaking().unwrap();
        assert_eq!(s.state(), ConversationState::Speaking);
        // Barge-in: speaking -> interrupted -> listening.
        s.interrupt().unwrap();
        assert_eq!(s.state(), ConversationState::Interrupted);
        s.begin_listening().unwrap();
        assert_eq!(s.state(), ConversationState::Listening);
        // Second turn, interrupt from thinking also allowed.
        s.begin_thinking().unwrap();
        s.interrupt().unwrap();
        assert_eq!(s.state(), ConversationState::Interrupted);
        s.begin_listening().unwrap();
        // Close resets; a new session can be created afterwards.
        s.close();
        assert_eq!(s.state(), ConversationState::Idle);
        assert_eq!(s.session_id(), None);
        s.transport_mut().scripted.push_back(Ok((
            200,
            json!({"session": {"id": "sess_2"}, "transport": {"type": "webrtc", "sdp": answer_sdp()}}),
        )));
        let created = s.create_session(&offer, None, None, None, vec![]).unwrap();
        assert_eq!(created.id, "sess_2");
        assert_eq!(s.state(), ConversationState::Listening);
    }

    #[test]
    fn base_url_trailing_slash_trimmed() {
        let mut s = LiveSession::new(
            FakeLiveTransport::ok_session("s", &answer_sdp()),
            Some("https://example.test/v1///"),
            "k",
        );
        let offer = build_sdp_offer(&offer_params()).unwrap();
        s.create_session(&offer, None, None, None, vec![]).unwrap();
        assert_eq!(
            s.transport().requests[0].0,
            "https://example.test/v1/live/sessions"
        );
    }
}
