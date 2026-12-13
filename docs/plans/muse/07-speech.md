# Speech

Dev mode: not set by the owner yet; written to the strictest level (sensitive). Start the next eligible task after its prerequisite has been accepted.

**Goal**

Use `text_to_speech` to generate playable speech in a CLI turn or deliver voice notes in a messaging turn. Transcribe
incoming voice messages through the configured provider. Use push-to-talk and receive spoken replies in the terminal UI.

**State today**

Baseline `2c2ff29`. `crates/hermes-media/src/tts.rs` has `TtsProvider`, `HttpTtsClient` and `PiperTts`.
`crates/hermes-media/src/stt.rs` has `SttProvider`, `HttpSttClient` and feature-gated `WhisperLocalStt`.
`crates/hermes-gateway/src/adapter.rs` defines `PlatformAdapter::send_voice`. Telegram implements it in
`crates/hermes-telegram/src/adapter.rs`. `crates/hermes-tui-gateway/src/inventory.rs` lists `voice.record`.
`crates/hermes-agent/src/turn_factory.rs::build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`
registers image/video generation without a speech handler. `crates/hermes-daemon/src/serve.rs::LoggingHandler::handle`
only logs inbound metadata. `crates/hermes-cli/src/tui.rs::handle_tui_command` returns a voice-unavailable notice.

**Upstream reference**

`tools/tts_tool.py::text_to_speech_tool`, `TTS_SCHEMA`, `_tts_schema_overrides`, `_text_to_speech_single`.
`speech/synthesis/providers.py`, `speech/transcription/transcriber.py`, `speech/transcription/cloud.py`.
`speech/voice/mode.py`, `tui_gateway/methods_voice.py` and `hermes_cli/cli_voice_mixin.py`.

**Threat sketch**

Speech can carry personal data and provider credentials.
Chat senders and model arguments can supply hostile text, filenames and attachments.
Keep keys in provider transport. Limit file size, provider response size and subprocess time.
Write only under the existing artifact root. Deliver only artifacts owned by the current turn.
Keep microphone capture session-owned and stop it on disable, interrupt or disconnect.

**Decisions**

- Start with HTTP providers and existing media clients. Vendor SDKs would add dependencies.
- Use typed results and plan-01 topic and receipt handling. Parsing model-written MEDIA tags would lose send provenance.
- Honor the operator-selected provider. An unknown TTS selection is a setup error because Edge fallback redirects text.
- Constrain writes to profile audio storage with no clobber. Upstream permits wider paths and replacement.
- Bound in-memory audio independently of vendor quotas. Split long uploads instead of allocating against gigabyte quotas.
- Use direct argv for operator-installed providers. Upstream shell templates need an explicit argv migration.
- Use the existing Ratatui app for voice. A remote recorder would add device ownership and authorization surfaces.
- Apply explicit call speed over configurable defaults on speed-capable engines so the documented override takes effect.
- Use installed packages and models. Python's lazy install is a separate package-management concern.
- Direct keys ship first. Managed Nous and xAI OAuth depend on shared entitlement and origin-pinned auth resolution.

**Interfaces**

Existing async traits remain the provider boundary. New constructors take already resolved credentials and an injected
`Arc<dyn HttpTransport>`. The provider constructors do zero I/O. Keys never appear in a public response.
Providers return actual encoded bytes and format from `synthesize`, and trimmed `Transcript.text` from `transcribe`.
All speech HTTP clients use `HttpTransport::execute_limited` with a 16 MiB TTS cap or 1 MiB STT response cap,
and a 60-second per-request timeout unless `stt.openai.timeout` overrides it. Existing generic callers keep their APIs.
Routes below are outbound provider routes. There is no new public HTTP route or SQL.

```rust
// hermes_media::speech_config
pub struct SpeechConfig<'a> { /* borrowed view over merged serde_json::Value */ }
impl<'a> SpeechConfig<'a> {
    pub fn new(config: &'a serde_json::Value) -> Self;
    pub fn tts_provider(&self) -> &str;
    pub fn stt_provider(&self) -> Option<&str>;
    pub fn stt_enabled(&self) -> bool;
    pub fn section(&self, surface: &str, provider: &str) -> &'a serde_json::Value;
    pub fn stt_language(&self, provider: &str, env: Option<&str>) -> Option<String>;
}
```

`stt_provider()` distinguishes absent/blank from explicit `local`. Trim/lowercase names in the resolver, which retains
a distinct `nous` selection for auth. `section` supplies JSON null for missing or non-object sections.
Configured keys default to the values in `hermes-config/src/default_config.json` via `default_config`.
Tasks pin wire defaults for callers of a partial config. API keys are optional fields with no persisted default.

Config defaults further constrain provider wire values given in each task. Missing keys have no stored secret default.

| Config | Default or use |
| --- | --- |
| `tts.provider` | edge. HTTP choices openai, deepinfra, elevenlabs, mistral, xai, minimax, gemini. |
| Local/custom TTS | piper, neutts, kittentts, configured command name |
| `tts.speed`, `tts.<provider>.speed` | 1.0, provider inherits global where supported |
| `tts.<provider>.max_text_length` | Positive integer optional, S10b provider/model defaults |
| `tts.delivery_profiles.<platform>.{max_file_bytes,safety_ratio}` | Telegram 50 MiB, Discord/default 10 MiB, .85 |
| `stt.enabled`, `stt.echo_transcripts` | true, true |
| `stt.provider` | absent = local → local_command → groq → openai → mistral → xai → elevenlabs → deepinfra |
| `stt.language`, `stt.<provider>.language` | en, blank. ElevenLabs also accepts language_code. |
| `stt.cloud_trim_silence`, `stt.cloud_trim_threshold_db`, `stt.cloud_trim_keep_ms` | true, -40, 300 |
| `stt.openai.timeout`, `stt.openai.max_retries` | 60 seconds, 1 retry |
| `voice.auto_tts`, `voice.auto_tts_mode` | false, all |
| `voice.record_key`, `voice.submit_mode`, `voice.stop_phrases` | ctrl+b, direct, ["stop"] |
| `voice.silence_threshold`, `voice.silence_duration`, `voice.max_recording_seconds` | 200 RMS, 3s, 120s |
| `voice.barge_in`, `voice.barge_in_threshold_multiplier`, `voice.barge_in_grace_seconds` | true, 3.0, 0.5s |
| `voice.beep_enabled`, `voice.beep_volume` | true, 0.3 |
| Result types | Media owns `TtsResult { audio, format, provider, model }`, `AudioUpload` and `Transcript`. |
| Tool JSON | S12 defines synthesis JSON. S03b defines ElevenLabs search JSON. |
| Messaging | Uses plan 01 `Event`, `RemoteFile`, `Route`, `ChatTurn` and send ledger. |

`nous` is the explicit managed OpenAI audio alias. Until the shared entitled route exists, it has a named refusal.
The Rust terminal owns hardware. No new JSON-RPC or WebSocket method is needed for mic access.

**Tasks**

HOT abbreviations Media, Tools, Agent, Daemon, Voice and CLI refer to the corresponding `crates/hermes-*` crate.
Use the paths listed by each task. `lib` means `src/lib.rs`; `manifest` means `Cargo.toml`.
Use in-crate FakeTransport in media tests. Tools/Agent fixtures implement the same public HttpTransport trait.
Rust `hermes-tools/src/image_generate.rs::ScriptedTransport` shows the local fixture pattern.

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| S01 | Speech config and defaults | S | — | Media lib |
| S02 | OpenAI-family synthesis | M | S01 | Media lib |
| S03 | ElevenLabs synthesis | S | S01 | Media lib |
| S03b | ElevenLabs voice discovery | M | S03 | Media lib |
| S04 | Mistral and xAI synthesis | M | S01 | Media lib |
| S05 | MiniMax synthesis | M | S01 | Media lib |
| S05b | Gemini synthesis | M | S01 | Media lib |
| S06 | Bound and validate audio input | M | — | Media lib |
| S06b | Cloud STT long recordings and silence trim | M | S06 | Media lib |
| S06c | Normalize CAF and Silk input | M | S06 | Media lib |
| S07 | OpenAI and Groq transcription | M | S01, S06 | Media stt.rs |
| S07b | OpenAI container and transient retries | M | S06, S07 | Media stt.rs |
| S08 | Mistral, xAI and ElevenLabs transcription | M | S07 | Media stt.rs |
| S09 | Scoped speech credentials and endpoints | M | S01 | Agent turn_factory.rs |
| S09b | DeepInfra speech catalog | S | S09 | Agent speech.rs |
| S09c | HTTP synthesis factory | M | S02–S05b, S09b | Agent speech.rs |
| S09d | HTTP STT factory | M | S06b, S06c, S07b, S08, S09b | Agent speech.rs |
| S10 | Spoken text cleanup | M | — | Tools lib |
| S10b | TTS Unicode chunking and limits | S | S10 | Tools speech_text.rs |
| S11 | Verify and convert speech containers | M | S06 | Media lib |
| S11b | Pack audio delivery files under caps | M | S11 | Media ffmpeg.rs |
| S11c | Publish speech artifacts safely | M | S11b | Tools lib |
| S12 | Tool schema, arguments and results | M | S03b, S10b, S11c | Tools lib |
| S13 | Register CLI and shared turn tool | M | S09c, S12 | Agent turn_factory.rs |
| S13b | Dashboard TTS toolset inventory | S | S13 | Daemon dashboard_api_ext.rs |
| S14a | Typed speech outbox on chat turns | M | S13, plan 01 tasks 14/15/28 | Agent turn_factory.rs, Daemon messaging.rs |
| S14 | Voice note delivery | S | S14a, plan 01 tasks 10/16/19/28/33 | Daemon messaging.rs |
| S15 | Incoming voice transcription | M | S06b/S06c/S09d, plan 01 tasks 08/11/19/28/33 | Daemon messaging.rs |
| S15b | Automatic replies on voice input | M | S14, S15 | Daemon messaging.rs |
| S16 | Edge synthesis and bounded sidecar runner | M | S09c | Media lib, Agent speech.rs |
| S17 | Command TTS and Piper | M | S16 | Media speech_command.rs, Agent speech.rs |
| S17b | NeuTTS and KittenTTS optional sidecars | M | S17 | Agent speech.rs |
| S18 | Local PCM and Whisper file adapter | M | S06c | Media lib |
| S18a | Local command transcription | M | S16, S18 | Media speech_command.rs |
| S18b | Resolve local STT and passive fallback | M | S09d, S15, S18a | Agent speech.rs, Daemon messaging.rs |
| S19 | Terminal recording policy | M | — | Voice lib, CLI tui.rs |
| S20a | Terminal voice worker and device lifetime | M | S18b, S19 | CLI tui.rs, manifest |
| S20 | Terminal voice controls and transcript handling | M | S20a | CLI tui.rs |
| S20b | Terminal spoken replies | M | S13, S20 | CLI tui.rs, voice_mode.rs |
| S20c | Terminal voice interruption | M | S20b | CLI tui.rs, voice_mode.rs |
| S21 | Offline vertical acceptance fixture | M | S13b, S15b, S17b, S18b, S20c | Daemon messaging.rs |

### S01 · Speech config and defaults · S

Files
- New `crates/hermes-media/src/speech_config.rs`, `SpeechConfig` and inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod speech_config`.

Read first
- Rust `default_config` in `hermes-config/src/lib.rs`, `FileConfigStore::with_default_config` in `file_backend.rs`.
- Python `tools/tts_tool.py::_get_provider`, `speech/transcription/transcriber.py::is_stt_enabled`,
  `_resolve_stt_language`, `_get_provider`.

Tests first
- `speech_defaults_distinguish_implicit_stt` in the new module, empty object → `edge`, `None`, enabled.
- `speech_language_ignores_blank_hints`, ElevenLabs language blank and language_code `" pt "` → `Some("pt")`.
- `speech_disabled_and_null_sections`, false enabled and null vendor config → disabled and null.
  These fail because the config view is absent.

Do

1. Implement the signatures in Interfaces with serde_json indexing and `as_object/as_str/as_bool`.
2. Return `edge` for absent, non-string or blank `tts.provider`. Return `None` for absent or blank `stt.provider`.
   For false `stt.enabled` retain the provider and report disabled. Mirror Python `utils/env.py::is_truthy_value`:
   null/missing uses true, string true only for trimmed 1/true/yes/on, other JSON values use Python truthiness.
3. Return first nonblank hint in provider `language`, ElevenLabs `language_code`, `stt.language`, then injected env.
   Trim each hint, preserve case, read no files or environment here.

Accept `cargo test -p hermes-media speech_config::tests` → three tests pass.

If `stt.provider` is absent in the default JSON, preserve its absence. It carries the distinction tested here.

### S02 · OpenAI-family synthesis · M

Files
- Existing `crates/hermes-media/src/tts.rs`, `TtsRequest`, `HttpTtsClient::build_body` and `synthesize`.

Read first
- Rust `TtsRequest::new`, `HttpTtsClient::new`, `HttpTransport::execute_limited` in `transport.rs`.
- Python `speech/synthesis/openai_compatible.py::_generate_openai_tts`, `_generate_deepinfra_tts`,
  `_openai_speech_create_with_format_fallback`, `_is_response_format_rejection`, `_openai_extra_body`.

Tests first
- In `tts.rs` add `openai_speech_omits_defaults_and_maps_ogg`. Use fake transport and request
  `ogg`, speed `1.0`, instructions `"slowly"`; capture `response_format:"opus"`, instructions, and absent speed.
- `openai_speech_retries_only_explicit_opus_rejection`. Fake 400 containing `response_format` then 200 MP3
  → two calls with distinct idempotency keys and result format `mp3`. Repeat with 401 → one call.
  Both fail against today's single request with the raw requested format.

Do

1. Extend `TtsRequest` with `pub instructions: Option<String>`, default `None` in `new`.
   Preserve `HttpTtsClient::new`. Add
   `pub fn with_openai_options(self, language: Option<String>, consent_attestation: Option<String>) -> Self`.
2. POST `{base}/audio/speech`, Bearer auth, body `{"model":M,"input":T,"voice":V,"response_format":F}`.
   Treat `ogg` and `opus` as wire `opus`. Include clamped non-default speed, nonempty `instructions`,
   optional nonempty `lang_code` and `consent_attestation`. Use `uuid::Uuid::new_v4()` for a fresh
   `x-idempotency-key` per attempt.
3. Reuse the 16 MiB bounded transport call. Retry with MP3 once only for a 400/422 explicitly rejecting
   the Opus format per `_is_response_format_rejection`. Use vendor body only for classification.
   Return the response bytes and actual result format. Reject empty bodies and non-success status.
4. The resolver supplies OpenAI defaults `gpt-4o-mini-tts`, `alloy`, `https://api.openai.com/v1`; DeepInfra
   uses this client with catalog-selected model, `default` voice and its own key. No catalog request here.

Accept `cargo test -p hermes-media tts::tests` → green, including existing client and Piper tests.

If any in-tree caller constructs `TtsRequest` by literal outside this file, add instructions through an
additive default method on `TtsProvider` instead and update the interface record before proceeding.

### S03 · ElevenLabs synthesis · S

Files
- New `crates/hermes-media/src/tts_elevenlabs.rs`, `ElevenLabsTts`, constructor, synthesis and inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod tts_elevenlabs`.

Read first
- Rust `HttpTtsClient::synthesize` in `tts.rs`, `HttpTransport::execute_limited` in `transport.rs`.
- Python `speech/synthesis/providers.py::_generate_elevenlabs`, `_elevenlabs_environment_kwargs`,
  `tools/tts_tool.py::_apply_voice_override`.

Tests first
- `elevenlabs_opus_and_voice_override` in the new module, fake 200 and Ogg request with override `ABCDEFGH`.
  Assert URL path uses that voice, query is `output_format=opus_48000_64`, header is `xi-api-key`, output is `ogg`.
- `elevenlabs_rejects_invalid_voice_id_before_http`, override `"bad/voice"` gives invalid argument and zero calls.
  No client exists before this task.

Do

1. Add `ElevenLabsTts::new(base: &str, key: String, model: String, voice: String,`
   `transport: Arc<dyn HttpTransport>) -> Result<Self>`. Validate base with `validate_base_url`.
   Default base `https://api.elevenlabs.io`, model `eleven_multilingual_v2`, voice `pNInz6obpgDQGcFmaJgB`.
2. Use the configured voice unless `TtsRequest.voice` is supplied. Trim override and validate 8–64 ASCII
   alphanumerics. Error follows `_apply_voice_override`. Validate configured voice by the same rule for URL safety.
3. POST `/v1/text-to-speech/{voice_id}?output_format=...` with `{"text":T,"model_id":M}` and `xi-api-key`.
   Use `opus_48000_64` for Ogg/Opus and `mp3_44100_128` otherwise. Return bytes as `ogg` or `mp3`.
   Ignore speed and instructions. Error on non-2xx, oversized body or empty audio.

Accept `cargo test -p hermes-media tts_elevenlabs::tests` → two tests pass.

If the configured base ends in `/v1`, normalize it once at construction to avoid joining two `/v1` components.

### S03b · ElevenLabs voice discovery · M

Files
- New `crates/hermes-media/src/elevenlabs_voices.rs`, `find_voices_schema`, `search_voices`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod elevenlabs_voices`.

Read first
- Rust `HttpResponse::json` and `FakeTransport::captured` in `transport.rs`.
- Python `tools/tts_elevenlabs_voices.py::FIND_VOICES_SCHEMA`, `search_voices`, `_request_params`, `_voice_row`,
  `_next_page`. Copy schema enums, description limit and supported sort values from those constants.

Tests first
- `library_defaults_and_compacts_rows`, `{}`, fixture with `has_more:true,total_count:9`, nested gender label and rate 1.
  Expect page size 20, page 0, `next_page:"1"`, total 9, flattened gender, no credit_rate.
- `account_cursor_is_encoded`, cursor `"a+b&c"`, page size 1000 → literal cursor survives URL decode, max size 100,
  and next cursor from `next_page_token`. Library rejects same cursor locally. Search helpers are currently absent.

Do

1. Add `pub fn find_voices_schema() -> serde_json::Value` and
   `pub async fn search_voices(transport: &dyn HttpTransport, base: &str, key: &str, configured_voice: Option<&str>,`
   `find: &serde_json::Value) -> Result<serde_json::Value>`. Use the existing URL percent-encoding approach in
   `hermes-media/src/transport.rs::join_url` for the path and encode each query value as bytes (RFC 3986 unreserved).
2. Require an object. Source defaults to `library`, valid also `account`. Trim query/page; lowercase filters and sort.
   Library GET `/v1/shared-voices`, query `page`, default sort `usage_character_count_1y`, optional `use_cases`.
   Account GET `/v2/voices`, `include_total_count=false`, optional `next_page_token`. Both use `search` for query.
3. Send JSON accept and `xi-api-key`. Require status 200 and JSON, bounded to 1 MiB and 20 seconds.
   Other library sorts are trending, cloned_by_count, created_date. Clip descriptions at 240 chars.
   Project only documented voice fields. Map success to
   `{"success":true,"source":S,"count":N,"voices":[...],"next_page":P,"configured_voice_id":V}`, optional `total`.
   A non-JSON body yields `ElevenLabs voice search returned a non-JSON body`. Sanitize all remote error details.

Accept `cargo test -p hermes-media elevenlabs_voices::tests` → two tests pass.

If the library page overflows u64, return the same invalid-library-page error as for other invalid cursors.

### S04 · Mistral and xAI synthesis · M

Files
- New `crates/hermes-media/src/tts_cloud.rs`, `MistralTts`, `XaiTts`, `XaiTtsOptions`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod tts_cloud`.

Read first
- Rust `HttpTtsClient::synthesize` and `clamp_speed` in `tts.rs`, `HttpBody::Json` in `transport.rs`.
- Python `speech/synthesis/providers.py::_generate_mistral_tts`, `_generate_xai_tts`,
  `_apply_xai_auto_speech_tags`, `_clamped_number`, and `tests/tools/test_tts_mistral.py` fixtures.

Tests first
- `mistral_decodes_audio_data`, mock JSON `{"audio_data":"YXVkaW8="}` and Ogg request → bytes `audio`,
  model `voxtral-mini-tts-2603`, `response_format:opus`, no instructions field.
- `xai_minimal_and_optional_fields`, first MP3 default → precisely text/voice_id/language. Then WAV,
  speed 9 and latency 5 → WAV with sample rate 24000, speed 1.5, latency 2, no WAV bit_rate. Clients absent today.

Do

1. Add `MistralTts::new(base: &str, key: String, model: String, voice: String,`
   `transport: Arc<dyn HttpTransport>) -> Result<Self>`. Default base `https://api.mistral.ai/v1`, model
   `voxtral-mini-tts-2603`, voice `c69964a6-ab8b-4f8a-9465-ec0925096ec8`. POST `/audio/speech` with Bearer and
   `{"model":M,"input":T,"voice_id":V,"response_format":F}`. Decode nonempty `audio_data` using existing base64 crate.
2. Add `XaiTts::new(base: &str, key: String, options: XaiTtsOptions,`
   `transport: Arc<dyn HttpTransport>) -> Result<Self>`. Fields are `voice_id: String`, `language: String`,
   `sample_rate: u32`, `bit_rate: u32`, `speed: Option<f32>`, `optimize_streaming_latency: u8`,
   `text_normalization: bool`, `auto_speech_tags: bool`. Default values `eve/en/24000/128000/None/0/false/false`.
3. POST `{base}/tts` (default base `https://api.x.ai/v1`) with Bearer and `{"text":T,"voice_id":V,"language":L}`.
   Port deterministic optional text tags from `_apply_xai_auto_speech_tags`; preserve text with existing tags.
   Include `output_format:{codec,sample_rate?,bit_rate?}` only when WAV or non-default rates. Omit zero rates.
   Override config speed with request speed. Omit speed 1.0, latency 0 and false normalization. Clip to Python bands.
4. Both clients use shared response limit and timeout, reject empty audio, and implement `TtsProvider`.
   xAI returns actual MP3 or WAV bytes. Mistral returns requested format, mapping wire Opus back to Ogg.

Accept `cargo test -p hermes-media tts_cloud::tests` → two tests pass.

If Mistral's live JSON shape differs, verify the installed SDK's operation path/serialized keys before changing it.
Python here verifies the SDK operation and decoded attribute; its HTTP fixture is provisional until confirmed.

### S05 · MiniMax synthesis · M

Files
- New `crates/hermes-media/src/tts_minimax.rs`, `MiniMaxTts`, `MiniMaxTtsOptions` and inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod tts_minimax`.

Read first
- Rust `HttpTtsClient::synthesize` in `tts.rs`, `HttpResponse::header` in `transport.rs`.
- Python `speech/synthesis/providers.py::_generate_minimax_tts`, `_resolve_minimax_tts_runtime`,
  `_raise_minimax_api_error`.

Tests first
- `minimax_v2_decodes_hex`, fake 200 `{"base_resp":{"status_code":0},"data":{"audio":"616263"}}` → `abc`.
  Assert nested defaults and existing `GroupId` survives a distinct configured override.
- `minimax_legacy_requires_audio_success`, 200 `audio/mpeg` gives bytes, 401 with same MIME gives typed status;
  v2 call with nonzero status or malformed hex gives error. New provider has no prior implementation.

Do

1. Add `MiniMaxTts::new(endpoint: &str, key: String, options: MiniMaxTtsOptions,`
   `transport: Arc<dyn HttpTransport>) -> Result<Self>`. Endpoint includes the complete path; preserve query.
   Resolver handles region and uses `https://api.minimax.io/v1/t2a_v2` or `https://api.minimaxi.com/v1/t2a_v2`.
2. Options fields `model: String`, `voice_id: String`, `group_id: Option<String>`, `speed: f32`, `vol: f32`,
   `pitch: i32`, `emotion: String`, `sample_rate: u32`, `bitrate: u32`. Use defaults
   `speech-02-hd/English_expressive_narrator/None/1.0/1.0/0/neutral/32000/128000`.
3. POST Bearer JSON. Append encoded `GroupId` only if absent. If URL contains `t2a_v2`, send
   `{"model":M,"text":T,"voice_setting":{"voice_id":V,"speed":S,"vol":L,"pitch":P,"emotion":E},`
   `"audio_setting":{"sample_rate":R,"bitrate":B,"format":"mp3","channel":1}}`.
   Check `base_resp.status_code == 0` and decode even-length nonempty hex `data.audio`. Include numeric code in errors.
4. Legacy POST `{"model":M,"text":T,"voice_id":V}`; accept nonempty audio MIME only on 2xx.
   Keep the 16 MiB body cap and report actual format MP3 for v2. For legacy use detected format in artifact delivery.
   Use configured speed for MiniMax as upstream does. Per-call speed applies to OpenAI-family and xAI.

Accept `cargo test -p hermes-media tts_minimax::tests` → two tests pass.

If the legacy server answers JSON, emit a typed upstream status/configuration error without its raw body.

### S05b · Gemini synthesis · M

Files
- New `crates/hermes-media/src/tts_gemini.rs`, `GeminiTts`, `compose_gemini_prompt`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod tts_gemini`.

Read first
- Rust `HttpTtsClient::synthesize` in `tts.rs`, `pcm16le_bytes` in `audio.rs`.
- Python `speech/synthesis/providers.py::_generate_gemini_tts`, `_compose_gemini_tts_prompt`,
  `_read_gemini_persona_prompt` and `speech/synthesis/delivery.py::_wrap_pcm_as_wav`.

Tests first
- `gemini_pcm_is_wrapped_and_key_is_header_only`, fake first candidate with text then `inlineData.data:"AQI="`.
  Assert 24 kHz mono 16-bit RIFF with samples `01 02`, key only in header, and AUDIO request.
- `gemini_handles_snake_case_and_rejects_bad_pcm`, accept `inline_data`, reject odd byte counts and absent data.
  No Gemini speech client exists before the task.

Do

1. Add `GeminiTts::new(base: &str, key: String, model: String, voice: String, persona: String,`
   `max_chars: usize, transport: Arc<dyn HttpTransport>) -> Result<Self>`. Normalize base as
   `agent/gemini_urls.py::normalize_gemini_base_url`. Defaults `https://generativelanguage.googleapis.com/v1beta`,
   `gemini-2.5-flash-preview-tts`, `Kore`, empty persona, 32,000 chars.
2. Expose `pub fn compose_gemini_prompt(text: &str, persona: &str) -> String` with Python's compose format.
   Check composed character count before transport. Accept persona text only from operator-owned configuration.
3. POST `/models/{model}:generateContent` with `x-goog-api-key` and
   `{"contents":[{"parts":[{"text":T}]}],"generationConfig":{"responseModalities":["AUDIO"],`
   `"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":V}}}}}`.
4. Require 200. Decode first candidate's first inline data part to nonempty aligned PCM. Write WAV header with fixed
   sample rate 24,000, 1 channel, 16 bits, then PCM bytes. Return `wav`; delivery selects target container.
   Auxiliary automatic Gemini audio-tag rewriting is deferred with the auxiliary speech features listed below.

Accept `cargo test -p hermes-media tts_gemini::tests` → two tests pass.

If the response declares a conflicting PCM MIME rate or codec, reject it rather than stamping an invalid WAV.

### S06 · Bound and validate audio input · M · **STRONG**

Files
- New `crates/hermes-media/src/speech_audio.rs`, `validate_audio`, `read_audio_upload`, `upload_limit`, inline tests.
- Existing `crates/hermes-media/src/ffmpeg.rs`, `Ffmpeg::speech_probe`, `Ffmpeg::run_speech_ffmpeg`.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod speech_audio`.

Read first
- Rust `AudioUpload::new` in `stt.rs`, `Ffmpeg::probe`, `run`, `transcode_for_stt_args`, `extract_audio_args`.
- Python `speech/transcription/audio.py::_validate_audio_source_file`, `_validate_audio_file`,
  `speech/transcription/chunking.py::upload_limit`, `speech/transcription/settings.py::SUPPORTED_FORMATS`.

Tests first
- `audio_upload_rejects_empty_unknown_and_over_limit` in `speech_audio.rs`, zero-byte WAV, nonempty TXT,
  five-byte Ogg with cap 4 → no upload. Five-byte OGG at cap 5 → MIME audio/ogg. No bounded reader today.
- `speech_probe_disables_external_input` in `ffmpeg.rs`, assert argv has explicit local protocols,
  demuxer allowlist, single input argv and no stdout path. Current ffmpeg probe is shared and more permissive.

Do

1. Add `pub fn upload_limit(provider: &str, model: &str) -> (usize, Option<f64>)`. Byte caps in MiB:
   25 OpenAI/Groq/default, 500 Mistral/xAI, 5120 MiB minus 1 byte ElevenLabs. Use saturating usize arithmetic
   or clamp via u64 conversion on 32-bit. Duration caps 3600 Mistral, 600 whisper-1, 450 gpt-4o[-mini]-transcribe.
   Other models no cap. Separately set `MAX_SPEECH_SOURCE_BYTES: usize = 128 * 1024 * 1024` for Rust ingestion.
2. Add `pub async fn validate_audio(path: &Path) -> Result<u64>` and
   `pub async fn read_audio_upload(path: &Path, max_bytes: usize) -> Result<AudioUpload>`.
   Caller supplies an owned staging file. Reject symlinks, nonfiles, empty bytes and unsupported suffixes before I/O.
   Permit case-insensitive mp3/mp4/mpeg/mpga/m4a/wav/webm/ogg/oga/opus/aac/flac/caf/silk/aif/aiff.
   Open once, check opened metadata, then read at most limit+1 with an async take. Map extensions to audio MIME.
   Use upstream error prefixes `File not found:`, `Unsupported format:`, `File too large:`; use basename only.
3. Add `pub async fn Ffmpeg::speech_probe(&self, input: &Path) -> Result<Probe>` and
   `pub async fn Ffmpeg::run_speech_ffmpeg(&self, input: &Path, output_args: &[String]) -> Result<()>`.
   Use `validate_argv_path`, `-nostdin` for ffmpeg, local protocol and demuxer allowlists before `-i`,
   no stdin or network, no subresource references, process timeout with kill-on-drop, and safe errors.
   Accept file inputs owned by a private temp dir. Allow demuxers corresponding to the accepted formats only.
   Bound converter disk output with an ffmpeg `-fs` cap and process timeout. Treat a capped or malformed
   output as a failed conversion. Check actual size/duration before uploading or reading converter output.

Accept `cargo test -p hermes-media speech_audio::tests` and `cargo test -p hermes-media ffmpeg::tests` → green.

If a codec requires nested reads to decode, reject it on this boundary or isolate its decoder. Keep generic ffmpeg
paths and their existing tests unchanged.

### S06b · Cloud STT long recordings and silence trim · M

Files
- New `crates/hermes-media/src/stt_prepare.rs`, `transcribe_file`, `SttPrepOptions`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod stt_prepare`.

Read first
- Rust `Ffmpeg::transcode_for_stt_args` and `STT_M4A_ENCODE_ARGS` in `ffmpeg.rs`.
- Python `speech/transcription/chunking.py::transcribe_oversized`, `_cut_points`, `_split`,
  `speech/transcription/audio.py::_trim_silence_for_cloud_stt`.

Tests first
- `oversized_duration_splits_and_preserves_order`, use a short generated WAV and a tiny test segment cap.
  Fake STT returns `first`/ `second`, expect `first second` and each upload fits both caps.
- `trim_retains_original_when_result_is_all_silence`, 13 seconds of silent WAV → original upload,
  including the original filename. File-to-provider orchestration is missing. Mark ffmpeg-dependent cases explicitly.

Do

1. Add `pub struct SttPrepOptions { pub trim_silence: bool, pub threshold_db: i32, pub keep_ms: u32 }` default
   `true/-40/300`. Add `pub async fn transcribe_file(provider: &dyn SttProvider, path: &Path,`
   `opts: &SttOptions, prep: &SttPrepOptions, ffmpeg: &Ffmpeg) -> Result<Transcript>`.
2. Validate S06 first. Probe when needed. For cloud audio ≥12 seconds, best-effort trim with
   `silenceremove=start_periods=1:start_threshold={db}dB:start_silence={s}:stop_periods=-1:`
   `stop_threshold={db}dB:stop_silence={s}`, retaining only a nonempty smaller output at least
   `max(0.3,2*s)` seconds long. Pass original on trim failure and on missing ffmpeg.
3. Use the lesser of the provider byte limit and 25 MiB per in-memory segment. If duration or size is too large,
   transcode to 16 kHz mono AAC then segment on pauses using Python's 90% headroom and 60s lookback cap.
   Use sequential clips with a deterministic temporary part-name sequence and at most 64 segments.
   Recheck every part's measured size/duration before first upload. Never transmit an over-limit part on split failure.
4. Transcribe clips in order with unchanged hints, join nonblank texts with one space, propagate the first error,
   and return no partial transcript as success. Keep temporary files under one `TempDir` and drop it on all exits.

Accept `cargo test -p hermes-media stt_prepare::tests` → both tests pass on a host with ffmpeg and ffprobe.

If ffprobe cannot measure duration and input fits byte limit, attempt the vendor request as upstream does. If
splitting is required and duration is unknown, report the same `File too large: ... and it could not be split` prefix.

### S06c · Normalize CAF and Silk input · M

Files
- Existing `crates/hermes-media/src/stt_prepare.rs`, add `normalize_voice_input` and call it in `transcribe_file`.

Read first
- Rust `Ffmpeg::extract_audio_args` in `ffmpeg.rs` and S06 `validate_audio`.
- Python `speech/transcription/audio.py::_convert_caf_to_wav`, `_prepare_audio_for_transcription`.

Tests first
- `caf_converts_before_upload`, ffmpeg-generated CAF fixture → fake provider receives a WAV with `RIFF` header.
- `silk_refuses_without_opt_in_decoder`, small Silk source with no explicit sidecar → named optional decoder error
  and zero provider calls. Current path would attempt vendor upload with original suffix.

Do

1. Before cloud trim/split, convert CAF to 16 kHz mono WAV in a private temp directory through S06.
   Report `CAF audio could not be converted to WAV.` on missing converter or invalid output.
2. Add optional `pub silk_decoder: Option<PathBuf>` to `SttPrepOptions`, default None, set from operator-only
   `stt.silk.decoder`. Program contract argv `[input_path, output_wav_path]`, no shell, clean env, timeout 300s.
   Check Silk source ≤25 MiB before launching. Validate generated WAV, cap bytes, delete temp on exit.
   Default refusal mirrors Python's `Unsupported format: .silk.` prefix and names the Rust decoder setting.
   A packaged decoder and first-use package installation are out of scope.

Accept `cargo test -p hermes-media stt_prepare::tests` → green, including both new cases.

If the system does not have ffmpeg, the CAF fixture test can report explicit skip. The Silk refusal always runs.

### S07 · OpenAI, Groq and DeepInfra transcription · M

Files
- Existing `crates/hermes-media/src/stt.rs`, extend `HttpSttClient` and add inline tests.

Read first
- Rust `HttpSttClient::build_parts`, `parse_response`, `transcribe`, `HttpBody::Multipart` in `transport.rs`.
- Python `speech/transcription/cloud.py::_transcribe_openai`, `_transcribe_groq`, `_transcribe_deepinfra`,
  `speech/transcription/command.py::_enforce_prompt_length_limit`.

Tests first
- `groq_text_response_and_model_remap`, request OpenAI model with prompt >896 Unicode chars. Expect
  `whisper-large-v3-turbo`, prompt as upstream caps it, and trimmed plain response `hello`.
- `openai_gpt_transcribe_uses_languages`, language en, JSON response fixture → repeated-array multipart shape
  and no singular language field. `compatible_json_error_is_never_text` asserts a 200 JSON error is rejected.
  Existing client always expects a JSON text field and sends singular language.

Do

1. Add `pub enum OpenAiSttDialect { OpenAi, Groq, DeepInfra }` and
   `pub fn with_openai_dialect(self, dialect: OpenAiSttDialect, timeout: Duration) -> Self`.
   Preserve generic `new` behavior unless this builder is used.
2. POST `{base}/audio/transcriptions`, Bearer, file field `file` and `model`.
   Groq always requests `response_format=text`; Whisper-1 does too, others `json`. Send `languages[]` for
   `gpt-transcribe` and `language` otherwise. Append nonblank prompt using upstream's last-896-character cap.
   For Groq remap OpenAI catalog IDs and retired distil model. For native OpenAI remap Groq catalog IDs and retired
   model. DeepInfra model passes through. Use settings.py model lists; leave generic client's model policy alone.
3. Read ≤1 MiB with timeout; parse JSON `text` and optional `language`. Extract a JSON string as text when valid.
   Accept plain UTF-8 only on text-format requests and reject JSON-shaped errors even if MIME says text.
   Return trimmed text. Never copy provider error detail into user text.
4. Defaults supplied by resolver: OpenAI `whisper-1`, Groq `whisper-large-v3-turbo`, DeepInfra tagged catalog ID.
   Existing plain `HttpSttClient::new` callers keep prior wire contract.

Accept `cargo test -p hermes-media stt::tests` → old and new tests pass.

If a compatible backend rejects `languages[]`, retain the OpenAI contract. The local OpenAI SDK's
`BaseClient._serialize_multipartform` uses `array_format="brackets"`.

### S07b · OpenAI container and transient retries · M

Files
- Existing `crates/hermes-media/src/stt.rs`, extend `HttpSttClient::transcribe`; inline tests.

Read first
- Rust `Ffmpeg::transcode_for_stt_args`, `STT_M4A_ENCODE_ARGS` in `ffmpeg.rs`.
- Python `speech/transcription/cloud.py::_transcribe_openai` and
  `speech/transcription/audio.py::_transcode_audio_for_stt`.

Tests first
- `openai_retries_rejected_container_as_m4a_once`, valid synthetic Ogg fixture, fake 400 body `unsupported`
  then 200 text; second upload is M4A and same model. A 401 → one request. Before, first status ends the call.

Do

1. Only for OpenAI and DeepInfra dialects, classify 5xx or 400 with the exact upstream substrings
   `unsupported`, `corrupted`, `invalid file`. Never retry plain 401/403/429.
2. Stage original upload privately, transcode using S06 and `STT_M4A_ENCODE_ARGS`, bound new upload using S06.
   Send the second request with the same options. If ffmpeg is missing on 5xx preserve original error.
   Otherwise surface a typed conversion error. No retry recursion or fallback to a different provider.
3. Add `pub fn with_max_retries(self, max_retries: u8) -> Self`, capped at 2, default zero for generic callers.
   OpenAI-only transport or 429 retries use bounded delays of 250ms then 500ms. Container recovery takes
   precedence for 5xx and is limited to one retry. Add `openai_transient_retries_are_bounded`, fake 429,
   429,200 with one retry → two requests and typed status.

Accept `cargo test -p hermes-media stt::tests` → green with ffmpeg present.

If ffmpeg is unavailable, assert 401 and missing-converter behavior separately from the media test.

### S08 · Mistral, xAI and ElevenLabs transcription · M

Files
- Existing `crates/hermes-media/src/stt.rs`, add `RestSttDialect`, extend `build_parts` and `transcribe`.

Read first
- Rust `HttpSttClient::new`, `parse_response`, `MultipartPart::file` in `transport.rs`.
- Python `speech/transcription/cloud.py::_transcribe_mistral`, `_transcribe_xai`, `_transcribe_elevenlabs`,
  `speech/transcription/settings.py::normalize_xai_stt_model`.

Tests first
- `xai_stt_auto_language_omits_format`, old model `grok-stt`, no language but format=true → POST /stt,
  model `grok-voice-transcribe-2.0` and no format/prompt. Add language en → `format:true` as multipart string.
- `scribe_stt_uses_scribe_headers_and_fields`, language en and diarize=true → exact `xi-api-key`, `model_id`,
  `language_code`, `diarize:"true"`, `tag_audio_events:"false"`, with file field only once.
- `voxtral_stt_uses_model_language_prompt`, Mistral fake JSON yields text on /audio/transcriptions.
  The old generic client only sends bearer/model/standard endpoint.

Do

1. Add `pub enum RestSttDialect { Mistral, Xai { format: bool, diarize: bool },`
   `ElevenLabs { diarize: bool, tag_audio_events: bool } }` and
   `pub fn with_rest_dialect(self, dialect: RestSttDialect) -> Self`. Reuse the generic client HTTP/parse path.
2. Mistral default base `https://api.mistral.ai/v1`, `voxtral-mini-latest`, POST `/audio/transcriptions`;
   Bearer/file/model/language/prompt. xAI base `https://api.x.ai/v1`, POST `/stt`, Bearer and file/model.
   Explicit model names pass through except blank/legacy grok-stt → `grok-voice-transcribe-2.0`.
   Include nonblank language, `format:true` only with language and config true (default true), `diarize:true` only if set.
3. ElevenLabs default `https://api.elevenlabs.io/v1`, `scribe_v2`, POST `/speech-to-text` with `xi-api-key`,
   file/model_id, optional language_code, and explicit lower-case diarize/tag_audio_events booleans default false.
   xAI and ElevenLabs ignore prompt. Parse JSON text and optional language with the same safe shape checks as S07.
4. Use existing `SttProvider` result and request limit path. Base URL comes only from operator configuration or fixed
   default. Timeout applies to all five HTTP providers.

Accept `cargo test -p hermes-media stt::tests` → all previously applicable and three new tests pass.

If vendor JSON includes word arrays or timestamps, ignore them. They do not replace the documented text field.

### S09 · Scoped speech credential and endpoint resolution · M · **STRONG**

Files
- New `crates/hermes-agent/src/turn_factory/speech.rs`, `SpeechRoute`, `resolve_speech_route`, inline tests.
- Existing `crates/hermes-agent/src/turn_factory.rs`, export `pub mod speech`.
- Existing `crates/hermes-media/src/speech_config.rs`, add `validated_speech_host` under live-http.

Read first
- Rust `ProfileSecrets::get`, `secret_nonempty`, `media_endpoint`, `config_string_at` in `turn_factory.rs`.
- Python `tools/tool_backend_helpers.py::resolve_provider_secret`, `resolve_openai_audio_api_key`, `read_selection`,
  `speech/synthesis/openai_compatible.py::_resolve_openai_audio_client_config`,
  `speech/transcription/cloud.py::_direct_openai_credentials`, `_resolve_openai_audio_client_config`,
  `speech/synthesis/providers.py::_resolve_minimax_tts_runtime`.

Tests first
- `speech_keys_stay_scoped_and_pinned`, two injected `ProfileSecrets` snapshots and no process env.
  Explicit config key wins for OpenAI, keyless loopback STT sends no bearer. `nous` with direct key only errors.
- `minimax_region_and_key_select_together`, China-only key → China URL, explicit global → missing global key,
  explicit CN with global official URL → refused. These branches are absent.

Do

1. Define `pub enum SpeechKind { Tts, Stt }` and `pub struct SpeechRoute { pub provider: String,`
   `pub base_url: String, pub key: Option<String>, pub managed: bool }` without Debug/Serialize.
   Add `pub fn resolve_speech_route(kind: SpeechKind, provider: &str, config: &serde_json::Value,`
   `secrets: Option<&ProfileSecrets>) -> Result<SpeechRoute, String>`. Profile config strings use the
   existing expansion path. No network or process environment reads. Map known providers to the default URLs below.
2. OpenAI TTS/STT key chain: nonblank `<surface>.openai.api_key` > `VOICE_TOOLS_OPENAI_KEY` >
   `OPENAI_API_KEY`. STT operator-configured loopback/LAN keyless base precedes env as upstream does.
   Suppress the bearer on that branch. `tts.openai.base_url` or `stt.openai.base_url` beats default;
   STT also honors `STT_OPENAI_BASE_URL`. Never inherit a chat model endpoint as a speech endpoint.
3. Resolve `GROQ_API_KEY`, `MISTRAL_API_KEY`, `ELEVENLABS_API_KEY`, `XAI_API_KEY`, `DEEPINFRA_API_KEY`,
   `GEMINI_API_KEY` then `GOOGLE_API_KEY` through the active profile. Groq honors `GROQ_BASE_URL`,
   Gemini `GEMINI_BASE_URL`, DeepInfra `DEEPINFRA_BASE_URL`, xAI STT `XAI_STT_BASE_URL`,
   ElevenLabs STT `ELEVENLABS_STT_BASE_URL`; explicit provider base wins. Normalize base path once.
   Default base values are in S02–S08. Groq `https://api.groq.com/openai/v1`, DeepInfra
   `https://api.deepinfra.com/v1/openai`. Shared raw `XAI_BASE_URL` is outside the speech endpoint trust path.
4. MiniMax: `tts.minimax.region` global/CN, trimmed lower-case. Unset picks global unless only CN key exists.
   Select `MINIMAX_API_KEY` or `MINIMAX_CN_API_KEY` atomically with that region's URL. Reject official
   hosts of opposite region. `tts.minimax.group_id` then `MINIMAX_GROUP_ID` is resolved by S09c.
5. Keep `nous` explicit and fail with `the Nous Tool Gateway is not available (not entitled or unreachable)`
   until the shared managed gateway resolves entitled `openai-audio`. Never send a Nous token to an operator
   override. Direct xAI requires `XAI_API_KEY` until a shared origin-pinned runtime OAuth credential seam exists.
   Name unavailable auth modes honestly. Do not use dashboard OAuth status or import another profile's token.
6. Add `pub fn validated_speech_host(base: &str, allow_query: bool) -> Result<String>` in speech_config.rs.
   Use already-enabled `reqwest::Url` and return canonical lowercase host for region checks. Require HTTPS
   for remote endpoints, allow loopback HTTP for operator config and fixtures. Reject userinfo, fragments,
   and query on base URLs other than MiniMax's complete endpoint.
   Use no-redirect transport. Errors include the missing key name or setting and omit key/URL values.
   Use `HttpTransport::execute_limited(req, cap)` wrapped in `tokio::time::timeout` in client tasks.

Accept `cargo test -p hermes-agent turn_factory::speech::tests` → both auth tests pass.

If an account provider also supports managed or pool credentials, add coverage through its shared resolver when
it exists. Safe direct mode is the S09 default. This task never implements its own token store.

### S09b · DeepInfra speech catalog · S

Files
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, `deepinfra_speech_model` and inline tests.

Read first
- Rust `media_endpoint` in `turn_factory.rs`, `HttpTransport::execute_limited` in media `transport.rs`.
- Python `hermes_cli/models.py::deepinfra_model_ids`, `_fetch_deepinfra_catalog`,
  `_fetch_deepinfra_models_by_tag`, `deepinfra_base_url`.

Tests first
- `deepinfra_catalog_selects_first_served_matching_tag`, fixture contains untagged, null metadata,
  wrong tag and two matches → first match, exact query, bearer scoped to the injected route.
- `deepinfra_pin_skips_catalog`, pinned nonblank model → zero captured HTTP calls. No speech catalog today.

Do

1. Add `pub async fn deepinfra_speech_model(kind: SpeechKind, pinned: Option<&str>, route: &SpeechRoute,`
   `transport: &dyn hermes_media::HttpTransport) -> Result<String, String>`. A valid pin returns immediately.
2. GET `{base}/models?filter=true&sort_by=hermes`, 5 seconds, 1 MiB max, bearer through the same transport.
   Parse `data[]` and use first nonblank `id` whose `metadata.tags` contains exactly `tts` or `stt`.
   Reject wrong/missing tags and null metadata. No global catalog cache in this slice.
3. On failure return the upstream `No DeepInfra TTS model available. Pin one ... under tts.deepinfra.model`
   or STT equivalent. Never substitute a chat model. Cache by keeping the resolved client for one call.

Accept `cargo test -p hermes-agent turn_factory::speech::tests` → green, including catalog tests.

If the configured DeepInfra base includes the route path, join models relative to that same OpenAI base.

### S09c · HTTP synthesis factory · M

Files
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, `ResolvedTts`, `resolve_tts`, inline tests.

Read first
- Rust `image_gen_config` and `media_endpoint` in `turn_factory.rs`.
- Python `tools/tts_tool.py::_get_provider`, `_select_builtin_engine`, `check_tts_requirements`,
  `speech/synthesis/providers.py::_resolve_minimax_tts_runtime`, `_read_gemini_persona_prompt`.

Tests first
- `tts_selects_only_configured_provider`, all keys present and TTS xAI → provider name xai, no GET at resolve.
  Explicit unknown name → named error. No speech factory exists today.
- `tts_vendor_speed_and_persona_defaults`, configured OpenAI speed over global and override over both,
  Gemini persona file from a fixture under profile root. Verify missing persona uses empty string.

Do

1. Add `pub struct ResolvedTts { pub provider: Arc<dyn hermes_media::TtsProvider>,`
   `pub speed: Option<f32>, pub wants_native_opus: bool, pub voice_opt_in: bool, pub prompt_overhead: usize,`
   `pub preferred_format: Option<String> }`.
   Add `pub async fn resolve_tts(home: &Path, config: &serde_json::Value, secrets: Option<&ProfileSecrets>,`
   `transport: Arc<dyn hermes_media::HttpTransport>) -> Result<ResolvedTts, String>`.
2. Trim/lowercase `tts.provider`, default `edge`. Use a match and call S02–S05b constructors.
   Read `tts.<provider>.<constructor option>` verbatim, case-sensitive keys. Defaults in those tasks.
   Read speed provider-before-global for OpenAI/DeepInfra and xAI. Use MiniMax's own configured speed.
   Map `openai.language`/consent_attestation to additive client options. DeepInfra calls S09b only if no pin.
   Resolve MiniMax group_id as in S09. For invalid numeric config use vendor default.
3. Gemini reads `tts.gemini.persona_prompt_file` relative to active profile (absolute under that same root allowed).
   Canonicalize and constrain to this profile, bounded UTF-8 read of 16 KiB, warn generically and use no persona
   on missing/invalid file. Set prompt_overhead from `compose_gemini_prompt("", persona).chars().count()`.
4. Native Opus flag follows Python's OpenAI/ElevenLabs/Mistral/Gemini set. DeepInfra uses compatibility output then
   delivery conversion. All built-ins can attempt voice delivery, per platform. Unknown names give
   `TTS provider '<name>' is not available`. Local names receive the same honest result until S16/S17 land.
   Explicit unknown names do not silently send text to Edge. S03b uses the same route and config independently.

Accept `cargo test -p hermes-agent turn_factory::speech::tests` → green.

If piper/neutts/kittentts are selected before their tasks, avoid advertising speech capability as configured.

### S09d · HTTP transcription factory · M

Files
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, `ResolvedStt`, `resolve_stt`, inline tests.

Read first
- Rust `SpeechConfig::stt_provider`, `HttpSttClient::with_openai_dialect`, `with_rest_dialect` (S01/S07/S08).
- Python `speech/transcription/transcriber.py::_get_provider`, `_builtin_model_name`, `_no_provider_error`,
  `speech/transcription/settings.py` env constants, `speech/transcription/cloud.py::_with_openai_client`.

Tests first
- `stt_explicit_missing_credentials_never_falls_through`, xAI selected, Groq key available → xAI key error.
- `stt_autodetect_and_language_priority`, no provider with Groq/OpenAI keys → Groq, per-vendor language beats
  global and injected environment. Disable stt.enabled → exact disabled message, no HTTP. No resolver exists.

Do

1. Add `pub struct ResolvedStt { pub provider: Arc<dyn hermes_media::SttProvider>,`
   `pub options: hermes_media::SttOptions, pub prep: hermes_media::stt_prepare::SttPrepOptions }`.
   Add `pub async fn resolve_stt(home: &Path, config: &serde_json::Value, secrets: Option<&ProfileSecrets>,`
   `transport: Arc<dyn hermes_media::HttpTransport>) -> Result<ResolvedStt, String>`.
2. Honor disabled first: `STT is disabled in config.yaml (stt.enabled: false).` Honor explicit provider without
   trying another. Until S18, auto-select first usable Groq/OpenAI/Mistral/xAI/ElevenLabs/DeepInfra in that order.
   A configured but malformed endpoint fails validation instead of falling through to a cloud candidate.
3. Model pick: nonblank `stt.<provider>.model` (`model_id` for ElevenLabs) > matching `STT_GROQ_MODEL`,
   `STT_OPENAI_MODEL`, `STT_MISTRAL_MODEL`, `STT_XAI_MODEL`, `STT_ELEVENLABS_MODEL` > task default.
   DeepInfra blank invokes S09b. Set `SttOptions.model` to final model for S06's duration limit. Language via S01
   with `HERMES_LOCAL_STT_LANGUAGE` from profile secrets. No prompt default except local in S18.
4. Configure S07/S08 dialects. Specify `stt.openai.timeout` positive finite seconds (60 default).
   Set `stt.openai.max_retries` default 1 through S07b `with_max_retries`. Retain its container handling.
   Attach S06b prep settings from `stt.cloud_trim_*` and S06c explicit Silk decoder path, no chat control.
5. For no usable provider return the upstream `No STT provider available.` prefix and list named key settings.
   Explicit unregistered names identify the chosen value. No live health call just to check readiness.

Accept `cargo test -p hermes-agent turn_factory::speech::tests` → green.

If an environment model override is shadowed by a populated default JSON value, use the explicit profile model
layer to distinguish default from operator value, as the current registry already does for profile config.

### S10 · TTS text cleanup · M

Files
- New `crates/hermes-tools/src/speech_text.rs`, `prepare_spoken_text` and inline tests.
- Existing `crates/hermes-tools/src/lib.rs`, export `pub mod speech_text`.

Read first
- Rust `validate_and_normalize_spec` in tools `registry.rs` and the existing regex dependency in tools Cargo.toml.
- Python `speech/synthesis/text_normalize.py::prepare_spoken_text`, all six called steps and
  `_is_dense_identifier`. Use upstream normalization fixture cases under `tests/speech`.

Tests first
- `speech_text_excludes_thinking_links_and_verifier`, input with Markdown title, link, fenced code,
  `<think>secret</think>`, verifier footer and `MEDIA:/tmp/a.wav`; output contains title and link label only.
- `speech_text_speaks_units_but_keeps_normal_identifiers`, `11–17°C, 5/month, US$50, 25%, COVID-19,
  2026-09-28, /tmp/a.wav` → exact expanded units and retained date/COVID-19, absent path.
- `speech_text_closes_paragraph_pauses`, `# Weather\n\nSunny\nRain later:` → `Weather, Sunny. Rain later.`.
  No spoken text cleaner currently.

Do

1. Add `pub fn prepare_spoken_text(text: &str) -> String`. Preserve Python step order. First remove complete
   and unterminated case-insensitive think blocks and verifier footer with continuation bullets.
2. Port Markdown stripping, heading sentinel, URLs and MEDIA removal, entity unescaping and visible link/image labels.
   Use the existing regex crate. Translate unsupported lookaround to captured delimiters or index checks.
   No regex panics on controlled constants. Retain punctuation after stripped media tokens.
3. Port Unicode minus/ellipsis, degree ranges and degree units, metric units, numeric rates, currency, percent,
   operator words and emoji ranges. Preserve Python's exceptions for email, dates, ratios and ordinary prose.
   Remove identifier runs per `_is_dense_identifier`. Keep line/heading pause rules and flatten to one line.
   Return an empty String for an empty script. No max-length truncation at this stage.

Accept `cargo test -p hermes-tools speech_text::tests` → three tests pass.

If a Python pattern uses a construct unsupported in Rust regex, keep its fixture and use a bounded character scan.

### S10b · TTS Unicode chunking and limits · S

Files
- Existing `crates/hermes-tools/src/speech_text.rs`, add `tts_text_limit`, `split_tts_text`.

Read first
- Rust S10 `prepare_spoken_text`.
- Python `speech/synthesis/delivery.py::_resolve_max_text_length`, `_split_text_for_tts`, `_pack_under_cap`.

Tests first
- `tts_caps_follow_provider_model_and_override`, Flash 2.5 → 40000; bad override 0 → 40000;
  override 100 → 100. OpenAI 4096; unknown built-in fallback 4000.
- `tts_chunks_unicode_without_dropped_characters`, `"Hi. 🐱🐱🐱猫猫 End."` (direct split, no cleaner), cap 4.
  Assert each chunk fits in Unicode scalar count and non-whitespace concatenation matches input.
  No cap/chunking helpers today.

Do

1. Add `pub fn tts_text_limit(provider: &str, tts: &serde_json::Value) -> usize` and
   `pub fn split_tts_text(text: &str, max_chars: usize) -> Vec<String>`. Use positive provider override first,
   ElevenLabs model table second, built-in third, command override/default 5000, else 4000.
2. Built-in caps `edge 5000, openai 4096, xai 15000, minimax 10000, mistral 4000, gemini 32000,`
   `elevenlabs 10000, neutts 2000, kittentts 2000, piper 5000`. ElevenLabs
   `eleven_v3/eleven_ttv_v3 5000`, multilingual_v1/v2 and english_sts_v1/v2 10000, flash_v2 30000,
   flash_v2_5 40000. Booleans and zero never override. A zero argument to splitter becomes 4000.
3. Normalize whitespace into spaces. Split after sentence punctuation `. ! ? ; : ,` followed by a space.
   Split oversized sentences on spaces, then split an oversized word by Unicode scalar boundaries.
   Pack greedily in order without exceeding cap. Subtract Gemini persona headroom in the caller.

Accept `cargo test -p hermes-tools speech_text::tests` → green.

If punctuation or whitespace precedes an oversized word, preserve the surrounding text and never produce an empty chunk.

### S11 · Verify speech containers and convert to voice audio · M

Files
- New `crates/hermes-media/src/tts_delivery.rs`, `stage_speech_audio`, `sniff_audio`, `StagedAudio`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod tts_delivery`.

Read first
- Rust `Ffmpeg::run_speech_ffmpeg` (S06), `media_files::generated_path`, `TtsResult`.
- Python `speech/audio_container.py::sniff_container`, `speech/synthesis/delivery.py::_repair_ogg_container`,
  `_OPUS_VOICE_ARGS`, `_finalize_wav_output` and `tools/tts_tool.py::_finalize_voice_delivery`.

Tests first
- `mp3_mislabeled_ogg_is_never_voice_on_converter_failure`, MP3 with ID3 magic, converter missing → .mp3,
  voice=false. True Ogg first packet OpusHead → voice=true. Ogg Vorbis → no native voice.
- `wav_to_ogg_uses_voice_encoder`, valid tiny WAV with ffmpeg → output starts OggS and has OpusHead.
  Existing clients only report requested format, with no verified delivery flag.

Do

1. Add `pub struct StagedAudio { pub path: PathBuf, pub voice: bool }` and
   `pub async fn stage_speech_audio(scratch: &Path, audio: TtsResult, want_voice: bool,`
   `requested_format: &str, ffmpeg: &Ffmpeg) -> Result<StagedAudio>`.
   Write uniquely named files only inside caller-owned private scratch. Detect Ogg, WAV, MP3, FLAC, MP4/M4A,
   AAC and AMR by magic as in upstream, with codec-aware Ogg OpusHead verification on the beginning-of-stream packet.
   Fail closed for unknown container or empty output. Never trust suffix alone.
2. For wanted voice, retain verified Ogg Opus or attempt conversion with `libopus`, mono, 48k bitrate, VBR on,
   voip application, compression_level 10, 30s. Revalidate output before declaring voice=true.
   Missing ffmpeg or failed conversion keeps original with honest extension and voice=false.
3. Otherwise convert to requested supported audio extension when feasible using constrained ffmpeg,
   retaining the real playable extension on failure. Gemini's WAV needs MP3 conversion for the default CLI artifact.
   Do not pass arbitrary encoder names, filters, or argv from args.

Accept `cargo test -p hermes-media tts_delivery::tests` → green, with conversion test using installed ffmpeg.

If ffmpeg lacks libopus, use the fallback branch and surface voice=false. Do not label any result Opus without verification.

### S11b · Pack final audio under platform caps · M

Files
- Existing `crates/hermes-media/src/tts_delivery.rs`, `AudioDeliveryProfile`, `pack_speech_audio`, inline tests.
- Existing `crates/hermes-media/src/ffmpeg.rs`, add narrowly scoped `concat_speech_audio` for owned files.

Read first
- Rust `stage_speech_audio` and `Ffmpeg::run_speech_ffmpeg` (S06/S11).
- Python `speech/synthesis/delivery.py::_resolve_audio_delivery_profile`, `_pack_audio_files_for_delivery`,
  `_concat_audio_files`, `_build_audio_delivery_files`.

Tests first
- `speech_rejects_hard_cap_and_packs_in_order`, use cap 10 target 8 and three tiny fixtures; one
  11-byte fixture errors, two small parts of same format combine if possible; mixed suffixes never combine.
- `speech_concat_failure_returns_parts`, inject missing ffmpeg and two same-suffix chunks; returned paths equal
  input ordered paths and combined=false. No delivery packing exists.

Do

1. Add `pub struct AudioDeliveryProfile { pub platform: String, pub max_file_bytes: usize,`
   `pub target_file_bytes: usize }` and `pub fn delivery_profile(platform: &str, tts: &Value)`
   `-> AudioDeliveryProfile`. Telegram 50 MiB, Discord/default 10 MiB, ratio .85. Profile override accepts
   positive integer cap and finite ratio (0,1]. Clamp configured cap to adapter maximum for messaging.
2. Add `pub async fn pack_speech_audio(scratch: &Path, chunks: Vec<StagedAudio>,`
   `profile: &AudioDeliveryProfile, ffmpeg: &Ffmpeg) -> Result<(Vec<StagedAudio>, bool)>`.
   Reject empty inputs and any part above hard cap before concatenation. Greedily group adjacent same suffix
   and voice flag under the target. Try concat, recheck actual container and size. On failure keep members.
   Oversize concat: split group in half, retry each half using a work queue, preserve order.
3. Restrict concat to generated ASCII basenames under the same TempDir. Use a relative concat list with
   ffmpeg safe mode enabled and no other protocols. Never feed an output_path or remote name to concat list.
   Keep list/output lifetime bounded by scratch and configured size; mark combined only on verified output.

Accept `cargo test -p hermes-media tts_delivery::tests` → green.

If a singleton exceeds the hard limit stop the invocation with `Final-encoded TTS chunk exceeds ... delivery limit`.
Do not deliver any paths from the failed invocation.

### S11c · Publish speech artifacts safely · M · **STRONG**

Files
- New `crates/hermes-tools/src/speech_artifact.rs`, `SpeechArtifacts`, `speech_output_base`,
  `publish_speech_audio`, inline tests.
- Existing `crates/hermes-tools/src/lib.rs`, export `pub mod speech_artifact`.

Read first
- Rust `media_files::generated_path` and S11b `StagedAudio`.
- Python `tools/tts_tool.py::_resolve_output_base`, `_media_tag`, `_synthesize_chunks`,
  `speech/synthesis/delivery.py::_build_audio_delivery_files`.

Tests first
- `speech_paths_refuse_escape_and_directive`, temp root with outside symlink, `../escape`, a newline and quoted
  `MEDIA:` in filename → error, no file opened. Permitted `memo.mp3` maps under root.
- `speech_publish_never_clobbers_or_leaves_partial_set`, one existing part and two staged chunks, second conflicts
  → existing bytes identical and no first published part remains. Tool currently has no speech-output policy.

Do

1. Add `pub fn speech_output_base(root: &Path, requested: Option<&str>, preferred_ext: &str)`
   `-> Result<PathBuf, String>`. Root is active profile `cache/audio`, private operator directory.
   Default `media_files::generated_path(root, "tts", ext)`. Explicit path is a flat basename or absolute path
   directly under canonical root. Require UTF-8 and allow ASCII letters, digits, dot, underscore, hyphen and space
   in basename. No control/line separators, `..` components, alternate roots, device names or embedded `MEDIA:`.
   Preserve Python's control-character and media-directive error strings. Use a generic error for path escape.
2. Use a private `TempDir` under the owned artifact root for synthesis. Validate/create root before creating tempdir.
   Refuse a symlinked artifact directory, including the `cache` parent, and paths outside the active profile.
   File output uses verified real extension. If output is multipart, name `<stem>.part01.<ext>` etc.
3. Add `pub struct SpeechArtifacts { pub files: Vec<PathBuf>, pub voice_compatible: bool }` and
   `pub fn publish_speech_audio(base: &Path, chunks: Vec<StagedAudio>) -> Result<SpeechArtifacts, String>`.
   Publish with `NamedTempFile::persist_noclobber` or equivalent no-clobber primitive, same filesystem,
   never follow final symlinks, no overwrite even on explicit path. Roll back only newly published files
   belonging to this invocation on failure. Voice flag is true only when every file qualifies.
4. Add `pub fn artifact_media_tag(artifacts: &SpeechArtifacts) -> String`. For verified voice prepend
   `[[audio_as_voice]]\n`, then one `MEDIA:<absolute path>` per file. Keep JSON serialization separate from
   dispatch; the daemon trusts the completed tool-result event, not a text scan of user/model content.

Accept `cargo test -p hermes-tools speech_artifact::tests` → both tests pass.

If the output path lies outside profile audio storage, return a named error before provider I/O.
This deliberately narrows upstream writes to make the model-facing tool safe across surfaces.

### S12 · Tool schema, arguments and synthesis handler · M

Files
- New `crates/hermes-tools/src/text_to_speech.rs`, `TtsToolConfig`, `text_to_speech_spec`,
  `text_to_speech_handler`, `HermesToolRegistry::register_text_to_speech`, inline tests.
- Existing `crates/hermes-tools/src/lib.rs`, export `pub mod text_to_speech`.

Read first
- Rust `image_generate_spec_for`, `image_generate_handler`, `register_image_generate` in `image_generate.rs`,
  `handler_fn` and `register_with_handler` in `registry.rs`. S10–S11c functions.
- Python `tools/tts_tool.py::TTS_SCHEMA`, `_tts_schema_overrides`, `text_to_speech_tool`, `_find_voices`.

Tests first
- `speech_schema_varies_only_for_elevenlabs`, standard required text and 0.25–4.0 speed; ElevenLabs
  required empty and includes find_voices and voice_id with upstream object schema.
- `speech_tool_dispatch_writes_audio_and_returns_paths`, fake WAV TTS and temp root, script split at cap 8,
  assert ordered requests, successful result fields and every returned path exists.
- `speech_tool_refuses_blank_and_search_without_elevenlabs`, assert exact error and resolver never called.
  No speech tool spec or handler today.

Do

1. Add `pub fn text_to_speech_spec(elevenlabs: bool, root: &Path) -> ToolSpec` and
   `pub fn text_to_speech_handler(cfg: TtsToolConfig) -> ToolHandler`.
   Set name `text_to_speech`, toolset mapping `tts` in composition, default registration sequential.
   Copy TTS_SCHEMA field names/types and description, replacing location text with active profile audio cache.
   Remove required text only for ElevenLabs. Include S03b schema there and compatible optional voice fields.
2. Config fields `audio_root: PathBuf`, `platform: String`, `tts: Value`, `elevenlabs: bool`,
   `resolve: Arc<dyn Fn() -> TtsResolveFuture + Send + Sync>`,
   `find_voices: Option<ToolHandler>`. Define `TtsResolveFuture` as boxed Send future of
   `Result<TtsEngine, String>`. `TtsEngine` fields match S09c ResolvedTts plus
   `pub preferred_format: Option<String>` for WAV-only/command clients (None for HTTP).
   Use that type for the callback result and keep crates cycle-free.
3. If find_voices is present, require object then dispatch callback or `find_voices needs tts.provider: elevenlabs`.
   Empty raw text → `Text is required`. Empty cleaned text → `Text is empty after TTS cleanup`. Ignore voice_id for
   non-ElevenLabs. Validate nonblank override length/ASCII for ElevenLabs. Do not echo refused value in errors.
4. Validate output path before resolving/network. Reject input over 256 KiB or more than 64 chunks with
   `TTS text exceeds the tool limit`. Split per S10b, subtracting persona overhead. Sequential synthesis, use
   explicit speed when set. Request Ogg from native-capable providers on Telegram, Matrix, WhatsApp and Signal
   when voice_opt_in is true. Otherwise use explicit format or MP3. Provider preferred format applies only on wire.
   Pass `TtsResult.audio` to delivery; use actual container and voice flag after conversion.
5. Invoke stage, pack and publish. Use tempdir drop on partial synthesis failure. Result JSON exactly
   `{"success":true,"file_path":P,"file_paths":[P,...],"media_tag":T,"provider":V,"voice_compatible":B,`
   `"chunk_count":N,"delivery_file_count":M,"combined_chunks":C,"delivery_profile":`
   `{"platform":S,"max_file_bytes":L,"target_file_bytes":Q}}`.
   Errors are `{"success":false,"error":E}`. Preserve upstream phase prefixes for dependency/config/delivery
   failures, with safe typed detail. Add `register_text_to_speech(&self, cfg: TtsToolConfig) -> ContractsResult<()>`.

Accept `cargo test -p hermes-tools text_to_speech::tests` → three tests pass.

If the Rust registry does not allow schema-required exceptions, keep required empty only for the ElevenLabs schema and
enforce text in the handler. No provider can be chosen through tool arguments.

### S13 · Register speech for CLI and shared agent turns · M

Files
- Existing `crates/hermes-agent/src/turn_factory.rs`,
  `build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`, inline registry tests.
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, add `tts_tool_config`.
- Existing `crates/hermes-cli/src/main.rs`, `cli_tool_groups`, add text_to_speech → tts.

Read first
- Rust `image_gen_config`, `media_roots`, `profile_config_value_with_secrets_at`,
  `hermes-cli/src/main.rs::cli_tool_registry_with_runner_and_clarify_and_base_dir`.
- Python `tools/tts_tool.py::check_tts_requirements`, `_tts_schema_overrides`, module-end registry.register.

Tests first
- `core_registry_registers_scoped_speech_schema` in turn_factory tests, active profile ElevenLabs config
  and injected fake key → lists text_to_speech with find_voices and no I/O before dispatch.
- `tts_config_resolves_in_the_turn_profile` in speech tests, two homes and lookup closures → separate
  `cache/audio` roots, fake transport receives the corresponding key. Registry previously omitted speech.

Do

1. Add `pub fn tts_tool_config(home: &Path, config: &Value, secrets: Option<&ProfileSecrets>,`
   `transport: Arc<dyn HttpTransport>, platform: &str) -> hermes_tools::text_to_speech::TtsToolConfig`.
   Capture owned profile root/config/secrets. Map S09c factory to the lazy S12 resolver. Root
   `media_roots(home).0.join("audio")`. Set platform from caller only.
2. Register S12 after image/video in existing core builder with `default` platform. New chat composition
   supplies its platform through S14a. Bind S03b only for ElevenLabs, resolving the same route and profile key.
   Missing provider config yields a typed error on invocation, as current image and video tools do.
3. Use the existing CLI wiring and approval wrapper. Verify the CLI wrapper lists speech through the builder.
   In `cli_tool_groups` map text_to_speech to tts for the TUI banner. Keep auth/base URL out of definitions
   and logs. Do not mutate process environment.

Accept `cargo test -p hermes-agent core_registry_registers_scoped_speech_schema` and
`cargo test -p hermes-agent tts_config_resolves_in_the_turn_profile` → each one passes.

If backend readiness cannot be determined statically, the schema still matches configured provider and dispatch
returns its named setup error. This follows Rust registry behavior and differs from upstream visibility gating.

### S13b · Dashboard TTS toolset inventory · S

Files
- Existing `crates/hermes-daemon/src/dashboard_api_ext.rs`, `registry_tool_names`, `toolset_tools`,
  `toolset_catalog_only_dispatchable_and_enable_refused`.

Read first
- Rust `toolset_dispatchable`, TTS provider rows in this file, S12 `text_to_speech_spec`.
- Python `tools/tts_tool.py::TTS_SCHEMA`, `check_tts_requirements`.

Tests first
- `tts_toolset_lists_registered_tool` in dashboard_api_ext.rs, inventory includes `text_to_speech` and
  previous unsupported names still refuse. Stock `toolset_tools("tts", ...)` returns an empty vector.

Do

1. Register the static non-ElevenLabs spec in `registry_tool_names` for inventory only. Add
   `"tts" => &["text_to_speech"]` to `toolset_tools`. No profile credentials or URLs in global inventory.
2. Preserve the existing catalog/config routes and filters. Update existing refusal test if it assumed
   TTS unsupported. STT stays config-only.
3. Keep managed Nous and xAI OAuth speech unready until their actual runtime resolver can supply a scoped route.

Accept `cargo test -p hermes-daemon tts_toolset_lists_registered_tool` → one pass.

If catalog availability already distinguishes configured and available, use those fields without expanding the wire schema.

### S14a · Typed speech outbox on a chat turn · M · **STRONG**

Prerequisite: messaging-core plan 01 tasks 14, 15 and 28. They supply `ChatTurn`, `run_chat_turn` and the worker.

Files
- Existing `crates/hermes-tools/src/text_to_speech.rs`, add `SpeechAttachment` and optional sink to `TtsToolConfig`.
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, attach sink to `tts_tool_config`.
- Existing `crates/hermes-agent/src/turn_factory.rs`, core builder internals and plan-01 `ChatTurn`, `run_chat_turn`.
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, pass per-turn speech destination at worker creation.

Read first
- Rust `TurnObserver::on_tool_result_full` in `agent.rs`, `media_roots` and shared registry builder in
  `turn_factory.rs`. Read the implemented plan-01 ChatTurn seam before editing.
- Python `gateway/run_media_append.py` MEDIA collector and `tools/tts_tool.py::_media_tag`.

Tests first
- `speech_outbox_comes_only_from_successful_tool_result` in tools, fake output exports one item. Failed synthesis,
  file tool result or message containing copied MEDIA tag adds no item.
- `chat_speech_platform_is_bound_to_arrival` in agent, Telegram and default registry for same profile with
  forged platform arg → only Telegram candidate asks for native format. Stub-free registry has no destination today.

Do

1. Add `pub struct SpeechAttachment { pub name: String, pub path: PathBuf, pub bytes: Vec<u8>, pub voice: bool }` and
   `pub type SpeechSink = Arc<dyn Fn(Vec<SpeechAttachment>) -> Result<(), String> + Send + Sync>`.
   Add `pub speech_sink: Option<SpeechSink>` default None in composed configs. Capture attachments from
   verified owned scratch, before paths are handed back. Invoke sink only after successful publication.
   Enforce at most 64 attachments and 64 MiB pending for one turn. Reject the invocation if sink cannot
   accept all attachments, reverting only artifacts just created. Avoid reading path strings from JSON.
2. Add `pub struct ChatSpeech { pub platform: String, pub sink: SpeechSink }` in `turn_factory::speech`;
   add `pub speech: Option<ChatSpeech>` to plan-01 ChatTurn. Factor private core-builder overload to take
   `Option<&ChatSpeech>`. Existing entry points pass None. `run_chat_turn` passes its trusted destination.
3. Worker creates a new bounded sink per admitted event. Bind it to original profile/route/turn generation,
   retain the list until the worker settles, and allow S14 to consume once. Cancelled and failed turns discard
   list. There is no socket or process-wide session context. Keep existing `TurnObserver` rich result path intact.

Accept `cargo test -p hermes-tools speech_outbox_comes_only_from_successful_tool_result` and
`cargo test -p hermes-agent chat_speech_platform_is_bound_to_arrival` → pass.

If plan 01 implemented a typed destination hook with equivalent provenance, reuse that seam. The task depends
on that real runner and cannot use the baseline LoggingHandler to simulate chat delivery.

### S14 · Voice note delivery in the messaging worker · S

Prerequisite: messaging-core plan 01 tasks 10, 16, 19, 28 and 33. Use its actual topic-aware ledgered media path.

Files
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, ChatHandler worker, typed media delivery and test.

Read first
- Rust baseline `PlatformAdapter::send_voice` and `MediaMessage` in gateway `adapter.rs`,
  `TelegramAdapter::send_voice` and `route_media` in telegram `adapter.rs`; plan-01 worker and `media_to`.
- Python `gateway/platforms/base.py::should_send_media_as_audio`, `_deliver_attachments`,
  `plugins/platforms/telegram/adapter.py::send_voice`.

Tests first
- `speech_delivers_once_on_original_topic` in messaging.rs, fake tool emits Ogg and plain MP3 in one event
  using separate invocations. Verify original chat, topic, reply anchor, ordered native voice then media, no duplicate
  after replay, no delivery for rejected/cancelled event. Baseline send path has no tool attachments.

Do

1. Drain S14a only on successful turn completion. For each typed item create `MediaMessage` with
   `MediaSource::Bytes`, validated basename, original chat ID and original reply_to. Use plan-01
   `adapter.media_to(&event.route, &message, voice)` through its ledgered media helper.
2. Set voice only when typed item qualifies and adapter reports native support. For Telegram true invokes
   sendVoice, false MP3 invokes sendAudio. Other enabled adapters receive the same typed operation with
   their current supported variant. Do not infer voice from arbitrary MEDIA tags in final text.
3. Reserve one send claim per item before upload, deterministic ordered index. On named unsupported native voice
   before network, use normal audio/file fallback. On uncertain remote receipt do not retry as file.
   Strip duplicate trusted audio directives from final text only when they exactly match emitted speech paths.

Accept `cargo test -p hermes-daemon speech_delivers_once_on_original_topic` → one pass.

If a vendor adapter reports no native voice method, use its `media_to(..., false)` and preserve a playable filename.
Implementing absent platform adapters belongs to messaging plans 02/03.

### S15 · Transcribe admitted voice messages · M

Prerequisite: messaging-core plan 01 tasks 08/11/19/28/33. The worker must already download authorized RemoteFile
objects through the original adapter. This task does not add a second poller or raw attachment URL fetch.

Files
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, worker media preparation and inline tests.
- Existing `crates/hermes-daemon/Cargo.toml`, add media path dependency only if absent:
  `hermes-media = { path = "../hermes-media", features = ["live-http"] }`.
- Existing `Cargo.lock`, record the daemon path dependency only if added.

Read first
- Rust `InboundHandler::handle` in `supervisor.rs`, baseline `Router::dispatch` admission order in gateway
  `router.rs`, S06b `transcribe_file`, S09d `resolve_stt`. Read plan-01 worker's actual media seam.
- Python `gateway/run_inbound_transcription.py::transcript_note`, `_enrich_message_with_transcription`,
  `_transcribe_pending_audio_event_once`, `_enrich_inbound_voice`, `_untranscribed_audio_note`.

Tests first
- `admitted_voice_reaches_prompt_and_echo_once` in messaging.rs, authorized fixture with one Ogg file referenced
  twice and caption. Fake STT returns hello. Expect one upload, one echo, one user prompt with quoted hello
  before caption, same topic. Replay denied/duplicate event → zero new uploads or echoes.
- `voice_stt_failure_keeps_audio_and_caption`, provider failure preserves typed media reference and caption,
  with neutral note and no separate echo. Current turn receives only ordinary media placeholder.

Do

1. Only inside the claimed turn, treat `FileKind::Voice` or eligible audio attachments as STT input.
   Use the original authenticated adapter download with size cap and private cache file. Resolve extension
   by verified container or adapter-supplied normalized MIME. Reject over-cap files and unsupported formats.
   Retain the media marker on failure. Never use a client-supplied local path.
2. Resolve one STT client from current profile secrets/config before first upload. Call `transcribe_file`
   per admitted clip. Reuse already staged file for each repeated remote id; memo transcript per event to
   share between pending/normal path. Do not upload while validating auth. Disabled skips provider I/O.
3. Quote each nonblank transcript and add newline `[User sent audio: <owned cache path>]`, then blank line and
   original caption once. Failure note `[voice message could not be transcribed automatically; ...]`
   uses upstream's exact full text when audio remains. If download failed, omit the unavailable-path clause.
   Treat transcript strictly as user message content and never redispatch it as a slash/system command.
4. With `stt.echo_transcripts` (true default), echo before turn in original route, one ledgered send per clip.
   No echo on blank/failure/disabled. Catch named speech failures, preserve usable caption and media marker,
   and avoid logging transcript, raw vendor body, credentials or host paths. Retain downloaded audio under
   existing messaging cache ownership. Use S18b passive local fallback once it lands.

Accept `cargo test -p hermes-daemon admitted_voice_reaches_prompt_and_echo_once` and
`cargo test -p hermes-daemon voice_stt_failure_keeps_audio_and_caption` → pass.

If a platform lacks a bounded download implementation, retain the existing unavailable-media marker and do not
invoke STT for that event.

### S15b · Automatic voice replies for voice messages · M

Files
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, worker return path and voice command handling.

Read first
- Rust baseline `PlatformAdapter::send_voice` in gateway `adapter.rs`, S13 `tts_tool_config`, S14 speech send.
- Python `gateway/platforms/base.py::_wants_auto_tts`, `_play_tts_file`, `_should_auto_tts_for_chat`,
  `gateway/platforms/base_auto_tts.py::synthesize_auto_tts`, `gateway/slash_commands.py::_handle_voice_command`.

Tests first
- `voice_auto_tts_only_for_voice_without_media`, voice.auto_tts true, successful voice event with text →
  one audio reply. Text-only, explicit media, off, or failed turn → zero TTS.
- `voice_reply_caption_preserves_text_on_failure`, Telegram first successful voice send carries ≤1024 chars
  and suppresses duplicate text; failed voice or long text → text sent once. Auto voice replies are absent.

Do

1. Read `voice.auto_tts` false default and per-chat override `/voice on|tts|off|status` inside the
   existing plan-01 slash dispatcher. Use its settings and route namespace. Keep command output/session
   scope consistent with Python; Discord voice-channel join/leave is a separate surface.
2. For admitted voice input, successful turn, nonempty final spoken text and no explicit media, call the
   same S12 synthesis handler with captured profile and bounded typed outbox. Use private temporary
   subdirectory of profile `cache/audio` as the automatic reply's artifact root. It expires at end of turn.
   Do not make another model call.
3. Before sending final text, optionally add original text as caption to first Telegram voice note if it
   fits adapter caption units (1024 by default). A confirmed receipt of that caption suppresses duplicate
   final text. Send fallback text once on synthesis or definite delivery failure. An uncertain media
   receipt is handled by the plan-01 ledger and never triggers a duplicate media send.

Accept `cargo test -p hermes-daemon voice_auto_tts_only_for_voice_without_media` and
`cargo test -p hermes-daemon voice_reply_caption_preserves_text_on_failure` → pass.

If cancellation arrives while synthesis runs, recheck the generation before any send and discard its artifact list.

### S16 · Edge synthesis and bounded sidecar runner · M · **STRONG**

Files
- New `crates/hermes-media/src/speech_command.rs`, `run_speech_command`, `EdgeTts`, inline tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod speech_command`.
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, resolve Edge as default.

Read first
- Rust `PiperTts::synthesize` in media `tts.rs`, `Ffmpeg::run` in `ffmpeg.rs`.
- Python `speech/synthesis/providers.py::_generate_edge_tts`, `tools/tts_tool.py::_run_edge_tts`,
  `speech/command_provider.py::run_command_provider`, `command_env_passthrough`.

Tests first
- `edge_preserves_text_and_rate_without_shell` in speech_command.rs, fake runner captures literal text on stdin,
  en-US-AriaNeural and +25% in argv. Fixture MP3 returned.
- `speech_command_times_out_and_bounds_output`, fake sleeping/writing child → timeout or size error,
  sensitive env absent. No Edge backend exists today.

Do

1. Add `pub async fn run_speech_command(program: &Path, args: &[OsString], stdin: Option<&[u8]>,`
   `cwd: &Path, timeout: Duration, env: &[(OsString, OsString)]) -> Result<Vec<u8>>`.
   Use direct argv, clear env except necessary OS path/system vars and explicit passthrough, private cwd,
   kill-on-drop before spawn, timeout over writes and wait. Drain bounded stdout (1 MiB), discard/bound stderr,
   never return stderr or argv content verbatim. Callers cap file output separately. Opted-in operator wrappers
   are trusted programs and must exec or reap their descendants.
2. Add `EdgeTts::new(python: PathBuf, voice: String, speed: f32) -> Result<Self>`. Default
   `tts.edge.python: python3`, `tts.edge.voice: en-US-AriaNeural`, speed provider > global > 1.0.
   Execute `python3 -I -c <constant script>`. Script imports edge_tts, reads UTF-8 stdin, and invokes
   `asyncio.run(edge_tts.Communicate(text, voice, rate=rate).save(output))`; voice, rate, output are argv.
   Compute signed percent with Python round-to-even. At 1.0 use +0%. Deadline 60s.
3. Return nonempty staged MP3 bytes ≤16 MiB. Voice conversion belongs to S11. Name optional edge-tts dependency
   on import error. Do not install packages or select another paid provider. Prefer MP3 when asked by tool.

Accept `cargo test -p hermes-media speech_command::tests` and
`cargo test -p hermes-agent turn_factory::speech::tests` → green.

If no package is installed, report its named dependency error. Offline tests use an injected fake and no vendor network.

### S17 · Command TTS and Piper · M

Files
- Existing `crates/hermes-media/src/speech_command.rs`, add `CommandTts`, argv expansion and inline tests.
- Existing `crates/hermes-media/src/tts.rs`, harden `PiperTts::synthesize` with S16.
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, resolve command and Piper providers.

Read first
- Rust `PiperTts::new`, `with_config`, `with_speaker_id`, `piper_args` in `tts.rs`.
- Python `speech/command_provider.py::_resolve_command_config`, `_generate_command_tts`,
  `_get_command_tts_output_format`, `speech/synthesis/local.py::_generate_piper_tts`.

Tests first
- `command_tts_uses_owned_paths_and_declared_format` in speech_command.rs, fake argv expands private input
  and output, user output path unused, nonempty fixture Ogg returned.
- `piper_resolver_requests_wav_and_keeps_speaker` in speech.rs, local model fixture and speaker 4
  → existing Piper client, WAV preferred, same speaker. Command and Piper resolution absent today.

Do

1. Add `CommandTts::new(name: String, command: Vec<String>, options: CommandTtsOptions) -> Result<Self>`.
   Options `format: String`, `timeout: Duration`, `voice: String`, `model: String`, `speed: Option<f32>`,
   `env: Vec<(OsString, OsString)>`. Read `tts.providers.<name>.type: command`, `command: [program, args...]`.
   Default MP3, timeout 120s, voice_compatible false, max_text_length 5000. Refuse shell scalar with
   `speech command must be an argv list`. Keep existing built-in names reserved.
2. Stage `input.txt` and `output.<format>`. Replace `{input_path}`, `{text_path}`, `{output_path}`,
   `{format}`, `{voice}`, `{model}`, `{speed}` inside argv items. Preserve doubled braces and reject unknown
   placeholders. No substitutions in program element. Require nonempty file ≤16 MiB, with containers
   mp3/wav/ogg/flac/m4a/aac/amr/opus, actual sniff in S11. Voice opt-in still requires verified Opus.
3. Piper: `tts.piper.binary: piper`, `tts.piper.voice: en_US-lessac-medium`, optional `model_path`,
   `config_path`, `voices_dir`, `speaker_id: 0`. Resolve installed ONNX voice under profile `cache/piper`
   if no explicit path, adjacent JSON config when present. Use existing Piper constructor and WAV preferred format.
   Run Piper through S16. Pass advanced knobs supported by chosen executable; return named error for unsupported knobs.
   No automatic model downloads.

Accept `cargo test -p hermes-media speech_command::tests` and
`cargo test -p hermes-agent piper_resolver_requests_wav_and_keeps_speaker` → green.

If a configured model is absent, return the missing voice name and local-install requirement.

### S17b · NeuTTS and KittenTTS optional sidecars · M

Files
- New `crates/hermes-media/sidecars/local_synthesis.py`, NeuTTS/KittenTTS dispatcher.
- Existing `crates/hermes-media/src/speech_command.rs`, add `LocalNeuralTts` and inline tests.
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, register the two built-in selections.

Read first
- Rust `PiperTts::synthesize`, S16 `run_speech_command`.
- Python `speech/synthesis/local.py::_generate_neutts`, `_load_kittentts_model_for_config`,
  `_generate_kittentts`, `speech/synthesis/neutts_synth.py::main`.

Tests first
- `local_neural_tts_config_selects_expected_sidecar` in speech_command.rs, fake runner for both choices;
  validate model, device, reference/voice, script stdin text, timeout and WAV result.
- `neutts_requires_configured_reference_pair` in speech.rs, either missing reference setting → named error
  before launching. Both kinds lack a Rust path today.

Do

1. Add `LocalNeuralTts::new(python: PathBuf, provider: String, settings: Vec<OsString>) -> Result<Self>`.
   Bind only `neutts` or `kittentts`. Same private stage, timeout 120s and size cap as command TTS.
   Execute a static script via include_str and python `-I -c`. Pass argv settings from config, text via stdin.
2. NeuTTS import NeuTTS, `backbone_repo` default `neuphonic/neutts-air-q4-gguf`, device default cpu
   (map cuda to gpu only for backbone), codec repo `neuphonic/neucodec`. Encode configured ref_audio and infer
   using configured UTF-8 ref_text file. Require both references instead of redistributing upstream Jo samples.
   Write 24 kHz WAV. Read only trusted operator paths. Settings `tts.neutts.{python,model,device,ref_audio,ref_text}`.
3. KittenTTS import `KittenTTS`; defaults `KittenML/kitten-tts-nano-0.8-int8`, Jasper, speed 1.0,
   clean_text true via `tts.kittentts.{model,voice,speed,clean_text,python}`. Call generate as upstream
   then write 24 kHz WAV. Report missing packages as optional dependency errors. No installer or explicit fetch.
4. Return WAV preferred and allow central voice conversion. Each engine runs only on explicit selection.
   Reuse available installed/cached models; if package requires first-use download, document that it is the
   operator's optional component and never run it for fixture checks.

Accept `cargo test -p hermes-media local_neural_tts_config_selects_expected_sidecar` and
`cargo test -p hermes-agent neutts_requires_configured_reference_pair` → both pass.

If a given Python package version changes its API, pin the tested sidecar version in the implementation record.

### S18 · Offline PCM file helpers and local Whisper adapter · M

Files
- New `crates/hermes-media/src/speech_wav.rs`, `encode_mono_wav`, `decode_mono_wav`, `LocalFileStt`, tests.
- Existing `crates/hermes-media/src/lib.rs`, export `pub mod speech_wav`.
- Existing `crates/hermes-media/src/stt_prepare.rs`, dispatch local before cloud prep.

Read first
- Rust `LocalStt::transcribe_pcm16`, `WhisperLocalStt::new` in `stt.rs`, `pcm16le_from_bytes` in `audio.rs`.
- Python `speech/transcription/local.py::_normalize_local_stt_language`, `_prepare_local_audio` in `audio.py`,
  `speech/transcription/transcriber.py::_transcribe_local`, `speech/synthesis/delivery.py::_wrap_pcm_as_wav`.

Tests first
- `mono_wav_roundtrips_and_rejects_truncated_chunks` in speech_wav.rs, [0,-10,200] at 16000 roundtrips;
  wrong channel count, length overflow, missing data and odd data length refuse.
- `local_file_stt_never_uses_cloud_preparation`, fake LocalStt sees canonical mono samples and prompt once
  on WAV input. No file-backed LocalStt adapter before task.

Do

1. Add `pub fn encode_mono_wav(samples: &[i16], rate: u32) -> Result<Vec<u8>>` and
   `pub fn decode_mono_wav(bytes: &[u8]) -> Result<(u32, Vec<i16>)>`. Parse RIFF chunks with checked sizes
   and padding, accept PCM format 1, mono, 16-bit and positive rate. Reject metadata-only or invalid chunk lengths.
   Encode standard 44-byte PCM header with checked size. Playback and push-to-talk use this helper.
2. Add `LocalFileStt::new(engine: Arc<dyn LocalStt>, ffmpeg: Ffmpeg) -> Self`, implement SttProvider
   with name `local`. If AudioUpload has compatible WAV, decode directly. Otherwise stage and convert to
   16 kHz mono WAV via S06, then decode. Read/write only owned scratch, apply source cap. Run Whisper in
   spawn_blocking with one worker at a time for the client, so timed-out callers cannot multiply native model loads.
   Normalize language as Python does for local Whisper and cap prompt to its final 896 chars.
3. Route local and local_command in S06b from validated original upload directly, no cloud trim or chunk split.
   Add `pub cloud: bool` to SttPrepOptions default true so a named command provider bypasses cloud too.
   Apply CAF/Silk normalization as needed for chosen adapter. Remote provider still uses configured caps.

Accept `cargo test -p hermes-media speech_wav::tests` → hardware- and model-free green.

If Whisper native build is unavailable, fake LocalStt remains the default test path and default build stays green.

### S18a · Local and named command transcription · M

Files
- Existing `crates/hermes-media/src/speech_command.rs`, add `CommandStt` and inline tests.
- Existing `crates/hermes-media/src/stt_prepare.rs`, ensure command providers use the local prep branch.

Read first
- Rust S16 `run_speech_command`, S17 `CommandTts` argv expansion, `AudioUpload::new` in `stt.rs`.
- Python `speech/transcription/command.py::_transcribe_command_stt`, `_read_command_stt_output`,
  `_normalize_command_stt_input`, `speech/transcription/local.py::_get_local_command_template`.

Tests first
- `command_stt_prefers_file_then_stdout`, fake child writes BOM-prefixed file and stdout → trimmed file,
  blank file → stdout, both absent → error. Check generated paths and hints in argv.
- `command_stt_normalize_failure_stops_before_command`, configured normalize true and missing converter
  → named normalization error with zero calls. Command upload adapter absent today.

Do

1. Add `CommandStt::new(name: String, command: Vec<String>, options: CommandSttOptions,`
   `ffmpeg: Ffmpeg) -> Result<Self>`. Options `format: String`, `timeout: Duration`, `language: String`,
   `normalize: bool`, `env: Vec<(OsString, OsString)>`. Defaults txt, 300s, en, false, empty env.
   Allow txt/json/srt/vtt. Wrap command failure with the provider name and safe status.
2. Stage input bytes under private name. When normalize=true use S06 converter and `STT_M4A_ENCODE_ARGS`
   to create 16 kHz mono AAC in M4A. A normalization failure is fatal for this invocation.
   Expand `{input_path}`, `{output_path}`, `{output_dir}`, `{format}`, `{language}`, `{model}` as in S17.
   Language override > config > en. Do not inject prompt. No shell, raw path or opaque media ID in argv.
3. Invoke S16 and prefer nonempty UTF-8-lossy output file (1 MiB max, strip BOM), then stdout; trim both.
   JSON/SRT/VTT are returned as transcript text as upstream does. Return actual selected model and language.
   Missing output is error. Preserve cap and cancellation behavior.

Accept `cargo test -p hermes-media speech_command::tests` → green.

If an old setup relies on raw shell command config, give the argv migration error and do not attempt auto-rewriting it.

### S18b · Resolve local STT and passive fallback · M

Files
- Existing `crates/hermes-agent/src/turn_factory/speech.rs`, local resolver, optional fallback, inline tests.
- Existing `crates/hermes-agent/Cargo.toml`, add feature `local-stt = ["hermes-media/local-stt"]`.
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, S15 provider failure path.

Read first
- Rust `WhisperLocalStt::new`, S18 LocalFileStt and S18a CommandStt.
- Python `speech/transcription/transcriber.py::_detect_local_backend`, `_get_provider`,
  `transcribe_audio_local_fallback`, `speech/transcription/local.py::_normalize_local_model`.
- Python `gateway/run_inbound_transcription.py::_transcribe_one_clip` for when local fallback is allowed.

Tests first
- `stt_implicit_uses_configured_local_before_cloud`, installed fake command + Groq key → local; explicit
  Groq remains Groq. Explicit named unavailable command errors and does not upload.
- `failed_cloud_uses_local_once_only_if_already_available` in messaging.rs, fake cloud error and installed
  local → transcript, no second cloud request; disabled STT skips both. Baseline local resolver absent.

Do

1. Add `pub fn resolve_local_stt(home: &Path, config: &Value, secrets: Option<&ProfileSecrets>)`
   `-> Result<Option<ResolvedStt>, String>`. Feature-gated Whisper local if model file is present.
   Use `stt.local.model: base`, `stt.local.model_path` else `cache/whisper/ggml-<model>.bin`.
   Accept known model names in settings.py or explicit operator path. Prompt `stt.local.initial_prompt`.
   Prefer ready local, then configured command, then cloud only on implicit selection.
2. Local command reads `stt.providers.<name>` of type command and reserved `local_command` reads
   `stt.local.command` argv. `HERMES_LOCAL_STT_COMMAND` may name one executable receiving input and output
   args, no shell expansion. Apply `HERMES_LOCAL_STT_LANGUAGE` fallback. Named commands use S18a settings.
   Built-ins cannot be shadowed by named commands. Set `prep.cloud=false` for every local/configured command.
3. Add `voice` feature consumers in S20a; leave default native-off. No lazy installation, C++ build optional.
   `resolve_stt` only accepts `local` when ready, tries local first if implicit, otherwise exact configured name.
4. Gateway retries failed cloud bytes once with an already-ready local provider where upstream permits fallback.
   Never use cloud after a failed local selection. No fallback on disabled STT; no duplicate echo.
   Use local engine capability already present, skip if no ready local. Keep neutral failure message otherwise.

Accept `cargo test -p hermes-agent stt_implicit_uses_configured_local_before_cloud` and
`cargo test -p hermes-daemon failed_cloud_uses_local_once_only_if_already_available` → pass.
On a native Whisper-capable executor run `cargo check -p hermes-agent --features local-stt` → builds.

If no installed runtime is found, leave ordinary cloud behavior and explicit `local` reports how to configure a model.

### S19 · Terminal recording policy and fake-device tests · M

Files
- New `crates/hermes-voice/src/recording.rs`, `PttRecorder`, `CaptureResult`, inline tests.
- Existing `crates/hermes-voice/src/lib.rs`, export `pub mod recording`.
- New `crates/hermes-cli/src/tui/voice_text.rs`, stop phrase/hallucination and submit-mode policy.
- Existing `crates/hermes-cli/src/tui.rs`, declare voice_text child only.

Read first
- Rust `VadDetector::feed`, `VadConfig::default` in voice `vad.rs`, `FakeSource` and `frame_stats`.
- Python `speech/voice/mode.py::AudioRecorder`, `transcribe_recording`, `speech/voice_mode_transcript.py`
  `is_voice_stop_phrase`, `is_whisper_hallucination`, `ui-tui/src/app/createGatewayEventHandler.ts` voice transcript block.

Tests first
- `ptt_keeps_confirmed_audio_and_discards_silence` in recording.rs, 15s quiet yields NoSpeech, 0.33s
  confirmed tone and 3s silence produce one PCM result, late feed yields nothing.
- `voice_text_stops_only_on_complete_phrase` in voice_text.rs, `"Stop!"` → Stop, `"stop doing that"` →
  Submit, `"Thank you. Thank you."` → Ignore, empty stop list preserves configured behavior.
  No PTT recorder or voice transcript policy in native TUI today.

Do

1. Add `pub enum CaptureResult { Audio(Vec<i16>), NoSpeech }`, `pub struct PttRecorder`,
   `pub fn PttRecorder::new(config: VadConfig) -> Self`,
   `pub fn feed(&mut self, frame: &[i16]) -> Option<CaptureResult>`,
   `pub fn finish(&mut self) -> Option<CaptureResult>`. Feed canonical 16 kHz 30ms frames.
   Use existing VAD, keep pre-roll up to 300ms (most recent frames), confirm 300ms with 300ms dip tolerance.
   Stop after 3000ms silence, 15000ms no speech, config duration default 120s. Reject <0.3s or insufficient
   peak RMS. Forced stop returns captured speech once, then no events. Bound recording at 10 minutes even when
   user disables the lower silence hard limit. No hardware in this type.
2. Add `pub(super) enum VoiceText { Stop, Ignore, Draft(String), Submit(String) }` and
   `pub(super) fn classify_voice_text(text: &str, stop_phrases: &[String], draft: bool) -> VoiceText`.
   Check full utterance case-folded and punctuation-stripped stop phrase before hallucination filter.
   Port upstream phrase list and repetitive pattern with existing string matching. Empty list disables stop phrase.
   Trim final text, use configured draft/direct mode with direct fallback.

Accept `cargo test -p hermes-voice recording::tests` and `cargo test -p hermes-cli tui::voice_text::tests` → pass.

If S19 existing VAD framed silence threshold needs energy-only parity, set max_zcr to 1.0 in the new recorder config,
leaving existing wake/VAD caller defaults intact.

### S20a · Terminal voice worker and exclusive device lifetime · M · **STRONG**

Files
- New `crates/hermes-cli/src/tui/voice_mode.rs`, `TuiVoice`, `VoiceEvent`, capture worker and inline tests.
- Existing `crates/hermes-cli/src/tui.rs`, declare voice_mode child.
- Existing `crates/hermes-cli/Cargo.toml`, add optional `voice` feature:
  `voice = ["hermes-voice/audio-capture", "hermes-voice/playback-rodio", "hermes-agent/local-stt"]`.

Read first
- Rust `spawn_wake_listener`, `disarm_wake_listener`, `wake_listener_loop` in `tui.rs`,
  `CpalSource::open` and `AudioSource::next_frame` in voice `source.rs`, S19 PttRecorder.
- Python `hermes_cli/cli_voice_mixin.py::CLIVoiceMixin._voice_start_recording`,
  `_voice_stop_and_transcribe`, `_disable_voice_mode`, `tui_gateway/methods_voice.py` voice.record handler.

Tests first
- `voice_worker_drops_stale_generation_and_stops_source` in voice_mode.rs, fake device and tagged transcript,
  disable before worker replies → ignored, fake source closed on cancel, immediate rearm waits for release.
- `voice_worker_transcribes_one_completed_take`, fake source plus STT and observer → one tagged nonempty transcript
  through normal capture path; no vendor I/O when user cancels before upload. Worker absent today.

Do

1. Define `pub(super) enum VoiceEvent { Recording(u64), Processing(u64), Transcript(u64, String),`
   `NoSpeech(u64), Error(u64, String), Released(u64) }`. `TuiVoice` owns enabled/tts flags, generation u64,
   one active capture's stop (finish) and cancel flags, bounded channel, and join handle.
   Define methods `new`, `start_capture`, `finish_capture`, `cancel`, `current_generation`.
   Start with injected source factory and STT driver so default-feature tests use FakeSource.
2. A dedicated blocking device thread creates and owns CpalSource, sleeps/polls on empty, resamples to 16 kHz mono,
   and feeds S19. Check flags each frame and on empty. Close device before STT or release event. Drop/stop path
   invalidates generation immediately, signals worker, and waits for release before another device arm.
3. After accepted take, encode via S18, stage privately and call S09d/S18b with active profile config and secrets.
   Run async provider off UI input loop, cancel request when generation invalidates. Use speaking-specific prompt
   settings only when configured. On successful result emit once. No mic data lives in global env or state.
4. Config probe on mode enable uses current profile. Native-default-off returns static
   `Voice is unavailable in this build. Rebuild with the voice feature.`.
   Do not add unauthenticated voice RPC to the existing JSON-RPC inventory.

Accept `cargo test -p hermes-cli tui::voice_mode::tests` → pass with no devices.
On a host with audio and Whisper builds, `cargo check -p hermes-cli --features voice` → builds.

If the user enables /wake while a recorder owns the mic, require device release first. S20 owns that UI arbitration.

### S20 · Terminal voice controls and transcript handling · M

Files
- Existing `crates/hermes-cli/src/tui.rs`, `App`, `Action`, `App::handle_key`, `handle_tui_command`,
  `run_loop`, `help_catalog_lines`, inline tests.
- Existing after S20a `crates/hermes-cli/src/tui/voice_mode.rs`, config/key parser and one UI-state helper.

Read first
- Rust `apply_wake_transcript`, `dispatch_slash`, `submit_prompt_turn` and existing voice refusal in
  `handle_tui_command`. Python `hermes_cli/cli_voice_mixin.py::CLIVoiceMixin._enable_voice_mode`,
  `_show_voice_status`, `_typed_voice_stop`; upstream `ui-tui/src/lib/platform.ts::parseVoiceRecordKey`
  and voice-transcript dispatch in `ui-tui/src/app/createGatewayEventHandler.ts`.

Tests first
- `voice_record_key_does_not_steal_modal_keys`, `Ctrl+B` enabled emits Action toggle only outside modal,
  unsupported/no-feature gives named availability text. Current handler has no voice action.
- `voice_transcript_applies_draft_direct_stop_and_owner`, fake fresh generation appends to existing draft or
  schedules normal typed turn, exact stop disables, obsolete generation ignored, three silent takes end loop.
  Current run_loop has no voice receiver.

Do

1. Bind `voice.record_key` default Ctrl+B from live profile config at startup and after config reload.
   Parse Ctrl/Alt+char and Space per upstream helper, malformed value uses default. Keep advertised key identical
   to actual binding. Press only, no repeat/release, and keep approval/clarify/setup/overlay precedence.
   Add `Action::ToggleVoiceCapture` and a branch in `run_loop` for start or forced stop.
2. Replace command refusal with `/voice` status and `/voice on|off|tts|status`. Show enabled, speaking,
   recording, key and host requirements. Restrict `tts` to enabled mode, off stops capture and playback and
   clears pending voice, unknown verb describes valid actions. Start with `voice.auto_tts` false default.
3. Read `voice.silence_threshold: 200`, `silence_duration: 3.0`, `max_recording_seconds: 120`,
   `stop_phrases: ["stop"]`, `submit_mode: direct`. Reject nonfinite and bogus numeric types as default.
   Surface Recording and Processing via existing status output. Prefer live state over spinner.
4. Receive `VoiceEvent` through existing select loop, filter profile/session generation before applying.
   Draft mode appends transcript with one space. Direct mode schedules normal user prompt through pending_submit/
   queue just like typed input, with a voice-origin flag for S20b. Never interpret transcript as slash command.
   Clear/abort voice on session/profile switch and quit. Reuse wake release before switching microphone owner.
5. After voice-origin completed turn, restart recording only in the active chained loop after playback (S20b).
   Track three silent takes, reset on speech, pause counters while busy. No auto-start after /voice off.

Accept `cargo test -p hermes-cli voice_record_key_does_not_steal_modal_keys` and
`cargo test -p hermes-cli voice_transcript_applies_draft_direct_stop_and_owner` → pass.

If wake feature is off, still show truthful voice availability from S20a and keep all normal text shortcuts.

### S20b · Terminal spoken replies · M

Files
- Existing after S20a `crates/hermes-cli/src/tui/voice_mode.rs`, playback worker and tests.
- Existing `crates/hermes-cli/src/tui.rs`, completed-turn branch of `run_loop` and voice status.

Read first
- Rust `Playback::play_frame`, `FakeSink`, `RodioSink::open` in voice `playback.rs`, S18 WAV helpers,
  `run_loop` branch `maybe_turn = turn_rx.recv()` in tui.rs.
- Python `hermes_cli/cli_voice_mixin.py::CLIVoiceMixin._voice_speak_response`, `_toggle_voice_tts`,
  `speech/voice/mode.py::play_audio_file`, `stop_playback`.

Tests first
- `voice_completed_reply_plays_and_off_cuts_queue` in voice_mode.rs, fake provider returns PCM WAV and
  FakeSink records samples. Failed/suppressed reply queues none; mid-playback off stops and discards late completion.
  No playback wiring exists today.

Do

1. On enabled TTS + completed unsuppressed turn, use raw reply text before runtime footer/UI markup.
   Honor `voice.auto_tts_mode: all|voice_only` (all default). Suppress failed, cancelled and stale turns.
   Run S12 handler with a private per-playback subdirectory under profile `cache/audio` and no ledger sink.
   Do not echo artifact paths to UI.
2. Convert each file to 16 kHz mono PCM via S06/S18. Feed existing Playback worker in bounded frames. Poll
   `is_playing` for actual completion. Stop immediately on off, PTT, quit or stale turn; then release root.
   Treat TTS/playback error as voice status while preserving already rendered text. Reuse S20a generation.
3. Implement `voice.beep_enabled: true`, `beep_volume: 0.3`: optional synthetic 880 Hz start tone before
   microphone opens and two 660 Hz stop tones after release. Respect off and no audio backend. Never emit a beep
   while the recording device or another playback generation is still active.

Accept `cargo test -p hermes-cli voice_completed_reply_plays_and_off_cuts_queue` → one pass offline.

If a vendor returns an unplayable codec and ffmpeg cannot convert it, render a clear audio error and stay in voice mode.

### S20c · Terminal voice interruption · M · **STRONG**

Files
- Existing after S20a `crates/hermes-cli/src/tui/voice_mode.rs`, extend device worker with barge monitoring.
- Existing `crates/hermes-cli/src/tui.rs`, `run_loop` voice event dispatch and exact turn cancellation.

Read first
- Rust `BargeDetector::feed`, `BargePhase`, `BargeConfig` in voice `barge.rs`,
  `VoicePipeline::step_frame` in `pipeline.rs`, CLI `run_loop` existing cancellation token.
- Python `hermes_cli/cli_voice_mixin.py::CLIVoiceMixin._voice_full_duplex_listener`,
  `_voice_submit_barge_utterance`, `speech/voice/mode.py::full_duplex_listen`,
  `speech/voice_mode_transcript.py::is_tts_echo`.

Tests first
- `barge_during_generation_cancels_only_owned_turn`, scripted quiet then sustained speech → one interrupt
  of the active generation, late stale event ignored. During playback stop sound only.
- `barge_echo_does_not_submit`, playback capture matching spoken reply → discarded, distinct capture → prompt.
  Existing Rust BargeDetector is not wired to native terminal turns.

Do

1. With `voice.barge_in: true` (default), start the single microphone owner in monitor mode at voice-origin
   turn start, never install a second device worker. Use existing BargeDetector and BargeConfig, ratio setting
   `voice.barge_in_threshold_multiplier: 3.0`, grace `voice.barge_in_grace_seconds: 0.5`. Reuse calibrated
   450ms quiet floor, 300ms/80% trigger window, and 1200ms pre-roll.
2. Expose `VoiceEvent::Barge(u64, BargePhase)`, carry correct generation. Generation phase cancels only the
   corresponding agent token. Playback phase stops sound only. Latch once and continue capturing the interrupting
   utterance with S19; apply normal stop-phrase and STT handling. For playback, reject normalized echo using
   upstream .6 similarity and 10-character minimum fragment. Do not run on a typed-only session with voice off.
3. Off, explicit interrupt, session switch and quit retire monitor and playback before rearm; transient
   playback true/false only affects the detector phase. No echo-cancellation claim. Keep manual PTT functional
   if monitor cannot open the mic.

Accept `cargo test -p hermes-cli barge_during_generation_cancels_only_owned_turn` and
`cargo test -p hermes-cli barge_echo_does_not_submit` → pass with fake source/sink.

If a mic driver cannot maintain safe exclusive ownership, report device busy and retain push-to-talk controls.

### S21 · Offline vertical acceptance fixture · M

Files
- Existing after plan 01 `crates/hermes-daemon/src/messaging.rs`, integration-style tests of real worker.
- Existing `crates/hermes-cli/src/tui.rs`, one full fake-device terminal speech test.

Read first
- Rust `LoggingHandler::handle` in baseline daemon `serve.rs`, accepted plan-01 ChatHandler, S14/S15
  send/admission tests. In CLI read `run_loop`, `App::handle_key` and
  `wake_transcript_injects_as_submit_and_busy_ignores`.
- Python `tools/tts_tool.py::text_to_speech_tool`, `gateway/run_inbound_transcription.py::_enrich_inbound_voice`.

Tests first
- `speech_voice_note_round_trip` in daemon messaging tests. Admitted Telegram voice fixture, loopback STT,
  scripted model calling speech, loopback TTS returning Opus, final text. Assert one STT prompt and one
  sendVoice under original topic. Unauthorized or duplicate replay → no extra calls.
- `speech_terminal_round_trip` in CLI tui tests. Fake capture/sink, Ctrl+B then stop, transcript reaches normal
  prompt path, successful answer invokes TTS once. Late results after /voice off ignored. Current tests cover pieces.

Do

1. Extend plan-01 boot/worker fixture. Bind loopback to 127.0.0.1:0. Send supported update envelope and serve
   synthetic Ogg through real adapter download route. Use temp config and injected fake keys. Assert STT part,
   model and enriched prompt, then dispatch the scripted model tool through the actual registry.
2. Verify tool JSON, actual audio signature and outbound sendVoice multipart versus fallback sendAudio/sendDocument.
   Assert original route, replay/denial and no duplicate output. For fallback, inject an unavailable converter and
   WAV fixture so the test needs no native tooling.
3. In terminal fixture drive real action/voice event seams with fake source and sink. Verify recorder → STT →
   prompt → TTS → playback and the shutdown fence. No microphone or real keys.

Accept `cargo test -p hermes-daemon speech_voice_note_round_trip` and
`cargo test -p hermes-cli speech_terminal_round_trip` → one pass each.

If a live service differs from its local fixture, record the provider-specific contract check separately.

**Out of scope**

- Desktop GPT-Live WebRTC, wake-word engines, public/remote voice RPC and Discord channel capture are separate features.
- Provider streaming/partial STT, token-stream TTS, auxiliary Gemini audio tags and Python plugin registration are
  outside batch speech. Named command providers cover external local engines.
- Shared entitled Nous Tool Gateway and origin-pinned xAI OAuth are prerequisites outside this plan.
  Speech reports these selections as unavailable until those shared services can supply credentials.
- Native packages/models are operator-installed. This plan adds no lazy package or model installer.

**Order and parallel work**

S01 then S02–S05b bring up HTTP synthesis first. S06–S08 add HTTP transcription. Parallel work holds disjoint files
and must serialize ownership of shared lib/manifest/turn_factory/tui files. S10/S10b can run alongside media client work.
S11b follows S11; S12–S13 wire the standalone tool. S14a/S14/S15 require the referenced plan-01 tasks in the accepted
checkout. S16–S18a can run while those prerequisites settle. S19 can run before TUI integration. S21 exercises the assembled
entry points. Terminal speech can run with gateway messaging disabled.

**Final check**

Run after S21 on the assembled candidate. The loopback fixtures use synthetic data and temporary profile roots.

```bash
set -eu
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
cargo test --offline -p hermes-daemon speech_voice_note_round_trip -- --nocapture
cargo test --offline -p hermes-cli speech_terminal_round_trip -- --nocapture
```

Expect `speech_voice_note_round_trip ... ok` and `speech_terminal_round_trip ... ok`. The first proves one admitted
voice upload reaches the prompt, the real tool writes speech and the correct topic receives one voice receipt.
It also covers file fallback and denied/duplicate input. The second proves record → transcript → turn → playback
and stale-result cancellation. Check native feature compilation on an audio-capable development host.

Manual live check needs a test Telegram bot/chat, a test account for each selected paid service and local audio
devices for real capture/playback. Send a short voice note and verify the transcript and reply. In CLI request
text_to_speech and inspect the saved artifact. In TUI use /voice on, Ctrl+B and /voice tts. Verify an Opus voice bubble
with ffmpeg installed and an honest playable attachment when conversion is unavailable. Edge requires the optional
Edge package, and NeuTTS, KittenTTS, Whisper and Piper need installed models. ElevenLabs voice search needs its own key.

Local OpenAI SDK code verifies multipart array spelling. Mistral TTS's exact SDK HTTP route and JSON casing were
unverified here. S04 must confirm the pinned SDK operation before live acceptance. No vendor endpoint was contacted.
