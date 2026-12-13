# Terminal and command-line parity

**Goal** — Resume a conversation with a readable recap, pick usable chat models, pin cron reasoning, repair a profile,
apply administrator settings, run currently refused CLI verbs, and use the missing full-screen chat controls in Rust.

**State today** — Rust `2c2ff29`.

- `crates/hermes-cli/src/tui.rs::resume_session` switches sessions and prints a count. `run_loop` never prints a recap.
- `crates/hermes-llm/src/models.rs::parse_model_page` keeps IDs only. `main.rs::run_model` and the native picker
  use curated/fallback token windows when a row lacks metadata.
- `crates/hermes-cli/src/main.rs::cron_reasoning_refusal` rejects both flags. `hermes-cron/src/store.rs::JOB_COLUMNS`
  has no effort. `doctor_fix` creates dirs and SOUL.md and prints three unavailable repairs.
- `crates/hermes-config/src/file_backend.rs::FileConfigStore::layers` reads default/profile/local.
  `hermes-agent/src/turn_factory.rs::ProfileSecrets::load` also lacks the managed env file.
- `crates/hermes-cli/src/cli_tails_{a,b,c}.rs` contain named refusals listed in F. `tui.rs::render` and
  `App::handle_key` own the native chat view and input. G compares each feature at its ordinary entry point.

**Upstream reference**

- `hermes_cli/cli_agent_setup_mixin.py::_collect_resume_entries` and `_display_resumed_history`.
- `hermes_cli/chat_catalog.py::catalog_item_is_generation`, `model_switch.py::resolve_display_context_length`.
- `cron/jobs.py::_normalize_reasoning_effort`, `cron/scheduler.py::_resolve_job_reasoning_config`.
- `hermes_cli/doctor_config.py::_check_config_drift`, `doctor_state.py::_check_state_db`, and
  `managed_scope.py::apply_managed_overlay`. F names the Python handler for each refused route.
- `ui-tui/src/app/useInputHandlers.ts::useInputHandlers`, `useSessionLifecycle.ts::useSessionLifecycle`,
  plus the components and slash handlers in G.

**Threat sketch** — Dev mode: not set by the owner yet; written for mvp. Transcript text, provider metadata and remote events are untrusted display inputs.
Saved jobs and profile config can contain sensitive data. Use existing profile boundaries and render text as text.
Admin policy must win over user config. Keep admin values out of profile files, command output and diagnostics.
Run repairs with bounded inputs and preserve existing files. Credential-bearing operations need separate strong review.

**Decisions**

- Reuse the native UI, stores and provider adapters. An Ink port would duplicate the Rust runtime.
- Keep transcript recap separate from agent context. Rendering must leave saved history and token budgets intact.
- Use verified model metadata. A fabricated size is worse than a blank size.
- Store cron effort on the job. Mutating the profile default would change unrelated jobs.
- Reuse typed checks for repairs. Running shell commands derived from diagnostic text puts user data at risk.
- Merge managed settings at read time. Saving the effective view would persist locked settings and possibly secrets.
- Give new verbs the existing CLI entry points. A Python subprocess fallback would introduce a second runtime.

**Interfaces**

- Rust CLI binary is `hermes-agent`; examples in slash help may say `hermes`. No new external dependencies.
- Recap settings are `display.resume_display=full` (`minimal` or `off` hides the recap),
  `resume_exchanges=10`, `resume_max_user_chars=300`, `resume_max_assistant_chars=200`,
  `resume_max_assistant_lines=3`, `resume_skip_tool_only=true`, each under `display`.
- Catalog returns `hermes_llm::ModelListing` with `models: Vec<ListedModel>`;
  `ListedModel { id: String, context_length: Option<usize> }` is unchanged. Unknown sizes remain absent.
- `hermes_cron::{Job,NewJob,CronTurnOverrides}.reasoning_effort: Option<String>`;
  `JobPatch.reasoning_effort: Option<Option<String>>` means keep, clear, or set.
  SQL migration is `ALTER TABLE jobs ADD COLUMN reasoning_effort TEXT`.
  Shared validator is `hermes_cron::store::normalize_reasoning_effort(Option<&str>) -> CronResult<Option<String>>`.
- `hermes_config::managed_scope::ManagedScope::from_process(strict: bool) -> Result<ManagedScope, ConfigError>`.
  `load(&Path, bool)` injects a fixture directory. Use `apply(&Value, &dyn Fn(&str) -> Option<String>) -> Value`
  for reads and `ensure_config_edit(&Value, &Value) -> Result<(), ConfigError>` for writes.
  `env() -> &HashMap<String,String>` is secret-bearing and `locked_config_paths() -> BTreeSet<String>` is not.
- Managed config uses launch-only `HERMES_MANAGED_DIR`, default `/etc/hermes`, containing `config.yaml` and `.env`.
  Dashboard `GET|PUT /api/config`, `GET|PUT|DELETE /api/env` and `POST /api/env/reveal` retain their JSON shape.
  Managed edits and reveals return HTTP 403. The effective config view masks a managed leaf as `"[managed]"`.
- Proxy is loopback `127.0.0.1:8645`. `GET /health` replies
  `{"status":"ok","upstream":"…","authenticated":true}`; `/v1/{tail}` forwards only adapter routes.
  Error JSON is `{"error":{"message":"…","type":"…","code":"…"}}`; type equals code.
- CLI helpers shared across later tasks use existing raw config updates through
  `tui::try_update_profile_config<T>(home: &Path, patch: impl FnOnce(&mut Value) -> Result<ConfigEdit<T>, String>)`.
  The numbered picker introduced in F1 takes `&mut impl BufRead`, `&mut impl Write`, title, and label slice.
  It returns `io::Result<Option<usize>>` with a zero-based index or cancel.

**Tasks**

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| A1 | Resume recap | M | — | main.rs, tui.rs |
| B1 | Keep live model metadata | M | — | models.rs |
| B2 | Exclude non-chat rows | M | B1 | models.rs |
| B3 | Show route-specific context | M | B2 | main.rs, tui.rs, turn_factory.rs |
| C1 | Persist cron reasoning | M | — | store.rs, turn_factory.rs |
| C2 | Wire cron flags and manual turns | M | C1 | main.rs |
| C3 | Apply reasoning on daemon turns | M | C1 | store.rs, cron_ticker.rs, turn_factory.rs |
| D1 | Repair config drift | M | — | main.rs, migrations.rs |
| D2 | Repair dotenv | S | D1 | main.rs |
| D3 | Repair derived session indexes and WAL | M | D2 | main.rs, holder.rs |
| E1 | Load managed scope and locks | M | — | hermes-config/src/lib.rs |
| E2 | Use scope in runtime reads | M | E1 | file_backend.rs, turn_factory.rs |
| E3 | Guard native config writes | M | E1, E2 | main.rs, tui.rs |
| E4 | Guard dashboard settings | M | E1, E2 | dashboard_api.rs |
| F1 | Interactive fallback changes | M | B3, E3 | cli_tails_a.rs, tui.rs |
| F2 | Probe fallback routes | M | — | main.rs, cli_tails_a.rs |
| F3 | Migrate xAI model references | M | D1, E3 | cli_tails_a.rs |
| F4 | Restore archived worktrees | M | — | main.rs, cli_tails_a.rs |
| F5a | Publish worktree snapshot | M | F4 | worktree_archive.rs |
| F5 | Reclaim branches and sweep owned worktrees | M | F5a | cli_tails_a.rs |
| F6 | Windows and WSL clipboard | M | — | cli_tails_b.rs |
| F7 | Journey edit and delete | M | — | cli_tails_b.rs, memory.rs |
| F8 | MoA picker | M | B3, E3, F1 | cli_tails_c.rs |
| F9 | Open Portal subscription page | S | — | cli_tails_c.rs |
| F10 | Install and restart LSP servers | M | — | cli_tails_a.rs, hermes-lsp/src/lib.rs |
| F11 | Portal onboarding | M | B3, E3 | main.rs, tui.rs, cli_tails_c.rs |
| F12a | Report Portal Tool Gateway routes | M | — | main.rs, cli_tails_c.rs |
| F12 | List and manage Portal connectors | M | F12a | cli_tails_c.rs, portal_accounts.rs |
| F13 | Guard subscription proxy | M | — | hermes-daemon/src/lib.rs |
| F14 | Wire subscription proxy CLI | M | F13, 06 P7a | main.rs, cli_tails_c.rs |
| F15 | Migrate Relay export settings | M | E1 | main.rs, cli_tails_a.rs |
| F16 | Resolve named send targets | M | — | cli_tails_a.rs |
| F17 | Preview plugin packs | M | — | main.rs, cli_tails_c.rs |
| F18 | Pet settings and local selection | M | E3, F1 | main.rs, cli_tails_c.rs |
| F19 | Probe computer-use driver | M | — | cli_tails_c.rs, dashboard_api_ext.rs |
| F20 | Install and list Petdex assets | M | F18 | cli_tails_c.rs, pets.rs, Cargo.lock |
| F21 | Show and remove installed pets | M | F20 | cli_tails_c.rs, pets.rs, image_meta.rs |
| F22 | Inspect local plugin manifests | M | — | main.rs, cli_tails_c.rs |
| F23 | Manage 1Password references | S | E3 | cli_tails_c.rs |
| F24 | Wire vault items and sources | M | F20, 08 G2b/G2d | cli_tails_c.rs, credential_vault/local.rs |
| F25 | Vault key location and migration | M | F24 | cli_tails_c.rs, credential_vault/local.rs |
| F26 | WhatsApp mentions | M | F16, 03 P03-03 | cli_tails_a.rs, whatsapp.rs, serve.rs |
| G1 | Safe draft discard and Escape timing | S | — | tui.rs |
| G2 | Composer shortcuts and completion | M | B3, G1 | tui.rs |
| G3 | Collapsible multiline paste | M | G1, G2 | tui.rs |
| G4 | Scroll behind prompt cards | M | G1 | tui.rs |
| G5 | Markdown blocks and density | M | E3 | tui.rs |
| G6 | Live todo and sticky question | M | A1, G4 | tui.rs, main.rs |
| G7 | Skills browse and preview | M | G2 | tui.rs |
| G8 | Live work dock and history | M | G4 | tui.rs, main.rs |
| G9 | Run background prompts | M | A1, G8 | tui.rs, turn_factory.rs |
| G10 | Native voice input ownership | S | G1, G2, G3, 07 S20c | tui.rs |
| G11 | Journey timeline and playback | M | F7, G7 | tui.rs, cli_tails_b.rs |
| G12 | Select and copy ranges | M | F6, G4 | tui.rs, cli_tails_b.rs |
| G13 | Local image previews | M | G5, F21 | tui.rs, image_meta.rs |

### A1 — Resume recap (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `run_tui_subcommand`.
  Existing `crates/hermes-cli/src/tui.rs`, `run`, `run_loop`, `resume_session` and its tests.
- **Read first** — Rust `switch_ui_session`, the `"history"` arm using `ReadOnlyStore::load_messages`, and
  `hermes_contracts::MessageRecord`. Python `cli_agent_setup_mixin.py::_collect_resume_entries`,
  `_display_resumed_history`, `_tool_calls_summary`, `_user_display_text`, and `config_defaults.py`'s display block.
- **Interfaces**

  ```rust
  pub async fn run(ctx: &ChatContext, resumed: bool) -> Result<(), RunError>;
  fn resume_recap(display: &serde_json::Value, messages: &[hermes_contracts::MessageRecord]) -> Vec<String>;
  fn append_resume_recap(app: &mut App, home: &std::path::Path, id: &str);
  ```

  `display.resume_display` defaults to `full`. `minimal` and `off` suppress the recap. The Python renderer
  only checks `minimal`, although Python's settings selector offers `off`; honor the documented selector.
  Default `display.resume_exchanges=10`, `resume_max_user_chars=300`, `resume_max_assistant_chars=200`,
  `resume_max_assistant_lines=3`, `resume_skip_tool_only=true`. Treat malformed limits as absent.
- **Do**
  1. In `run_tui_subcommand`, take the bool from `pre_resolved_session.is_some()` before moving the ID. Carry it into
     `run_loop`, and call `append_resume_recap` after the welcome lines. Keep noninteractive output untouched.
  2. In `resume_session`, call the same helper after a successful switch and its existing summary. This covers the
     typed command and the session picker. Use `ReadOnlyStore::open_read_only` and `load_messages`. A read error
     yields `Cannot load history: {e}`. Leave the model-facing history alone.
  3. Make plain system lines headed `Previous Conversation`, with labels `● You:` and `◆ Hermes:`. Skip system,
     tool and session-meta rows. Strip ANSI with `hermes_tools::strip_ansi`, drop remaining controls except
     newline and tab. Match Python `cli_render.py::_strip_reasoning_tags`, including closed, orphan-close
     and unclosed reasoning tags from `agent/think_scrubber.py::THINK_TAG_NAMES` and tool-call XML.
     Never display tool arguments or provider replay fields. Show `[N tool call(s): names]` with up to four
     distinct names in first-seen order, plus `, ...` if needed. Honor tool-only suppression.
  4. Cap by Unicode characters. Clip earlier assistant rows by lines first, adding ` ...`, then by characters,
     adding `...`. Clip all user rows by characters with `...`. Keep the last assistant row in full if retained.
     Keep the last `2 * resume_exchanges` visible rows (saturating arithmetic). Add
     `... N earlier messages ...` for omitted rows. A zero limit or no visible rows yields no panel.
- **Tests first** — In `tui.rs` add `resume_recap_modes_and_tail` with older rows, multibyte text, a trailing user row
  after a long final assistant, and all three modes. Assert clipping only on earlier rows, exact hidden count,
  and empty output in minimal/off. Add `resume_recap_hides_control_and_tool_data` with an OSC, reasoning block,
  tool-only row, and argument sentinel. Assert no sentinel or control sequence and that tool-only opt-in works.
  Add `resume_switch_appends_recap` using a store fixture. All three fail because the existing switch prints just a count.
- **Accept** — Run `cargo test -p hermes-cli --offline resume_recap` and
  `cargo test -p hermes-cli --offline resume_switch_appends_recap`. Both report passing tests.
- **If** — `MessageRecord` has plain content and no display-kind fields. Python can also project withheld prompts,
  steering and compaction carriers, and show durable events. Do not infer these from ordinary message prose.
  Use only Rust's stored transcript in this recap, and keep fresh sessions and named create-if-missing silent.

### B1 — Keep live model metadata (M)

- **Files** — Existing `crates/hermes-llm/src/models.rs`. Change `parse_model_page`, `absorb_page`,
  `fetch_live_ids_async`, `fetch_live_ids_blocking`, `fetch_live_ids_blocking_on_thread` and both public list functions.
- **Read first** — Rust `ListedModel`, `OPENAI_CURATED_MODELS`, `curated_listing`, and `fake_models_server`.
  Python `hermes_cli/models_local.py`'s `context_length` discovery and `model_switch.py::resolve_display_context_length`.
- **Interface** — `fn parse_model_page(body: &str) -> Result<(Vec<ListedModel>, Option<String>), String>`.
  Keep the public `ListedModel { id: String, context_length: Option<usize> }` and `ModelListing` shapes.
- **Do**
  1. From each `data` row take the trimmed nonempty ID. Take the first positive integer in `context_length`,
     `context_window`, `max_input_tokens`, then `top_provider.context_length`. Reject zero, negatives, fractional
     numbers and overflow. Preserve list order. When a duplicate has a window and the first row lacked one,
     fill the first row's window. Keep the first positive window otherwise. Never treat an output cap as context.
  2. Pass rows through pagination and deduplicate across pages the same way. Keep cursor handling, deadlines and
     partial-list notices. Return rows directly from both public list functions. Fill missing context from
     `OPENAI_CURATED_MODELS` only on the official OpenAI route. Leave missing windows absent on custom endpoints.
- **Tests first** — In `models.rs`, `live_catalog_preserves_context_in_both_clients` uses the fake HTTP sender with
  `local-a` at 32768, duplicate `local-a`, `local-b` with invalid size, and `local-c` with only an output cap.
  Expect one 32768 row and two unknown sizes via both listing functions. The baseline discards all four fields.
  Add `model_page_duplicate_fills_missing_window` with a later 8192 duplicate and assert the first position.
- **Accept** — `cargo test -p hermes-llm --offline models::tests` passes, including existing pagination and SSRF tests.
- **If** — A valid page has no chat models after B2. Preserve the distinction between a valid empty list and a fetch error.

### B2 — Exclude non-chat catalog rows (M)

- **Files** — Existing `crates/hermes-llm/src/models.rs`. Change `parse_model_page`,
  `curated_listing`, both `list_provider_models*` functions and their tests.
- **Read first** — Rust `live_wire_for`, `OPENAI_CURATED_MODELS`; Python `chat_catalog.py::catalog_item_is_generation`,
  `model_id_is_generation`, `models.py::_openai_catalog`, `models_local.py`'s local catalog.
- **Interface** — `fn catalog_item_is_non_chat(item: &serde_json::Value) -> bool`. Public listing types stay as in B1.
- **Do**
  1. Filter before deduplication. Use the Python separator-qualified ID rule for image/video, image/video gen,
     text-to-image/video, stable-diffusion, sdxl and flux. Match case-insensitively. Preserve vision/VL IDs.
  2. Match the exact upstream image/video type tokens at `type`, `capabilities.type` and in `tags`,
     `capabilities.tags`, and `metadata.tags`. Treat `architecture.output_modalities` with image/video and
     without text/chat as generation. Also exclude explicit embedding, rerank, transcription and speech synthesis
     types and separator-qualified OpenAI embedding, whisper, tts and moderation IDs. Keep unknown custom IDs.
  3. In both public list functions, match official hostnames exactly or by a dot-delimited official regional suffix.
     Apply the upstream official OpenAI curated intersection, preserving curated order, including the live-only
     Astra exception (`gpt-6-astra`, `gpt-6-astra-900k`). Keep existing custom endpoint routing and fallback notices.
     When a custom result is all filtered, show no choices and `No chat models found for this provider.`
- **Tests first** — In `models.rs`, `model_page_hides_non_chat_but_keeps_vision` feeds
  `flux.1`, an opaque ID with `capabilities.type=image_generation`, `text-embedding-3-small`,
  and `vendor/vision-chat` at 65536. Only the last survives. `model_catalog_host_scope` checks canonical,
  regional, local and `api.openai.com.example.invalid` host classification. The baseline accepts every row.
- **Accept** — `cargo test -p hermes-llm --offline models::tests` passes.
- **If** — Do not infer capabilities from model size, input modality or an unknown vendor ID.

### B3 — Show the selected route's context (M)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `run_model`. Existing `crates/hermes-cli/src/tui.rs`,
  `setup_model_listing_at` and the bare model branch of the slash handler.
  Existing `crates/hermes-agent/src/turn_factory.rs`, `model_listing_for_provider_at`.
- **Read first** — Rust `models_dev_entry`, `known_context_length`, `resolved_route_provider_at`, `setup_split_model`,
  `format_context_length`. Python `model_switch.py::effective_context_pin` and `resolve_display_context_length`.
- **Interface** — Keep the existing listings. Add
  `fn setup_model_labels(listing: &hermes_llm::ModelListing) -> Vec<(String, String)>` in `tui.rs`.
  First field is the submitted selector; second is the visible label.
- **Do**
  1. In the shared profile listing, use `model.context_length` only when the listed provider and normalized ID
     match the configured route. Apply a positive matching `custom_providers[].models.<id>.context_length`
     if present. Keep endpoint-reported sizes for other rows; use a route-matched offline size where verified.
  2. Consume the resulting window in the CLI current-model header, CLI list and TUI picker. Use `unknown` for
     the header if absent, and omit the suffix for unknown rows. A cross-provider row never gets the current
     marker solely because its basename matches. Leave `known_context_length` available to runtime consumers.
  3. Setup shows the same context label. Store labels next to values through the worker result and wizard poll.
     Keep `SETUP_MODEL_CUSTOM`, `SETUP_MODEL_KEEP`, and existing routing semantics. An empty slash list prints
     the B2 notice and keeps the overlay closed.
- **Tests first** — In `tui.rs`, extend `bare_model_picker_shows_live_openai_models_from_endpoint` with a 65536
  custom row and an unknown row; require a `65.5K context` label only on the measured row. Add
  `setup_model_labels_preserve_selectors` with a provider-qualified ID and 32768. In `turn_factory.rs`,
  `model_listing_context_pin_is_route_specific` checks a configured model and another provider with its same ID.
  Today the setup loses metadata and the listing does not apply the route's context pin.
- **Accept** — `cargo test -p hermes-cli --offline model_picker` and
  `cargo test -p hermes-agent --offline model_listing_context_pin` pass.
- **If** — Keep the current network fetch and cached metadata paths. A per-row HTTP probe would delay opening the picker.

### C1 — Persist the cron job's effort (M, STRONG)

- **Files** — Existing `crates/hermes-cron/src/store.rs`, `Job`, `NewJob`, `JobPatch`,
  `CronStore::create_job`, `update_job`, `open_with_wait`, `CronReader::job_columns`,
  `job_from_row`, `schedule_payload_fingerprint`. Existing `crates/hermes-agent/src/turn_factory.rs`,
  literal in `cron_preload_refuses_symlink_escape_and_traversal_names` (the `let job_with` fixture).
- **Read first** — Rust `normalize_optional_text`, `JOB_COLUMNS` and
  `open_migrates_pre_script_schema_and_preserves_legacy_script_job`.
  Python `cron/jobs.py::_normalize_reasoning_effort` and `hermes_constants.py::parse_reasoning_effort`.
- **Interfaces**

  ```rust
  // On Job and NewJob:
  pub reasoning_effort: Option<String>,
  // On JobPatch, outer None = keep, inner None = clear:
  pub reasoning_effort: Option<Option<String>>,
  // Public inside hermes_cron::store:
  pub fn normalize_reasoning_effort(value: Option<&str>) -> CronResult<Option<String>>;
  ```

  SQL: add nullable `reasoning_effort TEXT` to `jobs`.
  Existing databases use `ALTER TABLE jobs ADD COLUMN reasoning_effort TEXT` in the existing migration transaction.
- **Do**
  1. Add the field and `None` defaults. Include it in `JOB_COLUMNS`, the read-only `NULL` projection, and
     `job_from_row`. Add it to both bound INSERT/UPDATE parameter lists. Update the agent test literal with `None`.
  2. Normalize by trimming and lowercasing. Blank or absent means no pin. Map `false` and `disabled` to `none`.
     Accept `none, minimal, low, medium, high, xhigh, max, ultra`. Invalid values return `CronError::InvalidSchedule`
     with `Invalid reasoning_effort {value:?}. Valid levels: none, minimal, low, medium, high, xhigh, max, ultra`
     plus ` (empty string clears the override).` Apply on create and changed patch input. Leave raw old pins
     readable; the turn path will handle invalid stored values.
  3. Mix the new optional string into `schedule_payload_fingerprint`, next to the model and endpoint pins.
- **Tests first** — In `store.rs`, `job_effort_round_trips_and_clears` creates ` HIGH `, checks reopen via
  `CronReader`, checks untouched edit preserves high, clears with whitespace, and rejects a bad update without
  changing the row. `legacy_reader_projects_no_effort` reads a pre-column fixture before and after writer migration.
  No field or projection exists today. Verify an edit changes the fingerprint while a read does not.
- **Accept** — `cargo test -p hermes-cron --offline effort` and
  `cargo test -p hermes-agent --offline cron_preload_refuses_symlink_escape` pass.
- **If** — Keep the existing exclusive ownership and migration path. Do not rebuild the table or assign a default effort.

### C2 — Wire cron flags and manual turns (M)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `CronCreateArgs`, `CronEditArgs`,
  `run_cron_create`, `run_cron_edit`, `CronCreatePins`, `cron_add_job_full`, `CronEditSpec::any_field`,
  `cron_update_job`, `cron_reasoning_refusal`, `ContextCronTurnRunner::run_job_turn` and tests.
- **Read first** — Rust `run_cron_run`, `cron_turn_runner_for`, `agent_cfg.reasoning_effort` in turn assembly.
  Python `hermes_cli/subcommands/cron.py` create/edit declarations and `cron/scheduler.py::_resolve_job_reasoning_config`.
- **Interface** — `hermes cron create|edit --reasoning-effort <level>`; default unset; edit accepts `""`
  to clear. `none` is a pin. Scope is the job; no config or environment key is written.
- **Do**
  1. Replace the refusal with C1 validation before opening the writer. On error print the validation message
     and fail. Add `reasoning_effort: Option<String>` to `CronCreatePins` and assign it to `NewJob` in
     `cron_add_job_full`. Put the nested optional value on `CronEditSpec`; include it in `any_field()`
     and forward it to `JobPatch` in `cron_update_job`. With no edit flag leave the patch unset.
     Document valid levels and the clear operation in clap help.
  2. Apply a valid stored pin to the cloned `ChatContext.reasoning_effort`. On invalid stored data warn
     `Job '{id}': invalid stored reasoning_effort — ignoring the pin` and retain the profile value.
     Leave explicit `none` intact. Transport capability checks and clamping stay in the existing transport.
  3. Remove the two refusal tests by replacing them with the cases below.
- **Tests first** — In `main.rs`, replace `cron_create_reasoning_effort_refuses_and_stores_nothing` with
  `cron_create_reasoning_effort_stores_validates`: valid high stores a row, bad spelling stores none.
  Replace `cron_reasoning_refusal_names_only_reasoning_effort` with `cron_edit_reasoning_effort_keeps_or_clears`:
  edit only the name, then set disabled, then clear. Expect high, none, SQL NULL respectively.
  Add `manual_cron_reasoning_effort_wins` using the existing loopback turn fixtures, profile high, job low;
  assert the request carries low. The refusal or profile default fails these cases today.
- **Accept** — `cargo test -p hermes-cli --offline reasoning_effort` passes.
- **If** — A script-only job may carry the field, as upstream does. No model or reasoning request runs for it.

### C3 — Apply cron pins on daemon turns (M)

- **Files** — Existing `crates/hermes-cron/src/store.rs`, `CronTurnOverrides`, `Job::turn_overrides`.
  Existing `crates/hermes-daemon/src/cron_ticker.rs`, the production `run_turn_with_overrides` and fixtures.
  Existing `crates/hermes-agent/src/turn_factory.rs`, `ProfileSecrets` and `run_unattended_turn_inner`.
- **Read first** — Rust `CronTurnOverrides::is_empty`, `pinned_secrets`, `run_cron_turn`,
  `scheduler.rs`'s `CronTurnPort` and override dispatch. Python `cron/scheduler.py::_resolve_job_reasoning_config`.
- **Interfaces**

  ```rust
  // On CronTurnOverrides:
  pub reasoning_effort: Option<String>,
  // On ProfileSecrets, private field initialized to None plus this builder:
  pub fn with_reasoning_effort_pin(self, effort: Option<&str>) -> Self;
  ```
- **Do**
  1. Validate the stored pin with C1's helper in `Job::turn_overrides`. Warn with the job ID only for corrupt
     values. Include the optional effort in `is_empty`. Update all exact struct literals in the two owning
     files, and the store assertion for `turn_overrides`.
  2. Attach the reasoning pin to the already profile-confined `ProfileSecrets` in `pinned_secrets`. Build
     `AgentConfig.reasoning_effort` from that private pin, then fall back to `config_reasoning_effort_at`.
     Do not put it in the process environment. Keep the public `run_cron_turn` signature and approval posture.
- **Tests first** — Extend `pinned_secrets_apply_model_provider_and_base_url_pins` with a reasoning-only override
  and an unpinned adjacent profile. In `turn_factory.rs` add `unattended_effort_pin_beats_profile` using the
  existing local fake transport pattern. Verify the wire disables reasoning when profile says high,
  plus a high request when no pin is present. Current turn assembly only reads config.
- **Accept** — `cargo test -p hermes-daemon --offline pinned_secrets` and
  `cargo test -p hermes-agent --offline unattended_effort_pin` pass.
- **If** — Keep the new field out of debug output if the existing snapshot debug lanes deliberately hide overrides.

### D1 — Repair configuration drift (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `doctor_fix`, `run_doctor`, `DoctorArgs`, doctor tests.
  Existing `crates/hermes-config/src/migrations.rs`, `migrate_config_file_locked` backup path.
- **Read first** — Rust `guard_doctor_paths`, `doctor_print_checks`, `cli_tails_a.rs::run_config_migrate`,
  `MigrateFileOutcome`. Python `doctor_config.py::_drift_config_version` and `_drift_stale_root_keys`.
- **Interface** — `fn doctor_fix_config(home: &Path) -> Result<bool, String>`. True means a config write happened.
- **Do**
  1. Run `hermes_config::migrate_config_file` on an existing regular, non-symlink config only. Keep absent config
     as a skip and malformed or future versions byte-identical. Report `Config migrated to latest version`
     only on an actual migration; show backup path. Use a private, create-new backup for exact original bytes.
     Preserve existing backup files by using the first free numeric suffix if the base backup name is occupied.
  2. In a locked `tui::try_update_profile_config` pass, move string root `provider` and `base_url` into `model`
     when the nested value is absent or falsey. Trim and preserve a bare model as `model.default`. Preserve a
     nonempty nested value and remove the displaced legacy key. Unchanged input returns `ConfigEdit::Unchanged`.
     Emit `Migrated stale root-level keys into model section` after the write succeeds.
  3. Replace the config drift entry in `DOCTOR_FIX_UNAVAILABLE` with this actual repair. Run the local check report
     after repairs in `run_doctor`. Return failure if a repair fails or the post-repair checks fail. Preserve
     ordinary doctor read-only and `--live` behavior. Update the help scope as D2 and D3 add repairs.
- **Tests first** — In `main.rs`, `doctor_repair_config_ladder_and_nested_precedence` uses old config with bare
  model and root values; expect migrated stamp, preserved nested winner and no legacy keys on repeat.
  `doctor_repair_config_rejects_unparseable` compares exact bytes after failure. In `migrations.rs`,
  `migration_does_not_replace_existing_backup` seeds a different backup at the expected path. Today no config
  repair runs and the ladder can replace the prior backup.
- **Accept** — `cargo test -p hermes-cli --offline doctor_repair_config` and
  `cargo test -p hermes-config --offline migration_does_not_replace_existing_backup` pass.
- **If** — Upstream warns about legacy custom provider entries requiring a manual conversion. Keep that data intact.

### D2 — Repair the dotenv file (S, STRONG)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `doctor_fix`, `doctor_env_malformed_line` callers and tests.
- **Read first** — Rust `doctor_create_owned_probe`, `hermes_config::ConfigWriteLock::acquire`,
  `atomic_write_preserving_mode`. Python `doctor_config.py::_check_env_file`, `_drift_max_iterations_ghost`.
- **Interface** — `fn doctor_fix_env(home: &Path) -> Result<(), String>`.
- **Do**
  1. Under the profile config write lock, detect missing `.env` with `symlink_metadata`. On absence, use
     `OpenOptions::create_new(true)` and Unix mode 0600 for an empty file. Print `Created empty {path}` and
     `Run 'hermes setup' to configure API keys`. If a concurrent creator wins, read its file as existing.
  2. Refuse symlinks, non-regular files, and malformed existing input without echoing contents. On valid
     input only, when configured `agent.max_turns` (or legacy root `max_turns`) differs from the file's
     `HERMES_MAX_ITERATIONS`, remove only the exact key assignments including `export` form and duplicates.
     Keep the other bytes, line endings and existing mode. Print `Removed stale HERMES_MAX_ITERATIONS from .env`.
     No comparison against the ambient environment. Do not repair syntax by guessing.
  3. Replace the env repair refusal and propagate real failures to D1's final exit logic.
- **Tests first** — In `main.rs`, `doctor_repair_env_creates_private_file` expects empty bytes and mode 0600 on
  Unix in a temp home, and a second run succeeds. `doctor_repair_env_only_removes_stale_budget` uses fake
  assignments and a comment; assert other bytes including CRLF persist. `doctor_repair_env_rejects_symlink`
  checks both link and target remain. Currently this repair is a named refusal.
- **Accept** — `cargo test -p hermes-cli --offline doctor_repair_env` passes.
- **If** — Existing malformed credentials remain an operator repair. Doctor must report a line number only.

### D3 — Repair derived session indexes and checkpoint WAL (M, STRONG)

- **Files** — Existing `crates/hermes-store/src/holder.rs`, add an owned repair method on `StoreHolder`.
  Existing `crates/hermes-cli/src/main.rs`, `doctor_fix` and state check output.
- **Read first** — Rust `open_own_db_patience`, `init_schema`, `fts_layout_drift_tables`,
  `stamp_settled_fts_layout` and `v29_v30_absent_trigram_is_created_and_rebuilt_on_open`.
  Python `doctor_state.py::_repair_state_db`, `_state_db_health`, `_state_db_wal`.
- **Interface** — `pub fn repair_session_indexes_and_wal(&self) -> StoreResult<(bool, i64, i64)>`.
  Return rebuilt, WAL log frames and checkpointed frames. CLI only opens a pre-existing guarded state database.
- **Do**
  1. Use the owned writer and its mutex throughout. Leave normal schema healing in `init_schema`. Check both
     known FTS tables with the FTS5 `integrity-check` command and rank 1; if derived content is inconsistent,
     rebuild just the affected indexes in one transaction and recheck. Use constant table names.
  2. Run `PRAGMA wal_checkpoint(PASSIVE)` after the transaction. Checkpoint only above `50 * 1024 * 1024` WAL bytes;
     report partial checkpoints as busy if log frames exceed checkpointed frames. Never truncate a busy WAL.
     Skip a missing database. On canonical-table or schema corruption, return the path and restore/recover
     guidance. The Rust safe default limits automatic repair to its owned schema and derived data.
  3. Call from `doctor_fix` after `guard_doctor_paths`, with the other initialized profile operations.
     Delete the remaining unconditional unavailable list. Keep recovery of a malformed SQLite schema and
     canonical b-tree salvage as manual operations pending a backed recovery interface.
- **Tests first** — In `holder.rs`, `doctor_rebuilds_fts_without_changing_messages` seeds a message and a missing
  FTS index entry in valid SQLite, then checks search and unchanged message rows after repair. Add a writer-busy
  fixture using the short-patience API. In `main.rs`, `doctor_repair_state_skips_missing_database` verifies no
  new DB. Baseline has no doctor call into the store writer.
- **Accept** — `cargo test -p hermes-store --offline doctor_rebuilds_fts` and
  `cargo test -p hermes-cli --offline doctor_repair_state` pass.
- **If** — A returned SQLite corruption error needs classification by table and operation. It is never permission to
  delete a database, replace a live file, or write `sqlite_schema` directly.

### E1 — Load managed scope and compute locks (M, STRONG)

- **Files** — New `crates/hermes-config/src/managed_scope.rs`; existing `crates/hermes-config/src/lib.rs`,
  expose the module. No behavior changes to callers in this task.
- **Read first** — Rust `deep_merge`, `expand_env_refs`, `parse_dotenv_layer`, `ConfigError`. Python
  `managed_scope.py::get_managed_dir`, `_load_managed_file`, `promote_bare_models`,
  `apply_managed_overlay`, `_flatten_keys`, and `config.py::_exit_if_key_managed`.
- **Interfaces**

  ```rust
  pub fn managed_dir(override_value: Option<&str>) -> std::path::PathBuf;
  pub struct ManagedScope { /* private dir, config, env fields */ }
  impl ManagedScope {
      pub fn load(dir: &std::path::Path, strict: bool) -> Result<Self, super::ConfigError>;
      pub fn from_process(strict: bool) -> Result<Self, super::ConfigError>;
      pub fn apply(&self, user: &serde_json::Value, process: &dyn Fn(&str) -> Option<String>)
          -> serde_json::Value;
      pub fn locked_config_paths(&self) -> std::collections::BTreeSet<String>;
      pub fn ensure_config_edit(&self, before: &serde_json::Value, after: &serde_json::Value)
          -> Result<(), super::ConfigError>;
      pub fn env(&self) -> &std::collections::HashMap<String, String>;
      pub fn dir(&self) -> &std::path::Path;
  }
  ```

  `HERMES_MANAGED_DIR`: nonempty trimmed launch-process override else `/etc/hermes`. Directory contains
  `config.yaml` and optionally `.env`; both absent by default. Missing override directory means no policy.
- **Do**
  1. Read files independently and strip UTF-8 BOM. Empty YAML means empty mapping. Nonmapping, unreadable
     or invalid input uses a generic source-path diagnostic without bytes. Non-strict returns an empty
     layer for the bad file. Strict returns an error. A missing file is empty in either mode.
  2. Expand managed YAML using the provided process lookup alone, then normalize the managed root model
     string to `model.default`. Promote a profile root model string when the managed model is an object.
     Deep merge managed settings over the supplied effective user config. Preserve the input if the
     managed scope is empty. Keep files read-only. Leaf arrays and empty mappings count as locked keys.
  3. For edit validation, normalize old and new model spelling when comparing. Apply managed leaf paths
     to a raw-document diff: reject edits to a leaf, its replaced ancestor, or a descendant under a managed
     scalar/array. Allow changes to siblings. Use
     `Cannot change '{key}': it is managed by your administrator ({path}) and cannot be changed.`
     No input values in error output. For callers that accept attempted operations, reject a direct edit of a
     locked key even when the submitted value is the same. Do not publish an edited raw config as effective.
- **Tests first** — In `managed_scope.rs`, `managed_scope_merge_and_lock` uses a temp directory with
  managed `model.provider` and a profile bare model; require both, and allow only sibling writes.
  `managed_scope_env_and_strict_errors` has a BOM, an invalid YAML mapping, and conflicting user/process
  lookups; expect managed refs to use the process lookup, and a strict source-path error without input text.
  No scope API or admin precedence exists today.
- **Accept** — `cargo test -p hermes-config --offline managed_scope` passes.
- **If** — Match the loader's literal dotenv behavior for credential snapshots in E2. Keep `HERMES_MANAGED_DIR`
  out of parsed env overrides. Treat the bootstrap override as administrator supplied, as upstream does.

### E2 — Use managed scope in runtime reads (M, STRONG)

- **Files** — Existing `crates/hermes-config/src/file_backend.rs`, `FileConfigStore` and its `ConfigStore` impl.
  Existing `crates/hermes-agent/src/turn_factory.rs`, `profile_config_values_with_lookup_at`,
  `ProfileSecrets::load`, `env_expansion_lookup_at` and tests.
- **Read first** — Rust `ConfigStore::load_merged`, `ConfigCache::reload`, `FileConfigStore::stamp`,
  `ProfileConfigValues`, `parse_profile_dotenv`. Python `config_effective.py::load_user_config_effective`
  and `env_loader.py::resolve_home_dotenv`.
- **Interface** — `pub fn with_managed_dir(self, dir: Option<std::path::PathBuf>) -> Self` on `FileConfigStore`.
  `None` explicitly disables auto scope for a fixture. Default constructors use process discovery.
- **Do**
  1. In `FileConfigStore` merge regular layers and expand their env refs using the existing lookup. Then apply
     the managed scope, using the launch process lookup for its YAML. Include both managed files in cache
     invalidation. Re-read directory presence so creation and removal refresh effective config.
  2. Keep `ProfileConfigValues.raw` for raw callers. Fill `merged` via the same overlay after user expansion.
     An absent profile config behaves as an empty base if an administrator file is present. A malformed user
     file keeps the existing error behavior. Readers selecting raw keys for override presence must also see
     managed keys (search `.raw` in this file and keep raw-only migration logic untouched).
  3. Overlay managed env keys after profile and launch credential fallbacks. Keep them in the snapshot.
     Never call `set_var` or pass arbitrary managed env to a terminal subprocess. For unqualified user
     expansion, make managed env values available as the winning env layer. Managed YAML expansion uses
     the real launch lookup, independent of the profile file. Move or share `parse_profile_dotenv` if
     necessary so credential bytes stay literal, including `$`. That is an intentional Rust difference
     from Python dotenv interpolation. Runtime provider and terminal route checks honor managed
     config pins even when a normal profile/env preference would have won.
- **Tests first** — In `file_backend.rs`, `managed_scope_file_reload` verifies a changed admin file invalidates
  effective config without rewriting the user file. In `turn_factory.rs`, `managed_scope_model_and_env_are_effective`
  supplies separate injected profile, process and managed maps; assert admin wins and sibling remains.
  Current readers only consider regular profile layers. Keep ordinary no-scope tests isolated.
- **Accept** — `cargo test -p hermes-config --offline managed_scope_file_reload` and
  `cargo test -p hermes-agent --offline managed_scope_model_and_env_are_effective` pass.
- **If** — The trait's cache uses a signature, not `stamp` as its only input. Include effective managed contents
  and referenced process env in the signature. Keep the last good view on a transient strict reload error.

### E3 — Guard native settings writes and show the scope (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `try_update_profile_config`, boot display reader.
  Existing `crates/hermes-cli/src/main.rs`, `run_config_at_home`, `config_get_value`,
  `config_write_sets`, `config_remove_key`, and config tests.
- **Read first** — Rust `read_profile_config_value`, `update_profile_config`, `config_display_value`,
  `config_env_value`. Python `config_show.py`'s managed banner and `config.py::env_write_refusal`,
  `_exit_if_key_managed`.
- **Do**
  1. Keep the raw config reader and write lock. Compare candidate against raw input with E1's strict
     managed edit check inside the existing lock, after patch and before disk write. Cover direct set/unset
     attempts even if the raw diff is empty. A batch touching one locked path changes nothing.
  2. In ordinary config show/get and native display reads apply managed config on reads. For show/get,
     display `Some settings are managed by your administrator ({dir})` with leaf names. For an administrator
     value retrieved through any output mode, print `[managed]`; never print a resolved managed env or YAML
     value through `--raw`. Preserve user-only raw output for unpinned paths.
  3. Guard any CLI env-shaped set/unset already routed to env handling with
     `Cannot {action} {key}: it is managed by your administrator ({dir}/.env) and cannot be changed.`
     Give diagnostics the actual owning path. Keep raw repairs and runtime overlays distinct.
- **Tests first** — In `main.rs` add `config_managed_write_refused_atomically` with one locked and one unlocked
  path; assert both raw bytes unchanged after refusal and exit 1. In `tui.rs`,
  `tui_managed_config_only_locks_owned_leaf` tests sibling edits through the shared updater.
  The baseline write path never asks the admin scope.
- **Accept** — `cargo test -p hermes-cli --offline managed_config` passes.
- **If** — Direct editing of a raw profile file can change its bytes. Runtime resolution still overlays locked
  values. This task does not make an administrator directory writable through the CLI.

### E4 — Enforce policy in dashboard settings handlers (M, STRONG)

- **Files** — Existing `crates/hermes-daemon/src/dashboard_api.rs`, `get_config`, `put_config`, `put_env`,
  `delete_env`, `reveal_env` and tests.
- **Read first** — Rust `merged_config`, `read_config_file`, `lock_profile_config`, `remove_dotted`,
  `env_rows`. Python `hermes_cli/web_routers/config_env.py`'s config and env handlers,
  `config.py::_exit_if_key_managed`, `env_write_refusal`.
- **Interface** — Preserve existing `GET|PUT /api/config?profile=<name>` JSON shape including PUT
  `{"_unset":["section.key"],"section":{"key":value}}`. Preserve `GET|PUT|DELETE /api/env` and
  `POST /api/env/reveal` bodies. Return HTTP 403 with the existing API error envelope for managed writes
  or managed reveals. Mask managed leaves as `"[managed]"` in effective config JSON.
- **Do**
  1. For config PUT, check requested paths and raw before/after candidate inside the existing lock.
     Refuse a parent update only when it would touch a managed child. For raw GET, read raw user config
     and still mask managed leaf locations. Apply the same mask in the effective GET and PUT response.
  2. Env PUT, DELETE and reveal must check name membership against the managed env map. Keep managed env
     values confined to runtime uses. Honor the existing HTTP authorization and rate-limit layers.
- **Tests first** — In `dashboard_api.rs`, `managed_config_put_rejects_locked_child` applies an unrelated sibling
  first, then a PUT with `_unset` over the parent. Require success followed by 403 and preserved raw data.
  `managed_env_secret_is_never_revealed` tries put/delete/reveal and asserts 403 and absent sentinel from bodies.
  Inject a temp scope through the handler helpers. Today any accepted request can update those user keys.
- **Accept** — `cargo test -p hermes-daemon --offline managed_` passes.
- **If** — Keep the existing API router and error type. No endpoint needs admin values or filesystem contents.

### F — Named refusal inventory

A, B and C in the dispatch column name `crates/hermes-cli/src/cli_tails_a.rs`, `cli_tails_b.rs` and `cli_tails_c.rs`.

| Rust dispatch | Accepted spelling that currently refuses or degrades |
| --- | --- |
| `cli_tails_a.rs::run_fallback` | `add` and `remove` without selections, `clear` without `--yes`, `check --live` |
| `cli_tails_a.rs::run_send` | Named `#channel` destinations and WhatsApp `--mention`; provider roster is restricted |
| `cli_tails_a.rs::run_worktree` | `restore`, `prune --branches-only`; regular prune omits branch and archive work |
| `cli_tails_a.rs::run_bare_migrate` | Bare import, `xai`, `relay`, all named importer routes |
| `cli_tails_a.rs::run_lsp` | `install`, `install-all`, `restart`; discovery sees configured entries only |
| `cli_tails_b.rs::run_clipboard_in` | Windows image read and text read/write; Unix/macOS paths work |
| `cli_tails_b.rs::run_journey_at_home` | `delete`, `edit`; `show --play` falls back to static |
| `cli_tails_c.rs::run_moa_at_home` | `configure [NAME]` |
| `cli_tails_c.rs::run_portal_at_home` | Bare, `login`, `open`, `tools` |
| `cli_tails_c.rs::run_proxy_at_home` | `start` |
| `cli_tails_c.rs::run_vault` | Bare/list, `add`, `rm`, `sources`, `key`, `key migrate` |
| `cli_tails_c.rs::run_secrets` | `bitwarden setup/status/token/sync/disable/install` |
| Same | `onepassword setup/status/token/set/remove/sync/disable` |
| `cli_tails_c.rs::run_egress` | `install/setup/start/stop/restart/reload/status/disable/config` |
| `cli_tails_c.rs::run_browser` | `close-profile`, `export-signins` |
| `cli_tails_c.rs::run_connectors` | Bare/list, `accounts/connect/rename/disconnect` |
| `C::run_computer_use` | `install/status/doctor`, `permissions status/grant`, `screen status/start/stop/install` |
| `cli_tails_c.rs::run_pets` | `list/install/select/show/off/scale/remove/doctor` |
| `cli_tails_c.rs::run_plugins` | Bare toggle, `install/search/browse/validate/update/auto-update/adopt/trust-update-url` |
| Same | `check-updates/remove/list/enable/disable/capabilities/idle-tasks/doctor/show/config` |
| Same | `pack install/export/show`; bare `pack` remains a usage error upstream |

Preserve upstream usage-only branches, permission refusals, and cancel outcomes. Bare browser, computer-use
and its nested groups, secrets groups, egress and pets print help when the parser has no action. Check the
profile or system gates in each concrete verb. The Console restrictions are intentional shell restrictions.
`monitoring` reports the absent OTLP exporter. It has no separately refused verb in `run_monitoring_at_home`.
The prompt-size platform fallback and journey graph quality are partial output, with journey animation addressed in G.

### F1 — Interactive fallback chain changes (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `fallback_add`, `fallback_remove`,
  `fallback_clear`. Existing `crates/hermes-cli/src/tui.rs`, extract a read-only picker seam from
  `setup_model_listing_at` and use its existing `format_context_length`.
- **Read first** — Rust `read_fallback_chain`, `try_update_profile_config`, `normalize_model_for_provider`.
  Python `fallback_cmd.py::cmd_fallback_add`, `cmd_fallback_remove`, `cmd_fallback_clear`.
- **Interface** — `fn choose_numbered<R: BufRead, W: Write>(input: &mut R, out: &mut W, title: &str,`
  `labels: &[String]) -> std::io::Result<Option<usize>>` in `cli_tails_a.rs`; one-based display, zero-based return.
  Blank, Cancel, EOF or zero is a cancellation. Expose it as `pub(crate)` for F8.
- **Do**
  1. With no add selector and a TTY, show providers backed by the existing configured listing, then B3's
     chat-model rows. Build the selected fallback through the existing explicit-argument branch. Keep
     primary model and auth profile unchanged through the picker; Python restores them after selection.
  2. Bare remove prints `Select a fallback to remove:` and a cancel row. Read the chain under the existing
     lock only for short disk operations. Before mutation, match the selected entry identity against the fresh
     chain under the lock. A changed or vanished target yields `Cancelled — no change.`
  3. For clear without `--yes`, show `Current fallback chain` and ask `Clear all entries? [y/N]: `.
     Accept only `y` or `yes` ignoring case. EOF and decline are clean cancels; unattended runs require `--yes`.
- **Tests first** — `fallback_picker_cancel_and_commit` feeds blank, a valid row and a stale selection to injected
  reader paths; assert cancellation preserves bytes and a successful add preserves `model` and `auth.json`.
  `fallback_clear_prompt_accepts_only_yes` uses the same fixture. Baseline refuses every interactive form.
- **Accept** — `cargo test -p hermes-cli --offline fallback_picker` and
  `cargo test -p hermes-cli --offline fallback_clear` pass.
- **If** — A custom provider needs explicit endpoint flags. Keep that argv path and avoid writing primary credentials.

### F2 — Probe the actual fallback route (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `fallback_check`, `run_tails_a_verb`.
  Existing `crates/hermes-cli/src/main.rs`, expose the existing `doctor_scrub_live_error` helper to the module.
- **Read first** — Rust `doctor_live`, `fallback_check` static JSON shape, `hermes-agent::turn_factory::make_transport`.
  Python `fallback_check.py::check_entry_live`, `answered_by_requested_model`, `_judge_answer`, `cmd_fallback_check`.
- **Interface** — `async fn fallback_check_live(home: &Path, secrets: &ProfileSecrets, as_json: bool) -> ExitCode`.
  Keep the existing static JSON fields. Include each result's live status and reason using upstream's result labels.
- **Do**
  1. Reuse the static chain checks. For each statically valid row, construct its selected route from its own
     provider, API mode, base URL and profile credentials. Bypass automatic fallback; a working primary gives
     no evidence about a failing fallback. Send `Reply with exactly: OK` with 512 max tokens and a 30-second timeout.
  2. Compare the observed response model using the provider-specific alias rules; a transport responding
     with a different model must not pass. Scrub credential-shaped data before logging. Keep HTTP retries
     disabled for this diagnostic and never echo an upstream body. Continue even if one row fails.
  3. Output the existing text/JSON static report with live verdicts. Return nonzero if any checked route fails.
     Do not initiate a probe during ordinary fallback list/check.
- **Tests first** — `fallback_live_checks_each_endpoint` uses two loopback servers with one correct model and
  one wrong model. Assert two requests, one failed row, nonzero and no credential sentinel. Baseline exits
  before contacting either server.
- **Accept** — `cargo test -p hermes-cli --offline fallback_live_checks_each_endpoint` passes.
- **If** — A provider has no Rust transport or the transport cannot report the actual model, show an honest
  unsupported/unverified status. Never label an unverified row as a working route.

### F3 — Retired xAI model migration (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `run_bare_migrate` and its tests.
- **Read first** — Rust `run_config_migrate`, `read_config` and `try_update_profile_config`.
  Python `subcommands/migrate.py::build_migrate_parser`, `migrate.py::cmd_migrate_xai`,
  `xai_retirement.py::find_retired_xai_refs`, `_RETIRED_MODELS` and `apply_migration`.
- **Interface** — `fn migrate_xai(home: &Path, apply: bool, backup: bool) -> ExitCode`. CLI defaults to dry run.
  `--apply` writes, `--no-backup` opts out of the timestamped private backup.
- **Do**
  1. Pass home from `run_tails_a_verb`. Scan `principal.model`, every `auxiliary.<slot>.model`,
     `delegation.model`, `tts.xai.model`, and `plugins.image_gen.xai.model`. Also scan the Rust primary
     `model.default` or string `model`, because Rust reads those slots.
  2. Trim, lowercase, strip xai/ or x-ai/ for matching. Map grok-4-0709, grok-4-fast-reasoning,
     grok-4-fast-non-reasoning, grok-4-1-fast-reasoning, grok-4-1-fast-non-reasoning, grok-code-fast-1,
     and grok-3 to grok-4.3. Set sibling `reasoning_effort: none` for the two non-reasoning variants.
     Map grok-imagine-image-pro to grok-imagine-image-quality. Preserve unrelated fields.
  3. Report exact path, old and replacement as `{path}: {old:?} → use {replacement:?}`. For apply, rescan
     under the write lock; create a private, unique backup under `backups/config` before publishing. Use E3
     managed rejection. Print no match as success. Rust YAML emission preserves values and cannot round-trip comments.
- **Tests first** — `migrate_xai_preview_apply_roundtrip` uses old primary, one auxiliary non-reasoning and
  one unmatched model. Dry run keeps exact bytes; apply changes two, adds none effort and preserves backup.
  Replace the old xAI refusal assertion in the migrate tests.
- **Accept** — `cargo test -p hermes-cli --offline migrate_xai_preview_apply_roundtrip` passes.
- **If** — A bare Rust model string needing a sibling effort key must become a model map; store the primary
  reasoning flag under `agent.reasoning_effort`, the Rust primary reader.

### F4 — Restore archived worktrees (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `run_worktree`, `parse_worktree_flags`.
  New `crates/hermes-cli/src/worktree_archive.rs`, existing `crates/hermes-cli/src/main.rs` for module declaration.
- **Read first** — Rust `git_toplevel`, `git_run`, `git_worktree_list`, `worktree_create`.
  Python `worktree_cmd.py::_restore`, `worktree_archive.py::list_archives`, `_parse_meta`,
  `_add_args`, `restore_archive` and `_write_raw`.
- **Interface** — `pub(crate) fn restore_archive(repo: &Path, name: &str, dest: Option<&Path>)`
  `-> Result<RestoredWorktree, String>`. Result records ref, target, head, original branch, detached flag,
  and omitted paths/sizes. CLI `worktree restore <name> [--path DIR]`.
- **Do**
  1. Read `refs/hermes/archive/<name>`, with commit subject `hermes worktree archive: <name>` and JSON body.
     Require metadata version 1 and names `name,path,repo_root,branch,head,index_commit,created,reason,skipped_untracked`.
     Require one exact matching ref, validate object IDs, and fail on unknown, malformed, or ambiguous records.
  2. Use the stored branch only if its tip still matches the stored head and it is free. Otherwise use
     detached mode. Refuse existing destinations and apply the original staged index and working tree
     separately. Use raw blob transfer for regular files as upstream does. Reject unsafe paths and checked-out
     symlinks that would move writes outside the destination. Keep the archive ref.
  3. Print `✓ Restored {ref} → {path}`, then `Branch: {branch}` or the upstream detached note. Report each
     omitted oversized path. On partial failure, name what was restored and keep the archive and worktree available.
- **Tests first** — In the new module `restore_archive_replays_index_and_content` uses a temp git repo with
  staged and unstaged edits to the same file and a Python-compatible archive fixture. Assert different index
  and working bytes. `restore_archive_refuses_existing_destination` asserts a sentinel is untouched.
  The old CLI refuses any restore. No force remove is needed in either fixture.
- **Accept** — `cargo test -p hermes-cli --offline restore_archive` passes.
- **If** — A branch tip change races a checkout, Git's worktree add must refuse. Report that error and retain the ref.

### F5a — Publish a recoverable worktree snapshot (M, STRONG)

- **Files** — Existing F4 `crates/hermes-cli/src/worktree_archive.rs`, add snapshot and preflight.
- **Read first** — Rust F4 archive decoder and `restore_archive`. Python
  `worktree_archive.py::archive_preflight`, `snapshot_worktree`, `_rehash_raw`, `_create_ref`.
- **Interface** — `pub(crate) fn snapshot_worktree(repo: &Path, tree: &Path, reason: &str)`
  `-> Result<ArchiveRecord, String>`. Use version 1 archive format from F4.
- **Do**
  1. Record HEAD, branch, staged digest and untracked paths before changes. Refuse unmerged index, gitlinks
     or embedded repositories. Use 50 MiB per untracked file. Above the cap report skipped metadata and retain
     the original tree. Never stage into the live index.
  2. Build separate staged and working trees with an owned temporary index. For the latter, use raw file bytes
     under `core.autocrlf=false`, `core.safecrlf=false`, `core.eol=lf` and neutral attributes as upstream does.
     Build the metadata commit with original HEAD and staged commit parents. Compare state before publishing.
  3. Create a fresh `refs/hermes/archive/<name>` ref with compare-and-set semantics and validate re-read.
     On collision generate an unused suffix per `_create_ref`. If any entry is unverified, return failure
     without adding a ref or removing the tree.
- **Tests first** — `worktree_snapshot_roundtrip_raw_and_index` uses a CRLF file with logical filter metadata,
  stages one edit and writes another. Snapshot and F4 restore must preserve both. `worktree_snapshot_unmerged_index`
  verifies refusal leaves all work. Rust currently lacks writable archive refs.
- **Accept** — `cargo test -p hermes-cli --offline worktree_snapshot` passes.
- **If** — A changing worktree means stop and preserve it. F5 will revalidate again before reclaim.

### F5 — Reclaim eligible branches and sweep owned worktrees (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `worktree_prune`, `worktree_remove`, `WorktreeInfo`.
- **Read first** — Rust `git_worktree_list`, F5a snapshot API. Python `worktree_cmd.py::_prune`, `_sweep`,
  `worktree_gc.py::reclaim_branches`, and `worktree_sweep.py` decision functions.
- **Interface** — Preserve CLI `prune [--dry-run|--json|--branches-only|--trees-only|--older-than DAYS]`.
  JSON includes `repo`, `dry_run`, `actions`, `preserved`, `sweep`.
- **Do**
  1. Audit active, Kanban-owned, dirty, missing and merged entries. Reclaim only branches verifiably
     merged and not checked out. Use the non-forced git branch deletion path.
  2. Invoke F5a before considering archive sweep. If snapshot omits data or a reread finds a change, keep the
     tree and name why. Keep non-forced worktree removal only. Dry run performs no ref or worktree writes.
  3. Connect tree sweep and branch pass to the appropriate flags. Emit
     `Nothing to reclaim — all trees/branches carry real work or are in use.` if eligible sets are empty.
- **Tests first** — `worktree_prune_branches_only_safe_merge` creates merged, unmerged and checked-out branches.
  Dry run preserves all. Live fixture reclaims only merged/free. `worktree_sweep_keeps_uncaptured_tree`
  asserts a snapshot preflight failure retains the worktree and branch. Baseline rejects branches-only.
- **Accept** — `cargo test -p hermes-cli --offline worktree_prune` and
  `cargo test -p hermes-cli --offline worktree_sweep` pass.
- **If** — A dirty tree can remain after successfully archiving, since Rust keeps non-forced removal.
  Show the backup ref and preserved result. Destructive cleanup of such work stays an explicit operator action.

### F6 — Windows and WSL clipboard (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_b.rs`, `ClipboardEnv`,
  `clipboard_extract_image_bytes`, `clipboard_image_core`, `clipboard_read_text`, `clipboard_write_text`.
- **Read first** — Rust `clip_run_tool`, `clipboard_image_mime`, `clipboard_image_read_write_over_fake_tools`.
  Python `clipboard.py::_windows_save`, `_wsl_save`, `_ps_clipboard`,
  `clipboard_cmd.py::extract_clipboard_image`.
- **Interface** — Existing JSON and exit codes. Success image `{"ok":true,"path":"…","mime":"image/png","bytes":N}`.
  Failure returns `reason` of `no_tool`, `no_image` or `write_failed` with the existing corresponding exit code.
- **Do**
  1. Resolve Windows PowerShell through the existing injected tool lookup. For WSL try `powershell.exe` ahead
     of Wayland then X11. Read the image with the upstream Windows Forms clipboard PNG conversion and 15-second
     limit. Use fixed script text, argument-vector launch and base64 bytes on stdout. Never interpolate a path
     or clipboard content into code. Validate PNG bytes before the existing private staged write.
  2. Add Windows text get and set. Pass write data on stdin, read bytes as UTF-8, keep embedded newlines,
     bound the process like other clipboard calls and distinguish absence from backend failure.
     Platform feature tests inject the fake tool with no real OS clipboard dependency.
- **Tests first** — `clipboard_windows_png_and_utf8_text` returns PNG bytes from a fake PowerShell,
  reads multibyte text, and captures text stdin when writing. `clipboard_windows_no_image_preserves_target`
  verifies a failed extraction leaves an existing sentinel. Windows currently reaches unsupported/no-tool.
- **Accept** — `cargo test -p hermes-cli --offline clipboard_windows` passes.
- **If** — A present PowerShell lacking the Windows Forms backend is a truthful no-image/tool diagnostic.
  On WSL continue to the Unix backends after that failure. Verify once on actual Windows and WSL at final check.

### F7 — Journey edit and delete by stable node ID (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_b.rs`, `run_journey_at_home`, `JourneyNode`,
  `journey_memory_nodes`, `journey_skill_nodes`. Existing `crates/hermes-context/src/memory.rs`,
  a new exact-entry edit API on `MemoryStore`.
- **Read first** — Rust `MemoryStore::remove`, `persist_entries`, `hermes_skills::manage::apply_manage_op`,
  `journey_memory_fingerprint`, and `tui.rs::run_editor_compose`.
  Python `journey.py::_cmd_delete`, `_cmd_edit`, `_open_in_editor`,
  `agent/learning_mutations.py::_locate_memory`, `_mutate_memory`, `_edit_skill`, `_delete_skill`.
- **Interface** — `pub fn replace_exact(&mut self, before: &str, replacement: Option<&str>)`
  `-> Result<(), MemoryError>`. CLI keeps `journey delete <id> [--yes]` and `journey edit <id>`.
- **Do**
  1. Resolve the existing journey node ID against current profile nodes. For memory, resolve unique
     fingerprint after a stale index shift, and refuse an ambiguous or absent fingerprint. Re-read the owner
     file before mutation, and validate the exact old value under the same store transaction. Refuse
     oversize replacements without memory eviction. Reuse the store's atomic file publication and caps.
  2. For skills resolve using the existing profile skill roots and apply the skill manager's edit/delete
     operations. Refuse out-of-profile/bundled changes if ownership checks fail. Editor uses a private
     temp file, suffix `.md` for skills and `.txt` otherwise. Unchanged/cancelled editor prints `  no changes`.
  3. Delete without `--yes` asks `  Delete {label:?}? [y/N] `. EOF/decline prints `  aborted` and exits 1.
     Use existing outcome messages after mutation, with no content or paths leaked on error.
- **Tests first** — Replace the refusal in `journey_payload_and_list_over_skills_and_memories` with
  `journey_delete_stable_id_after_reorder`. Include a second entry containing the first as a substring.
  Only the exact node is deleted. Add `journey_edit_no_change_and_conflict` with an injected editor;
  edits only apply for the same old exact content. Baseline refuses both verbs.
- **Accept** — `cargo test -p hermes-cli --offline journey_` and
  `cargo test -p hermes-context --offline replace_exact` pass.
- **If** — A concurrent writer not sharing the file lock can break the compare. Land a common lock across
  all memory writers in the context crate before enabling CLI edits.

### F8 — MoA preset picker (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_moa_at_home`, `MoaSlot`, `MoaPreset`.
- **Read first** — Rust `moa_normalize_preset`, `moa_delete_preset`, F1's numbered picker, B3's shared listing.
  Python `moa_cmd.py::_cmd_configure`, `_pick_slot`, `_provider_mismatch_notice`.
- **Interface** — `hermes moa configure [NAME]`. `moa.presets.<name>.reference_models[]` stores
  `provider`, `model`, optional `reasoning_effort`, `enabled`; `aggregator` stores the slot fields.
- **Do**
  1. Use explicit name, then saved default, then the existing MoA default. Seed from the named preset or
     current default. Start with `Configure MoA preset: {name}` and require one reference. Keep an existing
     slot's enabled flag and offer `Add another` or `Done` after each reference.
  2. Choose the aggregator with the same catalog, excludes the virtual `moa` provider, and show the upstream
     warning that the aggregator runs every tool-loop step. Collect choices before acquiring the config lock.
     Abort on cancel/EOF with no file change. Preserve name, untouched preset keys, and current default.
  3. Publish the preset with `try_update_profile_config` and print `Saved MoA preset: {name}`.
     Use the existing slot validation and effort vocabulary. Preserve unchanged unrelated routes.
- **Tests first** — `moa_configure_preserves_default_and_enabled` uses an injected selection of two references
  and one aggregator, then verifies all three and the previous enabled flag. A second test
  `moa_configure_cancel_keeps_document` stops at the aggregator. Today configure is an exit-1 refusal.
- **Accept** — `cargo test -p hermes-cli --offline moa_configure` passes.
- **If** — A provider has no discoverable list, read an explicit model identifier through the same validation.

### F9 — Portal browser opening (S)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_portal_at_home`, Portal tests.
- **Read first** — Rust `portal_info_lines` and `PortalCommand::Open`.
  Python `portal_cli.py::_cmd_open` and `SUBSCRIPTION_URL`.
- **Interface** — `fn portal_open(launch: impl FnOnce(&str) -> bool) -> ExitCode`.
  `hermes portal open` opens `https://portal.nousresearch.com/manage-subscription`.
- **Do**
  1. Print `Opening {url}`. Launch the system URL handler with the fixed URL as a single argument, using
     e.g. `open` on macOS and `xdg-open` on Linux; on Windows use an argv launch that avoids shell expansion.
  2. Return 0 on confirmed launch. On failure print `Could not launch a browser. Visit the URL above manually.`
     and return 1. Do not read or append account data to the URL.
- **Tests first** — `portal_open_uses_fixed_subscription_url` injects success and failure launchers and
  checks the only URL and both exit statuses. Baseline always refuses.
- **Accept** — `cargo test -p hermes-cli --offline portal_open` passes.
- **If** — A missing desktop handler is a launch failure. The printed URL remains usable.

### F10 — LSP install and restart semantics (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `run_lsp`, `lsp_resolve`, `lsp_list`.
  New `crates/hermes-lsp/src/install_catalog.rs`, existing `crates/hermes-lsp/src/lib.rs`.
- **Read first** — Rust `hermes_lsp::backend::CommandSpec`, `BackendManager::shutdown`, `lsp_servers`.
  Python `agent/lsp/cli.py::_cmd_install`, `_cmd_install_all`, `_cmd_restart`; `agent/lsp/install.py::INSTALL_RECIPES`,
  `try_install`; `agent/lsp/servers.py::SERVERS`.
- **Interface** — `pub fn install_recipe(id: &str) -> Option<&'static InstallRecipe>`. Type carries ID, strategy,
  package and expected binary; install into `<profile>/lsp/bin`. Parse `install <id>` and
  `install-all [--include-manual]`. `restart` uses only the process's own tracked clients.
- **Do**
  1. Translate the immutable built-in registry and its npm/pip/go/manual recipes. Resolve by registry ID
     only; caller data selects from the table. Use a bounded argv process, pinned artifacts where recorded,
     and verify the resolved executable after installation before claiming success.
  2. Implement the installed skip, exact manual-install/failure messages in `_cmd_install`, and package
     progress in `_cmd_install_all`. Aggregate partial failures to exit 1. Include managed local binaries
     in `which/list/status` without changing config command overrides.
  3. Rust diagnostics are per edit. For `restart` close any owned in-process clients and return success with
     `LSP service shut down. Next edit will respawn clients.` If no long-lived service exists, say
     `No persistent LSP clients. Next edit starts a new client.` No kill-by-name or foreign daemon signal.
- **Tests first** — `lsp_install_skips_existing_and_reports_manual` injects temp bin and manual recipe.
  `lsp_install_all_reports_partial_failure` uses fake npm/go/pip and one failed exit. Replace old install/restart
  refusal assertions. Baseline cannot use any recipe.
- **Accept** — `cargo test -p hermes-cli --offline lsp_` and
  `cargo test -p hermes-lsp --offline install_catalog` pass.
- **If** — Installation metadata and executor exceed the size limit together. Stage the registry and its fixtures
  as its own task before enabling any install branch.

### F11 — Portal onboarding (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_portal`, `run_portal_at_home`.
  Existing `crates/hermes-cli/src/main.rs`, portal dispatch. Existing `crates/hermes-cli/src/tui.rs`,
  `run_device_login` and `nous_login_settle_line` for shared polling.
- **Read first** — Rust `dashboard_api_oauth::start_device_login`, `poll_device_login`,
  `cancel_device_login`. Python `portal_cli.py::_cmd_login`, `setup.py::_run_portal_one_shot`.
- **Interface** — Bare `hermes portal` and `hermes portal login` are the same interactive preflight.
- **Do**
  1. Use the existing Nous device login and selection flow, with the supplied active home. Show its verification
     URL and code. On EOF, interrupt, expiry or refusal cancel the owning device session and report
     `Portal setup cancelled.` for a user cancel. A saved token alone is not proof of setup completion.
  2. On approved login, offer the same provider/model setup through the profile's own route picker.
     Use locked config writes. Do not alter another profile, expose access tokens, or claim tool activation
     before F12 can report actual entitlement and route.
- **Tests first** — `portal_login_cancel_cancels_device_session` and `portal_login_commits_selected_route` use
  injected fake device states and picker events; assert zero config mutation on cancel and exact profile
  selection on success. Both currently stop before any interaction.
- **Accept** — `cargo test -p hermes-cli --offline portal_login` passes.
- **If** — The upstream CLI delegates profile setup to a wizard. Keep the existing Rust wizard as the owner of
  model selection and the OAuth module as the owner of durable token writes.

### F12a — Report Portal Tool Gateway routing (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_portal_at_home`, `portal_info_lines`.
  New `crates/hermes-cli/src/portal_accounts.rs`, existing `crates/hermes-cli/src/main.rs` declaration.
- **Read first** — Rust `portal_info_lines`, `write_nous_auth` fixture,
  `dashboard_api_oauth::list_providers`. Python `portal_cli.py::_cmd_tools`, `_CATALOG`, `_feature_state`,
  `nous_subscription.py::get_nous_subscription_features` and `managed_image_partner`.
- **Interface** — `fn portal_tool_lines(home: &Path, status: &PortalToolState) -> Result<Vec<String>, String>`.
  Each status row includes tool availability, routing, partner and entitlement proof.
- **Do**
  1. Read the same profile's provider settings and Portal account response. Use the trusted Portal API base,
     HTTPS-only, with credentials scoped to that origin and no cross-origin redirects. Keep the resolver fakeable.
  2. Print `Tool Gateway catalog` and subscription/docs URL. Preserve labels and partners from `_CATALOG`,
     including the configured image partner. Differentiate direct, via Nous, disabled and unknown in the same
     order as `_feature_state`. On resolution failure print `Could not resolve Tool Gateway state.` and exit 1.
- **Tests first** — `portal_tools_signed_out_and_routing` injects direct, unavailable and via-Nous states.
  Assert rendered labels, sign-out warning and no account credential sentinel. Current branch always refuses.
- **Accept** — `cargo test -p hermes-cli --offline portal_tools` passes.
- **If** — When a provider feature has no Rust consumer, distinguish account entitlement from native routing.
  Do not infer that an unsupported Rust tool is working from a subscription flag.

### F12 — List and manage Portal connector accounts (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_connectors`.
  Existing F12a `crates/hermes-cli/src/portal_accounts.rs` for the account client.
- **Read first** — Rust `portal_info_lines` and F12a trusted Portal resolution. Python `connectors_cmd.py::_list`,
  `_accounts`, `_connect`, `_wait_for_link`, `_rename`, `_disconnect`,
  `tools/connectors/portal/client.py::PortalConnectorClient`.
- **Interface** — `GET /api/v1/connectors/catalog` and public variant `/catalog/public`;
  `GET /api/v1/connectors/accounts`, `PATCH /api/v1/connectors/accounts/{id}` with `{"alias":"…"}`, and
  `DELETE /api/v1/connectors/accounts/{id}`. Percent-encode ID as one segment.
  Account rows contain `connector, connectionId, alias, label, status, disabled`.
- **Do**
  1. Default connectors to list. Follow `managed_client(creates_guest=True)` routing for discovery and
     authenticated Portal inventory for account changes. Sort by connector/name. Hide retired accounts
     unless `--all`. Show `No connectors are available.` when discovery is empty.
  2. Start a browser account link from upstream's managed client, polling at two seconds until connected,
     skipped, failed, expired or not_connected. Propagate cancellation. Aliases accept 1–32 lowercase
     letters, digits or hyphens and start with a letter or digit. Never log OAuth tokens or URLs with query data.
  3. Resolve an exact alias first, else an unnamed account with exact label. Ambiguity and absence preserve
     accounts and print the available-names hint. Rename/disconnect the selected opaque ID only.
- **Tests first** — `connectors_alias_conflict_and_cancel` uses a loopback endpoint. Assert correct scope,
  no DELETE on ambiguity and no final mutation after canceled link. `connectors_retired_rows_respect_all`
  checks sorted inventory. Before change every verb refuses.
- **Accept** — `cargo test -p hermes-cli --offline connectors_` passes.
- **If** — Real link completion requires a Nous account. Keep the ownership check on browser launch and final
  returned connection ID.

### F13 — OAuth proxy listener and request guard (M, STRONG)

- **Files** — New `crates/hermes-daemon/src/subscription_proxy.rs`, existing `crates/hermes-daemon/src/lib.rs`.
- **Read first** — Rust `dashboard_api_oauth::list_providers`, daemon HTTP router limits.
  Python `proxy/server.py::_local_request_error`, `_filter_headers`, `create_app`, `run_server`,
  `proxy/adapters/nous_portal.py` and `proxy/adapters/xai.py` allowlists.
- **Interfaces**

  ```rust
  pub struct ProxyCredential { /* URL and secret held privately, no Debug */ }
  #[async_trait::async_trait]
  pub trait SubscriptionProxyPort: Send + Sync {
      fn allowed_paths(&self) -> &[&str];
      async fn credential(&self, retry_status: Option<u16>) -> Result<ProxyCredential, String>;
      fn display_name(&self) -> &str;
      fn authenticated(&self) -> bool;
  }
  pub fn subscription_proxy_router(port: std::sync::Arc<dyn SubscriptionProxyPort>) -> axum::Router;
  ```

  Loopback bind default `127.0.0.1:8645`. `GET /health` returns
  `{"status":"ok","upstream":"…","authenticated":true}`. `/v1/{tail}` accepts only adapter allowlist routes.
  Error JSON `{"error":{"message":"…","type":"…","code":"…"}}`. Limit 10,000,000 request bytes.
- **Do**
  1. Build the router with Host/Origin/Sec-Fetch-Site denial before auth lookup and body buffering. Apply the
     verified local guard and port semantics from Python. Accept only loopback binds in Rust. Return 403
     for browser/foreign Host requests; unknown relative paths return 404 `path_not_allowed`.
  2. Strip local authorization and hop-by-hop headers. Select the upstream URL from adapter route data only.
     Forward body and stream status, headers and chunks back. Ignore forwarded/absolute user targets and
     disable redirects. Retry no more than once on 401/429 before sending client headers, only when the adapter
     supplies a new credential. Keep auth errors bounded and value-free.
- **Tests first** — In the new module `subscription_proxy_rejects_cross_origin_before_credentials` uses a
  counting fake port and requires zero credential calls for foreign Origin and Host.
  `subscription_proxy_stream_and_one_retry` uses loopback with a fake streaming response and a 429, asserts
  one retry, no client bearer forwarded, and transparent SSE bytes. No Rust listener backs this feature today.
- **Accept** — `cargo test -p hermes-daemon --offline subscription_proxy` passes.
- **If** — Split forwarding from router guards if needed. Keep the router unregistered until the next task owns
  production credential and bind integration.

### F14 — Wire the proxy CLI to credential adapters (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_proxy`, `run_proxy_at_home`,
  existing `crates/hermes-cli/src/main.rs` dispatch, existing F13 `crates/hermes-daemon/src/subscription_proxy.rs`.
- **Read first** — Rust `proxy_status_lines`, OAuth save/poll functions in `dashboard_api_oauth.rs`.
  Python `proxy/cli.py::cmd_proxy_start`, `proxy/adapters/nous_portal.py::NousPortalAdapter`,
  `proxy/adapters/xai.py`'s credential adapter.
- **Interface** — Existing `proxy start --provider nous|xai --host HOST --port PORT`; default provider Nous.
- **Do**
  1. Check authentication against the active profile only. Return 2 for unsupported providers, non-loopback
     bind and absent credentials, 1 on bind error. Use the F13 router and graceful Ctrl+C shutdown.
     Nous forwards /chat/completions, /completions, /embeddings and /models. xAI also forwards /responses.
  2. Resolve Nous's inference credential and xAI's available pool from the same runtime adapter used for
     real requests. Never substitute a login-only access token for the inference credential. Map retry to
     one refresh/rotation through the auth owner. Show only provider, listening URL and lifecycle status.
- **Tests first** — `proxy_start_bad_bind_and_missing_auth` checks exit 2 without opening a listener.
  `proxy_start_port_override` uses an injected fake adapter and an ephemeral bound listener, queries health,
  then cancels. Before change `Start` unconditionally refuses.
- **Accept** — `cargo test -p hermes-cli --offline proxy_start` passes.
- **If** — Existing OAuth stores do not prove Nous/xAI inference refresh works. Keep the affected provider
  gated until a provider-runtime task supplies the credential and refresh contract. The verified contract
  is the adapter, plus the upstream authentication hint, not the existence of a stored token.

### F15 — Migrate Relay exporter settings (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `run_bare_migrate`.
  New `crates/hermes-cli/src/relay_plugin_migrate.rs` and existing `crates/hermes-cli/src/main.rs` declaration.
- **Read first** — Rust `effective_profile_paths`, `ConfigWriteLock::publish_aux_pair_with_modes`.
  Python `relay_plugin_migrate.py::relay_plugin_payload_from_legacy_env`, `validate_relay_plugin_payload`,
  `migrate_profile_relay_env`, `migrate_all_profile_relay_envs`.
- **Interface** — `migrate relay [--all-profiles] [--no-validate]` emits `relay-plugins.toml` beside
  `.env`, sets `HERMES_NEMO_RELAY_PLUGINS_TOML` to that file and comments the exact retired names.
- **Do**
  1. Match the exact legacy ATIF/ATOF keys from the Python file. Enable ATIF/ATOF only for truthy
     upstream flags. Defaults: `Hermes Agent`, `unknown`, `hermes-atif-{session_id}.json`,
     `hermes-atof.jsonl`, and append. Emit version 1, the observability component and
     `opentelemetry.enabled=false` so migration cannot introduce telemetry export.
  2. No-op for missing env, existing selector, or not-enabled legacy settings. Validate before publication.
     Keep a generated-but-unselected TOML recoverable on interruption. Refuse a conflicting pre-existing TOML;
     retry may reuse byte-identical output. Publish the selector under the profile lock only when TOML exists.
     Preserve unrelated env bytes and permissions. Honor E1 locks on managed keys.
  3. For all profiles use existing ownership-filtered enumeration. Summarize skips and failures per profile.
- **Tests first** — `relay_migrate_legacy_defaults_and_retry` checks produced version, sink defaults, telemetry
  disabled and exact env retirement; `relay_migrate_validator_failure_is_byte_preserving` injects refusal.
  Baseline treats relay as an agent-import refusal.
- **Accept** — `cargo test -p hermes-cli --offline relay_migrate` passes.
- **If** — The repo lacks the exact Relay validation contract. Keep the validation path unavailable until the native
  Relay owner provides it, and require explicit `--no-validate` for a fixture with independently checked TOML.

### F16 — Named send targets (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `resolve_send_plan`, `send_list`, `run_send`.
- **Read first** — Rust `parse_send_target`, `send_platform`, `send_dry_run_resolves_home_channel_without_sending`,
  `backup_zip.rs`'s channel-directory filename. Python `hermes_cli/send_cmd.py`'s command dispatch and
  `gateway/channel_directory.py` named lookup and listing.
- **Interface** — Same `hermes send --to PLATFORM[:chat[:thread]]` grammar. `#name` resolves within platform
  and active profile. `--list` and `--dry-run` consume the same directory.
- **Do**
  1. Decode the profile's directory document using the upstream shape. Retain direct numeric IDs and home
     fallback. Match the upstream normalized names. Multiple rows with different IDs are ambiguous and fail
     without transport activity. A missing cache or unknown name still returns a use-numeric-ID hint.
  2. Preserve resolved topic/thread selection. Print named list entries and use the ID internally for
     actual send. Reject any directory entry for a disabled or unsupported adapter. Use existing token scopes.
- **Tests first** — `send_dry_run_named_channel_and_ambiguity` seeds a cache with a valid Telegram name and
  two Discord rows colliding; expect exact numeric target and unchanged HTTP counter for the collision.
  Before change any `#name` target fails.
- **Accept** — `cargo test -p hermes-cli --offline send_dry_run_named_channel_and_ambiguity` passes.
- **If** — WhatsApp mentions must use the production WhatsApp adapter with its real mention payload, error
  and receipts. Do not route them to Discord or Telegram. The missing adapter is tracked below.

### F17 — Plugin pack read-only preview (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_plugins`, `PluginPackCommand`;
  new `crates/hermes-cli/src/plugin_pack.rs`, existing `crates/hermes-cli/src/main.rs` declaration.
- **Read first** — Rust `git_run` in `cli_tails_a.rs`, `tui::read_profile_config`.
  Python `plugin_packs.py::parse_pack`, `_parse_pack_entry`, `validate_config_seed`, `load_pack`,
  `render_pack_review` and exact size limits/constants near the top of that file.
- **Interface** — `fn parse_pack(text: &str) -> Result<PluginPack, String>`; fields mirror Python's
  `PluginPack` and `PackPluginEntry`. CLI `plugins pack show <path|https-url>`.
- **Do**
  1. Require a YAML mapping, a nonblank `name` at root or under `pack`, and a nonempty `plugins` list.
     Each entry has exactly one of `name` or `repo`, an exact 40-hex ref, and optional confined `subdir`.
     Accept optional opaque metadata version, a mapping `config`, and list `skills`. Reject secret-shaped
     fields recursively and represent errors by key path only.
     A pack is plain data. Refuse executable hooks or seed keys excluded by `validate_config_seed`.
  2. Read a local file or HTTPS source. Cap at 1 MiB and timeout after 15 seconds. Reject loopback,
     link-local and private remote targets, including redirects. Refuse grants/consent and `allow_*` seed keys.
     A preview may never
     install, enable, admit or persist a plugin.
  3. Print name, plugin origin, version/ref, requested capabilities and seed key names. Keep bare pack as usage.
- **Tests first** — `plugins_pack_show_read_only` reads a temp pack and asserts it prints the plugin ID with no
  profile write. `plugins_pack_show_rejects_secret_seed` nests a token-shaped key and asserts refusal without
  echoing its sentinel. Current pack show is an unconditional refusal.
- **Accept** — `cargo test -p hermes-cli --offline plugins_pack_show` passes.
- **If** — Resolve catalog IDs only after the registry port below. A preview can identify a catalog entry by
  declared ID and report that resolution is unavailable; it must not claim provenance.

### F18 — Pet settings and local selection (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_pets`, `PetsCommand`;
  new `crates/hermes-cli/src/pets.rs` and existing `crates/hermes-cli/src/main.rs` declaration.
- **Read first** — Rust `moa_delete_preset`, `try_update_profile_config`. Python
  `pets.py::_cmd_list`, `_cmd_select`, `_cmd_off`, `_cmd_scale`, `set_pet_scale`, and
  `agent/pet/store.py` installed layout and validation.
- **Interface** — `display.pet.slug` (no active slug by default), `display.pet.enabled` (false until selected),
  `display.pet.scale=0.33`, clamped inclusive to `0.1..=3.0`. Keep `pets list --installed`,
  `select [slug]`, `off`, `scale`. Use `display.pet.slug=""` for upstream implicit first-installed selection.
- **Do**
  1. Load installed manifest metadata only from the confined profile pet directory and validate the slug.
     List installed pet display names; for none print `No pets installed. Try: hermes pets install boba`.
  2. On select, require an installed slug or offer the existing numbered selection. Persist slug and enabled
     together under the shared config lock. Off clears enabled only. Scale uses upstream bounds and
     finite-value handling in `set_pet_scale`. Print the upstream select/off/scale success messages.
- **Tests first** — `pets_select_off_scale_profile_only` creates one installed fixture and invalid slug.
  Verify enabled true, then false, retained slug, and exact scale bounds. Baseline refuses all four actions.
- **Accept** — `cargo test -p hermes-cli --offline pets_select_off_scale_profile_only` passes.
- **If** — Leave gallery install and rendering behind the explicit backend gate below, so settings can
  only select a locally validated pet.

### F19 — Probe computer-use driver (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_computer_use`, and
  `crates/hermes-daemon/src/dashboard_api_ext.rs`, `get_computer_use_status`.
- **Read first** — Rust `cua_driver_binary`, `cua_doctor`, `computer_use_status_probes_path_binary`.
  Python `subcommands/computer_use.py::_exit_if_plugin_backend`, `_cu_status`, `_cu_doctor`, `_cu_perms_status`.
- **Interface** — `pub fn computer_use_status_at(home: &Path) -> Result<Value, String>` in the daemon module.
  Existing dashboard HTTP routes and JSON fields stay the same. CLI keeps its existing status/doctor and JSON flags.
- **Do**
  1. Extract the existing status snapshot into the shared function, preserving configured backend and version,
     health or TCC fields. Keep the current dashboard authorization wrapper and JSON behavior. Use
     `HERMES_CUA_DRIVER_CMD` resolution from `cua_driver_binary`. Never spawn two probes for one CLI call.
  2. Print `cua-driver: not installed` and `  Run: hermes computer-use install` when no binary resolves.
     For doctor use the actual `cua-doctor` status checks. `permissions status --json` returns the snapshot.
     Non-JSON shows platform, health and macOS Accessibility and Screen Recording results.
     Exit 1 when readiness is false or unknown. A plugin backend selected by config retains its honest error.
- **Tests first** — `cua_cli_reports_existing_dashboard_probe` uses a fake driver returning ready and malformed
  reports. Assert success only for valid readiness and the same status fields as the dashboard fixture.
  The existing CLI refuses as soon as one of these verbs is parsed.
- **Accept** — `cargo test -p hermes-cli --offline cua_cli` and
  `cargo test -p hermes-daemon --offline computer_use_status_probes_path_binary` pass.
- **If** — Offload the bounded synchronous subprocess probe if it is called on the dashboard executor thread.
  Install, grant and screen lifecycle are independent.

### F20 — Install and list Petdex assets (M, STRONG)

- **Files** — Existing F18 `crates/hermes-cli/src/pets.rs`, `crates/hermes-cli/src/cli_tails_c.rs`,
  `run_pets` and `PetsCommand::Install`. Existing `crates/hermes-cli/Cargo.toml` and `Cargo.lock`.
  Add the existing workspace edge `hermes-browser = { path = "../hermes-browser" }`. No new crate version.
- **Read first** — Rust `hermes_browser::ssrf::check_url`, `image_meta::image_dimensions`,
  `ConfigWriteLock::acquire`. Python `agent/pet/manifest.py::fetch_manifest`,
  `agent/pet/store.py::install_pet`, `_safe_slug`, `_is_petdex_host`, and `pets.py::_cmd_install`.
- **Interface** — `fn parse_gallery(text: &str) -> Result<Vec<PetGalleryEntry>, String>`.
  JSON root `{"pets":[{"slug":"…","displayName":"…","kind":"…","spritesheetUrl":"…","petJsonUrl":"…"}]}`.
  `pets list [--query Q] [--limit N]`, `pets install <slug> [--force] [--select]`.
- **Do**
  1. Fetch `https://petdex.dev/api/manifest` with UA `hermes-agent-petdex`, 10-second timeout, cache 300 seconds.
     Require a pets array. Filter nonobjects, invalid slugs and blank sprite URL. List case-insensitive matches and
     honor limit 0 as unlimited. Mark installed rows. Do not fetch a gallery when using `--installed`.
  2. For install, match a manifest slug and fetch only HTTPS exact/subdomains of petdex.dev. Check each redirect
     against that rule and the browser URL guard. Use 60 seconds and cap one response at 16 MiB as a Rust bound.
     Do not download or extract zip files. Validate PNG/WebP metadata and source dimensions before publication.
  3. Write into a private stage, put the image at `spritesheet.png` or `spritesheet.webp`, write pet.json with
     `id`, `displayName`, `description` and single-component `spritesheetPath`. Keep an existing install on failed
     force replacement. Use F18 select after successful publication if `--select` or no pet is active.
- **Tests first** — `pet_gallery_list_and_install_confined` injects a two-row manifest and bounded fake payloads;
  assert correct results and installed shape. `pet_gallery_rejects_redirect_and_preserves_old` gives a foreign
  redirect then a malformed payload to force install, and compares the complete old fixture. Both verbs refuse today.
- **Accept** — `cargo test -p hermes-cli --offline pet_gallery` passes.
- **If** — Use the native dimensions decoder when it accepts the image type. Use a bounded WebP header validation
  before install if the renderer task owns pixel decode. A byte cap alone is not a decoded-memory cap.

### F21 — Show and remove installed pets (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/pets.rs`, `crates/hermes-cli/src/cli_tails_c.rs`, `run_pets`.
  Existing `crates/hermes-browser/src/image_meta.rs` for reuse of G13's pixel conversion seam.
- **Read first** — Rust `thumbnail_png`, F18 local pet selection and existing Ratatui spans.
  Python `pets.py::_cmd_show`, `_cmd_doctor`, `_cmd_remove`, and `agent/pet/constants.py`.
- **Interface** — Keep `pets show [slug]`, `pets doctor`, `pets remove <slug>`. Config
  `display.pet.render_mode=auto`, `display.pet.unicode_cols=0`, and F18's scale.
- **Do**
  1. Show uses the selected pet, or first installed if no slug. Read the existing sprite rows, sized 192×208
     per frame with six frames per state. Default state idle and loop 1100 ms. Expose a half-block RGB
     render helper that G13 can reuse. Report tty/disabled or unsupported graphics modes honestly.
     Doctor checks the actual installed sprite and renderer readiness. The native first renderer uses Unicode.
     Kitty, iTerm2 and sixel are separate renderers in upstream.
  2. Remove only the confined installed slug directory identified by its validated metadata. Stage it to a
     same-profile retained location with no clobber, then clear matching active selection under lock. Roll back
     staged state if config publication fails. Leave sibling pets and the currently active different slug untouched.
- **Tests first** — `pets_show_uses_idle_frames_or_names_failure` runs with a generated tiny RGB fixture via
  mocked decode; verifies frames and non-TTY failure. `pets_remove_only_selected_install` checks a sibling
  remains and recovery on failure. No real terminal images or installed pets needed.
- **Accept** — `cargo test -p hermes-cli --offline pets_show` and
  `cargo test -p hermes-cli --offline pets_remove` pass.
- **If** — Existing image dependencies enable PNG/JPEG only. If WebP fails, use a bounded local ffmpeg decode
  path and pass only validated disposable fixture data. Keep rendering unavailable when no valid decoder exists.

### F22 — Inspect local plugin manifests (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_plugins`, `plugins_verb`.
  New `crates/hermes-cli/src/plugin_inventory.rs`, existing `crates/hermes-cli/src/main.rs` declaration.
- **Read first** — Rust `tui::read_profile_config`, `hermes_skills::manage::resolve_within_skill_dir`.
  Python `plugins_cmd.py::_read_manifest`, `_discover_all_plugins`, `plugins_manifest.py::PluginManifest`,
  `manifest_key`, `validate_config_schema`, and `requires_hermes_error`.
- **Interface** — `fn scan_local_plugins(home: &Path) -> Result<Vec<PluginSummary>, String>`.
  `PluginSummary` carries manifest key, display name, version, description, origin, declaration status,
  and declared capability names. CLI `plugins list`, `show <name>`, `validate <path>`, `capabilities [name]`.
- **Do**
  1. Read only native `plugin.yaml` and the portable manifest shapes in `_read_manifest` for valid
     per-profile entries. Reuse the known bounds in the manifest reader and restrict import-free parsing.
     Refuse symlinks leaving the root and malformed config shape. List scoped, sorted rows.
  2. Show details and declared capabilities. Inspect existing profile consent/config only as metadata.
     Distinguish declared, recorded and active. Never report a Python plugin loaded just because its
     files exist. Validate the target manifest and version constraint and emit exact field errors.
- **Tests first** — `plugin_inventory_never_executes_manifest_code` puts a marker-writing entry point beside
  valid metadata. Assert it is read as inactive and marker absent. `plugin_inventory_reports_version_and_scope`
  checks malformed and symlinked fixtures. All four verbs refuse immediately in the baseline.
- **Accept** — `cargo test -p hermes-cli --offline plugin_inventory` passes.
- **If** — Resolve the native execution owner before enable/install. A read-only declaration view does not
  grant network, tool override or executable capabilities.

### F23 — Manage 1Password reference configuration (S, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_secrets` and `OnewordCommand`.
- **Read first** — Rust `tui::try_update_profile_config`, E1 managed locks. Python
  `onepassword_secrets_cli.py::cmd_set`, `cmd_remove`, `cmd_disable`,
  `agent/secret_sources/onepassword.py::_validate_references`.
- **Interface** — `secrets.onepassword.env.<NAME>` is an `op://` reference, default absent.
  `secrets.onepassword.enabled=false`, `service_account_token_env=OP_SERVICE_ACCOUNT_TOKEN`,
  `override_existing=true`, `cache_ttl_seconds=300`.
- **Do**
  1. Implement `set <ENV_VAR> <REFERENCE>` and `remove <ENV_VAR>` for strict shell-style names and the
     upstream op:// reference grammar. These only edit the mapping. Preserve sibling config and use E3.
     Display the target variable name with an enabled/disabled status. Avoid printing any resolved value.
  2. Disable sets enabled false and retains the reference definitions. Keep the other verbs gated until the
     secret source retrieves values; decline any attempt to claim setup success without testing whoami.
- **Tests first** — `onepassword_reference_edit_does_not_resolve` uses a fake valid reference, bad prefix,
  locked name, missing removal and disable. Assert authorized mapping updates, no HTTP/child call, and
  unrelated config bytes/value survival. Today set/remove/disable refuse.
- **Accept** — `cargo test -p hermes-cli --offline onepassword_reference_edit` passes.
- **If** — Secret values are never config fields here. The mapping is opaque to any model/tool caller.

### F24 — Wire CLI vault add, list, remove and sources (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_vault`, `VaultCommand`;
  existing planned `crates/hermes-browser/src/credential_vault/local.rs`, add safe public mutation methods.
  F20 introduces the CLI's existing-workspace browser dependency if needed.
- **Read first** — Rust `ProfileVault::assert_confined` and the accepted `08-tools-and-mcp.md` G2a/G2b/G2d
  interfaces, including `LocalCredentialVault`, `VaultItemMeta` and `CredentialVaultBackend::list`.
  Python `vault.py::_cmd_add`, `_cmd_list`, `_cmd_rm`, `_cmd_sources`, `agent/vault_store.py::VaultStore`.
- **Interface** — Existing CLI `vault`/list, add, rm and sources. Store uses the plan 08 native encrypted file.
  Extend the local impl with `pub fn remove_item(&self, handle: &str) -> Result<bool, VaultError>`.
  Add accepts the three existing kinds with the upstream validated field allowlist.
- **Do**
  1. Pass the active owned home and key strategy to the real G2b backend. Prompt securely for new values.
     Store through the local authenticated write transaction. Handle cancel/EOF without writing. Never
     print payment/address contents or the password. Default list prints `Vault is empty. Add an item with
     hermes vault add.` for a new store. Show handle/source/kind/label/identifier/origin for existing items.
  2. Remove only a local handle through exact-match transaction. Report `Removed {handle}` or
     `No vault item with handle {handle:?}`. External manager inventory follows G2d, listing locked
     state without unlock prompts. Enable/disable source flags patch `vault.<name>.enabled` via E3.
- **Tests first** — `vault_cli_add_list_remove_metadata_only` uses temp native vault, fake input and an
  unknown external handle. Check ciphertext and output for absent sentinel, no write on failed remove,
  confined debit to the intended profile, and correct metadata. The baseline CLI refuses all actions.
- **Accept** — `cargo test -p hermes-cli --offline vault_cli` and
  `cargo test -p hermes-browser --offline vault_local` pass.
- **If** — A locked/unavailable backend stays named and unavailable. Key migration is F25 and must
  retain the old usable key until verified copy/publication.

### F25 — Vault key status and migration (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_c.rs`, `run_vault`.
  Existing planned `crates/hermes-browser/src/credential_vault/local.rs`, key migration implementation and tests.
- **Read first** — Rust `crates/hermes-security`'s `CredentialStore`, F24 and accepted plan 08 G2b native key API.
  Python `vault.py::_cmd_key`, `_set_key_storage`, `agent/vault_store.py::VaultStore.migrate_key`,
  `agent/vault_keychain.py::owns`.
- **Interfaces** — `pub fn key_location(&self) -> Result<VaultKeyLocation, VaultError>` and
  `pub fn migrate_key(&self, target: KeyStorage) -> Result<VaultKeyLocation, VaultError>`.
  Location includes none/file/keychain, non-secret path or account label and a pending old-copy removal flag.
  CLI `vault key [migrate --to file|keychain]`; `vault.key_storage` default file.
- **Do**
  1. Key status and an empty vault never create a key. Report the live verified location and configured
     new-vault preference. An empty-vault migration updates only that preference.
  2. Under the same profile vault lock, read source, decrypt, stage the same key to destination, re-read
     destination and prove it decrypts. Durably publish the key reference and config before retiring the old
     copy. If retiring fails, tell the operator the old usable key copy remains and report retryable status.
     Do not silently fall back to an unencrypted file or alter Python vault files.
  3. Use the exact owner-bound keychain account. Stage through the native credential store. Never pass raw
     key material as an argument or to a prompt.
- **Tests first** — `vault_key_migrate_verifies_before_retiring` injects wrong-key and publish-failure results
  through a fake keychain. Original vault remains readable. `vault_key_empty_changes_only_preference`
  checks the no-key path. Neither status nor migration works at the CLI today.
- **Accept** — `cargo test -p hermes-browser --offline vault_key_migrate` and
  `cargo test -p hermes-cli --offline vault_key_empty` pass.
- **If** — If keychain removal requires separate authorization or ownership is unverified, retain the
  previous copy and describe that state. Never delete an entry solely because its account name resembles ours.

### F26 — Deliver native WhatsApp mentions (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_a.rs`, `run_send`.
  Existing `crates/hermes-platforms/src/whatsapp.rs`, `WhatsAppAdapter`, `build_send_payload`.
  Existing `crates/hermes-daemon/src/serve.rs`, extract the profile-scoped WhatsApp adapter factory.
- **Read first** — Rust `WhatsAppAdapter::send`, `post_bridge`, `to_whatsapp_jid`, configured adapter in `serve.rs`.
  Python `send_cmd.py::_invalid_whatsapp_mentions`, `gateway/whatsapp_identity.py::normalize_whatsapp_mention_jid`,
  and `plugins/platforms/whatsapp/adapter.py::_normalize_outbound_mentions` plus its standalone sender.
- **Interface** — Add `pub async fn send_with_mentions(&self, msg: &OutboundMessage, mentions: &[String])`
  `-> Result<ReceiptId, AdapterError>`. Native bridge `POST /send` body
  `{"chatId":"…","message":"…","mentions":["15551234567@s.whatsapp.net"]}`.
- **Do**
  1. Use the existing owned/guarded bridge factory and receipt path. Validate phone/participant against
     ASCII digits and `s.whatsapp.net` or `lid` after normalization. Deduplicate preserving first occurrence.
     Reject group JIDs as mentions. On another target print `hermes send: --mention is only supported for
     WhatsApp targets.` with existing usage exit. Dry run resolves without posting.
  2. Preserve the existing `build_send_payload` signature. Attach mention list to only the first text
     chunk. Existing `PlatformAdapter::send` delegates with no mentions. Honor cancellation and actual
     bridge receipt parsing, never invent success when the bridge is absent.
- **Tests first** — `whatsapp_mentions_first_chunk_validated` uses existing loopback bridge fixture, long body,
  plus normalized phone and duplicate participant. Assert first chunk only, canonical list and real receipt.
  `send_whatsapp_mentions_dry_run_or_refuse` checks a foreign platform and missing bridge. Today mentions refuse.
- **Accept** — `cargo test -p hermes-platforms --offline whatsapp_mentions` and
  `cargo test -p hermes-cli --offline send_whatsapp_mentions` pass.
- **If** — Attachments and WhatsApp Cloud are distinct paths. Neither may silently send text without the
  requested mention. Keep that combination gated unless the bridge contract and fixture accept it.

### F — Backend prerequisites for the remaining refusals

The following commands require a backend port before the CLI wiring can be specified to the executor's bar.
Keep the named failures until their prerequisite is implemented and verified. These entries carry specific upstream
behavior and acceptance requirements for the coordinator. They are not executable tasks in the table.

| Refusals | Upstream contract to preserve | Required owner/seam and test |
| --- | --- | --- |
| `migrate` bare or named | `setup_agent_import.py::migrate_from_agents` detects sources and previews first | |
| | | Import runtime |
| `secrets bitwarden` all | `secrets_cli.py` calls bws, validates, syncs and masks status | Secret source |
| `secrets onepassword setup/status/token/sync` | `onepassword_secrets_cli.py` reads via op | Secret source |
| `egress` all | `proxy_cli.py` installs, mints CA/tokens, and owns an iron-proxy daemon | Iron-proxy lifecycle |
| `browser close-profile/export-signins` | `browser_connect.py` and `browser_preview_signins.py` use a real profile | |
| | | Browser ownership |
| `computer-use install/permissions grant/screen *` | `_cu_install` | |
| | `_cu_perms_grant`, and screen parser delegate to host tools | Driver lifecycle |
| `plugins` execution, update and catalog | `plugins_cmd.py::plugins_command` uses registry | |
| | manifest and capability consent | Plugin lifecycle |

- **Import runtime** — The named sources are `openclaw`, `claude-code`, `codex`, `cursor`, `grok-bot`, and
  `openbot`. `migrate.py::cmd_migrate_agent` forwards `--source`, `--dry-run`, `--overwrite`, `--yes`,
  repeatable `--bot`, `--migrate-secrets` for OpenClaw, and `--activate-routines` for Grok Bot/OpenBot.
  Planner must first obtain the agent-importers package's source and per-source fixture formats. Default
  imported cron is paused. Name conflict without overwrite preserves target. Dry run leaves the profile
  byte-identical. Bare detects sources then asks. Do not inspect any real other-agent configuration to test it.
- **Vault compatibility decision** — `agent/vault_store.py::VaultStore` owns `vault/vault.json.enc`, `vault.key`,
  `vault.keyref` and the writer lock. Keep `vault.key_storage=file|keychain` default file. Support login/payment/address,
  normalized origin match, opaque IDs and masked values. CLI add uses secure input. Rm addresses an exact handle.
  Sources report detected integrations. Key migration must prove unwrap/decrypt and re-open after durable publish
  before retiring any old key. The Rust browser `ProfileVault` confines paths only.
  **OWNER** — Should the native CLI import existing Python ciphertext/keychain items? Default preserves
  separate native and Python files, as in plan 08 G2b. A compatibility import needs a separately approved
  data-path specification and synthetic known-answer plus torn-migration tests.
- **Secret sources** — Bind typed read-only child wrappers to `agent/secret_sources/bitwarden.py::fetch_bitwarden_secrets`
  and `onepassword.py::fetch_onepassword_secrets`. BWS setup validates token/project/server URL; token rotation
  commits only after validation unless `--no-verify`. OnePassword setup validates binary/account/token source,
  set/remove map exact names to `op://` references. Status and dry-run sync show key names only. Apply the
  accepted result in `ProfileSecrets::load` without process-global mutation. Python's `onepassword sync --apply`
  offers shell evaluation; default Rust applies values in the managed runtime and keeps output value-free.
  Require fake children that assert no tokens in argv or logs, source-local credential injection,
  timeout and malformed-JSON failure, and admin lock handling before wiring `run_secrets`.
- **Iron-proxy lifecycle** — `proxy_cli.py::cmd_setup`, `cmd_start`, `cmd_restart` and status formatting
  define the managed binary contract. Need pinned-artifact verification and owned daemon identity before
  generated proxy.yaml, config/status, CA/token issuance, hot reload, disable and start/stop/restart.
  Enforcement belongs in the egress owner; CLI setup cannot advertise a firewall until the test verifies a
  deny by the live URL guard and expanded child environment. Do not accept an unverified binary or signal unowned PIDs.
- **Browser ownership** — `browser_connect.py::close_browser_holding_profile` detects exact profile holders.
  Require a verified profile/PID mapping and explicit destructive confirmation for close. `export_signins`
  uses the real-profile consent switch and returns `{"status":"disabled"}`, `{"status":"error","error":"…"}`
  or `{"status":"ok","cookies":[…],"skipped":N}`. Python requires `--json` and non-TTY stdout. Native design
  additionally requires a private inherited Desktop pipe with a verified caller, so cookie values cannot
  enter arbitrary stdout or telemetry. Test disabled without launching Chromium, plus an isolated synthetic
  CDP profile and correct lease release on failure. `Supervisor` only controls its own Chromium child.
- **Driver lifecycle** — `subcommands/computer_use.py` delegates the pinned install and the macOS grant.
  `subcommands/computer_use_screen.py` owns the profile's Bot Desktop screen and package-manager install.
  Add the verified PM artifact and host-runtime identity first. Test an unowned screen survives stop and that
  a denied grant leaves prior permissions untouched. `CuaChannel` is wire transport, with no install authority.
- **Plugin lifecycle** — Inventory/catalog, provenance/transaction, capability admission, execution and update
  are distinct prerequisites. F22 ports local manifest inspection. Add catalog search/browse through
  `plugins_cmd.py::_discover_all_plugins` and the community registry. Then port `cmd_enable`/`cmd_disable`
  with admission consent and guarded config. Add signed/pinned installer, adopt/trust-update-url and update/check
  transactions before pack install/export. Use `plugin_packs.py::resolve_pack_plugins`,
  `install_pack_plugins`, `export_pack`. Add `idle-tasks`, `doctor`, `capabilities`, `config`, and bare toggle
  after registered plugin lifecycle works. `hermes-pm::generations` is package storage, not a plugin runtime.
  **OWNER** — Is Python plugin execution part of native CLI parity? Default to a native admission/runtime
  target and no implicit Python execution. This changes installable plugin types and the importer dependency.
  Require a catalog fixture, denied override attempt and rollback fixture before any activation command claims success.

### G — Ink versus native full-screen chat

Ink behavior comes from `ui-tui/src`; the Rust comparison is against the normal `hermes-agent tui` entry point.
The table uses Ink paths relative to `ui-tui/src`. Bare component and app filenames use their directories.
Blank cells continue the preceding feature. The plan covers observable behavior in the Rust interface.

| User-visible surface | Ink reference | Native state and plan |
| --- | --- | --- |
| Startup, onboarding, model and profile | `useMainApp.ts::useMainApp` | |
| | `modelPicker.tsx` | Wizard exists; B2/B3 catalog, G2 shortcut |
| Cold sessions, title, new, resume | `useSessionLifecycle.ts::useSessionLifecycle` | |
| | `session.ts` resume | Native picker and switching exist; A1 recap |
| Live session switcher and fan-out | `activeSessionSwitcher.tsx::ActiveSessionSwitcher` | |
| | | One native turn/app loop; G9 background slice and remaining gate |
| User drafts, history, queue, steer | `useInputHandlers.ts::useInputHandlers` | |
| | `queuedMessages.tsx` | Queue edit, Ctrl+K, busy modes exist |
| Double Escape, dirty Ctrl+C | `resolveDoubleEscAction` | |
| | `handleEscBacktrack`, `resolveCtrlCComposerAction` | Native single Esc quits/interrupts; G1 |
| Model, editor shortcuts, slash suggestions | `CTRL_CHORDS` | |
| | `textInput.tsx::TextInput` | Slash palette and editor exist; model/editor keys and inline completion missing; G2 |
| Bracketed paste, image attach | `domain/pasteExpand.ts` | |
| | `pasteStore.ts::stagePastes` | Native inserts full text and attaches images; compact pastes missing; G3 |
| Mouse, scrolling, transcript text | `useInputHandlers.ts` scroll | |
| | `appChrome.tsx::TranscriptScrollbar` | Wheel/paging and detail focus exist; selection and scrollbar gaps; G4 |
| Rewind, undo, retry, branch | `rewindBrowse.tsx`, `core.ts` | Native rewind and undo exist; G1 shortcut only |
| Stream, thinking, details | `streamingAssistant.tsx::StreamingAssistant` | |
| | `streamingMarkdown.tsx` | Native live text/reasoning/tool and expandable details exist; rich blocks gap; G5 |
| To-do and sticky prompt | `StreamingAssistant` / `LiveTodoPanel` | |
| | `appChrome.tsx::StickyPromptTracker` | Tool state exists; G6 |
| Markdown media and inline images | `markdown.tsx::Md`, `inlineImage.tsx::MessageImages` | Text/attachment badges only; G5 |
| Status, usage, battery, focus, skin | `appChrome.tsx::StatusRule` | |
| | `display.ts` slash commands | Native status/footer, colors and details present; density controls gap; G5 |
| Local approval and clarify | `appOverlays.tsx::PromptZone` | |
| | `createServerRequestHandler` | Native cards exist; G4 scrolling, masked prompts gated below |
| Tools, skills, plugins, connectors | `ops.ts` | |
| | `skillsHub.tsx`, `pluginsHub.tsx`, `connectorsOverlay.tsx` | G7, F12 and plugin backend gate |
| Live work | `agentsPanel.tsx::LiveAgentsPanel` | |
| | `agentControls.tsx::AgentLiveTail` | `/agents` reads past child rows; live dock/agent controls gap; G8 |
| Background and side question | `session.ts` bg/btw | `/btw` exists; `/bg` refuses; G9 |
| Microphone, voice output and wake | `session.ts` voice | |
| | `useInputHandlers.ts::applyVoiceRecordResponse` | Wake exists separately. G10 for push-to-talk; playback gated |
| Browser attachment, pet | `ops.ts` browser | |
| | `session.ts` pet, `petPicker.tsx` | Native slash arms refuse; F backend prerequisites |
| Journey | `components/journey.tsx`, `ops.ts` journey | Native list only; F7 edits and G11 view |
| Billing, subscription, top-up | `billing.ts` | |
| | `subscription.ts`, `topup.ts` | Native billing is local usage readout; entitlement/money actions gated |
| Gateway reconnect, secure prompts | `gatewayRecovery.ts` | |
| | `maskedPrompt.tsx` | Native runs local; transport lifecycle applies only to remote sessions |
| User widget layout | `widgetGrid.tsx::WidgetGrid` | |
| | `useMainApp.ts` | Native widgets-reload stub; schema/runtime gate below |
| Debug SDK and dashboard embedding | `localGatewayBootstrap.ts` | |
| | `widgetGrid.tsx`, `sdk/` | Development or host integration; no native user-visible plan item |

### G1 — Safe draft discard and Escape timing (S)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `App`, `App::handle_key`, `Action`, `run_loop`.
- **Read first** — Rust `handle_rewind_command`, `dispatch_slash`, `esc_quits_idle_and_interrupts_busy`.
  Ink `useInputHandlers.ts::resolveCtrlCComposerAction`, `resolveDoubleEscAction`, `handleEscBacktrack`,
  and `config/timing.ts::DOUBLE_ESC_MS`.
- **Interface** — `fn handle_key_at(&mut self, key: KeyEvent, now: Instant) -> Action` for deterministic key tests.
  Public `handle_key` calls it with `Instant::now()`. Add `Action::BrowseRewind`.
- **Do**
  1. Keep modal/queue/input selection actions ahead of general keys. Ctrl+C with a real draft discards it,
     including staged attachments, and leaves the live turn running. Empty Ctrl+C uses the present idle exit
     or interrupt path. A single plain Esc with a draft discards it without quitting.
  2. Empty plain Esc arms a 500 ms window. A second Esc within it interrupts a busy turn or opens the existing
     rewind browse in an idle session. Any other accepted key and any session swap resets the window. The first
     Esc never exits. Preserve explicit quit and the existing rewind confirmation before mutations.
- **Tests first** — Replace `esc_quits_idle_and_interrupts_busy` with `esc_twice_browses_or_interrupts`
  using 499 ms and 501 ms. Extend `ctrl_c_quits_idle_and_interrupts_busy` with a nonempty busy draft case.
  The old code interrupts on a single Escape and can quit on a discarded idle draft.
- **Accept** — `cargo test -p hermes-cli --offline esc_twice` and
  `cargo test -p hermes-cli --offline ctrl_c_quits_idle` pass.
- **If** — Voice-bound non-plain Escape belongs to voice handling once G10 exists. Modal deny semantics win.

### G2 — Composer shortcuts and completion (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `App::handle_key`, `Action`, `render`,
  `dispatch_slash`, and the model overlay branch.
- **Read first** — Rust `palette_overlay`, `run_editor_compose`, `apply_overlay_select`,
  `canonical_slash_alias`, B3's listing. Ink `useInputHandlers.ts::CTRL_CHORDS`, the Ctrl+G/Alt+G path
  and Tab completion path, `textInput.tsx::TextInput`.
- **Interface** — Add `Action::OpenModelPicker` and `Action::ComposeDraft`.
- **Do**
  1. Ctrl+O opens the exact same model chooser as bare /model without submitting or deleting the draft.
     While busy this changes next-turn model only. Keep capture and notice routing from existing setup picker.
  2. Ctrl+G and Alt+G use the same external editor flow as /compose. Seed current draft, then replace it
     only on a successful edited result. Closing/discarding keeps draft.
  3. For an initial slash token with no separating whitespace, show a small list of prefix-matching
     local palette commands. Tab fills highlighted text, arrows move through suggestions when shown,
     and Escape dismisses before G1. Shift+Tab toggles YOLO only when no completion is active.
     Do not submit on completion or hand a draft to a new session.
- **Tests first** — `shortcuts_keep_draft_and_open_model_or_editor` asserts two new actions and same draft.
  `slash_completion_uses_tab_without_turn` starts `/rea`; require `/reasoning ` and no turn submission.
  Current shortcuts are swallowed and plain Tab is unused.
- **Accept** — `cargo test -p hermes-cli --offline shortcuts_keep_draft` and
  `cargo test -p hermes-cli --offline slash_completion` pass.
- **If** — Preserve popup ownership, then editor selection precedence. Keep rows selectable by keyboard.

### G3 — Collapsible multiline paste (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `handle_paste_text`, `App`, transcript input rendering;
  new `crates/hermes-cli/src/tui/paste.rs` declared as a child module from `tui.rs`.
- **Read first** — Rust `App::handle_key`, `begin_turn_with_images`, `transcript_lines_detailed`.
  Ink `lib/text.ts::pasteTokenLabel`, `domain/pasteExpand.ts` token expansion, `app/pasteStore.ts::stagePastes`,
  `components/pasteSections.tsx::PasteSections`, `config/limits.ts::LARGE_PASTE`.
- **Interface** — `pub(super) struct PasteSpan { range: std::ops::Range<usize>, label: String, expanded: bool }`.
  Byte ranges point into the draft or immutable submitted user text, which remains the authoritative model input.
- **Do**
  1. Normalize newlines through `handle_paste_text`. Fold at five lines. Normalize preview whitespace and
     escape closing brackets. For previews over 48 characters, show the first 16 and last 28 around
     the line count. Bind the chip to a span occurrence. Typing its label alone cannot trigger it.
     A folded composer caret jumps its span or opens it on editing.
  2. Ctrl+P expands/folds the span at the caret, otherwise opens/closes sent sections. Keep palette accessible
     via /palette. Rebase spans on edits and clear them when draft is discarded. Never treat a token-looking
     string as an attachment or replace the exact message that reaches the model.
  3. Transfer sent spans to the correct user row, queue by occurrence and session, and bound retained entries
     to 16 and 8 MiB of text. Oversize input may render without the compact metadata. Short pastes, tool prompts,
     confirm cards, and setup continue to use their known input ownership.
- **Tests first** — `paste_chip_exact_text_and_roundtrip` sends a five-line Unicode paste twice and a manually
  typed similar label. Render two independent sections, submit exact raw bytes, then verify expansion and retention.
  `paste_chip_cannot_fill_sensitive_modal` verifies the input boundary. Today all paste is inline.
- **Accept** — `cargo test -p hermes-cli --offline paste_chip` passes.
- **If** — Split composer and sent history into two tasks if bounded splice handling plus tests exceed the cap.

### G4 — Read transcript behind prompts (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `App::handle_key`, `handle_mouse`, `render`,
  `scroll_up_by`, `scroll_down_by`.
- **Read first** — Rust `draw_clarify_card`, `draw_approval_card`, `scroll_clamps_at_both_ends`.
  Ink `useInputHandlers.ts::shouldFallThroughForScroll`, `appChrome.tsx::TranscriptScrollbar`,
  `textInput.tsx::decideRightClickAction` for the later selection behavior.
- **Interface** — `fn scroll_prompt_context(&mut self, key: KeyEvent) -> bool` consumes PageUp/PageDown and
  Shift+Up/Down, and a vertical scrollbar derives its position from the existing wrapped transcript metrics.
- **Do**
  1. Route explicit scroll keys and wheel to transcript scrolling when an approval or clarification is active.
     Keep plain arrows, Enter, Esc/Ctrl+C and other answering keys in the card handler. Card focus stays visible.
  2. Draw a native scrollbar when overflow is nonzero. Use current wrapped content height and visible area.
     Map offset zero to bottom and the max offset to top. Avoid stealing composer columns on a one-column area.
     Preserve scroll position as live text arrives while away from the tail.
- **Tests first** — `prompt_scroll_does_not_answer_card` opens each card then pages, wheels, and answers.
  `transcript_scrollbar_tracks_overflow` renders short and overflowing buffers in the test backend.
  The baseline card catches navigation first and has no scrollbar.
- **Accept** — `cargo test -p hermes-cli --offline prompt_scroll` and
  `cargo test -p hermes-cli --offline transcript_scrollbar` pass.
- **If** — Transcript selection and copying need separate cell-to-source mapping; see G12.

### G5 — Render common Markdown blocks and density (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `transcript_lines_detailed`, `render`, slash help.
  New `crates/hermes-cli/src/tui/markdown.rs` for pure formatting.
- **Read first** — Rust `assistant_markdown_lite_strips_markers_and_styles_text`, `push_wrapped`, `statusbar` branch.
  Ink `components/markdown.tsx::Md`, `streamingMarkdown.tsx`, `app/slash/commands/display.ts` density handler.
- **Interface** — `pub(super) fn markdown_blocks(text: &str, width: usize) -> Vec<ratatui::text::Line<'static>>`.
  Keep `/density` action names and defaults from Ink.
- **Do**
  1. Add formatted fenced code (preserve bytes and indentation), block quotes, lists and GFM tables.
     On too-narrow tables fall back to wrapped cells without losing delimiter-separated text. Use native
     Ratatui spans and width calculation. Preserve stable prefix output as a live suffix grows.
  2. Make `/density [on|off]` toggle compact spacing on bare input and set it explicitly on on/off.
     Persist the boolean to `display.compact` through E3. Report `Compact mode: on` or `off`.
     No terminal escape injection, CSS, raw HTML, JS code highlighting engine, or remote image fetch here.
- **Tests first** — `markdown_fences_tables_and_narrow_view` uses quotes, a wide table and a code block with
  backticks; assert preserved text at widths 12 and 80. `density_switch_changes_message_spacing` asserts real
  rendered row changes and error on invalid name. Baseline provides marker-lite styling only.
- **Accept** — `cargo test -p hermes-cli --offline markdown_fences` and
  `cargo test -p hermes-cli --offline density_switch` pass.
- **If** — Keep changed rendering bounded without re-parsing older history on every frame. Inline image pixels are G13.

### G6 — Live to-do card and sticky question (M)

- **Files** — Existing `crates/hermes-cli/src/main.rs`, `register_todo_tool`, `todo_load`.
  Existing `crates/hermes-cli/src/tui.rs`, `App`, `run_loop`, `render` and tests.
- **Read first** — Rust `todo_tool_payload`, `todo_summary`, `switch_ui_session`, `has_turns`.
  Ink `streamingAssistant.tsx::LiveTodoPanel`, `todoPanel.tsx::TodoPanel`,
  `appChrome.tsx::StickyPromptTracker`.
- **Interface** — `fn load_session_todos(store: &StoreHolder, session_id: &str) -> Result<(Vec<TodoItem>, u64), String>`
  derives the same key as the tool. Render snapshot by revision in the active session only.
- **Do**
  1. Load saved todos when attaching or resuming the view. Refresh after the native todo tool settles, and
     after a turn finishes even if the live event channel dropped an update. Render nonempty tasks with
     pending/in-progress/completed/cancelled symbols and parent depth. No second write store.
  2. When scrolled below a user's question while reading that turn's output, show its first visual line
     as sticky context above the viewport. Remove it at the tail if the original line is visible. Label
     and truncate through the existing text width helper. Keep empty and brand-new sessions clean.
- **Tests first** — `live_todo_tracks_revision_and_session` loads synthetic revisions and switches sessions;
  assert no old-session task in the second view. `sticky_question_only_for_hidden_user_row` uses the
  Ratatui test backend with a long turn. Current view has neither visual.
- **Accept** — `cargo test -p hermes-cli --offline live_todo` and
  `cargo test -p hermes-cli --offline sticky_question` pass.
- **If** — Do not add polling reads inside each render. Use state update events and a cached view.

### G7 — Search and inspect the native skills catalog (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `skills_command`, `scan_skills`, `OverlayKind`,
  `apply_overlay_select`. Use existing `hermes-skills` for source resolution.
- **Read first** — Rust `curator_entries`, `draw_overlay`, `hermes_skills::manage::find_skill`.
  Ink `components/skillsHub.tsx` and `app/slash/commands/ops.ts` skills handler.
- **Interface** — Bare `/skills` opens a filterable catalog. Explicit existing `/skills` verbs retain their grammar.
- **Do**
  1. Build a filterable overlay from resolved skill entries. Keep displayed label, description and exact
     resolver identity separate. Filter title/category/description case-insensitively. Sort by category then name.
  2. Enter opens the resolved skill's preview in the existing transcript/details mechanism, showing its
     name, description and origin without executing it. Use the existing profile export resolver, no raw paths
     from input. Esc dismisses and restores the draft. Keep mutating verbs under their existing checks.
- **Tests first** — `skills_picker_filters_and_previews_without_running` seeds two local skills, filters one,
  checks its distinct description and no turn/store write. Baseline bare /skills prints a static list.
- **Accept** — `cargo test -p hermes-cli --offline skills_picker` passes.
- **If** — Plugin installation and remote skill catalog calls need their own existing backend. A local skill
  picker must avoid activating a provider by opening it.

### G8 — Live work dock and history (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `render`, `App::handle_key`, `/agents` branch.
  Existing `crates/hermes-cli/src/main.rs`, register access to tools' process registry for the UI.
- **Read first** — Rust `hermes_tools::ProcessRegistry::list`, `register_todo_tool`, `draw_overlay`.
  Ink `agentsPanel.tsx::buildProcessBlock`, `splitDockBudget`, `LiveAgentsPanel`,
  `agentControls.tsx::rosterViewport` and `useInputHandlers.ts` Ctrl+R/F7 and Ctrl+T.
- **Interface** — Native live-work collected snapshot: owned process ID, label, status, elapsed time and optional tail.
  Ctrl+R/F7 collapse or expand dock. Ctrl+T opens /agents roster without clearing input.
- **Do**
  1. Refactor the existing /agents read into a bounded snapshot and merge scoped in-memory process rows.
     Mark historical sessions as history; show live only on evidence from an owned runner. Match upstream's
     short-row truncation, running counts and collapsed status. Keep snapshots keyed by active session.
  2. Render nonempty live-work rows and show a detailed roster for Ctrl+T or /agents. Preserve keyboard
     focus. Open detail tail read-only through the same registry. Never expose raw child environment,
     command credentials, or unredacted process output.
- **Tests first** — `live_dock_collapses_without_focus_change` drives Ctrl+R and F7 and compares rendered
  test buffers. `agents_roster_excludes_other_session_processes` supplies two scopes and a history row.
  Existing /agents is only a query and Ctrl+R/F7 do nothing.
- **Accept** — `cargo test -p hermes-cli --offline live_dock` and
  `cargo test -p hermes-cli --offline agents_roster` pass.
- **If** — Steer/stop controls are gated by authoritative agent admission and cancellation, not the existence of a row.

### G9 — Run a background prompt in its own session (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `SlashOutcome`, `dispatch_slash`, `run_loop`, `/bg` arm.
  Existing `crates/hermes-agent/src/turn_factory.rs`, shared holder/cancellable unattended-turn entry.
- **Read first** — Rust `run_unattended_turn_with_store`, `ensure_shared_holder_matches`, `run_btw_task`,
  `spawn_turn`, `settle_cron_turn_on_exit`. Ink `app/slash/commands/session.ts` bg,
  `app/backgroundSessionNotices.ts::createBackgroundSessionWatch`.
- **Interface** — Add `SlashOutcome::BackgroundPrompt(String)`. Each admitted prompt gets an opaque
  task ID and a separate child session ID tagged `background`, retaining the parent session ID.
- **Do**
  1. Reject empty `/bg` with `Usage: /bg <prompt>`. Admit through a bounded local task set and
     mint a distinct child ID. Print `Background task started: {id}`. Keep active composer/queue intact.
  2. Execute via the existing unattended turn pipeline and shared store, with per-job cancellation as part of
     that entry. No foreground approval sender reuse. Completion/failure messages carry child ID and are shown
     once to the originating parent. Provide the child's resume ID. Read settled state after a dropped notice.
  3. On application exit cancel owned children cooperatively and drain with a bound; save end state. Upstream
     daemon tasks can outlive the viewer. This initial local mode stays owned by the native process.
- **Tests first** — `background_prompt_does_not_switch_foreground` uses a deterministic fake turn and separate
  session row. Switch or type in the foreground before completion. Assert child outcome appears once, parent
  stays selected and no two writers open the same DB. `background_prompt_exit_cancels_no_orphan` checks drain.
- **Accept** — `cargo test -p hermes-cli --offline background_prompt` passes.
- **If** — Existing shared-holder API currently creates its own cancellation token. Add a new variant
  delegating through `run_unattended_turn_inner` rather than changing existing behavior for cron and goal callers.

### G10 — Exercise voice and native input ownership together (S)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `App::handle_key` and integration tests.
- **Read first** — Rust `apply_wake_transcript`, `handle_tui_command`, and `App::handle_key` from G1/G2/G3.
  Ink `useInputHandlers.ts::applyVoiceRecordResponse`, `lib/platform.ts::isVoiceToggleKey`.
  The implementation owner is `07-speech.md` tasks S19, S20a, S20, S20b, S20c.
- **Interface** — Use speech plan's `voice.record_key`, default Ctrl+B, and existing `/voice on|off|status|tts`.
  Do not fork the worker or mode state already implemented there.
- **Do**
  1. Route valid voice keys after prompt/modal checks and before generic editor shortcuts and G1's Esc.
     Configure an Alt+Esc voice binding and prove it never interrupts or rewinds. Shift+Tab and Ctrl+O
     follow their normal rules when unbound. Advertised key reflects current config after reload.
  2. When speech arrives in draft mode, insert it as literal composer text and preserve other paste spans.
     A direct-mode voice transcript cannot invoke a slash command. A result from an inactive session
     neither inserts nor speaks. Keep capture and playback lifecycle in the S20 worker.
- **Tests first** — `voice_bound_escape_beats_native_backtrack` uses the injected clock and audio event fixtures;
  `voice_draft_preserves_paste_metadata` switches session after a queued result and asserts no stale insert.
  These are gaps between the separate native UI and speech tasks.
- **Accept** — `cargo test -p hermes-cli --offline voice_bound_escape` and
  `cargo test -p hermes-cli --offline voice_draft_preserves_paste` pass.
- **If** — If the speech plan already satisfies a case, keep its coverage and implement only a failing gap.

### G11 — Journey timeline and playback (M)

- **Files** — Existing `crates/hermes-cli/src/cli_tails_b.rs`, `journey_show_lines`, `journey_payload`.
  Existing `crates/hermes-cli/src/tui.rs`, `/journey` and `apply_overlay_select`.
- **Read first** — Rust `journey_sorted_nodes`, `journey_list_lines`, `draw_overlay`.
  Ink `components/journey.tsx` and `app/slash/commands/ops.ts` journey handler.
  Python `journey.py`'s animated show path and CLI timing flags.
- **Interface** — Keep `journey show --play` CLI and add a native Journey overlay that reads the same payload.
- **Do**
  1. Expose the existing journey payload to the TUI and show its chronological skill/memory rows with
     usage and kind. Select a row for full detail; delegate edit/delete to F7 with confirmation and reload.
  2. On TTY play 42 frames in stable timestamp order at 12 fps by default, bounded to 1–60 fps.
     Non-TTY output remains a single frame. Esc exits playback and restores terminal flags. Never fake
     skill associations when lexical graph edges are missing; use only existing relationships.
- **Tests first** — `journey_overlay_uses_sorted_nodes_and_exits` binds two fixture nodes and checks order,
  detail and Esc. `journey_play_ticks_fixture` injects a fixed clock and verifies frame progression
  without wall waits. Today /journey is list-only and CLI emits a static frame with --play.
- **Accept** — `cargo test -p hermes-cli --offline journey_overlay` and
  `cargo test -p hermes-cli --offline journey_play` pass.
- **If** — Keep existing JSON `subset_note` for relationships until their backend is implemented.

### G12 — Select and copy transcript/composer text (M)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `handle_mouse`, `handle_key`, `render`,
  `dispatch_slash`. Existing `crates/hermes-cli/src/cli_tails_b.rs` only to share F6 clipboard I/O.
- **Read first** — Rust `assistant_blocks`, `/copy` and mouse hit-testing around `handle_mouse`.
  Ink `components/textInput.tsx::decideRightClickAction`, `useInputHandlers.ts::handleInputSelectionClipboard`.
- **Interface** — `struct TextSelection { anchor: usize, head: usize }` indexes one plain-text selection domain.
- **Do**
  1. Map drag cells to grapheme-safe byte offsets through the wrapped view. Do not select markup tokens
     or generated chrome unless they are actual visible text. Clear selection on session or input owner change.
  2. Give copy/cut shortcuts first claim only where selection exists. Send selected plain text through the
     existing clipboard path. Cut edits only the composer and only after clipboard success. Right click copies
     selection else pastes into the composer; paste honors current prompt ownership and never submits.
- **Tests first** — `mouse_selection_copy_on_wrapped_unicode` drags across a wrapped CJK row,
  `selection_cut_preserves_text_on_clipboard_error` checks draft bytes. Today mouse clicks operate
  detail toggles and /copy works on reply blocks, without native range selection.
- **Accept** — `cargo test -p hermes-cli --offline selection_` passes.
- **If** — When terminal mouse capture is off, leave host terminal selection untouched.

### G13 — Display local image previews (M, STRONG)

- **Files** — Existing `crates/hermes-cli/src/tui.rs`, `resolve_attachment_path`, `render`, message image badges.
  Existing `crates/hermes-browser/src/image_meta.rs`, `image_dimensions` and `thumbnail_png`.
  Use the existing `image` 0.25.10 decoder in hermes-browser.
- **Read first** — Rust `attached_badge_line`, `handle_paste_text`, `save_clipboard_image_with`.
  Ink `inlineImage.tsx::InlineImage`, `MessageImages`, and `cellImage.tsx::HalfBlockImage`.
- **Interface** — Pure renderer receives a small decoded RGB grid and returns Ratatui half-block spans. Keep
  attachment filename badges for unavailable, unsupported or too-small views.
- **Do**
  1. Decode only an attached, verified local image in a bounded background worker. Validate file bytes,
     dimensions and decoded pixel budget before allocating. Never make a remote request for transcript media.
  2. Fit to available width/height, pair top and bottom pixels as foreground/background, and render
     via Ratatui. Invalidate by session and attachment identity. Preserve original file and upload payload.
- **Tests first** — `inline_image_half_blocks_and_missing_fallback` uses a tiny two-color fixture,
  a missing file and an excessive dimensions header. Assert exact thumbnail dimensions and badge fallbacks.
  Baseline renders badges only.
- **Accept** — `cargo test -p hermes-cli --offline inline_image` passes.
- **If** — Rust already has image metadata and PNG support in the workspace. Confirm decoder owner and bundled
  features before choosing a crate/API. Skip Kitty pixel escape protocol until capability/fallback is verified.

### G — Verified remaining frontend gates

- **Live fan-out and viewer reconnect** — Ink `useSessionLifecycle` can switch live views without closing the
  turn; foreground `tui.rs::run_loop` is unkeyed. Native owner needs per-session admission, event routing,
  model overrides, cancel/approval request binding and resumable streaming. Reuse `AppState::events_since`,
  `cancel_prompt`, `list_sessions` only after real production routes are verified. Two simultaneous local
  sessions with interleaved fake turns must never receive the other's text or approval. Keep background G9
  independent. `prompt.background`, `subagent.steer`, and `subagent.tail` inventory strings are not proof of handlers.
- **Agent steering and tail** — Ink `agentControls.tsx::AgentSteerForm` and `AgentLiveTail` target the live roster.
  Require per-child handle access from the shared delegation owner. An ID from another profile must be rejected
  before any signal or tail query; keep read-only G8 available.
- **Masked request cards** — Ink `createServerRequestHandler` handles sudo/secret/vault requests and
  `MaskedPrompt` obscures characters. Native needs a real local authority producer for each card, one-shot
  cancellation and testable secret routing. Verify ESC/EOF deny with no transcript, history or telemetry copy.
  Vault unlock/save/code waits on F's credential vault. Never synthesize an approval from plain user input.
- **Plugins, connectors, pet, browser** — Native command cards should use the catalog/account/asset/browser APIs
  once their F prerequisite is green. Follow Ink `PluginsHub`, `connectorsOverlay.tsx`, `PetPicker` and
  `ops.ts` browser command. Test selection and cancellation in the native renderer before enabling mutations.
- **TTS** — Ink's local sidecar can read responses aloud and canonical sessions explicitly refuse local TTS.
  `07-speech.md` S20b and S20c own native playback and barge-in. G10 only checks input precedence
  and generation fencing when the two plans land.
- **Billing/remote subscription and user widget grid** — `subscription.ts` and `topup.ts` require an
  authenticated backend and explicit spending consent. Default native billing stays observational until a
  real entitlement and spending authorization contract exists. `WidgetGrid` needs a verified native widget
  schema, layout constraints and settings contract before user-configurable widgets can be made executable.
- **Image protocols and remote links** — Local image rendering is G13. Remote image/media URL actions and the
  native browser/file opener need explicit user action and an allowlisted scheme; never act on terminal
  escape sequences embedded in model output. Track a follow-up only once the corresponding opener exists.

**Out of scope** — The Ink executable, web/dashboard embedding, editor integrations and JavaScript plugin runtime.
No new public HTTP endpoints beyond the local subscription proxy. No real credential files required by any fixture.

**Order and parallel work** — Coordinator hands off each task with this header and its task body. Start the next
eligible task after accepted close-out. A task owns each listed HOT file exclusively. B1, C1, and E1 can
start independently. The table gives prerequisite chains. Any tasks sharing `main.rs`, `tui.rs`, a tail module,
`turn_factory.rs`, or the cron store run sequentially. The backend gates above need additional verified plans
before coordinator dispatch. Confirm the final diff for each task without assuming test success from source review.

**Final check** — Run this Python 3 smoke script with `HERMES_BIN` set to the absolute built Rust binary.
It owns the temporary profile, managed fixture and HTTP server. It uses a synthetic credential and loopback only.

```python
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

binary = str(Path(os.environ["HERMES_BIN"]).resolve(strict=True))
efforts = []

class Stub(BaseHTTPRequestHandler):
    def reply(self, data, content_type="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        assert self.path == "/v1/models"
        rows = [{"id": "chat-fixture", "context_length": 65536},
                {"id": "text-embedding-3-small", "type": "embedding"}]
        self.reply(json.dumps({"data": rows}).encode())

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        efforts.append(request.get("extra_body", {}).get("reasoning", {}).get("effort"))
        response = {"id": "smoke-turn", "model": "chat-fixture", "created": 1}
        if request.get("stream"):
            response["object"] = "chat.completion.chunk"
            response["choices"] = [{"index": 0, "delta": {"role": "assistant", "content": "parity reply"},
                                    "finish_reason": "stop"}]
            self.reply(("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode(), "text/event-stream")
        else:
            response["object"] = "chat.completion"
            response["choices"] = [{"index": 0, "message": {"role": "assistant", "content": "parity reply"},
                                    "finish_reason": "stop"}]
            self.reply(json.dumps(response).encode())

    def log_message(self, *_):
        pass

with TemporaryDirectory(prefix="hermes-parity-") as scratch:
    with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            home = Path(scratch) / "profile"
            managed = Path(scratch) / "policy"
            home.mkdir()
            managed.mkdir()
            env = {key: os.environ[key] for key in ("PATH", "TERM", "LANG") if key in os.environ}
            env.update(HERMES_HOME=str(home), HERMES_MANAGED_DIR=str(managed),
                       HERMES_LLM_MODEL="chat-fixture", OPENAI_API_KEY="parity-fixture",
                       HERMES_LLM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1")
            config = home / "config.yaml"
            config.write_text("model: chat-fixture\nagent: {reasoning_effort: low}\n", encoding="utf-8")

            def run(*args, expected=0):
                result = subprocess.run([binary, *args], env=env, text=True,
                                        capture_output=True, timeout=30)
                output = result.stdout + result.stderr
                assert result.returncode == expected, (args, output)
                return output

            listing = run("model")
            assert "chat-fixture (65.5K context)" in listing
            assert "text-embedding-3-small" not in listing
            for attempt in range(2):
                assert "FAIL" not in run("doctor", "--fix")
            run("cron", "create", "--name", "parity-smoke", "--reasoning-effort", "high",
                "every 2h", "report status")
            with sqlite3.connect(f"file:{home / 'cron.db'}?mode=ro", uri=True) as cron:
                job_id, pin = cron.execute("SELECT id, reasoning_effort FROM jobs").fetchone()
            assert pin == "high"
            run("cron", "run", job_id)
            assert efforts[-1] == "high"
            run("cron", "edit", job_id, "--reasoning-effort", "")
            run("cron", "run", job_id)
            assert efforts[-1] == "low"
            (managed / "config.yaml").write_text("display: {resume_display: full}\n", encoding="utf-8")
            before = config.read_bytes()
            refusal = run("config", "set", "display.resume_display", "off", expected=1)
            assert "managed by your administrator" in refusal and config.read_bytes() == before
            print("PASS catalog, doctor, cron pin and clear, managed write refusal")
        finally:
            server.shutdown()
            worker.join()
```

- For the PTY check, keep the same fixture alive and seed a saved prompt and reply with
  `hermes-agent chat --query 'parity question'`. Start `hermes-agent tui` in that home, choose the
  saved session through /resume, type a draft and press Ctrl+O, then dismiss, discard the draft and
  press Esc twice. Paste five lines. Expect a recap, retained draft under picker, rewind browser, and paste chip.
- During a fake turn, show todo and one owned process, then run /bg and verify the foreground remains selected.
  Check a cold restart and the three resume settings. A non-TTY query must still contain only the normal reply.
- Real accounts are needed for Nous/device login, Tool Gateway routing, connector linking and subscription
  inference. OS clipboard and permission checks need actual Windows, WSL or macOS. Use real browser credentials
  only in a disposable explicitly consented browser profile after the native export trust boundary is verified.
