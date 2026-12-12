# Unresolved gaps and coverage limits

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Status: **research coverage substantially complete; port coverage is not** (2026-12-12 reconciliation: the tools slice catalogued surfaces by name and overstates completion — several tool and provider families remain unported or unregistered; see the reconciliation section below). The nine first-pass gap families and the deep bodies catalogued by name in pass one now have owning slice reports. Test bodies were sampled rather than line-read everywhere (each slice states its sampling), and the third-pass critic named a short list of production tails still unread. Those tails are recorded below instead of being silently absorbed.

## Closed since the first pass

### Gap families (pass two)

- `gap-update-pipeline` -> [docs/slices/17-gap-update-pipeline.md](slices/17-gap-update-pipeline.md)
- `gap-kanban` -> [docs/slices/18-gap-kanban.md](slices/18-gap-kanban.md) (research closed; port status stale — the kanban kernel/dispatcher are real in `crates/hermes-kanban`, but the `kanban_*` agent tools, 13 in the audit count, are absent/unregistered; see reconciliation)
- `gap-lsp-service` -> [docs/slices/19-gap-lsp-service.md](slices/19-gap-lsp-service.md)
- `gap-goals-loops` -> [docs/slices/20-gap-goals-loops.md](slices/20-gap-goals-loops.md)
- `gap-bots-fanout` -> [docs/slices/21-gap-bots-fanout.md](slices/21-gap-bots-fanout.md)
- `gap-session-rules` -> [docs/slices/22-gap-session-rules.md](slices/22-gap-session-rules.md)
- `gap-evals` -> [docs/slices/23-gap-evals.md](slices/23-gap-evals.md)
- `gap-bootstrap-installer` -> [docs/slices/24-gap-bootstrap-installer.md](slices/24-gap-bootstrap-installer.md)
- `gap-live-voice` -> [docs/slices/25-gap-live-voice.md](slices/25-gap-live-voice.md)

### Deep bodies (pass two)

- `deep-agent-recovery` -> [docs/slices/26-deep-agent-recovery.md](slices/26-deep-agent-recovery.md)
- `deep-providers-aux` -> [docs/slices/27-deep-providers-aux.md](slices/27-deep-providers-aux.md)
- `deep-gateway-platforms` -> [docs/slices/28-deep-gateway-platforms.md](slices/28-deep-gateway-platforms.md)
- `deep-browser-media` -> [docs/slices/29-deep-browser-media.md](slices/29-deep-browser-media.md) (research closed; port status stale — the browser live surface beyond `connect` is unported (`crates/hermes-browser/src/live.rs:136` is connect-only) and `browser_*` tools are unregistered; see reconciliation)
- `deep-mcp-security` -> [docs/slices/30-deep-mcp-security.md](slices/30-deep-mcp-security.md)
- `deep-skills-config-sessions` -> [docs/slices/31-deep-skills-config-sessions.md](slices/31-deep-skills-config-sessions.md)
- `deep-tests-ci-observability` -> [docs/slices/32-deep-tests-ci-observability.md](slices/32-deep-tests-ci-observability.md)

### Remainder surfaces (pass three)

- `deep-discord-adapter` -> [docs/slices/33-deep-discord-adapter.md](slices/33-deep-discord-adapter.md)
- `deep-slack-adapter` -> [docs/slices/34-deep-slack-adapter.md](slices/34-deep-slack-adapter.md)
- `deep-telegram-adapter` -> [docs/slices/35-deep-telegram-adapter.md](slices/35-deep-telegram-adapter.md)
- `deep-acp-adapter` -> [docs/slices/36-deep-acp-adapter.md](slices/36-deep-acp-adapter.md)
- `deep-pm-package` -> [docs/slices/37-deep-pm-package.md](slices/37-deep-pm-package.md)
- `deep-tui-gateway` -> [docs/slices/38-deep-tui-gateway.md](slices/38-deep-tui-gateway.md)
- `deep-gateway-core-api` -> [docs/slices/39-deep-gateway-core-api.md](slices/39-deep-gateway-core-api.md)
- `deep-desktop-shared` -> [docs/slices/40-deep-desktop-shared.md](slices/40-deep-desktop-shared.md)

Canonical-owner designations for the duplicated areas (prompt caching, usage pricing, session stores, compression, credential pool, GoalState/GoalGate copies, approval gate/floors) are in the supplements to `docs/02-building-blocks-and-rust-map.md`.

## Remaining gaps (third-pass critic)

- agent/prompt_caching.py:471 - build_prompt_cache_plan is the breakpoint planner; agent/prompt_caching.py:208 effective_cache_ttl owns TTL choice; prompt caching has no single file owner
- agent/agent_runtime_helpers.py:1294 - anthropic_prompt_cache_policy decides cache enablement/layout (consumed agent/route_binding.py:131); second prompt-cache site
- agent/prompt_cache_clock.py:13 - clock owns warm-window/TTL accounting from cache_control markers and prompt_cache_retention tiers; third site, distinct from planner
- agent/prompt_cache_lifecycle/__init__.py:1 - lifecycle package (warmer/economics/edge/tier/replay/divergence/in_flight) owns active warming; fourth site; agent/turn_request_assembly.py:113 only consumes build_prompt_cache_plan
- agent/usage_pricing.py:112 - PricingEntry is canonical price record; agent/usage_pricing.py:645 get_pricing_entry resolves it; agent/usage_pricing.py:801 estimate_usage_cost computes cost; canonical pricing owner designatable here
- agent/model_metadata.py:865 - _extract_pricing plus agent/model_metadata.py:841 token-rate units are feeder site 2 normalizing provider payloads into pricing dicts
- agent/models_dev.py:73 - has_cost_data and agent/models_dev.py:1126 _cost are feeder site 3 (models.dev snapshot); agents/insights.py:13 and agent/empty_response_guard.py normalized-usage path both delegate to usage_pricing, confirming single calculator
- persistence/sqlite/_backend.py:321 - SQLiteStore is one per-profile handle with repositories and aio view; canonical storage handle
- hermes_state.py:196 - _SessionDB docstring states it forwards every method to the handle repositories over open_persistence/open_persistence_reader; legacy compat adapter, not parallel storage
- gateway/session.py:864 - SessionStore is gateway routing index plus transcripts via storage interface with legacy JSONL fallback; layer above SQLiteStore, not a second database
- agent/context_compressor.py:2056 - ContextCompressor (ContextEngine, prune/protect/summarize mechanics) is compression mechanics owner
- agent/conversation_compression.py:3897 - compress_context orchestrates attempts and SQLite session split with cooldown/force/bypass semantics; agent/compression_facade.py:231 _compress_context is host timeout/fence wrapper; three-layer split designatable, neither class nor function alone is the whole owner
- agent/credential_pool.py:212 - PooledCredential in 2856-line main file; satellites credential_pool_admin.py (186), credential_pool_selection.py (587), credential_pool_model_cooldowns.py (316), credential_pool_plugin.py (236), credential_pool_errors.py (144), credential_pool_bound_refresh.py (92), credential_pool_timestamps.py (48) complete the claimed 8-file split exactly
- hermes_cli/goals.py:355 - GoalGate and hermes_cli/goals.py:530 GoalState carry subgoals, transport-failure counter and wait barrier fields; live callers import from hermes_cli.goals (e.g. tui_gateway/prompt_turn.py:91, gateway/run_busy.py:462). (2026-12-12: on the Rust side this pair is resolved — one canonical implementation; see next bullet.)
- session_rules/automation.py:52 - second GoalGate and session_rules/automation.py:88 second GoalState mirror the hermes_cli shapes minus newer fields; persistence/sqlite/workers/_compression.py:19 imports the session_rules copy, so dual-copy drift is real in Python and no single-copy canonical designation is safe without migration. (2026-12-12 stale-fixed for Rust: single `GoalGate` definition at `crates/hermes-session-rules/src/automation.rs:99`, canonical `GoalState` at `crates/hermes-goals/src/goal_state.rs:139` (doc lines 1-12), with `hermes-goals` importing the one `GoalGate` (`crates/hermes-goals/src/gates.rs:33`); the session-rules `GoalState` remains only as the imported legacy codec copy.)
- approval/gate.py:1456 - _floor_verdict plus check_all_command_guards in gate.py orchestrate the verdict; approval/floors.py:1 docstring defines pre-gate floors running before yolo/mode-off; approval/detection/ holds 19 parser modules (patterns, shell_tokens, quoted_args, etc.); gate/floors/detection split designatable as orchestrator/floor-rules/parsers
- plugins/platforms/discord/adapter.py:1 - discord slice line-read claim is body-backed in notes but submitted compact object carries sparse line anchors; adapter_media/recovery/standalone splits correctly displace adapter-only claims
- tui_gateway/contracts/registry.py:61 - registry counts (268 legacy/59 canonical/20 server requests/80 events) cited by tui slice; wire surface itself not independently re-verified here. (2026-12-12: partially stale — the wire inventory is now owned in Rust at `crates/hermes-tui-gateway/src/inventory.rs` (`CANONICAL_METHODS:12`, `LEGACY_METHODS:74`, `SERVER_REQUEST_METHODS:345`); the Ink `ui-tui/` frontend itself is not ported.)
- gateway/platforms/api_server.py:1 - api_server slice is the best-anchored prior result (base.py and api_server satellites line-read); its own unresolved list correctly names webhook family and session_api_turn/bot bodies outside its boundary
- TOP-LEVEL UNOWNED (no prior scope statement names them; existence verified by directory inventory): ui-tui/ (680 files, separate TUI frontend vs tui_gateway backend), web/ (297 files dashboard frontend), terminal_backends/ (50 files: docker/modal/ssh/daytona/vercel/local envs; at most implied by tools), speech/ (37 files synthesis/transcription/wake_word beyond live-voice slice), persistence/authority+conversation+workers subtrees (182 files; sessions label does not clearly own authority/worker bodies), hermes_platform/host+resolver (GPU/platform facts, 25 files), hermes_agent/compat (7 files), apps/docs (Next.js docs site) and apps/bootstrap-installer/src-tauri (bootstrap installer label plausibly covers it but Tauri/Rust body ownership unproven), scripts/ (391 files), .github/ workflows (105 files), docker/ + nix/ packaging, utils/ (11 files), locales/ (35), plugin-catalog/ + contributors/ + optional-skills/ data corpora (818-3463 files each), root state modules hermes_state_registry.py/hermes_state_loop_guard.py/session_rescue.py/session_retention.py/trajectory_compressor.py/batch_runner.py. (2026-12-12 narrowing: `ui-tui/` — gateway backend ported, Ink frontend not ported; `web/` — built SPA served from `web-dist` (`crates/hermes-daemon/src/http.rs:129`), TypeScript source not ported; `terminal_backends/` — local backend is real, remote backends (docker/modal/ssh/daytona/vercel) refused/unported; `speech/` — traits exist (`crates/hermes-media/src/tts.rs:93`, `crates/hermes-media/src/stt.rs:89`, `crates/hermes-voice`), but the `text_to_speech` tool and most providers are absent.)
- PRODUCTION BODIES ADMITTED UNREAD inside owned slices: apps/desktop/electron/main.ts remainder beyond cited windows (17497-line monolith), entire apps/desktop/src renderer (~5026 files) and global.d.ts, apps/shared json-rpc-channel/gateway partial reads, gateway-client partial, gateway-contract.generated.ts unread; pm cli.py/downloader.py/worker.py/receipt.py/plugin_declarations.py/plugin_eviction.py and partial package/filesystem/store/workspace bodies; telegram held-inbound/topic/polling/media-flood/vault/ingress mixins and telegram_network/standalone/rich_parts/markdown/chunking bodies; tui_gateway sampled read with resume outline only (2026-12-12: the Rust wire inventory now exists — see the registry bullet above — but the `ui-tui/` Ink frontend remains unported); gateway webhook family (webhook.py/webhook_ingress/webhook_delivery/webhook_filters/webhook_coalesce/webhook_mcp_events/msgraph_webhook) and gateway/session_api_turn.py/session_bot.py/bots delivery/hosted_room bodies referenced but not line-read
- TEST-BODY SAMPLING (honest statements present in every slice; bodies indexed/sampled not line-read): discord 84 files, slack ~45 focused files plus test_slack.py bodies beyond headers, telegram 55 files, acp_adapter ~79 files, pm ALL tests/pm bodies plus conftest/fixtures unread, tui_gateway 448 files none body-read, gateway-core primary owners test_platform_base.py/test_api_server.py/test_api_server_runs.py named but not line-read, desktop 433 electron + 2200 colocated + 146 e2e files inventoried only, shared 27 test files unread (2026-12-12: for `tui_gateway` this is partially stale — the wire method inventory is now owned in Rust, `crates/hermes-tui-gateway/src/inventory.rs`; the `ui-tui/` Ink frontend test bodies remain unported)
- LINE-EVIDENCE GAPS: compact submitted objects for discord/slack/telegram/pm/tui/desktop carry workflow claims in notes prose with few verifiable path:line anchors (telegram note explicitly defers detail to an evidence array absent from compact form; pm and tui notes cite almost no lines); claims resting solely on those notes (exact retry numbers, gate orderings, counts such as 268 METHODS) remain prior-result assertions, not independently inspected evidence here
- CANONICAL-OWNER VERDICTS: prompt caching = 4-way split designatable (planner prompt_caching.py, enablement agent_runtime_helpers.py, warmth prompt_cache_clock.py, warming prompt_cache_lifecycle) but no single owner; usage pricing = single calculator usage_pricing.py with model_metadata.py and models_dev.py feeders, designatable; SessionStore/SQLiteStore/_SessionDB = layered designatable (SQLiteStore storage, _SessionDB compat shim, SessionStore routing); compression = layered designatable (ContextCompressor mechanics, compress_context orchestration, compression_facade host wrapper); credential pool = 8-file split confirmed; GoalState/GoalGate = NOT designatable to one copy in Python (hermes_cli live + session_rules persistence mirror with field drift; 2026-12-12: resolved on the Rust side to one canonical implementation — see the GoalGate bullets above); approval = gate/floors/detection split designatable

## Standing limits

- Test bodies: sampled or inventoried in most slices, fully line-read only where a slice says so. Treat uncovered test behavior as unverified.
- No code was executed and no tests were run in any pass (read-only research). Spot-checked citations held in every pass.
- The first-pass gap list this document replaced is preserved in git history at commit `7a2e4b9`.

## Reconciliation — 2026-12-12 (B6-11, against Rust HEAD `dfb0481`)

Corrections applied above: the corrupt former-line-46 bullet (a session-log path presented as a gap item) is struck; the status line no longer claims tool-slice completion; `gap-kanban` and `deep-browser-media` are marked research-closed but port-stale; the GoalGate/GoalState dual-copy rows are marked stale-fixed on the Rust side (one canonical implementation); the `tui_gateway`/`ui-tui`, `web/`, `terminal_backends/`, and `speech/` top-level entries are narrowed (wire inventory owned but Ink frontend unported; built SPA served but TS source unported; local terminal real but remote refused; speech traits present but `text_to_speech` tool and most providers absent).

### Live gaps not previously listed

Verified live at HEAD `dfb0481` (wave 11.1 fixes for these are not yet in this tree, so they are listed as live, not as fixed):

- `doctor` paths-only exit-0: `run_doctor` at `crates/hermes-cli/src/main.rs:8825` prints only profile paths (`:8835`-`:8839`) and returns `ExitCode::SUCCESS` (`:8850`) unless `--fix`/`--live` fail.
- tui-gateway echo wiring: the CLI runs the gateway with `AppState::with_echo()` at `crates/hermes-cli/src/main.rs:14964` (`EchoResponder` at `crates/hermes-tui-gateway/src/state.rs:57`).

Audit findings not listed anywhere above, still live:

- Entire CLI argv tails: silent command tops plus refused tails (summarized in the audit).
- Backup zip-vs-snapshot divergence.
- `web_extract`, `x_search`, video, and image tools and their providers.
- `browser_*` tools and browser providers.
- `computer_use` registration.
- Discord tools.
- `manage_connections` and the tool catalog surface.
- `desktop_ui` suite.
- `tool_search` registration.
- MCP turn wiring.
- `execute_code` kernel.
- Delegate live-control.
- Patch fuzzy matching.
- `read_file` extraction.
- Dashboard silent subroutes (audit-enumerated; distinct from the honest-501 stub groups in `crates/hermes-daemon/src/dashboard_api_stubs.rs`).
- `whatsapp`, `whatsapp_cloud`, and `google_chat` platform absence.
- Cron script/monitor/deliver lanes plus pinned fields.
- ACP `fork`/`list`/`set_*`.
- Kanban dry-run and caps.
- Curator idle auto-run.
- Managed-scope overlay.
- Config ladder unwired.
- Runtime token refresh gaps (Nous/xAI/Qwen/MiniMax/Anthropic).
- MiniMax card mismatch.

Activation state (wave 11.1 wiring in flight; phrase per audit):

- `PoolTransport`/`ProviderRegistry`/PKCE zero-caller activation: activation landed or pending — see code. (At verification HEAD, `PoolTransport` at `crates/hermes-providers/src/pool.rs:130` still has no caller outside its own crate.)
- Migration stamp-bump: activation landed or pending — see code. (Stamp code present at `crates/hermes-store/src/holder.rs:1604`.)
