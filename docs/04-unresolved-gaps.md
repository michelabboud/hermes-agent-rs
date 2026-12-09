# Unresolved gaps and coverage limits

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Status: **substantially complete, with named tails remaining**. The nine first-pass gap families and the deep bodies catalogued by name in pass one now have owning slice reports. Test bodies were sampled rather than line-read everywhere (each slice states its sampling), and the third-pass critic named a short list of production tails still unread. Those tails are recorded below instead of being silently absorbed.

## Closed since the first pass

### Gap families (pass two)

- `gap-update-pipeline` -> [docs/slices/17-gap-update-pipeline.md](slices/17-gap-update-pipeline.md)
- `gap-kanban` -> [docs/slices/18-gap-kanban.md](slices/18-gap-kanban.md)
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
- `deep-browser-media` -> [docs/slices/29-deep-browser-media.md](slices/29-deep-browser-media.md)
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

- /home/michel/.local/share/muse/sessions/2026/12/10/01a25cd7-608d-7c32-bb6c-8ba6c57ba886/tool-outputs/workflow-results/handoff-431eb6cc6818416fa07e9430317d9aed3cf20e740db181389875f667d1be5daa-28866bd33d49389291a28e52b9db35f062b300e64ad6aef3bff804f336a2c576.txt:1 - prior-results index read in full (425 lines); compact inline notes for results 1-8 used as evidence base, retained parts duplicate inline notes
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
- hermes_cli/goals.py:355 - GoalGate and hermes_cli/goals.py:530 GoalState carry subgoals, transport-failure counter and wait barrier fields; live callers import from hermes_cli.goals (e.g. tui_gateway/prompt_turn.py:91, gateway/run_busy.py:462)
- session_rules/automation.py:52 - second GoalGate and session_rules/automation.py:88 second GoalState mirror the hermes_cli shapes minus newer fields; persistence/sqlite/workers/_compression.py:19 imports the session_rules copy, so dual-copy drift is real and no single-copy canonical designation is safe without migration
- approval/gate.py:1456 - _floor_verdict plus check_all_command_guards in gate.py orchestrate the verdict; approval/floors.py:1 docstring defines pre-gate floors running before yolo/mode-off; approval/detection/ holds 19 parser modules (patterns, shell_tokens, quoted_args, etc.); gate/floors/detection split designatable as orchestrator/floor-rules/parsers
- plugins/platforms/discord/adapter.py:1 - discord slice line-read claim is body-backed in notes but submitted compact object carries sparse line anchors; adapter_media/recovery/standalone splits correctly displace adapter-only claims
- tui_gateway/contracts/registry.py:61 - registry counts (268 legacy/59 canonical/20 server requests/80 events) cited by tui slice; wire surface itself not independently re-verified here
- gateway/platforms/api_server.py:1 - api_server slice is the best-anchored prior result (base.py and api_server satellites line-read); its own unresolved list correctly names webhook family and session_api_turn/bot bodies outside its boundary
- TOP-LEVEL UNOWNED (no prior scope statement names them; existence verified by directory inventory): ui-tui/ (680 files, separate TUI frontend vs tui_gateway backend), web/ (297 files dashboard frontend), terminal_backends/ (50 files: docker/modal/ssh/daytona/vercel/local envs; at most implied by tools), speech/ (37 files synthesis/transcription/wake_word beyond live-voice slice), persistence/authority+conversation+workers subtrees (182 files; sessions label does not clearly own authority/worker bodies), hermes_platform/host+resolver (GPU/platform facts, 25 files), hermes_agent/compat (7 files), apps/docs (Next.js docs site) and apps/bootstrap-installer/src-tauri (bootstrap installer label plausibly covers it but Tauri/Rust body ownership unproven), scripts/ (391 files), .github/ workflows (105 files), docker/ + nix/ packaging, utils/ (11 files), locales/ (35), plugin-catalog/ + contributors/ + optional-skills/ data corpora (818-3463 files each), root state modules hermes_state_registry.py/hermes_state_loop_guard.py/session_rescue.py/session_retention.py/trajectory_compressor.py/batch_runner.py
- PRODUCTION BODIES ADMITTED UNREAD inside owned slices: apps/desktop/electron/main.ts remainder beyond cited windows (17497-line monolith), entire apps/desktop/src renderer (~5026 files) and global.d.ts, apps/shared json-rpc-channel/gateway partial reads, gateway-client partial, gateway-contract.generated.ts unread; pm cli.py/downloader.py/worker.py/receipt.py/plugin_declarations.py/plugin_eviction.py and partial package/filesystem/store/workspace bodies; telegram held-inbound/topic/polling/media-flood/vault/ingress mixins and telegram_network/standalone/rich_parts/markdown/chunking bodies; tui_gateway sampled read with resume outline only; gateway webhook family (webhook.py/webhook_ingress/webhook_delivery/webhook_filters/webhook_coalesce/webhook_mcp_events/msgraph_webhook) and gateway/session_api_turn.py/session_bot.py/bots delivery/hosted_room bodies referenced but not line-read
- TEST-BODY SAMPLING (honest statements present in every slice; bodies indexed/sampled not line-read): discord 84 files, slack ~45 focused files plus test_slack.py bodies beyond headers, telegram 55 files, acp_adapter ~79 files, pm ALL tests/pm bodies plus conftest/fixtures unread, tui_gateway 448 files none body-read, gateway-core primary owners test_platform_base.py/test_api_server.py/test_api_server_runs.py named but not line-read, desktop 433 electron + 2200 colocated + 146 e2e files inventoried only, shared 27 test files unread
- LINE-EVIDENCE GAPS: compact submitted objects for discord/slack/telegram/pm/tui/desktop carry workflow claims in notes prose with few verifiable path:line anchors (telegram note explicitly defers detail to an evidence array absent from compact form; pm and tui notes cite almost no lines); claims resting solely on those notes (exact retry numbers, gate orderings, counts such as 268 METHODS) remain prior-result assertions, not independently inspected evidence here
- CANONICAL-OWNER VERDICTS: prompt caching = 4-way split designatable (planner prompt_caching.py, enablement agent_runtime_helpers.py, warmth prompt_cache_clock.py, warming prompt_cache_lifecycle) but no single owner; usage pricing = single calculator usage_pricing.py with model_metadata.py and models_dev.py feeders, designatable; SessionStore/SQLiteStore/_SessionDB = layered designatable (SQLiteStore storage, _SessionDB compat shim, SessionStore routing); compression = layered designatable (ContextCompressor mechanics, compress_context orchestration, compression_facade host wrapper); credential pool = 8-file split confirmed; GoalState/GoalGate = NOT designatable to one copy (hermes_cli live + session_rules persistence mirror with field drift); approval = gate/floors/detection split designatable

## Standing limits

- Test bodies: sampled or inventoried in most slices, fully line-read only where a slice says so. Treat uncovered test behavior as unverified.
- No code was executed and no tests were run in any pass (read-only research). Spot-checked citations held in every pass.
- The first-pass gap list this document replaced is preserved in git history at commit `7a2e4b9`.
