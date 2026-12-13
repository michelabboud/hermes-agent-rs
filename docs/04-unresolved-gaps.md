# Unresolved gaps and coverage limits

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Status: **research coverage substantially complete; port coverage is not** (2026-12-12 reconciliation: the tools slice catalogued surfaces by name and overstates completion — several tool and provider families remain unported or unregistered; see the reconciliation section below). The nine first-pass gap families and the deep bodies catalogued by name in pass one now have owning slice reports. Test bodies were sampled rather than line-read everywhere (each slice states its sampling), and the third-pass critic named a short list of production tails still unread. Those tails are recorded below instead of being silently absorbed.

## Closed since the first pass

### Gap families (pass two)

- `gap-update-pipeline` -> [docs/slices/17-gap-update-pipeline.md](slices/17-gap-update-pipeline.md)
- `gap-kanban` -> [docs/slices/18-gap-kanban.md](slices/18-gap-kanban.md) (research closed; port corrected at wave 12 — 15 `kanban_*` agent tools are registered over the real kernel in `crates/hermes-kanban` (`crates/hermes-tools/src/kanban_tools.rs:3422`); the kanban dashboard routes remain unported, see reconciliation)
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
- `deep-browser-media` -> [docs/slices/29-deep-browser-media.md](slices/29-deep-browser-media.md) (research closed; port corrected at wave 12 — `browser_exec`/`browser_cdp` are real and registered over a raw CDP client, and `browser_dialog`/`browser_vault` are registered with named refusals (`crates/hermes-tools/src/browser_exec.rs:404`); see reconciliation)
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

## Status note — 2026-12-13 (0.19.36)

The hardening pass after wave 12a closed defects in ported code. It ported no new upstream surface, so the lists below stand.
Deferred defects are in the [backlog](../BACKLOG.md).

## Reconciliation — 2026-12-12, updated for wave 12a (Rust HEAD `d9e561f`, 0.19.34, plus uncommitted wave-12a workers A/B/D/E)

Corrections applied above: the corrupt former-line-46 bullet (a session-log path presented as a gap item) is struck; the status line no longer claims tool-slice completion; `gap-kanban` and `deep-browser-media` parentheticals now state the corrected port status (kanban tools and browser tools registered); the GoalGate/GoalState dual-copy rows are marked stale-fixed on the Rust side (one canonical implementation); the `tui_gateway`/`ui-tui`, `web/`, `terminal_backends/`, and `speech/` top-level entries are narrowed (wire inventory owned but Ink frontend unported; built SPA served but TS source unported; local terminal real but remote refused; speech traits present but `text_to_speech` tool and most providers absent).

### Audit summary (final 1:1 audit; waves 11.1–11.6, then wave 12a)

The final audit verdict was NOT 1:1. Its findings were filed as B6 epics and landed wave by wave; the epic table below is reconstructed from those landing commits, which are the verifiable record in this tree. (Per-epic numeric finding counts from the audit itself are not carried in this tree and are not restated here.)

| Epic | Landed in | Scope in one line |
|---|---|---|
| B6-1/B6-2 | wave 11.1 (`9609c84`) | Stop silent/fake success; activate foundations (pool, registry, defaults) |
| B6-3/B6-4 | wave 11.2 (`3bc7d11`) | Tool families: kanban tools, web_extract, media gen, browser_exec, execute_code, delegate control, MCP turns |
| B6-5 | wave 11.3 (`8134489`) | Rich platform verbs; WhatsApp/Google-Chat adapters; api_server |
| B6-6 | wave 11.3 (`8134489`) | Dashboard tails: real handlers where backends exist, named 501s elsewhere |
| B6-7/B6-8 | wave 11.3 subset, completed in later waves | CLI long-tail and raw-dispatch verbs |
| B6-9 | wave 11.4 (`7208bcf`) | Depth: tui-gateway real turns, ACP fork/list/set_*, cron script/deliver/pins, kanban dry-run/caps, curator driver, delegate steer |
| B6-10/B6-11 | waves 11.5–11.6 (`e3690e4`, `5c44001`, `bc732f6`, `d9e561f`) | Hardening rounds; backup zip; pool wiring; delegate continue; curator consolidation fork |

Silent/fake-success stops fixed in wave 11.1: the CLI prescan no longer falls through to the prompt runner for unknown multiword commands; the tui-gateway production subcommand no longer starts an echo responder; the api_server default starter refuses by name (503) instead of echoing input; store schema upgrades apply real backfills or fail closed instead of stamp-bumping; `doctor` runs real checks instead of paths-only exit-0; dashboard silent subroutes became named 501 stubs and the toolset catalog lists only dispatchable tools. Wave-12a worker A additionally replaced the remaining dashboard fake surfaces with real handlers (listed under Corrected below).

MISSING groups carried forward as the standing live list (final-audit enumeration; counts not re-counted in this pass):

- Kanban dashboard routes (48 routes) — unported. Owner decision needed on scope.
- `dashboard_auth` routes (9) — unported. Owner decision needed.
- Webapp routes (3) — unported. Owner decision needed.
- Platform boot wiring (18) — not booted end-to-end. Owner decision needed.
- Installer pipeline — unported. Owner decision needed.
- PKCE-WIRE provider decision — which providers get a wired dashboard auth-code start handler. Owner decision needed (see Anthropic PKCE remainder below).

### Corrected — previously listed live, now landed (remainders named)

- `doctor` is no longer paths-only: `run_doctor` at `crates/hermes-cli/src/main.rs:12658` prints real PASS/FAIL/SKIP checks (`doctor_print_checks` at `:12642`) and exits 1 on any FAIL. PARTIAL remainder: `--fix` is a subset — directory structure and SOUL.md only (`doctor_fix` at `:12803`; flag help at `:3914`); every other upstream repair is reported unavailable. `--live` probes the configured endpoint for real (`:12994`); `--ack` persists advisory acknowledgements.
- Tui-gateway runs real turns: `prompt.submit` executes model turns through the shared unattended runner (wave 11.4). `EchoResponder` (`crates/hermes-tui-gateway/src/state.rs:71`) is a test-only seam, never served in production (`crates/hermes-tui-gateway/src/lib.rs:14`). Remainder: the Ink `ui-tui/` frontend itself remains unported (below).
- CLI argv tails are real/partial/named, not silent: unknown command heads refuse by name in the prescan and nothing runs; delivered heads dispatch for real (hooks, verify, skin, console, clipboard, journey, prompt-size, send, fallback, worktree, config migrate, lsp subset, pause/resume, monitoring, moa, portal, proxy); undelivered subverbs refuse by name. Wave-12a worker B also landed the chat flag grammar (`--worktree`, `--query-file`, `--format stream-json`, `--image`, `--run-budget`, `--source`) on the CLI surface. PARTIAL remainders: `--image`/`--source`/`--run-budget`/`--verbose`/`--quiet` refuse by name on the TUI surface; run-budget is a hard abort at 100% (upstream warns at 80% inside the agent loop); worktree branches from local HEAD and the tree is kept after the run.
- Kanban agent tools: 15 registered over the kernel (`register_kanban_tools_with_config` at `crates/hermes-tools/src/kanban_tools.rs:3422`, including `kanban_schedule` at `:787`). Kanban dry-run previews and board/task caps with named refusals are enforced (wave 11.4). Remainder: the 48 kanban dashboard routes above, and documented deviations at dispatch (non-default board slugs, project creates, relative workspaces refuse by name).
- Browser: `browser_exec` (goto, eval, text, screenshot, click, fill_input) and `browser_cdp` run over a minimal raw-CDP client and are registered (`crates/hermes-tools/src/browser_exec.rs:1`). `browser_dialog` and `browser_vault` are registered handlers that refuse by name — no Rust CDP dialog supervisor or credential-vault seam exists (`:404`, `:419`). Remainder: real-Chromium verification is a named residual.
- `web_extract` is real: SSRF-guarded fetch with per-hop redirect revalidation, byte-capped streaming reads, readable-text conversion; Tavily and Exa search backends implemented. Remainder (provider narrowing): PDF bodies and the remaining backends refuse by name.
- `image_generate`/`video_generate` are registered with provider narrowing: fal (queue submit/poll/download), DeepInfra sync images, and OpenAI images resolve keys from profile secrets/config. Remainder: krea/meta/openrouter/xai/nous and edit/extend operations refuse by name.
- `video_analyze` is implemented and registered when a vision-capable transport resolves (wave-12a worker E: `register_video_analyze` at `crates/hermes-tools/src/video_analyze.rs:222`, wired at `crates/hermes-agent/src/turn_factory.rs:3960`). Upstream sends the whole video as one base64 `video_url` part to the aux LLM — there is no ffmpeg frame sampling to mirror. PARTIAL remainders: registration reuses the resolved vision/main config (distinct `auxiliary.video.*` routing is not wired, and `AUXILIARY_VIDEO_MODEL` is not in the captured-env keys — follow-up hunk for the turn_factory owner); no toolset filtering exists, so the tool registers exactly when `vision_analyze` does.
- MCP turn wiring is live as a lazy proxy: registration stores config and registers one placeholder proxy per server; first call connects, handshakes, lists, and invokes (`crates/hermes-tools/src/mcp_tools.rs:37`, proxy at `:1115`). Remainder: HTTP/SSE/OAuth transports and server-initiated requests refuse by name.
- `execute_code` kernel is live: a persistent Python worker per registry with state across calls, timeout kill+respawn (`crates/hermes-tools/src/execute_code.rs:1`).
- Delegate live-control is real: bounded steer inbox drained between agent iterations, never mid-tool-call (`crates/hermes-agent/src/agent.rs:330`); continue phase 1 and 2 landed in wave 11.6 (stamped resume, CAS claim, endpoint/empty-transcript refusals).
- WhatsApp trio implemented: `whatsapp` bridge client, `whatsapp_cloud` (Meta Graph), and `google_chat` adapters in `crates/hermes-platforms/src/` (`whatsapp.rs`, `whatsapp_cloud.rs`, `google_chat.rs`; wave 11.3). Remainders: the bridge is operator-run; Google SA-token exchange/PubSub pull are named residuals.
- ACP `fork`/`list`/`set_*` done: `session/fork` duplicates a session through the store fork seam (`crates/hermes-acp/src/responder.rs:224`), `session/list` and `set_model`/`set_config_option` apply to session state (wave 11.4). Remainder: tool-call streaming seam limits.
- `PoolTransport`/`ProviderRegistry` wired: `ProviderRegistry::new()` preloads the bundled provider rows (wave 11.1), and pooled credentials build the turn transport in `make_transport_with_provider` (`crates/hermes-agent/src/turn_factory.rs:2965`, `PoolTransport::new` callers at `:3140` and `:3150`), with pool recording signals and strategies added in wave 11.6.
- Curator driver and consolidation live: idle-gated prune passes under the shared curator lock (`crates/hermes-daemon/src/curator_driver.rs:6`), and LLM consolidation runs in the daemon via the shared fork seam with a manual dashboard run endpoint (wave 11.6 batch 3, `d9e561f`).
- MiniMax card is real: `minimax`, `minimax-cn`, and `minimax-oauth` bundled rows carry the upstream base URLs and aux models (`crates/hermes-providers/src/bundled.rs:482`).
- Migration stamp-bump is gated-live: version-gated data migrations run inside the init transaction and the version is never stamped past a backfill that did not land (`crates/hermes-store/src/holder.rs:23`, `:1575`).
- Cron script/deliver lanes are real: script jobs execute confined with captured output; webhook and platform delivery settle honestly on failure; job model/provider pins are honored (wave 11.4). The monitor lane landed in wave 12a (worker B): `evaluate_monitor` at `crates/hermes-cron/src/scheduler.rs:453`, gated first in job assembly (`:2171`) with hash suppression, persist-before-turn, and honest failure booking; create/edit CLI flags (`--model/--provider/--pin/--script/--no-agent/--monitor-script/--monitor-url/--workdir/--interpreter`) are wired. PARTIAL remainders: `--reasoning-effort` remains a named refusal (no store column); `cron list` display does not yet render pin/monitor/workdir fields (lives in `tui.rs`, outside worker B's owned files); a tick-path monitor source failure books the attempt failed without the separate delivery-lane alert upstream sends.
- Anthropic PKCE (wave-12a worker D) is manual-paste, deliberately not loopback: upstream registers the fixed console callback and completes by pasted `code#state`, so the port adds `begin_pkce_manual` to the pkce engine (`crates/hermes-providers/src/oauth_pkce.rs:454`) and start/submit dashboard legs (`crates/hermes-daemon/src/dashboard_api_oauth.rs:2958`, `:3002`), saving `{accessToken, refreshToken, expiresAt}` to `<profile>/.anthropic_oauth.json`. PARTIAL remainders: no Rust reader of that file exists outside dashboard status yet (credential-pool seeding from the singleton is outside the landed files — integrator must confirm or add); the live Anthropic exchange is unverified against the real endpoint (tests use a loopback fake); exposing start/submit deviates from upstream's deliberate anthropic-external dashboard policy and needs owner confirmation.
- Dashboard fake surfaces fixed (wave-12a worker A): config defaults serve the real upstream defaults (`crates/hermes-daemon/src/dashboard_api.rs:741`); config issues validate for real (`:1603`, `:1666`); toolset config computes the real provider/readiness matrix (`crates/hermes-daemon/src/dashboard_api_ext.rs:2050`); toolset models serve the real FAL catalog for image/video and the exact upstream empty shape otherwise (`:2208`); the computer-use status endpoint probes the real `cua-driver` binary (`:2701` — endpoint only; the `computer_use` agent tool remains unported below); the backend-migration plan computes from own-profile files (`crates/hermes-daemon/src/dashboard_api_migrate.rs:485`); skills-hub sources read the real profile lock file (`crates/hermes-daemon/src/dashboard_api.rs:4754`); retired profiles refuse by name and clear on recreate (`:146`). Documented divergences: timezone validation probes system zoneinfo dirs (no zoneinfo module); the managed nous image catalog returns the honest no-models shape (no Rust union catalog); `hermes-media`/`hermes-pm` are not daemon dependencies, so FAL ids are ported tables and the PM registry read is a PATH probe.
- Backup zip-vs-snapshot divergence resolved: whole-home zip backup with Python exclusion walk, WAL-safe db snapshots, and retention landed in wave 11.6 batch 2 (`bc732f6`).
- Patch fuzzy matching is present: the file-write path carries the 9-strategy fuzzy matcher (`crates/hermes-tools/src/file_write.rs:10`). Removed from the live list on that evidence.
- Config ladder: `config migrate` runs the real ladder (wave 11.3). Remainder: the bare-form ladder edge is a named residual from that wave.

### Still live (confirmed current at wave 12a)

- **Messaging bots do not answer (checked in source 2026-12-13, 0.19.37).** The gateway gives every inbound platform message to
  `LoggingHandler` (`crates/hermes-daemon/src/serve.rs:45`), which writes a log line and runs no agent turn. It starts only
  WhatsApp (bridge), WhatsApp Cloud and Google Chat (`register_wave113_platforms`). The Telegram, Discord, Slack and Matrix
  crates are complete as libraries, but no other crate depends on them, so they are not in the binary. The other adapters in
  `crates/hermes-platforms` are not started either.
- Ink `ui-tui/` frontend unported (the tui-gateway backend is real; see Corrected).
- TTS: the `text_to_speech` tool is absent and most speech providers are unported; only the traits exist (`crates/hermes-media/src/tts.rs:93`, `crates/hermes-media/src/stt.rs:89`). No wave-12a worker landed TTS.
- `computer_use` agent tool unregistered/unported. The dashboard status endpoint is real (worker A, above) — that does not close the tool gap.
- Discord tools: no discord tool module exists in `crates/hermes-tools`; the discord adapter's rich verbs are platform-side only.
- `manage_connections` and the tool-catalog management surface: still absent (the toolset catalog now lists only dispatchable tools and refuses enabling others).
- `desktop_ui` suite unported.
- `tool_search` registration absent.
- `read_file` document extraction: the skeleton refuses binary/document files instead of extracting them (`crates/hermes-tools/src/file_read.rs:45`).
- Cron `--reasoning-effort` pin: named refusal, no store column (worker B remainder above).
- MISSING groups from the audit summary above: kanban dashboard routes, `dashboard_auth`, webapp, platform boot wiring, installer pipeline, PKCE-WIRE provider decision — all await owner decisions.
- Carried forward without wave-12a re-verification: managed-scope overlay; runtime token-refresh legs for Nous/xAI/Qwen (MiniMax card and Anthropic legs are corrected above; the refresh legs themselves were not re-inspected in this pass).
