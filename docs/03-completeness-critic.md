# Completeness critic findings

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

An independent critic agent was asked to falsify coverage after the 16 discovery slices. Its verdict: coverage is strong on inspected code but incomplete. The gaps below are the reason this documentation set is marked partial rather than complete.

## Critic summary

Falsified: concrete gaps exist, so complete=false. Largest missing workflow owners: hermes update pipeline (~50k lines), kanban dispatcher/worker lifecycle, LSP service, goals/loops, bots message_agent fan-out, session_rules package, evals harnesses, bootstrap-installer product workflow, live voice/wake-word. Duplication clusters: prompt caching, usage pricing, SessionStore routing, approval gate, credential pool, compression (providers/memory/observability/tools/security/gateway/agent-core overlaps without canonical owners). Strongest process finding: every slice's structured evidence=[] and unresolved=[] contradicts its notes, which admit unread bodies and filename-only test mapping. Spot-checked inline citations were accurate, so findings are coverage/ownership gaps, not fabricated lines.

## Evidence

- hermes_cli/update_cmd.py:1 - update pipeline dispatcher (_cmd_update_impl/_cmd_update_check + git plumbing); ~50 update_* modules totaling 50381 lines (update_cmd_fleet.py, update_custody.py 848L, update_handoff.py) have no owning workflow slice - layout covers only early-recovery, tests-ci only e2e-upgrade lanes
- hermes_cli/kanban_db_dispatch.py:124 - kanban dispatch/suppression and worker-exit classification; 30+ kanban modules (kanban_db.py 4170L, dispatch 2730L, swarm/decompose/PR-acceptance/respawn-guard, plugins/kanban) reduced to one inventory line in tools slice; no dispatcher/worker lifecycle workflow in any slice
- agent/lsp/manager.py:138 - LSPService (4466-line agent/lsp package); agent/turn_context.py:1002 forwards LSP verdicts to plugin-notice queue; no slice workflows LSP lifecycle/edit-check integration (config lists `lsp` key, layout one word)
- bots/dm_coordination.py:1 - message_agent fan-out/cancel coordination across 20 bots/ files (desktop, dm_delivery, live_delivery, roster_probe); tools slice one clause 'injected inline only', gateway covers bot-loop guard but not combined fan-out runner
- session_rules/__init__.py:1 - pure session-rules package shared by app and all storage backends (18 files; hosted_rooms.py:27, automation.py:30 GoalContract/GoalGate); no workflow owner in sessions/config/gateway slices
- hermes_cli/goals.py:298 - GoalContract (1911L) plus gateway/run_goals.py:35 GatewayGoalsMixin and hermes_cli/loops.py (809L); config slice lists goals/loops keys only; persistent goal-contract/gate/state loop across turns has no workflow anywhere
- agent/moa_loop.py:58 - MoA advisor loop with reference redaction (1628L + moa_trace.py); providers slice one clause ('moa facade dispatch'); no advisor-aggregation workflow
- speech/wake_word/listener.py:1 - live voice mode + wake-word listener (3220 lines speech/voice+wake_word, voice/live.py, voice/mode.py); browser-media covers TTS/STT tools, layout one 'wake word' cleanup clause; realtime voice-turn workflow missing
- evals/codebase_navigability/runtime_bench.py:90 - `import model_tools` falsifies tools-slice claim 'nothing in-repo imports it' (copied from model_tools.py:7 docstring); evals/ (343 files, 79 top entries) has no workflow owner and layout's '46 probe harnesses' count is unverified
- apps/bootstrap-installer/src-tauri/src/lib.rs:102 - Tauri installer commands (7910L Rust crate); layout inventory omits apps/bootstrap-installer and apps/shared entirely (desktop/docs only); installer product workflow uncovered, tests-ci covers cargo-test lane only
- apps/docs/content/en/user-guide/configuration.mdx:2370 - docs still classify removed `browser_navigate` as a current failure-tolerant tool while tools/browser_tool.py:9 is an 11-line frozen stub and only browser_exec registers; docs-vs-impl drift unflagged (api-server.md:386 correctly notes removal)
- agent/turn_recovery.py:241 - recover_before_classification (1979L file, route_classified_error:1805) admitted 'not line-read this pass' in agent-core s9 yet structured unresolved=[]; same pattern in browser (15 partial files), security, gateway UNRESOLVED, cron (~217 filename-only tests), mcp (auth coordinator unread) - every slice unresolved=[] contradicts its own notes
- agent/prompt_caching.py:471 - build_prompt_cache_plan specified twice (providers W10 and memory W13, plus agent-core cache-plan-last) with no designated canonical owner or cross-reference; duplicated TTL/marker rules can diverge
- agent/usage_pricing.py:67 - CanonicalUsage/pricing specified in both providers W8 and observability W7; gateway/session.py:864 SessionStore in both sessions W9 and gateway W5; approval/gate.py:1486 _command_guards in both tools sJ and security W1 - overlapping ownership without canonical-owner designation
- handoff-7cc542d47506d8d757c49c7debc5c10a826c60200c935904f233b51cec961dc8.txt:171 - all 16 prior results carry structured evidence=[] and unresolved=[] with data holding only read_file parts pointers (lines 170-207); inline path:line spot-checks accurate (tools/registry.py:129, agent/chat_completion_helpers.py:2618) but structured evidence contract unmet globally
- hermes_constants_scratch.py:1 - 26KB scratch-retention module at repo root absent from layout root inventory (likewise registration_lifecycle.py, lineage_adoption.py, process_identity.py, trajectory_compressor.py have no workflow owner); hermes_platform/AGENTS.md:3 machine-facts/resolver mandate (19 files) likewise inventory-only

## Unresolved

- Did not read all 32 retained handoff parts individually; relied on complete inline compact notes in prompt plus full index read (853 lines). If any retained part differs from inline text, that difference is missed.
- Docs-vs-impl audit sampled browser docs and model_tools shim only; the claimed 440-page docs tree was not systematically diffed against implementations.
- 21 plugin platform adapter bodies (matrix/signal/email/sms/teams/line/etc.) and other slice-admitted unread bodies were not opened; gap assessment for those mirrors the slices' own admissions.
- No code executed and no tests run (read-only); cited-line spot checks limited to ~10 anchors, so other inline citations in notes remain unverified.

## Addendum: second-pass critic

Handoff index read in full (2 pages); compact evidence notes used as prior-result bodies, individual 32 part files not all re-read verbatim - named as gap. Falsification spot-checks that HELD (not gaps): hermes_cli/update_cmd.py is 1984 lines; bootstrap lib.rs 254 lines; agent/turn_overflow.py:239 byte-scored 413; agent/lsp/edit_check.py:45 WRITE_BUDGET 0.08; hermes_cli/kanban_db.py:311/316 exit codes 75/78; test_update count 158, cron count 218, compression count 107 all wc-verified. Every slice self-reports complete=false with test-body sampling; combined with missed discord/slack/telegram adapters, unowned acp_adapter/pm/tui_gateway/api_server surfaces, and five undesignated canonical owners above, V1 closure is not established. No files written; no secret values printed.

## Addendum: third-pass critic

Critic verdict: complete=false. Production-body gaps (desktop renderer/main.ts remainder, pm cli/downloader/worker, telegram mixins, webhook family, ui-tui/web/terminal_backends/speech/persistence-authority) and admitted test sampling in all eight slices block complete=true. Seven owner questions answered in evidence/unresolved: five designatable (pricing, stores, compression layers, credential pool, approval; prompt caching designatable only as explicit 4-way split), GoalState/GoalGate dual copies remain unreconciled.
