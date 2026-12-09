# Unresolved gaps and coverage limits

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Status: **partial**. The workflow completed, but the completeness critic found concrete missing workflow owners, and several slices admit bodies they did not line-read. Treat the slice reports as accurate where they cite inspected `path:line` bodies, and treat the items below as the follow-up research list before migration design freezes.

## Consolidated unresolved items from synthesis

- CRITIC17: update pipeline ~50k kanban LSP goals/loops bots fan-out session_rules evals46 bootstrap-installer voice/wake-word no owner rows; duplication prompt-caching/pricing/SessionStore/approval/pool/compression no canonical owner; slices evidence=[] contradict notes unread bodies filename-only tests; complete=false
- Agent-core7: turn_recovery/overflow/truncation/empty_response/stop_gates/preflight/tool_executor/streaming tail transported bodies not line-opened
- Providers11: aux ~8k sync/async twins + per-provider quirks name-catalogued only
- Memory13: ~78 compression/context tests filename-level beyond opened heads
- Sessions6: import/export W13 not end-to-end; neighboring tests listed not opened
- Config16: plugin entry-point discovery least portable data-only; vault fill out of scope
- Skills5: hub adapters field maps interface-only; guard1215L corpus + usage/ledger public-fn only; skills_hub update/audit bodies beyond install
- Gateway8: matrix/signal/email/sms/teams/line/gchat/mattermost/irc/buzz/bluebubbles/photon/simplex/ntfy/raft/a2a/whatsapp_cloud Baileys JS contract-level only; authorities FIFO seams only
- Delegation15/Cron2: most tests listing/names; cron ~217 files topic-mapped not audited
- Browser10: launcher1231 cua mixins vision/history image_routing supervisor_frames sandbox/real_profile/lightpanda fal/xai/openrouter/deepinfra/krea speech internals partial
- MCP14: auth coordinator elicitation host-wire connectors middleware catalog unread
- Security12: detection sub-bodies backends full bodies pool core redact middle human_wait slash/clarify not line-opened no runtime tests
- CI1: scheduled workflows headers-only CODEOWNERS>80 desktop-bundled steps inventoried
- Observe9: status_report doc-only nemo-relay wheel Rust equiv unresolved
- Layout3: update custody Win ConPTY pm quarantine depth beyond notes

## Critic unresolved items

- Did not read all 32 retained handoff parts individually; relied on complete inline compact notes in prompt plus full index read (853 lines). If any retained part differs from inline text, that difference is missed.
- Docs-vs-impl audit sampled browser docs and model_tools shim only; the claimed 440-page docs tree was not systematically diffed against implementations.
- 21 plugin platform adapter bodies (matrix/signal/email/sms/teams/line/etc.) and other slice-admitted unread bodies were not opened; gap assessment for those mirrors the slices' own admissions.
- No code executed and no tests run (read-only); cited-line spot checks limited to ~10 anchors, so other inline citations in notes remain unverified.

## Process note

Every slice returned `complete=false` or contradicted its own structured fields: several structured `unresolved` lists were empty even where the notes admit unread bodies (see `docs/03-completeness-critic.md`). Inline `path:line` citations were spot-checked by the critic and found accurate, so the gaps are coverage and ownership gaps, not fabricated lines. No tests were run and no code was executed during research (read-only).

## Provenance notices

- layout-entrypoints-packaging: large submission retained at owner-result-ref:dedupe-fnv64:8021339f878e911b:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-3 in durable session storage / MSP subagent view; contents uninspected.
- agent-core-loop: large submission retained at owner-result-ref:dedupe-fnv64:8021389f878e999a:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-4 in durable session storage / MSP subagent view; contents uninspected.
- tools-registry-execution: large submission retained at owner-result-ref:dedupe-fnv64:8021399f878e9b4d:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-5 in durable session storage / MSP subagent view; contents uninspected.
- providers-models-streaming: large submission retained at owner-result-ref:dedupe-fnv64:8021369f878e9634:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-6 in durable session storage / MSP subagent view; contents uninspected.
- memory-context-prompt: large submission retained at owner-result-ref:dedupe-fnv64:8021379f878e97e7:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-7 in durable session storage / MSP subagent view; contents uninspected.
- sessions-state-persistence: large submission retained at owner-result-ref:dedupe-fnv64:80212c9f878e8536:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-8 in durable session storage / MSP subagent view; contents uninspected.
- config-env-secrets-setup: large submission retained at owner-result-ref:dedupe-fnv64:80212d9f878e86e9:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-9 in durable session storage / MSP subagent view; contents uninspected.
- skills-system: large submission retained at owner-result-ref:dedupe-fnv64:4702cf135746a8c3:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-10 in durable session storage / MSP subagent view; contents uninspected.
- gateway-platforms-messaging: large submission retained at owner-result-ref:dedupe-fnv64:4702ce135746a710:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-11 in durable session storage / MSP subagent view; contents uninspected.
- delegation-subagents-background: large submission retained at owner-result-ref:dedupe-fnv64:4702d1135746ac29:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-12 in durable session storage / MSP subagent view; contents uninspected.
- cron-scheduling-automation: large submission retained at owner-result-ref:dedupe-fnv64:4702d0135746aa76:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-13 in durable session storage / MSP subagent view; contents uninspected.
- browser-computer-media: large submission retained at owner-result-ref:dedupe-fnv64:4702d3135746af8f:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-14 in durable session storage / MSP subagent view; contents uninspected.
- mcp-plugins-hooks-extensions: large submission retained at owner-result-ref:dedupe-fnv64:4702d2135746addc:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-15 in durable session storage / MSP subagent view; contents uninspected.
- security-approvals-sandbox: large submission retained at owner-result-ref:dedupe-fnv64:4702d5135746b2f5:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-16 in durable session storage / MSP subagent view; contents uninspected.
- tests-ci-build-devflows: large submission retained at owner-result-ref:dedupe-fnv64:4702d4135746b142:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-17 in durable session storage / MSP subagent view; contents uninspected.
- observability-logging-docs: large submission retained at owner-result-ref:dedupe-fnv64:4702d7135746b65b:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-18 in durable session storage / MSP subagent view; contents uninspected.
- critic: large submission retained at owner-result-ref:dedupe-fnv64:2a41425fc36c334e:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:agent-19 in durable session storage / MSP subagent view; contents uninspected.
- synthesis-workflows: large submission retained at owner-result-ref:dedupe-fnv64:46f85d13573d9288:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-20 in durable session storage / MSP subagent view; contents uninspected.
- synthesis-building-blocks: large submission retained at owner-result-ref:dedupe-fnv64:46f85e13573d943b:runtime-tool-call:workflow-script-code-run-workflow-run-model-tool-call_01a25d17fbe5774488340f66864885a3:parallel-21 in durable session storage / MSP subagent view; contents uninspected.
