# Method and coverage

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

## Method

This documentation set was produced by one Muse workflow run with maximum fan-out:

- 16 parallel discovery agents, one per subsystem slice, each required to open every implementation and test body it cited (`path:line` evidence only; search hits were not evidence).
- 1 completeness critic agent instructed to falsify coverage.
- 2 synthesis agents: one catalogue of all workflows, one building-block inventory with a Rust mapping.
- All agents were read-only. Secret values were never printed; configuration keys are named only.

## Coverage by slice

| # | Slice | Report | Characters |
|---|---|---|---|
| 1 | `layout-entrypoints-packaging` | [docs/slices/01-layout-entrypoints-packaging.md](slices/01-layout-entrypoints-packaging.md) | 14,565 |
| 2 | `agent-core-loop` | [docs/slices/02-agent-core-loop.md](slices/02-agent-core-loop.md) | 11,548 |
| 3 | `tools-registry-execution` | [docs/slices/03-tools-registry-execution.md](slices/03-tools-registry-execution.md) | 31,434 |
| 4 | `providers-models-streaming` | [docs/slices/04-providers-models-streaming.md](slices/04-providers-models-streaming.md) | 17,467 |
| 5 | `memory-context-prompt` | [docs/slices/05-memory-context-prompt.md](slices/05-memory-context-prompt.md) | 11,460 |
| 6 | `sessions-state-persistence` | [docs/slices/06-sessions-state-persistence.md](slices/06-sessions-state-persistence.md) | 23,482 |
| 7 | `config-env-secrets-setup` | [docs/slices/07-config-env-secrets-setup.md](slices/07-config-env-secrets-setup.md) | 20,363 |
| 8 | `skills-system` | [docs/slices/08-skills-system.md](slices/08-skills-system.md) | 30,508 |
| 9 | `gateway-platforms-messaging` | [docs/slices/09-gateway-platforms-messaging.md](slices/09-gateway-platforms-messaging.md) | 23,364 |
| 10 | `delegation-subagents-background` | [docs/slices/10-delegation-subagents-background.md](slices/10-delegation-subagents-background.md) | 8,152 |
| 11 | `cron-scheduling-automation` | [docs/slices/11-cron-scheduling-automation.md](slices/11-cron-scheduling-automation.md) | 23,825 |
| 12 | `browser-computer-media` | [docs/slices/12-browser-computer-media.md](slices/12-browser-computer-media.md) | 25,547 |
| 13 | `mcp-plugins-hooks-extensions` | [docs/slices/13-mcp-plugins-hooks-extensions.md](slices/13-mcp-plugins-hooks-extensions.md) | 11,231 |
| 14 | `security-approvals-sandbox` | [docs/slices/14-security-approvals-sandbox.md](slices/14-security-approvals-sandbox.md) | 12,598 |
| 15 | `tests-ci-build-devflows` | [docs/slices/15-tests-ci-build-devflows.md](slices/15-tests-ci-build-devflows.md) | 32,109 |
| 16 | `observability-logging-docs` | [docs/slices/16-observability-logging-docs.md](slices/16-observability-logging-docs.md) | 14,762 |

## Honest status

The run status is **partial**, not complete. The critic found entire workflow families with no owning slice (see `docs/03-completeness-critic.md` and `docs/04-unresolved-gaps.md`): the `hermes update` pipeline, kanban dispatch and worker lifecycle, the LSP service, goals and loops, bot fan-out coordination, the `session_rules` package, eval harnesses, the bootstrap installer product, and live voice and wake-word. Several slices also admit deep bodies they catalogued by name rather than line-reading. The next research pass should assign owners to those families before the Rust design is frozen.

## Second and third passes

Two further workflow passes closed the first-pass gaps. Pass two ran 16 agents: 9 gap families (update pipeline, kanban, LSP, goals/loops, bots fan-out, session_rules, evals, bootstrap installer, live voice) plus 7 deep-body slices line-reading bodies the first pass only catalogued, a critic, and 2 syntheses. Pass three ran 8 remainder agents (discord, slack, telegram adapters, acp_adapter, pm package, tui_gateway, gateway core/api_server, desktop/shared), a critic, and 2 syntheses. All passes were read-only with the same evidence rules.

| # | Slice | Report characters |
|---|---|---|
| 17 | `gap-update-pipeline` | 8,796 |
| 18 | `gap-kanban` | 6,119 |
| 19 | `gap-lsp-service` | 5,423 |
| 20 | `gap-goals-loops` | 12,446 |
| 21 | `gap-bots-fanout` | 14,061 |
| 22 | `gap-session-rules` | 18,973 |
| 23 | `gap-evals` | 8,043 |
| 24 | `gap-bootstrap-installer` | 9,703 |
| 25 | `gap-live-voice` | 11,616 |
| 26 | `deep-agent-recovery` | 1,863 |
| 27 | `deep-providers-aux` | 21,256 |
| 28 | `deep-gateway-platforms` | 5,048 |
| 29 | `deep-browser-media` | 14,238 |
| 30 | `deep-mcp-security` | 2,302 |
| 31 | `deep-skills-config-sessions` | 21,255 |
| 32 | `deep-tests-ci-observability` | 14,784 |
| 33 | `deep-discord-adapter` | 7,785 |
| 34 | `deep-slack-adapter` | 19,673 |
| 35 | `deep-telegram-adapter` | 1,632 |
| 36 | `deep-acp-adapter` | 15,003 |
| 37 | `deep-pm-package` | 8,808 |
| 38 | `deep-tui-gateway` | 8,526 |
| 39 | `deep-gateway-core-api` | 17,684 |
| 40 | `deep-desktop-shared` | 9,918 |

## Crate-selection and swarm-plan pass

A fourth workflow pass selected latest-stable crates per need (versions verified on crates.io, 2026-12-10; rate-limited checks marked UNVERIFIED-429) and designed the phased swarm port plan. Its 13 slice reports live in `docs/crates/` (41-53); syntheses are [crate matrix](05-crate-matrix.md) and [swarm port plan](06-rust-swarm-port-plan.md). User constraints encoded in every prompt: never use a database that is not yours, and troll for all port mapping and leasing.

| 41 | `crates-foundation` | 3,400 |
| 42 | `crates-cli-repl-tui` | 3,875 |
| 43 | `crates-persistence` | 9,754 |
| 44 | `crates-providers` | 4,167 |
| 45 | `crates-agent-core` | 4,781 |
| 46 | `crates-tools-terminal` | 4,729 |
| 47 | `crates-gateway-heavy-adapters` | 6,635 |
| 48 | `crates-gateway-light-web` | 9,222 |
| 49 | `crates-mcp-plugins-skills` | 6,703 |
| 50 | `crates-security-secrets` | 6,478 |
| 51 | `crates-cron-delegation-browser` | 6,652 |
| 52 | `crates-update-daemon-ci` | 8,868 |
| 53 | `swarm-plan-architect` | 28,552 |
