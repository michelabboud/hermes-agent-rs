# Workflow index

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Section map of `docs/01-workflow-catalogue.md` with the opening of each section. Section A lists numbered workflows; later sections are dense catalogue paragraphs. Open the catalogue for owners, state, outputs, and error paths, and the slice reports for full steps.

### A STARTUP / ONBOARDING / ENTRYPOINTS

1 hermes cold start (hermes_cli/main.py): binary/launcher -> bootstrap, early-recovery restore+re-exec, console suppress, HERMES_HOME normalize, watchdog arm if gateway+run argv, fast --version, main() title/truststore/sweep/PM warn-only, f ...


### B CONFIG / SECRETS / SETUP

Home+skeleton 0700 SOUL seed; Load sig-cache deep-merge ${} expand managed-last last-good; .env publish layered peel/ASCII-sweep backend-first SystemExit; Scoped secrets task-local fail-closed UnscopedSecretError multiplex sibling-never; Sa ...


### C INTERACTIVE TURN CORE

Turn lifecycle turn_facade:41->conversation_loop:1812 one user turn: build_turn_context persist-user-before-call veto/compaction/prefetch -> outer budget loop begin/prepare/assemble/preflight -> inner API retries -> restarts refund -> norma ...


### D PROVIDERS / FAILOVER / STREAMING

Discovery registry profiles/base.py; Runtime+auth ladder; Pool rotation strategies/cooldowns save-before-release DEAD-on-savefail; Anthropic auth styles betas; Bedrock boto chain SigV4; Request build 4 wires quirks tables; Streaming stale b ...


### E SESSIONS / PERSISTENCE

One door persistence_assembly open/reader refcounted sqlite state.db SCHEMA35 FTS3. Open holder BEGIN IMMEDIATE jitter ro-pool WAL/OFD0600 quarantine repair. Create lazy upsert parent-fill routing-compression-only. Append batch dedupe repai ...


### F MEMORY / CONTEXT / PROMPT

Prompt tiers stable/context/volatile build+epoch refresh. Recall post-compaction sidecar clean-row-unchanged scrubber. Sync worker queue shutdown5s. Builtin MEMORY/USER delimiter2200/1375 frozen snapshot gate stage lock atomic TERMINAL cap. ...


### G TOOLS REGISTRY/EXECUTION

Discovery import-side-effect 38 modules skip-log AST guard; Register validate ownership collision generation; Probe TTL30 inflight10 last-good60; Definitions select>rewrite>sanitize>defer>hosted memo; Single dispatch coerce>alias>hosted>bri ...


### H SKILLS

Discovery signature30s resolve; Index snapshot+delta note; List/view JSON never-raise tier/quarantine/readiness/dedup; Slash single scaffold bump; Stacked max5; Bundle yaml wins CRUD; Preload/auto never-raise; Reload/watch publish no prompt ...


### J DELEGATION / BACKGROUND / TERMINAL

Delegate sync poll0.5 interrupt-fabricate vs bg registry capacity-reject durable detach consolidated delivery groups delivery-only; Child lease heartbeat stale fingerprint approval/inactivity schema resumable; Control ownership steer-lock s ...


### K CRON FIRING

CRUD funnel jobs.py validate pin atomic ext-register saved=true; Update/pause/resume slot-keep #113603 trigger/rearm/remove; Ticker 60s heartbeat EMFILE multiplex; Tick yield>lock>ESTOP>housekeep>due>stale-sweep>idle>advance-first>pool; Due ...


### L APPROVALS / SECURITY

Guard floors-before-yolo deny/hardline/sudo parser-budget payload7d; Presence unattended deny smart guardian breaker CLI/gateway coalesce ready-gate grants persist timeout fail-closed; Yolo snapshot scan-never-bypass; execute_code sandbox-s ...


### M BROWSER / COMPUTER / MEDIA

browser_exec URL-once route backend precedence workspace supervisor fence own-daemon timeout group-kill; Session janitor create precedence teardown human-tab protect; CDP stateless supervisor dialogs watchdog300 ring; Vault origin+nonce nev ...


### N MCP / PLUGINS / HOOKS

Plugin scan gates order portable-vs-python register deadline ledger; Hooks slice-args pre_tool30s abandon block-named transform first-wins observers zero-cost; Shell consent TTY JSON pgid exit2 block webhook signed worker; MCP discover lock ...


### O OBSERVABILITY / ACCOUNTING

Logging queue single-writer profile routing rotation fallback CLH; Emitter drop-oldest batch256; Health snapshots/transitions diagnostic buckets supervision; OTLP lazy gated fail-noop span allowlist; Export gauges20 unregistered-drop thread ...


### P BUILD / CI / DEVFLOWS

just setup/test/check/js-install; CI detect 17 lanes required v2; Linux slices per-file subprocess WAL assert durations; OS mac/win/arm markers; Lint ruff/ty-gate ratchet guards oxlint tsrs hadolint; Rust installer cargo --lib only; Catalog ...

## Supplements: passes two and three

Gap-family, deep-body, and remainder slice reports behind the catalogue supplements:

- [gap-update-pipeline](slices/17-gap-update-pipeline.md)
- [gap-kanban](slices/18-gap-kanban.md)
- [gap-lsp-service](slices/19-gap-lsp-service.md)
- [gap-goals-loops](slices/20-gap-goals-loops.md)
- [gap-bots-fanout](slices/21-gap-bots-fanout.md)
- [gap-session-rules](slices/22-gap-session-rules.md)
- [gap-evals](slices/23-gap-evals.md)
- [gap-bootstrap-installer](slices/24-gap-bootstrap-installer.md)
- [gap-live-voice](slices/25-gap-live-voice.md)
- [deep-agent-recovery](slices/26-deep-agent-recovery.md)
- [deep-providers-aux](slices/27-deep-providers-aux.md)
- [deep-gateway-platforms](slices/28-deep-gateway-platforms.md)
- [deep-browser-media](slices/29-deep-browser-media.md)
- [deep-mcp-security](slices/30-deep-mcp-security.md)
- [deep-skills-config-sessions](slices/31-deep-skills-config-sessions.md)
- [deep-tests-ci-observability](slices/32-deep-tests-ci-observability.md)
- [deep-discord-adapter](slices/33-deep-discord-adapter.md)
- [deep-slack-adapter](slices/34-deep-slack-adapter.md)
- [deep-telegram-adapter](slices/35-deep-telegram-adapter.md)
- [deep-acp-adapter](slices/36-deep-acp-adapter.md)
- [deep-pm-package](slices/37-deep-pm-package.md)
- [deep-tui-gateway](slices/38-deep-tui-gateway.md)
- [deep-gateway-core-api](slices/39-deep-gateway-core-api.md)
- [deep-desktop-shared](slices/40-deep-desktop-shared.md)
