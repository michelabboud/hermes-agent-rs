<p align="center">
  <img src="assets/hero.jpg" alt="Hermes winged helmet and caduceus flowing into a mechanical Rust crab" width="100%">
</p>

<h1 align="center">hermes-agent-rs</h1>

<p align="center">
  A Rust port of <a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a>, built wave by wave from a fully researched migration plan.
</p>

> **Warning:** this project is in alpha and is not fully tested. Expect bugs, breaking changes, and incomplete features.
> Do not run it anywhere you would not run an experiment.

## Goal

Port Hermes Agent from Python to Rust without losing behavior. Every workflow, building block, and test owner in the
Python codebase is catalogued first. Crates are then chosen per need from latest stable releases. The port proceeds in
waves (foundations, vertical slice, core breadth, gateway and surfaces, extensions, productize), each wave executed by a
swarm of agents against frozen contracts and gated by ported tests. Two hard constraints govern every package:

- **Never use a database that is not yours.** Each component owns its own DB files in its own profile home. Migration from
  Python means import into the Rust-owned DB. Tests use throwaway temp DBs. No component opens another component's live DB.
- **[Troll](https://github.com/michelabboud/troll) for all port mapping and leasing.** Permanent ports come from a `troll app reserve` reservation and are consumed
  as `PORT_<COMPONENT>` env vars. Temporary dev and test stacks use `troll with` leases. Tests bind port 0. No hardcoded ports.

## Credits

This project is a port of [_Hermes Agent_](https://github.com/NousResearch/hermes-agent) by
[Nous Research](https://github.com/NousResearch) (copyright 2025 Nous Research, MIT License). All credit for the original
design, code, and product belongs to Nous Research and its contributors. This repository exists only as a Rust migration:
the research, workflow catalogue, crate selections, and port plan were derived from the upstream codebase at commit
`ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10). If you want Hermes Agent itself, get it from upstream.

## License

Dual-licensed under MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
Upstream Hermes Agent remains under its own MIT License (copyright Nous Research).

## Migration status

| Phase | Status |
|---|---|
| Research: workflow catalogue, building blocks, 40 slice reports | Done |
| Crate selection: latest-stable matrix, 13 selection reports | Done |
| Wave 0: foundations (`hermes-home`, `hermes-config`, `hermes-secrets`, `hermes-store` contracts) | Done (`checkpoint/0.2.0`, 86 tests green) |
| Wave 1: vertical slice (store impl, OpenAI transport, agent loop, one tool, CLI REPL) | Done (`checkpoint/0.3.0`, 217 tests green, slice verified live) |
| Wave 2: core breadth (providers, recovery, tools, security, context, skills, cron, delegation) | Done (`checkpoint/0.4.0`, 505 tests green) |
| Wave 3: gateway and surfaces (platform adapters, tui-gateway, ACP, daemon/dashboard) | Done (`checkpoint/0.5.0`, 888 tests green) |
| Wave 4: extensions and media (browser, MCP/plugins, LSP, goals/loops, kanban, bots) | Done (`checkpoint/0.6.0`, 1260 tests green) |
| Wave 5: productize (update pipeline, installer/packaging, live voice, evals, CI) | Done (`checkpoint/0.7.0`, 1532 tests green) |
| TUI parity: classic startup panel, slash surface, streaming, overlays, queue/steer, compress, setup wizard, mouse, queue editing, memory injection, tool approvals/`/yolo`, full slash-command dispositions, reasoning/fast/footer wiring, `/btw`/`/image`/`/palette`, rewind/fork, goal/loop/curator slices, cron/kanban writes, smart approval guardian, goal/loop auto-drivers, suggestions/blueprint, CLI subcommands, proactive compression, judge completion, cronjob tool, goal gate runner | Done (`checkpoint/0.19.19`, PTY probes 34/34 + 93/93 + 89/89 + 74/74 + 56/56 + 51/51) |
| Wave 10: cron daemon ticker firing real agent turns, honesty refusals replacing silent 404s/empty successes, skills tools, full CLI flag grammar, session_search/todo/delegate/execute_code/cancel tools, kanban + goals daemon drivers | Done (`checkpoint/0.19.22`, 2268 tests green, deployed probe 21/21) |
| Waves 10.1–10.2 hardening (external `hexe`/`ari-sol` reviews): loopback-only dashboard bind with token + Host/Origin auth, per-profile secret isolation (no env mutation), canonical DB ownership guard, cron/kanban claim fencing, child turns under the unattended gate | Done (`checkpoint/0.19.24`, 2433 tests green) |
| Wave 11: live model listing (paginated OpenAI/Anthropic endpoints, fail-soft curated fallback, Codex built-in catalog) behind `/model`, `hermes model`, dashboard options, and the `/setup` wizard; `web_search` (DuckDuckGo + Brave) and `vision_analyze` wired into shipped turns; CLI config/profile/sessions/auth/backup/skills/curator long-tail; clarify card and `process_manage` in TUI turns; model-backed stdio ACP | Done (`checkpoint/0.19.25`, 2524 tests green, PTY probe 28/28) |
| Wave 10.3 hardening (external `hexe` re-review #4): dashboard WebSocket upgrades now require a verified ticket or real token; skill-batch rollback only touches journaled effects; catalog/vision fetches never follow credentialed redirects and revalidate every hop; unattended stdin writes approval-gated; Kanban Done requires settled mutating evidence; ACP speaks NDJSON with one live prompt per session; cron sweep/import/backup containment and locking | Done (`checkpoint/0.19.26`, 2626 tests green, PTY probe 28/28) |
| Wave 11.1 silent/fake stop + foundations (final audit B6-1/B6-2 subsets): unknown CLI heads refuse by name instead of falling through to a prompt; tui-gateway and api_server echo starters replaced with named refusals; store migrations apply real backfills or fail closed; doctor runs real checks; dashboard silent routes become named 501s and catalogs list only dispatchable tools; bundled provider registry rows registered; credential-pool transport wired into chat; DEFAULT_CONFIG merged at read time; model-prefix routing beats configured provider; goal/loop store fences; pidfd signaling adopted in CLI gateway paths | Done (`checkpoint/0.19.27`, 2647 tests green, PTY probe 28/28) |
| Wave 11.2 tool families (audit B6-3/B6-4 subsets): all 13 kanban agent tools plus the `hermes kanban` CLI verb over the kernel store; `web_extract` with SSRF-guarded fetching; Tavily and Exa search backends; `image_generate`/`video_generate` over fal, DeepInfra, and OpenAI providers; `browser_exec` over a raw CDP client (goto/eval/text/screenshot/click/fill); persistent `execute_code` kernel with variable state across calls; delegate status/list control; MCP stdio servers exposed as turn tools | Done (`checkpoint/0.19.28`, 2733 tests green, PTY probe 28/28) |
| Wave 11.3 platforms/api/CLI tails (audit B6-5/B6-6/B6-7/B6-8 subsets): rich platform verbs (media/voice/edit/delete/typing/reactions/chat-info) real on Telegram, Discord, and Slack with named Unsupported defaults elsewhere; WhatsApp Cloud, Google Chat, and WhatsApp-bridge platform adapters; OpenAI-compatible api_server (chat completions stream/non-stream, models, runs with idempotency) mounted behind its config gate over real turns; real dashboard tails replacing 501 stubs where backends exist; CLI tails landed — send, fallback, worktree, config migrate, hooks, verify, skin, console, clipboard, journey, prompt-size, pause/resume, monitoring, moa, portal, proxy, plus named refusal surfaces for vault/secrets/egress/browser/connectors/computer-use/pets/plugins | Done (`checkpoint/0.19.29`, 2850 tests green, PTY probe 28/28) |
| Wave 11.4 depth (audit B6-9 subsets): `tui-gateway` prompt.submit runs real turns (whole-text delta + complete protocol restored); ACP session fork/list/set-model with streaming seam assessment; cron script jobs, webhook/platform deliver lanes, pinned model/provider fields; kanban dry-run, caps, swarm decompose, worker identity threading; TUI slash-command delta closed (verbose-details, reasoning clamp, fast modes, diff modes, context all, branch --here, compress --dry-run, worktree/mem/theme-info/heapdump) plus asynchronous setup-wizard listing and keyboard details parity; curator daemon driver (idle-gated prune passes under the shared lock); delegate steer queue in the agent loop with persisted child session ids | Done (`checkpoint/0.19.30`, 2940 tests green, PTY probe 28/28) |
| Wave 11.5 hexe-#5 hardening (external `hexe`/`ari-sol` re-review #5): media URL trust floors (negative-cache, origin pinning, provider-host allowlists raise instead of silently degrading); api_server per-key session isolation, retention, and idempotent runs; WhatsApp bridge sender proof; Telegram/Discord/Slack send errors scrubbed of credentials; kanban claim CAS fencing, persisted artifact handoffs, kernel Done guards; browser CDP/eval approval gates plus screenshot payload cap; DNS-pinned fetch transport with per-hop credentialed-redirect refusal and URL scrubbing; execute_code output bounds and MCP lazy-discovery registry collision refusal; dashboard upload confinement, aux-batch validate-before-write atomicity, bulk-delete active-session fence; holder migration repair marker; attended credential preflight before DB open; ESTOP primary-only writes; doctor live probe FAILs honestly on wire/construction errors | Done (`checkpoint/0.19.31`, 3034 tests green, PTY probe 28/28) |
| Wave 11.6 Batch 1 (audit B6-10 subsets): tails-c prescan coverage with canonical plugin names, nested pack verbs, typed per-verb args, pets show flags, validation parity, and the bare-head exit matrix (all heads remain named refusals); ACP rich tool-call rendering (titles, locations, content, raw output, failed heuristic, in-progress update, stored-row replay) behind a widened observer seam; PKCE engine infrastructure (config validation, accept-loop callback, paste submit, single-exchange claim, profile registration surface — no provider registered, matching upstream); credential-pool core logic (four strategies, TTL/strike tables, model cooldowns, record-pick accounting as pure functions) | Done (`checkpoint/0.19.32`, 3159 tests green, PTY probe 28/28) |
| Wave 11.6 hexe-#6 hardening (external `hexe`/`ari-sol` re-review #6): fallback endpoint/credential pairing per provider; media delivery fail-closed on guard refusal with full-origin queue checks and guarded FAL edit/upscale inputs; pinned transport immune to env proxies and missing pins; kanban lease-only claim fence, atomic handoff staging, evidence-gated review exemption; holder repair requiring delegation provenance with validated marker values; api_server retention-coupled idempotency, chat reserve-before-execute, live admission cap, SSE gap events; WhatsApp redirect refusal, required acknowledgements, replay dedup, proof header; widened credential scrubbing on send/provider errors; execute_code producer capture bounds and MCP discovery budgets; dashboard atomic aux publish, openat-pinned uploads, per-session bulk-delete fence wired into chat, profile symlink confinement; browser click/fill approval gates; raw-dispatch global flag refusals and role-aware profile extraction; resume resolution deferred past credential preflight; delegate runner retained while child lives | Done (`checkpoint/0.19.32`, 3159 tests green, PTY probe 28/28) |
| Wave 11.6 Batch 2 (audit B6-10 subsets): whole-home zip backup (`-o`/`-q` quick snapshots/`-l`/`-k` retention, Python exclusion walk, WAL-safe per-DB snapshots, streaming deflated 0600 atomic publish, deflated-import compatibility, `--routines-paused` phase-A refusal); credential-pool wiring in turn construction (priority-sorted extraction, availability filtering, four strategies, record-pick accounting persisted to the profile auth store under lock, failure marking with same-secret siblings and model cooldowns, env entries competing by priority); delegate continue phase 1 (goal/context/toolsets/model/provider/endpoint-digest/route/cwd stamps, CAS claim with release-on-refusal, endpoint-mismatch and empty-transcript refusals, stamped toolset intersection replay) | Done (`checkpoint/0.19.33`, 3201 tests green, PTY probe 28/28) |
| Wave 11.6 Batch 3 (audit B6-10 subsets): curator LLM consolidation in the daemon (shared fork seam extracted to hermes-agent, confined staging-only fork, gates before any model call, support-file exclusion, run.json consolidation fragment, manual dashboard run endpoint forcing one pass); pool recording signals (provider error codes, Retry-After/reset parsing incl. real response headers echoed from the LLM transports, unified-window distinction, DEAD-from-traffic marking, fallback-rung tracking); delegate continue phase 2 (stable `sa-` subagent identity across generations, latest-row resolution, ancestor ownership, stamped-cwd terminal channel) | Done (`checkpoint/0.19.34`, 3236 tests green, PTY probe 28/28) |
| Wave 12a audit gap closure: dashboard fake routes made real (`/api/config/defaults`, `/api/config/issues`, toolset config/models, computer-use status probe, gateway migrate plan discovery, skills hub sources) plus retired-profile (`.deleted`) guard; CLI chat flags wired (`-w/--worktree`, `--query-file`, `--image`, `-v`, `-Q`, `--format`, `--create-if-missing`, `--run-budget`, `--source`) and cron CLI pin/script/monitor/model/provider/workdir fields with the monitor kernel lane; Anthropic dashboard login via manual-paste PKCE (Python CLI parity; the generic loopback engine stays for plugin providers); `video_analyze` tool; gap ledger rewritten to current truth | Done (`checkpoint/0.19.35`, 3287 tests green, PTY probe 28/28) |
| Hardening after wave 12a: crash-safe paired settings, preserved corrupt credential stores, verified database restores, provable delegated-task ownership, non-blocking job store access, redirect and redaction fixes ([review record](docs/reviews/2026-12-13-hardening-0.19.36.md)) | Done (`checkpoint/0.19.36`, 3593 tests green) |
| Fixes from the first live use: tool calls in each provider's format, OpenAI models under every spelling, reasoning returned after tool calls, full-screen chat by default, resume by folder ([review record](docs/reviews/2026-12-13-fixes-0.19.37.md)) | Done (`checkpoint/0.19.37`, 3667 tests green) |

Remaining upstream breadth is refused by name with nothing changed — never faked: paid web-search backends, skills install/registry client, MCP spawn/test/auth lifecycle, daemon-side clarify, process PTY/persistence, ACP rich streaming (tool-call updates), and the CLI long-tail verbs named in [unresolved gaps](docs/04-unresolved-gaps.md).

Known open items are tracked in [unresolved gaps](docs/04-unresolved-gaps.md). Highlights: the YAML engine pick is a
Wave-0 coordinator decision (serde-saphyr behind an adapter is the plan recommendation), a few crate checks are marked
UNVERIFIED-429 pending re-verification; the [troll](https://github.com/michelabboud/troll) reservation (`hermes-agent-rs`: gateway/dashboard/tui-ws/a2a) was executed at Wave 3 start and verified clean by `troll doctor`. Live-browser/Discord/Matrix/voice hardware paths sit behind Cargo features (see docs/12).

## Persistent reasoning on GPT-6.3 Astra

Select `gpt-6.3-astra` or its `-900k` picker alias on a direct OpenAI Responses
or Codex OAuth connection. In the TUI, use `/reasoning persistent` for this
session or `/reasoning persistent --global` to save the preference. For one CLI
run, pass `--reasoning persistent`. Use `/reasoning high` to return to fixed effort.
Model access depends on the account. Switching to an incompatible model or
relay leaves persistent mode off for that request.

Public OpenAI requests use a hosted clock. If the reasoning deadline expires,
Hermes keeps partial output and ends the turn. Direct Codex uses the bundled
instructions and records context updates in the Rust profile database for
resume. Rust does not currently fetch per-account Codex budget instructions.
See the [protocol decision](docs/adr/0007-persistent-reasoning.md).

## References

- Upstream project: [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
- Upstream site and docs: [hermes-agent.nousresearch.com](https://hermes-agent.nousresearch.com/) and its
  [documentation](https://hermes-agent.nousresearch.com/docs/)
- Upstream community: [Nous Research Discord](https://discord.gg/NousResearch)
- Port planning in this repo: [workflow catalogue](docs/01-workflow-catalogue.md) ·
  [building blocks and Rust map](docs/02-building-blocks-and-rust-map.md) ·
  [crate matrix](docs/05-crate-matrix.md) · [swarm port plan](docs/06-rust-swarm-port-plan.md)
- Port tooling: [troll](https://github.com/michelabboud/troll) ([crates.io](https://crates.io/crates/troll), `troll --llm-guide`) for port claims and leases;
  [crates.io](https://crates.io/) for latest-stable crate versions

## Repository guide

1. [Method and coverage](docs/00-method-and-coverage.md) - how the research ran across three passes and what remains open.
2. [Workflow catalogue](docs/01-workflow-catalogue.md) - every upstream workflow with triggers, steps, state, owners, and tests.
3. [Workflow index](docs/workflows-index.md) - section map of the catalogue plus supplement links.
4. [Building blocks and Rust map](docs/02-building-blocks-and-rust-map.md) - components, interfaces, proposed crates, canonical owners.
5. [Slice reports](docs/slices/) - 40 full subsystem reports behind the synthesis.
6. [Completeness critics](docs/03-completeness-critic.md) and [unresolved gaps](docs/04-unresolved-gaps.md).
7. [Crate matrix](docs/05-crate-matrix.md) and [crate reports](docs/crates/41-crates-foundation.md) - latest-stable picks per need.
8. [Rust swarm port plan](docs/06-rust-swarm-port-plan.md) - waves, work packages, contracts, and swarm operating rules.
9. [Terminal voice input](docs/guides/terminal-voice-input.md) - shortcuts, draft insertion and queued speech.

## Status note

Research and planning are complete. Rust implementation is underway wave by wave; each wave lands as a tagged
checkpoint (`checkpoint/<VERSION>`) after its ported tests pass. See the git history for per-wave checkpoints.
