# Research slice: layout-entrypoints-packaging

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: read-only research slice from the max fan-out workflow. Findings cite `path:line` in the source repo. Secret values were never printed; config keys are named only.

Slice: layout-entrypoints-packaging — Hermes Agent (/home/michel/projects/hermes-agent)

# Top-level layout (filesystem is canonical, AGENTS.md)

Root single-file Python modules (run_agent.py AIAgent facade, cli.py HermesCLI REPL, hermes_constants.py paths, hermes_state.py, hermes_bootstrap.py, hermes_logging.py, batch_runner.py, model_tools.py, toolsets.py...) sit beside packages: agent/ (turn loop agent/turn_*.py, transports, lsp, subagents), hermes_cli/ (~600 modules: main.py dispatcher + subcommands/ parsers + cli_*_mixin.py REPL mixins + gateway_*/update_*/plugin_*/auth_*/config_* clusters), gateway/ (messaging GatewayRunner + run.py + platforms/ 25+ adapters), tui_gateway/ (stdlib JSON-RPC stdio backend, methods_*.py handlers), ui-tui/ (Node Ink frontend, hermes-tui), web/ (Vite dashboard SPA), apps/desktop/ (Electron, package name hermes), apps/docs/ (Fumadocs, own lockfile, excluded from pnpm workspace), acp_adapter/ (editor ACP over stdio), cron/, tools/, plugins/ (plugin.yaml manifests), providers/, persistence/ (sqlite backend), pm/ (package-manager runtime: lock.json pins, environments, extras), hermes_agent/compat/ (module-rename shim only — finder/moves/paths), hermes_platform/, bots/, browser/, speech/, approval/, terminal_backends/, plugins/, skills/ + optional-skills/, evals/ (46 probe harnesses), tests/ (mirrors folders) + tests-js/, scripts/ (check, build/node-deps, ci), nix/ + flake.nix, docker/ (s6-overlay) + Dockerfile + docker-compose.yml, assets/, locales/, contributors/. User state is never in-repo: ~/.hermes/config.yaml + .env (secrets, keys only) + logs/, all via hermes_constants.get_hermes_home() profile-aware.

# Packaging

Python: pyproject.toml [project] hermes-agent 0.0.0 placeholder (real version hermes_cli/__init__.py), requires-python >=3.11,<3.15 bridging old installs but runtime 3.14-only via per-dep markers. Core deps exact-pinned ==X.Y.Z (Mini Shai-Hulud lesson: ranges let a worm release reach all installs); only universal deps in core, everything provider-specific in ~40 extras, lazy-installed at first use via pm.ensure_import so one quarantined release cannot break fresh installs. [all] deliberately minimal. [tool.uv] override-dependencies force patched transitives (cryptography 50.0.2, Pillow 13.0.0, pynacl>=1.6), exclude-newer 3 days quarantine (certifi exempted so revoked CAs ship day-one). [tool.hermes] update-startup-files closure + extras-platforms gates. Console scripts: hermes, hermes-agent, hermes-acp only (gateway/TUI have none). setup.py is a build GUARD, not a builder: wheel/sdist raise unless HERMES_NIX_BUILD=1 (uv2nix path in nix/python.nix); root py_modules derived from directory listing at build time; editable installs bypass guard. Distribution = shell installer (setup-hermes.sh/ps1), Docker image, Nix flake (flake-parts+uv2nix, x86_64/aarch64 linux+darwin) — no pip/PyPI/Homebrew.
JS: root package.json private, pnpm pinned in pm/lock.json (preinstall refuses any other manager/version; npm refused by engines), node>=26. pnpm-workspace.yaml: apps/* (minus docs), ui-tui(+packages @hermes/ink/@hermes/shared), web, tests-js; strictDepBuilds, 14-day minimumReleaseAge with reasoned exemptions, override pins, allowBuilds allowlist. ui-tui hermes-tui (React19+Ink via workspace ink), web (Vite+React+xterm), apps/desktop hermes (Electron main dist/electron-main.mjs, electron-builder). justfile recipes: setup (PM runtime+test env), js-install (pnpm --frozen-lockfile), check (scripts/hermes-python scripts/check). activate[.fish/.ps1] applies PM-composed env to shell with hermes() worktree-scoped function; scripts use run-in-hermes-env.

# Workflow 1 — hermes CLI cold start (primary)

Trigger: hermes binary (minted launcher in _launchers.py, or repo ./hermes shim, or console script).
1 hermes_bootstrap import (UTF-8 stdio Windows, import-path hardening, PM activation, Happy-Eyeballs connect racer; tolerated only if absent mid-update).
2 _early_recovery.restore_interrupted_pull — mixed tree from killed update -> restore old tree + relaunch (re-exec), before other imports.
3 suppress_platform_ver_console (no cmd flash windowless).
4 sys.path root insert (script mode) + normalize_hermes_home_env (~ expanded once).
5 gateway-run watchdog armed pre-imports iff adjacent gateway+run in argv (300s, GatewayRunner disarms).
6 ensure_project_root_on_path; try_fast_version (--version/-V exits 0 pre-config).
7 main(): process title, PID1 warning, AI_AGENT/HERMES_AGENT advertise, windows stdio + PYTHONUTF8 propagation, truststore install, stale exe/bytecode sweep, update-debt recovery, boot bootstrap, PM check_runtime (warn-only).
8 Fast launches in order: termux TUI, termux CLI, serve (bare serve, Desktop cold start), chat — each light-parser only, container check inside serve; hit returns.
9 _build_cli_parser (top+chat in _parser.py, rest subcommands/*.py injected handlers). Container mode: exec_in_container before parse_args (process replaced).
10 parse (pre-argparse -p/--profile re-homes HERMES_HOME), cpu-profile, --version, --yolo env set pre-discovery.
11 _prepare_agent_startup (see Workflow 2).
12 --oneshot -> launch_gateway_chat + exit (never returns). No command -> _default_to_chat (classic vs TUI by --cli/--tui/HERMES_TUI/TTY/display.interface). Else run_command(args) -> int rc -> sys.exit(rc); no func -> help.
Idle: chat REPL blocks on prompt_toolkit input; gateway/chat-at-gateway delegates turn execution to daemon.
Errors: unparseable config noninteractive SystemExit(2); profile-elsewhere SystemExit(78); bootstrap present-but-broken re-raised; PM/plugin/MCP/hook failures logged debug/warning, never fatal.

# Workflow 2 — _prepare_agent_startup wiring (shared by CLI/gateway/cron paths)

Trigger: after parse, before any banner/TUI/discovery/gateway contact.
Steps: HERMES_YOLO_MODE chokepoint; bypass-chat early return (safe-mode/ignore-config client = transport only); safe-mode+bypass env; noninteractive config guard fail-closed; gate on _AGENT_COMMANDS/agent-subcommand (introspection commands skip all discovery + consent prompts); profile-elsewhere refusal; background plugin discovery thread (unless TUI/gateway-chat self-discover); MCP server filter from -t/--toolsets; gateway-chat return (daemon owns MCP/hooks/webhooks, HERMES_ACCEPT_HOOKS forwarded); background MCP discovery thread; shell_hooks + outbound_webhooks register_from_config. State read: config.yaml (hooks, display.interface), HERMES_HOME/profile; written: env vars only (process-local).

# Workflow 3 — Classic REPL (cli.py)

Trigger: hermes chat default classic, python cli.py (fire.Fire main), or _default_to_chat classic branch. Steps: bootstrap; HERMES_QUIET/INTERACTIVE; gateway flag -> legacy gateway; register_self(cli)+profile warning; worktree setup thread joined before TERMINAL_CWD use (failure aborts); stream-json requires query; _build_cli_from_args -> HermesCLI (15+ mixins); list tools/toolsets exit 0; signal handlers; query/image -> single-query mode (answer+exit, stream-json quiet) else cli.run() REPL. Idle: prompt loop. Cleanup: atexit _run_cleanup + cli_shutdown steps (MCP shutdown, memory provider, aux clients, wake word, session store flush — watchdog-armed bounded exit).

# Workflow 4 — Gateway daemon

Triggers: hermes gateway run (subcommands/gateway.py -> cmd_gateway), python -m gateway.run, python cli.py --gateway. hermes_cli path goes through Workflow1-2 then gateway handler; direct module path (gateway/run.py main) replicates PM/boot checks itself.
Direct main steps: corrupt-config guard SystemExit(2) pre-config; malloc arena latch; identity+watchdog+stdio best-effort; PM check + boot bootstrap; --config load + multiplex verdict; asyncio.run(exit_after_teardown(start_gateway)); normalize exit code; _exit_after_graceful_shutdown: flush, PID/lock release, clean-exit stamp, metrics flush, cpu profile, bounded log drain, os._exit (skips Py_FinalizeEx join). start_gateway: connect all configured platform adapters (timeouts, Telegram 180s gate capped on cold start), GatewayRunner loop, agent cache (128 max, 1h idle TTL), cron/MCP. Idle: adapters poll/listen, sessions persist to SQLite. Stop: graceful teardown (disconnect, save+flush sessions, close SQLite, stop cron/MCP, release PID/lock) then hard exit; SystemExit paths (fatal config, planned/service restart) complete teardown first. Lifecycle verbs start/stop/restart are hermes_cli gateway_runtime_* service management (launchd/systemd/s6/Windows service), distinct from foreground run.

# Workflow 5 — TUI (Node frontend + Python stdio backend)

Trigger: hermes --tui / HERMES_TUI=1 / display.interface=tui with real TTY (else classic/headless bail).
Python launcher (main_tui_launch): find bundled tui_dist/entry.js or verify source build currency (HERMES_TUI_FORCE_BUILD override), git-restore ui-tui if AV-deleted, spawn node entry with argv/env.
Node entry (ui-tui/src/entry.tsx): forceTruecolor; no-TTY -> message + exit 0; resetTerminalModes; consume resume token (stripped from env before children); graceful-exit + exit handlers (status/resume/modes cleanup); Ink app via GatewayClient spawns tui_gateway python child.
Backend (tui_gateway/entry.py main): home ownership claim (gateway-owned -> exit 1 attach message); _serve: RPC stdout flag, injector, CLOEXEC stdin, sidecar publisher, metrics begin, truststore, heartbeat->orphan sweep->compactor, background MCP discovery, gateway.ready event, skin watcher, picker prewarm; loop: readline dispatch JSON-RPC, parse error -32700, handler crash -32000+crashlog (loop survives), EOF spurious recovery vs genuine exit, broken-pipe write exit. Idle: blocked on stdin readline (replay_epoch/change_events let clients demote polls). Exit summary printed by launcher from active-session file/last tui session.

# Workflow 6 — Legacy hermes-agent + ACP + dashboard/desktop

hermes-agent (agent.legacy_cli:main -> run_agent.main): bootstrap+early-recovery, argparse (prompt/--query/--model/--api-key/--base-url/--max-turns/toolsets/list/save), truststore, AIAgent construct (RuntimeError -> print+return), run_conversation one turn, summary+optional trajectory JSONL. Bare run without query uses built-in demo prompt (historical bug fixed by routing __main__ through legacy_cli).
hermes-acp (acp_adapter.entry:main): bare script -> rewrite argv to hermes acp + delegate hermes_cli.main; else --version/--check/--setup early exits, logging+env load, sys.path root, truststore, Windows memory-import warm on main thread, HermesACPAgent viewer, asyncio.run(acp.run_agent unstable protocol) finally aclose; KeyboardInterrupt exit 0, crash exit 1; sessions daemon-owned.
serve/dashboard (hermes_cli/web_server.py FastAPI+uvicorn.Server direct-drive): hermes serve fast-launch (Desktop cold start) or hermes dashboard; lifespan manages SPA+API+sockets; Desktop Electron spawns serve child with session token file (0600) for SSH-backend variant (is_desktop_ssh_backend_argv in _startup_fast).

# Building blocks / interfaces

Public surfaces: console scripts hermes/hermes-agent/hermes-acp; hermes subcommand tree (chat/gateway/cron/doctor/update/model/setup/dashboard/serve/gui/acp/tools/sessions/... each build_*_parser+cmd_*); GatewayRunner/start_gateway; tui_gateway JSON-RPC methods (session.create etc., Pydantic wire models in contracts/); HermesCLI mixins; AIAgent facade. Dependencies: Python core (openai SDK, httpx, prompt_toolkit, rich, pydantic, fastapi/uvicorn, croniter...) exact-pinned; JS pnpm workspace (@hermes/ink, @hermes/shared, electron, vite); PM (pm/lock.json uv/python/node/pnpm pins+sha256) provisions both toolchains and lazy extras; Nix+Docker are distribution, not runtime deps. Config keys (names only): HERMES_HOME, HERMES_TUI, HERMES_YOLO_MODE, HERMES_SAFE_MODE, HERMES_IGNORE_USER_CONFIG, HERMES_IGNORE_RULES, HERMES_ACCEPT_HOOKS, HERMES_DISABLE_FAST_SERVE_LAUNCH, HERMES_TUI_FORCE_BUILD, HERMES_TUI_NO_EARLY_DISABLE, HERMES_NIX_BUILD, display.interface, AI_AGENT/HERMES_AGENT.

# Test owners

Packaging: tests/test_project_metadata.py (extras/gates/overrides/[all] policy), tests/pm/test_extras.py (ANCHORS=real extras contract). Bootstrap/startup: tests/test_hermes_bootstrap.py, tests/hermes_cli/test_startup_fast_guards.py (+test_top_level_value_flags_parity.py), tests/pm/test_bootstrap_import_closure.py, test_startup_recovery/activation, test_runtime_entrypoints.py, tests/tools/test_startup_latency_regressions.py. TUI entry: tests/tui_gateway/test_entry_*.py (home ownership, inline handler error, picker prewarm, stdin cloexec, sys.path, import-off-main-thread), test_startup_orphan_sweep.py. Gateway boot: tests/gateway/test_startup_native_route_affinity.py, tests/docker/test_gateway_bootstrap_state.py, tests/docker/test_tui_gateway_startup.py. CLI main: tests/hermes_cli/test_main_*.py, conftest/live_gateway fixtures. JS: ui-tui/web vitest suites, tests-js/pnpm-pin-guard.

# Rust migration notes

Ports conceptually: bootstrap->pre-main init; clap dispatch mirroring subcommands table; _startup_fast->early clap exit pre-runtime; gateway tokio adapters (axum reqwest); tui_gateway loop->serde_json framed stdio (cleanest port, already state-machine); HermesCLI REPL->rustyline/reedline (partial: prompt_toolkit bracketed-paste/image/SGR fidelity at risk); packaging->Cargo.lock+cargo-deny+features+rust-toolchain.toml, cargo-dist/Nix crane replacing setup.py guard+uv2nix; pm lock->single pinned toolchain file.
Crate families: clap, tokio, serde/serde_json, reqwest/axum, ratatui (TUI, Ink replacement — NOT parity), rusqlite (persistence), tracing (hermes_logging), thiserror/anyhow (InvalidUserConfigError/SystemExit codes -> ExitCode).
Risks: dynamic plugin/skill/MCP loading (Python module system + plugin.yaml + stdio MCP spawning) needs wasm/component or dlopen redesign — biggest gap; PM lazy per-backend venv sync + 3-day pin quarantine UX has no Cargo analogue (compile-time features bloat or lose quarantine granularity); update-from-git-checkout machinery (early recovery, startup-files closure, custody/handoff, launcher minting for Windows store python) assumes mutable source tree — binary distribution changes update contract; Windows ConPTY/job-object/console-codepage specifics; prompt-cache-sensitive startup ordering (discovery deferral for TUI/gateway-chat exists to protect warm daemon ownership — a Rust rewrite must preserve single-owner-per-home semantics or double-bind platforms); TUI frontend (Ink/React) either stays TS spawning Rust backend (hybrid, lowest risk) or full ratatui rewrite loses component ecosystem.
