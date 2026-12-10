# 19 — One binary: hermes-agent

The product is now a single binary, `hermes-agent` (the
`hermes-cli` crate). The former standalone binaries were retired:

| Before | Now |
|---|---|
| `hermes` (CLI) | `hermes-agent` (renamed; clap name + `CARGO_BIN_EXE_hermes-agent`) |
| `hermes-gateway` (daemon bin) | `hermes-agent gateway` — logic moved to `hermes-daemon::serve` (`serve_daemon`/`run_gateway`), `src/main.rs` + `[[bin]]` deleted |
| `hermes-tui-gateway` (bin) | `hermes-agent tui-gateway` — `src/main.rs` deleted, lib `run()` called by CLI |
| `hermes-acp` (bin) | `hermes-agent acp [--echo-responder]` — `src/main.rs` deleted, logic in CLI dispatch |

Gateway spawn plans in the dashboard ops2 module now exec
`<exe> gateway`; the PID-reuse guard verifies the cmdline contains
`hermes-agent` plus a `gateway` token. `GATEWAY_KIND` is now
`"hermes-agent"`. Stale `~/.local/bin/hermes-gateway` copy removed.

Deployed: `target/debug/hermes-agent` → `~/.local/bin/hermes-agent`.
Live services restarted from that single binary (`gateway` +
`tui-gateway` subcommands, troll ports 10001/10002/10003, runtime
home `~/.hermes-rs`). Workspace: **1640 tests green**, clippy/fmt
clean.

## Legacy `hermes-agent` runner parity (inventory)

Upstream Python ships a legacy single-query runner also named
`hermes-agent`. Ours is a subcommand CLI, so flag parity differs:

| Legacy flag | Ours |
|---|---|
| positional prompt / `--query` / `-q` | Partial: `--oneshot/--message PROMPT`, interactive `chat` REPL |
| `--model` | Missing as CLI flag (config `model.default` / env `HERMES_LLM_MODEL`; `model` subcommand still a stub) |
| `--api-key` | Missing as flag (env/.env/dashboard Keys page) |
| `--base-url` | Missing as flag (env `HERMES_LLM_BASE_URL`) |
| `--max-turns` | Missing (agent config internal) |
| `--enabled/--disabled-toolsets` | Missing as CLI flags (fixed registry; dashboard tools API lists) |
| `--list-tools` | Missing as CLI flag (dashboard `/api/tools`) |
| `--save-trajectories`, `--save-sample` | Missing (sessions persist in own `state.db`; no JSONL trajectory export) |
| `--verbose`, `--log-prefix-chars` | Missing |

Ours additionally: `-p/--profile`, `gateway` daemon with full
dashboard, `tui-gateway`, `acp`, `doctor`. CLI `cron`, `model`,
`setup` subcommands remain stubs (their dashboard APIs are real).

Version: **0.13.0** (`checkpoint/0.13.0`).
