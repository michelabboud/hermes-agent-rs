# 16 — Full dashboard surfaces (Wave 6 fan-out)

Seven workflow packages implemented the remaining SPA backend
surface as new modules in `crates/hermes-daemon/src/` (integrator
declared modules, merged `routes()`, unified duplicate deps).
Daemon tests: 39 → 108. Workspace: 1533 → **1607 green**, clippy
and fmt clean.

| Package | Module | Backing |
|---|---|---|
| P1 chat transport | `dashboard_api_chat.rs` | ws-ticket (HMAC, desktop-bridge shapes), `/api/ws` proxy to tui-gateway via `PORT_TUI_WS`, `/api/pty` via portable-pty spawning the configured TUI command; resize is `ESC[RESIZE:c;r]` keepalive frames per ChatPage protocol |
| P2 files/logs/git | `dashboard_api_files.rs` | Confined profile-home file CRUD (canonicalize, symlink-escape rejected), log tail, fixed-argv git status/log (base64 + multipart for fields/upload) |
| P3 ops | `dashboard_api_ops.rs` | doctor (hermes-observe checks, GET+POST), config checkpoints list/prune, hooks from config, prompt-size (hermes-context counts), backup (hermes-store portability export), security-audit (hermes-security scan), curator flags in config, portal status, analytics aggregates over own sessions, memory file CRUD confined to profile |
| P4 messaging | `dashboard_api_messaging.rs` | Platform list/catalog from hermes-platforms + env presence, signature schemes, telegram/whatsapp onboarding state (token-presence + getMe probe), pairing CRUD on own `pairing.json` |
| P5 extensions | `dashboard_api_ext.rs` | MCP servers CRUD in config.yaml, tools catalog (hermes-tools), dashboard plugins scan (profile dirs; `HERMES_BUNDLED_PLUGINS_DIR` env widens roots), themes/font persisted in config ui section |
| P6 models extended | `dashboard_api_models.rs` | auxiliary/moa config sections, recommended-default, local-models scan, custom-endpoints CRUD + live `/models` validate probe, credentials masked listing from own `credentials.db` (hermes-secrets) |
| P7 webhooks/gateway | `dashboard_api_ops2.rs` | Webhooks CRUD in config + signed test POST with delivery log, gateway status/start/stop/restart guarded by PID-recording cmdline verification, update check via hermes-update inspection, actions status shapes, delegation reads |

## Live verification (integrator)

- Both binaries restarted detached on troll ports: daemon
  gateway=10001, dashboard=10002; tui-gateway=10003.
- `GET /` serves the embedded SPA; `/api/status`, `/api/profiles`,
  `/api/skills`, `/api/model/options` answer real data;
  `POST /api/auth/ws-ticket` issues a signed ticket.
- Browser-visual pass still unavailable on this host (no Chromium);
  verification is HTTP-level plus the 69 new handler tests.

## Honest remaining gaps

- Plugin install/update-all and gateway *apply* actions return
  structured 409s (SPA surfaces them); install flows are operator
  CLI territory, not faked.
- `/api/config/schema` returns empty fields (ConfigPage falls back
  to value editing); full Python schema mirror is follow-up work.
- Chat PTY spawns the configured TUI binary; with only
  `hermes-cli` present the terminal runs its REPL. The upstream
  Ink TUI remains TypeScript-side by design (Wave 3 decision).

Version: **0.10.0** (`checkpoint/0.10.0`).
