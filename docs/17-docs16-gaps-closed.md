# 17 — Docs/16 gaps closed (Wave 7 fan-out)

Four workflow packages closed the remaining “fully working” gaps.
Daemon tests 108 → 127; workspace **1607 → 1626 green**, clippy
`-D warnings` and fmt clean.

| Package | File(s) | Outcome |
|---|---|---|
| P1 plugin install | `dashboard_api_ext.rs` (+zip dep) | Real local dir/zip install: manifest validation, zip-slip-safe streaming extraction (1 GiB cap), symlink refusal, atomic publish into `<profile>/plugins/<name>`, source+sha256 sidecar, enable-in-config; update-all refreshes changed sources per-plugin. Git/catalog identifiers honestly refused (no clone/catalog in daemon) |
| P2 gateway actions | `dashboard_api_ops2.rs` (+hermes-update dep) | Real guarded start (detached setsid spawn, PID-lock honest refusal), stop (cmdline-verified SIGTERM + drain wait), restart sequence; Python `{name,running,exit_code,pid,lines}` action polling with sidecar logs; dashboard-restart re-executes the daemon binary |
| P3 config schema | `dashboard_api.rs` + `assets/config-schema.json` (146 KB) | `/api/config/schema` serves the faithfully extracted Python schema: **930 fields, 15 categories** verified live |
| P4 chat e2e | `dashboard_api_chat.rs` tests (+hermes-tui-gateway dev-dep) | New end-to-end tests against the real tui-gateway in-process: ticket gate (bogus/missing/replay rejected), JSONRPC conversation through `/api/ws` proxy (initialize, session.create/list, prompt echo stream, event replay, ping), PTY interactive echo + resize (escape and JSON) through `/api/pty`. No production changes needed — protocol matched |

## Live verification (integrator)

- Both binaries rebuilt and restarted detached on troll ports
  10001/10002/10003.
- `GET /api/config/schema`: 930 fields, 15 categories.
- `POST /api/dashboard/agent-plugins/install` with a local source
  under the serve home: `ok:true`, sha256 recorded, files landed
  in `plugins/demoplug/` (smoke fixture cleaned up afterwards;
  the enable entry remains in the serve profile's config).
- `POST /api/auth/ws-ticket` issues; `/api/gateway/status` real.

## Remaining honest gaps

- Chat sidecars from Python (`/api/pub`, `/api/events`, `?attach=`
  resume registry) and gated-mode identities are not implemented;
  loopback ticket auth is the supported path.
- Plugin git/catalog installs remain refused with reasons (local
  dir/zip only); gateway *apply* actions beyond start/stop/restart
  and dashboard-restart stay structured errors where Python has no
  Rust equivalent.
- Browser-visual verification still unavailable (no Chromium on
  host); chat proof is the in-process live-gateway test suite.

Version: **0.11.0** (`checkpoint/0.11.0`).
