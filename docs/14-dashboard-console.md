# 14 — Dashboard operations console

The dashboard listener (`PORT_DASHBOARD`, troll reservation
`hermes-agent-rs`) now serves a complete operations console instead
of a static shell. Assets are embedded in the `hermes-gateway`
binary at build time (`include_str!`):

| Route | Content |
|---|---|
| `GET /` | Console document (`assets/index.html`) |
| `GET /assets/dashboard.css` | Styles (`text/css`, `Cache-Control: no-cache`) |
| `GET /assets/dashboard.js` | Polling/render logic (`text/javascript`) |
| `GET /favicon.svg`, `GET /favicon.ico` | Console mark |
| `GET /api/status` | Live daemon rollup (existing API, enriched) |

## Console behavior

- Overview cards (overall, gateway state, dashboard, platform
  connected/configured counts) rendered from `GET /api/status`.
- Runtime panel: PID, start time, uptime, daemon version, profile
  home, and received/completed/in-flight/handler-failure counters.
- Platform adapter table from the status payload, with a truthful
  empty state when no adapters are registered in the process.
- Live polling every 2s (toggleable), manual refresh, error banner
  with retry that marks retained data stale, copy/download of the
  exact status JSON. All rendering uses `textContent` (no HTML
  injection from daemon data).

## API enrichment used by the console

`StatusPayload` gained `version`, `started_at_unix_s`, `home`, and
`handler_failures`. No secrets or message bodies are exposed; the
home is this daemon's own profile home.

## Verification

- `cargo test --workspace --no-fail-fast`: **1533 tests green, twice**
  (one new dashboard asset test; plus the hermes-update lock flake
  fix below).
- Clippy `-D warnings` and fmt clean; `node --check` on the JS.
- Live on troll ports: `/api/status` shows the new fields; CSS/JS
  serve 200 with correct content types.
- Browser-visual check unverified: no Chromium on this host
  (`command -v chromium` absent); no browser was installed.

## Lock-test flake (same fix, third site)

Post-0.7.1 full runs flaked once in hermes-update's lock release
test — same fork-inherited-`flock`-fd mechanism as hermes-pm and
hermes-daemon (fixed in 0.7.1). The update test now polls with the
same 2s bounded deadline.

Version: **0.8.0** (`checkpoint/0.8.0`).
