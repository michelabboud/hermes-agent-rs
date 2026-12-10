# Dashboard Playwright audit — 2026-12-10

Target: live Rust dashboard at `http://127.0.0.1:10002/` (binary `Hermes Agent v0.14.1`).
Tool: Playwright-core with the cached Chromium headless shell, 1440x900 viewport.
Script: `docs/playwright-audit/audit.mjs` (raw JSON + screenshots stayed in `/tmp/pw-audit/`).

## Method and safety policy

- Routes taken from the live sidebar (17 discovered) plus direct-URL candidates:
  19 routes audited, one by one, each with a fresh page load and a 4 s settle.
- No control was clicked and no form was touched, at any point.
- Network policy enforced in the browser: every non-GET request was aborted
  and recorded, with one exception — `POST /api/auth/ws-ticket`, the in-memory
  single-use WebSocket ticket mint the chat page needs to connect at all.
  External-host requests were also aborted and recorded.
- Result of the policy: **no page attempted a mutating request during load.**
  The blocked list contains only external GETs (`/css2` font CSS on every page,
  and the `/docs/` embed on the docs page). Navigation changed no state.

## Systematic findings (every page)

| # | Finding | Evidence |
|---|---|---|
| S1 | `GET /api/shared-metrics/consent` returns 404 on all 19 pages. The SPA logs a console 404 error each load; pages still render. Endpoint missing in Rust. | 19 HTTP 404 responses; 26 "Failed to load resource 404" console errors total (retries included) |
| S2 | SPA requests external Google Fonts CSS (`/css2`). Blocked here by audit policy, so it console-errors in this run. Audit artifact, not a Rust defect — but note the dashboard is not fully offline-capable. | 19 `ERR_BLOCKED_BY_CLIENT` console errors |

## Per-page results

"Console errors" below excludes S2 (policy artifact) when stated; S1 is included.

| Route | Renders | Page errors | Other 404s (besides S1) | Verdict |
|---|---|---|---|---|
| `/` | Yes (Sessions heading) | none | none | OK modulo S1 |
| `/analytics` | Yes | none | none | OK modulo S1 |
| `/channels` | Yes | none | none | OK modulo S1 |
| `/chat` | Shell yes, socket no | none | `/api/chat/workspaces` 404; WS handshake 503 x4 | Chat socket down |
| `/config` | Yes | none | `/api/config/raw` 404 | Degraded (raw API missing) |
| `/cron` | **No — blank page** | `TypeError: e is not iterable`, `TypeError: t is not iterable` | `/api/cron/delivery-targets` 404 | **Broken** |
| `/docs` | Yes | none | none (external embed blocked by policy) | OK modulo S1 |
| `/env` | Yes | none | `/api/providers/oauth` 404 | Degraded |
| `/files` | Yes | none | none | OK modulo S1 |
| `/logs` | Yes | none | none | OK modulo S1 |
| `/mcp` | Yes | none | none | OK modulo S1 |
| `/models` | Yes | none | none | OK modulo S1 |
| `/pairing` | Yes | none | none | OK modulo S1 |
| `/plugins` | Yes | none | none | OK modulo S1 |
| `/profiles` | Yes | none | none | OK modulo S1 |
| `/sessions` | **No — blank on direct visit** | `TypeError: Cannot convert undefined or null to object` | `/api/sessions/empty/count` 404 x2 | **Broken** |
| `/skills` | **No — blank page** | `TypeError: e is not iterable` | none | **Broken** (shape mismatch suspected; cause unresolved) |
| `/system` | Yes | none | `/api/gateway/migrate/backends/plan` 404 | Degraded |
| `/webhooks` | Yes | none | none | OK modulo S1 |

Notes:

- `/` renders a Sessions view fine, yet direct `/sessions` crashes blank. The
  empty-count 404 is the visible difference; exact trigger unresolved.
- `/chat`: the SPA obtained a WS ticket and presented `?token=…`, but the
  handshake returned 503 four times (retry loop). Cause not determined from
  this audit; daemon logs carry no per-request line for it.
- `/cron` crash correlates with the missing delivery-targets endpoint.
- 16 of 19 pages render their heading and content. 3 pages (`/cron`,
  `/sessions`, `/skills`) render a blank body.

## Unresolved after this audit

- Root cause of the chat WS 503.
- Which skills response field the SPA iterates (no 404 on `/skills` beyond S1).
- Whether S1 (`/api/shared-metrics/consent`) is expected to exist for this SPA
  build or is stale upstream telemetry the Rust port should answer with an
  empty consent object.

## Appendix A — mutating controls seen, deliberately NOT clicked

Inventoried from the DOM per page (buttons and button-roles). The four global
shell controls appear on every rendered page: `Restart Gateway`, `Update Hermes`,
`Switch theme`, `Switch language`. Page-specific controls beyond those:

| Page | Controls not clicked |
|---|---|
| `/chat` | New chat |
| `/config` | Export config as JSON, Import config from JSON, Reset General to defaults, SAVE |
| `/channels` | RESTART GATEWAY, Enable Telegram, CREATE WITH QR, Enable Discord, Enable Slack, Enable Mattermost, Enable Matrix, Enable WhatsApp, PAIR WITH QR, Re-pair with QR, Enable Signal, Enable BlueBubbles, Enable Email, Enable SMS, Enable A2A, Enable Buzz, Enable IRC, Enable LINE, Enable ntfy, Enable Photon, Enable Raft, Enable SimpleX, Enable Microsoft Teams |
| `/env` | Add |
| `/files` | UPLOAD, CREATE, Upload files, Delete plugins, Delete gateway.lock, Delete gateway.pid, Delete state.db, Delete state.db-shm, Delete state.db-wal, Delete state.db.writer.lock |
| `/mcp` | ADD SERVER, Add Server |
| `/pairing` | CLEAR PENDING |
| `/plugins` | SAVE MEMORY PROVIDER, SAVE CONTEXT ENGINE, INSTALL, Update all, Auto-update |
| `/profiles` | CREATE |
| `/system` | Check for updates, Run now, START, RESTART, STOP, Reset MEMORY.md, Reset USER.md, Reset all, ADD KEY, Run doctor, Update skills, Create backup, Restore upload, Prune |
| `/webhooks` | ENABLE WEBHOOKS |
| `/cron`, `/sessions`, `/skills` | none rendered (blank pages) |

## Appendix B — blocked requests during the audit

Only external GETs were blocked (by the no-external policy). No non-GET
request was attempted by any page load, so nothing in this category was
suppressed:

- `GET /css2` (external font CSS) — all 19 pages.
- `GET /docs/` (external docs embed) — `/docs` only.

## Resolution — fixed in 0.16.0, re-audit clean

All findings above are fixed and were re-verified with the same
non-destructive Playwright audit against the redeployed daemon:

- Zero page errors on all 19 routes. `/cron`, `/sessions`, and
  `/skills` render their headings again.
- Zero HTTP >= 400 responses (same-origin). The only console error
  left on each page is the S2 external-fonts block, an artifact of
  the audit's no-external-hosts policy.
- `/api/shared-metrics/consent` implemented (GET+PUT, Python shape).
- `/api/cron/delivery-targets` and `/api/sessions/empty/count`
  implemented; `/api/sessions/stats` now returns the Python shape
  including `by_source` (its absence crashed Sessions via
  `Object.keys(undefined)`).
- Bare-array contracts restored where the SPA iterates directly:
  `/api/skills` and `/api/cron/jobs` no longer wrap results in an
  object.
- `/api/chat/workspaces` implemented as the honest empty state
  (no projects DB in this port yet); chat WS 503 was an operations
  issue (gateway started without `PORT_TUI_WS`) — the gateway now
  also warns at startup when that env is unset.
- `/api/config/raw` (GET+PUT), `/api/providers/oauth` (GET list),
  and `/api/gateway/migrate/backends/plan` (dry-run nothing-to-do
  plan) implemented in Python/SPA shapes.

Documented remaining divergences: chat workspaces returns empty
projects/repos; migrate plan always reports nothing to move; oauth
status omits credential-pool and macOS Keychain legs; config/raw PUT
writes the editor's exact bytes instead of Python's re-emission.
