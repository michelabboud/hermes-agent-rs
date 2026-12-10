# 18 — Chat sidecars, git/catalog installs, surface verification (Wave 8)

Three workflow packages closed the last docs/17 gaps. Workspace
**1626 → 1639 green** (daemon lib 138 + 2 integration), clippy and
fmt clean.

| Package | Outcome |
|---|---|
| P1 chat sidecars (`dashboard_api_chat.rs`) | Python-faithful WS `/api/pub` + `/api/events` PLUS task forms POST `/api/pub` (202 `{id,channel}`) and SSE `GET /api/events` with heartbeats + `Last-Event-ID` resume on one subject-keyed bus. `/api/ws` gained the `?attach=` registry (subject+upstream keyed, Python TTL/buffer caps, passive frame-ring replay, implicit active-session reuse). PTY `?resume=` now validates existence in the profile's own `state.db` via hermes-store before passing through (Python's descendant-resolution walk has no Rust store equivalent yet) |
| P2 git/catalog plugins (`dashboard_api_ext.rs`) | Git installs for real: fixed-argv `git clone` (depth, optional ref pin verified, credential/dash-arg rejection), same manifest/atomic-publish/sha256 pipeline, `git_sha` recorded. Catalog installs: index fetched+cached under the profile (`HERMES_PLUGIN_CATALOG_URL` override seam), entry installs through the same pipeline. update-all refreshes git sources |
| P3 surface verification (`dashboard_api.rs` auth + `tests/dashboard_surface.rs`) | `/api/auth/me` returns the loopback identity `{provider:"loopback",user_id:"local",...}` (401 only for non-loopback peers). New integration test boots the real router: SPA index, every referenced asset 200, 25-route GET inventory non-routed-404-free, ws-ticket, unknown-route JSON 404 |

## Live verification (integrator)

- Both binaries rebuilt/restarted on troll ports 10001/10002/10003.
- `GET /api/auth/me` → loopback identity JSON.
- Chat bus: `POST /api/pub?channel=smoke` with a minted ticket →
  `202 {id:1}`; fresh ticket + `Last-Event-ID: 0` on `/api/events`
  replays `id: 1 / hello-bus` (tickets are single-use by design).
- Plugin git install: local `file://` repo under the serve home →
  `{ok:true, source_kind:"git", git_sha:<recorded>}`, files landed
  in `plugins/demoplug/` (smoke fixtures cleaned up afterwards).

## Remaining honest gaps

- Python PTY attach keep-alive (`PTY_REGISTRY`) and newest-
  descendant resume resolution are approximated (existence-checked
  passthrough); `/api/pub`+`/api/events` pre-upgrade errors use
  HTTP 400/401 instead of Python WS close codes 4400/4401.
- Catalog installs fetch a remote index shape mirroring Python;
  live catalog contents depend on the configured index URL.
- Browser-visual verification remains unavailable (no Chromium on
  host); proof is handler/integration tests plus HTTP smokes.

Version: **0.12.0** (`checkpoint/0.12.0`).
