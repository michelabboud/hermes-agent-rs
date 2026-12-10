# 15 — Full upstream UI embedded in Rust

The dashboard listener now serves the complete upstream React SPA
(built from `~/projects/hermes-agent/web` with Node 26 + pinned
pnpm 12.15.0, output copied to `crates/hermes-daemon/web-dist/`,
48 files / 2.8 MB) embedded in the `hermes-gateway` binary via
rust-embed, with SPA fallback routing. `/api/*` paths stay JSON.

## Rust APIs implemented (backed by owning crates)

In `crates/hermes-daemon/src/dashboard_api.rs`:

- `GET /api/status` — SPA `StatusResponse` shape merged over the
  daemon rollup (gateway platforms/pid, profiles, config/env paths,
  auth gate off for loopback, active session count from own store).
- Profiles: list, active get/set (root `active_profile` file),
  create (own dir + optional clone/SOUL).
- Config: get (merged via hermes-config), put (deep merge + `_unset`
  dotted removals, atomic YAML write), defaults/schema/issues stubs
  returning empty-but-valid shapes.
- Model: info (from config), options (hermes-providers registry,
  configured-by-env filtering), set (config write).
- Env: list with redacted previews (hermes-security `mask_token`),
  put/delete (own `.env`, atomic), reveal (loopback operator).
- Sessions: list/stats/get/messages via hermes-store read-only
  store on the profile's own `state.db`; delete via `StoreHolder`.
- Cron: list/get/create/pause/resume/delete across profiles via
  hermes-cron stores on each profile's own `cron.db`.
- Skills: discovery via hermes-skills (profile + bundled roots),
  content read confined to those roots.
- System stats from `/proc` + statvfs; `/api/auth/me` returns 401
  (SPA reads that as ungated loopback).

## Remaining surface (fan-out workflow in flight)

Chat transport (`/api/ws` proxy to tui-gateway, `/api/pty`,
ws-ticket, `/api/events`), files/git, logs, ops/curator/analytics/
memory/learning, messaging channels + pairing, MCP/plugins/tools/
themes, webhooks/credentials/gateway-control/update, extended
model endpoints (auxiliary/moa/local-models/custom-endpoints).
Pages for these render in the SPA; their data endpoints land via
the follow-up workflow packages, each backed by its owning crate.

Version: **0.9.0** (`checkpoint/0.9.0`).
