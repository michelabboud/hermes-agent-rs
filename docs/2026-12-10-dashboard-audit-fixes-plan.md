# Dashboard audit fixes — plan (2026-12-10)

Source audit: `docs/2026-12-10-dashboard-playwright-audit.md` (19 routes,
non-destructive Playwright run). This plan turns each finding into an
implementation package with its root cause already identified.

Execution shape: one workflow, five parallel implementation packages in
isolated worktrees, then integrator (parent) merges, fixes the skills
shape inline, runs the full gates, redeploys, and re-runs the Playwright
audit as the verification package. Each package adds its routes in a new
module file so parallel work cannot conflict on `dashboard_api.rs`;
the integrator registers the modules.

## Already fixed (operations, verified live)

- **Chat WS 503**: root cause was the live gateway process missing
  `PORT_TUI_WS` in its environment (`dashboard_api_chat.rs` returns a
  structured 503 before upgrade when the tui upstream env is unset).
  Gateway restarted with the full troll env; verified: ticket mint
  returns a ticket and `ws://127.0.0.1:10002/api/ws?ticket=…` opens.
  Remaining code work: package P4 adds a serve-time warning when
  `PORT_TUI_WS` is unset so this failure is loud at startup.

## Packages

### P1 — shared-metrics consent (fixes S1, 404 on every page)

- Python: `hermes_cli/web_routers/shared_metrics.py` — GET returns
  `{enabled, send, decided, managed}` from the managed profile's
  `config.yaml` keys `telemetry.shared_metrics.enabled` / `.send`
  (logic in `observability/shared_metrics_consent.py`); PUT `{enabled, send}`
  writes the same keys.
- Rust: new `dashboard_api_consent.rs` with GET+PUT, profile-scoped via
  existing config helpers in `dashboard_api.rs`. `managed: false`
  (this port has no managed-install concept).
- Accept: both verbs return the Python shape; no 404 on any page load.

### P2 — cron delivery targets + sessions empty count (fixes `/cron`, `/sessions` crashes)

- Python: `web_routers/cron.py:808` GET `/api/cron/delivery-targets`
  returns `{targets: [{id, name, home_target_set, home_env_var}, …]}`
  starting with the implicit `local` target, plus configured gateway
  platforms. `web_routers/sessions.py:645` GET `/api/sessions/empty/count`
  returns `{count}` (empty = no message rows, ended, non-archived).
- Rust: new `dashboard_api_targets.rs`. Targets from the profile's own
  config (platform home-channel presence only, never secret values).
  Count via own-profile store (`hermes-store` session repo; add the
  count query there if missing). DELETE sibling stays out of scope.
- Accept: `/cron` and `/sessions` render headings, no page errors.

### P3 — skills list shape (fixes `/skills` blank page) — integrator inline

- Root cause: SPA `getSkills` expects a bare `SkillInfo[]` array
  (`web/src/lib/api.ts:806`); Rust `list_skills` returns
  `{"skills": [...]}`. Iterating the object throws
  "e is not iterable" and blanks the page.
- Fix: return the bare array from `list_skills`; add a regression test
  asserting the top-level JSON value is an array. Verify field set
  against Python's skills route and `SkillInfo` in `api.ts`.

### P4 — chat workspaces + startup warning (fixes `/chat` 404)

- Python: `web_routers/chat_workspaces.py:76` GET `/api/chat/workspaces`
  returns `{projects, repos, default_cwd, home, scan_enabled}`.
- Rust: same route in `dashboard_api_chat.rs` returning the honest
  empty state (`projects: []`, `repos: []`, real `default_cwd`/`home`,
  `scan_enabled: false`) — this port has no projects DB yet; record as
  inventory, not a fake. Plus a `serve.rs` startup warning when
  `PORT_TUI_WS` is unset/invalid.

### P5 — config raw GET/PUT (fixes `/config` 404)

- Python: `web_routers/analytics.py:33` GET `/api/config/raw` returns
  `{yaml, path}` (empty string when missing); PUT replaces the whole
  document after YAML-mapping validation.
- Rust: new `dashboard_api_config_raw.rs` (or fold into P1's module),
  profile-scoped, reusing the atomic config write helpers.

### P6 — providers oauth list (fixes `/env` 404)

- Python: `web_routers/oauth.py:683` GET `/api/providers/oauth` returns
  `{providers: [{id, name, flow, cli_command, docs_url, disconnect_hint,
  disconnect_command, disconnectable, status, …}]}`.
- Rust: new `dashboard_api_oauth.rs`; catalog from `hermes-providers`
  profile metadata, status from own-profile credential presence only
  (no secret values; preview semantics mirror Python). Mutating
  sub-routes (start/submit/poll/delete) stay out of scope.

### P7 — gateway migrate backends plan (fixes `/system` 404)

- Python: `web_routers/backend_migration.py:592` GET
  `/api/gateway/migrate/backends/plan` returns
  `{applied, dry_run, exit_code, plan, report, run, profile, commands}`.
- Rust: new `dashboard_api_migrate.rs` returning the dry-run body in
  the exact SPA shape with a nothing-to-do plan (a Rust home has no
  older Python backends to move). Derive field-for-field from
  `_plan_view`/`_report_view` and the SPA System page usage.
  Highest-uncertainty package; acceptance is the System page rendering
  its migration card empty-state with no console errors. The `apply`
  POST stays out of scope (destructive).

## Verification package (integrator, after merge)

1. `cargo test --workspace`, clippy `-D warnings`, fmt — all clean.
2. Release build, deploy to `~/.hermes-agent-rs/hermes`, restart live
   services with the full troll env.
3. Re-run `docs/playwright-audit/audit.mjs` against 10002. Acceptance:
   zero page errors on all 19 routes; zero same-origin 404s (external
   font CSS remains a documented policy artifact); `/chat` opens its
   socket; `/cron`, `/sessions`, `/skills` render headings.
4. Add a resolution addendum to the audit doc; checkpoint minor bump.

## Out of scope for this wave

- All mutating siblings (delete-empty, oauth start/submit, migrate
  apply, consent PUT is included in P1 only because it is the GET's twin
  and config-key scoped). These need their own destructive-action audit
  pass with explicit user approval per action class.
- Projects/repos discovery behind `/api/chat/workspaces` (P4 returns
  the honest empty state).
