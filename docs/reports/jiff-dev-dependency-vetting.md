# Vetting record: jiff dev-dependency in hermes-cli (rule 1.5)

- Addition: `jiff = "=1.1.1"` as a **dev-dependency only** of `hermes-cli`
  (crates/hermes-cli/Cargo.toml), used by tests to construct a
  `jiff::ZonedDateTime` when seeding `hermes-cron` jobs. No production
  code links jiff through hermes-cli.
- Why this crate: jiff is already a workspace dependency
  (`hermes-cron =1.1.1`, `hermes-daemon =1.1.1`, `hermes-security 1.1.1`
  in their Cargo.toml files), so the hermes-cli dev edge adds **no new
  transitive dependencies** — Cargo.lock grew by 4 edge lines only
  (hermes-cron, hermes-kanban, hermes-security, jiff on hermes-cli).
- Version: pinned exact `=1.1.1`, matching the existing workspace pins.
- Alternatives considered: none needed — the type under test
  (`CronStore::create_job`) takes `jiff::ZonedDateTime`, so tests must
  construct that exact type; no other crate provides it.
- First-party edges added in the same change (no vetting required,
  playbook 1.5 scope is third-party): `hermes-security`, `hermes-cron`,
  `hermes-kanban` path dependencies of hermes-cli.

Recorded at wave-5 close-out (0.19.16) from tree evidence; the Cargo.toml
comment carries the same note.
