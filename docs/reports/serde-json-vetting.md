# Vetting record: serde_json edge for hermes-cron (rule 1.5)

- Addition (wave 7): `serde_json = "=1.0.157"` dependency edge on
  `hermes-cron` (crates/hermes-cron/Cargo.toml) for its suggestions and
  blueprint catalog JSON handling.
- Why this crate: serde_json 1.0.157 is already pinned identically in
  `hermes-skills` and `hermes-cli` and was already present throughout
  Cargo.lock before this edge. The hermes-cron edge adds **no new
  external crate or version** — Cargo.lock grew by dependency-edge
  lines only (verified by the wave-7 gates verifier: +3 lines total,
  all first-party path edges plus this serde_json edge).
- Alternatives considered: none needed — the suggestions/blueprint
  stores persist JSON, and serde_json is the workspace-standard parser
  already vetted with the identical pin.
- First-party edges added in the same wave (no vetting required,
  playbook 1.5 scope is third-party): `hermes-goals` path deps of
  `hermes-store` and `hermes-cli` (acyclic: hermes-goals depends only
  on hermes-session-rules).

Recorded at wave-7 close-out (0.19.18) from tree evidence, as owed by
the wave-7 suggestions writer. See also
[jiff vetting record](jiff-dev-dependency-vetting.md).
