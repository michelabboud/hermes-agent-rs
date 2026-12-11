# Vetting record: regex edge for hermes-cron (rule 1.5)

- Addition (wave 8): `regex = "=1.13.2"` dependency edge on
  `hermes-cron` (crates/hermes-cron/Cargo.toml) for its
  `prompt_scan` module (cron prompt injection scan).
- Why this crate: regex 1.13.2 is already pinned identically in
  `hermes-security` (`crates/hermes-security/Cargo.toml`) and was
  already present throughout Cargo.lock before this edge. The
  hermes-cron edge adds **no new external crate or version** —
  Cargo.lock grows by dependency-edge lines only (same shape as the
  wave-7 serde_json edge recorded in
  [serde-json-vetting.md](serde-json-vetting.md)).
- Alternatives considered: `fancy-regex` (also already locked via
  hermes-security) was rejected for this edge — only the
  `forget_rules` pattern needs lookbehinds, and that one pattern is
  hand-rolled in `prompt_scan.rs` with unit tests, so the linear-time
  `regex` engine covers every other pattern. Hand-rolling all
  fourteen patterns without a regex engine was rejected as
  needless parity risk against the upstream Python patterns.
- First-party edges: none added with this edge. The scan lives in
  `hermes-cron` itself (not `hermes-security`) per the wave-8
  daemon-cron assignment, keeping the feature inside its assigned
  crates.
