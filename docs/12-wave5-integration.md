# 12 — Wave 5 integration record and final (C5) audit

## Merged

| Package | Crate | Tests | Contents |
|---|---|---|---|
| A | hermes-update | 59 | Update lock, JSON receipts, handoff/early-recovery journal, fleet registry, git-CLI custody (fixed argv), gix read-only inspection, zip-slip-safe bundles |
| B | hermes-installer | 43 | systemd/launchd/s6/Windows unit renderers (goldens, env-file ports only), download→verify→install flow, deterministic bundle manifest, cargo-dist config builder |
| C | hermes-voice | 66 | VAD/barge-in state machines on synthetic PCM, wake/playback traits, GPT-Live SDP backend; cpal/rodio/sherpa behind features |
| D | hermes-evals | 36 | RESULT_JSON battery orchestrator/worker, postmortem/compaction/wire-canary scenarios, read-only forensics on snapshot copies |
| E | hermes-ci | 43 | File classifier, nextest/cargo-deny/cargo-audit config renderers, WAL-layout guard, additive dual-subsystem status_report in hermes-observe |
| F | hermes-desktop-bridge | 19 | HMAC ticket auth (expiry/replay), typed channel registry, liveness tracker, mutation guard; Electron shell stays TS upstream |

Root configs placed from hermes-ci fixtures: `deny.toml`,
`audit.toml`, `.config/nextest.toml`. Integrator decision: `deny.toml`
also allows `Unicode-3.0` (unicode-ident via proc-macro2, ecosystem-wide;
project crates remain MIT OR Apache-2.0). Pinned tool versions
(cargo-deny 0.22.3, nextest 0.9.152) were not installed on this host;
configs validated for TOML shape/goldens only — re-validate at first
pinned run.

## Gates (integrator-run)

- `cargo test --workspace`: **1532 tests, all pass** (1260 + 272 Wave 5)
- `cargo clippy --workspace --all-targets -- -D warnings`: clean
- `cargo fmt --all -- --check`: clean
- Constraint greps: no port literals in Wave 5 sources or configs; the
  only new SQLite open is evals forensics with `SQLITE_OPEN_READ_ONLY`
  on caller-provided snapshot copies

## C5 final audit

- **Test matrix**: `docs/13-ported-test-matrix.md` maps all 9264
  upstream Python test files (by bucket) to green/subset/deferred.
  Rust side: 1532 tests, 40 crates. Subset buckets sample behavior per
  the swarm plan; deferred depth is listed honestly there.
- **Troll**: `troll app show hermes-agent-rs` confirms permanent
  gateway=10001, dashboard=10002, tui-ws=10003, a2a=10004;
  `troll doctor` reports all checks ok (config, ranges, registry,
  locking, probe, service). No code hardcodes these numbers.
- **Import/drill**: live CLI drill on a throwaway profile
  (`HERMES_HOME=$(mktemp -d)`): two `--oneshot` echo turns persisted
  roles `[system, user, assistant, user, assistant]` in the profile's
  own WAL `state.db`; `doctor` resolves paths under that home only.
  Foreign-format import is covered by hermes-store portability tests
  (Wave 4).
- **Checkpoints**: 0.2.0 (W0), 0.3.0 (W1), 0.4.0 (W2), 0.5.0 (W3),
  0.6.0 (W4), 0.7.0 (W5) — each integrator-verified before push.

## Remaining known gaps (post-port parity work, not Wave 0-5 scope)

Live hardware/browser/voice paths behind features (chromium CDP,
Discord live gateway, Matrix live client, cpal capture, rodio
playback, sherpa wake, whisper local STT); PTY terminal; summarising
context compression; full CLI parity; ops scripts, Docker packaging,
perf guards (see docs/13). Host disk pressure forced two
`cargo clean` cycles; worktree targets were deleted per package.

Version: **0.7.0** (`checkpoint/0.7.0`).

## Post-0.7.0 flake fix (0.7.1)

Two lock-release tests (hermes-pm `lock`, hermes-daemon `pid_lock`)
flaked under parallel load: `flock` locks live on the open file
description, and a child forked by a parallel test transiently
inherits the lock fd, so the probe legitimately sees the lock held
for milliseconds after the holder closes its fd. Both tests now poll
with a 2s bounded deadline. Verified: hermes-pm lib suite 6/6 green,
full workspace (`--no-fail-fast`) 1532 green twice on this tree.
