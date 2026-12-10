# 11 — Wave 4 integration record

Wave 4 landed 9 packages in isolated worktrees. Eight are new crates;
store portability (G) extended `hermes-store` additively (new
`portability` module + rusqlite `backup` feature; integrator verified
the diff touches nothing else).

## Merged

| Package | Crate | Tests | Contents |
|---|---|---|---|
| A | hermes-browser | 41 | CDP supervisor (port 0 + DevToolsActivePort in tempdir), janitor, vault confinement, IMDS/SSRF guard, cua JSONL; live chromiumoxide behind feature (default off) |
| B | hermes-media | 38 | Vision/TTS/STT/image/video provider traits, ffmpeg sidecar (fixed argv), piper sidecar; whisper-rs/cpal/rubato features default off |
| C | hermes-extensions | 39 | rmcp MCP host (park/recycle, elicitation decline-not-block), wasmtime plugin sandbox, hooks consent gate |
| D | hermes-lsp | 47 | Hand-rolled Content-Length framing, document lifecycle, diagnostics debounce/version gating, fake-server tests (fake server bin kept as test fixture) |
| E | hermes-goals | 49 | Single-schema GoalState over StateMetaStore trait (NO own DB), CAS transitions, judge counters, loop runner |
| F1 | hermes-kanban | 24 | Own `kanban.db` (rusqlite, foreign names refused), CAS claim/dispatch, lease expiry, 6-way exits, PR exact-head rule |
| F2 | hermes-bots | 74 | Fanout runner (max 8 concurrent, JoinSet, per-adapter timeouts), adapter registry/drain |
| G | hermes-store (additive) | ~13 new | Export via backup API, atomic whole-import, retired-session fence, schema-version gate, Claude/Codex foreign import |
| H | hermes-pm | 47 | Facts durable_write (fsync+rename, torn-tail tolerant), fd-lock, fixed-argv uv runner, generations/leases/GC, extras corpus model |

## Integrator fixes

- Stripped per-crate `[workspace]` tables, targets, per-crate locks.
- Root workspace gained 8 members (34 crates total); one root lock.
- One copy-path slip (store `lib.rs` landed at crate root) caught by
  the first compile and fixed; the merged tree is what was tested.
- Removed the 9 merged worktrees.

## Deviations recorded by package authors

- A: live chromium launch behind `live` feature (chromiumoxide 0.9.1
  pre-1.0); default build tests supervisor logic via a launcher seam.
- B: whisper-rs local STT, rubato resampling, and cpal capture behind
  features (native/audio deps); offline core is the default.
- G: foreign timestamps preserved when present (Python drops them;
  superset behavior, recorded); backup API chosen over VACUUM INTO.
- Structured per-package evidence again mostly empty from the runtime;
  verification is the integrator-run gates below.

## Gates (integrator-run on this tree)

- `cargo test --workspace`: **1260 tests, all pass** (888 base + 372 Wave 4)
- `cargo clippy --workspace --all-targets -- -D warnings`: clean
- `cargo fmt --all -- --check`: clean
- Constraint greps: no hardcoded ports in any Wave 4 crate; the only
  SQLite open outside `hermes-store` is kanban's own path-guarded DB;
  goals opens no DB at all

Version: **0.6.0** (`checkpoint/0.6.0`).
