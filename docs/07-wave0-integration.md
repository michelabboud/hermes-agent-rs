# Wave 0 integration record

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

## Landed crates

| Crate | Contents |
|---|---|
| `hermes-yaml` | YAML adapter over serde-saphyr 3.0.0 (comments feature). Coordinator YAML decision: serde-saphyr behind this adapter. |
| `hermes-home` | `HomeResolver`, profile validation (`^[a-z0-9][a-z0-9_-]{0,63}$`), own-path helpers. |
| `hermes-session-rules` | Pure automation and hosted-rooms codecs, canonical JSON, validators. Storage-free. |
| `hermes-secrets` | `SecretSource` trait, fail-closed task-local `ProfileScope`, `UnscopedSecretError`. No credentials DB yet (Wave 2). |
| `hermes-config` | `ConfigStore` trait + in-memory impl: deep merge, `${VAR}` expansion, signature reload, last-good fallback. |
| `hermes-contracts` | Storage-free `SessionPort`, `ToolRegistry`, `DeliveryPort` traits and error taxonomy. |
| `hermes-store` | Frozen SCHEMA35 DDL (10 consts, recount at integration), single-writer `StoreHolder` skeleton, repo traits declared. No repo verbs yet. |

## Gate results (integrator-run, this checkout)

- `cargo test --workspace`: 86 passed, 0 failed (config 21, contracts 5, home 12, secrets 9, session-rules 20, store 5 incl. schema inventory, yaml 14).
- `cargo clippy --workspace --all-targets -- -D warnings`: clean.
- `cargo fmt --all -- --check`: clean.
- Constraint greps: no literal ports in Rust sources; `state.db` appears only as own-path construction, DDL text, and the live-DB guard.

## Integrator fixes during merge

- `hermes-secrets`: added `ProfileScope::try_new` + `is_valid_profile_name` sharing the `hermes-home` grammar, closing the critic's profile-divergence flaw.
- `hermes-store`: `open_own_db` now refuses the Python live default DB path (`.../.hermes/state.db`) before creating anything. Import into an owned DB instead.
- Root workspace: single `Cargo.toml` (resolver 3), `rust-toolchain.toml` pinning 1.98.1, single `Cargo.lock`. Per-crate `[workspace]` tables and locks stripped.

## Carried into Wave 1

- Store repo verbs: append/load messages, `_reconcile_columns`, version-gated data migrations, legacy FTS layout, ro read pool, OFD guard.
- `hermes-home` root is lexical; Python resolves symlinks. Decide at Wave 1 whether to canonicalize.
- Two env-expansion grammars exist (path expansion in `hermes-home`, config expansion in `hermes-config`), both Python-derived; keep separate unless a consumer needs one grammar.
- Config file backend and migration ladder v12..57 behind `ConfigStore`; real secret sources (command/env-file; vault DBs later).
- No frozen signature list existed before Wave 0; `hermes-contracts` plus the surfaces above are now the frozen contracts-v1 baseline. Changes need coordinator + consumer recompiles.
