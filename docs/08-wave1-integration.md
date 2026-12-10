# Wave 1 integration record

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

## Landed crates

| Crate | Contents |
|---|---|
| `hermes-store` (extended) | Session/Message/Lineage repo impls, `SessionPort`, reconcile-columns init, FTS search, read-only store door, busy-jitter writes. |
| `hermes-llm` | Frozen transport contract, OpenAI-chat reqwest wire, hand-rolled SSE accumulator, scripted `FakeTransport` (+ shared-log and script shims used by agent tests). |
| `hermes-agent` | Turn loop skeleton: persist-before-execute, `IterationBudget`, `TurnRetryState`, stream-preferred calls with complete fallback, tool rounds, cancellation. |
| `hermes-tools` | Registry + dispatch pipeline (coercion, closed-schema checks, panic containment) and a full `read_file` tool.44 tests at package level. |
| `hermes-context` | `prompt_min` tier assembly only (full assembler is Wave 2). |
| `hermes-cli` | `hermes` binary: version early-exit, `-p` profile pre-scan, clap tree, reedline REPL + `--oneshot`, doctor. Wired to real store/agent/transport/tools at integration. |

## Gate results (integrator-run, this checkout)

- `cargo test --workspace`: all suites green (217 tests by suite sum).
- `cargo clippy --workspace --all-targets -- -D warnings`: clean. `cargo fmt --check`: clean.
- Vertical slice (manual, temp home): `hermes -p coder chat --oneshot` twice with no provider key (echo transport) persisted
  `system, user, assistant, user, assistant` into `<temp-profile>/state.db`; system seeded once; second run resumed the same session.

## Integrator fixes during merge

- Discarded C and E stub `hermes-llm` crates and E stub `hermes-agent`; deleted CLI `DemoSessionPort` (JSONL). CLI now opens the profile's own `state.db` via `StoreHolder` (live-Python-DB guard intact) and seeds the prompt_min system row once per session.
- CLI transport: real OpenAI-chat wire when `OPENAI_API_KEY`/`HERMES_LLM_API_KEY` is set (optional `HERMES_LLM_BASE_URL`, `HERMES_LLM_MODEL`); offline echo otherwise.
- `FakeTransport`: added `with_shared_log`, `script_complete`, `script_stream`, `call_count` shims so agent ordering/retry tests run against the real fake. `NormalizedResponse::text` helper added.
- Retry test rescripted to the real fake's single-FIFO consumption order.
- Root workspace: 5 new members, single lockfile regenerated. Per-crate `[workspace]` tables stripped.

## Carried into Wave 2

- Agent recovery ladder (restart flags are data only), empty-response guards, stop gates, compression hook.
- Provider breadth beyond OpenAI-chat, credential pool, error-classifier fallback ladder.
- Tool breadth beyond `read_file` (file write/patch, terminal, process management, search), concurrent executor.
- Security gate/redaction crates do not exist yet; tools currently dispatch without the Python approval pipeline.
- Context: full assembler, compression, token estimation beyond rough counts.
- Store: version-gated data migrations, legacy FTS layouts, divert/encoding edges, OFD guard.
