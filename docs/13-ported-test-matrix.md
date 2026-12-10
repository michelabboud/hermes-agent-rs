# 13 — Ported-test matrix (C5 audit)

Upstream Python suite: **9264 test files** under `~/projects/hermes-agent/tests`
(counted 2026-12-10, `test_*.py`). The Rust port carries **1532 tests**
across 40 crates, written per behavior from the slice reports
(`docs/slices/`) and the Wave 0-5 plan (`docs/06`), not as a 1:1 file
port. Status is per upstream test bucket:

| Upstream bucket | Files | Status | Rust evidence |
|---|---:|---|---|
| tests/_fixtures | 0 | n/a | Fixtures |
| tests/acp_adapter | 96 | subset | Wave 3 ACP sampled |
| tests/agent | 1382 | subset | Wave 1-2: turn loop, retry, recovery sampled |
| tests/approval | 89 | subset | hermes-security approval gate sampled |
| tests/bots | 30 | subset | Wave 4 fanout runner sampled |
| tests/browser | 39 | subset | Wave 4 browser sampled; live CDP feature-gated |
| tests/ci | 73 | subset | Wave 5 hermes-ci configs/guards sampled |
| tests/compat | 0 | n/a | Empty |
| tests/computer_use | 11 | subset | Wave 4 cua JSONL sampled |
| tests/conformance | 6 | subset | Sampled |
| tests/contracts | 181 | subset | hermes-contracts tested; sampled |
| tests/cron | 218 | subset | Wave 2 cron sampled |
| tests/dashboard | 1 | subset | Wave 3 daemon dashboard routes sampled |
| tests/desktop | 2 | subset | Wave 5 bridge contracts sampled; Electron stays TS |
| tests/docker | 34 | deferred | Container packaging not ported (installer units only) |
| tests/docs_site | 9 | deferred | Docs-site tests not ported |
| tests/e2e | 177 | subset | Vertical slice + CLI drill |
| tests/evals | 3 | subset | Wave 5 evals harness sampled |
| tests/fakes | 0 | n/a | Test doubles |
| tests/fixtures | 5 | n/a | Test fixtures/harness, not behaviors |
| tests/gateway | 2240 | subset | Wave 3: core+api and adapters sampled; live gateway paths feature-gated |
| tests/hermes_agent | 3 | subset | Sampled in agent crate |
| tests/hermes_cli | 2309 | subset | CLI skeleton, config/setup/doctor/model; full parity deferred |
| tests/hermes_platform | 11 | subset | Wave 3 platforms sampled |
| tests/install | 0 | n/a | Empty |
| tests/installation | 1 | subset | Wave 5 installer sampled |
| tests/integration | 1 | subset | Cross-crate flows sampled |
| tests/manual | 0 | n/a | Manual tests |
| tests/monitoring | 6 | subset | hermes-observe sampled |
| tests/neutral | 7 | subset | Sampled in owning crates |
| tests/perf_guards | 1 | deferred | No perf gate ported |
| tests/persistence_sqlite | 384 | subset | Store + portability sampled; migration v12..57 subset |
| tests/plugins | 182 | subset | Wave 4: wasmtime sandbox + MCP host sampled |
| tests/pm | 180 | subset | Wave 4 hermes-pm sampled |
| tests/providers | 27 | subset | Waves 1-2 wires/registry sampled |
| tests/scripts | 236 | deferred | Ops scripts not ported (hermes-ci covers configs/guards only) |
| tests/secret_sources | 4 | subset | Wave 2 secrets sources sampled |
| tests/security | 1 | subset | hermes-security sampled |
| tests/session_rules | 2 | green | Small surface; hermes-session-rules tested |
| tests/skills | 37 | subset | Wave 2 skills sampled |
| tests/speech | 36 | subset | Wave 5 voice fake-audio sampled; sherpa/cpal feature-gated |
| tests/terminal_backends | 76 | subset | Foreground terminal; PTY deferred |
| tests/tools | 620 | subset | Wave 2 breadth; foreground terminal only (no PTY) |
| tests/tui_gateway | 452 | subset | Wave 3: JSONRPC dispatch surface + sampled flows |
| tests/utils | 22 | subset | Helpers absorbed into owning crates |
| tests/verify | 4 | subset | hermes-evals sampled |
| tests/(loose) | 66 | subset | Mixed; sampled across crates |

Legend: **green** = bucket's behaviors covered by Rust tests at parity
for its (small) surface; **subset** = representative behaviors ported
and tested, remainder deferred to follow-up parity work; **deferred** =
not ported in Waves 0-5; **n/a** = fixtures/harness.

Known deferred depth inside subset buckets (see wave docs 07-12):
PTY terminal, summarising context compression, live CDP/Discord/
Matrix/voice hardware paths (feature-gated), full CLI parity,
ops scripts, Docker packaging, perf guards.
