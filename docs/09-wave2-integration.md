# 09 — Wave 2 integration record

Wave 2 landed 10 packages in isolated worktrees; the integrator merged
each crate into this workspace and stripped per-crate `[workspace]` tables.

## Merged

| Package | Crate(s) | Contents |
|---|---|---|
| E | hermes-config, hermes-secrets | File backend (serde-saphyr adapter, layered deep merge, atomic `set`), secrets sources, owned `credentials.db`, migration subset v12..57 |
| C2 | hermes-security | Secret scanner (linear + bounded fancy passes), approval gate, audit writer, credentials |
| A1 | hermes-llm | Anthropic Messages + Codex wires, unified FakeTransport FIFO |
| A2 | hermes-providers | Provider registry detection, credential pool, classifier, pricing |
| D | hermes-context | Assembler + memory + compressor (PromptFacts extended) |
| B | hermes-agent | Recovery: retry/classify, overflow compaction, steer queue, interrupts |
| C1 | hermes-tools | Tool breadth: 99 tests, executor |
| F | hermes-observe | Status, metrics, pricing oracle trait |
| G | hermes-skills | Discovery, frontmatter, manifest, bundles (scanner re-exported) |
| H | hermes-cron | Scheduler, tick lock, delivery seams |

## Integrator fixes

1. `hermes-cli`: `..Default::default()` on the extended `PromptFacts`.
2. `hermes-skills`: deleted the duplicate `ScanFinding`/`SecretScanner`;
   types are owned solely by `hermes-security` and re-exported.
3. Root workspace gained 5 members; one root `Cargo.lock` regenerated.

## Gates (run by the integrator on this tree)

- `cargo test --workspace`: **505 tests, all pass**
- `cargo clippy --workspace --all-targets -- -D warnings`: clean
- `cargo fmt --all -- --check`: clean
- Constraint greps: no foreign-DB opens, no hardcoded ports

## Deviations carried into Wave 3

- B overflow compaction drops the middle of the working transcript only;
  a summarising durable rewrite matching Python is a follow-up.
- D compression is extractive (no LLM summariser yet).
- E migration covers a v12..57 subset with per-version reporting.
- F `RedactFn` is identity until wired to the C2 scanner at composition.
- Pricing oracle adapter (providers ↔ observe) lands with composition.
- H delivery/turn execution are seams until the Wave 3 gateway exists.

Version: **0.4.0** (`checkpoint/0.4.0`).
