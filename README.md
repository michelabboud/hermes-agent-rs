# hermes-agent-rs

Research and migration planning for a Rust version of Hermes Agent.

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10). This repository currently contains investigation documents only. No Rust code exists yet.

## Goal

Migrate `~/projects/hermes-agent` (Python) to Rust, block by block. This first pass pins down the building blocks and every workflow they implement, so the port can be planned against evidence rather than guesses.

## Read in this order

1. [Method and coverage](docs/00-method-and-coverage.md) - how the research ran and what it missed.
2. [Workflow catalogue](docs/01-workflow-catalogue.md) - every workflow: trigger, steps, state, outputs, error paths, owners, tests.
3. [Workflow index](docs/workflows-index.md) - flat list of catalogue entries by section.
4. [Building blocks and Rust map](docs/02-building-blocks-and-rust-map.md) - components, interfaces, proposed Rust crates, migration order.
5. [Slice reports](docs/slices/) - the 16 full subsystem reports behind the synthesis. Start here for depth on any one area.
6. [Completeness critic](docs/03-completeness-critic.md) and [unresolved gaps](docs/04-unresolved-gaps.md) - what is still missing. Read before trusting coverage claims.

## Status

Research complete for the 16 assigned slices; overall coverage **partial**. Known unowned families: the update pipeline, kanban, LSP service, goals and loops, bot fan-out, `session_rules`, evals, bootstrap installer, and live voice. See the gaps document for the full follow-up list.

## Next step

Assign one research owner per gap family, then freeze the crate map in `docs/02` into a phased port plan.
