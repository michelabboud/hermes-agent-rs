# hermes-agent-rs

Research and migration planning for a Rust version of Hermes Agent.

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10). This repository contains investigation documents only. No Rust code exists yet.

## Goal

Migrate `~/projects/hermes-agent` (Python) to Rust, block by block. The research pins down the building blocks and every workflow they implement, so the port can be planned against evidence rather than guesses.

## Read in this order

1. [Method and coverage](docs/00-method-and-coverage.md) - how the research ran across three passes and what remains open.
2. [Workflow catalogue](docs/01-workflow-catalogue.md) - every workflow: trigger, steps, state, outputs, error paths, owners, tests. Supplements at the end cover the gap families and remainder surfaces.
3. [Workflow index](docs/workflows-index.md) - section map of the catalogue plus supplement slice links.
4. [Building blocks and Rust map](docs/02-building-blocks-and-rust-map.md) - components, interfaces, proposed crates, corrections, canonical owners, migration order.
5. [Slice reports](docs/slices/) - 40 full subsystem reports behind the synthesis. Start here for depth on any one area.
6. [Crate matrix](docs/05-crate-matrix.md) - latest-stable crate per need, with runner-ups and risks.
7. [Rust swarm port plan](docs/06-rust-swarm-port-plan.md) - phased work packages for a muse-ember-1.1 swarm.
8. [Completeness critics](docs/03-completeness-critic.md) and [unresolved gaps](docs/04-unresolved-gaps.md) - what the critics falsified and what tails remain.

## Status

Three research passes cover the full top level: 16 first-pass slices, 9 gap families and 7 deep-body slices in pass two, and 8 remainder surfaces (discord/slack/telegram adapters, ACP, the pm package, tui_gateway, gateway core/api_server, desktop/shared) in pass three. Known remaining tails are listed in the gaps document; test bodies were sampled rather than line-read everywhere.

## Next step

Freeze the crate map into a phased port plan, starting with the components the syntheses mark as clean ports.
