# 10 — Wave 3 integration record

Wave 3 landed 9 packages in isolated worktrees against the frozen F3a
`PlatformAdapter` contract (adapter.rs verified byte-identical after
merge). Troll permanent reservation executed at wave start:
`hermes-agent-rs` gateway=10001, dashboard=10002, tui-ws=10003,
a2a=10004 — consumed only as `PORT_*` env vars in code.

## Merged

| Package | Crate | Tests | Contents |
|---|---|---|---|
| A | hermes-gateway | 40 | Registry, router via SessionPort trait, admission ladder, ledger-before-send, webhook HMAC + idempotency, axum API (health/runs/SSE) |
| B | hermes-telegram | 28 | Bot API adapter, injectable base URL, poll loop, per-chat FIFO, 429 budget, webhook mode; stub-server test on port 0 |
| C | hermes-discord | 40 | twilight model types + REST adapter, dedup, paced 429, slash/thread/view builders; live gateway behind `live-gateway` feature |
| D | hermes-slack | 30 | Socket Mode adapter, thread watermarks, Block Kit builders, SSRF guard, fake-transport tests |
| E1 | hermes-matrix | 45 | Adapter + sanitizer + DM rule + session-store guards; live client behind feature |
| E2 | hermes-platforms | 125 | Signal/email/SMS/Teams/Line/Mattermost/IRC/Buzz/Blue/Photon/SimpleX/ntfy/Raft/A2A contracts and builders over injectable transport |
| F | hermes-tui-gateway | 18 | axum WS JSONRPC dispatch (canonical + legacy), SRQ modals, replay rings; live WS test on port 0 |
| G | hermes-acp | 24 | ACP over stdio framing, gateway-projection + in-process modes, cancel; duplex-transport tests |
| H | hermes-daemon | 33 | `hermes-gateway` bin: PID-lock (fd-lock), supervision/drain, dashboard routes on PORT_DASHBOARD |

## Integrator fixes

- Stripped per-crate `[workspace]` tables (including a file-leading one
  in hermes-tui-gateway) and per-crate `target/`/`Cargo.lock`.
- Root workspace gained 8 members (26 crates total); one root lock.
- Removed the 9 merged worktrees after copying (also freed ~8 GB;
  host disk was at 100% — flagged, root `target/` retained for
  incremental builds).

## Deviations recorded by package authors

- D (Slack): slack-morphism 2.34 verified current but has no injectable
  transport seam, so Socket Mode framing is manual over
  tokio-tungstenite 0.30 (spec-sanctioned deviation, in crate docs).
- C (Discord): live gateway connection behind `live-gateway` feature;
  default build is REST + pure logic over injected inbound source.
- E1 (Matrix): live homeserver client behind a Cargo feature (default
  off); adapter logic tested offline over a client seam.
- H (daemon): systemd user-bus notification is std-only `sd_notify`
  behind a feature, no zbus dependency.
- Structured per-package evidence mostly came back empty from the
  workflow runtime; integration was verified directly by the
  integrator-run workspace gates below.

## Gates (integrator-run on this tree)

- `cargo test --workspace`: **888 tests, all pass** (506 base + 382 Wave 3)
- `cargo clippy --workspace --all-targets -- -D warnings`: clean
- `cargo fmt --all -- --check`: clean
- Constraint greps: no hardcoded ports (env `PORT_*` only), no foreign
  DB opens (gateway uses SessionPort trait only; matrix store-path
  guard rejects `state.db`/`credentials.db`), tests bind `127.0.0.1:0`

Version: **0.5.0** (`checkpoint/0.5.0`).
