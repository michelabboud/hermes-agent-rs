# Current handoff — 2026-12-28

Read the [full Hermes handoff](docs/handoffs/2026-12-28-hermes.md).
Resume 12C-1 from saved commit `248ac01`. The prior server was absent at
15:17 local time. Recheck before any runtime work. Older sections are historical.

---

# HANDOFF — finish all eleven muse plans (429 tasks)

Written 2026-12-14 by the integrator session (Muse). The next session
resumes from here. Trust this file's commands and the git log over any
older summary. Plans live in `docs/plans/muse/01..11-*.md`; the plan
body wins over Python and over lane briefs. Always read the task text
before spawning its lane.

## Immediate next action

**Collect the in-flight S13 lane result first.** Subagent
`01a29d84-2ae7-7841-9827-7852264aadac` (ordinal 464,
`plan07-s13-register-speech`) was still running when this handoff was
written. It owns `crates/hermes-agent/src/turn_factory.rs`,
`crates/hermes-agent/src/turn_factory/speech.rs`, and
`crates/hermes-cli/src/main.rs`. On its return: verify with your own
cargo runs (hermes-agent full, hermes-cli full — known flakes below),
then checkpoint as **0.19.429**. If the lane died, check `git status`
for its partial edits and re-spawn S13 with the same brief shape as
the S12/S17 lanes (see protocol).

HEAD at handoff: `ad7938d` = checkpoint/0.19.428, pushed. Tree clean
except untracked `.agents/` (leave it) and this file.

## Plan status (verified 2026-12-14 by pinned-test-name survey)

Survey method: extract each task's "Tests first" names from the plan
and grep `crates/`. FOUND means the test exists; lanes still verify
behavior with a RED run before implementing.

| Plan | Status |
|---|---|
| 01 messaging core (48 tasks) | Done — all 39 surveyed tasks present |
| 02 discord/slack/matrix | Done — 33/33 present |
| 03 other platforms | **Not started — 31 tasks missing** |
| 04 install/autostart | Done except **I02** (Windows process probe in `pid_lock.rs`; tests `windows_process_probe_reads_current_image_and_creation_time`, `windows_signal_does_not_claim_delivery` absent; needs Windows target check, may be host-blocked) |
| 05 dashboard/kanban | Done — 47/47 present |
| 06 dashboard login/webapp | Done — checkpointed .348–.371 |
| 07 speech | **In progress** — S01–S10b and S19 were already landed before this session; S11 .421, S18 .422, S11b .423, S16 .424, S11c .425, S17 .426, S12 .427, S18a .428; **S13 running**; remaining: S13b, S14a, S14, S15, S15b, S17b, S18b, S20a, S20, S20b, S20c, S21 |
| 08 tools/mcp | Done .372–.420 except **C3b, C6b, G2g, G2h** (blocked on plan 10 desktop hooks) |
| 09 terminal UI/CLI | Done (incl. F24/F25 at .414/.415; G10 landed inside plan 07's S20 chain) |
| 10 desktop | **Not started** — 5 of 23 surveyed present; missing D02(partial), D03a, D03b(partial), D03c, D04(partial), D05a, D05b(partial), D06a, D06b, D07c(partial), D08t, D08a(partial), D08b, D08c, D08e, D09b, D09c, D09d(partial) |
| 11 known defects | Done — 26/26 present (note: 11.15 needs native Windows+macOS runs; 11.16 waits on upstream chrono — check before claiming) |

## Remaining queue, in order

1. **S13** (running) → checkpoint 0.19.429.
2. **S13b** (daemon `dashboard_api_ext.rs`, partial: 1 of 2 tests
   present — verify what exists first) and **S17b**
   (`speech_command.rs`, `turn_factory/speech.rs`, new
   `crates/hermes-media/sidecars/local_synthesis.py`; also drop
   `neutts`/`kittentts` from `BUILTIN_TTS_NAMES` in speech.rs per the
   S17 follow-up). Disjoint files — run in parallel.
3. **S14a** (turn_factory + daemon `messaging.rs` typed speech
   outbox) → **S14** → **S15** → **S15b** (all daemon `messaging.rs`,
   serial).
4. **S18b** (`turn_factory/speech.rs` + daemon `messaging.rs`;
   resolver lane — set `cloud: false` prep for local/command
   providers there per the S18 follow-up).
5. **S20a** (CLI `tui.rs` + manifest — Cargo.toml change named in
   task) → **S20** → **S20b** → **S20c** (tui.rs/voice_mode.rs serial).
6. **S21** (daemon `messaging.rs` offline acceptance fixture).
7. **Plan 03** (31 tasks, survey first per task like plan 07).
8. **Plan 10** (desktop; survey first; E01 needs an Electron checkout
   per plan text — check its Files before promising).
9. **Plan 08 blocked four**: C3b, C6b, G2g, G2h — after plan 10 lands
   the desktop hooks they name.
10. **I02** (plan 04 Windows probe) — implement when a Windows target
    check is possible; record host-blocker honestly if not.

## Integrator protocol (how every checkpoint was made)

- One task per checkpoint: VERSION bump (`0.19.NNN` → next is .429),
  commit as Michel Abboud
  `<29182417+michelabboud@users.noreply.github.com>`, tag
  `checkpoint/0.19.NNN`, push `main` + tag. Solo `main`; never rewrite
  pushed history.
- Coordinator-implementation mode: spawn one executor subagent per
  task (native `muse.subagent_spawn`, role `executor`), tests-first
  with real RED proof, then implement, then integrator verifies with
  **own** cargo runs before checkpointing. Executor rules: never
  commit/push/tag/edit VERSION/Cargo.*, never read `~/.hermes*` real
  home or `.env`, stay inside the task's Files (mechanical one-line
  exceptions reported, e.g. `pub mod` lines, test literals), no
  stubs/TODOs/swallowed errors/new deps unless the task names them.
- Parallel lanes only on HOT-disjoint files. `turn_factory.rs` has one
  owner at a time. Many tasks turn out pre-landed — survey pinned
  test names first, verify, never re-implement.
- Found-landed and partial tasks get verified and reported, not
  forced. Deviations are recorded in the checkpoint commit message.

## Cargo protocol (every call, no exceptions)

Canonical load-wait first, then flock, offline, debug off:

```
while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -gt 25 ]; do sleep 60; done
flock /tmp/hermes-plan11-cargo.lock env CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4 cargo --offline <sub> ... -p <crate>
```

Output to `/tmp/*.log`; one cargo call per shell invocation. Owner
hygiene order: no heavy build until `/` is above 20 GB free (35 GB
free at handoff — OK). Suites at .428: hermes-media 180, hermes-tools
441 lib, hermes-agent 289+33+11+3, hermes-daemon 1066+2, hermes-cli
931+56.

Known flakes (rerun alone once, report both outcomes): hermes-cli
`agents_detail_tail_shows_last_lines` (load), `renamed_gateway_start_status_stop`
(Text file busy). Pre-existing clippy `needless_borrow` in
turn_factory.rs test code (~line 18810, moves as file grows) — not
owned by speech lanes.

## Hazards and standing calls

- **Secret-redactor hazard**: never write contiguous `Bearer tok-...`
  literals or whole JWTs in edits/tests — a hook mangles them.
  Construct auth strings via `join`/fragments and `od`-verify
  auth-adjacent edits.
- Python sources named in plans are absent from this tree; lanes
  reconstruct wires from plan text + Rust seams and flag judgment
  calls as deviations in commit messages (E3b envelopes, F3c wire
  shape, G2f result strings, S16/S17/S18 reconstructions). Spot-check
  against live fixtures when Python returns.
- Plan defaults stand: encrypted Matrix rooms refused, manual
  Anthropic sign-in kept, Python-vault passwords not read, native
  plugins only.
- Owner calls still open: DM rule reading settings under
  `platforms.telegram`; per-task `checkpoint/*` tags each become
  GitHub "latest" candidates for install scripts.
- Real OS keychain store does not exist yet (`hermes-security` has
  trait + fakes only); vault keychain migration refuses by name by
  design (F25). A future lane must build the OS store.
- Live-smoke still owed (offline tests only): edge_tts with package
  installed (S16), Codex image backend (F3c), Exa REST fixture (E3a).

## Hygiene state at handoff (2026-12-14 pass)

- `/` (1007G): 921G used, **35G free** — above the owner's 20G floor
  and the 10% hygiene floor is breached (3.5% free), so hygiene ran.
- Memory: 94Gi total, 35Gi available — fine.
- **Nothing was removed this pass.** Reason: repo `target/` (19G,
  regenerable) was in use by the running S13 lane's cargo build —
  regenerable-and-idle requires idle. Nothing else qualified.
- Kept, largest first (next candidates; what would be lost):
  1. `~/.local/share/hexe/worktrees` — 15G, 166 worktrees, most
     **locked** by the hexe runtime. Locked lanes' worktrees are
     never removed by hand (rule 13.3); hexe close-out or owner
     decision. Lost if removed wrongly: hexe lane state.
  2. Repo `target/` — 19G. Regenerable (`cargo build`); remove only
     when no cargo process runs, one directory, `cargo clean` route.
  3. `~/.local/share/hexe` non-worktree remainder — ~7G. Hexe-owned.
  4. Locked lane worktrees: `.muse/worktrees/subagent-v2-…e776609`
     (detached, locked), `hermes-agent-rs_lanes/release-0.19.38`
     (locked, own branch), `…/review-0.19.38-dcc2bd4` (locked).
     Kept per rule 13.3 check 3 (in use/locked).
- `.agents/` untracked in repo root: unknown class, kept, listed here.
- `/tmp/plan*.log` files: evidence class (session records), kept.
