# Review record: several chats at once 0.19.38

Base `3580c21` (0.19.37). Reviewers read pinned commits in a separate worktree.

| Role | Model |
|---|---|
| Development, in lanes | gpt-6.2-sol through hexe (steps 1–5); Claude Opus 5.5 through `hexe-orc` (Round 1 fixes) |
| Deep review, blind | Claude Opus 5.5, through `hexe-orc` |
| Validation of every finding, workspace gates and live checks | Coordinator (validated against source and live multi-window tmux tests) |

This is a checkpoint review with one blind deep reviewer per round. No mechanical review ran. It is not a high deep
review; a `v*` release still needs one.

## Round 1, `dcc2bd4`

Three blocking findings, one export safeguard, one minor message finding, and four informational items:

| Finding | Ruling |
|---|---|
| Setup or inspection interrupted by the 20 s open budget returns an error instead of falling back to exclusive setup (`holder.rs`, `read_only.rs`) | CONFIRMED (blocking), fixed in `c5cdfbb` (`cut_short_is_incomplete`, `inspect_in_time`, `migration_sqlite_error`) |
| Backup and restore do not exclude `*.lock.admission` (`state.db.turns` on restore), and `StoreMaintenanceGuard::verify_identity` does not verify the admission gate (`backup_zip.rs`, `main.rs`, `coordination.rs`) | CONFIRMED (blocking), fixed in `c5cdfbb` |
| `write_conversation` unconditionally advances `seen` after an own write, hiding prior unseen writes from another window when `/undo` or `/rewind` runs (`holder.rs`) | CONFIRMED (blocking), fixed in `c5cdfbb` |
| `publish_temp_export` uses `fs::hard_link`, failing on filesystems without hard-link support (`portability.rs`) | CONFIRMED (safeguard), fixed in `c5cdfbb` with exclusive-create + `rename` fallback |
| `EXCLUSIVE_IN_USE` and `doctor` `writer_lock` omit long upgrades (`holder.rs`, `main.rs`) | CONFIRMED (minor), updated in `c5cdfbb` |
| `/curator restore <name>` takes usage-ledger lock before backup lock, inverting `rollback_snapshot` order (`tui.rs:13880`, bounded waits) | CONFIRMED (informational), in the [backlog](../../BACKLOG.md) |
| `GoalDriver.follow` claims the driver role while displaying a conversation, pausing an active gateway goal (`tui.rs:21249`) | CONFIRMED (informational), in the [backlog](../../BACKLOG.md) |
| Non-Linux/macOS Unix (`profile_file_lock.rs`) and Windows (`coordination.rs`) return `Unsupported` by design | CONFIRMED (informational, documented design boundary) |
| Dashboard delete handlers run blocking `StoreHolder::open` and write retries on Tokio worker threads (`dashboard_api.rs`) | CONFIRMED (informational, pre-existing), in the [backlog](../../BACKLOG.md) |

## Round 2, `c5cdfbb`

Zero blocking defects. Two minor wording items and three informational edge cases:

| Finding | Ruling |
|---|---|
| `inspect_in_time` in the shared pass maps a tight-budget interrupt to `SetupIncomplete`, which can fall back to `open_own_db` on a ready store (`holder.rs:352`) | CONFIRMED (informational), in the [backlog](../../BACKLOG.md) |
| `EXCLUSIVE_IN_USE` and `doctor` say "wait for it to finish" / "chats wait until it finishes", whereas `open()` times out after 5 s and a long-upgrade exclusive hold lasts until exit (`holder.rs:257`, `main.rs:12988`) | CONFIRMED (minor), in the [backlog](../../BACKLOG.md) |
| `CHANGELOG.md` stated compression refuses unseen messages, whereas `compress_middle` refuses only changes during summarization (`tui.rs:20545`, `main.rs:12129`) | CONFIRMED (minor), fixed in `CHANGELOG.md` |
| Strict column reconcile in shared setup aborts with SQLite error rather than `SetupIncomplete` (`reconcile.rs:133`) | UNCERTAIN (informational, no known legacy column trigger) |
| After another process writes, `/steer` / force-resend in a stale TUI window leaves history untouched and appends on top until `/resume` (`tui.rs:6902`) | CONFIRMED (informational, intended safeguard; prompt hint in backlog) |

## Verification (`c5cdfbb` and release close-out)

- Workspace gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --offline -- -D warnings`, `cargo test --workspace --offline --no-fail-fast` (3,728 passed across 138 suites, 0 failed, 0 ignored; after one transient lock contention rerun in `hermes-pm`, all 3,728 passed together), and `cargo build -p hermes-cli --bin hermes-agent --offline`.
- Live checks on an isolated temporary profile with two tmux TUI windows and one-shot CLI:
  - Window `a` completed a turn and window `b` resumed the session and recalled the answer from `state.db`.
  - `backup` succeeded while both windows were open (excluding `state.db.turns/`); `import --force` refused with `store in use` / maintenance exclusive-access message.
  - While window `a` was mid-answer, `sessions delete --yes` refused because the session was answering a message.
  - After `kill -9` on window `b` mid-answer, `hermes-agent --resume latest -z` succeeded immediately with no stale busy lock.
  - After closing all windows, `doctor` reported `writer_lock` free, `import --force` restored the profile cleanly, and `sqlite3 state.db 'pragma integrity_check'` returned `ok`.
