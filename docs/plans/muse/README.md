# Feature plans for muse-ember-1.1

Plans for everything the Rust port does not do yet, written so that a small, cheap model can carry them out task by task.
Source of the list: [unresolved gaps](../../04-unresolved-gaps.md) and the [backlog](../../../BACKLOG.md).

## Rules for the executor

You are given one task. You see this file, the plan's header and that task; nothing else is assumed.

1. Do only the task. Stay inside its file list. A missing file, symbol or fact means the plan is wrong: stop and report it.
2. Find code by symbol name, not by line number. Read every symbol the task names before you edit.
3. Write the named tests first, run them and see them fail for the stated reason. Then write the code.
4. No stubs, no `todo!()`, no fake replies, no swallowed errors, no `unwrap()` outside tests, no new dependency unless the task
   names it with its version.
5. Never put a secret in code, a log, an error or a test. Never read `~/.hermes`, `~/.hermes-rs` or any `.env` file. Tests use
   temporary folders and servers bound to `127.0.0.1:0`.
6. Do not touch `VERSION`, `README.md`, `CHANGELOG.md`, `Cargo.lock` (unless the task adds a dependency) or docs the task does not name.
7. Do not commit, push, switch branches, stash, reset or delete files. Leave your edits in the working tree.
8. Prefix every cargo command with `CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4` and add `--offline`.
   Before each one, read the first number in `/proc/loadavg`; above 25, wait 30 seconds and read it again.
9. Finish with `cargo fmt -p <crate> -- --check`, `cargo clippy -p <crate> --all-targets -- -D warnings` and
   `cargo test -p <crate> --no-fail-fast` for each crate you changed. `git diff -- .gitignore` must be empty.
10. After two failed attempts at the same problem, stop. Report `ESCALATE:` with the problem, the exact error, what you tried and the
    question you cannot answer.

Report: files changed, tests added, the decisive line of each check, and anything the plan got wrong.

## Rules for the orchestrator

- One task, one run, one commit. A stronger model reads each diff before it is committed.
- Tasks marked **STRONG** are not for the small model.
- Files marked HOT are shared by many plans. Only one task at a time may hold a HOT file.
- Plans were written against `2c2ff29` (0.19.37). Since 0.19.38 several processes share `state.db`: open it with
  `StoreHolder::open`, write with `write_transaction` (`with_connection` can only read it), and claim a conversation before
  changing it ([ADR 0004](../../adr/0004-share-the-session-store-between-processes.md)). Where a task says otherwise, this
  line wins; add it to the executor's input.

## Plans

| Order | Plan | What | Tasks | Of these STRONG | Why here |
|---|---|---|---|---|---|
| 1 | [11-known-defects](11-known-defects.md) | Open defects from the backlog | 30 | 15 | small fixes to what already ships; also the best test of how well muse does |
| 2 | [04-install-and-autostart](04-install-and-autostart.md) | Install, start after reboot, update, Windows build and CI | 30 | 13 | keeps the gateway running after a reboot |
| 3 | [01-messaging-core](01-messaging-core.md) | Messaging core and Telegram | 48 | 17 | the base every messaging platform needs |
| 4 | [02-discord-slack-matrix](02-discord-slack-matrix.md) | Discord, Slack, Matrix and the Discord tools | 33 | 19 | needs 01 |
| 5 | [09-terminal-ui-and-cli](09-terminal-ui-and-cli.md) | Terminal UI and command-line parity | 55 | 31 | daily use in the terminal; its vault tasks need 08 |
| 6 | [05-dashboard-kanban](05-dashboard-kanban.md) | Dashboard kanban routes | 47 | 19 | any time |
| 7 | [06-dashboard-login-and-webapp](06-dashboard-login-and-webapp.md) | Dashboard login, web app, provider sign-in and token refresh | 27 | 18 | any time |
| 8 | [08-tools-and-mcp](08-tools-and-mcp.md) | Document reading, tool search, MCP over the web, media and browser tools | 63 | 38 | any time |
| 9 | [07-speech](07-speech.md) | Text to speech, speech to text and voice | 41 | 7 | voice messages need 01 |
| 10 | [03-other-platforms](03-other-platforms.md) | All other messaging platforms and their webhooks | 31 | 18 | needs 01 |
| 11 | [10-desktop](10-desktop.md) | Desktop control and the desktop app | 24 | 9 | optional, largest manual test effort |

429 tasks, 204 of them STRONG. The order is a recommendation; the hard dependencies between plans are the ones
that say "need"; each plan lists its own task dependencies.

## Questions for the owner

Work can start without the answers; each plan states the default it uses.

| Plan | Question | Default |
|---|---|---|
| 02 | Support encrypted Matrix rooms? | No. Plain rooms work, encrypted rooms are refused with a clear message |
| 06 | Keep the manual Anthropic sign-in that the dashboard already ships? | Yes |
| 09 | Read vault and keychain entries saved by the Python version? | No |
| 09 | Run Python plugins? | No. Only native plugins |
