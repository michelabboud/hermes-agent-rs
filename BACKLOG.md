# Backlog

Dated one-liners for work that is known and not done. Port gaps live in [unresolved gaps](docs/04-unresolved-gaps.md).

| Date | Item | Source | Status |
|---|---|---|---|
| 2026-12-13 | `hermes-daemon` library compiles for Windows: `pid_lock.rs` switched from `libc::kill` to `windows-sys 0.61.2` (`checkpoint/0.19.475`, `cargo check --target x86_64-pc-windows-gnu -p hermes-daemon` clean; `hermes-context` `TryLockError` fixed too). Remaining gap: Windows `--all-targets` test code in other `hermes-daemon` modules (`kanban_worker_log.rs`, `commands/history.rs`, `messaging/intake.rs`, `messaging/worker.rs`) still uses `std::os::unix` | 0.19.36 checks / 0.19.475 | lib fixed; tests open |
| 2026-12-13 | Windows writer lock, upload and hard-link code has never run on Windows; macOS is unverified | 0.19.36 checks | open |
| 2026-12-13 | The repository has no continuous integration workflow | 0.19.36 close-out | open |
| 2026-12-13 | `chrono` is marked unmaintained (RUSTSEC-2026-0543, a warning and not a vulnerability); measured active edges at 0.4.45 (`cargo tree --locked -e normal,build,dev -i chrono --workspace --all-features`): `async-imap` 0.12.0 and `irc` 1.1.0 via `hermes-platforms`, `oauth2` 5.0.0 via `hermes-providers` (`oauth2-pkce` from `hermes-daemon`), and `rmcp` 3.13.0 via `hermes-extensions` defaults (plus `schemars` 1.2.3 via `rmcp` chrono). Keep open until upstream releases drop chrono; never mask with an audit ignore | dependency audit | open |
| 2026-12-13 | `gateway install` is not ported, so the services do not start again after a reboot | 0.19.36 deployment | open |
| 2026-12-13 | Only one process at a time can use the session store, so a second chat waits 20 seconds and exits ([plan](docs/plans/2026-12-13-shared-session-store.md)) | 0.19.36 live use | planned for 0.19.38 |
| 2026-12-13 | The model picker lists models that cannot chat, such as image and speech models | 0.19.37 live use | open |
| 2026-12-13 | The model picker shows no context size for most models, and 128K for `gpt-6-luna`, which looks like a default | 0.19.37 live use | open |
| 2026-12-13 | Resuming a conversation in the full-screen chat does not show its earlier messages; the Python version prints them (`display.resume_display`) | 0.19.37 live check | open |
