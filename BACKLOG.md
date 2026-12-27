# Backlog

Dated one-liners for work that is known and not done. Port gaps live in [unresolved gaps](docs/04-unresolved-gaps.md).

| Date | Item | Source | Status |
|---|---|---|---|
| 2026-12-13 | Windows writer lock, upload and hard-link code has never run on Windows; macOS is unverified | 0.19.36 checks | open |
| 2026-12-13 | `chrono` is marked unmaintained (RUSTSEC-2026-0543, a warning and not a vulnerability); measured active edges at 0.4.45 (`cargo tree --locked -e normal,build,dev -i chrono --workspace --all-features`): `async-imap` 0.12.0 and `irc` 1.1.0 via `hermes-platforms`, `oauth2` 5.0.0 via `hermes-providers` (`oauth2-pkce` from `hermes-daemon`), and `rmcp` 3.13.0 via `hermes-extensions` defaults (plus `schemars` 1.2.3 via `rmcp` chrono). Keep open until upstream releases drop chrono; never mask with an audit ignore | dependency audit | open |
| 2026-12-13 | Only one process at a time can use the session store, so a second chat waits 20 seconds and exits ([plan](docs/plans/2026-12-13-shared-session-store.md)) | 0.19.36 live use | planned for 0.19.38 |
| 2026-12-27 | Clippy reports an extra borrow of key in the agent CAPTURED_ENV_KEYS test, present before 12B-4 at f9163ec. | Plan 12 Linux validation | open |
| 2026-12-27 | Investigate the manual cron budget fixture closing its completion channel before the writer handoff on a four-thread run. Test budget was 200 ms. | Plan 12 Linux validation | open |
| 2026-12-27 | Clippy with warnings denied reports five collapsible conditions and one large enum in hermes-discord, plus one needless lifetime and two identity error mappings in the CLI. Reproduced on c12170c. | Plan 12 Linux validation | open |
| 2026-12-28 | Investigate process tail output unavailable on exit and a fake transcription call during the cancellation test. | [12B-5 Linux checks](docs/reviews/2026-12-28-plan12-checks.md) | open |
