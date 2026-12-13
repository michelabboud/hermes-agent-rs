# Backlog

Dated one-liners for work that is known and not done. Port gaps live in [unresolved gaps](docs/04-unresolved-gaps.md).

| Date | Item | Source | Status |
|---|---|---|---|
| 2026-12-13 | A forced restore that fails midway does not roll back files already published; it names them instead | 0.19.36 review | open |
| 2026-12-13 | Messaging saves, Telegram and WhatsApp onboarding, MCP server creation, profile cloning and forced import still write `.env` and `config.yaml` in two steps, without the recovery journal | 0.19.36 review | open |
| 2026-12-13 | A cron job created in the instant the curator archives its skill keeps a reference to the archived skill | 0.19.36 review | open |
| 2026-12-13 | CLI curator commands write curator state without the pause lock | 0.19.36 review | open |
| 2026-12-13 | The curator's endpoint lookup uses the wrong lock when the default profile's Python root is redirected | 0.19.36 review | open |
| 2026-12-13 | A directory sync failure after a settings update has committed is reported as a failed update | 0.19.36 review | open |
| 2026-12-13 | A one-shot chat that runs out of `--run-budget` while another process holds the job store can exit before a manual job's result, or a monitor's detection, is settled | 0.19.36 review | open |
| 2026-12-13 | Creating the first kanban board in the same instant as a restore can leave its write-ahead log set aside as `*.import-old-wal` | 0.19.36 review | open |
| 2026-12-13 | A Codex token refresh loses its new token when the settings lock stays busy for over 30 seconds | 0.19.36 review | open |
| 2026-12-13 | `/cron list` right after a queued `/cron pause` can show the old state | 0.19.36 review | open |
| 2026-12-13 | `hermes-daemon` does not compile for Windows: `pid_lock.rs` uses `libc::kill` | 0.19.36 checks | open |
| 2026-12-13 | Windows writer lock, upload and hard-link code has never run on Windows; macOS is unverified | 0.19.36 checks | open |
| 2026-12-13 | Git-dependent tests edit an enclosing checkout's `.gitignore` when `TMPDIR` lies inside one | 0.19.36 checks | open |
| 2026-12-13 | The repository has no continuous integration workflow | 0.19.36 close-out | open |
| 2026-12-13 | `chrono` is marked unmaintained (RUSTSEC-2026-0543, a warning and not a vulnerability); it comes in through `irc`, `oauth2` and `rmcp`, so wait for or help their updates | dependency audit | open |
