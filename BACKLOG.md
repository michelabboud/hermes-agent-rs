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
| 2026-12-13 | `chrono` is marked unmaintained (RUSTSEC-2026-0543, a warning and not a vulnerability); measured active edges at 0.4.45: `irc` 1.1.0 via `hermes-platforms`, `oauth2` 5.0.0 via `hermes-providers` (`oauth2-pkce` from `hermes-daemon`), and `rmcp` 3.13.0 via `hermes-extensions` defaults (plus `schemars` 1.2.3 via `rmcp` chrono); `croner` 5.0.1 is lock-only/inactive (`hermes-cron` sets `default-features = false`, jiff+std). Latest published `irc` 1.1.0, `oauth2` 5.0.0 and `rmcp` 3.15.0 still pull chrono, so keep open for a coordinator-specified successor bump; never mask with an audit ignore | dependency audit | open |
| 2026-12-13 | `gateway start` and the process check recognise only a file named `hermes-agent`; an install under another name starts but is reported as failed, and is left running | 0.19.36 deployment | open |
| 2026-12-13 | When the troll port registry is invalid, the gateway silently starts on random ports instead of saying why | 0.19.36 deployment | open |
| 2026-12-13 | `gateway install` is not ported, so the services do not start again after a reboot | 0.19.36 deployment | open |
| 2026-12-13 | `/health` reports version 0.1.0 instead of the release version | 0.19.36 deployment | open |
| 2026-12-13 | Only one process at a time can use the session store, so a second chat waits 20 seconds and exits ([plan](docs/plans/2026-12-13-shared-session-store.md)) | 0.19.36 live use | planned for 0.19.38 |
| 2026-12-13 | The model picker lists models that cannot chat, such as image and speech models | 0.19.37 live use | open |
| 2026-12-13 | The model picker shows no context size for most models, and 128K for `gpt-6-luna`, which looks like a default | 0.19.37 live use | open |
| 2026-12-13 | A conversation summary or video analysis that the provider cuts off is used as if it were complete | 0.19.37 review | open |
| 2026-12-13 | When the output cap cuts a tool call off after visible text, the round is requested again and its text is shown twice (as in the Python version) | 0.19.37 review | open |
| 2026-12-13 | Several reasoning items in one Responses round are replayed before all its calls, not between them | 0.19.37 review | open |
| 2026-12-13 | Streamed Chat Completions do not ask for usage (`stream_options.include_usage`), so some relays report zero tokens | 0.19.37 review | open |
| 2026-12-13 | Resuming a conversation in the full-screen chat does not show its earlier messages; the Python version prints them (`display.resume_display`) | 0.19.37 live check | open |
