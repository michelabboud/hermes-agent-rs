# tr3 installed Python v1.0.0 — CLI baseline diff (2026-12-10)

Captured read-only from `tr3` (`--version`/`--help` only, no state touched):

- `hermes-agent --version` → `Hermes Agent v1.0.0 (2026.9.24)`
- `hermes --version` → same first line plus `· stable · local 2e0157dd9307`,
  install dir `/home/michel/.hermes/hermes-agent` (git), Python 3.14.9,
  OpenAI SDK 2.54.0, "Up to date"
- `hermes-agent --help` → legacy runner, flags identical to the v1.0.0 tag
  and to our implementation (verified live, including `--enabled_toolsets`
  and `--list_tools` underscore aliases on the Rust binary).
- `hermes --help` → 72 subcommands (below).

Our binary at capture time: `Hermes Agent v0.16.0`, one merged binary.

## Legacy `hermes-agent` runner — parity

Flags: identical set (`--query/-q`, `--model`, `--api-key/--api_key`,
`--base-url/--base_url`, `--max-turns` 10, `--enabled-toolsets`,
`--disabled-toolsets`, `--list-tools`, `--save-trajectories`,
`--save-sample`, `--verbose`, `--log-prefix-chars` 20, positional prompt).

Differences that remain:

- Version line: Python appends the release date `(2026.9.24)`; ours is
  `Hermes Agent v0.16.0` with no date.
- Merged-binary ambiguity: a first prompt word matching a subcommand
  name (`gateway`, `chat`, …) selects that subcommand in ours; Python's
  legacy runner treats it as prompt text.
- Bare invocation: Python legacy prints help and exits 0; ours starts
  the chat REPL (full-CLI parity choice).

## Full `hermes` CLI — subcommand diff

Present on both (9):

| Python | Rust equivalent | State |
|---|---|---|
| `chat` | `chat` (REPL) + `tui` (full-screen) | working |
| `gateway` | `gateway` (manager subcommands like install/start/status absent) | partial |
| `dashboard` | `dashboard` | working (troll port, not Python's default 9119) |
| `acp` | `acp` | echo-responder only without flag wiring |
| `cron` | `cron` | **stub** ("not implemented yet (Wave 2)") |
| `doctor` | `doctor` | read-only path printer only; Python checks config/deps |
| `model` | `model` | **stub** |
| `setup` | `setup` | **stub** |
| `serve` (headless backend) | `gateway` + `tui-gateway` split | partial equivalent |

Rust-only subcommands: `tui` (Python uses the `--tui` chat flag),
`tui-gateway` (Python has no such command).

Python-only subcommands (64), grouped. Most have dashboard/API
equivalents already (sessions, skills, plugins, mcp, pairing), but no
CLI subcommand:

- Sessions/usage: `sessions`, `insights`, `usage`, `logs`, `prompt-size`
- Config/auth: `config`, `auth`, `logout`, `secrets`, `vault`, `migrate`,
  `moa`, `fallback`, `portal`, `memory`, `tools`
- Skills/extensibility: `skills`, `bundles`, `plugins`, `curator`, `mcp`,
  `connectors`, `pets`, `skin`
- Messaging/gateway ops: `whatsapp`, `whatsapp-cloud`, `slack`, `send`,
  `webhook`, `peer`, `pairing`, `pause`, `resume`, `monitoring`, `proxy`
- Platform/env: `browser`, `computer-use`, `clipboard`, `egress`,
  `security`, `approvals`, `hooks`, `lsp`, `codex-runtime`
- Admin/lifecycle: `status`, `verify`, `dump`, `debug`, `backup`,
  `checkpoints`, `import`, `cloud`, `console`, `update`, `uninstall`,
  `webapp`, `desktop`, `completion`, `profile`, `project`, `kanban`,
  `journey`, `worktree`

## Full `hermes` top-level invocation options — gap

Python-only (ours lacks): `-z/--oneshot` short form (ours has
`--oneshot`/`--message` long forms only; `-z` is rejected),
`-m/--model` short form (ours: legacy `--model` at top level),
`--provider`, `--reasoning`, `-t/--toolsets`, `--resume/-r`,
`--continue/-c`, `--in`, `--worktree/-w`, `--skills/-s`, `--yolo`,
`--tui`/`--native`/`--tui-native`/`--cli` flags (ours: `tui`
subcommand), `--dev`, `--safe-mode`, `--ignore-user-config`,
`--ignore-rules`, `--checkpoints`, `--pass-session-id`,
`--accept-hooks`, `--no-restore-cwd`, `--usage-file`, `--cpu-profile`.

Ours-only: the legacy runner flags listed above (they belong to
`hermes-agent` in Python, not to full `hermes`) and `-p/--profile`
(Python accepts it pre-command per its examples).

## Verdict

Legacy-runner parity is effectively complete (two documented merged-
binary divergences). Full-CLI parity is the 9-of-72 surface above:
the daily-use core (chat both flavours, gateway, dashboard, acp)
works, three commands are stubs, and the long tail is dashboard-only
or absent. Captured texts: `/tmp/tr3-baseline/` on this host
(`versions.txt`, `hermes-help.txt`, `hermes-agent-help.txt`,
`rust-help.txt`).
