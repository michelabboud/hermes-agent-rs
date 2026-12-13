# Architecture

hermes-agent-rs is a Cargo workspace of about 40 crates that ports the Python Hermes Agent. One binary, `hermes-agent`
(`crates/hermes-cli`), provides the CLI, the terminal UI and the long-running daemon.

## Layers

| Layer | Crates | Responsibility |
|---|---|---|
| Contracts | `hermes-contracts`, `hermes-yaml`, `hermes-home`, `hermes-session-rules` | Shared traits and types with no storage |
| Profile state | `hermes-config`, `hermes-secrets`, `hermes-store`, `hermes-cron`, `hermes-kanban` | Settings, credentials, and one owned database each |
| Model access | `hermes-llm`, `hermes-providers` | Wire formats, credential pool, OAuth, usage |
| Agent | `hermes-agent`, `hermes-context`, `hermes-tools`, `hermes-security`, `hermes-skills`, `hermes-goals` | The turn loop, prompts, tools, approvals and redaction |
| Surfaces | `hermes-cli`, `hermes-daemon`, `hermes-gateway`, `hermes-tui-gateway`, `hermes-acp` | Terminal, dashboard, OpenAI-compatible API, editor protocol |
| Platforms | `hermes-telegram`, `hermes-discord`, `hermes-slack`, `hermes-matrix`, `hermes-platforms`, `hermes-bots` | Messaging adapters over the gateway contract |
| Extensions and delivery | `hermes-extensions`, `hermes-lsp`, `hermes-browser`, `hermes-media`, `hermes-voice`, `hermes-update`, `hermes-installer`, `hermes-pm`, `hermes-observe`, `hermes-evals`, `hermes-ci`, `hermes-desktop-bridge` | Optional capabilities, packaging and tooling |

## State in a profile home

| File | Owner | Writer lock |
|---|---|---|
| `config.yaml`, `.env`, `auth.json` | `hermes-config` (`ConfigWriteLock`), `hermes-store::auth_store` | One config lock per profile |
| `state.db` | `hermes-store` | `state.db.writer.lock`, shared by every open chat; exclusive only for creating, migrating, repairing or replacing the file |
| One conversation in `state.db` | `hermes-store` (`ConversationClaim`, `GoalDriverClaim`) | A file per conversation under `state.db.turns/`: one for the running turn, one for whoever drives its goal and loops |
| `cron.db` (jobs and delegated tasks) | `hermes-cron` | `cron.db.writer.lock`, held for the life of every delegated task |
| `kanban.db` and attachments | `hermes-kanban` | SQLite transactions |

Rules that hold everywhere:

- A component never opens another component's live database for writing. Read-only views use a read-only path that neither
  takes the writer lock nor changes rows.
- Every writer of `config.yaml`, `.env` or `auth.json` takes the profile's config lock. Acquiring it also finishes or
  undoes an update that a crash interrupted ([ADR 0001](docs/adr/0001-recover-paired-settings-under-the-config-lock.md)).
- Several processes can use `state.db` at once. Everything that depends on an earlier read runs in one write transaction, and
  a turn, undo, compression or deletion first claims its conversation. A second client is told the conversation is busy
  ([ADR 0004](docs/adr/0004-share-the-session-store-between-processes.md)).
- Lock files are never deleted while in use and never followed through links. A dead process releases its locks.
- An unreadable `auth.json` is never overwritten without first keeping its original bytes
  ([ADR 0002](docs/adr/0002-preserve-corrupt-credential-stores.md)).
- Locks are not held across model calls or prompts. The one exception is a delegated task, which holds the `cron.db` writer
  lock until it ends ([ADR 0003](docs/adr/0003-settle-delegations-only-with-proof.md)).

## Model requests

Conversations are stored in a neutral form and converted for each provider when a request is built. The endpoint's host
selects the format: OpenAI itself gets the Responses API, other compatible endpoints get Chat Completions, and Anthropic
gets Messages ([ADR 0005](docs/adr/0005-choose-the-model-wire-from-the-endpoint.md)).

## Trust boundaries

The dashboard listens on loopback only and has no login: any program running on the same machine can use it. Host and
Origin checks stop websites from reaching it or changing anything through a browser. Live chat and terminal sockets also
need a per-run token. Do not expose the ports beyond the machine. Downloads of model-supplied URLs
go through a guard that checks every redirect and pins the address it checked. Output shown to editors and platforms
passes through credential redaction.

The design research behind this layout is in [building blocks](docs/02-building-blocks-and-rust-map.md) and the
[port plan](docs/06-rust-swarm-port-plan.md).
