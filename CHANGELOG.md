# Changelog

Versions are checkpoints: each matches a `checkpoint/<version>` tag. Releases before 0.19.36 are summarised in the
[README](README.md) wave table and in git history.

## 0.19.512 — 2026-12-28

Record the [Plan 12 handoff](docs/handoffs/2026-12-28-hermes.md), including
the saved approval work, runtime observation and recovery inventory.
No application source changes.

## 0.19.511 — 2026-12-28

Stop agent retries after a provider login refusal.

## 0.19.510 — 2026-12-28

Scope OAuth health events to the served profile and bind xAI renewal to the rejected request.

## 0.19.509 — 2026-12-28

Resolve voice models by credential, migrate schema 61 and retired xAI slots, and require opt-in for usage-window fallback.

## 0.19.508 — 2026-12-28

Gate Astra persistent reasoning and retain per-session context across turns.

## 0.19.507 — 2026-12-27

List DeepSeek-Flash on MiniMax and preserve issuer-specific replay.

## 0.19.506 — 2026-12-27

Support Gemini Helium on Google compatibility routes and respect thinking floors.

## 0.19.505 — 2026-12-27

Preserve incoming speech while editing a queued message.

## 0.19.504 — 2026-12-27

Add Claude 5.6 catalogs and pricing and honor model-specific thinking settings.

## 0.19.503 — 2026-12-27

Keep spoken commands literal through queue edits and preserve draft pastes and Escape bindings.

## 0.19.502 — 2026-12-27

Keep a separate reply deadline after WhatsApp proof and never replay a verified send.

## 0.19.501 — 2026-12-27

Bind WhatsApp bridge proof and authentication to one connection.

## 0.19.500 — 2026-12-27

Track Plan 12 and the six upstream patch releases against Rust acceptance checks.

## 0.19.37 — 2026-12-13

Fixes from the first live use of 0.19.36, where tool calls failed with every OpenAI model.

### Models and tool calls
- Tool calls and their results are sent in the format each provider expects. Before this, the request after the first
  tool call was rejected.
- OpenAI models work under every spelling, such as `gpt-6-luna`, `openai/gpt-6-luna` and `openai-api:gpt-6-luna`. Requests
  to OpenAI itself use the Responses API. Custom endpoints receive the model name you configured.
- Parallel tool calls with missing or repeated ids stay separate. Each result is saved when its tool returns, and a
  missing result tells the model that the tool may have run.
- Reasoning that a provider needs back after a tool call is stored and returned to that provider only.
- A cut-off or failed answer never runs a half-received tool call, is never accepted as an approval or a verdict, and is
  not requested again once text has been shown.
- Mistral models accept conversations with tool calls made by other models. Kimi receives its own signed reasoning back.
- A scheduled job with its own endpoint uses it with every provider. A Codex job on another endpoint needs a key in
  `model.api_key`, and is refused without one.
- Shrinking a long conversation keeps each tool call with its result.
- Token counts cover all rounds of a turn.
- The Codex login is sent only to the official Codex host.

### Starting and resuming
- `hermes` without arguments opens the full-screen chat in a terminal, with a new session. `-c` or `--resume latest` opens the
  most recent conversation and skips scheduled, delegated and kanban runs.
- A conversation remembers its folder, so `--in <folder> --resume latest` finds it.
- Opening a saved conversation in the dashboard continues it instead of starting a new one.
- The provider chosen with `--provider` applies to the whole full-screen chat.

### Results
- A run that stops before it is finished exits with an error and is not recorded as delivered. Its partial text is
  still shown.
- A reply that could not be saved is printed, followed by the reason.
- The curator applies changes only after a completed run.

### Known limit
- Only one Hermes chat can be open per profile. The fix is planned for 0.19.38.

## 0.19.36 — 2026-12-13

A hardening release. No new features.

### Credentials and settings
- A crash while changing a model endpoint and its key can no longer leave a mixed pair: the next settings writer finishes
  or undoes the change. Setup uses the same protection.
- Every CLI writer of `config.yaml`, `.env` and `auth.json` takes the profile's config lock.
- A corrupt `auth.json` is kept as a private copy before it is rebuilt. Malformed sections are preserved, not dropped.
- A token refresh checks that it can save before it spends the refresh token, and never replaces a newer login.
- A completed dashboard sign-in is saved even when the browser request is dropped.

### Backup and restore
- Restores check every database and destination before the first live file changes, and swap databases together with
  their write-ahead logs.
- Symlinked profiles, large profiles and user files with names like temporary files are handled correctly.
- `HERMES_BACKUP_IMPORT_LARGE=1` allows archives above the default limits (100,000 members, 8 GiB expanded).

### Scheduled jobs and delegated tasks
- Delegated tasks left running by a crash are marked failed only when their owner is provably gone, and can then be
  continued.
- Manual runs keep their result when another process is using the job database.

### Dashboard, platforms and tools
- The curator pause survives a running curator pass.
- Chat uploads are staged in their own directory, so the weekly cleanup never touches your files.
- Redirects are checked at every hop for downloaded media; exhausted redirects fail.
- Credential redaction no longer masks dotted file names.

### Documentation
- Added the architecture overview, decision records, `.env.example`, plan, progress, backlog and handoff files.
