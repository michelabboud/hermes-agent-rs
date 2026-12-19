# Discord, Slack and Matrix setup

`hermes-agent [-p NAME] gateway setup PLATFORM` configures one chat
platform for one profile, where `PLATFORM` is `discord`, `slack`,
`matrix` or `telegram`. The wizard asks every question, validates the
answers with the gateway's own platform factory, then saves them to the
profile's `config.yaml` and `.env` at once. Until the last step nothing
is written. Secrets are typed at masked prompts (or piped on the first
line of standard input with `--token-stdin`); they are never command
arguments, never printed back, and never repeated in an error.

An empty answer never clears a saved credential: it keeps what is
already stored. The allowlist answers are the exception — they replace
the saved list, and an empty allowlist chooses private pairing, where a
stranger gets a one-time code that the operator approves.

Run the wizard again any time to change a setting. Start or restart the
gateway afterwards.

## Discord

1. In the Developer Portal create an application and add a bot to it.
   Copy the bot token from the Bot page (not the numeric application
   ID from General Information).
2. Invite the bot with the bot and application command scopes, granting
   Send Messages, Embed Links, Attach Files, Read Message History, Add
   Reactions, View Channels, thread permissions, and the voice
   permissions if you want voice features.
3. Turn on the Message Content Intent under Privileged Gateway Intents,
   or Discord refuses the bot's connection. The optional Server Members
   Intent is needed for username or role tools.
4. Run the setup and answer: the bot token, the bot user id (Developer
   Mode on, then right-click the bot and Copy User ID), the numeric
   Discord user ids that may use the bot, and optionally a home channel
   id where scheduled results and notices go.
5. Find your own user id the same way (Developer Mode, right-click your
   name, Copy User ID). Typing `/sethome` in a channel sets the home
   later.

The setup enables `platforms.discord` in `config.yaml` and stores the
token, bot user id, allowlist and home channel in the profile's `.env`.

## Slack

The setup takes `--mode socket|events`; the default is Socket Mode.

1. Create a Slack app. The manifest flow registers every gateway
   command as a native slash command: paste the manifest, then install
   the app to the workspace.
2. For Socket Mode, enable it under Settings and create an app-level
   token with the `connections:write` scope. For Events Mode, set the
   Event Subscriptions Request URL to
   `https://<your-host>/webhooks/slack/<profile>` instead.
3. After installing, invite the bot with `/invite` in each channel it
   should read.
4. Run the setup and answer: the mode (unless `--mode` was given), the
   team id (starts with `T`), the bot token, and the chosen mode's
   credential — the app-level token for Socket Mode, the signing secret
   for Events Mode — then the allowed user ids and optionally a home
   channel id (starts with `C`, `G` or `D`). Typing `/sethome` in a
   channel sets the home later.

The app subscribes to `message.channels`, `message.groups`,
`message.im`, `message.mpim` and `app_mention`, with native slash
commands and interactivity. Bot scopes include `chat:write`,
`files:read` and `files:write`, plus conversation history for the
enabled sources.

The setup enables `platforms.slack` in `config.yaml` and stores the
team id, mode, bot token, mode credential, allowlist and home channel
in the profile's `.env`.

## Matrix

This build sends plaintext only: keep encryption off and use
unencrypted rooms.

1. Create a bot user on any homeserver (Synapse, Conduit, Dendrite or
   matrix.org), or use your own account, and make an access token for
   it.
2. Run the setup and answer: the homeserver URL (https), the bot's
   Matrix user id (`@user:server`), the access token, the allowed user
   ids (`@user:server`, comma-separated), and optionally a home room id
   (`!room:server`) where scheduled results and notices go.
3. Invite the bot to a plaintext room: open an unencrypted room and
   invite its user id. Encrypted rooms are refused in this build.
   Typing `/sethome` in a room sets the home later.

The setup enables `platforms.matrix` in `config.yaml` and stores the
homeserver, user id, access token, allowlist and home room in the
profile's `.env`.

## Checking a setup without changing anything

`hermes-agent [-p NAME] gateway setup PLATFORM --check` validates the
saved configuration with the platform's factory and reports the same
fixed diagnostics the gateway would log. Nothing is asked, written or
verified over the network, and the output carries diagnostics only —
never values. It exits 0 when the platform is configured, 1 when it is
not configured or the settings are refused.

## Gateway status and profile defaults

`hermes-agent gateway status [--deep]` prints the gateway process line
plus a live per-platform summary. The summary comes from the loopback
`GET /api/status` endpoint on the gateway's own listener: the CLI
trusts the payload only when its `pid` matches the verified live
process, lists each platform with its state (`running`, `starting`,
`closed`, `degraded`, `disabled` or `draining`), and reports how many
platforms are configured and connected. The status endpoints never
carry tokens, account ids, URLs, room ids or signing data. The detailed
health view is `GET /health/detailed` on the gateway. Status reflects
live credentials: `--check` only proves the saved settings are
well-formed, while `gateway status` shows which bots are actually
connected.

Profiles keep separate settings. The default profile additionally
inherits the server process environment; a named profile reads only its
own `.env`, so a credential exported for the default bot never reaches
another profile. A platform stays disabled until it is both enabled and
credentialed. Unless changed, groups must address the bot
(`require_mention` on), direct messages without an allowlist pair
first, Slack uses Socket Mode, and Matrix stays plaintext-only.
