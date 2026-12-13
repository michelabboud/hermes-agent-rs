# Discord, Slack and Matrix gateway

Dev mode: not set by the owner yet; written to the strictest level (sensitive). Run dependent tasks back to back after acceptance. Give each executor the header through Interfaces and
its own task.

**Goal** Start each configured platform with the gateway, receive and answer a message in its original conversation, and
show health and setup requirements. Give eligible Discord agent turns the upstream Discord tools.

**State today** `crates/hermes-daemon/src/serve.rs` uses `LoggingHandler` and `register_wave113_platforms`.
The three adapter crates are workspace members without consumers. Discord's optional `spawn_live_gateway` is message-only.
Slack has `SlackAdapter::start` and a socket transport. Matrix's `LiveMatrixClient::connect` authenticates via whoami.

**Upstream reference** Python paths are relative to the upstream checkout.
- Discord `plugins/platforms/discord/adapter.py` uses `connect`, `_handle_message` and `_run_missed_message_backfill`.
  `onboarding.py::interactive_setup` and `tools/discord_tool.py::_ACTION_MANIFEST` define setup and tools.
- Slack `plugins/platforms/slack/adapter.py` uses `connect`, `_handle_slack_message`, `_hydrate_thread_context`,
  `_handle_hermes_command` and `interactive_setup`. Rust also supports signed Events API delivery.
- Matrix `plugins/platforms/matrix/adapter.py` uses `_sync_loop`, `_resolve_message_context`,
  `_handle_approval_reaction` and `interactive_setup`. `adapter_catch_up.py::select_catch_up_ids` defines replay.

**Threat sketch**
- Protect bot credentials, private messages, files, the runner and Discord write privileges.
- A chat participant or anonymous HTTP client can send messages, files, replayed events and forged callbacks.
- Bind the authenticated account and workspace before admission. Check the actor again for interactive actions.
- Cap queues and downloads. Constrain redirects and credential destinations. Keep secrets out of error and status data.
- Commit cursor progress after intake and make replay safe. Deny undecryptable or unauthorized inputs.

**Decisions**
- Compose factories in Plan 01's daemon registry. Reuse the adapter for intake, replies and cron so there is one receiver.
  A second inbound client would race that receiver and duplicate account lifecycle.
- Reuse Twilight, Slack's WebSocket transport and Matrix's HTTP client. A second SDK would duplicate transport ownership.
- Use signed HTTP for Slack Events API and keep Socket Mode as the default. Enabling both for one installation would
  require two delivery owners and increase replay traffic.
- OWNER Matrix encryption scope. Default to plaintext rooms and explicit encrypted-room refusal. Supporting encryption
  needs the device and key lifecycle. The Matrix manifest records the SQLite version conflict for the existing SDK option.
- Require explicit account IDs during setup and verify them at connect. Deriving ID from a credential or registering
  before identity is known would weaken duplicate detection across profiles.
- Use the existing tool dispatcher with action and target constraints. Giving tools the bot's full scope by default
  would let a chat turn inspect or modify unrelated conversations.

## Interfaces

Use Plan 01's `hermes_gateway::messaging`, `Boot`, `Binding` and `Factory`. Dependencies on numbered Plan 01 tasks
mean they must be accepted. Paths starting with a crate name are relative to `crates/`. Python paths are upstream-relative.
Use `Arc` from `std::sync`, `PathBuf` from `std::path`, and `Value` from `serde_json`.

### Shared additions

In `hermes-gateway/src/messaging.rs` export these types. Add the following methods to `PlatformAdapter` with the shown
defaults.

```rust
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveState { Starting, Running, Reconnecting, Failed, Closed }
pub struct Choice { pub label: String, pub action: String }
fn plan_route(&self, _event: &mut Event) -> Result<(), AdapterError> { Ok(()) }
async fn prepare_route(&self, _event: &mut Event) -> Result<(), AdapterError> { Ok(()) }
fn report_verdict(&self, _event: &Event, _authorized: bool) {}
fn live_state(&self) -> Option<LiveState> { None }
fn private_reply(&self, _event: &Event) -> bool { false }
async fn send_for(&self, event: &Event, msg: &OutboundMessage)
    -> Result<ReceiptId, AdapterError> { self.send_to(&event.route, msg).await }
async fn send_choices(&self, _route: &Route, _text: &str, _choices: &[Choice])
    -> Result<ReceiptId, AdapterError>; // default AdapterError::Unsupported, operation "send_choices"
```

Plan 01 owns actor, session, expiry, single-use decisions and admission. For approval buttons reuse its
`ea:<once|session|always|deny>:<request_id>` actions and existing text resolver. Use up to five choices per message.
Bind each to the prompt receipt and requester. `PlatformAdapter::approval_to` uses send_choices when available, then
the existing text fallback on Unsupported. Native callbacks return the verdict without running a model turn.
For private replies, disable streaming and use `send_for` for every chunk. Keep interaction tokens in memory for
at most 15 minutes and up to 256 entries. Keep tokens out of Event, SQLite, logs and displayed errors.
`plan_route` is synchronous and chooses a key before the inbox claim. `prepare_route` runs in stored Work before the
first model or delivery action. It may enrich text and verify the committed route. The key remains fixed.
`report_verdict` queues actor authorization for commands and successful resolution for buttons without network I/O.
Settlement is independent. `settled(id,true)` allows transport progress on durable acceptance and policy drops.
`settled(id,false)` means transient failure, including backpressure. Cursors and transport acknowledgments follow settlement.

### Configuration

Read `platforms.<name>.enabled` and `platforms.<name>.extra`. Top-level `<name>` is the Python YAML alias for extra.
Explicit false wins. With enabled absent, no credential means disabled, partial credentials mean misconfigured.
For non-secret options use extra, alias, scoped environment, default. Accept native YAML types and comma-separated sets.
For options written in the table, environment is the uppercase option name prefixed by DISCORD_, SLACK_ or MATRIX_.
Only the default profile inherits server process credentials. Named profiles use their own secret snapshot without process
platform credentials. Account discovery must match configured identity before admitting any events.
`allowed_users=[]`, `allow_all_users=false`, `allow_bots=none`, home absent and `reply_to_mode=first` unless specified.
Use Plan 01 authorization and pairing. Reject non-none bot modes until core can establish trusted bot identity.
Multi-account profiles are separate. All callbacks stay confined to the original profile and account.
Use `<PLATFORM>_HOME_CHANNEL` (MATRIX_HOME_ROOM for Matrix) or the Plan 01 YAML home object.
Discord and Slack also use `<PLATFORM>_HOME_CHANNEL_THREAD_ID` and `<PLATFORM>_HOME_CHANNEL_NAME`.
Never split a Matrix room id on colons.

| Scopes | Required secrets and stable account | Extra keys and defaults |
| --- | --- | --- |
| Discord | DISCORD_BOT_TOKEN and extra.account_id (decimal bot id) | require_mention=true, auto_thread=true |
| Slack | SLACK_BOT_TOKEN and mode credential (below). extra.account_id=team id | mode=socket |
| Matrix | MATRIX_ACCESS_TOKEN, MATRIX_HOMESERVER and MATRIX_USER_ID | require_mention=true, auto_thread=true |

Slack socket mode uses SLACK_APP_TOKEN. Slack events mode uses SLACK_SIGNING_SECRET. Matrix e2ee_mode defaults off.

`account_id` may be set by setup or supplied as `DISCORD_ACCOUNT_ID`/`SLACK_ACCOUNT_ID` for headless use. Matrix account is
the full `@user:server` from `MATRIX_USER_ID`. Verify Slack bot/app token prefixes xoxb-/xapp-, a Slack team id beginning
with T, Discord nonzero snowflake, and Matrix HTTPS URL and MXID through the existing validators.
`allowed_channels=[]` and `ignored_channels=[]` for Discord/Slack. Matrix uses `allowed_rooms=[]`.
Provider settings and defaults (same env prefix convention unless the env is explicit):

| Provider | Keys and defaults |
| --- | --- |
| Discord | thread_require_mention=false, disable_dms=false, free_response_auto_thread=false |
| Discord | allowed_channels=[], ignored_channels=[], free_response_channels=[], no_thread_channels=[] |
| Discord | max_attachment_bytes=33554432 (minimum 1), command_sync_policy=safe (also bulk, off) |
| Discord | missed_message_backfill.enabled=false, channels=allowed ∪ free ids, window_seconds=21600 (min 60) |
| Discord | missed_message_backfill.limit=100 (1–500), max_dispatches=10 (1–100) |
| Slack | require_mention=true, reply_in_thread=true, dm_top_level_threads_as_sessions=true |
| Slack | thread_require_mention=false, strict_mention=false, ignore_other_user_mentions=false |
| Slack | thread_followup_silence=false, disable_dms=false, allowed_channels=[], ignored_channels=[] |
| Slack | free_response_channels=[], require_mention_channels=[] |
| Matrix | homeserver (MATRIX_HOMESERVER_URL then MATRIX_HOMESERVER), user_id (MATRIX_USER_ID) |
| Matrix | allow_group_rooms=false, allowed_rooms=[], process_notices=false, max_message_length=15000 |
| Matrix | require_mention=true, auto_thread=true, thread_require_mention=false, dm_auto_thread=false |
| Matrix | dm_mention_threads=false, free_response_rooms=[], session_scope=auto (also room, thread) |
| Matrix | catch_up_window_seconds=0 (0–86400), reactions=true, max_media_bytes=104857600 (minimum 1) |

Use DISCORD_MISSED_MESSAGE_BACKFILL for enabled, plus _CHANNELS, _WINDOW_SECONDS, _LIMIT and _MAX_DISPATCHES.
Use MATRIX_E2EE_MODE=off. Optional, required, or legacy MATRIX_ENCRYPTION=true is an explicit refusal.
Use `unauthorized_dm_behavior` (pair by default, ignore or decline) and `reply_to_mode` (first by default, all or off).
Honor Plan 01's global user controls. Preserve empty-list suppression of unintended scope and match typed channel IDs.
G0 captures all these named variables from process env for default profile only. It ignores credential keys in YAML.

### Discord interfaces

```rust
// hermes-discord/src/adapter.rs
pub struct DiscordRouting {
    pub require_mention: bool, pub thread_require_mention: bool, pub auto_thread: bool,
    pub free_response_auto_thread: bool, pub disable_dms: bool,
    pub allowed_channels: Vec<String>, pub ignored_channels: Vec<String>,
    pub free_response_channels: Vec<String>, pub no_thread_channels: Vec<String>,
}
pub fn with_routing(self, routing: DiscordRouting) -> Self;
pub async fn ingest_message(&self, value: &Value, parent: Option<&str>, known_thread: bool)
    -> Result<Option<Event>, AdapterError>; // normalizes only, does not enqueue or make HTTP calls
pub fn with_gateway(self, gateway: DiscordGateway) -> Self; // requires live-gateway
pub fn with_attachment_cap(self, bytes: usize) -> Self; // D4
// hermes-discord/src/live.rs
pub struct DiscordGateway {
    pub token: String, pub account_id: String, pub allowed_users: Vec<String>, pub allowed_roles: Vec<String>,
    pub checkpoint: PathBuf, pub recovery: DiscordRecovery, pub commands: Vec<crate::payload::SlashCommandSpec>,
    pub command_sync: CommandSync,
}
pub enum CommandSync { Safe, Bulk, Off } // D6
pub struct DiscordRecovery {
    pub enabled: bool, pub channels: Vec<String>, pub window_seconds: u64, pub limit: u16, pub max_dispatches: u16,
}
```

Discord checkpoint `<profile home>/gateway/discord-<account>.json` contains
`{"version":1,"account":"42","cursors":{"channel":"message"},"threads":["thread"]}`.
No SQL change in this plan. Where an adapter persists a checkpoint, use a same-directory atomic replacement and 0600
on Unix. Reject symlinks and mismatched account identity. Never keep message body bytes in a checkpoint.
Discord text limit 2,000 characters. Native reply target is the snowflake. Discord route chat is the parent in a thread,
and `thread` is the live thread id. Serializers must leave mentions suppressed in outbound REST JSON.

### Slack interfaces and HTTP

```rust
// hermes-slack/src/adapter.rs
pub enum SlackMode { Socket, Events }
pub struct SlackLive {
    pub mode: SlackMode, pub team: String, pub checkpoint: PathBuf,
    pub require_mention: bool, pub thread_require_mention: bool, pub strict_mention: bool,
    pub ignore_other_user_mentions: bool, pub thread_followup_silence: bool, pub disable_dms: bool,
    pub reply_in_thread: bool, pub dm_top_level_threads_as_sessions: bool,
    pub allowed_channels: Vec<String>, pub ignored_channels: Vec<String>,
    pub free_response_channels: Vec<String>, pub require_mention_channels: Vec<String>,
    pub commands: Vec<String>,
}
pub fn with_live(self, live: SlackLive) -> Self;
// S2 internal, exported in S3. None means ignored; Some is a durable settlement receiver.
pub fn offer_payload(&self, payload: &Value)
    -> Result<Option<tokio::sync::oneshot::Receiver<bool>>, SlackIngressError>;
pub enum SlackIngressError { Invalid, ForeignTeam, Unavailable }
pub fn events_router(path: &str, adapter: SlackAdapter, signing_secret: String) -> axum::Router;
```

Use Slack text limit 39,000 characters. Slack `ts` is an opaque decimal string for keys. Use `parse_slack_ts` for ordering.
Keep maximum 5,000 watermarks/mentioned roots. Persist as
`{"version":1,"team":"T1","marks":[["C1","1.000001","2.000001"]]}` at `<profile home>/gateway/slack-<team>.json`.


`POST /webhooks/slack/<profile>` exists only in events mode. HMAC-SHA256 over raw bytes of
`v0:<decimal X-Slack-Request-Timestamp>:<body>`, with `X-Slack-Signature: v0=<64 lowercase hex digits>`.
Reject absolute skew over 300 seconds. Use constant-time MAC verification. Limit raw body to 1 MiB before parsing.
JSON event example and challenge response:

```json
{"type":"event_callback","team_id":"T1","event_id":"Ev1",
 "event":{"type":"app_mention","channel":"C1","ts":"1.000001","user":"U1","text":"<@U9> hi"}}
{"type":"url_verification","challenge":"example"}
{"challenge":"example"}
```

Signed event callbacks get `200 {"ok":true}` after settlement. S4 returns an empty 200 for slash and interactive forms.
Malformed
requests get 400, bad signature/stale timestamp 401, foreign workspace 403, oversized 413, full/draining/failed
settlement 503, all with `{"ok":false}`. Accept Slack form encoding with `command` fields or a single JSON `payload`
field as defined in S4. Socket mode never mounts this URL. Both modes preserve the team id in `Route.scope`.

### Matrix transport

`GET /_matrix/client/v3/account/whoami` then `GET /_matrix/client/v3/sync?timeout=30000[&since=<token>]`.
Decode `{"next_batch":"s2","rooms":{"join":{"!r:x":{"state":{"events":[]},"timeline":{"events":[]}}}}}`.
Checkpoint `<profile home>/gateway/matrix-sync.json` is `{"version":1,"user":"@bot:x","since":"s2","saved_at":1700000000}`.
Use the existing Matrix Client-Server media and send paths, with each room, media and transaction path segment encoded
independently. Keep `m.thread` root and `m.in_reply_to` event id separate. Use UTF-8 bytes for the 15,000 byte default.

```rust
// hermes-matrix/src/adapter.rs
pub struct MatrixRouting {
    pub require_mention: bool, pub thread_require_mention: bool, pub auto_thread: bool,
    pub dm_auto_thread: bool, pub dm_mention_threads: bool, pub session_scope: MatrixScope,
    pub free_response_rooms: std::collections::HashSet<String>,
}
pub enum MatrixScope { Auto, Room, Thread }
pub fn with_routing(self, routing: MatrixRouting) -> Self;
// hermes-matrix/src/client.rs
async fn send_thread_message(&self, request: &SendRequest, root: &str)
    -> Result<String, MatrixClientError>; // default explicit Unavailable
// hermes-matrix/src/live.rs, feature live
pub struct MatrixLive {
    pub checkpoint: PathBuf, pub catch_up_window_seconds: u32, pub max_media_bytes: usize, pub reactions: bool,
}
pub fn configured(homeserver: &str, token: &str, user: &str, opts: MatrixLive)
    -> Result<LiveMatrixClient, LiveConnectError>;
```


### Discord agent tools

The model tools are `discord` and `discord_admin`. Each takes an object with required `action` and action-specific
fields below. All ids are strings of 1–20 ASCII digits representing a nonzero u64. No credentials or URL inputs.
Use the existing Hermes success/error envelope. The successful payloads and action order follow Python.

```rust
// hermes-tools/src/discord.rs
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiscordTool { Core, Admin }
pub struct DiscordScope {
    pub guilds: std::collections::HashSet<String>,
    pub channels: std::collections::HashSet<String>,
    pub roles: std::collections::HashSet<String>,
    pub actions: Option<std::collections::HashSet<String>>,
    pub members_intent: bool,
}
pub struct DiscordTools { /* private transport, scope and bucket pacer */ }
impl DiscordTools {
    pub fn new(transport: Arc<dyn hermes_discord::RestTransport>, scope: DiscordScope) -> Self;
    pub fn from_token(token: String, scope: DiscordScope) -> Self;
    pub fn spec(&self, tool: DiscordTool) -> Option<hermes_contracts::ToolSpec>;
    pub async fn execute(&self, tool: DiscordTool, args: &Value) -> Value;
}
pub fn discord_mutation_preview(call: &hermes_contracts::ToolCall) -> Option<String>;
impl HermesToolRegistry {
    pub fn register_discord(&self, tools: Arc<DiscordTools>, enable_admin: bool)
        -> hermes_contracts::ContractsResult<()>;
}
```

`discord.server_actions`: absent or empty string allows the catalogue subject to scope. An explicit list or CSV narrows
it, empty list denies all. `discord.tools.enabled=false`, `discord.tools.admin=false`, `discord.tools.guild_ids=[]`,
`discord.tools.channel_ids=[]`, `discord.tools.role_ids=[]`, `discord.tools.admin_users=[]`. Deny unknown or malformed
configuration. Enable per profile only. Without a token omit both tools. The admin flag requires enabled=true.
Scope is explicit in the operator CLI. In gateway turns it intersects the authenticated guild and native channel.
Guild-wide inspection and role changes in gateway turns additionally require the caller in admin_users.
Operator-authored scope and once-per-call approval apply to writes. No model parameter can widen either.

| Tool | Action | Required | Discord API v10 path and method |
| --- | --- | --- | --- |
| Admin | list_guilds | — | GET /users/@me/guilds |
| Admin | server_info | guild_id | GET /guilds/{guild_id}?with_counts=true |
| Admin | list_channels | guild_id | GET /guilds/{guild_id}/channels |
| Admin | channel_info | channel_id | GET /channels/{channel_id} |
| Admin | list_roles | guild_id | GET /guilds/{guild_id}/roles |
| Admin | member_info | guild_id,user_id | GET /guilds/{guild_id}/members/{user_id} |
| Core | search_members | guild_id,query | GET /guilds/{guild_id}/members/search?query=<encoded>&limit=<n> |
| Core | fetch_messages | channel_id | GET /channels/{channel_id}/messages?limit=<n>[&before=<id> or &after=<id>] |
| Admin | list_pins | channel_id | GET /channels/{channel_id}/pins |
| Admin | pin_message | channel_id,message_id | PUT /channels/{channel_id}/pins/{message_id} |
| Admin | unpin_message | channel_id,message_id | DELETE /channels/{channel_id}/pins/{message_id} |
| Admin | delete_message | channel_id,message_id | DELETE /channels/{channel_id}/messages/{message_id} |
| Core | create_thread | channel_id,name | POST /channels/{channel_id}/threads |
| Core | create_thread with anchor | channel_id,name | POST /channels/{channel_id}/messages/{message_id}/threads |
| Admin | add_role | guild_id,user_id,role_id | PUT /guilds/{guild_id}/members/{user_id}/roles/{role_id} |
| Admin | remove_role | guild_id,user_id,role_id | DELETE /guilds/{guild_id}/members/{user_id}/roles/{role_id} |

Optional `limit` clamps to [1,100] and defaults 50 for fetch_messages and search_members, matching Python's outer handler.
Reject both before and after together. Name is 1–100 chars.
query is a nonempty prefix of at most 100 chars. Optional message_id anchors thread creation, auto_archive_duration is
60, 1,440 (default), 4,320 or 10,080 minutes. Unknown actions and missing required parameters use Python wording.

## Tasks

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| T0 | Bound the shared Discord REST transport | M | — | Discord transport |
| B1 | Prepare routes and settle native choices | M | Plan 01 01, 18a, 29 | gateway adapter, daemon messaging |
| B2 | Preserve private replies and prepare committed routes | M | B1, Plan 01 16, 17, 28 | gateway adapter, delivery |
| D1 | Preserve Discord message routing | M | T0, Plan 01 01 | — |
| D2 | Own Discord live shard | M | B1, D1 | — |
| D5 | Create Discord threads after admission | M | B2, D2 | — |
| D7 | Recover missed Discord messages | M | D5 | — |
| D3 | Deliver Discord commands and buttons | M | B1, D2, D5 | — |
| D6 | Sync Discord slash command definitions | M | D3, Plan 01 22 | — |
| D4 | Support Discord inbound files | M | D1, T0 | — |
| S1 | Preserve Slack message routing | M | Plan 01 01 | — |
| S2 | Own Slack socket lifecycle and envelope settlement | M | B1, S1 | — |
| S6 | Rehydrate missed Slack thread context | M | B2, S2 | — |
| S3 | Authenticate Slack Events API requests | M | S2 | Slack manifest, lock |
| S4 | Deliver Slack slash commands and buttons | M | B2, S3 | — |
| S5 | Support Slack inbound files | M | S1 | — |
| M1 | Preserve Matrix message routing | M | Plan 01 01 | — |
| M2 | Own Matrix sync and plaintext room state | M | B1, M1 | — |
| M5 | Checkpoint and recover Matrix sync | M | M2 | — |
| M3 | Deliver Matrix commands and reaction buttons | M | B1, M5 | — |
| M4 | Support Matrix inbound and outbound files | M | M3 | — |
| G0 | Resolve typed profile configuration | M | Plan 01 07 | daemon platforms, agent turn factory |
| G1 | Register Discord factory | M | G0, D4, D6, D7, Plan 01 22, 33 | daemon platforms, manifest, lock |
| G3 | Register Slack factory | M | G1, S3, S4, S5, S6 | daemon platforms, manifest, lock |
| G2 | Register Matrix factory | M | G3, M4 | daemon platforms, manifest, lock |
| G4 | Wire provider health to status | S | G2, Plan 01 32, 33 | daemon supervisor |
| C1 | Add setup and operator checks | M | G4, Plan 01 35 | CLI gateway commands |
| T1 | Add Discord tool schema and read dispatch | M | T0 | tools manifest, tools lib, lock |
| T5 | Project Discord read results | M | T1 | — |
| T2 | Add Discord moderation and management actions | S | T5 | — |
| T6 | Add one-time approvals for Discord writes | S | B1, Plan 01 15, 18, 28 | agent turn factory, daemon approvals |
| T3 | Gate Discord chat tools | M | T2, T6, G4, Plan 01 14, 15, 28 | agent turn factory, daemon messaging |
| T4 | Expose Discord toolsets to the interactive CLI | M | T3 | CLI approval and toolsets |

### T0. Bound the shared Discord REST transport — M **STRONG**

- **Files** existing `hermes-discord/src/{transport,payload}.rs`.
- **Read first** Rust `ReqwestTransport::with_base`, its RestTransport implementation, `request_paced`. Python
  `tools/discord_tool.py::_discord_request` and `_read_limited_response_body`.
- **Do**
  1. In `parse_snowflake`, reject zero, empty, more than 20 ASCII digits, sign/space, and numeric overflow before
     constructing Twilight Id. Use a fixed error without the original value. Use a no-redirect reqwest client and 15 s cap.
     Retain a constructor failure as a fixed transport error.
     Remove token-bearing derived Debug. Keep with_base for existing test/proxy callers. Tools use the fixed API base.
  2. Add `pub fn encode_query(pairs: &[(&str, &str)]) -> String` using `reqwest::Url::query_pairs_mut`.
     Share a bounded body reader for JSON and multipart outcome, success <=4 MiB, error <=64 KiB, checking both headers and
     chunks. Use the fixed messages `Discord API response body exceeded 4194304 bytes.` and
     `Discord API error body exceeded 65536 bytes.`. Return no raw URL or credential in transport failures.
     Keep structured rate-limit headers and request_paced's explicit 429 retry. Omit the JSON body on null GET/DELETE.
- **Tests first** in transport tests `discord_rest_body_cap_and_redirect` uses a loopback fixture returning chunked overflow,
  a redirect to a second fixture and a 204. Expect fixed overflow/redirect errors, zero second-host hits and empty 204 body.
  `discord_zero_snowflake_is_rejected` checks 0. Current transport follows redirects and zero reaches Id::new.
- **Accept** `cargo test -p hermes-discord discord_rest_body_cap_and_redirect` passes.
- **If** the fake REST outcome bypasses HTTP, test the real reqwest transport against the loopback fixture.

### B1. Prepare routes and settle native choices — M **STRONG**

- **Files** existing `hermes-gateway/src/{adapter,messaging}.rs` and
  `hermes-daemon/src/messaging/{intake,approvals}.rs`.
- **Read first** Rust `PlatformAdapter`, Plan 01 `Event`, `accept_event`, `PromptGate` and `Requests`.
  Python `plugins/platforms/discord/adapter.py::_handle_message`, `gateway/run_inbound.py::_handle_message`.
- **Do**
  1. Add LiveState, Choice, plan_route, prepare_route, send_choices and report_verdict from Interfaces. In accept_event
     call the synchronous plan_route after admission and before deriving K. Keep the original provider identity I for
     dedup. Make no provider calls during the intake lock. The prepared route travels inside the committed Event.
  2. Reuse Plan 01's `approval_to`, `Part::Approval` and `Requests`. Its default calls send_choices with the four
     existing choices and text, then falls back to send_to on Unsupported. Keep Telegram's existing override. For a native
     callback, validate action and exact prompt receipt, reject expired/replayed actions and call answer_callback.
  3. On native slash admission report false for denied actors, and true only after durable claim, before Work runs.
     On callbacks report true only for the matching resolved actor and prompt. A duplicate must not resolve a second time.
     Transient error uses negative settlement regardless of verdict. Never hold the registry lock across adapter awaits.
- **Tests first** in daemon messaging tests, `route_preparation_follows_admission` passes a denied then allowed event.
  Only the allowed event triggers the fake hook and uses its returned thread key. `foreign_choice_cannot_resolve`
  passes an authenticated click by another allowed user and expects denial, then one successful original actor click.
  The current handler has no preparation hook and cannot bind these providers' native callbacks.
- **Accept** `cargo test -p hermes-daemon route_preparation_follows_admission` and
  `cargo test -p hermes-daemon foreign_choice_cannot_resolve` each pass one test.
- **If** Plan 01 already implements native choices with equivalent actor and receipt checks, use its types and keep its
  tests.

### B2. Preserve private replies and prepare committed routes — M

- **Files** existing `hermes-gateway/src/adapter.rs` and
  `hermes-daemon/src/{delivery.rs,messaging/worker.rs,messaging/stream.rs}`.
- **Read first** Rust Plan 01 `Outbox::reply`, `run_one`, `Pump::run`, `send_recorded`. Python
  `SlackAdapter._send_slash_reply`, `_send_slash_ephemeral` and `_handle_slash_command` in
  `plugins/platforms/slack/adapter.py`.
- **Do**
  1. Add private_reply and send_for from Interfaces. Route every final reply chunk through send_for with the trusted Event.
     Preserve the original Outbox send claims and uncertain-send rules.
  2. For private replies skip starting the streaming pump. Sender, chat and thread stay in Event. Avoid the large-text
     media fallback on that path. Use the same private route for all chunks and errors.
  3. In worker::run_one after rechecking access, await prepare_route before typing, downloads or a model call.
     Check that the route and identity match the committed row after enrichment. On a failure, finish through the existing
     worker error path without a model call. The adapter returns its own provider-safe operational notice if applicable.
- **Tests first** in delivery tests `private_command_reply_never_uses_public_send` sets private_reply=true and returns
  a fake receipt via send_for, while send_to and media_to record zero calls. The previous final path always used send_to.
- **Accept** `cargo test -p hermes-daemon private_command_reply_never_uses_public_send` passes.
- **If** the process restarts after durable admission, reconstruct the private route from stored Event and retry only safely.

### D1. Preserve Discord message routing — M

- **Files** existing `hermes-discord/src/adapter.rs` and `hermes-discord/src/lib.rs`.
- **Read first** Rust `DiscordAdapter::feed_gateway_message_json`, `normalize_inbound_value`, `resolve_channel_id`,
  `PlatformAdapter for DiscordAdapter`. Python `DiscordAdapter._handle_message`, `_discord_channel_keys` and
  `_discord_thread_require_mention` in `plugins/platforms/discord/adapter.py`.
- **Do**
  1. Implement the shared Discord routing interfaces. Default DiscordRouting requires mention and auto_thread.
     All other flags are false and all channel lists are empty. Accept Discord message types 0 and 19. Use validated
     snowflakes.
     Resolve DMs from absence of guild, existing threads from validated parent metadata, and all other guild text as Channel.
     Set both `msg.chat_id` and `route.chat` to parent for threads and `route.thread` to the actual thread id.
     Set guild id in `Route.scope`. Use the native id for both `msg.message_id` and `event_id`. Use the actual
     author id and bot flag. Drop self even if allowed.
  2. Ignore non-allowlisted channels and all ignored channels. Match thread plus parent, and `*`. Guild messages address
     Hermes if mention is disabled, the channel is free, the bot is explicitly tagged, or the known bot thread is exempt.
     Read explicit tag from raw text before `strip_self_mentions`. A forwarded quote or reply ping alone is insufficient.
     DMs bypass mention, unless disabled. Implement `limits`, `send_to`, `media_to`, `typing_in` with existing send methods
     and a cloned message with native thread target. Skip parent reply references when creating a reply inside a new thread.
  3. Keep `inbound_sender` and fixture feeds compatible. Add a bounded Event channel beside the legacy receiver. Rich polls
     select either via cancel-safe recv. One consumer uses either entry point. Dedup on new rich events via core settlement,
     never on enqueue before knowing it succeeded. Keep the legacy `next_inbound` dedup contract.
- **Tests first** in adapter tests, `rich_thread_keeps_parent_and_native_target` uses guild channel 20, parent 10,
  author 30 and message 40. Expect parent 10 in the event and REST `channels/20/messages`. `mention_gate_uses_raw_text`
  compares content `<@!99> hi` and `hi` with a resolved reply ping. Existing inbound shape loses routing and mention status.
- **Accept** `cargo test -p hermes-discord` passes both new tests and the original adapter suite.
- **If** channel metadata is missing for a guild thread, defer to D2's channel lookup and reject on lookup failure.

### D2. Own the Discord live shard — M **STRONG**

- **Files** existing `hermes-discord/src/{adapter,live}.rs`.
- **Read first** Rust `spawn_live_gateway`, `live_intents`, `needs_server_members_intent`, `DiscordAdapter::shutdown`.
  Python `DiscordAdapter.connect`, `_discord_message_admission` and the READY handler in
  `plugins/platforms/discord/adapter.py`.
- **Do**
  1. Add `with_gateway`. Extract shard-owned state into a cloneable internal handle if needed. Keep one sender and task.
     Start under a lifecycle lock. Wait up to 30 seconds for READY. Require the READY user equal the configured account id.
     Wrong identity and non-retryable gateway closes enter Failed and close intake. Never print Twilight errors containing
     URLs.
  2. Use Twilight for heartbeat, identify and resume. Include GUILDS for thread/channel state, DM and guild message intents,
     message content, and members only for named users/roles. Keep Discord's current ready-event identity and app id.
     Dispatch MESSAGE_CREATE through D1's normalizer. Cache thread id to parent from thread events, including
     GUILD_CREATE and THREAD_LIST_SYNC state. Fall back to paced GET `channels/{id}` on cache miss and trust only its ids.
  3. Read shard events without awaiting a full intake queue. On saturation mark Reconnecting and reconnect for replay or
     D7 backfill when enabled, retaining the last settled recovery cursor. Expose state transitions and close task on
     quiesce/shutdown.
     A recoverable shard exit retries with delays 1, 2, 4, 8, 16, 30 seconds capped at 30 while the adapter stays enabled.
     `quiesce` cancels network intake, then `shutdown` closes receivers. Preserve `spawn_live_gateway` for old callers.
- **Tests first** in live tests, `ready_rejects_wrong_account` feeds READY for 91 with expected 90. No event is received and
  state is Failed. `resume_does_not_spawn_second_reader` feeds Ready, disconnect, Resumed through a local event source.
  Expect Running/Reconnecting/Running and one active reader. Existing live entry point reads only MESSAGE_CREATE.
- **Accept** `cargo test -p hermes-discord --features live-gateway` passes with no external requests.
- **If** Twilight reports terminal disallowed intents (4014), stop retrying and expose a fixed diagnostic to setup.

### D5. Create Discord threads after admission — M **STRONG**

- **Files** existing `hermes-discord/src/{adapter,live}.rs`.
- **Read first** Rust `DiscordAdapter::create_thread`, `create_thread_payload` and `DedupSet::claim`.
  Python `plugins/platforms/discord/adapter.py::_auto_create_thread`, `_derive_auto_thread_name`, `_handle_message`.
- **Do**
  1. In plan_route, select auto-threading for an admitted top-level eligible guild event when auto_thread is true.
     Exclude existing threads, DMs, native replies, slash/callback events, no_thread_channels, and free channels unless
     opted in. Track message kind in bounded pending metadata. Set route.thread to the original message snowflake
     and kind to Thread. Discord's thread-from-message uses that same id. Keep msg.chat_id and I stable.
     In Work, prepare_route uses the validated original message to seed the thread for 1,440 minutes. Remove mention
     tokens and collapse whitespace in its title. Existing threads bypass creation except on a projected seed id.
     Use `Hermes` for empty text. Truncate over 80 characters to 77 plus three periods, matching upstream.
  2. Mark the seed id before creating so a starter echo cannot start a second turn. Record a returned thread under
     the same lock as the filter's known-thread state. On a definite transient pre-send failure, retry after 750 ms.
     An ambiguous result may mean the thread exists. GET `channels/{original_message_id}` and use it only if type
     is a thread and parent matches. The returned thread must equal the committed root. Stop the turn on any other failure.
     Send the fixed
     notice from locales/en.yaml: `⚠️ Hermes could not create a Discord thread for this message, so the request was not
     processed. Please retry.` Use one literal line for the notice. A retry can re-use a verified existing thread.
  3. Store up to 5,000 known thread ids. Only admitted thread activity or a successful thread send marks participation.
     Require the verified result to match the committed route.thread. Preserve thread follow-up rules.
- **Tests first** in adapter tests `auto_thread_failure_has_no_parent_delivery` uses 403 and checks the notice and
  no prepared route. `replayed_thread_seed_uses_existing_thread` injects a timeout and an existing thread GET and
  expects one created thread and no duplicate starter. The current adapter can create threads only when called manually.
- **Accept** `cargo test -p hermes-discord --features live-gateway auto_thread_` passes. The replay test passes too.
- **If** seed lookup fails, surface the fixed notice. The port avoids the upstream fallback that posts an extra seed.

### D7. Recover missed Discord messages — M **STRONG**

- **Files** existing `hermes-discord/src/{adapter,live,lib}.rs`, new `hermes-discord/src/recovery.rs`.
- **Read first** Rust `request_paced`, `normalize_inbound_value`, D2 shard dispatch and D5 thread state.
  Python `plugins/platforms/discord/adapter.py::_dispatch_recovered_message`, `_missed_message_backfill_channels`,
  `_missed_message_backfill_limit`, `_run_missed_message_backfill` and `recovery.py::DiscordRecoveryStore`.
- **Do**
  1. Persist DiscordRecovery progress and known threads in the checkpoint defined in Interfaces. Retain at most 1,000
     channel cursors. Never trust a checkpoint from a different account. Use the existing atomic file pattern
     with restrictive permissions. On a cold READY or fresh identify after reconnect, run one bounded scanner job.
  2. With enabled=false skip scans. When enabled, default to the union of configured numeric allowed/free channels.
     Explicit empty disables and wildcard is a setup error. Scan explicitly configured channel IDs plus known threads
     with an allowed parent. GET `channels/{id}/messages?limit=<n>&after=<cursor>`. With no cursor, request recent history
     and filter on the configured time window. Page up to 100 at a time and use the Interfaces dispatch and time bounds.
     Before offering events, sort by snowflake ascending. Use D1 normalizer and the same gateway admission as live.
  3. Keep live events for that channel behind its active recovery page. Only an unbroken settled prefix advances cursor.
     If the cap cuts a page, resume after the last settled id before taking a later page. A 403 skips that channel for this
     connection and leaves its cursor. Retry transient failures with D2 backoff. Core dedup covers accepted replay and
     replaces upstream's independent three re-dispatch attempts. Never assume Discord will resume every missed event.
- **Tests first** in recovery tests `recovery_cursor_stops_at_unsettled_gap` feeds ids 101, 102, 103 and settles
  true, false, true. Restart queries after 101. `recovery_refuses_foreign_checkpoint` loads a different account and sees
  no cursor. Existing Discord live code has no durable checkpoint or scanner.
- **Accept** `cargo test -p hermes-discord --features live-gateway recovery::tests` passes both.
- **If** a checkpoint write fails, keep the previous persisted cursor and use core dedup through replay.

### D3. Deliver Discord commands and buttons — M **STRONG**

- **Files** existing `hermes-discord/src/{adapter,live,lib}.rs`, new `hermes-discord/src/interactions.rs`.
- **Read first** Rust `button_payload`, `action_row_payload`, `DiscordAdapter::send`, D2's shard dispatch.
  Python `DiscordAdapter._run_simple_slash`, `_build_slash_event` and
  `plugins/platforms/discord/adapter_component_auth.py::component_chat_context`.
- **Do**
  1. Subscribe to `INTERACTION_CREATE` through the trusted shard. Decode type 2 app commands and type 3 buttons.
     Guild actor is `member.user.id`, DM actor is `user.id`. Check READY application id, thread/parent and channel rules.
     For slash text render `/<data.name> <string option>`, cap names/descriptions per D6. Retain the nonsecret interaction
     id as event id, with no message reply anchor. Buttons require `data.custom_id="hermes:<action>"` and `message.id`.
     Set the message id to the prompt receipt and `callback=Some((interaction_id, action))`.
  2. Keep tokens in an expiring memory table by interaction id. Wait for both settlement and report_verdict for up to 2.5
     seconds.
     Send callback type 5 for an accepted slash, type 6 for an accepted button, and type 4 with `flags:64` for refusal:
     `{"type":4,"data":{"flags":64,"content":"This action is unavailable."}}`.
     POST `/interactions/{id}/{token}/callback` with a no-auth, no-redirect client. Never log that path. On successful
     slash defer, delete `/webhooks/{application_id}/{token}/messages/@original` after posting the first normal reply.
     The same no-auth client follows the fixed Discord origin only. Unknown or already answered ids have no second ACK.
  3. Implement `send_choices` via one action row of buttons and `allowed_mentions.parse=[]`.
     Reuse Discord's existing pacing for bot-auth REST. An authorized verdict can retire the prompt's buttons by PATCH.
     Derive label bounds with `button_payload`. Never let an unauthorized click edit the prompt.
- **Tests first** `interaction_button_preserves_actor_and_prompt` submits id 5, actor 8, receipt 9 and action a.
  expect callback and no token in the serialized event. `unapproved_interaction_never_mutates_card` expects only
  the ephemeral refusal, no PATCH. Put tests in interactions.rs. No current interaction event is dispatched.
- **Accept** `cargo test -p hermes-discord --features live-gateway` passes both and existing text tests.
- **If** the token expired before ACK, report expiry locally and suppress work that still depends on interactive
  confirmation.

### D6. Sync Discord slash command definitions — M

- **Files** existing `hermes-discord/src/{adapter,live,interactions}.rs`.
- **Read first** Rust `register_application_commands`, `application_command_payload`. Python
  `DiscordAdapter._register_slash_commands`, `_get_discord_command_sync_policy`,
  `plugins/platforms/discord/adapter_command_sync.py::DiscordCommandSyncMixin._safe_sync_slash_commands`.
- **Do**
  1. Add `pub enum CommandSync { Safe, Bulk, Off }` and `pub command_sync: CommandSync` to `DiscordGateway`.
     Read `DISCORD_COMMAND_SYNC_POLICY` in G1, default safe. Unknown input falls back to safe. Off makes zero requests.
     On READY, safe GETs current `applications/{id}/commands`, compares semantic fields, and POSTs missing commands
     or PATCHes changed commands by id. Ignore provider-added defaults in the projection. Preserve foreign definitions
     in safe mode. Python removes obsolete ones. Preserving them avoids taking ownership of another app user's commands.
  2. Bulk explicitly uses `register_application_commands`. Cap definitions at 100. G1 passes Plan 01's supported catalogue
     including aliases valid on Discord, with lowercase names of 1–32 chars, descriptions 1–100 chars and optional
     string option `args` for commands that take inputs. Keep gateway aliases that fit. Use the existing /help fallback
     for unsupported names typed as text. Do not advertise Python-only plugin commands that the port cannot handle.
  3. Run sync after authenticated READY in its own bounded job, never in the frame loop. No-op for an unchanged remote
     registry. Respect retry-after through `request_paced`. Permanent errors expose safe status without retry storms.
- **Tests first** in interactions tests, `safe_sync_preserves_foreign_slash` feeds unchanged `help`, unrelated `weather`,
  absent `stop`. Expect GET and a single POST for stop. `off_sync_makes_no_request` expects zero calls.
  Existing sync helper can only bulk PUT the supplied commands.
- **Accept** `cargo test -p hermes-discord --features live-gateway safe_sync_preserves_foreign_slash` passes one test.
- **If** safe would go over 100 with unmanaged commands, stop adding at capacity and surface a fixed warning.

### D4. Support Discord inbound files — M **STRONG**

- **Files** existing `hermes-discord/src/{adapter,lib}.rs`, new `hermes-discord/src/download.rs`.
- **Read first** Rust `normalize_inbound_value`, `DiscordAdapter::send_media_inner`, `transport::request_paced`.
  Python `DiscordAdapter._read_attachment_bytes`, `_collect_attachment_media`, `_discord_max_attachment_bytes`.
- **Do**
  1. Map Discord `attachments` to `RemoteFile`. Persist id as JSON array `["channel","message","attachment"]`. Take
     the effective native channel, not the parent. Map MIME prefixes and voice metadata. Default unknown types to Document.
     Resolve a reference's attachments only if it has validated original ids and the same native channel.
  2. In `download` fetch that message via bot REST, locate its exact attachment id and take URL from that response.
     Download with no credentials, no redirects and HTTPS default port from `cdn.discordapp.com` or `media.discordapp.net`
     with `/attachments/` prefix. Stream `Response::chunk` with the smaller of caller max and 32 MiB. Refuse advertised
     over-cap length or MIME text/html before returning. Set the G1 configurable cap with
     `pub fn with_attachment_cap(self, bytes: usize) -> Self`. Python interprets 0 as unlimited. This port rejects 0.
- **Tests first** in download tests `attachment_ref_has_no_cdn_query` expects only the three IDs and
  `download_refuses_redirect_and_over_cap` checks 302 and a streamed overflow against an injected HTTP fixture.
  Current Discord input drops attachment descriptors and offers no download path.
- **Accept** `cargo test -p hermes-discord --features live-gateway download::tests` passes both tests.
- **If** CDN signature expired, one fresh metadata lookup is enough. Return the fixed error `Discord attachment unavailable`.

### S1. Preserve Slack message routing — M

- **Files** existing `hermes-slack/src/{adapter,normalize,lib}.rs`.
- **Read first** Rust `normalize_event_callback`, `SlackAdapter::send`, `send_blocks`,
  `ThreadWatermarks::observe`. Python `plugins/platforms/slack/adapter.py::_prefilter_inbound`,
  `_channel_gate_allows`, `_should_wake_on_unmentioned_message`, `_session_thread_ts`, `_resolve_thread_ts`.
- **Do**
  1. Add `SlackMode`, `SlackLive` and `with_live`. Keep existing legacy constructor and tests valid. Add a private
     `normalize_rich_message` using the current parser. `team_id` must match configured team. Accept message and
     app_mention. Use the same `ts` as event id for both. Keep `message_changed` only when its original id was unseen
     (core dedup). Drop foreign Slack Connect DM authors, own user, and unsupported subtypes. Preserve actor and bot flag.
     Use channel_type im or D-prefixed DM, mpim as Group, and real replies as Thread. DMs bypass mention unless disabled.
  2. Ignore ignored channels always, and denied channels outside DMs. Defaults for require_mention, reply_in_thread and
     dm_top_level_threads_as_sessions true. Other boolean SlackLive fields default false. Lists default empty.
     Mention is explicit `<@bot-id>`, also in native rich_text user elements, or a trusted app_mention event. Strip only
     the bot's tag. Free channels bypass mention except when specifically listed in require_mention_channels. Existing
     bot-touched/mentioned threads wake on follow-up unless strict or thread-require-mention applies.
     Require a mention on thread replies even in free-response channels when thread_require_mention is true.
     Plan 01 has no per-event reply_expected flag. For thread_followup_silence=true, quietly skip unaddressed
     channel follow-ups. Upstream can process these while allowing the model to stay silent. When ignore_other_user_mentions
     is true, an initial tag for someone else stays quiet.
  3. Use `thread_ts` for real replies and `ts` for top-level reply threads by default. With reply_in_thread false use
     flat sends for top-level channel posts only. With dm_top_level_threads_as_sessions false keep unthreaded DM session
     keys. When reply_in_thread is true use the original `reply_to` to anchor its first reply. For media and text in a
     real thread, rewrite `reply_to` to `route.thread` before existing send code. Implement `next_event` and `limits`,
     with a 256-event rich queue and a cancel-safe poll. Keep one legacy queue consumer for non-live callers.
- **Tests first** in normalize tests `app_mention_and_message_share_workspace_key` expects same Event id and T1 scope.
  `bot_touched_thread_keeps_root_with_flat_replies` uses root 1.000001, reply 2.000001 and reply_in_thread false,
  and expects addressed and POST thread_ts of 1.000001 in adapter tests. Current normalizer discards workspace and thread.
- **Accept** `cargo test -p hermes-slack` passes both and existing adapter tests.
- **If** auth.test has not resolved own bot identity yet, rich messages stay unavailable.

### S2. Own Slack socket lifecycle and envelope settlement — M **STRONG**

- **Files** existing `hermes-slack/src/{adapter,transport,normalize}.rs`, existing `hermes-slack/tests/adapter.rs`.
- **Read first** Rust `SlackAdapter::start`, `receive_loop`, `tick_watchdog`, `stop_loop`, `HttpTransport::dial_socket`.
  Python `SlackAdapter.connect`, `_socket_watchdog_loop`, `_on_socket_mode_task_done` and
  `plugins/platforms/slack/adapter_socket_lifecycle.py::SlackSocketLifecycleMixin`.
- **Do**
  1. At rich startup call `auth.test` using the bot token. Require `team_id` equal SlackLive.team and a usable `user_id`.
     Events mode starts intake without dialing. Socket mode opens the app-token URL, accepts wss only on
     `wss-primary.slack.com` or `wss-backup.slack.com`, and waits up to 30 s for hello. Strip raw errors and remove
     token-bearing Debug from `SlackConfig`. Add distinct timeout/closure handling for authenticated transport.
  2. Serialize lifecycle under one async lock. A reader handles `disconnect`, EOF, stale traffic (60 s minimum),
     and close. Redial via a fresh `apps.connections.open` after delays 1, 2, 4, 8, 16, 30 s, capped at 30.
     Drive existing 15 s watchdog. Touch last_activity on ping/pong as well as JSON. Answer ping without resetting the
     app lifecycle. Report Starting, Running, Reconnecting and Failed. Shutdown cancels before closing, then drains.
  3. For ordinary ignored envelopes ACK `{"envelope_id":"e1"}` immediately. For accepted rich candidates, keep bounded
     pending envelope ids per normalized event and ACK on `settled(true)`, before 2.5 seconds. A full queue, timeout or
     negative settlement leaves the envelope unacknowledged for Slack retry. No network await in the socket reader for
     settled events. Hand ACK to the current connection's bounded writer. Duplicate envelopes share one durable event.
     Preserve legacy ack-first behavior for standalone adapter callers using the original constructor.
- **Tests first** in adapter integration tests `managed_socket_ack_follows_settlement` observes no ACK until true, then one
  ACK. `managed_disconnect_cancels_old_reader` injects disconnect followed by hello on a new fake socket and expects a
  new URL, old socket closed before the new reader, and Running. Current socket marks all frames ACKed before intake.
- **Accept** `cargo test -p hermes-slack managed_` passes both and `cargo test -p hermes-slack` passes legacy tests.
- **If** auth.test returns invalid_auth/revoked, fail without retry. Slack frame URLs are secret-bearing. Emit only fixed
  errors.

### S6. Rehydrate missed Slack thread context — M

- **Files** existing `hermes-slack/src/{adapter,watermark,lib}.rs`, new `hermes-slack/src/rehydrate.rs`.
- **Read first** Rust `ThreadWatermarks::{observe,snapshot,restore,is_newer}`, `SlackTransport::api_call`.
  Python `SlackAdapter._hydrate_thread_context`, `_thread_watermark_io`, `_get_thread_watermark`,
  `_bot_authored_thread_root` and `_set_thread_watermark`.
- **Do**
  1. On Slack auth success load the profile checkpoint from Interfaces, verify team and version, and restore sorted
     watermarks. Save only after durable settlement of an addressed thread event. Update atomically with cap of 5,000.
  2. After admission, on first live inbound reply per root following start or reconnect, call `conversations.replies`
     using channel and root, `oldest=<watermark>`, `latest=<incoming ts>`, `inclusive=false`, `limit=15`.
     Filter to the exact interval and sort by numeric ts. Use older events as quoted background, never as new commands.
     Render at most 8 KiB of text as `[Earlier Slack thread context]` and include the current text verbatim at the end.
     Restore bot-touched thread wakeup from known settled roots. On an unknown thread, require a mention for cold
     wakeup. After admission use `conversations.history` with the exact root ts when it is unavailable via replies.
     Bound root lookup cache to 2,500 for 60 seconds. Upstream can wake a cold thread through a pre-admission lookup.
     The port limits lookups to already admitted work.
  3. Use one attempt per thread per successful connection generation. Preserve Slack's delivery retry for missed top-level
     events. Do not replay arbitrary channel backlog. A missing_scope leaves the current authorized turn intact and emits
     a fixed diagnostic. Never count the failed fetch as a persisted watermark advance beyond the current settled message.
- **Tests first** in rehydrate tests, `restarted_thread_uses_only_missed_context` starts from 2.000001, reads ids 1, 3, 4
  with incoming 4.000001, and expects only the id 3 content and no separate event. `watermark_requires_team_match`
  loads T2 on T1 and restores nothing. Existing watermark store is process-local only.
- **Accept** `cargo test -p hermes-slack rehydrate::tests` passes both tests.
- **If** Slack allows replies only for a user-token scope in that channel, keep least privilege and show the fixed
  diagnostic.

### S3. Authenticate Slack Events API requests — M **STRONG**

- **Files** existing `hermes-slack/Cargo.toml`, `hermes-slack/src/{adapter,lib}.rs`,
  new `hermes-slack/src/events_api.rs`. Cargo.lock changes are permitted here for the dependency edges.
- **Read first** Rust `SlackAdapter::start`, `normalize_envelope`, S2 rich intake, and the existing
  `hermes-daemon/src/dashboard_api_messaging.rs::hmac_sha256`. Python `SlackAdapter._event_team_id` and
  `_register_bolt_handlers`. Python has no signed HTTP listener for this adapter. Use the wire contract in Interfaces.
- **Do**
  1. Reuse workspace versions axum =0.8.9, hmac =0.13.0 and sha2 =0.11.3. Re-export `events_router` from adapter.rs. Accept
     only POST
     on the literal path provided by G3. Cap bytes at 1 MiB. Verify the HMAC over the raw body before parsing it.
     Parse one timestamp and one signature header. Reject duplicates, stale/future timestamps and malformed hex.
     Use `hmac::Mac::verify_slice` with decoded bytes. Keep timestamp as presented for the signed base string.
  2. Use a shared `offer_payload` to bind the authenticated workspace before normalization. The accepted URL-verification
     response must be signed too. Restrict challenge to a string up to 1,024 bytes. Parse JSON by content type and reject
     trailing data. Wait up to 2.5 s for settlement, otherwise send 503. Ignored signed events get 200 without enqueue.
     Never use the request body or a caller-supplied path to select the profile.
  3. Make clock and body verification testable with pure helpers. Use the same queue limit and settled mapping as Socket
     Mode.
     Keep the signing secret inside HTTP state with no Debug. S4 adds form bodies without changing raw byte verification.
- **Tests first** in events_api tests, `signed_challenge_checks_raw_bytes` signs the JSON bytes with fake key and expects
  200 plus exact challenge. One added space with the same signature gives 401. `stale_and_foreign_are_rejected` checks
  301 seconds past/future and signed T2 on T1. `full_ingress_retries` checks 503. No signed route exists before this task.
- **Accept** `cargo test -p hermes-slack events_api::tests` passes all three cases.
- **If** a signed delivery retries with new transport headers, only the original Slack event identity deduplicates it.

### S4. Deliver Slack slash commands and buttons — M **STRONG**

- **Files** existing `hermes-slack/src/{adapter.rs,normalize.rs,adapter/events_api.rs}`, existing
  `hermes-slack/tests/adapter.rs`.
- **Read first** Rust `normalize_slash_command`, `send_blocks`, `button_block`, S3 `offer_payload`.
  Python `plugins/platforms/slack/adapter_slash_payload.py::{slash_command_text,slash_thread_id}` and
  `SlackAdapter._handle_hermes_command`, `_handle_slash_command`, `_begin_interaction`, `_handle_approval_action`.
- **Do**
  1. Accept verified URL-encoded slash params and one encoded JSON `payload` for `block_actions`. Reject duplicate
     keys, mixed form shapes and unrecognized native slash names. Allow /hermes, map its supported subcommand to a
     slash, map compact to /compress, use /help for empty and treat other text as an ordinary question. Preserve spacing
     for native commands. Prefer thread_ts over message_ts across top-level, message and container. Apply channel and DM
     gates.
  2. Slack wire fields for native slash are `team_id,channel_id,user_id,command,text,trigger_id` plus optional context.
     Set event id `slash:<lowercase SHA-256 hex of trigger_id>` for slash and
     `button:<SHA-256 hex of trigger_id>` for buttons. Store no trigger or response URL in Event. Treat `/hermes`
     free-form questions as public with prefix `ask:` instead of `slash:`. `private_reply` matches `slash:`.
     Deliver private command replies with `chat.postEphemeral` scoped to channel, authorized actor and thread.
     This differs from upstream response_url use and avoids persisting or posting to a capability URL. Suppress streaming.
  3. Make `send_choices` use `section_block`, `button_block`, `actions_block`, `sanitize_blocks` and `send_blocks`.
     Set action_id `hermes_choice`, value to the opaque gateway token. For the matching type extract `team.id`,
     `user.id`, `channel.id`, `container.message_ts` and the first action only. Reject multi-actions. Set message_id
     to the prompt receipt. On a valid decision retire controls via `chat.update` with empty blocks. Unauthorized clicks may
     receive a private refusal, with no prompt mutation. Socket and HTTP ACK use the same deadline and settlement.
- **Tests first** in Slack integration tests, `slash_hermes_maps_command_and_free_text` compares `model x` with
  `explain the code` and checks private versus public API calls. `block_action_preserves_actor_and_receipt` asserts
  U1 and 1.000001 plus action token, with no trigger or response URL in Event. Old parser preserves no click or context.
- **Accept** `cargo test -p hermes-slack slash_hermes_maps_command_and_free_text` and
  `cargo test -p hermes-slack block_action_preserves_actor_and_receipt` each pass one test.
- **If** a slash permission isn't installed, report the missing manifest entry. Never fall back to a public private-command
  reply.

### S5. Support Slack inbound files — M **STRONG**

- **Files** existing `hermes-slack/src/{adapter,normalize,transport}.rs`, existing `hermes-slack/tests/adapter.rs`.
- **Read first** Rust `fetch_slack_file`, `SlackTransport::fetch_bytes`, `assert_safe_slack_file_url`.
  Python `SlackAdapter._collect_inbound_media`, `_download_slack_file_bytes`, `_resolve_file_stub` and
  `plugins/platforms/slack/file_urls.py::is_slack_file_url`.
- **Do**
  1. Map file ids from `event.files`, also the event's listed forwarded file ids, dedup in order by id. Use the
     authenticated team and file id as a JSON array in `RemoteFile.id`. Classify image/audio/video/document,
     and Slack audio subtype or audio_message filename as Voice unless Slack video. No URL in the durable Event.
  2. Use `files.info` with file id and the same workspace bot. Refuse mismatched file id/team. Cap downloads to min
     of caller max and 20 MiB, and require a known size for Document. Add `fetch_private_file(&self, url: &Url,
     max: usize)` to SlackTransport with default explicit error. HttpTransport uses bearer auth only on the validated
     Slack CDN, checks the CDN path/host on each of at most three manual redirects, rejects HTML and caps actual bytes.
     Use a separate no-redirect client. Do not reuse generic fetch for authorized bytes.
- **Tests first** Slack integration `slack_file_ref_uses_workspace_and_file_id` checks both ids and no URL.
  Transport unit test `slack_private_download_rejects_foreign_redirect` validates a Slack CDN start and an external
  redirect refusal before any second request. Current transport never authenticates private files or retains descriptors.
- **Accept** `cargo test -p hermes-slack slack_file_ref` and `cargo test -p hermes-slack slack_private_download` pass.
- **If** missing_scope or login HTML, return `[Slack attachment notice] File unavailable. Check the app's files:read scope.`

### M1. Preserve Matrix message routing — M

- **Files** existing `hermes-matrix/src/{adapter,client,live}.rs`, new `hermes-matrix/src/adapter/routing.rs` (child module).
- **Read first** Rust `RawInboundMessage`, `MatrixAdapter::enqueue_inbound`, `classify_room`, `send_room_message`.
  Python `plugins/platforms/matrix/adapter.py::_on_room_message`, `_resolve_message_context`, `_content_mentions_bot`,
  `_extract_reply_context` and `_apply_relation_metadata`.
- **Do**
  1. Add MatrixRouting and MatrixScope. require_mention and auto_thread default true. Default thread_require_mention,
     dm_auto_thread
     and dm_mention_threads to false. Session scope defaults to Auto and free rooms are empty. Preserve current DM-only
     default. Groups require
     allow_group_rooms or an allowed_rooms entry, and a nonempty allowed_rooms restricts groups. Member count <=2 is a DM.
     Unknown count never confers DM. Refuse malformed room/event/user ids and self sender, including case-folded match.
     Keep expected MXID in MatrixConfig. In rich mode a missing own id is a configuration error.
  2. In the live-gated child module normalize `m.room.message` text, with `m.notice` only if process_notices, tag notices
     as bot messages, skip `m.replace`, and strip Matrix reply-fallback quote before testing text mentions.
     Address room text if explicitly tagged via m.mentions, rendered Matrix.to link or complete bot MXID. Also accept
     the Python localpart word rule, admitted slash text, free room, or a participating thread unless it requires a tag.
     DMs bypass mention. Strip explicit tag tokens only. Keep room id intact. Existing `m.thread` root wins over
     any automatic thread. Choose own event id for synthetic root per MatrixRouting. Preserve the raw event id for replies.
  3. Add cancel-safe rich queue sized 256 alongside legacy `enqueue_inbound`. Implement `send_to` and `limits`.
     Add MatrixClient::send_thread_message. Reuse `chunk_text`, `text_to_formatted_html` and validated ids.
     For each chunk use `"m.relates_to":{"rel_type":"m.thread","event_id":"$root","is_falling_back":true,
     "m.in_reply_to":{"event_id":"$anchor"}}`, with first explicit reply when present and otherwise thread root.
     Keep ordinary reply behavior for unthreaded messages. Suppress all unintended outbound mention notices in rich sends.
- **Tests first** routing tests `reply_quote_alone_does_not_address_matrix_bot` quotes @bot:x without new mention and
  expects false. `thread_root_and_reply_anchor_are_distinct` feeds root $r:x and message $m:x and checks both in
  the local send JSON. Current Matrix adapter flattens both and keeps only body.
- **Accept** `cargo test -p hermes-matrix --features live` passes new and legacy tests.
- **If** no local server is necessary for format tests, extract the content serializer used by LiveMatrixClient.

### M2. Own Matrix sync and plaintext room state — M **STRONG**

- **Files** existing `hermes-matrix/src/{adapter,client,live}.rs`, new `hermes-matrix/src/live/sync.rs` (child module).
- **Read first** Rust `LiveMatrixClient::connect`, `is_permanent_auth`, `percent_encode_path_segment`,
  `MatrixAdapter::shutdown`. Python `MatrixAdapter._sync_loop`, `_absorb_sync` and
  `plugins/platforms/matrix/adapter_sync.py::_is_permanent_matrix_auth_error`.
- **Do**
  1. Implement sync-only `LiveMatrixClient::configured` constructor with no network. Startup verifies whoami against
     expected MXID with a no-redirect client, then runs one cancelable sync loop. Use an injected origin for loopback tests.
     Preserve `connect` for standalone send callers. Reject raw request URLs in errors. Put the loop and status behind
     defaulted MatrixClient lifecycle methods. Only LiveMatrixClient implements them. Transport Arc and queue are shared.
  2. Get a full-state first sync, normal then 30 s poll with 45 s hard cap and bounded body (8 MiB). Use serde_json.
     Process joined state and timeline state before routing messages. Track joined-member summary counts with
     prior known values as fallback, and room state encryption. Remove left rooms. Explicit encrypted state or any
     m.room.encrypted marks a room blocked for both send and receive. Do not dispatch invites, raw encrypted events,
     or messages from rooms with unresolved encryption. A clear first complete state gives known plaintext.
  3. Send/media/choices in rich mode require joined plaintext state. If unknown after restart, defer until initial
     sync proves room state. Never send warning text into an encrypted room. Expose the fixed local diagnostic
     `Matrix encrypted room unsupported`. Fail permanently on HTTP 401/403 or the error codes M_UNKNOWN_TOKEN,
     M_MISSING_TOKEN or M_FORBIDDEN. For 429 honor retry_after_ms up to 60 s. Retry other transient errors after 5 s.
     Keep the current cursor on errors.
     Startup with no checkpoint seeds current state and ignores events older than start minus 5 seconds.
- **Tests first** in sync tests `encrypted_room_refuses_intake_and_output` feeds encryption state then a plaintext event.
  Expect no accepted Event or outgoing POST/PUT and a fixed diagnostic. `matrix_sync_503_preserves_cursor` asserts
  the same since across a 503 HTML response. Existing live client sends only and does not track room state.
- **Accept** `cargo test -p hermes-matrix --features live live::sync::tests` passes.
- **If** HTTP homeservers can work for legacy standalone tests, allow only HTTPS for actual setup.

### M5. Checkpoint and recover Matrix sync — M **STRONG**

- **Files** existing `hermes-matrix/src/{adapter,live,live/sync}.rs`, new `hermes-matrix/src/live/catch_up.rs`.
- **Read first** Rust M2 loop, `validate_state_path`, and `MatrixAdapter::next_event`. Python
  `plugins/platforms/matrix/adapter_catch_up.py::{load_since,resolve_catch_up_window,select_catch_up_ids}`.
- **Do**
  1. Load checkpoint confined with `validate_state_path`, current user and version. Parse saved_at and opaque since with
     maximum 8 KiB. An absent, expired, invalid or wrong-user checkpoint starts clean. Use catch_up_window_seconds default
     0, clamp 0–86,400 s. With 0, skip old events on process startup. Still resume from last settled cursor on a live
     reconnect.
  2. After restart with a valid checkpoint, select old eligible events with time in
     `[max(start-window,saved_at-5),start-5)`. Exclude rooms joined since save. Take newest 20 per room, newest 100 total,
     dispatch in timeline order per room through M1 routing. Limited timelines expose a local gap diagnostic. Reject auth
     errors permanently. On structured M_UNKNOWN_POS or M_INVALID_PARAM on the initial resume, try one full-state sync
     without since and retain the old checkpoint until the first replacement batch is settled.
  3. Save next_batch only after settlement for every admitted event in the batch. Policy drops count as settled.
     If offer fails or one result is false, retry old cursor. Drive settlement without holding a lock across awaits.
     Move checkpoint I/O off the event loop. Keep the previous token if persistence fails. Core dedup makes replay safe.
- **Tests first** in catch_up tests `sync_checkpoint_waits_for_every_event` uses true/false then true/true settlement and
  expects the old then new file token. `offline_replay_caps_and_excludes_new_join` supplies 21 per room and asserts caps
  and filtering. No checkpoint currently exists in the Matrix adapter.
- **Accept** `cargo test -p hermes-matrix --features live live::catch_up::tests` passes.
- **If** a limited timeline implies a gap, report it. Do not synthesize messages from unrelated room history.

### M3. Deliver Matrix commands and reaction buttons — M **STRONG**

- **Files** existing `hermes-matrix/src/{adapter,client,live}.rs`, existing `hermes-matrix/src/live/sync.rs`.
- **Read first** Rust `PlatformAdapter for MatrixAdapter`, `send_room_message`, M2 room state and sync dispatch.
  Python `MatrixAdapter._resolve_message_context`, `_send_reaction_prompt`, `_on_reaction`,
  `_claim_reaction_prompt`, `_handle_approval_reaction` and `_redact_bot_approval_reactions`.
- **Do**
  1. Plain `/help`, `/new`, `/model`, `/stop` and other registered slash text goes to Plan 01's command parser.
     Preserve existing thread and sender. Permission stays in core. Do not implement a separate Matrix slash server.
  2. Add default-unsupported `MatrixClient::send_reaction(&self, room: &str, target: &str, key: &str)` returning
     `Result<String, MatrixClientError>`, and `redact_reaction(&self, room: &str, event: &str)` returning
     `Result<(), MatrixClientError>`. Real client PUTs `rooms/{room}/send/m.reaction/{txn}` with
     `{"m.relates_to":{"rel_type":"m.annotation","event_id":"$prompt","key":"1️⃣"}}`. Redact only the bot's seeded
     reactions using PUT `rooms/{room}/redact/{event}/{txn}` with `{}`.
  3. `send_choices` posts the labels prefixed with 1️⃣ through 5️⃣ and adds matching reactions. Keep a bounded map of
     (room, receipt, emoji) to opaque action, seeded event id, expiry and Route. Use upstream ✅/🌀/♾️/❌ for the
     once/session/always/deny approval choices when the core provides those labels. Expire at the core prompt deadline
     or 10 minutes, whichever comes first. `MATRIX_REACTIONS=false` disables rich choices and falls back to text.
     Map only trusted non-self `m.reaction` with `m.annotation` and an exact known prompt in the same room.
     `Event.callback` stores (reaction event id, action), message id is prompt receipt, actor is the reactor.
     Unauthorized or unknown keys never resolve or redact the prompt. On accepted decision retire the bot reaction ids.
- **Tests first** in sync tests `reaction_requires_known_prompt_room_and_key` tries wrong room and emoji before
  the matching event. Only the match yields a callback. In adapter tests `matrix_text_slash_keeps_existing_thread`
  checks /help and its root. Existing sync recognizes no reactions and text delivery lacks native replies.
- **Accept** `cargo test -p hermes-matrix --features live reaction_requires_known_prompt_room_and_key` passes and
  `cargo test -p hermes-matrix --features live matrix_text_slash_keeps_existing_thread` passes.
- **If** a seed reaction fails after posting the text prompt, keep text as the fallback and expire the incomplete native map.

### M4. Support Matrix inbound and outbound files — M **STRONG**

- **Files** existing `hermes-matrix/src/{adapter,client,live}.rs`, existing
  `hermes-matrix/src/adapter/routing.rs`.
- **Read first** Rust `MatrixAdapter::send`, `LiveMatrixClient::send_room_message`, `valid_server_name`,
  `percent_encode_path_segment`. Python `MatrixAdapter._classify_inbound_media`, `_upload_and_send`, and
  `plugins/platforms/matrix/media_download.py::{download_mxc_capped,read_body_capped}`.
- **Do**
  1. Normalize m.image, m.audio, m.video, m.file. Map m.audio with `org.matrix.msc3245.voice` to Voice. Reject a
     content.file object because it is encrypted attachment metadata. Persist only the validated `mxc://server/media`
     as id. Use info.size/mimetype and filename/body basename. For mxc, validate server using `valid_server_name`,
     require one nonempty media id segment with ASCII alphanumeric, underscore or hyphen. Reject any query or fragment.
  2. Add default unsupported methods to MatrixClient:
     `async fn download_mxc(&self, id: &str, max: usize) -> Result<Download, MatrixClientError>` and
     `async fn send_room_media(&self, route: &Route, msg: &MediaMessage, voice: bool)`
     `-> Result<String, MatrixClientError>`. GET `/_matrix/client/v1/media/download/{server}/{media}` at the
     configured homeserver. Use bearer auth only at that origin, no redirects, and enforce min(caller max, 100 MiB or
     MATRIX_MAX_MEDIA_BYTES) on both declared and streamed size. Never connect to the mxc's media hostname directly.
  3. For outbound bytes or local file use a bounded read before POST `/_matrix/media/v3/upload?filename=<encoded>`.
     Refuse external URL sources because the file host is untrusted. Parse `{"content_uri":"mxc://hs/id"}` and send
     `{"msgtype":"m.file","body":"caption or filename","url":"mxc://hs/id","info":{"mimetype":"…","size":1}}`
     using image/audio/video equivalents when known. Include thread relations from M1. Check known plaintext before
     upload and again before send. Never set native voice metadata without a validated voice format. Send it as m.audio.
- **Tests first** live tests `matrix_media_uses_homeserver_and_bounds_bytes` uses a different mxc host and checks only
  the configured local fixture is contacted. Expect cap failure after a short streamed overflow. Routing test
  `encrypted_matrix_attachment_never_enters_queue` drops content.file. Neither path exists before this change.
- **Accept** `cargo test -p hermes-matrix --features live matrix_media_` and
  `cargo test -p hermes-matrix --features live encrypted_matrix_attachment_never_enters_queue` pass.
- **If** authenticated media endpoint is unsupported, report it. Setup requires Matrix v1.11 media support.

### G0. Resolve typed profile configuration — M

- **Files** existing `hermes-daemon/src/platforms.rs` from Plan 01, new `hermes-daemon/src/platforms/options.rs`,
  existing `hermes-agent/src/turn_factory.rs`.
- **Read first** Rust Plan 01 `Boot` and `isolated_secrets`, `ProcessEnvSnapshot::capture`, `PlatformAdmission`,
  `parse_allowlist`. Python `gateway/platform_env.py::enable_from_env` and each platform's gateway_env.py ENV_OVERRIDES.
- **Do**
  1. Add an internal `Options<'a>` in options.rs with `fn new(boot: &'a Boot<'a>, name: &'static str) -> Self`,
     `fn enabled(&self) -> Result<Option<bool>, &'static str>`, and `fn text(&self, key: &str, env: &str)`
     `-> Result<Option<String>, &'static str>`. Add `flag` (same args plus default bool) and `list`
     (same args, returns Vec<String>), `number` (same args plus default u64). Implement the typed precedence in
     Interfaces. Use `ProfileSecrets::get` for env. Trim and dedup lists. False accepts false/0/no/off and true accepts
     true/1/yes/on. Unknown typed values produce `invalid platform setting`. Unset lists are empty.
  2. Add `fn admission(&self) -> Result<PlatformAdmission, &'static str>` from allowed_users and allow_all_users.
     Keep provider channel filters separate from allow_chats grants. Default bots denied. Reject non-none allow_bots
     with `bot senders are unsupported` until Plan 01 has a vetted bot identity path. Numeric account/user ids and
     explicit pairing are the Discord admission path. Reject allowed_roles or user names rather than silently granting.
  3. Capture existing global Plan 01 env plus every DISCORD_, SLACK_, MATRIX_ option name in this plan used by factories
     and setup. Define explicit key slices chained in ProcessEnvSnapshot::capture. Leave `from_vars` and named-profile
     isolation behavior intact. Preserve custom file-based credentials. Never copy server defaults into named profiles.
- **Tests first** in options tests `platform_options_precedence_and_false` sets extra false, alias true, env true, expects
  false. `channel_allowlist_does_not_grant_actor` shows a listed channel admits no user by itself. Existing gateway has
  no Options helper and no self-contained configuration for these adapters.
- **Accept** `cargo test -p hermes-daemon platform_options` and `cargo test -p hermes-daemon channel_allowlist` pass.
- **If** Plan 01 provides equivalent typed readers for Telegram, reuse here without changing its precedence.

### G1. Register Discord factory — M

- **Files** existing `hermes-daemon/Cargo.toml`, `hermes-daemon/src/platforms.rs`, new
  `hermes-daemon/src/platforms/discord.rs`, existing `Cargo.lock` (path edge only).
- **Read first** Rust Plan 01 `telegram::build`, `Factory` and `FACTORIES`, `DiscordAdapter::with_reqwest_token`,
  `parse_snowflake`. Python `plugins/platforms/discord/gateway_env.py::ENV_OVERRIDES` and
  `plugins/platforms/discord/onboarding.py::interactive_setup`.
- **Do**
  1. Depend on hermes-discord path with feature live-gateway. Add `mod discord;` and `("discord", discord::build)`.
     Factory signature is `pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str>`. Short-circuit
     disabled first. With a token require numeric account id. Errors `Discord bot token required`,
     `Discord bot user id required`, or `invalid Discord channel id` must contain no value.
  2. Use `DiscordConfig { bot_user_id: Some(account.clone()), ..Default::default() }`, with_routing, with_gateway
     and with_attachment_cap. Fill defaults from Interfaces. Parse channel allows as IDs or `#name`
     only when D2 resolves the name from authenticated channel state. Reject names otherwise. Numeric roles remain
     unsupported for admission (G0). The Gateway binds one instance with no webhook. Set home from
     DISCORD_HOME_CHANNEL and optional thread, with YAML home fallback. Validate both snowflakes separately.
  3. Use Plan 01's `hermes-daemon/src/commands.rs::CATALOG`.
     Register supported names with descriptions and optional args. Pass group_users empty, the parsed admission,
     shared mention policy, dm behavior Pair/Ignore/Decline (default Pair), and reply mode First/All/Off (default First).
- **Tests first** in discord factory tests `discord_factory_tristate` covers absent, disabled with invalid token, missing
  id and configured. Verify no start or network. `discord_factory_home_uses_thread` asserts separate parent and thread.
  No such factory currently exists.
- **Accept** `cargo test -p hermes-daemon discord_factory_` passes both tests.
- **If** legacy env provides a token only, print the fixed missing-id error and point to setup. Never derive IDs from token
  bytes.

### G3. Register Slack factory — M

- **Files** existing `hermes-daemon/Cargo.toml`, `hermes-daemon/src/platforms.rs`, new
  `hermes-daemon/src/platforms/slack.rs`, existing `Cargo.lock` (path edge only).
- **Read first** Rust `discord::build`, `SlackConfig::from_vars`, `HttpTransport::new`, S3 `events_router`.
  Python `SlackAdapter.connect`, `interactive_setup`, `plugins/platforms/slack/gateway_env.py::_home`.
- **Do**
  1. Add hermes-slack path and factory exact signature as G1. Use `SlackConfig::from_vars` for socket mode, and construct
     the same SlackConfig with empty app_token in events mode. Check prefixes and require the team id for both. Fixed
     errors `Slack bot token required`, `Slack app token required`, `Slack signing secret required`,
     `Slack team id required`.
     Require exactly one mode with `SLACK_MODE=socket|events`. Reject invalid modes without fallback.
  2. Construct a single `SlackAdapter` using `HttpTransport` and S1 configuration, with commands projected from Plan 01's
     `commands::CATALOG` plus legacy /hermes. Wrap in Arc. Only events mode receives the state-bound router built from a
     clone of the
     same adapter, with literal `/webhooks/slack/<profile>` after validating slug segments. Start via Plan 01.
  3. Fill group_users, dm and reply the same way as G1. Home precedence follows Interfaces. Add SLACK_HOME_CHANNEL_NAME and
     SLACK_HOME_CHANNEL_THREAD_ID, no stale
     thread inherited when env channel differs. Validate home ids (C/G/D prefix) and timestamps in respective fields.
     Set home Route.scope to team. A bot's user id never substitutes for a channel id in this factory.
- **Tests first** in slack factory tests `slack_factory_modes_are_exclusive` asserts missing signing secret is an error in
  events mode and missing app token is an error in socket mode. `slack_factory_scope_is_team` asserts team scope and
  only the events binding mounts a route. No daemon consumer currently supports either.
- **Accept** `cargo test -p hermes-daemon slack_factory_` passes both tests with fake credentials.
- **If** multiple teams need Slack delivery, configure one profile per installation, preserving workspace isolation.

### G2. Register Matrix factory — M

- **Files** existing `hermes-daemon/Cargo.toml`, `hermes-daemon/src/platforms.rs`, new
  `hermes-daemon/src/platforms/matrix.rs`, existing `Cargo.lock` (path edge only).
- **Read first** Rust `slack::build`, `MatrixConfig::new`, `validate_homeserver_url`, `UserId::parse_user_id`,
  M2 `LiveMatrixClient::configured`. Python `plugins/platforms/matrix/gateway_env.py::ENV_OVERRIDES` and
  `MatrixAdapter._parse_require_mention`, `interactive_setup`.
- **Do**
  1. Add hermes-matrix path with `features=["live"]`. Use the G1 factory signature. Resolve `extra.homeserver`,
     MATRIX_HOMESERVER_URL, MATRIX_HOMESERVER, in that order, and extra.user_id or MATRIX_USER_ID. Use the access token
     only from ProfileSecrets. Require HTTPS with no userinfo/query/fragment, and validate the exact MXID.
  2. Reject `e2ee_mode=optional|required`, `MATRIX_E2EE_MODE=optional|required`, or legacy MATRIX_ENCRYPTION=true
     with `Matrix encryption is unavailable in this build`. Default off. Refuse password-only configs with
     `Matrix access token required`. The operator may obtain and rotate it outside Hermes. Matrix defers user identity
     verification to `start` because factory is synchronous. Return no webhook.
  3. Set MatrixConfig, MatrixRouting and MatrixLive from M1/M2/M5 settings. Set Matrix home from MATRIX_HOME_ROOM
     or shared YAML home. Validate room and optional EventId separately. An encrypted or unknown home fails closed
     when used. Set the profile-owned checkpoint path. Allow opt-in group rooms via MATRIX_ALLOW_GROUP_ROOMS.
- **Tests first** in matrix factory tests `matrix_factory_rejects_mixed_encryption_setting` asserts fixed error even if the
  token is valid. `matrix_factory_home_preserves_opaque_colon_ids` keeps !r:hs and $t:hs separate. No factory exists.
- **Accept** `cargo test -p hermes-daemon matrix_factory_` passes both without accessing Matrix.
- **If** the legacy Python fallback contains a password or enabled Matrix encryption, preserve it and report what to
  configure.

### G4. Wire provider health to status — S

- **Files** existing `hermes-daemon/src/{supervisor,state}.rs`.
- **Read first** Rust `Supervisor::run`, `RuntimeState::{set_platform_state,status_payload}`, `platform_counts`.
  Python `GatewaySecondaryReconnectMixin._secondary_reconnect_attempt` and `MatrixAdapter._sync_loop`.
- **Do**
  1. On each tick and shutdown use the catalog's profile-qualified key and `adapter.live_state()` when provided.
     Map Starting/Running/Reconnecting/Failed/Closed to `starting,running,reconnecting,failed,closed`.
     Legacy adapters with None retain old reporting. Do not overwrite Failed with Closed on permanent intake exit.
  2. `configured` counts enabled adapters, including reconnecting and failed. `connected` counts running adapters.
     Let current `platform_counts` compute the rollup. Keep GET /api/status on both listeners and
     GET /health/detailed on gateway. Expected JSON subset for a running default profile is below:
     `{"platforms":{"discord":"running","slack":"running","matrix":"running"}}`
     Keep raw diagnostics, auth tokens, account ids, URLs, room ids and signing data out of status.
- **Tests first** in supervisor tests `provider_health_tracks_reconnect_even_without_events` starts a fake adapter,
  drives Running → Reconnecting → Failed and expects connected 1 → 0 → 0. Current supervisor marks running at boot.
- **Accept** `cargo test -p hermes-daemon provider_health_tracks_reconnect_even_without_events` passes one test.
- **If** Plan 01 already projects live state in the supervisor, extend its test to the five new values and preserve its keys.

### C1. Add setup and operator checks — M

- **Files** existing `hermes-cli/src/main.rs` (Plan 01 `GatewayCommand::Setup`, `run_gateway_cmd`),
  new `docs/guides/discord-slack-matrix.md`.
- **Read first** Rust `gateway_refusal_reason`, `run_gateway_cmd` and Plan 01 masked setup and persistence helper.
  Python Discord `onboarding.py::interactive_setup`, and Slack and Matrix `adapter.py::interactive_setup`.
- **Do**
  1. Extend Plan 01 setup with platform names Discord, Slack, Matrix. Use the same per-profile masked secret prompts.
     Write existing config files with that helper only after validation. Preserve unrelated entries and never clear an
     existing credential when input is empty. Use `hermes-agent [-p NAME] gateway setup PLATFORM`.
  2. Discord asks for bot token, bot id, numeric allowlist and optional home. Explain bot/app command permissions, message
     content intent, invite scope, and optional Server Members intent for tools. Slack asks team id, bot token, and chosen
     mode's credential. Use `--mode socket|events` for Slack (default socket). Print the exact HTTPS events URL
     path for Events API and the app-level connections:write scope for Socket Mode. Document message.channels,
     message.groups, message.im, message.mpim and app_mention subscriptions, native slash commands and interactivity.
     List chat:write, files:read, files:write and conversation history scopes for enabled sources.
     Matrix asks HTTPS homeserver, MXID, access token and allowlist/home room. Document manual join of a plaintext room.
  3. Add a read-only `gateway setup PLATFORM --check` using factory validation and showing the same fixed diagnostics.
     Document gateway status and the JSON endpoints plus the supported profile defaults. Never include values in output.
- **Tests first** in CLI tests `gateway_setup_platforms_parse_and_mask` accepts matrix and slack mode flags/check,
  asserts no fake secret in output, and rejects unknown platform. Before change setup does not offer these choices.
- **Accept** `cargo test -p hermes-cli gateway_setup_platforms_parse_and_mask` passes.
- **If** the Plan 01 setup already assigns the platform argument or uses a selector, extend that parser and keep both
  existing
  accepted forms. The --check command validates local configuration only. G4 status verifies live credentials.

### T1. Add Discord tool schema and read dispatch — M **STRONG**

- **Files** existing `hermes-tools/Cargo.toml`, `hermes-tools/src/lib.rs`, new `hermes-tools/src/discord.rs`,
  existing `Cargo.lock` (path edge only).
- **Read first** Rust `HermesToolRegistry::register_with_handler_opts`, `handler_fn`, `web_search_spec`,
  `hermes_discord::parse_snowflake` and `request_paced`. Python `tools/discord_tool.py::_ACTION_MANIFEST`,
  `_CORE_ACTION_NAMES`, `_build_schema` and `_run_discord_action`.
- **Do**
  1. Add hermes-discord path without live feature. Use one row per read action in Interfaces, in order. Include
     required parameter names and description in each row. Generate JSON schema with action enum filtered by scope,
     tool and members_intent. Omit empty specs. Set ids to strings and archive/limit fields to the specified schema types.
     Before forming a path, repeat type, action, id and scope validation in the handler.
  2. Return `{"error":"Unknown action: X","available_actions":[...]}` for wrong tool/unknown action, and
     `{"error":"Missing required parameters for 'X': field1, field2"}` in manifest field order. Redact invalid id values.
     allow no id for discovery only. Explicit allowlist errors use
     `Action 'X' is disabled by config (discord.server_actions). Allowed: <none>` or the ordered enabled names.
  3. Make fixed GET calls via request_paced, with query encoded through T0's `transport::encode_query`. Enforce target guild
     /
     channel / role scope on every request. list_guilds filters returned ids. list_channels filters returned ids unless the
     operator explicitly allowed the whole guild in CLI scope. Gateway scope always filters to the active channel.
     Before returning channel data or dispatching a channel-targeted action in guild scope, GET the authenticated channel
     metadata, verify its guild, and deny on mismatch. Do not echo provider errors. Use Python's guidance for 403, without
     the raw body. T1 includes `fetch_messages`, `search_members` and the admin read actions with scoped JSON.
     Register visible specs atomically using existing `register_many_atomic` after upgrading `shared_tools_weak()`.
- **Tests first** in discord tests `discord_tools_schema_and_dispatch_share_policy` checks no member intent, an empty action
  list, and core calling list_roles. The fake sees no request for denied calls. `discord_invalid_id_never_reaches_rest`
  tries slash and Unicode digits. Existing registry cannot dispatch either Discord tool.
- **Accept** `cargo test -p hermes-tools discord::tests` passes.
- **If** a validated optional parameter is absent, omit its query key. Add no URL dependency.

### T5. Project Discord read results — M

- **Files** existing `hermes-tools/src/discord.rs`, new `hermes-tools/src/discord/results.rs` (child module).
- **Read first** Rust T1 manifest and handler. Python `tools/discord_tool.py::_listing`, `_member_summary`,
  `_message_summary`, `_list_guilds`, `_server_info`, `_list_channels`, `_channel_info`, `_list_roles`, `_list_pins`.
- **Do**
  1. Take provider JSON by action and return selected fields only. Listings return named array plus count. Guilds:
     id/name/icon/owner/permissions. Server: id/name/description/icon/owner_id/member_count/online_count/features/
     premium_tier/premium_subscription_count/verification_level. Map counts from approximate_member/presence_count.
     Channels: id/name/type/guild_id/topic/nsfw/position/parent_id/rate_limit_per_user/last_message_id for channel_info.
     For list_channels use `channel_groups` plus total_channels, Uncategorized first with category null. Preserve remaining
     category contexts for filtered channels. Sort categories and channels by position. Use Python _CHANNEL_TYPE_NAMES.
  2. Roles sort descending by position and hold id/name/color/position/mentionable/managed/member_count/hoist. Nonzero
     color is lowercase six-digit hex prefixed #. Member fields are user_id/username/display_name/nickname/bot/roles.
     full member_info also includes avatar/joined_at/premium_since. Keep defaults false, [] or null as upstream.
  3. Messages include id/content/author/timestamp/edited_timestamp/attachments/reactions/pinned. Use Python's
     author id/username/display_name/bot and reaction name/count. Attachments keep filename and size, replacing URL
     with null so signed CDN links cannot reach tool history. Pins content clips to 200 characters. Accept upstream
     array and Discord pin response objects with `items[].message`, producing `pinned_messages` plus count.
- **Tests first** in results tests `discord_channel_groups_keep_order` checks 2 positions, an orphan, and category metadata.
  `discord_read_projection_redacts_signed_attachment_url` checks structured author and null URL. T1 has raw-shaped data.
- **Accept** `cargo test -p hermes-tools discord::results::tests` passes.
- **If** invalid provider JSON arrives, return `Discord API returned an invalid result.` without echoing body.

### T2. Add Discord moderation and management actions — S

- **Files** existing `hermes-tools/src/{discord,discord/results}.rs`.
- **Read first** Rust T1 manifest, `create_thread_payload`, `parse_snowflake`. Python `tools/discord_tool.py::_mutation`,
  `_create_thread`, `_enrich_403`.
- **Do**
  1. Add mutations in the table with exact tool membership and targets. Use existing `create_thread_payload`. set
     type=11 for unanchored public threads, omit type on anchored creation. Reject disallowed role ids before any request.
     Treat 204 as success for bodyless actions. Never auto-retry an ambiguous write timeout.
  2. Return `{"success":true,"thread_id":"id","name":"title"}` for thread creation and
     `{"success":true,"message":"…"}` for bodyless actions. Copy Python punctuation:
     `Message {message_id} pinned.`, `Message {message_id} unpinned.`, `Message {message_id} deleted.`,
     `Role {role_id} added to user {user_id}.`, `Role {role_id} removed from user {user_id}.`.
  3. Add `discord_mutation_preview`: only the action and validated target IDs.
     Register both tools sequentially (parallel_safe=false) because mixed reads and writes share a single name.
     This task adds library support only. T3/T4 gate model access.
- **Tests first** discord tests `discord_mutation_paths_and_no_content` asserts each path/body/response with fake 204,
  and `discord_thread_requires_valid_archive_and_anchor` checks invalid values never POST. T1 contains only reads.
- **Accept** `cargo test -p hermes-tools discord_mutation_` and `cargo test -p hermes-tools discord_thread_` pass.
- **If** bot lacks MANAGE_MESSAGES or role hierarchy permission, reuse the action-specific 403 guidance from Python.

### T6. Add one-time approvals for Discord writes — S **STRONG**

- **Files** existing `hermes-agent/src/turn_factory.rs` and `hermes-daemon/src/messaging/approvals.rs`.
- **Read first** Rust Plan 01 `ChatGate`, `PromptGate::ask`, `Requests` and `Mailbox::grant`.
  Python `tools/discord_tool.py::_run_discord_action` is the upstream dispatch. Once-only approval is a Rust scope decision.
- **Do**
  1. Add `async fn ask_once(&self, call: &ToolCall, reason: &str) -> bool` to ChatGate with default false.
     PromptGate's implementation shares ask's actor/call binding and deadline, but skips stored grants.
  2. Remember once-only on the in-memory Request and show Once and Deny where the provider can label generic choices.
     For Plan 01 approval cards, reject Session/Always and leave the request pending until Once, Deny or expiry.
     Use the same gate for typed /approve, and never write grants for these requests.
- **Tests first** in approvals tests `discord_once_approval_refuses_persistent_grant` starts a once-only ask, sends
  an existing grant and an Always click, expects neither to resolve, then accepts an exact Once. Before this change
  there is no ask path that bypasses persistent grants and rejects Always.
- **Accept** `cargo test -p hermes-daemon discord_once_approval_refuses_persistent_grant` passes.
- **If** capability is unavailable, the default false makes the Discord write fail closed.

### T3. Gate Discord chat tools — M **STRONG**

- **Files** existing `hermes-agent/src/turn_factory.rs`, new `hermes-agent/src/turn_factory/discord_tools.rs`,
  existing `hermes-daemon/src/messaging/worker.rs`, existing `hermes-tools/src/discord.rs`.
- **Read first** Rust Plan 01 `ChatTurn`, `ChatGate`, `run_chat_turn` and `DenyPromptRegistry::dispatch`,
  `merged_profile_config_at`. Python `tools/discord_tool.py::_load_allowed_actions_config`,
  `_fetch_capabilities` and `tools/toolsets.py::_DEFAULT_OFF_TOOLSETS`.
- **Do**
  1. Add `pub struct DiscordOrigin { pub actor: String, pub guild: String, pub channel: String }` and optional
     `discord_origin: Option<DiscordOrigin>` to ChatTurn. Derive only from the post-admission Discord Event with
     guild scope and native channel (thread if present). Never derive it from a command argument or prompt. Use this
     turn's profile token and config. A missing guild/actor or disabled toolset hides tools. Require the configured channel
     and guild to match the authenticated event. Only configured admin users get discord_admin. Ordinary core turns may use
     channel reads and thread creation. Guild-wide search is exposed only for allowed admin users.
  2. Export a reusable profile config/capability helper via turn_factory.rs for T4. Discover intent via GET
     `applications/@me` using the same bot transport, 5 s timeout, before building specs.
     Scope it to this token. Flags bits 14/15 grant member actions, otherwise omit them. If content flags 18/19 are absent,
     preserve message metadata and append the upstream hint that content is limited to mentions and DMs. On probe failure
     omit member actions, a deliberate fail-closed difference from Python. Do not require this probe for gateway startup.
  3. Gate every mutation through ChatGate::ask_once with action and target. Allow once only, with exact call argument
     fingerprint. On rejection, expiry, shutdown or missing gate, return the standard blocked envelope before REST.
     Re-read the operator action and target policy immediately before dispatch and deny if narrowed. Keep gate in the
     registry
     dispatch actually used by chat. Deny both names in unattended dispatch even if a registry unexpectedly exposes them.
- **Tests first** turn factory tests `discord_tools_require_admitted_origin` compares Discord with two profiles,
  unrelated Slack and absent origin. `discord_mutation_denial_never_calls_tool` uses fake denial then allow on the
  same mutation and expects zero then one REST mutation. Current chat turns have no platform-specific tool authority.
- **Accept** `cargo test -p hermes-agent discord_tools_require_admitted_origin` and
  `cargo test -p hermes-agent discord_mutation_denial_never_calls_tool` each pass.
- **If** metadata claiming guild/channel conflicts with account data, hide tools. Keep ordinary messaging usable.

### T4. Expose Discord toolsets to the interactive CLI — M **STRONG**

- **Files** existing `hermes-cli/src/{legacy_tools,approval,main}.rs`, existing
  `hermes-agent/src/turn_factory/discord_tools.rs`.
- **Read first** Rust `TOOLSET_DEFS`, `resolve_toolset`, `GatedRegistry::dispatch`, `dispatch_browser`,
  `build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`. Python `tools/toolsets.py::TOOLSETS`
  and `_DEFAULT_OFF_TOOLSETS`. Use T3's config and capability loader.
- **Do**
  1. Add the two toolset entries and declarations using Python descriptions. Expose the T3 helper publicly from
     turn_factory.rs in T3 so the CLI can reuse it without importing a private module. Register only for the interactive
     operator CLI when explicitly
     configured, using profile-scoped allowlists. Keep toolset filters and default-off behavior. For list-tools show only
     registered schemas. Leave unattended callers free of Discord auth.
  2. Extend GatedRegistry to classify Discord mutations via `discord_mutation_preview`. Use the existing prompt channel
     and blocked envelope. Require explicit once approval for the concrete call, with no permanent grant and no silent
     allow when prompt channel is absent. Revalidate current policy after approval, before invoking the inner registry.
  3. Use the same loading/registration helper as T3. Tool target scope remains exact even for the local operator path.
     If there is no authorized scope, omit both tools. The CLI must not register via a raw background worker path.
- **Tests first** in legacy_tools tests `discord_toolsets_intersect_registered_actions` checks absent and registered names.
  In approval tests `discord_cli_mutation_refuses_without_prompt` confirms no inner dispatch. Neither name is currently
  gated.
- **Accept** `cargo test -p hermes-cli discord_` passes both and the original toolset checks.
- **If** a CLI entry point shares the same interactive GatedRegistry and configured scope, reuse the helper in that entry
  point.

## Out of scope

Discord voice calls, user/role-name admission, generated thread-title edits and Python-only plugin slash handlers.
Slack Enterprise Grid multi-install in one profile, custom vault and feedback interactions, and streaming ephemerals.
Matrix password login, automatic invite joins and end-to-end encryption. Join plaintext rooms as the bot account during
setup.
Core native buttons cover actionable approval prompts. Existing typed commands remain available for model and session
controls.

## Order and parallel work

One executor owns each task. The coordinator sends the header and this task's prerequisites, then checks its reported diff.
Start T0, B1, S1, M1 and G0 when their prerequisites are accepted. D1 and T1 can run after T0. Discord runs D2 → D5 → D7 → D3
→ D6 → D4 to serialize edits to adapter.rs. Slack follows S1 → S2 → S6 → S3 → S4 → S5.
Matrix follows M1 → M2 → M5 → M3 → M4. The tools chain is T0 → T1 → T5 → T2 → T3 → T4. T3 also waits for T6.
B2 and T3 share daemon messaging with Plan 01. Keep them sequential on that file. T6 also shares the turn factory with T3. G1
→ G3 → G2 share the manifest,
factory registry and lock. Only one dependency task edits Cargo.lock at a time, including S3 and T1. C1 and T4 both
touch CLI main.rs and run in that order. G4 is required before the real-account smoke check.
Record any harness absence in the task return. The coordinator advances an accepted dependency chain without a new prompt.

## Final check

Run the executor checks in the README on each touched crate. With a configured default profile, start
`hermes-agent gateway run` in a separate terminal with explicit PORT_GATEWAY and PORT_DASHBOARD loopback binds.
Run both Slack modes separately. Set these URLs to the selected local bases and run the smoke script.

```sh
set -eu
: "${GATEWAY_URL:?set to the local gateway base URL}"
: "${DASHBOARD_URL:?set to the local dashboard base URL}"
for path in "$GATEWAY_URL/api/status" "$GATEWAY_URL/health/detailed" "$DASHBOARD_URL/api/status"; do
  curl --fail --silent --show-error --max-time 5 "$path" |
    jq -er '.platforms | [.discord,.slack,.matrix] | select(all(. == "running")) | join(" ")'
done
code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 \
  -H 'Content-Type: application/json' -d '{"type":"url_verification","challenge":"unsigned"}' \
  "$GATEWAY_URL/webhooks/slack/default")
case "${SLACK_MODE:-socket}:$code" in
  socket:404|events:401) printf 'Slack ingress %s\n' "$code" ;;
  *) printf 'Unexpected Slack ingress status %s\n' "$code" >&2; exit 1 ;;
esac
```

Expected status output is three lines `running running running`, then `Slack ingress 404` for Socket Mode or
`Slack ingress 401` for Events API. Never forward the dashboard listener via the Slack reverse proxy.

- Discord test guild. From an allowlisted user, tag the bot with `Reply with DISCORD-OK` and attach a tiny image.
  Expect one answer in an auto-created thread. Repeat without a tag in that thread and expect a follow-up.
  Test /help, an allowed approval click and a second user's refused click. Restart with recovery enabled, then
  check an offline tagged message gets one answer. Disconnect the shard and observe reconnecting then running.
- Slack test workspace. In both modes tag the bot with `Reply with SLACK-OK`. Expect one answer in the root thread
  even if Slack delivers both message and app_mention. Add a thread reply and a small file. Check /hermes help is private,
  /hermes a plain question replies publicly, and one native choice resolves. Reconnect and check an unseen thread reply
  is usable as context. In Events API verify the signed challenge at the public HTTPS proxy using Slack's setup UI.
- Matrix test homeserver. Join a plaintext room and tag the bot with `Reply with MATRIX-OK`. Expect one reply
  in the original thread and a file reply there, with event ids preserved. Test /help and a reaction approval.
  Stop and restart with catch-up enabled. Verify one offline reply and no historical replay on a second restart.
  In an encrypted room, verify the fixed local refusal, no agent turn and no plaintext delivery.
- Discord tool account. Enable core and admin toolsets with one allowed test guild/channel and a harmless test role.
  Verify fetch_messages, then create a thread with explicit approval. Decline deletion and verify the message remains.
  Test a permitted pin and unpin in the disposable channel. Verify calls targeting a second guild or role are denied.
- Fixtures cover packet parsing, dedup, refusal and status. The guild, workspace, homeserver, public TLS proxy,
  intent and permissions checks, and model-backed replies require real test accounts and a configured model.
