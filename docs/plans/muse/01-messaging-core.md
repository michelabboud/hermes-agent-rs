# Messaging core and Telegram

Dev mode: not set by the owner yet; written to the strictest level (sensitive). Run tasks back to back. Give each executor the entire header through Interfaces and its own task.

**Goal** An admitted Telegram user can ask a question, see edits, reply in the same topic after restart,
approve a tool, stop a turn and get a scheduled message. Check both status surfaces and the transcript.

**State today** In crates/hermes-daemon/src/serve.rs, serve_daemon_with selects LoggingHandler and
register_wave113_platforms. Supervisor::run polls boxed adapters and spawns unordered handle calls.
CronTicker::with_delivery_registry exists but boot never calls it. hermes-gateway has Router::dispatch,
admit, AdapterRegistry and send_ledgered. InboundMessage has no thread or attachments.
hermes-telegram has TelegramAdapter::start_polling and handle_webhook_update. No consuming Cargo.toml names it.
hermes-agent/src/turn_factory.rs has run_unattended_turn_inner and DenyPromptRegistry. Keep unattended callers safe.

**Upstream reference** Paths below Python mean $HOME/projects/hermes-agent.
Use gateway/run_inbound.py _handle_message, authz_mixin.py _is_user_authorized, session.py build_session_key,
pairing.py generate_code and approve_code, platforms/base.py _handle_message_while_active,
run_turn.py _handle_message_with_agent and _run_agent_stream_confirmed_final_delivery,
slash_commands.py GatewaySlashCommandsMixin and slash_commands_model.py _handle_model_command.
Use plugins/platforms/telegram/{gateway_env,adapter}.py for Telegram settings and wire behavior.

**Threat sketch**
Strangers send updates, commands, forged callbacks and files. Protect tools, model spend and private transcripts.
Bind each account to a profile. Check the webhook secret, sender and target before sessions or media fetches.
Match approvals to the original actor, session and live generation. A timeout denies.
Limit queues, body sizes and file reads. Never log message bodies, codes, credentials, provider URLs or raw failures.
Persist claims before effects. Bind SQL parameters. Keep tokens and provider settings out of status and chat.
An operator controls local configuration and pairing. Chat text and model output cannot choose another profile.

**Decisions**
- Extend the existing gateway trait with defaults. Changing InboundMessage literals would break unrelated adapters.
- Keep factory composition in hermes-daemon. A gateway dependency on any adapter creates a cycle.
- Use one live adapter instance for receive, replies and cron. A second poller would race the first.
- Use a durable route pointer per profile. Hashing a chat forever prevents /new. Keep old history.
- Admit in receive order before scheduling work. A mutex inside an already spawned future cannot recover arrival order.
- Keep output claims separate from inbound dedup. An ambiguous remote send cannot promise exactly once.
- Use the shared Rust runner. A subprocess per message loses live controls and approval identity.
- Keep privileged host actions restricted to an explicit operator. Python allows broader access without an admin
  list. Pairing proves chat access alone. It must never confer authority to change the host or redirect cron.
- Preserve the existing Telegram text fallback for approvals. Add inline choices using the same resolver.

## Interfaces

The following are new unless named as existing. Paths G, D, A, T, C and S mean
crates/hermes-{gateway,daemon,agent,telegram,cli,store}/src respectively, in that order.
All file lists below use these exact prefixes. Use pub fields for the following data records.
Use async_trait on async traits and implementations. Derive Clone for wire records.

### Platform contract for plans 02 and 03

G/messaging.rs, exported as hermes_gateway::messaging. Keep G/adapter.rs existing methods.

```rust
pub enum Kind { Dm, Group, Channel, Thread }
pub enum FileKind { Image, Voice, Audio, Video, Document }
pub struct RemoteFile {
    pub id: String, pub kind: FileKind, pub name: Option<String>, pub mime: Option<String>, pub size: Option<u64>,
}
pub struct Route {
    pub chat: String, pub kind: Kind, pub thread: Option<String>, pub scope: Option<String>,
}
pub struct Event {
    pub msg: InboundMessage, pub route: Route, pub event_id: String, pub files: Vec<RemoteFile>,
    pub addressed: bool, pub callback: Option<(String, String)>, pub bot: bool,
}
pub struct Limits { pub text: usize, pub caption: usize, pub utf16: bool, pub max_parts: Option<usize> }
pub struct Download { pub bytes: Vec<u8>, pub mime: String }
impl Event { pub fn legacy(msg: InboundMessage) -> Self; }
// Add to PlatformAdapter. All have defaults.
async fn next_event(&self) -> Option<Event>;
fn limits(&self) -> Limits;
async fn send_to(&self, route: &Route, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError>;
async fn media_to(&self, route: &Route, msg: &MediaMessage, voice: bool) -> Result<ReceiptId, AdapterError>;
async fn document_to(&self, route: &Route, msg: &MediaMessage) -> Result<ReceiptId, AdapterError>;
async fn typing_in(&self, route: &Route) -> Result<(), AdapterError>;
async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError>;
async fn answer_callback(&self, id: &str, text: &str) -> Result<(), AdapterError>;
async fn approval_to(&self,r:&Route,m:&OutboundMessage,id:&str) -> Result<ReceiptId,AdapterError>;
fn parse_target(&self,target:&str) -> Result<Route,AdapterError>;
async fn start(&self) -> Result<(), AdapterError>;
async fn quiesce(&self) -> Result<(), AdapterError>;
```

Callback is (query id, opaque action). Source identity comes from the authenticated adapter, never the payload's platform.
Require msg.chat_id == route.chat. event_id is stable across retries and unique within account and chat.
Use native message id for reply_to. None from next_event means closed. Empty means wait. Poll must be cancel safe.
scope carries Slack workspace. Preserve opaque ids, including Matrix colons. Route carries the real outbound topic.
Adapters supply addressed after native mention, reply and group policy. Core always checks authorization.
G/registry.rs AdapterRegistry keeps register(Box<dyn PlatformAdapter>) and get. Add these methods.

```rust
pub fn register_shared(&mut self, a: Arc<dyn PlatformAdapter>) -> Result<(), RegistryError>;
pub fn shared(&self, platform: &str) -> Option<Arc<dyn PlatformAdapter>>;
```

D/platforms.rs is the only registration point. D/platforms/telegram.rs supplies the first new factory.

```rust
pub struct Boot<'a> {
    pub profile: &'a crate::cron_ticker::ProfileInfo, pub config: &'a serde_json::Value,
    pub secrets: &'a hermes_agent::turn_factory::ProfileSecrets,
}
pub struct Binding {
    pub adapter: Arc<dyn PlatformAdapter>, pub account: String, pub webhook: Option<axum::Router>,
    pub admission: PlatformAdmission, pub home: Option<Route>, pub require_mention: bool,
    pub group_users: std::collections::HashSet<String>, pub dm: DmRule, pub reply: ReplyMode,
}
pub enum DmRule { Pair, Ignore, Decline }
pub enum ReplyMode { First, All, Off }
pub type Factory = for<'a> fn(&Boot<'a>) -> Result<Option<Binding>, &'static str>;
pub const FACTORIES: &[(&str, Factory)] = &[("telegram", telegram::build)];
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str>; // in telegram
```

Add one module declaration and tuple per new platform plus its path dependency. No switch in the handler or cron.
None means disabled. Err is a fixed diagnostic. Account ids are nonsecret and unique per platform across profiles.
Use one registry per profile. Register once, freeze in Arc, then call start once after listeners bind.
A factory may return a fully authenticated, state-bound Router at /webhooks/{platform}/{profile} using literal validated
segments. Share the adapter's bounded inbox with polling. No second listener. No dashboard route.

### Runner, admission and durability

```rust
// A/turn_factory.rs. Same result as the existing unattended wrapper.
pub struct ChatTurn<'a> {
    pub home: &'a Path, pub profile: &'a str, pub python_root: Option<&'a Path>, pub secrets: &'a ProfileSecrets,
    pub skills: &'a [PathBuf], pub session: &'a str, pub source: &'a str, pub prompt: &'a str,
    pub images: &'a [PathBuf], pub model: Option<&'a str>, pub cancel: crate::CancellationToken,
    pub store: Option<Arc<hermes_store::StoreHolder>>, pub preferences: &'a serde_json::Value,
    pub steer: Arc<crate::SteerInbox>, pub observer: Arc<dyn crate::TurnObserver>, pub gate: Arc<dyn ChatGate>,
}
pub trait ChatGate: Send + Sync {
    async fn ask(&self, call: &hermes_contracts::ToolCall, reason: &str) -> bool;
    fn denial_reason(&self) -> Option<String> { None }
}
pub async fn run_chat_turn(turn: ChatTurn<'_>) -> Result<UnattendedTurnOutcome, String>;
// D/supervisor.rs. Add to InboundHandler alongside handle. Default wraps handle(event.msg).
pub type Work = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>>;
async fn accept(self: Arc<Self>, event: Event) -> Result<Option<Work>, &'static str>;
// D/messaging.rs. One ChatHandler per profile. accept reserves in arrival order. Only Work runs concurrently.
// G/adapter.rs. Default does nothing. Acknowledgment follows durable acceptance, before Work.
async fn settled(&self, event_id: &str, accepted: bool);
// G/messaging.rs. Include profile in chat_key and account in the outer storage and live map keys.
pub fn chat_key(profile: &str, event: &Event, group_per_user: bool, thread_per_user: bool) -> String;
pub fn chunks(text: &str, limits: &Limits) -> Vec<String>;
// S/messaging.rs. One short connection per transaction in spawn_blocking. Errors use existing StoreResult.
pub struct Mailbox { /* verified profile's messaging.db path */ }
pub enum Claim { New(i64), Duplicate, Full }
impl Mailbox {
    pub fn open(home: &Path) -> StoreResult<Self>;
    pub fn enqueue(&self, key: &str, id: &str, body: &[u8], now: i64) -> StoreResult<Claim>;
    pub fn take(&self, key: &str) -> StoreResult<Option<(i64, Vec<u8>)>>;
    pub fn finish(&self, seq: i64, state: &str) -> StoreResult<()>;
    pub fn route(&self, key: &str, reset: bool) -> StoreResult<SessionId>;
    pub fn reserve(&self, id: &str, now: i64) -> StoreResult<bool>;
    pub fn settle(&self, id: &str, state: &str, receipt: Option<&str>) -> StoreResult<()>;
    pub fn mark_steering(&self,seq:i64) -> StoreResult<()>;
    pub fn defer(&self,seq:i64) -> StoreResult<()>;
    pub fn cancel_waiting(&self,k:&str,through:i64) -> StoreResult<usize>;
    pub fn claim_control(&self,k:&str,id:&str,now:i64) -> StoreResult<bool>;
}
```

Use a profile-local sidecar so messaging and cron claims never contend for a long state.db writer lock.
Keep the dashboard's platforms/pairing JSON files. One lock covers dashboard, daemon and CLI writers.
Use the existing hermes-store SQLite dependency. No change to state.db or cron.db. Use integer UTC seconds.
Use JSON arrays for composite keys. K = [platform,account,chat_key,kind,thread,scope]. Absent fields are null.
I = [platform,account,chat,event_id]. Keep the account bound to one trusted profile and the platform id literal.
O = [I,phase,index] or ["cron",platform,account,attempt_id,index]. Serialize with serde_json, never join opaque ids.
Use typed parameters. Create missing tables once in a transaction. Each write starts BEGIN IMMEDIATE.

```sql
CREATE TABLE routes(k TEXT PRIMARY KEY,sid TEXT NOT NULL,model TEXT,settings TEXT NOT NULL DEFAULT '{}');
CREATE TABLE history(k TEXT,sid TEXT,PRIMARY KEY(k,sid));
CREATE TABLE inbox(seq INTEGER PRIMARY KEY,id TEXT UNIQUE NOT NULL,k TEXT NOT NULL,body BLOB,state TEXT NOT NULL,ts INTEGER);
CREATE INDEX waiting ON inbox(k,state,seq);
CREATE TABLE sends(id TEXT PRIMARY KEY,state TEXT NOT NULL,receipt TEXT,ts INTEGER NOT NULL);
CREATE TABLE homes(p TEXT PRIMARY KEY,route TEXT NOT NULL);
CREATE TABLE grants(k TEXT,u TEXT,fingerprint TEXT,scope TEXT,PRIMARY KEY(k,u,fingerprint,scope));
```

Introduce each method in its owning task. Keep the schema together in 03. Add approval_to and document_to in 18a,
parse_target in 30 and settled in 01. Other platforms get a text prompt by default and an opaque chat id.
Include the store and preferences fields from 14 onward. Use None and JSON null until a caller supplies them.
Use one immutable serde envelope for waiting bodies. Never put approval codes, callback actions or tokens in it.

```rust
// D/messaging/busy.rs
pub struct Queued {
    pub event: Event, pub model: Option<String>, pub parent: Option<String>, pub fork: bool,
}
pub enum Mode { Queue, Steer, Interrupt }
pub enum Action { Start, Queued, Steered, Interrupted, Duplicate, Full }
// D/chat_access.rs
pub struct Policy {
    pub grants: AdmissionConfig, pub group_users: std::collections::HashSet<String>,
    pub dm: DmRule, pub profile: String, pub home: PathBuf, pub platform: String,
    pub decline_message: Option<String>,
}
pub enum Verdict { Allow, Ignore, Notice(String) }
pub async fn check(policy:&Policy,e:&Event,now:u64) -> Result<Verdict,String>;
```

### Shared command and worker types

D/commands.rs defines these records. All command modules use the same dispatch signature.
Only return None when another module owns that name. Return Some(Silence) for an intentionally silent command.
Each module has its own unit tests. The top-level dispatcher is added after all modules compile.

```rust
pub struct Command { pub name: String, pub args: String }
pub enum OperatorAction { Restart, Update }
pub enum Effect {
    Silence, Reply(String), Confirm(String), Document(MediaMessage), Operator(OperatorAction),
    Turn { prompt: String, notice: Option<String>, model: Option<String> },
    Child { prompt: String, fork: bool },
}
pub struct Context<'a> {
    pub profile: &'a ProfileInfo, pub secrets: &'a ProfileSecrets, pub config: &'a serde_json::Value,
    pub event: &'a Event, pub key: &'a str, pub sid: &'a str, pub generation: u64,
    pub mailbox: &'a Mailbox, pub state: &'a Arc<RuntimeState>, pub registry: &'a AdapterRegistry,
    pub live: &'a Live, pub requests: &'a Requests, pub account: &'a str, pub now: i64,
    pub busy: bool, pub operator: bool, pub confirmed: bool,
}
pub fn parse(text: &str) -> Option<Command>;
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String>;
// D/delivery.rs
pub enum Part {
    Text(String), Edit(String,String), Media(MediaMessage,bool), Approval(String,String), Document(MediaMessage),
}
impl Outbox {
    pub fn new(registry: Arc<AdapterRegistry>, mailbox: Mailbox) -> Self;
    pub async fn send(&self,p:&str,r:&Route,id:&str,anchor:Option<String>,part:Part) -> Result<String,String>;
    pub async fn reply(&self,e:&Event,id:&str,mode:ReplyMode,text:&str) -> Result<Vec<String>,String>;
}
// D/messaging.rs. One coordinator owns all these Arc handles for the profile.
pub struct ChatHandler {
    pub catalog: Arc<Catalog>, pub env: Arc<ProcessEnvSnapshot>, pub state: Arc<RuntimeState>,
    pub mailbox: Mailbox, pub live: Arc<Live>, pub requests: Arc<Requests>, pub out: Outbox,
    pub shutdown: ShutdownReceiver, pub actions: tokio::sync::mpsc::Sender<OperatorAction>,
    pub permits: Arc<tokio::sync::Semaphore>,
}
```

Use D/messaging/busy.rs Live, D/messaging/approvals.rs Requests, D/platforms.rs Catalog and
D/chat_access.rs Policy. D/commands/operator.rs imports OperatorAction from D/commands.rs.
On ingestion use strict profile config. Explicit operator means a numeric Telegram actor listed in the applicable
p.extra.allow_admin_from or group_allow_admin_from (both default empty). Never inherit DM admins into a group.
The matching user_allowed_commands or group_user_allowed_commands lists default empty. With an admin list, ordinary
users retain help and whoami plus explicitly granted verbs. Without it, admit ordinary commands after sender checks.
Require operator for sethome, pause, login, restart, update, autoprune, yolo, approvals changes, workspace and board
mutations, global skill or memory writes and reload. Host actions, credentials and approval bypass require a DM.
Use approvals.timeout=300 s, approvals.destructive_slash_confirm=true and display.busy_input_mode=interrupt.
Read preferences as a JSON object. Keys busy_input_mode, mute_until (UTC seconds or -1), footer, verbose, voice,
reasoning_effort, service_tier and personality are absent until overridden. Keep actor grants out of this object.
In text instructions a reference to an earlier task's new symbol means the API in this header or its prerequisite file.
Paths starting hermes-<name>/src/ without a prefix are relative to crates/. Python package paths are relative to upstream.

### Settings and HTTP

Read profile config.yaml and ProfileSecrets. Prefix p means platforms.telegram. No credentials in YAML.
Defaults follow gateway/config.py StreamingConfig, gateway/run.py, telegram/gateway_env.py and TelegramConfig::new.
Explicit p.enabled=false wins. Absent enables on nonblank TELEGRAM_BOT_TOKEN. True without a token is an error.
TELEGRAM_WEBHOOK_URL absent means poll for 30 seconds. If present require HTTPS and TELEGRAM_WEBHOOK_SECRET.
Use the existing gateway bind and reverse proxy. Ignore Python's separate TELEGRAM_WEBHOOK_HOST and TELEGRAM_WEBHOOK_PORT.
TELEGRAM_ALLOWED_USERS, TELEGRAM_GROUP_ALLOWED_USERS, TELEGRAM_GROUP_ALLOWED_CHATS and GATEWAY_ALLOWED_USERS
default empty. TELEGRAM_ALLOW_ALL_USERS and GATEWAY_ALLOW_ALL_USERS default false. Disable bot senders by default.
TELEGRAM_REQUIRE_MENTION overrides p.extra.require_mention (false). TELEGRAM_FREE_RESPONSE_CHATS defaults empty.
unauthorized_dm_behavior defaults pair. p.extra.unauthorized_dm_behavior overrides it with pair, ignore or decline.
group_sessions_per_user=true, thread_sessions_per_user=false, display.busy_input_mode=interrupt (also queue, steer).
streaming.enabled=false, transport=auto, edit_interval=0.8 seconds, buffer_threshold=24, cursor=" ▉".
Use edit for auto. off disables. Explicit draft gets a configuration error until native drafts exist.
TELEGRAM_REPLY_TO_MODE overrides p.reply_to_mode (first, all, off). TELEGRAM_HOME_CHANNEL overrides
p.home_channel={chat_id: string, name: string, thread_id: string|null}. No home by default.
TELEGRAM_HOME_CHANNEL_NAME defaults to Home and TELEGRAM_HOME_CHANNEL_THREAD_ID is absent.
HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS defaults to 3.0. Capture all these names in the startup snapshot.
New Rust bounds are 32 active chats per profile, 32 waiting per key, 256 pending total per profile, 1 MiB webhook.
POST /webhooks/telegram/default (substitute the configured profile name). Require X-Telegram-Bot-Api-Secret-Token.

```json
{"update_id":10,"message":{"message_id":9,"date":100,"from":{"id":42},"chat":{"id":42,"type":"private"},"text":"hi"}}
```

Return 200 {"ok":true} for accepted, ignored or duplicate. 400 invalid, 403 secret, 413 oversized,
503 full, unavailable or draining, each {"ok":false}. Unmounted means 404.
GET /api/status on both listeners and GET /health/detailed on gateway keep StatusPayload.
Relevant subset {"platforms":{"telegram":"running"},"components":{"platforms":{"configured":1,"connected":1,"status":"ok"}}}.
Dashboard GET /api/status also keeps status_json's gateway_platforms map. Use the dashboard's existing session guard.
Dashboard POST /api/cron/jobs/{id}/trigger and /run take {}. Existing successful response fields include
{"executed":true,"success":true,"attempt_id":"a1","output":"ok","delivery_file":null,"error":null}.
Keep existing authentication and unrelated fields. Named profiles use qualified internal keys. Never expose account ids.

## Tasks

HOT abbreviations below are exact files. lib means src/lib.rs of the named crate, manifest means its Cargo.toml.
R is D/serve.rs, U is D/supervisor.rs, P is D/platforms.rs, H is D/messaging.rs, F is A/turn_factory.rs,
B is G/adapter.rs, T is T/adapter.rs, L is C/main.rs, X is S/messaging.rs. A dash means no shared file.
Y is D/dashboard_api_messaging.rs, O is D/delivery.rs, K is D/cron_ticker.rs, V is D/state.rs.
Q is D/commands.rs, J is D/messaging/approvals.rs, W is D/messaging/busy.rs.
Read each row together with its Files list. STRONG is marked on the task heading.

|id|title|size|depends on|HOT files|
|---|---|---|---|---|
|01|Rich events and compatible adapter verbs|M|–|G lib,B|
|02|Shared registry and chat keys|M|01|–|
|03|Durable mailbox and route rotation|M|02|S lib,X|
|04|Delivery claims and recovery|M|03|X|
|05|Pairing transactions|M|–|D/dashboard_api_messaging.rs|
|06|Admission and pairing notices|M|02,05|D lib|
|07|Profile factory contract|M|02,06|P,D lib,R,F|
|08|Telegram update conversion|M|01|T lib|
|09|Acknowledged Telegram inbox|M|08|T|
|10|Topic sends and typing|M|08|T|
|11|Bounded Telegram download|M|08|T|
|12|Telegram lifecycle|M|09|T|
|13|Telegram factory and webhook|M|07,12|P,D manifest|
|14|Shared interactive turn|M|–|F|
|15|Approval gate in the runner|M|14|F|
|16|Chunking and ledger transport|M|02,04,06|D lib,O|
|17|Streaming and typing pump|M|16|H,D lib|
|18|Approval conversations|M|15,17|H,X,O,J|
|18a|Telegram approval buttons|M|10,18|B,T,O,J|
|19|Media preparation and result routing|M|11,18a|H,T,O|
|20|Ordered supervisor admission|M|01|U,V|
|21|Busy state machine|M|04,14,17|H,X,F,W|
|21a|Steer consumption receipts|M|21|W,X|
|22|Chat command catalogue|M|07,18,21a|D lib,Q|
|23|Session and model commands|M|22|Q,X,J|
|24|Session history operations|M|23|D/commands.rs,X|
|24a|Compression, export and topics|M|19,24|D/commands.rs|
|25|Settings and home|M|23|Q,P,Y|
|25a|Policy and model preferences|M|25|Q,F,Y|
|26|Read-only gateway commands|M|24|Q,V|
|26a|Goal, loop and background work|M|24|Q,W|
|26b|Prompt commands and automation|M|22|Q,K|
|26c|Skills, memory and curator|M|22|Q,J|
|26d|Workspace and board commands|M|22|D/commands.rs|
|26e|Operator commands|M|25a|D/commands.rs,R|
|27|Live controls and command dispatch|M|24a,25a,26,26a,26b,26c,26d,26e|W,Q,X|
|28|Stored chat turn worker|M|17,19,27|H,F|
|29|Inbound handler and recovery|M|06,20,28|H,U|
|30|Profile cron adapter|M|07,16,19,25|D lib,K,B|
|31|Cron target resolution|M|13,30|T,P,L|
|31a|Manual cron delivery|M|31|L,K|
|31b|Dashboard cron delivery|S|30|V|
|32|Gateway and dashboard state|M|07|V,Y|
|33|Daemon boot and drain|M|13,29,31,31b,32|R,U,P|
|34|CLI pairing|M|05|L|
|35|CLI setup|M|13,34|L,Y|
|35a|CLI live platform status|S|32|L|
|36|Offline vertical proof|M|31a,33,35,35a|R,K|

### 01 Rich events and compatible adapter verbs · M

Files: new G/messaging.rs (wire records, Event::legacy), existing G/lib.rs (exports), G/adapter.rs
(InboundMessage and PlatformAdapter).
Read first: PlatformAdapter::capabilities, AdapterError::unsupported, default_rich_verbs_are_named_unsupported_refusals,
Python gateway/session.py build_session_key and gateway/platforms/base.py _handle_message_while_active.

Tests first in G/adapter.rs. legacy_event_round_trip serializes the test adapter's first event through serde_json.
Expect the same message, no files and no callback. legacy_topic_refused sends to thread 8 and expects unsupported.
Both methods are absent today.

Do:
1. Declare the header types. Derive serde Serialize and Deserialize on Event, its members and InboundMessage.
   Reject nonfinite timestamps at ingress. Use lowercase wire enum names. No Debug output of event contents.
2. Default next_event maps next_inbound via legacy. Use Group, addressed=true, bot=false, no scope or thread.
   Prefer message_id. Otherwise hash the serialized message with existing sha2. No time-of-receipt fields.
3. Default limits are 4096, 1024, false and max_parts=None. Forward unthreaded sends, media, voice and typing.
   Reject mismatched chat or a nonempty thread when the adapter lacks routing. Never silently fall back to the parent.
4. download and answer_callback return named unsupported errors. start and quiesce succeed. settled is inert for
   transports without provider acknowledgment. Keep existing shutdown.

Accept: `cargo test --offline -p hermes-gateway legacy_` runs both new cases successfully.
If: an adapter has no reliable ids, document its fingerprint as best effort. Telegram must supply update_id.

### 02 Shared registry and chat keys · M

Files: existing G/registry.rs (AdapterRegistry), G/messaging.rs (chat_key).
Read first: AdapterRegistry::register, Router::resolve_session, G/router.rs session_key_for,
Python gateway/session.py _session_key_namespace and build_session_key.

Tests first in those files. shared_retains_original registers two adapters under one id and checks Arc::ptr_eq
on the first after Duplicate. chat_key_matrix checks the examples below, a different participant and a Matrix colon.
Current storage owns Box and session_key_for only sees platform and chat.

Do:
1. Store Arc values. Have register call register_shared(Arc::from(adapter)). Keep EmptyPlatform, Duplicate,
   borrowed get and sorted platforms. shared clones an Arc.
2. Build agent:main for default or empty, agent:main~ for literal main, agent:<profile> otherwise.
   Append platform and lowercase kind. Append scope only for slack, then chat and thread if present.
   Escape percent then colon as %25 and %3A in components. This Rust difference prevents ambiguous opaque ids.
3. In DMs omit the participant unless chat is empty. Then use sender before thread. For groups append sender
   only when group_per_user and (no thread or thread_per_user). Reject a missing required sender at admission.
   Use the actual thread on outbound. Do not derive it by splitting a session key.
4. Expected default keys include agent:main:telegram:dm:42, agent:main:telegram:group:-8:42 and
   agent:main:telegram:group:-8:7 for topic 7. The last two collide when user 7 writes without a thread.
   Hence keep kind, thread-or-null and scope-or-null as separate JSON values in K from Interfaces.
   This extension is mandatory even for numeric platforms.

Accept: `cargo test --offline -p hermes-gateway chat_key_matrix` and the shared_retains_original filter pass.
If: Discord supplies a prospective thread, its adapter sets Kind::Thread and that id before chat_key.
Do not change the legacy Router key or its public dispatch contract.

### 03 Durable mailbox and route rotation · M · **STRONG**

Files: new S/messaging.rs (Mailbox, Claim), existing S/lib.rs (pub mod messaging).
Read first: S/holder.rs StoreHolder::open_own_db, guard_owned_db_path_bound, verify_opened_db_identity_bound,
hermes-contracts/src/session.rs SessionId::fresh, Python gateway/session.py build_session_key,
gateway/run_busy.py _queue_or_replace_pending_event.

Tests first in S/messaging.rs. mailbox_race opens two connections to a temporary profile, enqueues the same I
concurrently and expects one New and one Duplicate. mailbox_fifo enqueues 32, rejects number 33, takes the first
and admits 33. route_restart_reset checks stable reopen, fresh reset, preserved previous session and profile isolation.
mailbox_alias_refused points messaging.db at another fixture and expects refusal. No durable mailbox exists today.

Do:
1. Open only home/messaging.db. Reuse holder's pre-open guard and post-open identity check, private creation
   and SQLite no-follow flags. Set five seconds busy timeout. Install the Interfaces SQL with IF NOT EXISTS.
   Keep a path in Clone Mailbox. Expose a crate-private connection helper for the following methods.
2. enqueue checks id before capacity. Count waiting rows per K and profile. Store state waiting and opaque bytes.
   Use a serialized Queued fixture in tests. Only the daemon encodes and decodes the envelope. No daemon imports.
   Reject bodies over 1 MiB. Return last_insert_rowid after commit. Never store raw update JSON.
3. take returns None if that K has a running row. Select oldest waiting by seq, update only that row to running
   and return its body atomically. finish transitions running to done, failed or cancelled and sets body=NULL.
   Require exactly one affected row. All SQL failures propagate via StoreError.
4. route uses INSERT OR IGNORE with SessionId::fresh then SELECT. On reset replace sid, clear model and settings.
   Return the committed id. Never delete the old transcript or open state.db here.

Accept: `cargo test --offline -p hermes-store messaging::` passes all four cases.
If: a second caller wins creation, reread under the same transaction. Never fall back to an in-memory queue.

### 04 Delivery claims and recovery · M

Files: existing S/messaging.rs (Mailbox::reserve, settle, recovery and settings methods).
Read first: G/ledger.rs send_ledgered, S/holder.rs StoreHolder::set_session_model_config_key,
Python plugins/platforms/telegram/update_admission.py _load_receipts and _record_receipt.

Tests first there. send_once_after_reopen reserves O twice, settles with receipt 17, reopens and expects 17 with
no new claim. recover_only_waiting leaves running, waiting and sending rows. Expect one recoverable K, an uncertain
send and no replay of the running turn. scoped_values reads another K and gets no model. Methods are missing.

Do:
1. reserve inserts sending once. Return false on conflict. settle updates only sending to delivered with a nonblank
   receipt, failed for a definite refusal or uncertain when the provider may have acted. Reject invalid transitions.
   Add send_state(&self,id:&str) -> StoreResult<Option<(String,Option<String>)>> returning state and receipt.
2. Add recover(&self) -> StoreResult<Vec<String>>. Under the daemon PID lock only, mark interrupted running rows
   uncertain, leave waiting untouched, mark sending uncertain and return waiting keys by minimum seq.
   Preserve evidence for the operator. Never run a tool twice to repair a send. Keep terminal ids across restarts.
3. Add model(&self,k:&str) -> StoreResult<Option<String>>, set_model(&self,k:&str,m:Option<&str>) -> StoreResult<()>,
   settings(&self,k:&str) -> StoreResult<String>, set_settings(&self,k:&str,json:&str) -> StoreResult<()>,
   home(&self,p:&str) -> StoreResult<Option<String>> and set_home(&self,p:&str,json:&str) -> StoreResult<()>.
   Require a route for settings changes. Use UPSERT for homes. p is JSON [platform,account]. No dynamic SQL names.
4. Add adopt(&self,k:&str,old:&str,new:&str) -> StoreResult<bool>. Compare sid in the UPDATE.
   Return false on stale ownership. Test that a late compression tip cannot supersede a reset.

Accept: `cargo test --offline -p hermes-store messaging::` includes all previous cases and the new recovery tests.
If: a send was accepted remotely before a crash its receipt may be unknowable. Surface uncertain, never synthesize success.

### 05 Pairing transactions · M · **STRONG**

Files: existing D/dashboard_api_messaging.rs (pairing_dir through clear_pending_pairing and seed_pending),
new D/dashboard_api_messaging/pairing.rs (pub mod pairing in the parent).
Read first: hash_pairing_code, decode_hex, finish_approval, pairing_roundtrip_approve_by_request_and_code,
D/pid_lock.rs use of fd_lock::RwLock, Python gateway/pairing.py generate_code, approve_code and approve_request.

Tests first in pairing.rs. pairing_issue_limit uses injected seconds 0,599,600,3601. Expect issue, silence, issue,
expiry of the first. pairing_parallel sends four simultaneous first requests for distinct users and expects three codes.
pairing_interop feeds a spaced lowercase code to the dashboard, then revokes and checks immediate denial.
pairing_corrupt keeps malformed pending bytes unchanged. There is no issuing writer or shared lock today.

Do:
1. Add pub enum Offer { Code(String), Limited, Silent }. Add public synchronous functions with these signatures.
   Use Result<T,String> with fixed safe errors. p is a registered lowercase platform, never a path from the request.
   issue(home:&Path,p:&str,u:&str,now:u64) returns Offer. allowed(home:&Path,p:&str,u:&str) returns bool.
   approve(home:&Path,p:&str,target:&str) returns the approved user id. revoke(home:&Path,p:&str,u:&str) returns bool.
   pending(home:&Path) returns Vec<Value> from list_pending_rows. decline(home:&Path,p:&str,u:&str,now:u64) returns bool.
2. Extract the existing approval and revoke logic. Keep HTTP response shapes and lockout statuses. Serialize all
   read-modify-write sections, including listing with expiry and clear, on one private file in platforms/pairing.
   Use fd_lock off the reactor. No nested acquisition. Refuse symlinks and malformed objects before writing.
3. Reuse cleanup_expired, is_locked_out, atomic_write_mode 0600 and seed_pending's exact fields. Derive independent
   random bytes by SHA-256 of fresh SessionId::fresh values. Use 16 salt bytes, 8 request-id bytes hex and 8
   independent low five bits indexing ABCDEFGHJKLMNPQRSTUVWXYZ23456789. Persist salt and hash, never the code.
4. Limit per platform to 3 live requests, TTL 3600 s. Stamp user attempts including Limited in _rate_limits.json.
   Under 600 s return Silent. Stamp declines before send for 86400 s. Five bad codes lock for 3600 s.
   Strip whitespace and uppercase codes. Preserve 16-hex request ids, secrets_eq and failure reset on approval.

Accept: `cargo test --offline -p hermes-daemon pairing_` passes including existing dashboard approval.
If: a file write fails, deny and surface a storage error. Do not create a second allowlist in the environment.

### 06 Admission and pairing notices · M

Files: new D/chat_access.rs (Policy, Verdict, check), existing D/lib.rs (pub mod chat_access).
Read first: G/admission.rs admit and parse_allowlist, D/dashboard_api_messaging.rs approve_pairing,
Python gateway/authz_mixin.py _principal_authorized and _get_unauthorized_dm_behavior,
gateway/run_inbound.py _hm_offer_pairing_code and gateway/run_inbound_unauthorized.py pairing_code_reply.

Tests first in chat_access.rs. access_matrix checks stranger DM, unlisted group, approved sender after revoke,
group-only user in DM and group, listed chat, spoofed platform, bot and missing user with wildcard.
pair_first_contact gets Code then Silence and checks no state.db. Today admit alone has no DM or pairing context.

Do:
1. Define DmRule and ReplyMode from Interfaces here. Policy owns AdmissionConfig, group_users, dm, profile name,
   canonical home and platform id. Add pub enum Verdict { Allow, Ignore, Notice(String) } and
   pub async fn check(policy:&Policy,e:&Event,now:u64) -> Result<Verdict,String>. Use spawn_blocking for pairing.
2. Reject mismatched platform/chat, empty chat, missing sender, bots and unaddressed groups before evaluating grants.
   Do not copy the group_users or allowed_chats grants into a DM check. For groups union group users with users.
   Run admit. Platform allow-all is explicit. Apply global allow-all only if no applicable lists exist.
   A paired id also admits. Check on every event including slash, callback and queued replay. Never pair a callback.
3. Unknown groups stay silent. Per-platform DM choice wins, then global decline/ignore, then dm_policy pairing,
   allowlist or disabled. Otherwise any Telegram or global allowlist suppresses pairing. Empty means pair.
   Decline once per day using unauthorized_dm_decline_message or the English key used in _hm_send_unauthorized_decline.
4. Copy locales/en.yaml gateway.pairing.code_reply exactly with validity "1 hour". Use the installed binary
   hermes-agent [-p NAME] pairing approve PLATFORM CODE. Omit -p for default. Limited returns
   "Too many pairing requests right now. Wait a few minutes, then send your message again." Silent sends nothing.
   Denial must not resolve a session, store a body, invoke a tool or download an attachment.

Accept: `cargo test --offline -p hermes-daemon chat_access::` passes both matrix and first-contact tests.
If: checking a grant fails, return Err. Never turn an unreadable policy into pair or allow-all.

### 07 Profile factory contract · M · **STRONG**

Files: new D/platforms.rs (Boot, Binding, Factory, Catalog), existing D/lib.rs (pub mod platforms),
D/serve.rs (read_profile_doc visibility), A/turn_factory.rs (ProcessEnvSnapshot).
Read first: register_wave113_platforms, ProfileInfo::secrets, enumerate_profiles, ProcessEnvSnapshot::capture,
ProfileSecrets::load, Python gateway/platform_env.py enable_from_env, env_home_channel and env_reply_mode.

Tests first in platforms.rs. factory_profile_isolation feeds captured values only to default, uses two empty named
homes and a fake factory, expects no inherited bot, home or provider. factory_duplicate_account rejects both
copies before start. factory_absent omits disabled platforms. Current boot only builds one profile's boxed list.

Do:
1. Declare Interfaces types and re-export DmRule and ReplyMode from chat_access. Start with an empty FACTORIES
   constant. Use pub struct Catalog { pub profile: ProfileInfo, pub registry: Arc<AdapterRegistry>,
   pub bindings: BTreeMap<String,Binding> }. Keep routes in Binding until boot takes them.
2. Add pub fn collect(profiles:Vec<ProfileInfo>,env:&ProcessEnvSnapshot,factories:&[(&str,Factory)])
   -> Result<Vec<Catalog>,&'static str>. Expose read_profile_doc as pub(crate). Reject invalid authored config
   instead of silently enabling a credential on parse error. Reuse its parser and existing caller fallback separately.
3. Capture the messaging names in Interfaces in addition to CAPTURED_ENV_KEYS. Keep from_vars deterministic.
   Add pub fn isolated_secrets(p:&ProfileInfo,env:&ProcessEnvSnapshot) -> ProfileSecrets. For default use
   p.secrets(env). For named use ProfileSecrets::load with empty from_vars, p.home and None. Use at every turn too.
   This deliberately avoids the default process and Python credential fallback for named bots.
4. Verify factory key equals adapter.platform(), unique (platform,account), nonempty account and no route collision.
   Reject conflicts before any start. No token in diagnostics. Reuse AdapterRegistry::register_shared.
   Keep unconverted Wave 11.3 adapters on their existing path until their own factories replace them.

Accept: `cargo test --offline -p hermes-daemon factory_` and `cargo test --offline -p hermes-agent snapshot` pass.
If: snapshot_keys_include_brave_and_aux_vision asserts 16, preserve that array. Chain a separate messaging slice
in capture. Do not read process environment per turn.

### 08 Telegram update conversion · M

Files: existing T/parse.rs (update_to_event and id helpers), T/lib.rs (export), new T/address.rs (trigger parsing).
Read first: message_to_inbound, update_to_inbound, update_id, Python plugins/platforms/telegram/adapter.py
_build_message_event, _source_from_message_for_auth and _is_callback_user_authorized,
telegram_addressing.py foreign_command_target and clean_bot_trigger_text.

Tests first in parse.rs. telegram_event_matrix checks private text, supergroup topic 7, General topic 1,
caption plus three photo sizes, audio, video, voice and document. telegram_callback_actor checks callback.from.id=8
on a bot message authored by 9 yields 8. telegram_other_bot ignores /stop@other, a missing sender and edited messages.
Existing conversion drops callbacks and topics and substitutes chat id for missing authors.

Do:
1. Add pub fn update_to_event(v:&Value,bot_id:&str,username:&str,require_mention:bool,free:&[String])
   -> Result<Option<Event>,AdapterError>. Use integer update_id >= 0, positive message_id and sender id,
   nonzero signed chat id. Malformed required fields are errors. Ignore unsupported update types and senderless posts.
2. Convert private to Dm, group/supergroup to Group, channel to Channel. Preserve message_thread_id. On a forum
   with no topic use "1". Keep DM topic ids. Store decimal update_id as event_id. Extract the callback actor
   separately. Use callback.message for the target only, callback.id and data for action. Drop inline-only callbacks.
3. Set bot from actor.is_bot. DMs and free groups are addressed. If mentions required, accept a reply to bot_id,
   a matching entity or /command@username. Parse offsets in UTF-16. Ignore a different bot's command even in DMs.
   Strip only our trigger and suffix, case insensitively. Keep the rest including arguments.
4. Select the largest photo by pixel area or a single voice, audio, video or document. Copy file_id, file_size,
   mime_type and file_name as untrusted metadata. Prefer text then caption. Keep media-only events. Never fetch here.

Accept: `cargo test --offline -p hermes-telegram telegram_` passes the three matrices.
If: shared fixtures omit chat.type, preserve old message_to_inbound behavior for legacy consumers only.

### 09 Acknowledged Telegram inbox · M · **STRONG**

Files: existing T/adapter.rs (Shared, TelegramAdapter, poll_loop), crates/hermes-telegram/tests/stub_server.rs
(handle_get_updates and tests), new T/adapter/intake.rs (InboxItem and acceptance).
Read first: start_polling, handle_webhook_update, next_inbound, Shared::is_current,
poll_feeds_next_inbound_then_shutdown_ends_stream, Python plugins/platforms/telegram/update_admission.py
PerChatUpdateProcessor.do_process_update and _record_receipt.

Tests first in stub_server.rs. poll_ack_barrier submits updates 5 and 6. Before settling 5 there is no offset 6.
Negative settlement retries 5, positive permits 6. In adapter.rs seed the tuple for webhook_ack_barrier.
Expect a positive result only after settlement.
cancelled_poll_keeps_event times out an empty next_event before a real one. Current poll_loop advances early.

Do:
1. Queue InboxItem { event:Event, ack:Option<oneshot::Sender<bool>> } in the existing 256 slot channel.
   Install a single outstanding acknowledgment under a synchronous mutex immediately after receive, without await.
   next_event returns the event. settled matches event_id and takes and signals exactly that sender.
2. Keep legacy handle_webhook_update and next_inbound working without deadlock. Legacy receive settles immediately.
   Preserve permissive legacy parsing for old clients. New daemon ingress uses update_to_event for both transports.
   Add pub async fn submit_update(&self,v:Value) -> Result<bool,AdapterError>. Unsupported means Ok(true).
   Use try_send for webhooks. Full, closed or lost reply means Ok(false). Bound the acknowledgment wait to 10 s.
   Store optional (bot_id,username,require_mention,free) in Shared. Snapshot it before parsing. Before start,
   submit_update fails closed. In module tests seed this tuple directly. Only legacy polling may use
   update_to_inbound when the tuple is absent. Test the rich webhook path inside adapter.rs.
3. In poll_loop process in provider order. Wait for settlement before inserting into seen_updates and advancing
   offset to checked uid+1. On rejection break the batch, back off and retry the same offset. Never skip to a later id.
   Skip an unsupported update with a valid id. Count malformed records without logging contents.
4. Fence both waits with generation and shutdown. Cancel a pending acknowledgment on shutdown. A timed-out webhook
   may already be durable. Let the mailbox discard its retry. No callback gets a separate dedup bypass.

Accept: `cargo test --offline -p hermes-telegram --test stub_server` and the webhook_ack_barrier unit test pass.
If: two retries share an id, accept them sequentially. A map insert replacing a waiting sender loses the first reply.

### 10 Topic sends and typing · M

Files: existing T/adapter.rs (send_inner, send_media_inner, upload_media, send_typing, edit_message, PlatformAdapter impl),
crates/hermes-telegram/tests/rich_verbs.rs (Recorded and tests).
Read first: chat_lock, call_with_flood, message_id_json, route_media, edit_not_modified_is_success_with_same_id,
Python plugins/platforms/telegram/adapter.py _message_thread_id_for_send, _message_thread_id_for_typing and send_typing.

Tests first there. topic_wire posts text, voice, bytes document and typing to chat -8 thread 7. Assert each has
message_thread_id=7. topic_general checks topic 1 omitted on send and retained on typing. emoji_limit tries 2049
astral characters. Expect refusal before request. Existing sends lack topic and count scalar values.

Do:
1. Override limits to 4096,1024,true,Some(8). Count UTF-16 units for text, edit and caption. Never split a scalar.
   Add optional thread to internal JSON and multipart builders. Legacy verbs pass None. Validate positive numeric ids.
2. Override send_to, media_to and typing_in. Check route matches chat. Take chat_lock exactly once. For thread 7
   sendMessage JSON includes {"chat_id":-8,"message_thread_id":7,"text":"hi","reply_to_message_id":9}.
   sendChatAction uses {"chat_id":-8,"message_thread_id":7,"action":"typing"}. Do not retry in a parent chat.
3. Keep editMessageText keyed by chat and message id. Treat "message is not modified" as delivered.
   Implement answer_callback via answerCallbackQuery with callback_query_id and text. Honor existing flood budget,
   60 s total and ten retries. Preserve provider_error redaction and receipt parsing.

Accept: `cargo test --offline -p hermes-telegram --test rich_verbs` passes, including multipart and flood-safe edits.
If: a reply anchor is absent, omit reply_to_message_id. The topic remains mandatory independently of reply mode.

### 11 Bounded Telegram download · M · **STRONG**

Files: existing T/adapter.rs (TelegramAdapter::download), new T/adapter/download.rs (checked_path and fetch),
existing crates/hermes-telegram/tests/rich_verbs.rs (stub routes).
Read first: TelegramAdapter::new, Shared::method_url, post_once and provider_error,
Python plugins/platforms/telegram/telegram_media_fetch.py fetch_telegram_file and adapter.py _cache_inbound_document.

Tests first there. download_bound returns getFile path photos/f.jpg then 9 bytes with limit 8 and no Content-Length.
Expect refusal. download_path_matrix refuses absolute, parent, percent escapes, query, backslash and redirects.
download_ok gets four bytes with an image MIME. No download override exists yet.

Do:
1. Cap max at 20 * 1024 * 1024 bytes for the cloud Bot API. Reject zero, missing document size and known
   oversize before fetching. Call getFile with {"file_id":"opaque"} via call_with_flood and check returned size too.
2. Require a nonempty slash-separated file_path. Each component allows ASCII alphanumeric, dot, dash and underscore,
   excluding `.` and `..`. Reject empty components. Use the configured origin and /file/bot<TOKEN>/<file_path>.
3. GET with the existing no-redirect client. Require success. Check declared length, then Response::chunk in a loop
   with checked_add before extending the buffer. Reject empty or truncated data. Never display a reqwest URL or body.
4. Return bytes plus declared MIME or application/octet-stream. The consumer must validate the type again.
   Local Bot API paths are deliberately unsupported. They must never become arbitrary reads on the gateway host.

Accept: `cargo test --offline -p hermes-telegram download_` passes including a response without length.
If: the stub redirects, assert the destination saw zero requests even on loopback.

### 12 Telegram lifecycle · M

Files: existing T/config.rs (TelegramConfig::new and builders), T/adapter.rs (start, poll_loop, quiesce, shutdown),
crates/hermes-telegram/tests/stub_server.rs (spawn_stub).
Read first: Shared::is_current, TelegramAdapter::start_polling, shutdown, poll_loop, TelegramConfig::with_webhook_secret,
Python plugins/platforms/telegram/adapter.py connect, _start_polling_mode and _start_webhook_mode.

Tests first in stub_server.rs. lifecycle_poll checks getMe, deleteWebhook and one getUpdates loop after two starts.
lifecycle_hook checks setWebhook only after getMe and no getUpdates. lifecycle_stop blocks getUpdates, quiesces,
sends a last message, then shuts down twice. Current poller is detached and shutdown disables sends immediately.

Do:
1. Add optional webhook_url, require_mention=false and free_response_chats empty to TelegramConfig and
   pub fn with_intake(self,url:Option<String>,mention:bool,free:Vec<String>) -> Self. Keep secrets out of Debug.
   Populate the Shared tuple from getMe and config before starting ingress. getMe must return a matching token
   numeric prefix and is_bot=true. Fail before enabling intake on a mismatch.
2. start is idempotent. With no URL call deleteWebhook {"drop_pending_updates":false}, then start_polling.
   Request message, channel_post and callback_query. Keep 250 ms initial backoff and 30 s cap.
   With URL call setWebhook with url, secret_token, the same allowed_updates, max_connections=1 and
   drop_pending_updates=false. Require true result. Retain pending messages across restarts.
3. Own the JoinHandle. quiesce closes ingress, fences generation, signals pending waiters and cancels and joins
   the poll task. Do not close outbound yet. shutdown first quiesces then sets closed and wakes receivers.
   Never delete a live webhook during drain. The HTTP listener returns retryable failure while closing.
4. Track poll health on Shared. After 401 or five consecutive 409 conflicts, stop intake and return None on
   the next empty receive. Surface failed through supervision. Keep transient failures retryable.

Accept: `cargo test --offline -p hermes-telegram lifecycle_` passes without a live bot.
If: legacy users call start_polling directly, retain its public signature and generation fence. Update any internal
config literals via TelegramConfig::new. Do not start automatically in new.

### 13 Telegram factory and webhook · M · **STRONG**

Files: existing crates/hermes-daemon/Cargo.toml (dependencies), D/platforms.rs (FACTORIES),
new D/platforms/telegram.rs (build, receive), Cargo.lock (path edge only).
Read first: D/serve.rs api_server_gate and platform_registration_constructs_configured_adapters,
T/webhook.rs verify_webhook_secret, Python gateway/platform_env.py env_home_channel, env_reply_mode,
plugins/platforms/telegram/gateway_env.py ENV_ENABLE_CREDENTIALS and adapter.py _start_webhook_mode.

Tests first in telegram.rs. telegram_factory_matrix covers unset, explicit disabled, missing token, repeated account,
wrong URL path and missing secret. telegram_http posts the header example with bad header, malformed JSON,
oversized body and correct update. Check 403, 400, 413, then 200 only after settled. No factory exists today.

Do:
1. Add hermes-telegram = { version = "0.1.0", path = "../hermes-telegram" }. Register the tuple.
   Load only Boot inputs. Parse token's positive decimal prefix before the first colon as account. Reject empty suffix.
   Read all Interfaces allowlists with parse_allowlist. Split group users from platform-wide users.
2. Apply the documented precedence. Read TELEGRAM_HOME_CHANNEL_NAME (Home) and TELEGRAM_HOME_CHANNEL_THREAD_ID
   (absent) with the env chat id. Do not combine a YAML topic with a different environment chat.
   Reject invalid signed chat or nonpositive thread. Use TelegramConfig::new and with_intake.
3. Parse the public URL with reqwest::Url. Require HTTPS, host, no credentials, query or fragment and exact
   /webhooks/telegram/<profile> path. Secret must contain 1–256 ASCII letters, digits, underscore or dash.
   Require one matching header via verify_webhook_secret before JSON parsing. No bearer or dashboard bypass.
4. Build an axum POST route over the same Arc<TelegramAdapter>. Use axum::body::to_bytes with the stated cap.
   Require object and valid update_id. Map submit_update to the Interfaces status codes. Keep the route absent
   for polling. Never echo body, secret, URL or token.

Accept: `cargo test --offline -p hermes-daemon telegram_` passes the HTTP matrix using an ephemeral listener.
If: the platform is disabled, ignore its webhook settings. An invalid enabled webhook never falls back to polling.

### 14 Shared interactive turn · M

Files: existing A/turn_factory.rs (ChatTurn, ChatGate, run_chat_turn, run_unattended_turn_inner and callers),
A/agent.rs (Agent::run_conversation_with_images tests).
Read first: run_unattended_turn_with_store, ensure_shared_holder_matches, seed_cron_system_once,
Agent::with_observer, with_steer_inbox, with_cancel_token, Python gateway/run_turn.py _run_agent_inner.

Tests first in turn_factory.rs. chat_turn_estop uses a paused temporary home and expects refusal before state.db.
chat_turn_context uses a recording observer, steer inbox, image and model override with a local transport fixture.
Expect the supplied model, one persisted user row, source telegram and only that session's history on turn two.
The unattended wrapper cannot accept these inputs.

Do:
1. Declare Interfaces types. Extract a common private runner from run_unattended_turn_inner. Keep every old
   public signature and pass no interactive options from old wrappers. Forward ChatTurn as interactive options.
   Validate source and session. Keep preflight estop, shared holder validation and all evidence checks.
2. Select the explicit model before make_transport, registry creation, system seed and AgentConfig::new.
   Use resolve_chat_model otherwise. Keep one seed per sid. Use profile home, its own secrets, skills and source.
   Take the optional store through ensure_shared_holder_matches. Use fake_openai_server as the test transport pattern.
   Forward observer, steer and cancel to the existing builders. Use run_conversation_with_images for chat.
3. Keep DenyPromptRegistry in place. Add an optional gate field to it and set it only for chat.
   Until the next task policy still denies Ask. Do not mark a partial, interrupted or failed response complete.
   Retain usage storage. Pass private request text only into the runner, never into an error response.

Accept: `cargo test --offline -p hermes-agent chat_turn_` and the unattended filter pass.
If: ADR 0004 has landed, take its existing whole-conversation guard once. On the current exclusive opener,
share an already-open holder within a profile while live, then release it. Never hold an idle handle across cron ticks.

### 15 Approval gate in the runner · M · **STRONG**

Files: existing A/turn_factory.rs (DenyPromptRegistry::dispatch, gate_terminal, gate_python, gate_stdin and gated_at),
new A/turn_factory/chat_policy.rs (chat_decision).
Read first: A/policy.rs build_policy_snapshot_with_sudo and locked_terminal_refusal_at,
crates/hermes-security/src/approval.rs decide and decide_python_source,
Python gateway/slash_commands.py _handle_approve_command and approval/gate.py resolve_gateway_approval.

Tests first in turn_factory.rs. chat_gate_ask uses the prompt-class case from
deny_gate_blocks_hardline_and_prompt_class_without_dispatch with RecordingRegistry. Grant once executes exactly once.
chat_gate_hard_deny never asks for the hardline case. chat_gate_cancel cancels between grant and dispatch.
chat_gate_unattended proves cron cannot prompt. Today all prompt-class calls are refused.

Do:
1. With no chat gate keep the entire unattended branch. For chat use a fresh snapshot with effective_yolo=false,
   force_unattended=false and the profile's sudo flag. Keep malformed policy, locked paths, protected writes,
   hard denies, vision path checks and estop fail-closed. Never infer a policy class from display strings.
2. Before a gated terminal, stdin or Python call, use the existing classifier for that source. Only Ask can wait.
   Keep browser and MCP calls denied unless the Rust policy explicitly classifies that tool as promptable.
   No remote blanket bypass. For an Ask call gate.ask with immutable call and safe reason. Bound by snapshot.timeout
   (approvals.timeout defaults 300 s) and race cancellation. A dropped channel or late answer denies.
   On refusal use gate.denial_reason() only for a fixed local denial label. Never copy arbitrary chat text.
3. Recheck cancellation, estop and hard refusals after the wait. Call the same inner registry exactly once for
   an approved call. Keep blocked_envelope, attempted, blocked and record_evidence accurate on every path.
   Preserve the existing interrupted outcome. Never send command arguments to the observer as plain chat text.

Accept: `cargo test --offline -p hermes-agent chat_gate_` and the deny_gate_ filter pass.
If: a safe call is classified Allow, do not prompt. No cached approval overrides a new Deny.

### 16 Chunking and ledger transport · M

Files: existing G/messaging.rs (chunks), G/ledger.rs (send_recorded), D/lib.rs (pub mod delivery),
new D/delivery.rs (Outbox, Part, send and reply).
Read first: send_ledgered, SendLedger::record_obligation, InMemoryLedger, G/adapter.rs MediaMessage,
Python plugins/platforms/telegram/adapter.py send and gateway/run_turn.py _run_agent_stream_confirmed_final_delivery.

Tests first in G/messaging.rs and D/delivery.rs. chunks_emoji rejoins input unchanged across newline, 4095 ASCII
plus one emoji and 8193 ASCII. delivery_topic records the obligation before each provider call and checks first/all/off.
delivery_replay fails part 2 and resumes with only eligible parts. delivery_nine_parts expects one .md upload.
The existing ledger handles one plain message and is process-local.

Do:
1. chunks returns no empty pieces. Prefer last newline then space within budget, else split on a scalar boundary.
   Preserve delimiters. Use UTF-16 when requested. Reject budgets below two units in chunks by returning no parts.
   Use plain text. When max_parts is exceeded send response.md as bytes. Telegram sets this to eight.
2. Extract pub async fn send_recorded<F>(ledger:&dyn SendLedger,platform:&str,msg:&OutboundMessage,send:F)
   -> Result<ReceiptId,SendLedgerError> where F: Future<Output=Result<ReceiptId,AdapterError>> + Send.
   Share it with send_ledgered. Look up adapter first. Do not poll send until the obligation exists.
3. Define Clone Outbox { registry:Arc<AdapterRegistry>, mailbox:Mailbox } and pub enum Part { Text(String),
   Edit(String,String), Media(MediaMessage,bool) }. Add pub async fn send(&self,p:&str,r:&Route,id:&str,
   anchor:Option<String>,part:Part) -> Result<String,String>. Use a short-lived InMemoryLedger per operation.
   Reserve O first, call send_recorded over send_to, edit_message or media_to, then settle the durable row.
   Ledger text for media, pairing codes and approvals is a fixed kind label. No body goes into sends.
4. Add pub async fn reply(&self,e:&Event,id:&str,mode:ReplyMode,text:&str) -> Result<Vec<String>,String>.
   Build O from id, "final" and index. Use e.msg.message_id only as mode permits. Stop at first failure.
   Return existing delivered receipts on duplicate. Never resend sending or uncertain. For definite failure require
   a new explicit retry identity. Map timeout, malformed provider reply and transport loss to uncertain.

Accept: `cargo test --offline -p hermes-gateway chunks_` and `cargo test --offline -p hermes-daemon delivery_` pass.
If: media_send is false, send all text chunks instead. A nonempty input producing no parts is an error.

### 17 Streaming and typing pump · M

Files: new D/messaging.rs (pub mod stream), D/messaging/stream.rs (Preview, Pump), existing D/lib.rs (pub mod messaging).
Read first: A/agent.rs TurnObserver and ObserverAdapter, T/adapter.rs edit_message, Python gateway/stream_consumer.py
on_delta, _should_edit and _finalize_edit_path, gateway/platforms/base.py _keep_typing.

Tests first in stream.rs. pump_coalesces uses injected elapsed durations and 23 then 24 characters.
pump_final_once streams "hel", ends with "hello", expects one send and one final edit without cursor.
pump_fallback rejects edits, expects one complete final text and no later typing. pump_private feeds reasoning,
tool args, a split MEDIA: marker and NO_REPLY. None may appear in chat. No observer drives adapter edits today.

Do:
1. Implement TurnObserver for Preview. Use a bounded watch channel for the latest cumulative text, never block
   a model callback. Ignore reasoning, arguments and tool results. Reset the preview segment on tool start.
   Keep at most one message worth of preview. Hold incomplete directive lines and possible NO_REPLY suffixes.
2. Add Pump::run taking the Event, Outbox, ReplyMode, id, watch receiver, cancellation and a final oneshot.
   Return Result<Vec<String>,String>. Send typing immediately then every 2 s with 1.5 s timeout while supported.
   Disable typing after a definite unsupported result. Always stop on completion, cancellation or closed channel.
3. Enable previews only for configured streaming and edit capability. Send first nonblank safe frame with cursor,
   then edit its receipt. A frame is due at 0.8 s or 24 new codepoints. Never override active flood backoff.
   Use O phases preview, edit with monotone index, final. Reserve room for cursor within adapter limits.
4. Final text is authoritative. Edit first chunk without cursor, send remaining chunks in order. No second send
   after confirmed final edit. On definitive edit rejection send the complete final once. On uncertain delivery
   surface uncertainty. Remove abandoned previews when delete is supported. A silent final sends nothing.
   Stop preview attempts after three flood refusals. A transport that replays deltas in a burst still gets one final.

Accept: `cargo test --offline -p hermes-daemon pump_` passes using a recording adapter.
If: the runner errors, close the preview before sending the fixed public error. Never convert partial text to success.

### 18 Approval conversations · M · **STRONG**

Files: existing D/messaging.rs (pub mod approvals), new D/messaging/approvals.rs (Requests, PromptGate, resolve),
existing S/messaging.rs (grant and granted), D/delivery.rs (approval prompt delivery).
Read first: A/policy.rs PolicySnapshot, D/dashboard_api_messaging.rs secrets_eq, Python gateway/slash_commands.py
_handle_approve_command and _handle_deny_command, plugins/platforms/telegram/adapter.py _send_exec_approval_prompt.

Tests first in approvals.rs. approval_scope sends two asks for different users in one shared topic. Only the
matching user can resolve their oldest id. approval_late resets a session then replays an old answer. Expect denial.
approval_modes checks all session, all always and deny all with a reason. approval_drop drops the reply channel.
The Rust runner previously had no chat resolver.

Do:
1. Define Requests as a per-profile ordered map of random SessionId::fresh request ids to K, sid, generation,
   actor, exact call fingerprint and oneshot sender. PromptGate implements ChatGate and owns those bindings.
   SHA-256 the immutable tool name and canonical arguments. Never store raw arguments in grants or send them to logs.
2. Register before delivery. Show tool name, a bounded redacted action summary, reason and
   "/approve · /approve session · /approve always · /deny [reason]" via Outbox. Deny if delivery fails or the
   action cannot be described safely. Remove by id on drop, timeout, stop, reset and drain. Do not await under lock.
3. Recheck actor, K, sid, generation and active id under one lock. Resolve only that checked snapshot.
   /approve or /yes chooses once. session/ses and always/permanent/permanently select wider scopes. Always wins.
   all resolves that actor's matching snapshot only. /deny or /no accepts all and an optional one-line reason.
   Persist grants only for a successfully accepted choice. Mailbox::grant and granted take k,u,fingerprint,scope
   as &str, return StoreResult<()> and StoreResult<bool>. Use sid for session, "always" for persistent.
   Scope to exact calls within this actor and K, deliberately narrower than Python's pattern grants.
4. No match returns "No pending command to approve." or "No pending command to deny." Once returns
   "✅ Command approved. The agent is resuming..." Deny returns "❌ Command denied." Copy count, reason and mode
   variants from locales/en.yaml gateway.approve and gateway.deny. Relay sanitized denial reason to the gate.
   Store the reason on PromptGate and override ChatGate::denial_reason. Never attach a reason to a different id.

Accept: `cargo test --offline -p hermes-daemon approval_` and the hermes-store messaging:: filter pass.
If: the prompt times out as the answer arrives, a failed oneshot send is stale. Never grant or re-target it.

### 18a Telegram approval buttons · M

Files: existing G/adapter.rs (PlatformAdapter), T/adapter.rs (approval_to), D/delivery.rs (Part),
D/messaging/approvals.rs (prompt construction and callback decoding).
Read first: PlatformAdapter::send_to from Interfaces, TelegramAdapter::send_inner, T/parse.rs receipt_from_send_result,
Python plugins/platforms/telegram/adapter.py _send_exec_approval_prompt and _handle_exec_approval_callback.

Tests first in approvals.rs and adapter.rs. approval_buttons checks the JSON builder emits four unique actions,
each at most 64 bytes. approval_wrong_message verifies replay against another bot message or actor is denied.
The text prompt has no action buttons yet.

Do:
1. Add async fn approval_to(&self,r:&Route,m:&OutboundMessage,id:&str) -> Result<ReceiptId,AdapterError>
   defaulting to send_to. Add Part::Approval(String,String) holding text and id. Route via the same ledger.
   Add document_to from Interfaces defaulting to media_to(route,msg,false). Route Part::Document via document_to.
2. In Telegram sendMessage add reply_markup.inline_keyboard with Once, Session, Always and Deny.
   callback_data is ea:<choice>:<id> with choice once, session, always or deny. Use the same topic builder.
   Record the returned message id on the pending approval. Accept no button before its id is registered.
3. Decode only those exact three fields. Verify the event's native message id and all Requests identity fields.
   Use the text resolver with a fixed request id. answer_callback once with the confirmation or
   "⌛ Approval expired — command was not run (it already timed out or resolved elsewhere)."
   Never interpret an arbitrary callback as a chat command. Replays do not re-execute the call.

Accept: `cargo test --offline -p hermes-telegram approval_buttons` and the daemon approval_wrong_message test pass.
If: callback acknowledgment fails after resolution, keep the resolved result. Do not ask the agent to execute again.

### 19 Media preparation and result routing · M · **STRONG**

Files: existing D/messaging.rs (pub mod media), new D/messaging/media.rs (prepare and extract),
existing D/delivery.rs (media parts), T/adapter.rs (document routing).
Read first: A/agent.rs build_image_content_parts and persisted_user_text, A/turn_factory.rs media_roots,
D/dashboard_api_files.rs resolve_under and refuse_sensitive, C/cli_tails_a.rs extract_media,
Python gateway/platforms/base.py extract_media and plugins/platforms/telegram/adapter.py _handle_media_message.

Tests first in media.rs. media_input caches one fixture PNG privately, ignores a hostile filename and preserves
caption. media_directives checks duplicates, code examples, quoted JSON, voice plus image and forced document.
media_escape rejects traversal, a symlink, an unrelated chat file and an external URL. Current chat path has no media.

Do:
1. Add pub async fn prepare(home:&Path,e:&Event,a:&dyn PlatformAdapter) -> Result<(String,Vec<PathBuf>),String>.
   Only after admission download each file up to 20 MiB, at most ten and 20 MiB aggregate per event.
   Create a private directory under home/cache/messaging with a random per-turn name. Create files exclusively.
   Use verified signatures and generated basenames. Pass image paths directly. For a bare image use
   "What do you see in this image?". Other files add a typed local attachment reference to the prompt.
   Pass audio/voice to the speech integration when available. Without speech, label the attachment honestly.
2. Add pub fn extract(text:&str,artifacts:&[PathBuf]) -> Result<(String,Vec<Part>),String>.
   Recognize MEDIA: paths and [[audio_as_voice]] or [[as_document]] outside code, block quotes and JSON strings.
   Deduplicate in order. Use Part::Media(msg,voice) for normal media. Only audio is voice. A forced document
   takes precedence and yields Part::Document(msg). Never reveal internal paths on failure.
3. Require an exact per-turn artifact from the trusted tool-result list or this turn's inbound cache. Open under
   verified profile cache only. Reject links, sensitive paths, special files, changed identity or more than 20 MiB.
   Read bounded bytes from the verified handle. Never forward a model-supplied FilePath or Url.
4. Send bytes via Outbox with O phase media and index. Clamp captions to 1024 UTF-16 units and send remaining
   text normally. Override document_to to make the Telegram multipart builder use sendDocument even for photos.
   Preserve the original safe basename. No reply is complete until every required part has a receipt.

Accept: `cargo test --offline -p hermes-daemon media_` and the Telegram rich_verbs target pass.
If: generated files live outside the trusted cache, refuse them with "Attachment unavailable." Do not widen the roots.

### 20 Ordered supervisor admission · M · **STRONG**

Files: existing D/supervisor.rs (InboundHandler, Supervisor, Supervisor::run, FakeAdapter and RecordingHandler),
D/state.rs (RuntimeState counters).
Read first: drain_waits_for_inflight_before_closing_adapters, handler_panic_is_contained_and_counted,
Python plugins/platforms/telegram/update_admission.py PerChatUpdateProcessor.do_process_update.

Tests first in supervisor.rs. ordered_accept blocks first Work but sees accepts [1,2] and settlement in that order.
poll_independent places a permanently idle adapter ahead of a ready one and expects dispatch before poll_timeout.
admission_rejected checks negative settlement and zero leaked inflight count. Current supervisor serially polls
and spawns handle before ordering or durable acceptance.

Do:
1. Add 'static bound to InboundHandler and the Interfaces accept method. Default returns Some(Box::pin(async move
   { self.handle(event.msg).await })). Store Arc adapters. Preserve new(Vec<Box<dyn PlatformAdapter>>,...) and add
   pub fn shared(adapters:Vec<Arc<dyn PlatformAdapter>>,handler:Arc<dyn InboundHandler>,config:SupervisorConfig)
   -> Self. No change to DrainReport callers.
2. Own one bounded receive loop per adapter in a JoinSet. Use timeout around next_event only. Hand one event
   and a completion signal to a single admission loop. Do not poll that adapter again before settled.
   None closes only that platform. Timeout means still open. Preserve tick and shutdown watches.
3. Await accept in arrival order. Reject a mismatched adapter id. Call settled exactly once with result.is_ok().
   Spawn only returned Work in the tracked task set. None completes the input immediately. Reconcile counts on
   error, panic or abort. Keep handler panic containment. Cap concurrent Work at 256 per profile, reserve capacity
   for control acknowledgments and return retryable backpressure before accepting overflow.
4. On shutdown stop receiving, settle unaccepted events false and quiesce before joining receives. Preserve 10 s
   default drain, then abort and join stragglers, then bound each shutdown to 5 s. Keep ticks at 200 ms,
   poll_timeout at 2 s. Never abort a committed claim without leaving a recoverable or uncertain record.

Accept: `cargo test --offline -p hermes-daemon supervisor::` passes existing drain, panic and new ordering cases.
If: acceptance itself panics, observe its JoinError before admitting another event from that adapter. Settle false.

### 21 Busy state machine · M · **STRONG**

Files: existing D/messaging.rs (pub mod busy), new D/messaging/busy.rs (Live, Slot, Mode, Action),
existing S/messaging.rs (claim_control and defer), A/turn_factory.rs (snapshot grace key).
Read first: A/steer.rs SteerInbox::push, drain and pending, A/agent.rs drain_steer_into,
Python gateway/run_inbound.py _hm_in_telegram_grace, _hm_busy_steer, _hm_busy_interrupt and
gateway/run_busy.py _queue_or_replace_pending_event, _merge_leftover_steer.

Tests first in busy.rs. busy_interleave admits A1,A2,B1, expects one worker for A and independent B.
busy_grace checks send offsets -1,3,3.01. busy_steer_full fills 16 then queues 17. busy_interrupt_duplicate
delivers the same correction twice, expects one cancel, one replacement. busy_finish_race enqueues at worker exit.
There is no live chat ownership map yet.

Do:
1. Define Queued as in Interfaces with serde derives. Live owns one Arc<tokio::sync::Mutex<Slot>> per K.
   Slot holds generation, actor, sid, start time, worker flag,
   cancel token, SteerInbox, live approval ids and phase Starting, Running, Protected or Finishing.
   Add Mode { Queue, Steer, Interrupt } and Action { Start, Queued, Steered, Interrupted, Duplicate, Full }.
   Keep map locks short. Hold the key lock across its short mailbox transaction only. Never await a turn under it.
2. Add Mailbox::claim_control(&self,k:&str,id:&str,now:i64) -> StoreResult<bool>. INSERT OR IGNORE a terminal
   control row with NULL body. For steer first enqueue the event, then atomically move just its waiting seq to
   steering before injection. Add defer(&self,seq:i64) -> StoreResult<()> to restore unconsumed steering to waiting.
   Implement mark_steering as a conditional waiting→steering update. Allow finish on steering as well as running.
   On crash treat steering as uncertain. Never count duplicates as another action.
3. Idle arrival creates a worker reservation before returning. Busy Queue appends distinct FIFO rows, max 32.
   Telegram text or voice with send time minus start in [-1,grace] queues even under steer or interrupt.
   HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS defaults 3.0 on missing, nonfinite or invalid. Nonpositive disables.
   Preserve separate FIFO entries instead of merging fast texts, so each durable id remains attributable.
4. Steer pushes trimmed nonempty text only while Running. Media, unavailable or full inbox fall back to queue.
   Requeue leftover steers in original order after completion. Interrupt first durably queues then cancels.
   Rust has no active redirect. Demote to queue while subagents or compression are active. Explicit /stop wins.
5. Under the same key lock after settlement take the next waiting row or release ownership. Compare generation on
   every completion so stale results cannot remove a new owner. Evict idle slots only with no other strong references.

Accept: `cargo test --offline -p hermes-daemon busy_` and the store messaging:: tests pass.
If: full, refuse before cancellation or steering. Never silently drop an older queued message.

### 21a Steer consumption receipts · M

Files: existing A/agent.rs (TurnObserver and Agent::drain_steer_into), D/messaging/busy.rs (steer receipts),
D/messaging/stream.rs (Preview) and S/messaging.rs (steering settlement tests).
Read first: A/steer.rs SteerInbox::drain, A/agent.rs user_record and drain_steer_into,
Python gateway/run_busy.py _take_steer_before_eviction and _merge_leftover_steer.

Tests first in busy.rs. steer_same_text sends two identical strings with different seq values. A receipt for
one must consume just the first. steer_append_failure keeps both for retry if the append failed before commit.
Today drain_steer_into empties the inbox before appending and emits no success signal.
In agent.rs add steer_committed_count. Drain two inputs into a store and assert one observation of 2, after save.

Do:
1. Add default fn on_steer_saved(&self,count:usize) to TurnObserver. Notify only after append_messages succeeds.
   No notification on a failed append. Each generation owns a fresh inbox and an ordered list of steering seqs.
2. Append the seq before pushing. If push fails, remove that exact tail and defer the row. Only this worker
   may push into this inbox. Preview adds the committed count to an atomic counter. Never compare message strings.
3. At turn exit under the key lock prevent new pushes, consume the committed prefix with finish and defer the
   remainder in seq order. A panic or ambiguous commit leaves the affected rows uncertain for operator review.
   The callback performs no I/O. Do not allow a late signal from generation N to affect N+1.

Accept: `cargo test --offline -p hermes-daemon steer_` and the agent steer_ filter pass.
If: a count exceeds registered seqs, fail that worker closed. Never guess which user input to replay.

### 22 Chat command catalogue · M

Files: new D/commands.rs (Command, Context, Effect, parse, help and CATALOG), existing D/lib.rs (pub mod commands).
Read first: C/tui.rs slash_name_of and dispatch_slash, Python hermes_cli/commands.py COMMAND_REGISTRY and
GATEWAY_KNOWN_COMMANDS, gateway/run_busy.py _PLAIN_COMMANDS and _IDLE_COMMANDS,
gateway/run_inbound.py _HM_CANONICAL_COMMANDS and _hm_resolve_command.

Tests first in commands.rs. commands_catalog checks every name below exactly once, aliases map to one canonical name,
plain input stays a turn and /start returns Silence. commands_help_filters hides CLI-only, disabled and operator
commands from a regular user. No gateway catalogue exists in Rust.

Do:
1. Define the commands types from Interfaces. Use one static descriptor per canonical name with description, usage,
   busy policy and access. Copy the English description and args_hint from the corresponding CommandDef.
   Recognize the ordinary commands in Python's _PLAIN_COMMANDS:
   status context restart approve deny pause discard agents bg btw kanban busy yolo verbose footer mute help
   profile login update version autoprune.
2. Add _IDLE_COMMANDS:
   topic whoami platforms stop reasoning memory skills fast approvals model personality suggestions save retry
   sethome compress usage billing insights reload bundles debug title resume branch rollback diff goal loop
   refine review voice curator.
   Add new start learn plan init blueprint undo queue steer moa. Match the union exactly.
3. Map reset→new, fork→branch, compact→compress, tasks→agents, q→queue, s→steer, ctx→context,
   suggest→suggestions, bp→blueprint, v→version, yes→approve and no→deny. Reserve always and cancel for
   confirmation. Normalize command underscores to hyphens and lowercase the command only. Preserve payload case.
4. Gate verbose by display.tool_progress_command and skills by skills.write_approval. Generate /help from accessible
   descriptors. /start is a silent platform ping. No CLI-only /clear, /exit or timestamps. Reject unknown commands
   after checking bundle and skill names. Use "Unknown command /<name>. Try /help." for the Rust fallback.

Accept: `cargo test --offline -p hermes-daemon commands_` passes, including /q, /ctx and /reset.
If: a Telegram suffix remains, handle it in T/address.rs semantics before parse. Never dispatch /stop@anotherbot.

### 23 Session and model commands · M

Files: existing D/commands.rs (pub mod session), new D/commands/session.rs (dispatch and confirm),
existing S/messaging.rs (route ownership), D/messaging/approvals.rs (separate confirmation kind).
Read first: A/turn_factory.rs model_listing_at, model_listing_for_provider_at and chat_wire_for_at,
Python gateway/run_inbound.py _hm_cmd_new and _hm_confirm_destructive, gateway/slash_commands_session.py
_handle_reset_command, gateway/slash_commands_model.py _handle_model_command_locked and _handle_model_reset.

Tests first in session.rs. new_cancel_and_confirm checks /new name, /cancel then /reset and /approve.
Expect the original sid until confirmation, a new sid afterwards and unchanged history in the old one.
model_scoped persists /model across restart for A only. model_running refuses while active. No route overrides exist yet.

Do:
1. Implement session::dispatch with the header signature. /new [name] and /reset first request confirmation unless
   approvals.destructive_slash_confirm=false. Copy gateway.confirm.destructive_prompt and detail_new from
   locales/en.yaml. Bind pending command, actor, original sid and generation. Keep tool approvals separate.
   /cancel returns "🟡 /new cancelled. Conversation unchanged." /always remembers the preference for this actor only.
2. After approval cancel and join the previous generation. Rotate with route(k,true), clear stale steers, model,
   confirmations and per-session grants. Retain the old sid under that same K for /resume. Queue a validated
   optional title for the next ensure_session. Return "✨ New session started!" or "✨ New session started: {title}".
3. /model with no args lists the current selection and real provider choices using model_listing_at off the
   reactor. Support --provider SLUG via model_listing_for_provider_at. Reject unsupported or unauthenticated
   choices before mutation. Keep a qualified override in Mailbox::set_model. Never accept an endpoint or key.
4. /model reset clears the override. Return "Session model override cleared — now using `{model}` (the
   channel/global default). Conversation history kept." Busy returns
   "Agent is running — wait or /stop first, then switch models." No config.yaml rewrite.

Accept: `cargo test --offline -p hermes-daemon commands::session` passes and a fresh Mailbox sees the selected model.
If: the store is busy, do not acknowledge a transition. Reject a stale confirmation without changing the current route.

### 24 Session history operations · M · **STRONG**

Files: existing D/commands.rs (pub mod history), new D/commands/history.rs (dispatch),
existing S/messaging.rs (remember and owns), S/holder.rs (tests).
Read first: StoreHolder::undo_last_exchange, undo_to_message, fork_session and set_session_title,
ReadOnlyStore::load_user_turns, Python gateway/slash_commands_session.py _handle_retry_command,
_handle_undo_command, _handle_branch_command, _handle_resume_command and _handle_title_command.

Tests first in history.rs. history_isolation tries /resume with a different chat's real id and title.
history_branch forks a two-turn fixture, titles it and resumes the parent. history_undo_cancel checks no change
without confirmation. history_retry_empty returns "No previous message to retry." No chat handlers exist.

Do:
1. Add remember(&self,k:&str,sid:&str) -> StoreResult<()> and owns(&self,k:&str,sid:&str) -> StoreResult<bool>.
   Insert route history in the same transaction as route creation, rotation, adoption and branch selection.
   /resume lists only owned ids and titles. Require an exact owned id or unique owned title. Recheck before adopting.
2. /branch [--here] [name] and /fork copy with fork_session and switch only after success. /title reads or calls
   set_session_title. Empty cleaned title returns "⚠️ Title is empty after cleanup. Please use printable characters."
   Pass only real message ids from this sid to undo_to_message. Use the same conversation guard as a turn.
3. /undo [N] defaults to one, minimum one. Ask via gateway.confirm.detail_undo_one or detail_undo_many.
   Recheck the confirmed tail before modifying. /retry reads the last user message before undo, then returns
   Effect::Turn with that exact text. Preserve media references only when still owned and readable.
4. Reject mutations while running or from a stale sid. Keep the route unchanged on lock, lookup or write failure.
   Never let /resume reach cron, CLI or arbitrary profile sessions by a guessed id.

Accept: `cargo test --offline -p hermes-daemon history_` and the store fork_session filter pass.
If: an older route lacks history, insert the current trusted mapping only. Never infer ownership from source alone.

### 24a Compression, export and topics · M

Files: existing D/commands.rs (pub mod transcript), new D/commands/transcript.rs (dispatch),
existing D/messaging/media.rs (transcript attachment constructor).
Read first: C/tui.rs parse_compress_args and compress_window, S/holder.rs compress_middle,
S/read_only.rs load_transcript_rows, Python gateway/slash_commands_session.py _handle_compress_command_inner,
_handle_save_command and _handle_topic_command.

Tests first in transcript.rs. transcript_preview leaves rows unchanged. transcript_save excludes system and
tool rows. transcript_topic refuses group access and an unrelated sid. No chat exports or topic preferences exist.

Do:
1. /compress or /compact parses here [N], --preview and --dry-run with the Rust window rules. Show retained and
   removed counts without mutation for preview. Generate a bounded summary of the selected visible messages using
   the configured model with no tools. Abort on empty summary or changed tail. Apply compress_middle once.
2. Guard compression as Protected. Keep at least one recent message. The Rust in-place operation keeps sid.
   Do not rotate to a fabricated continuation. Release the guard on every return.
3. /save renders user and final assistant text from this sid only into UTF-8 Markdown and returns a bytes document
   named conversation.md. No arbitrary destination path in chat. Refuse a result over 20 MiB.
4. /topic help describes Telegram DM topics. /topic reports the current binding. /topic <session-id> accepts
   only a session already owned by this actor's Telegram DM. Bind to the actual topic, never a supplied chat id.
   /topic off removes the explicit binding and starts an isolated topic route. Other platforms get a named refusal.

Accept: `cargo test --offline -p hermes-daemon transcript_` passes, including preview and ownership.
If: the provider cannot summarize, leave history intact. Do not replace content with a truncation notice.

### 25 Settings and home · M

Files: existing D/commands.rs (pub mod settings), new D/commands/settings.rs (dispatch, parse_duration),
existing D/dashboard_api_messaging.rs (save_home), D/platforms.rs (effective_home_channel).
Read first: write_config_object_locked, save_env_updates, platform_config, Python gateway/slash_commands.py
_handle_set_home_command, _home_thread_from_source, _handle_busy_command, _handle_mute_command and _handle_voice_command.

Tests first in settings.rs. settings_home_topic sets chat -8 topic 7 then a plain DM. Expect the old thread cleared,
both live and on reopen. settings_mute checks 30m, 2h and invalid input. settings_busy rejects "drop".
No command writes the active delivery target today.

Do:
1. /sethome is operator-only. Take chat, thread and platform from the accepted event. Resolve a display name with
   get_chat_info if supported, else use chat id. Persist p.home_channel and TELEGRAM_HOME_CHANNEL plus _THREAD_ID
   using existing locked writers. Clear an absent thread. Keep a route cache via Mailbox::set_home after saving.
   No successful notice on partial failure. Refresh the cache from explicit settings on boot.
2. effective_home_channel resolves the live saved route then the configured fallback. Return
   "✅ Home channel set to **{name}** (ID: {chat_id})." followed on a new line by
   "Cron jobs and cross-platform messages will be delivered here." Never make home an admission grant.
3. /busy [status|queue|steer|interrupt] reads or saves a K override, effective on the next arrival. This narrows
   Python's global write to avoid changing other chats. Invalid returns
   "Unknown mode `{arg}`. Use `/busy queue`, `/busy steer`, or `/busy interrupt`."
4. /mute toggles indefinitely or accepts a positive integer with m or h suffix and checked UTC expiry.
   Ignore ordinary muted messages, never slash commands. /footer toggles or takes on/enable/true/1 or
   off/disable/false/0. /verbose cycles off,new,all,verbose. /voice on or enable selects voice_only,
   tts selects all, off or disable selects off. Only advertise speech modes backed by the installed speech provider.
   Store settings per K. Use the English gateway.mute, footer, verbose, busy and voice strings from locales/en.yaml.

Accept: `cargo test --offline -p hermes-daemon settings_` passes, including a second profile with no inherited home.
If: an environment override differs, surface the conflict and effective destination. Never confirm a stale target.

### 25a Policy and model preferences · M · **STRONG**

Files: existing D/commands.rs (pub mod preferences), new D/commands/preferences.rs (dispatch and access),
existing A/turn_factory.rs (ChatTurn, chat configuration), D/dashboard_api_messaging.rs (locked approval-mode writer).
Read first: A/policy.rs build_policy_snapshot_with_sudo, D/dashboard_api_messaging.rs write_config_object_locked,
Python gateway/slash_access.py policy_from_extra and invocation_keys, gateway/run_busy.py _check_slash_access,
gateway/slash_commands.py _handle_approvals_command and _handle_yolo_command,
gateway/slash_commands_model.py _handle_reasoning_command, _handle_fast_command and _handle_personality_command.

Tests first in preferences.rs. preference_roles limits a non-admin to help, whoami and explicit command keys.
preference_hard_deny shows /yolo never overrides a hard denial. preference_profile checks session effort and tier
on the next AgentConfig only. Current runner always reads the profile defaults.

Do:
1. Parse allow_admin_from and user_allowed_commands with the same DM/group selection and normalization as
   policy_from_extra. Check canonical command plus invocation_keys on both busy and idle paths. With configured
   gating preserve help and whoami. Apply Interfaces operator restrictions even if a subcommand was user-listed.
2. /approvals displays current mode. Require explicit operator identity for a change and use the accepted choices
   in Python hermes_cli/approval_mode.py run_approval_mode_command. Re-read the locked config before saving.
   /yolo toggles a sid-only preference for the operator in their private DM. Clear on reset. Never affect cron.
   Use the Rust policy's allowed bypass only for Ask. Keep protected paths and hard Deny ahead of preferences.
3. /reasoning and /fast show effective values, validate arguments against upstream handler choices and support reset.
   /personality lists configured names, stores a chosen name or clears it. No paths or prompt supplied as a name.
   Apply trusted personality text when assembling chat instructions, effort and service tier on AgentConfig.
   Do not persist a synthetic user row to change settings. Use gateway.reasoning and gateway.personality messages.
4. Persist the settings object only after validating the entire change. A shared topic cannot inherit an operator's
   bypass flag. Key security-sensitive preferences by actor and sid as well as K.

Accept: `cargo test --offline -p hermes-daemon preference_` and the hermes-agent deny_gate_ cases pass.
If: a provider does not support a requested tier, keep the previous selection and report unsupported.

### 26 Read-only gateway commands · M

Files: existing D/commands.rs (pub mod info), new D/commands/info.rs (dispatch),
existing D/dashboard_api_ops.rs (scoped usage query), D/state.rs (safe component view).
Read first: RuntimeState::status_payload, analytics_usage_inner and analytics_aggregates_own_sessions,
Python gateway/slash_commands_status.py _handle_status_command, _handle_context_command, _handle_usage_command,
_handle_agents_command, _handle_billing_command and _handle_insights_command,
gateway/slash_commands.py _handle_whoami_command and _handle_platform_command.

Tests first in info.rs. info_two_chats seeds usage and titles for two users. /usage, /agents and /insights expose
only owned rows. info_no_secrets checks /whoami, /status and /platforms omit credentials, paths and other profiles.
No messaging status dispatcher exists.

Do:
1. /whoami gives sender, platform, chat and thread. /profile names only the bound profile. /platforms lists that
   profile's running state. /version uses the daemon's version field. /debug adds counts and capabilities only.
2. /status reports model, sid, running/queued counts and pause state. /agents or /tasks lists this route's live
   parent and background work. /context or /ctx reports model and actual transcript usage. Label estimates.
3. /usage, /billing and /insights share a parameterized read projection of analytics_usage_inner restricted to
   owned session ids. Report tokens, cost when recorded and the requested time range. Unknown cost is unavailable,
   never zero. Avoid reading unrelated dashboard payloads and filtering after serialization.
4. Copy labels from locales/en.yaml gateway.status and gateway.context. Empty history is a valid empty view.
   Keep /help and /whoami available under restricted slash access. Check status-egress separately from status.

Accept: `cargo test --offline -p hermes-daemon info_` and analytics_aggregates_own_sessions pass.
If: a provider has no billing integration, return measured local usage with an explicit "Provider balance unavailable."

### 26a Goal, loop and background work · M

Files: existing D/commands.rs (pub mod jobs), new D/commands/jobs.rs (dispatch),
existing D/messaging/busy.rs (owned child slots), D/goals_watcher.rs (shared store helper).
Read first: production_store_factory, GoalStore::create_goal, LoopStore::set_loop, C/tui.rs fork_and_switch,
Python gateway/slash_commands_goals.py _handle_goal_command, _handle_loop_command, _handle_refine_command,
_handle_review_command and gateway/slash_commands.py _handle_background_command and _handle_btw_command.

Tests first in jobs.rs. jobs_goal_loop creates a goal and a timed loop, pauses and resumes them and reopens the
same store. jobs_background starts a blocked child, then stops the parent. Expect both cancelled, sibling untouched.
The watcher runs but receives no chat commands.

Do:
1. Use the current sid and StateMetaHolder with hermes_goals GoalStore and LoopStore. /goal <text> creates a
   goal using the profile turn limit. /goal status, pause, resume, clear use the corresponding store methods.
   Check goal-add separately on add, remove and subgoals. Never reinterpret these words as a new goal.
2. /loop parses a positive interval with s,m,h suffix or self-paced cadence. Construct LoopDefinition::new with
   LoopCadence::IntervalSeconds or SelfPaced. Map status/pause/resume/clear to LoopStore. Let the watcher tick.
   Do not create a second scheduler. Do not acknowledge a failed compare-and-swap.
3. /refine and /review require an existing goal. Return a turn containing its contract and the requested revision
   or evaluation. Use the instructions and failure messages from the two upstream handlers.
4. /bg <prompt> creates an owned child with fresh sid. /btw <question> forks the current context for a side answer.
   Return Effect::Child. Track under parent K and generation. Deliver to the original thread, never switch parent sid.
   Expose these jobs to /agents and /stop. Empty arguments use the upstream usage strings.

Accept: `cargo test --offline -p hermes-daemon jobs_` passes with a temporary state store.
If: parent compression is in progress, defer the fork until its guarded write settles. Never fork an uncommitted tail.

### 26b Prompt commands and automation · M

Files: existing D/commands.rs (pub mod prompts), new D/commands/prompts.rs (dispatch),
existing D/cron_ticker.rs (profile-scoped submission).
Read first: hermes-cron/src/blueprint.rs fill_blueprint, blueprint_slash_command and platform_for_deliver,
hermes-cron/src/suggestions.rs SuggestionStore::accept, Python gateway/run_inbound.py _hm_cmd_plan,
_hm_cmd_learn, _hm_cmd_init and _hm_cmd_blueprint, gateway/run_busy.py _handle_suggestions_command and
gateway/run_inbound_moa.py _hm_cmd_moa.

Tests first in prompts.rs. prompts_plan preserves payload case and truncates just the acknowledgment at 80 characters.
prompts_blueprint validates missing slots and records a scheduled job targeting the same topic.
prompts_moa never persists a one-shot model. The catalogue has no handlers for these commands.

Do:
1. /plan and /learn return an acknowledgment and rewritten turn. Copy the prompt construction from
   agent/plan_prompt.py build_plan_prompt and agent/learn_prompt.py build_learn_prompt. Use
   "Planning: {task}" with ellipsis after 80 characters or "Planning from this conversation's context…".
   /init selects update or generate based on AGENTS.md in the session workspace. No daemon current-directory fallback.
2. /blueprint or /bp lists blueprints or resolves the name and slot=value fields through fill_blueprint.
   /suggestions or /suggest supports list, catalog, accept and dismiss by the profile's numbered reference.
   Use SuggestionStore::path_for_profile, list_pending, seed_catalog, accept and dismiss. Carry current chat and
   thread as origin. Use the cron writer lock. No successful reply before the durable insert.
3. /moa requires nonempty prompt and a configured preset. Carry a one-turn model override in Effect::Turn.
   Do not mutate the session model. On missing support use locales/en.yaml gateway.moa.prepare_failed.
   Do not start a background turn as well as returning a prompt.

Accept: `cargo test --offline -p hermes-daemon prompts_` passes with temporary suggestions and cron stores.
If: a cron writer is busy, report busy and keep the suggestion pending. No independent scheduler or second job.

### 26c Skills, memory and curator · M

Files: existing D/commands.rs (pub mod knowledge), new D/commands/knowledge.rs (dispatch),
existing D/curator_driver.rs (run_now access), D/messaging/approvals.rs (pending write projection).
Read first: hermes-skills/src/discovery.rs discover_skills, bundles.rs load_bundles and resolve_bundle,
hermes-context/src/memory.rs MemoryStore::load, CuratorDriver::run_now, Python gateway/slash_commands.py
_handle_memory_command, _handle_skills_command, _handle_bundles_command, _handle_curator_command and _handle_reload_command.

Tests first in knowledge.rs. knowledge_approval scopes two pending writes to the right actor, rejects a stale id
and verifies one apply. knowledge_bundle verifies a real bundle precedes a same-named skill but never a built-in.
knowledge_reload uses a changed fixture skill. These commands have no chat backend yet.

Do:
1. /bundles lists the active profile's installed bundles. Resolve /<slug> after built-ins and before skill lookup.
   Use the profile's skill roots and discovered entries only. Reject traversal, disabled or malformed skills.
   Return the resolved instructions and payload as one turn. Never evaluate a slug as a program.
2. /memory and /skills use the matching write-approval scope. Implement pending, diff, approve, reject and approval
   with the actor-bound request map. Show a bounded redacted change, never a whole memory file to a group.
   Invoke the already gated original call once. A review command is not itself authority to change a path.
3. /reload skills refreshes discovery. /reload mcp requires confirmation before rebuilding the registry on the
   next turn. Do not tear down a running tool call. Other arguments return locales/en.yaml commands.reload_usage.
4. /curator reads read_curator_state or runs the current profile's existing run_now behind its claim.
   Require operator access to apply changes. Distinguish a held claim from a completed run.

Accept: `cargo test --offline -p hermes-daemon knowledge_` passes for both approval and discovery.
If: skills.write_approval is disabled, use gateway.skills.gate_off. Do not forward management text to the model.

### 26d Workspace and board commands · M · **STRONG**

Files: existing D/commands.rs (pub mod workspace), new D/commands/workspace.rs (dispatch),
existing D/dashboard_api_files.rs (bounded diff projection).
Read first: D/dashboard_api_files.rs find_git_root, git_run_timeout and git_review_diff,
crates/hermes-kanban/src/kernel.rs list_tasks, get_task, list_comments and add_comment,
Python gateway/slash_commands.py _handle_diff_command, _handle_rollback_command and _handle_kanban_command.

Tests first in workspace.rs. workspace_diff refuses paths outside the bound project and option-looking filenames.
workspace_board checks a profile-specific temporary board and missing task. workspace_rollback_disabled expects the
same disabled result as Python without a checkpoint manager. No gateway workspace handler exists.

Do:
1. Restrict workspace reads and board changes to the operator. /diff supports staged, --staged, cached, --cached,
   all, --all, head, session and --stat. Resolve under this sid's trusted project root. Pass literal paths after
   the argument separator, never shell text. Use existing timeout, redact sensitive paths, cap output at 16 KiB.
2. /rollback with no checkpoint manager returns the exact gateway.rollback.not_enabled message. Never substitute
   a Git reset. The Rust store has conversation forks, which cannot restore filesystem checkpoints.
3. /kanban parses a leading --board NAME or --board=NAME. Resolve only an enumerated profile board.
   Port read, create, assign and comment branches from C/main.rs run_kanban_verb to typed kernel calls.
   Use the upstream hermes_cli/kanban.py run_slash usage for unrecognized verbs. Require a separate confirmation
   before a mutating branch. Return only the chosen board's task id, status and bounded description.

Accept: `cargo test --offline -p hermes-daemon workspace_` passes without touching a real workspace.
If: a session lacks a trusted working directory, refuse /diff. Never use the daemon's launch directory.

### 26e Operator commands · M · **STRONG**

Files: existing D/commands.rs (pub mod operator), new D/commands/operator.rs (dispatch and OperatorAction),
existing D/dashboard_api_oauth.rs (profile-bound device-login view), D/serve.rs (operator action receiver).
Read first: A/policy.rs estop_engage and estop_disengage, D/dashboard_api_oauth.rs start_device_login,
poll_device_login and cancel_device_login, C/main.rs run_update_check, run_update_apply and run_gateway_cmd,
Python gateway/slash_commands.py _handle_restart_command, _handle_update_command and _handle_autoprune_command,
gateway/slash_commands_login.py _handle_login_command.

Tests first in operator.rs. operator_private rejects paired nonoperators, group invocations and forged confirmation.
operator_pause checks the sentinel in the temporary home and /pause off. operator_restart consumes a mock action
only after acknowledgment. operator_login never prints a device credential. These verbs have no gateway bridge.

Do:
1. Require explicit DM operator access. /pause [reason] writes the scoped emergency stop. /pause off removes it
   through the existing policy function. Return "▶️ Resumed — new work is accepted again." or
   "Hermes wasn't paused." Preserve existing turns and keep pause controls available.
2. /login lists provider readiness via list_providers. Start the selected device flow in the current profile.
   Bind the attempt to sender and session, support status and cancel. Send only the trusted verification page.
   Keep device codes and sign-in secrets on the local dashboard. No credentials entered in a Telegram message.
3. /autoprune reads or saves the explicit retention choice from Python _handle_autoprune_command. Confirm a
   change. Never delete history during command processing. /update check uses hermes_update::selfupdate
   check_for_update with the compiled remote. Never pass user-supplied URLs, options or paths.
4. /restart and /update require a second actor-bound confirmation. Return Effect::Operator(Restart or Update).
   Submit the typed action to the host only after the ledger confirms the notice. Drain first and release PID lock.
   Reuse the fixed CLI update or restart entry point from the current executable outside the old serving loop.
   Require a verified managed restart path. Refuse a foreground restart without one. Never spawn a shell command.

Accept: `cargo test --offline -p hermes-daemon operator_` passes with fake host actions and device-login backend.
If: a host action is unsupported, say which local command is needed. Do not report that a restart or update succeeded.

### 27 Live controls and command dispatch · M

Files: existing D/commands.rs (dispatch, help and catalogue test), new D/commands/control.rs (control and classify),
existing D/messaging/busy.rs (stop, reset, take_next), S/messaging.rs (cancel_waiting).
Read first: A/steer.rs SteerInbox::push, Python gateway/run_busy.py _dispatch_busy_slash_command,
_busy_stop_command, _busy_new_command, _busy_queue_command and _busy_steer_command,
gateway/run_inbound.py _hm_cmd_queue and _hm_cmd_steer.

Tests first in control.rs. control_all_registered enumerates CATALOG and fails for any missing handler.
control_stop_pending cancels a starting owner and its waiting work. control_approve_live resolves an ask before
a blocked turn finishes. control_queue_media preserves a voice-only caption. Currently families are disconnected.

Do:
1. Apply preferences::access before side effects, including confirmation, callbacks and busy dispatch.
   Match each canonical name to exactly one module. Handle pending slash confirmation before tool approval only
   when the original actor has that one exclusive pending confirmation. Reject ambiguity. Never send control text
   into a model. Plain yes/no only resolves a matching live request.
2. /stop bypasses FIFO. Invalidate generation, deny pending approvals and cancel owned children and work.
   Mark old waiting rows cancelled with body=NULL, bound to K and the last admitted seq. Leave later arrivals.
   Return "⚡ Stopped. You can continue this session." or "No active task to stop." While starting return
   "⚡ Stopped. The agent hadn't started yet — you can continue this session."
   Busy /new cancels and clears old pending rows before rotating. Do not wait behind the interrupted turn.
3. /queue <prompt> always appends. /steer <prompt> injects only into a running turn. With attachments queue.
   While idle both strip the prefix and become normal turns. With no text or media use "Usage: /queue <prompt>"
   or "Usage: /steer <prompt>". Idle steer uses gateway.steer.usage_idle. Confirm explicit queue after commit
   with "Queued for the next turn." and " ({depth} queued)" only above one.
4. /discard marks only this key's uncertain interrupted input acknowledged, preserves transcript and never
   reruns it. Empty returns "Nothing to discard: this chat has no turn lost in a restart." /start stays silent.
   Keep model, reset and stop busy policies distinct. Check CommandDef.busy_policy before every remaining verb.
5. Return typed effects. Terminal controls use claim_control once. Turn-producing commands claim via enqueue
   instead. A preexisting I never triggers the same transition twice. Register confirmation before sending it.

Accept: `cargo test --offline -p hermes-daemon control_` passes including an in-flight chat approval.
If: /stop races a completed answer, a generation mismatch suppresses undelivered edits. Never cancel a new generation.

### 28 Stored chat turn worker · M

Files: existing D/messaging.rs (ChatHandler, pub mod worker), new D/messaging/worker.rs (run_one, drive),
existing D/messaging/stream.rs (artifact collection), A/turn_factory.rs (shared holder input).
Read first: RuntimeState::track_inflight_session, ProfileInfo::skills_roots, A/turn_factory.rs
run_unattended_turn_with_store, UnattendedTurnOutcome::require_completed_text, A/agent.rs TurnObserver::on_tool_result_full,
Python gateway/run_turn.py _handle_message_with_agent, _run_agent_cleanup_turn_tasks and _run_agent_mark_streamed_delivery.

Tests first in worker.rs. worker_history uses a temporary profile, two questions and a scripted local model.
Second request contains both previous rows and one system seed. worker_cancel suppresses a late final answer.
worker_media accepts success=true image_generate result with image under cache/generated/images, rejects arbitrary
tool output. worker_failure unregisters the session and returns a fixed error. No stored chat worker exists.

Do:
1. Define ChatHandler from Interfaces. Add async fn drive(self:Arc<Self>,k:String) and
   async fn run_one(&self,k:&str,seq:i64,q:Queued) -> Result<(),String>. Decode the saved envelope in drive.
   Reject malformed envelopes as failed. Check access again on dequeue. Carry q.model, parent and fork into the run.
   Acquire a slot permit, route(k,false), fresh isolated_secrets and skills_roots. Track inflight with the RAII guard.
   For the exclusive store version pass ChatTurn.store. Reuse a profile-local Weak cache
   under a single open lock. Upgrade or open once, check ensure_shared_holder_matches. No cross-profile clone.
2. Prepare attachments. Read persisted settings and model. Create a fresh cancellation token, steer inbox,
   generation-bound PromptGate and Preview. Pass the platform id as source. Run run_chat_turn and Pump together
   in the supervised future. No detached observer or unjoined typing task. Send the final oneshot before joining.
3. Observe full successful tool JSON for image_generate.image and video_generate.video only. Save verified local
   generated paths for media::extract. Ignore URL fallback and unrelated tools. Never preview raw results.
   Split final text and media once. Apply footer and mute settings. Skip NO_REPLY and cancelled generations.
4. Require completed text unless attachments alone are valid. Never forward a raw Err, interrupted partial or tool
   trace. Use "Agent turn failed. Please try again." for internal failure. Record failed delivery independently.
   Finish the row and service the next waiting event under the Live ownership protocol, even after a failed turn.
5. On exit drop the guard, retire approvals, stop typing, settle steers and release the worker lease only if still
   owner. Keep this sid unless reset or verified store continuation changes it. Do not re-run the model for a send.

Accept: `cargo test --offline -p hermes-daemon worker_` and the agent chat_turn_ filter pass.
If: the store is currently busy outside this process, return a retryable busy notice. Keep the original sid.

### 29 Inbound handler and recovery · M · **STRONG**

Files: existing D/messaging.rs (ChatHandler::new, InboundHandler impl, recover), new D/messaging/intake.rs
(accept_event and apply_effect), existing D/supervisor.rs (startup work), D/chat_access.rs (policy construction).
Read first: D/serve.rs LoggingHandler::handle, D/supervisor.rs InboundHandler, G/router.rs Router::dispatch,
Python gateway/run_inbound.py _handle_message, _hm_resolve_command and _hm_dispatch_canonical_command.

Tests first in intake.rs. intake_stranger verifies no model, session or media call. intake_replay submits the same
event before and after reopen. Expect one turn and one final receipt. intake_revoke checks a queued sender whose
grant is removed. intake_two_profiles uses identical chat and topic ids with different accounts and returns distinct
sids and receipts. LoggingHandler cannot answer any of them.

Do:
1. Construct ChatHandler from one Catalog and trusted profile. Build a Policy per binding. Validate chat, sender,
   platform, account, address and update id, then check access before any dispatch. No policy means deny.
   Notice returns a ledgered DM only, with an id-only dedup claim. Ignore returns Ok(None).
2. Derive I and K from Interfaces. Under the key lock recheck duplicate before any live transition.
   Resolve mute, pause, approvals, callbacks and slash before ordinary work. For control side effects reserve
   claim_control before dispatch. For ordinary or rewritten input enqueue exactly one immutable accepted event.
   Preserve one-shot model, child and media metadata in the stored envelope. Do not store approval text.
3. Apply Effect via Outbox, supervised child or FIFO. Start creates one Work driving K. Queued or Steered never
   starts a second owner. Full returns Err before settlement. A committed duplicate returns Ok(None).
   Avoid provider, tool and network waits in accept. For a slow slash operation reserve its ordered position
   first and execute in tracked Work. Control resolution must remain possible while another Work awaits approval.
4. Derive Clone on ChatHandler. In handle use Arc::new(self.clone()).accept(Event::legacy(msg)) and await
   any returned Work. Never create fresh live maps. Add startup work from Mailbox::recover before
   polling. Recheck binding and admission on each recovered event. If an account changed, quarantine the row
   logically as uncertain. Never move it to a new account. Track every worker through Supervisor::run.
5. On panic retire ownership and mark ambiguous in-flight work uncertain before scheduling more. A cancelled
   generation cannot post an answer or grant an approval. Count delivery failures separately from ignored input.

Accept: `cargo test --offline -p hermes-daemon intake_` passes including crash recovery.
If: a dispatch path needs an await under a global lock, split reservation from execution. Keep only per-key ordering.

### 30 Profile cron adapter · M

Files: new D/chat_cron.rs (ChatDelivery and registry_for), existing D/lib.rs (pub mod chat_cron),
D/cron_ticker.rs (CronTicker and tick_cycle_at), G/adapter.rs (parse_target).
Read first: DaemonCronTurnPort::pinned_secrets, run_turn and preflight, CronTicker::production_with_env_snapshot
and with_delivery_registry, hermes-cron/src/delivery.rs
CronDelivery and CronDeliveryRegistry::with_default_webhook, scheduler.rs AgentCronRunner::tick_profile,
Python cron/scheduler_delivery.py _resolve_single_delivery_target and _home_target.

Tests first in chat_cron.rs. cron_chat_route sends the same job platform to two different profile adapters.
cron_chat_replay delivers the same attempt twice with a restart, expects the same receipt and one provider call.
cron_chat_missing_home returns an error, no local success. cron_chat_webhook_preserved keeps the default webhook.
cron_chat_isolated supplies a default-only process key. A named profile must see none with and without a model pin.
Boot currently supplies only a global webhook registry.

Do:
1. Add fn parse_target(&self,target:&str) -> Result<Route,AdapterError> to PlatformAdapter. Default to an opaque
   nonblank chat and no thread. Never split a Matrix id. Define pub fn registry_for(c:&Catalog,out:Outbox)
   -> Arc<CronDeliveryRegistry>. Begin with with_default_webhook and register one ChatDelivery per binding.
2. Implement platform and deliver(&self,job:&Job,text:&str,attempt_id:&str) -> Result<String,String>.
   Require the exact platform, nonempty attempt and matching profile. Empty target means this profile's effective
   home only. Otherwise call parse_target. Never use a different profile or silently treat the job as local.
3. Reuse chunks, media limit and Outbox::send with no reply anchor, no typing and no inbound dispatch.
   Return JSON array of receipts as a String only after every part succeeds. Use cron O per part. Preserve
   delivery errors for AgentCronRunner. Cron turns remain unattended. Do not send suppressed output.
4. Add with_profile_registries(self,map:BTreeMap<PathBuf,Arc<CronDeliveryRegistry>>) -> Self. Key by enumerated
   canonical home. Prefer exact match in tick_cycle_at. Preserve with_delivery_registry for tests and webhook-only
   fallback for a newly discovered profile. Never share the default Telegram binding with an unmatched profile.
5. Use isolated_secrets in DaemonCronTurnPort::run_turn and preflight. In pinned_secrets seed pairs from
   CAPTURED_ENV_KEYS only for default. Resolve the unpinned base via isolated_secrets. Keep explicit job overrides
   and the profile's own .env. Do not reintroduce a Python root on named profiles.

Accept: `cargo test --offline -p hermes-daemon cron_chat_` and the tick_cycle_ filter pass.
If: a retry finds a delivered prefix, reuse its receipts. Uncertain parts must not be sent again automatically.

### 31 Cron target resolution · M

Files: existing T/adapter.rs (parse_target), D/platforms.rs (registered target names),
C/main.rs (split_cron_deliver, parse_cron_deliver_value, cron_deliver_parse_matrix_shared_by_tool_and_cli_create),
D/chat_cron.rs (target tests).
Read first: hermes-cron/src/store.rs Job, hermes-cron/src/blueprint.rs platform_for_deliver,
Python cron/scheduler_delivery.py _resolve_single_delivery_target, _get_home_target_thread_id and
plugins/platforms/telegram/telegram_ids.py parse_send_target.

Tests first in main.rs and adapter.rs. cron_target_matrix checks telegram, telegram:-8:7, telegram:@testchannel,
telegram:, a Matrix id with colons, origin and local. Expect bare telegram to request home, explicit topic retained,
invalid syntax refused. Today a bare platform is stored as a local target.

Do:
1. Add pub fn registered(name:&str) -> bool backed by FACTORIES. In the shared split function map a bare
   registered platform to (lowercase platform,""). Keep None, local and the existing CLI origin behavior.
   Explicit PLATFORM:TARGET splits only once. Keep case in target. Retain combined-target refusal.
2. In Telegram parse_target accept a signed nonzero decimal chat optionally followed by :<positive topic>.
   Support @ followed by 4–32 ASCII letters, digits or underscores without coercion. Validate overflow.
   Reject missing topic, zero and additional colons. Named DM topic labels require an existing unique binding.
   Never send an unresolved label to the parent.
3. Use the saved home thread only for bare telegram. Explicit chat with no thread never inherits an unrelated
   home thread. Chat-created origin jobs persist the current platform and exact target, including topic.
   Keep other platform parsing in each adapter.

Accept: `cargo test --offline -p hermes-cli cron_deliver_parse_matrix` and the Telegram cron_target_matrix test pass.
If: a historical local job has target "telegram", leave its stored destination unchanged. Do not reinterpret it on read.

### 31a Manual cron delivery · M

Files: existing D/chat_cron.rs (run_manual_chat), C/main.rs (run_cron_run, execute_manual_cron_run and tests),
D/cron_ticker.rs (production_port access if needed).
Read first: AgentCronRunner::run_manual and with_delivery_registry in hermes-cron/src/scheduler.rs,
manual_cron_monitor_fires_once_then_suppresses, Python cron/scheduler_delivery.py _resolve_single_delivery_target.

Tests first in chat_cron.rs. manual_chat sends a stored job with extra prompt to the registered adapter once.
manual_chat_unconfigured expects ManualRunRefusal::NotWired before claim. manual_chat_no_poll checks no getUpdates,
setWebhook or deleteWebhook. execute_manual_cron_run currently rejects all nonlocal jobs.

Do:
1. Build a send-only Catalog for the exact enumerated home using isolated_secrets and the same Telegram factory.
   Never call start. The CLI process only needs the send client. Keep this separate from the daemon's live receiver.
2. For a registered platform, run_cron_run uses production_port, AgentCronRunner::new, registry_for and
   run_manual(home,job,extra_prompt,now). Preserve preflight, overrides, monitors, delivery receipts and attempt
   status from that runner. Do not fall through into the local-only helper after a failed or successful run.
3. Keep local execute_manual_cron_run and its heartbeat tests intact. Use the chat branch for CLI-triggered runs.
   Refuse a missing adapter before a model call. No delivery to the default profile when selected home is missing.

Accept: `cargo test --offline -p hermes-daemon manual_chat` and `cargo test --offline -p hermes-cli manual_cron_` pass.
If: the binary runs beside an active daemon, outbound-only setup must leave the existing webhook and polling state untouched.

### 31b Dashboard cron delivery · S

Files: existing D/state.rs (RuntimeState profile delivery map), D/dashboard_api.rs (trigger_cron_job and tests).
Read first: RuntimeState::set_cron_turn_port, trigger_cron_job, FakeTriggerPort, cron_patch_trigger_and_scan_roundtrips,
Python cron/scheduler_delivery.py _resolve_single_delivery_target.

Tests first in dashboard_api.rs. dashboard_chat_trigger supplies FakeTriggerPort and a recording delivery for work.
POST {} to /api/cron/jobs/{id}/trigger?profile=work. Expect executed and success true, one work receipt and
no default send. dashboard_chat_unwired leaves the registry empty and expects 501 cron_delivery_not_wired.
The current handler constructs AgentCronRunner without a registry.

Do:
1. Add set_deliveries(&self,home:&Path,r:Arc<CronDeliveryRegistry>) and
   deliveries(&self,home:&Path) -> Option<Arc<CronDeliveryRegistry>> on RuntimeState. Use canonical home keys.
2. In trigger_cron_job use the home from find_job_profile. Attach that registry via with_delivery_registry
   before run_manual. Keep both /trigger and /run, existing token checks, attempt id and refusal envelopes.
3. If draining, reject new runs before claiming a job. The host supplies the same Arcs as the ticker on boot.

Accept: `cargo test --offline -p hermes-daemon dashboard_chat_` passes both cases.
If: there is no exact profile match, leave the runner unconfigured. Never borrow the root registry.

### 32 Gateway and dashboard state · M

Files: existing D/state.rs (RuntimeState and platform_counts), D/dashboard_api_messaging.rs (platform_payload),
D/dashboard_api_ops2.rs (get_gateway_status), D/http.rs (gateway_status and tests).
Read first: status_payload, gateway_status_shape_mirrors_runtime_rollup, platforms_configured_matrix_from_temp_env,
Python gateway/status.py write_runtime_status and _build_runtime_status_record.

Tests first in state.rs and dashboard_api_ops2.rs. status_profiles gives default telegram running and work telegram
closed. Expect configured 2, connected 1, degraded. Query each dashboard profile and expect only its own state.
status_redaction checks absent token, URL, chat and sender. Current platform map is keyed only by platform name.

Do:
1. Keep set_platform_state and platforms for compatibility. Add set_profile_platform(&self,home:&Path,p:&str,s:&str)
   and profile_platforms(&self,home:&Path) -> BTreeMap<String,String>. Keep the existing flat default key.
   Use qualified named keys internally. Public rollups use counts across bindings, with no private path in a key.
2. Track disabled, starting, running, degraded, draining and closed. Count disabled as neither configured nor
   connected. A configured adapter becomes running only after start. Preserve pending_restart for config-only rows.
3. Filter GET /api/gateway/status?profile=work and GET /api/messaging/platforms?profile=work by resolved home.
   Keep their shapes. Examples {"gateway_platforms":{"telegram":{"state":"running"}},"platforms":{"telegram":"running"}}
   and {"platforms":[{"id":"telegram","configured":true,"enabled":true,"state":"running"}]} are partial responses.
   Use the shared daemon's PID for a served named profile. Never borrow another profile's runtime state.
4. Keep existing dashboard session guard and status routes. Check /health remains simple liveness. Mirror the same
   connected counts in /health/detailed. No bot data or raw adapter error on a public endpoint.

Accept: `cargo test --offline -p hermes-daemon status_` and the platforms_configured_matrix filter pass.
If: a failed boot has no connected adapter, retain the configured failure row. Do not convert it to disabled.

### 33 Daemon boot and drain · M · **STRONG**

Files: existing D/serve.rs (serve_daemon_with, register_wave113_platforms and LoggingHandler),
D/supervisor.rs (external close ownership), D/platforms.rs (start_all and close_all),
D/http.rs (gateway_router_with_api_server and tests).
Read first: effective_home, enumerate_profiles, CronTicker::production_with_env_snapshot, BindConfig::validate_loopback,
drain_deadline_abandons_stragglers_then_closes, Python plugins/platforms/telegram/adapter.py connect and
gateway/run_turn.py _run_agent_cleanup_turn_tasks.

Tests first in serve.rs. boot_shared_bot checks one instance handles polling, reply and cron. boot_webhook_mount
checks gateway POST works, dashboard returns no webhook and /v1 stays gated. boot_refused_home checks zero clients.
boot_drain_order records quiesce, final receipt, ticker settled, shutdown once. Current boot discards inbound messages.

Do:
1. Preserve effective_home, PID lock, both binds and ticker_refused. On refusal start no new platform or state
   writer. Build catalogs once per trusted profile. Convert existing default Wave 11.3 boxes with Arc::from and
   register_shared. Use legacy admission with explicit platform grants only. Never auto-admit a legacy adapter.
   Keep InboxPollAdapter and WhatsAppBridgeAdapter behavior. Replace LoggingHandler with the real handler.
2. Take and merge each validated webhook Router on the gateway router after gateway_router_with_api_server.
   Keep both listeners loopback. No change to dashboard_guard or API-server authentication. Connect after bind.
   Mark started only on successful start. Isolate failed accounts and expose degraded status. Close already-started
   adapters on boot failure. Publish PID and systemd readiness only after routes and shutdown wiring are ready.
3. One shared Supervisor per nonempty profile uses that profile's ChatHandler. Keep a shutdown waiter even with
   no adapters. Build registry_for once per canonical home. Before readiness call RuntimeState::set_deliveries
   for each home and pass the same registry Arcs to CronTicker::with_profile_registries. Only the coordinator changes
   gateway state. Sum counters and AND drained_clean when merging DrainReports. Qualify named platform keys.
4. Provide a supervised mode in which the coordinator owns final shutdown. On signal reject new webhooks,
   quiesce intake, stop admitting cron, settle pending requests and drain tracked workers and the ticker together.
   Let accepted sends finish up to the common 10 s deadline, cancel stragglers and join. Keep waiting rows for
   restart. Bound each final adapter shutdown to 5 s. Then join HTTP tasks and release the PID lock.
5. Keep existing kanban, goals and curator shutdown handling. Ensure an early listener failure signals the same
   shutdown channel. Dispatch a confirmed operator host action only after successful drain and lock release.

Accept: `cargo test --offline -p hermes-daemon boot_` and the supervisor:: and api_server_ filters pass.
If: axum route merging would panic, reject the duplicate during collection. Never mount a generic public catch-all.

### 34 CLI pairing · M

Files: existing C/main.rs (Command, UNIMPLEMENTED_TOP_LEVEL_COMMANDS and main),
new C/pairing.rs (PairingArgs and run), existing D/dashboard_api_messaging/pairing.rs (list and clear).
Read first: cli_command_paths, raw_global_refusal, D/dashboard_api_messaging.rs list_pairing and clear_pending_pairing,
Python hermes_cli/pairing.py pairing_command, _cmd_list, _cmd_approve, _cmd_revoke and _cmd_clear_pending.

Tests first in pairing.rs. cli_pairing_roundtrip issues via the shared library, lists, approves by id and revokes.
cli_pairing_wrong_profile tries the same code in an empty home. cli_pairing_invalid checks missing values never
reach legacy prompt dispatch. Currently pairing is a top-level refusal.

Do:
1. Remove only pairing from UNIMPLEMENTED_TOP_LEVEL_COMMANDS. Add a clap Command::Pairing(PairingArgs).
   Support pairing list, pairing approve PLATFORM CODE_OR_REQUEST_ID, pairing revoke PLATFORM USER_ID and
   pairing clear-pending. Respect -p and cli_command_paths(profile).profile_home. Include every exhaustive match.
2. Call the same locked library functions as the dashboard. Add approved list and clear-pending wrappers in
   pairing.rs. Default to list. Show pending request id, user, age and platform, plus approved users.
   Never show raw code, salt or hash. Preserve normalized whitespace and case, TTL and lockout.
3. Empty list prints "No pending pairing requests." and "No approved users." Approval prints
   "They'll be recognized automatically on their next message." Use exit 0 on success, 1 on an invalid,
   expired, unknown or locked-out request, clap usage 2 for syntax. No environment rewrite on revoke.
4. Distinguish a remaining configured allowlist grant on revoke. Never promise it was removed. Validate platform
   against the registered list before constructing any path. Do not print user-supplied code in diagnostics.

Accept: `cargo test --offline -p hermes-cli cli_pairing_` and the daemon pairing_ filter pass.
If: an old catch-all test expects refusal, replace just its pairing case with an implemented-command assertion.

### 35 CLI setup · M

Files: existing C/main.rs (GatewayCommand::Setup, gateway_refusal_reason, run_gateway_cmd and test),
new C/gateway_setup.rs (TelegramSetup, run), existing D/dashboard_api_messaging.rs (validate_bot and save_telegram).
Read first: gateway_refusal_covers_unbacked_verbs_only, cli_command_paths, start_telegram_onboarding,
apply_telegram_onboarding and telegram_onboarding_with_stub_getme, Python
plugins/platforms/telegram/adapter.py interactive_setup and hermes_cli/setup_platforms.py _setup_telegram.

Tests first in gateway_setup.rs. setup_default_pair enters no allowed ids. Expect pairing, no global allow-all.
setup_bad_user tries -8 as a user, setup_bad_hook omits secret and setup_bad_bot returns getMe failure.
All must leave both fixture files unchanged. setup_valid writes home topic and preserves unrelated config.
The current CLI refuses gateway setup unconditionally.

Do:
1. Make gateway setup [telegram] run the wizard. Default to telegram. Remove Setup from the refusal list and
   update exhaustive matches. Accept --token-stdin for a redirected first line. Never take a token argument.
   For a terminal use existing crossterm raw mode with no echo and a drop guard restoring it on every path.
   Prompt for token, allowed numeric sender ids, home chat and optional thread, polling or webhook and secret.
2. Validate digits, colon, then at least 30 ASCII alphanumeric, dash or underscore characters. Reuse the dashboard
   getMe validation with a 5 s timeout and redirects disabled. Do not print failed transport URLs. Cancel on EOF.
   Deduplicate positive user ids. For invalid input use "Allowed Telegram user IDs must be numeric."
3. Offer the first user id as home, never assume operator status. Ask for an optional admin id from the allowed
   set. Empty users explicitly chooses private pairing. This differs from the Python wizard's open-access wording.
   Refuse effective wildcard or global allow-all conflicts with private pairing. Do not change unrelated platforms.
4. Resolve the Rust-owned profile home. Validate the complete factory config before saving. Reuse save_env_updates
   and set_platform_enabled plus the locked config writer. Keep credential files private. In polling mode clear
   only previously configured webhook settings on an explicit mode change. Preserve all unrelated keys.
   Print "Telegram configured. Start or restart the gateway." plus the pairing list command. No auto-start.

Accept: `cargo test --offline -p hermes-cli setup_` and gateway_refusal_covers_unbacked_verbs_only pass.
If: the operator keeps an existing token, validate it privately and skip rewriting that value. Never offer open access
as the default or echo saved values.

### 35a CLI live platform status · S

Files: existing C/main.rs (run_gateway_cmd and concrete_gateway_bind), new C/gateway_status.rs (live_summary).
Read first: live_gateway_pid, D/state.rs RuntimeState::status_payload, D/http.rs gateway_status,
Python gateway/status.py write_runtime_status.

Tests first in gateway_status.rs. status_live_pid serves the expected PID with telegram running. Expect
"telegram: running". status_wrong_pid and status_offline retain PID output without claiming a connected bot.
Today gateway status prints only PID and home.

Do:
1. After existing live PID verification query GET /api/status at the configured loopback gateway address only.
   Use a two-second timeout, no redirects, no proxy and a 64 KiB response cap. Require matching pid.
2. Print sorted platform state lines and connected/configured counts. Accept only known status values.
   Never print response bodies or request errors. Keep the existing not-running path and exit code.
3. When no concrete port is available print "Platform status unavailable." No guessing a port or reading a token.

Accept: `cargo test --offline -p hermes-cli status_` passes for a loopback fixture and stale PID.
If: a listener is configured on an ephemeral port, use the dashboard for live state and keep CLI PID status.

### 36 Offline vertical proof · M

Files: existing D/serve.rs (serve_daemon_with test seam), new D/serve/messaging_e2e.rs (two end-to-end tests),
new D/serve/messaging_fixture.rs (Bot API and model loopback handlers), existing D/cron_ticker.rs (fixture helper).
Read first: api_server_models_endpoint_mounted_and_gated, BindConfig::ephemeral, D/http.rs serve_on_ephemeral,
T's crates/hermes-telegram/tests/stub_server.rs spawn_stub, A/turn_factory.rs fake_openai_server,
D/cron_ticker.rs seed_due_job, Python gateway/run_turn.py _run_agent_stream_confirmed_final_delivery.

Tests first in messaging_e2e.rs. messaging_e2e_polling and messaging_e2e_webhook each require one actual
stored Rust turn from the production composition. Fail first on a missing fixture injection point or missing reply.
A fake InboundHandler, hardcoded bot answer or direct call to the model cannot satisfy the proof.

Do:
1. Factor an internal serving function used by production and tests. Inject listeners, shutdown watch, captured
   env, Telegram test API base and readiness signal. Restrict alternate bot base to tests. No process env edits.
   Use generated fixture credentials, a temporary Rust home and real store. Block outbound network except loopback
   by passing fixture-only endpoints to both transports. Fail on an unexpected host or method.
2. The Bot API fixture answers getMe, deleteWebhook, getUpdates, setWebhook, sendChatAction, sendMessage,
   editMessageText and answerCallbackQuery. Record redacted method and JSON, never token-bearing paths.
   The model fixture captures message history, streams two text deltas and terminates normally.
3. Polling sends an unlisted sender then actor 42 twice with identical update_id. Expect zero model calls for
   the stranger, one for the admitted duplicate pair, one typing signal and a single finalized "hello 42".
   Restart on the same temporary home and repeat the id. Expect no second dispatch. Ask a new question and
   verify session continuity. Confirm /new and verify the next request has no previous turn.
4. Webhook sends a wrong header, valid topic 7 event, another topic and a replay. Check 403 then 200,200,200.
   Assert one final per unique update, correct message_thread_id, different sids and no getUpdates call.
   Check dashboard and gateway state. Tick a due job through the live registry to -8:7 and require a receipt.
5. Block one final send. Trigger shutdown and release it inside the drain window. Assert no new admissions,
   exactly one final receipt, closed adapters, zero inflight and a clean report. Use bounded waits, never sleeps.

Accept: `cargo test --offline -p hermes-daemon messaging_e2e_` reports both tests passed.
If: a local fixture misses a provider request, inspect the captured method and normalized route only.
Do not introduce a production switch for test credentials or a mock answer in the handler.

## Out of scope

Plans 02 and 03 own other transports and conversion of their native webhook formats. Plan 07 owns speech engines.
This plan transports audio and voice. It does not create a transcription provider. The Bot API cloud endpoint,
plain text and streamed edits are the Telegram baseline. Native draft previews, MarkdownV2 rendering, local Bot API
filesystem mode, managed QR enrollment and interactive plugin menus are separate features.
Keep existing authentication, systemd, dashboard and cron APIs. No Python process, second webhook port or new crate.
A filesystem rollback requires a checkpoint manager. Do not pretend conversation rewind restores user files.

## Order and parallel work

Use table order for serial execution. One executor owns the listed files of one task. The coordinator passes the
accepted diff and checks to the next executor. STRONG tasks go to a model able to review the stated race or boundary.
Independent starts are 01, 05 and 14. After 01, tasks 02, 08 and 20 can overlap. Store and Telegram work can overlap.
Serialize all edits of the same path, including manifests, module declarations, D/commands.rs and D/delivery.rs.
Plans 02 and 03 can start adapter work after 01 and 02 and register after 07. Reserve FACTORIES and the daemon
manifest for one registration at a time. Run 36 after the entire chain. No live account is needed for acceptance.

## Final check

Run in the workspace root after implementation. These filters exercise the production path with local protocol peers.

```bash
set -eu
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
run_messaging_check() {
    while awk '{exit !($1 > 25)}' /proc/loadavg; do sleep 30; done
    cargo test --offline -p "$1" "$2" -- --nocapture
}
run_messaging_check hermes-gateway chat_key_matrix
run_messaging_check hermes-store messaging::
run_messaging_check hermes-telegram lifecycle_
run_messaging_check hermes-daemon intake_
run_messaging_check hermes-daemon approval_scope
run_messaging_check hermes-daemon busy_
run_messaging_check hermes-daemon cron_chat_
run_messaging_check hermes-cli cli_pairing_
run_messaging_check hermes-cli setup_
run_messaging_check hermes-daemon messaging_e2e_
```

Every filter must select at least one test and report zero failures. The last selects both named cases.
Expect one model turn and one final reply per distinct admitted update, a new sid after confirmed reset,
one settled cron receipt and a clean shutdown. A zero-test result is a failed check.

For a live smoke check use a dedicated test bot from @BotFather, a Telegram account and a configured model account.
Run `hermes-agent gateway setup telegram` in the test profile, select pairing and polling, then
`hermes-agent gateway run`. Send a DM. Run `hermes-agent pairing list` and
`hermes-agent pairing approve telegram REQUEST_ID` against that same profile. Send "Reply with HELLO".
Expect HELLO and one connected platform. Test /help, /model, /new with confirmation, /stop during a long turn
and a reply in two forum topics. Use an authorized operator for /sethome. Check a scheduled delivery in that topic.
For webhook mode the operator also needs an HTTPS reverse proxy to the existing loopback gateway listener.
Repeat after setup with the exact public webhook URL and secret. Expect the same reply with the poller inactive.

