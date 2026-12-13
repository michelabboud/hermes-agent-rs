# Desktop

**Goal.** Connect upstream Electron to one local Rust profile. Create, stream, stop and reopen a durable chat.
Use all eleven `desktop_ui` tools. Opt in to `computer_use`, then see a capture and approve or deny screen input.

**State today.** Verified on Rust `2c2ff29` and Python/Electron `ecd19a0aa5`.
`hermes-tui-gateway::dispatch::dispatch_method` implements a subset of `inventory.rs`.
`server::handle_socket` sends ready and synchronous replies. `AppState::stamp_event` only retains replay events.
`hermes-daemon::dashboard_api_chat::get_ws` authenticates and proxies to `/ws`.
`hermes-desktop-bridge::BridgeRouter` handles typed channels in process and supplies reusable tickets.
`dashboard_api_ext::get_computer_use_status` probes the real binary. The agent registry has neither desktop suite.

**Upstream reference.** Python `tools/computer_use_tool.py`, `tools/computer_use/tool.py::handle_computer_use`,
`cua_backend.py::CuaDriverBackend`, `tools/desktop_ui.py::emit`, `tui_gateway/ws.py::WSTransport`,
`server.py::_emit`, `server_requests.py::send`, `gateway/local_desktop_ui.py::wire`,
and `hermes_cli/web_routers/{status,profiles,sessions}.py`.
Electron `electron/main.ts::freshGatewayWsUrl`, `electron/connection-config.ts::buildGatewayWsUrl`,
`src/api/client.ts`, `src/api/canonical-protocol.ts::CanonicalDesktopProtocol`, and shared
`apps/shared/src/json-rpc-channel.ts::JsonRpcRequestChannel`. Electron subpaths start at `apps/desktop`.

**Threat sketch.**

- Screens and accessibility trees can expose credentials. Keep pixels and typed text out of logs and replays.
- RPC clients can spoof a session, capability flag or reply ID. Bind grants to peer, profile, session and admission.
- Drivers can inherit secrets or lose a reply after acting. Allowlist the environment and never replay input.
- A user can take over a screen while a turn is running. Recheck the lease epoch before any result escapes.
- A preview can contain hostile content. Use the existing renderer's scoped bridge and confine local file paths.

**Decisions.**

- Use Electron's saved URL/token connection first. This leaves the distributed Python launcher, updater and native IPC in
  their existing ownership. Reject an Electron port, a managed Python launch emulation and a replacement renderer.
- Target the legacy session wire dialect with one local Rust profile. Electron remains on that dialect when
  `gateway.ready.payload.session_authority` is absent or false. Reject advertising canonical mutation and reconnect
  support before the corresponding Rust handlers exist.
- Reuse daemon HTTP and the Rust WebSocket proxy. Add a dedicated desktop credential and short-lived internal bridge tickets.
  Reject trusting `desktop_local`, a browser dashboard token or any loopback caller as screen authority.
- Require explicit physical screen opt-in with distinct action and foreground scopes. Reject profile-wide permanent
  grants, unattended auto-approval and shell yolo inheritance. Browser preview tools stay on the renderer's own surface.
- Reuse the Rust MCP transport and an installed driver. Reject shell commands, a Python sidecar and automatic host installs.
  Keep the driver's standard or bounded ceiling. Never promote to unrestricted.
- Activate the one-function upstream patch only if the real Electron upgrade demonstrates the Origin conflict.
  Reject global Origin exceptions and shared credential changes. Owner decisions are unnecessary for this default.

## Interfaces

The driver module owns `ComputerUseCall`, `CuaConfig`, `CuaTransport`, `CuaTarget` and `Capture`. The tool registry owns
`register_computer_use` and `register_desktop_ui_base`. The gateway owns `PeerKind` and `DesktopTurnIo`.
The CLI owns the host adapters. The daemon keeps the existing dashboard token and receives a separate operator token.
Exact cross-task signatures and examples are below. Remaining fields and errors are specified in the owning task.

| Setting | Default and purpose |
| --- | --- |
| `PORT_TUI_WS` | Existing gateway listen/proxy setting. Desktop requires loopback. |
| `HERMES_HOME` | Existing Rust profile root. Both Rust processes use the same root and profile. |
| `HERMES_DESKTOP_REMOTE_URL`, `HERMES_DESKTOP_REMOTE_TOKEN` | Upstream Electron URL/token overrides. Unset. |
| `HERMES_DESKTOP_OPERATOR_TOKEN` | Unset. Dedicated daemon bearer for the local Electron operator. |
| `HERMES_DESKTOP_BRIDGE_KEY` | Unset. Shared daemon/gateway HMAC key. 32 random bytes in hex. |
| `HERMES_DESKTOP_RUST_LOOPBACK` | Unset. E01 patch flag. Applies only to loopback token mode. |
| `HERMES_CUA_DRIVER_CMD` | Existing executable override. Unset uses the driver on PATH. |
| `computer_use.enabled`, `computer_use.allow_aux_vision` | Both false. Explicit opt-in per profile. |
| `display.in_app_tips`, `display.in_app_tours`, `display.message_reactions` | true, true, false. |

**D01 wire and type contracts.**

```rust
pub fn computer_use_spec() -> hermes_contracts::ToolSpec;
pub struct ComputerUseCall { pub action: String, pub args: serde_json::Map<String, serde_json::Value> }
impl ComputerUseCall {
    pub fn parse(args: serde_json::Value) -> Result<Self, serde_json::Value>;
    pub fn approval_scopes(&self) -> Vec<String>;
}
```

**D02 wire and type contracts.**

```rust
pub struct CuaConfig {
    pub backend: String, pub no_overlay: Option<bool>, pub cua_telemetry: bool, pub native_wayland: bool,
    pub permission_mode: String, pub capability_manifest: Option<std::path::PathBuf>,
    pub ax_max_elements: usize, pub max_image_dimension: Option<u32>, pub capture_after_mode: String,
}
impl CuaConfig { pub fn from_config(config: &serde_json::Value) -> Self; }
impl CuaTransport {
    pub async fn open(config: &CuaConfig) -> Result<Self, String>;
    pub async fn call(&self, tool: &str, args: serde_json::Value) -> Result<serde_json::Value, String>;
    pub fn schema(&self, tool: &str) -> Option<serde_json::Value>;
    pub fn generation(&self) -> u64;
    pub async fn close(&self) -> Result<(), String>;
}
```

**D03a wire and type contracts.**

```rust
pub struct CuaTarget {
    pub pid: u64, pub window_id: Option<u64>, pub app: String, pub generation: u64,
    pub tokens: std::collections::BTreeMap<u64, String>,
}
pub struct Capture {
    pub mode: String, pub app: String, pub title: String, pub elements: Vec<serde_json::Value>,
    pub image: Option<Vec<u8>>, pub width: u32, pub height: u32, pub mime: Option<String>,
    pub ax_max_elements: usize, pub note: Option<String>,
}
pub async fn capture(
    driver: &CuaTransport, call: &ComputerUseCall,
) -> Result<(Capture, Option<CuaTarget>), serde_json::Value>;
pub async fn list(driver: &CuaTransport, action: &str) -> Result<serde_json::Value, serde_json::Value>;
```

**D03b wire and type contracts.**

```rust
pub async fn input(
    driver: &CuaTransport, call: &ComputerUseCall, target: &mut Option<CuaTarget>,
) -> Result<serde_json::Value, serde_json::Value>;
pub fn action_payload(action: &str, raw: serde_json::Value) -> serde_json::Value;
```

**D03c wire and type contracts.**

```rust
pub struct CapturePresenter { /* owning profile directory and last target/digest/streak */ }
impl CapturePresenter {
    pub fn new(profile_home: std::path::PathBuf, session_id: &str) -> Self;
    pub async fn present(&mut self, capture: Capture, action: Option<serde_json::Value>) -> serde_json::Value;
    pub fn reset(&mut self);
}
```

**D04 wire and type contracts.**

```rust
#[async_trait::async_trait]
pub trait ComputerUseHost: Send + Sync {
    fn profile_home(&self) -> &std::path::Path;
    fn session_id(&self) -> &str;
    fn seat_id(&self) -> &str;
    fn agent_lease_epoch(&self) -> Result<u64, String>;
    fn prompt(&self) -> &dyn hermes_security::ApprovalPrompt;
}
impl HermesToolRegistry {
    pub fn register_computer_use(
        &self, host: std::sync::Arc<dyn ComputerUseHost>, config: CuaConfig,
    ) -> hermes_contracts::ContractsResult<()>;
}
```

**D05a wire and type contracts.**

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerKind { Legacy, DesktopOperator }
// Internal to server.rs.
async fn handle_socket(state: SharedState, socket: axum::extract::ws::WebSocket, peer: PeerKind);
```

**D06a wire and type contracts.**

```json
{"jsonrpc":"2.0","method":"event","params":{"type":"gateway.ready","payload":{
  "replay_epoch":"epoch","heartbeat":true,"change_events":false,"resumed_handshake":false
}}}
{"jsonrpc":"2.0","id":"r1","method":"prompt.submit","params":{"session_id":"s1","text":"Hello"}}
{"jsonrpc":"2.0","id":"r1","result":{"status":"streaming","session_id":"s1","admission_id":"adm-1"}}
{"jsonrpc":"2.0","method":"event","params":{"type":"message.delta","session_id":"s1","seq":2,
  "payload":{"admission_id":"adm-1","text":"Hello"}}}
```

**D07a wire and type contracts.**

```rust
#[derive(Clone)]
pub struct DesktopTurnIo { /* private session, peer, admission, bounded writer and pending request handles */ }
impl DesktopTurnIo {
    pub fn emit(&self, event: &str, payload: serde_json::Value) -> bool;
    pub async fn ask(&self, method: &str, params: serde_json::Value, timeout: std::time::Duration)
        -> Result<serde_json::Value, RpcError>;
}
```

**D07b wire and type contracts.**

```rust
pub trait DesktopTurnSetup: Send + Sync {
    fn install(&self, registry: &hermes_tools::HermesToolRegistry) -> Result<(), String>;
    fn observer(&self) -> std::sync::Arc<dyn crate::TurnObserver>;
}
```

**D08a wire and type contracts.**

```rust
#[async_trait::async_trait]
pub trait DesktopUi: Send + Sync {
    fn emit(&self, event: &str, payload: serde_json::Value) -> bool;
    async fn ask(&self, method: &str, payload: serde_json::Value, timeout: std::time::Duration)
        -> Result<serde_json::Value, String>;
    fn owns_terminal(&self, process_id: &str) -> bool;
}
impl HermesToolRegistry {
    pub fn register_desktop_ui_base(
        &self, ui: std::sync::Arc<dyn DesktopUi>, config: &serde_json::Value,
    ) -> hermes_contracts::ContractsResult<()>;
}
```

**D08d wire and type contracts.**

```sql
SELECT id FROM messages WHERE session_id=?1 AND role='user' AND active=1
  AND content IS NOT NULL AND TRIM(content)!='' ORDER BY id DESC LIMIT 1 OFFSET ?2;
UPDATE messages SET display_metadata=?1 WHERE id=?2 AND session_id=?3 AND (active=1 OR compacted=1);
```

### Electron call and route comparison

Use `CanonicalDesktopProtocol`, `gateway-event/index.ts`, `SERVER_REQUEST_HANDLERS`, and
`electron/main.ts` remote connection helpers as the caller index. `gateway-event` is below
`src/app/session/hooks/use-message-stream/`. An entry in Rust `inventory.rs` is only a name until dispatched.

| Electron call family | Rust owner and disposition |
| --- | --- |
| `gateway.ping`, `ping`, `client.capabilities`, `runtime.describe` | Gateway partial. D06a, D07a, D09c. |
| `client.hello` / `client.activity` | First partial, second absent. Capability-gate both folded hello and presence. |
| `session.create/list/resume/activate/history/title` | Gateway plus store. Correct legacy projection in D06b. |
| `session.info/status/close`, `prompt.cancel`, `session.interrupt` | Gateway exists. Scope and wire in D06a–b. |
| `prompt.submit`, `session.events.since/stats` | Gateway exists. Live, replay and real responses in D06a and D07b. |
| `approval.respond`, `request.answer`, `clarify.lock/respond` | Gateway SRQ exists. Add peer-safe answering in D07a. |
| `profiles.list` | Inventory only. Serve the selected Rust profile in D09c. |
| `session.mutate`, canonical rewind/branch/steer | Inventory only. Keep session authority off. |
| `commands.catalog`, `complete.slash` | Inventory only. Electron has local built-in discovery fallback. |
| `session.workspace.move`, `projects.*`, `project.*` | Separate project feature. Keep project paging off. |
| `prompt.background/btw`, `session.save/export`, `rollback.list` | Separate turn and session utility features. |
| `config.get/set`, `profiles.configure/describe`, `reload.env` | Use real daemon settings surfaces where routed. |
| `file.attach`, `image.attach/attach_bytes/detach` | Generic composer attachments. Not needed by screen capture. |
| `browser.manage`, `preview.restart`, `process.list/stop`, `cli.exec` | Separate browser and CLI management. |
| `voice.*`, `wake.*`, `vault.*`, `pet.*`, `free_tier.*` | Separate feature protocols. No new advertised support. |
| `handoff.*`, `connection.respond`, `plugins.manage` | Separate connection and plugin operation protocols. |

`gateway.ready` must nest fields inside `params.payload`. `message.start/delta/complete` and tool events must be
live, sequenced, and fenced by admission. A reply for another session or peer grants nothing. Existing replay slices
stay available for reconnect. GUI events are `agent.terminal.output`, `preview.open`, `preview.close`,
`pane.reveal`, `terminal.close`, `tip.show` and `message.reaction`. Renderer requests include
`terminal.read`, `window.read`, `preview.read`,
`preview.act`, `tour`, `theme.apply`, `theme.pick`, and `approval`. D07a and D08 define delivery.
Upstream also handles `clarify`, `secret`, `sudo`, `setup_beat`, device and vault requests. Advertise only live Rust support.
`sessions.changed`, `skin.changed` and other background change notifications are absent. Keep change-events off so
Electron can poll its existing HTTP reads. Never synthesize change notifications or claim delivery on dropped writers.

| HTTP method and route | Rust owner and disposition |
| --- | --- |
| GET `/api/health`, `/api/status`, `/api/auth/me` | Daemon serves these. Preserve token dialect. |
| POST `/api/auth/ws-ticket`, GET `/api/ws` | Daemon serves these. Add operator scope in D05b. |
| GET `/api/auth/providers` | Missing. Add read-only token-mode shape in D09c. |
| GET `/api/profiles`, `/api/profiles/active` | Daemon profile handlers exist. |
| GET `/api/profiles/sessions` | Missing. D09a. Sidebar/pull-request routes already exist. |
| GET `/api/sessions/{id}/timeline` | Named stub. Replace in D09d. |
| GET `/api/sessions/{id}/messages[/around]` | Daemon read handlers exist. D08d adds reaction projection. |
| GET/PATCH/DELETE `/api/sessions/{id}`, GET mutation-snapshot | Daemon handlers exist. Keep existing fences. |
| GET/PATCH `/api/ui-preferences` | Named stubs. D09b. Native Electron can already use its machine store. |
| GET `/api/tools/computer-use/status`, POST `/api/tools/computer-use/permissions/grant` | Existing daemon routes. |
| GET `/api/chat/workspaces`, `/api/fs/default-cwd` | Existing daemon routes. |
| GET `/api/config`, `/api/model/info`, `/api/model/options` | Existing daemon routes. |
| POST `/api/chat/file-upload`, `/api/chat/image-upload` | First real, second stub. Composer media is separate. |
| POST `/api/files/ticket`, GET `/api/files/stream` | Daemon reserves the file streaming routes. Separate transfer. |
| `/api/desktop-plugins/*`, `/api/host-terminal*` | Named stubs. Native Electron IPC supplies the local surfaces. |
| `/api/gateway-connections/*`, `/api/webapp-access/*` | Separate auth and Webapp connection surfaces. |
| `/api/audio/*`, `/api/display/ws`, `/api/cloud/*` | Separate speech, Bot Desktop and cloud service contracts. |

## Tasks

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| D01 | Computer-use schema and preflight | M | — | tools/lib.rs |
| D02 | Private driver transport | M **STRONG** | D01 | tools/mcp_tools.rs |
| D03a | Resolve and capture target | M | D02 | tools/lib.rs |
| D03b | Map input and verify effects | M | D03a | tools/lib.rs |
| D03c | Present capture images and text | M | D03a | tools/lib.rs |
| D04 | Gate and register computer use | M **STRONG** | D03b, D03c | tools/executor.rs |
| D05a | Authenticate gateway peer | S **STRONG** | — | gateway/server.rs |
| D05b | Proxy authenticated desktop | M **STRONG** | D05a | daemon/http.rs, dashboard_api_chat.rs |
| D06a | Live turns and replay | M **STRONG** | D05b | gateway/server.rs, state.rs, dispatch.rs |
| D06b | Durable legacy sessions | M | D06a | gateway/state.rs, dispatch.rs, cli/main.rs |
| D07a | Renderer requests | M **STRONG** | D06b | gateway/state.rs, server.rs, dispatch.rs |
| D07b | Desktop turn adapters | M **STRONG** | D04, D07a | agent/turn_factory.rs, cli/main.rs |
| D07c | Native screenshot results | M | D07b | agent/agent.rs, turn_factory.rs |
| D08t | Scoped agent terminal output | M **STRONG** | D07b | tools/terminal.rs, agent/turn_factory.rs |
| D08a | GUI events and pane reads | M | D08t | tools/lib.rs, cli/tui_desktop.rs |
| D08b | Preview tools | M | D08a | tools/lib.rs, cli/tui_desktop.rs |
| D08c | Tours and theme | M | D08b | tools/lib.rs, cli/tui_desktop.rs |
| D08d | Durable reaction storage | M | D06b | store/holder.rs, read_only.rs, daemon/dashboard_api.rs, cli/main.rs |
| D08e | Reaction tool | S | D08c, D08d | cli/tui_desktop.rs |
| D09a | Aggregate profile sessions | M | — | daemon/dashboard_api.rs, lib.rs |
| D09b | Preferences HTTP | M **STRONG** | D09a | daemon/dashboard_api.rs, dashboard_api_stubs.rs, lib.rs |
| D09c | Truthful profile/readiness metadata | S | D07a, D09b | gateway/dispatch.rs, cli/main.rs, daemon/dashboard_api.rs |
| D09d | Durable prompt timeline | M | D08d, D09c | store/read_only.rs, daemon/dashboard_api.rs |
| E01 | Attach probe and conditional patch | S | D07c, D08e, D09d | Upstream electron/main.ts if needed |

### D01 · Computer-use schema and preflight · M

**Files.** New `crates/hermes-tools/src/computer_use.rs` (`computer_use_spec`, `ComputerUseCall::parse`,
`ComputerUseCall::approval_scopes`). Existing `crates/hermes-tools/src/lib.rs` (export module).

**Read first.** Rust `ToolSpec` in `crates/hermes-contracts/src/tools.rs` and `registry::check_args`.
Python `schema.py::COMPUTER_USE_SCHEMA`, `tool.py::_ACTIONS`, `_reject_unsafe`, `_request_approval`,
`_ACTION_SUGGESTIONS`, `_do_drag`, `_xy`, `_scroll_xy`, and `backend.py::ComputerUseBackend.wait`.
Python computer-use paths in this plan are relative to `tools/computer_use/`.

**Tests first.** In the new module add `schema_matches_action_order`, `foreground_is_a_separate_scope`,
`blocked_shortcut_never_needs_approval`, and `preflight_keeps_nullable_scroll_axis`. Use the schema enum order,
a foreground click with `bring_to_front:true`, `ctrl-alt-delete`, and scroll with `coordinate:[null,100]`.
Expect the two ordered scopes, the hard-block error, and x absent/y equal to 100 respectively. The module is absent today.

**Do.**

1. Copy the Python schema name, description and properties to a `ToolSpec`. Preserve enum order and required `action`.
2. Expose the preflight interface from Interfaces. Trim and lowercase action. Reject missing action with `missing
\`action\``.
   Use Python's unknown-action error and suggestion map. Validate the per-action fields before any approval or spawn.
   Accept the nullable coordinate components used by `_xy` and `_scroll_xy`, while retaining the advertised schema.
   Clamp wait to 0–30 seconds with default 1. Use Python's drag, bad mode, missing value and missing app messages.
3. Copy the hard-blocked key sets and typed-text patterns. Normalize key aliases and both separators before subset matching.
   Refuse persistent raising unless delivery is foreground. Preserve the `bring_to_front_requires_foreground` code.
4. Return no requested scopes for capture, wait and listings. Use `cua:<action>:<mode>` for mutations.
   Append `cua:bring_to_front:<mode>` for persistent raising. Use foreground for `focus_app(raise_window=true)`'s
   second scope, even if the input omitted mode. Rust normalizes that visible action explicitly.

**Accept.** `cargo test -p hermes-tools computer_use::tests` passes the schema and preflight cases.

**If.** If generic validation drops axis nulls before dispatch, keep the existing generic validator semantics. Adjust
the computer-use coordinate schemas to accept integer or null items and add a registry-level regression in the same module.

### D02 · Private driver transport · M **STRONG**

**Files.** Existing `crates/hermes-tools/src/mcp_tools.rs` (`McpClient`, new `CuaTransport`),
`crates/hermes-tools/src/computer_use.rs` (new `CuaConfig`, `CuaTransport` re-export),
and `crates/hermes-tools/src/lib.rs` only if a re-export is needed.

**Read first.** Rust `McpClient::{connect,ensure_conn,call_blocking_deadline}`, `Conn::exchange`, `shutdown_conn`,
`build_child_env`, `read_line_capped`, and `dashboard_api_ext::{cua_driver_binary,get_computer_use_status}`.
Python `cua_backend_driver.py::{resolve_cua_driver_cmd,_resolve_mcp_invocation,_manifest_contract_reason}`,
`cua_backend.py::{_prepare_runtime,_declare_session,stop,cua_driver_child_env,_cua_no_overlay}`,
`cua_backend_session.py::_CuaDriverSession` and `_EmbeddedCuaDaemon` in `cua_backend_daemon.py`.

**Tests first.** In `mcp_tools.rs`, reuse its executable fake fixture pattern. Add `cua_child_starts_and_ends_session`
and `cua_lost_mutation_result_is_never_replayed`. Log method names only. Expect initialize, tools/list, start_session,
one test tool invocation, end_session. Make the fake exit immediately after receiving a click and assert one click,
a result with `outcome_unknown`, and a new generation before another call. There is no private driver client today.

**Do.**

1. Read `computer_use` from the server-owned profile config. Resolve `HERMES_CUA_DRIVER_CMD` ahead of PATH using
   the probe's override semantics. Run `manifest` with a 6s timeout and use Python's 0.20 contract checks.
   Validate its string argument vector. Pin executable resolution to the chosen driver, with the same-file check
   for an absolute alias. Fail with a named unavailable error on a mismatched executable.
2. Use existing bounded MCP framing and handshake. Expose raw result JSON, including `content`, `structuredContent`
   and `isError`. Discover tool schemas before any action. Keep the transport private to the registry's desktop
   session. Use a fresh driver-session UUID for each connection generation.
3. Reuse approved native display variables only (`DISPLAY`, `WAYLAND_DISPLAY`, `XAUTHORITY`, `XDG_RUNTIME_DIR`,
   `XDG_SESSION_TYPE`, `DBUS_SESSION_BUS_ADDRESS`) and the existing MCP environment baseline. Clear inherited
   provider/token variables. Set `CUA_DRIVER_RS_TELEMETRY_ENABLED=0` unless explicitly enabled and only set
   `CUA_DRIVER_RS_ENABLE_WAYLAND=1` when opted in on Linux with a Wayland display.
4. Keep default overlay selection and `start_session`/`end_session` payloads from Python. Set
   `max_image_dimension` when positive. In bounded mode forward the capability manifest to the private
   daemon using Python's serve/proxy arguments. Refuse invalid bounded mode before MCP connect.
   Never attach a bounded session to an existing unverified daemon. Kill/reap only the child this transport owns.
5. Reuse one serialized MCP lane with a 30s call deadline. Preserve the 16 MiB line cap and existing result limits.
   On transport loss, reset target generation. Report `outcome_unknown` for mutations and never replay them.
   Replay at most once only for `_TRANSPORT_REPLAY_SAFE_TOOLS` and only after a new handshake.
   Return raw structured failures. Keep explicit teardown idempotent and keep output/arguments out of logs.

**Accept.** `cargo test -p hermes-tools cua_` passes with fake drivers and no desktop access.

**If.** If the installed driver contract supplies no private bounded launch, return `computer_use backend unavailable`
with the manifest reason. Never substitute standard or unrestricted mode. A missing host binary gets an install hint.

The profile keys are fields of `computer_use`. Defaults in field order are `cua`, auto, false, false,
`standard`, absent, 200, 1456, and `som`. Zero accessibility limit uses the driver default.
Zero image dimension disables the override. Unknown permission mode uses standard. Invalid follow-up mode uses som.

### D03a · Resolve and capture a sticky desktop target · M

**Files.** New `crates/hermes-tools/src/computer_use_capture.rs` (`CuaTarget`, `Capture`, `capture`, `list`).
Existing `crates/hermes-tools/src/lib.rs` (export module).

**Read first.** Rust `vision_analyze::prepare_image` and `hermes_media::vision::probe_image_dimensions).
Python `cua_backend_capture.py::_CaptureMixin::{_resolve_capture_windows,_gws_args,_capture_vision,
_capture_window_state,_capture_full_screen,list_apps,list_windows}`, `_select_capture_target`, and
`cua_backend_parse.py::{_ingest_windows,_parse_elements_from_structured,_parse_elements_from_tree,_is_placeholder_id}`.

**Tests first.** New module tests `capture_uses_exact_non_placeholder_target`, `vision_has_no_elements`,
`capture_rotates_element_tokens`, and `full_screen_never_arms_input`. Fake PID/window 19/42 with a framed
element token. Follow with a capture without token and a full-screen response. Assert exact PID/window arguments,
empty elements in vision, old token removal and no input target for a full-screen result. These APIs are absent.

**Do.**

1. Accept only positive exact IDs. Parse structured windows, excluding the driver UI and placeholder IDs.
   Resolve app name/bundle ID using Python's ordered matches. Follow the Python z-order/exact-target selection.
   If exact resolution cannot enumerate but both IDs were supplied, use that pair. Do not switch to another app
   after explicit target failure. A failed capture clears the target. A successful one replaces the entire snapshot.
2. On som/ax call `get_window_state` with `pid`, `window_id`, injected driver session, and nonzero `max_elements`.
   Ask for `tree_format:"elements"` only when advertised. Prefer structured elements and frames.
   Parse the Python Markdown fallback with zero bounds and no token. In ax mode return no pixels.
3. In vision use advertised `screenshot` (`window_id`, `format:"jpeg"`, `quality:85`) then read-only
   `get_window_state` if pixels are missing. Keep elements empty. Full-screen uses `get_desktop_state`
   without enumerating and returns pixels only. The desktop shell remains a window target.
   Surface empty driver replies as capture errors. The upstream CLI refetch would leave the private transport.
4. Parse data with existing MIME/dimension helpers on decoded bytes, never from a driver-supplied path. Limit
   token lifetime to the target and driver generation. Return the Python listing shapes `{apps,count}` or `{windows,count}`.

**Accept.** `cargo test -p hermes-tools computer_use_capture` passes on a fake stdio driver.

**If.** If screen scope would require changing driver config, do the Python get/set/restore sequence under the same
host lock and fail closed if restore fails. Drop that driver session to avoid retaining a widened capture scope.

### D03b · Map input and verify effects · M

**Files.** New `crates/hermes-tools/src/computer_use_input.rs` (`input`, `action_payload`).
Existing `crates/hermes-tools/src/lib.rs` (export module).

**Read first.** Rust `mcp_tools::call_blocking_deadline`. Python `cua_backend_input.py::_InputMixin`,
`cua_backend.py::CuaDriverBackend::_action`, `cua_backend_capture.py::_CaptureMixin.focus_app`,
`cua_backend_parse.py::{_action_result_from,_parse_key_combo}`, and `tool.py::{_dispatch,_classify_action_result}`.

**Tests first.** New module tests `stale_target_refuses_before_driver`, `right_click_uses_click_button`,
`foreground_is_never_an_implicit_retry`, and `unknown_effect_asks_for_capture`. Inject fake replies and count
calls. Expect no driver call with stale generation, `click` plus `button:"right"`, no retry with unsupported
delivery, and `verdict.decision:"verify_fresh_state"`. No equivalent input adapter exists today.

**Do.**

1. Except focus, every input uses the sticky PID/window from D03a and verifies its generation. Reject a known
   mismatching `app` with `input_target_mismatch`. Missing target uses Python's `_NO_TARGET_MSG`. Resolve
   focus by enumerating/matching windows and updating the target. With `raise_window:true`, require a concrete
   window and call advertised `bring_to_front` only after D04 approves both scopes.
2. Use `_pointer_args` priority and exact driver fields from each Python handler. Pass element token only when
   advertised and bound to that index in the snapshot. For click use `click` with `button`, or `double_click`
   for count 2. Scope text/key to the captured PID. Use Python's key/modifier split. Keep `set_value` element based.
3. Use `_apply_delivery` capability checks. Persistent raise makes one standalone `bring_to_front` before the
   approved input. Preserve `foreground_unsupported`, `bring_to_front_unsupported` and
   `bring_to_front_target_required`. If the raise fails, return that result and skip the input.
4. Preserve result fields in `_action_payload` and precedence in `_classify_action_result`, including the
   `type_text_incomplete` zero-delivery case and the driver recommendation. Never repeat an input after timeout,
   ambiguity, or a suggested escalation. The model gets the verdict and can ask for fresh state.

**Accept.** `cargo test -p hermes-tools computer_use_input` passes with a fake driver.

**If.** A schema that lacks a required targeting field produces a refusal. Do not silently fall back to unscoped input.

### D03c · Present capture images and text · M

**Files.** New `crates/hermes-tools/src/computer_use_output.rs` (`CapturePresenter`, `present`).
Existing `crates/hermes-tools/src/lib.rs` (export module).

**Read first.** Rust `registry::envelope_payload`, `vision_analyze::{prepare_image,vision_analyze_handler}`,
and `hermes_media::vision::{resize_to_cap,image_url_for_wire}`. Python `tool.py::{_capture_view,
_capture_summary_lines,_text_capture_payload,_capture_response,_maybe_follow_capture,_write_private_bytes,
_persist_capture_image,_spill_elements_to_file,_route_capture_through_aux_vision}`.

**Tests first.** `capture_omits_two_identical_frames_then_resends`, `tiny_image_falls_back_to_text`,
and `capture_json_has_no_element_token` in the new file. Feed four identical fixtures and then a different window,
an image smaller than 8 pixels on one axis, and a structured element containing a token. Expect image/text/text/image,
text on tiny capture, and no internal token. Rust has no presenter today.

**Do.**

1. Copy Python capture keys and summary ordering. Cap returned elements at 100, labels at 120 characters and
   summary element rows at 40. Truncate by characters. Reject unsafe paths and driver-advertised image URLs.
2. Return text objects for ax/empty/too-small images. Use `{"_multimodal":true,"content":[{"type":"text","text":"…"},
   {"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}],"text_summary":"…"}` for accepted images.
   Preserve actual PNG/JPEG MIME. When combining a follow-up, retain both action verdict and capture metadata.
3. Deduplicate by session, app/window and MIME+bytes. The next two identical frames return fresh text with
   `screen_unchanged:true`. The fourth sends the image. Clear on target change or compaction, and on session close.
4. Use a profile-owned, per-session private directory and exclusive-create files. Cap captures and element
   spills at 20 each. Use the Python `screenshot_path` and spill metadata. Do not write through symlinks.
   Omit paths if storage cannot be made safe and keep the normal capture result. Never log image or AX contents.
   Invoke configured auxiliary vision only when the operator enabled it for screen captures and the main
   transport cannot accept native tool images. Reuse the Python vision prompt. Otherwise return text fallback.

**Accept.** `cargo test -p hermes-tools computer_use_output` passes. Files in the fixture remain private.

**If.** If the profile cannot promise private permissions for a screenshot directory on its platform, omit caching
there. Return the in-memory image or text without a path.

### D04 · Gate and register computer use · M **STRONG**

**Files.** Existing `crates/hermes-tools/src/computer_use.rs` (`ComputerUseHost`, `register_computer_use`),
`crates/hermes-tools/src/executor.rs` (`NEVER_PARALLEL_TOOLS`).
New `crates/hermes-tools/tests/computer_use_gate.rs` (mock host and driver integration).

**Read first.** Rust `registry::register_with_handler_opts`, `executor::plan_segments`,
`hermes_security::approval::{ApprovalPrompt,ApprovalRequest,ApprovalChoice}`, and
`hermes_bots::desktop::lease::{assert_agent_may_act,Lease}`. Python `tool.py::{handle_computer_use,
_request_approval,_cua_permission_mode,_backend_for_call,release_computer_use_session}`.

**Tests first.** Add `screen_denied_without_interactive_host`, `foreground_approval_is_independent`,
`lease_epoch_flip_discards_frame`, and `input_is_serialized_per_screen`. Make denial and hard blocks produce
zero driver startups. Change lease human→agent during a fake capture and assert zero cache writes and no image.
Run two calls sharing a seat and assert their driver operations cannot interleave. No tool registration exists.

**Do.**

1. Register only on an authenticated, operator-enabled interactive session. Separate host authority from
   model arguments. Set `computer_use.enabled:false` by default. A non-cua backend gets a named failure.
   Clear tool state and grants at teardown. Add the tool to `NEVER_PARALLEL_TOOLS`.
2. Read the seat lease before preflight. Run parse/hard blocks, then ask in order with the exact Python
   approval description and no-human message. Show the action, scope, target and text length. Suppress typed
   text values. Reuse `ApprovalPrompt::ask_choice` without shell classification. Once grants this call only.
   Session grants the same scope on the same seat/session. Reject Always to avoid a persistent screen grant
   across users or seats. Hide that choice on the approval card.
3. No shell yolo, allowlist, cron auto-approve, or client capability can widen the driver mode or authorize
   screen control. Reads need the active operator-enabled session but no per-read prompt. Foreground always
   has a distinct scope. Slot by verified profile/seat plus durable session. Hold one lock per seat across
   service startup, target refresh eligibility, driver access and caching. Recheck the lease epoch under the
   lock before dispatch and before publishing any result, including a full takeover/handback cycle.
4. Use `human_has_control` for takeover refusal. Wait via async timer with the Python wait message. After a
   successful input, follow `capture_after` using the same target and configured mode. Skip follow-up on a
   definite refusal and retain the original result on capture failure. Do not retry the input.
   Keep locks and owned child teardown alive across coroutine cancellation until any started driver work stops.

**Accept.** `cargo test -p hermes-tools --test computer_use_gate` passes.

**If.** If the host cannot supply an authoritative lease or verified display placement, withhold the tool.
A sandbox seat must never fall through to the host seat.

### D05a · Authenticate the gateway's desktop peer · S **STRONG**

**Files.** Existing `crates/hermes-tui-gateway/{Cargo.toml,src/server.rs}` (`router`, `ws_handler`, `handle_socket`).
New `crates/hermes-tui-gateway/tests/desktop_peer.rs` (authenticated upgrade cases). Existing `Cargo.lock`
only if Cargo records the new first-party dependency.

**Read first.** Rust `server::{bind_addr_from_env,router,handle_socket}`,
`hermes_desktop_bridge::ticket::{TicketIssuer,TicketVerifier,TicketClaims}` and its
`verify_with_replay`. Python `tui_gateway/ws.py::WSTransport` and
`tui_gateway/connection_capabilities.py::apply_client_capabilities`.

**Tests first.** `desktop_upgrade_requires_scoped_ticket` and `desktop_ticket_is_single_use`.
Mint a valid ticket, a wrong-scope ticket and an expired ticket with the bridge's fake clock pattern. Confirm
valid grants Desktop, absent stays legacy, bad/reused fails before upgrade. The router currently ignores all credentials.

**Do.**

1. Depend on first-party `hermes-desktop-bridge` 0.1.0 by path for its HMAC verifier. Reuse one
   verifier across connections. Enable only on a loopback listener. Read `HERMES_DESKTOP_BRIDGE_KEY` at startup,
   absent by default, exactly 64 hex digits representing 32 random bytes. Reject present malformed values.
2. Check `X-Hermes-Desktop-Bridge` on `GET /ws`. Require a one-use ticket with scope `desktop:attach`,
   subject `desktop-operator` and maximum age 30 seconds. A malformed present header is 401.
   No header preserves the preexisting legacy connection, without desktop privileges. Never use an RPC
   `source`, client declaration or profile field as proof of authorization.
3. Pass an immutable `PeerKind` into the socket. Keep token, signing key and ticket out of status and logs.

**Accept.** `cargo test -p hermes-tui-gateway --test desktop_peer` passes.

**If.** Keep legacy tests using a no-key router constructor. Test the opted-in route using an injected verifier
and loopback bind. Avoid changing the process environment in tests.

### D05b · Map the authenticated desktop connection through the daemon · M **STRONG**

**Files.** Existing `crates/hermes-daemon/src/{state,http,dashboard_api_chat}.rs` (`RuntimeState`,
`request_token_matches`, `ws_with_upstream`, `proxy_socket`, `post_ws_ticket`).

**Read first.** Rust `RuntimeState::dashboard_token_matches`, `state::token_eq`,
`http::{dashboard_guard,browser_request_refusal,request_token_matches}`, and
`dashboard_api_chat::{authenticate_subject,issue_ticket_with,verify_ticket_with,ws_with_upstream,proxy_socket}`.
Electron `connection-config.ts::{authModeFromStatus,buildGatewayWsUrl,buildGatewayWsUrlWithTicket}`,
`main.ts::{freshGatewayWsUrl,installRemoteHeaderRulesOnSession}`.

**Tests first.** Next to `ws_routes_real_gateway_jsonrpc_conversation_and_ticket_gate` add
`desktop_proxy_mints_internal_ticket_only_for_operator` and `desktop_proxy_refuses_nonloopback_upstream`.
Use a loopback fake upstream asserting the ticket scope. Test operator bearer, regular dashboard bearer,
malformed bearer, query spoof and non-loopback destination. Operator is the only case that sends a bridge header.

**Do.**

1. Read separate `HERMES_DESKTOP_OPERATOR_TOKEN` on daemon start, absent by default, at least 32 random bytes
   encoded base64url. It is never embedded in dashboard HTML, stored in a cookie, or logged. Allow that
   bearer via the normal loopback HTTP guard. Reject malformed config and a token equal to the bridge key.
2. Accept the exact operator token in `GET /api/ws?token=…` under the existing origin/Host checks.
   Also support `POST /api/auth/ws-ticket` with operator bearer and no request body. It returns
   `{"ticket":"…","ttl_seconds":30}` with a distinct signed desktop-operator claim. A dashboard cookie alone
   mints the existing dashboard-only ticket. Reuse existing ticket expiry and replay enforcement.
3. For a verified desktop-operator upgrade, reject non-loopback `PORT_TUI_WS`. Strip every browser-supplied
   internal header and mint a different scope-`desktop:attach` ticket over the bridge key. Pass it only in the
   gateway's `X-Hermes-Desktop-Bridge` header. Keep legacy proxy semantics and attach registry subject separation.
   Reject status 503 for missing bridge key or gateway. Reject 401 for invalid tokens and 403 for browser guard refusals.
4. Preserve `GET /api/health` and `GET /api/status` behavior. The latter advertises `auth_required:false` so
   unchanged Electron uses token mode. Its HTTP calls must supply the operator bearer. Keep both gateway and
   daemon on the same selected profile and reject any mismatched desktop session profile in D06b.

**Accept.** `cargo test -p hermes-daemon desktop_proxy_` passes. Run existing dashboard websocket/auth tests as well.

**If.** If unchanged Electron's renderer sends a cross-origin Origin, keep the daemon guard and apply E01.
A failing probe never authorizes removing the origin guard or using dashboard credentials for screen tools.

### D06a · Deliver live turn events while reading control messages · M **STRONG**

**Files.** Existing `crates/hermes-tui-gateway/src/{server,state,dispatch}.rs` (`handle_socket`,
`AppState::{stamp_event,submit_prompt,cancel_prompt}`, `prompt_submit`, `client_capabilities`).
New `crates/hermes-tui-gateway/tests/desktop_stream.rs` (loopback WebSocket tests).

**Read first.** Rust `server::is_gateway_ping`, `AppState::{create_session,stamp_event,submit_prompt,cancel_prompt,
events_since}`. Python `tui_gateway/ws.py` ready payload, `server.py::{write_json,_event_frame,_emit}`,
`methods_prompt.py` handler for `prompt.submit`, `prompt_turn.py::_run_prompt_submit` and
`methods_session.py` handler for `session.events.since`.

**Tests first.** `desktop_gets_live_completion_and_replay_has_same_seq`, `gateway_ping_survives_blocked_turn`,
`second_owner_cannot_subscribe_or_cancel`. Hold the responder on a barrier while ping/cancel arrives. Connect
two desktop sockets and use the other socket's session ID. Expect prompt admission immediately, correct ping reply,
only owner events, and matched replay sequence. Today the reader blocks and sends zero live turn events.

**Do.**

1. Put authenticated desktop ready fields in `params.payload` with `heartbeat:true`, `change_events:false`,
   `resumed_handshake:false`, and the current `replay_epoch`. Use existing legacy framing for old clients.
   Preserve `gateway.ping` result `{"ok":true}` and `ping` result `{"pong":true}`.
2. Give every upgraded peer a server-generated ID, bounded outbound queue (128 frames), and a dedicated writer.
   Track owning peer on authenticated create/resume. A busy session has one admission. Keep a reconnect owner
   capability only in the authenticated desktop principal and validate the requested stored ID and profile.
   A second live peer claiming an owned session gets refusal 4009. Legacy clients cannot attach to desktop work.
3. Split admission from blocking work. Admit, reply, and run the responder on a separate worker. Stamp
   `message.start`, `message.delta` and `message.complete` with `session_id`, monotonic `seq`,
   and the same admission ID. Reuse one stamped object for live and replay. Delta payload includes `text`.
   Completion carries `text` plus status. Never fabricate provider fragments. Wire real deltas in D07b.
4. Serialize writes through the queue and keep RPC control and heartbeats dispatching while a worker runs.
   On overflow close that socket so it can replay. Cancellation invalidates admission, calls responder cancellation,
   and suppresses subsequent events from that worker. Disconnect clears connected ownership without gaining
   access to a different profile or session. Keep replay byte/count limits and gap reporting intact.
5. Advertise only live implemented capabilities. Keep folded `client.hello` off until its entire resumption
   contract exists. Keep the legacy sequence `client.capabilities`, `session.resume`, `session.events.since`.

**Accept.** `cargo test -p hermes-tui-gateway --test desktop_stream` passes. Existing legacy dispatch tests pass.

**If.** Never derive ownership from a session ID found in a JSON-RPC reply. A peer's right follows admission,
profile and authenticated attach. If a mapped gateway session has no live owner, cancel outstanding UI requests.

### D06b · Bind desktop chat and history to a durable profile · M

**Files.** Existing `crates/hermes-tui-gateway/src/{state,dispatch}.rs` (`Responder`, `ClosureResponder`,
`session_create`, `session_list`, `session_resume`, `session_history`, new `session_title`).
Existing `crates/hermes-cli/src/main.rs` (`Command::TuiGateway`, `tui_gateway_history`).
New `crates/hermes-tui-gateway/tests/desktop_sessions.rs`.

**Read first.** Rust `tui_gateway_history`, `ReadOnlyStore::{load_transcript_rows,list_sessions}`,
`StoreHolder::set_session_title`, and daemon `dashboard_api::{session_row_json,patch_session}`.
Python `tui_gateway/methods_session.py::{_create_session,_session_row_summary,_Resume}`,
`tui_gateway/session_history.py::_history_to_messages`,
and its handlers for `session.create`, `session.resume`, `session.history`, and `session.title`.
Electron `apps/desktop/src/api/canonical-protocol.ts` legacy mapping for `session.activate`.

**Tests first.** `desktop_history_has_durable_row_identity` and `desktop_cannot_select_other_profile`.
Seed a fake persistence responder with a title and `row_id:41`, create and resume on a new gateway instance,
and try `profile:"other"`. Expect stored ID, row ID and title retained, with an error for mismatched profile.
The present runtime list is in-memory and history lacks row identities.

**Do.**

1. Give desktop dispatch the configured profile name. Accept absent or exact profile. Reject other values
   before store access with `-32602` and `profile is not served by this connection`. Do not silently use default.
2. Keep one durable ID across reloads and the existing 300-second create idempotency window. Set server-owned
   source `desktop` for authenticated Desktop. Use the existing profile `StoreHolder` and session creation
   primitives. Resume by durable ID, joining the in-memory entry or loading one from the profile store.
   Never materialize a row based on untrusted resume arguments or reuse a deleted durable ID.
3. Expose durable list and row IDs, preserving call/result pairing, timestamps and response content.
   Supply `session.history` result `{count,messages}` in addition to current legacy fields. Use
   `session_id`, `stored_session_id`, `message_count`, `messages`, `info`, and `open_requests` on resume.
   Keep `desktop_contract:8` on create. Use the existing store cursor/reader. Never open data in the gateway crate.
4. Register `session.title` with `{session_id,title,profile?}`. For blank titles return code 4021 and
   `title required`. Persist first, update live info second, then emit `session.title` with the saved title.
   Keep the HTTP PATCH fallback for clients that are already using it. Closing detaches runtime state and preserves history.

**Accept.** `cargo test -p hermes-tui-gateway --test desktop_sessions` passes.
`cargo test -p hermes-cli gateway_resume_and_session_export_retain_flat_calls_and_result_ids` also passes.

**If.** Read older rows through `load_transcript_rows` and existing fallback readers. Leave optional fields
absent if the store could not supply them. Do not mint placeholder row IDs.

### D07a · Route renderer requests to the owning desktop session · M **STRONG**

**Files.** Existing `crates/hermes-tui-gateway/src/{state,server,dispatch}.rs`
(`SrqEntry`, `AppState::{enqueue_srq,resolve_srq,open_requests}`, `settle_srq_response_frame`).
New `crates/hermes-tui-gateway/tests/desktop_requests.rs`.

**Read first.** Rust `SrqEntry::snapshot_json`, `settle_srq_response_frame`, `clarify_respond` and
`approval_respond`. Python `tui_gateway/server_requests.py::{advertise,send,open_requests}`,
`server.py::{_approval_request_payload,_emit_approval_request}`, and
`methods_prompt.py` handlers for `approval.respond` and `request.answer`.
Electron `server-requests.ts::{SERVER_REQUEST_HANDLERS,handleServerRequest}`.

**Tests first.** Add `desktop_request_waits_for_only_its_owner` and `desktop_request_withdraws_on_timeout`.
Have the wrong socket send the real SRQ ID, then have the owner respond. Expect one accepted decision,
no leakage into the other peer's replay and no second resolve. Drop the owner and expect prompt denial.
Generic SRQ entries currently have no peer owner or waiting renderer-router task.

**Do.**

1. Record `client.capabilities {server_requests:true}` on the authenticated connection. Keep
   `desktop_local` as a hint. Publish an implemented method allowlist. Desktop hooks never broadcast.
2. Send id `srq-<uuid>`, method and object params carrying `session_id`, using the active owning peer.
   Keep a bounded pending entry and oneshot per request. Validate method allowlist, owner, session,
   admission and response shape before settling. JSON-RPC errors/declines resolve to unavailable or denial.
   Cancel/close/timeout drops the waiter, and a late or duplicate answer has no effect.
3. Preserve legacy `request.answer`, `approval.respond` and direct JSON-RPC responses, with ownership
   checked on every desktop path. `approval.respond` must match its exact request ID and session.
   A pending desktop action cannot be granted by `all:true` or by a fallback lookup on another session.
4. Return false for an emit when the scoped writer cannot enqueue it. Do not replay ephemeral desktop
   actuation events or sensitive preview parameters. Reconnection can replay chat, but closes old approval
   and desktop requests. New calls require fresh approval. Never lock gateway state across the wait.
   Provide an owner-checked session emitter for tracked `agent.terminal.output` frames between turns.

**Accept.** `cargo test -p hermes-tui-gateway --test desktop_requests` passes. Existing SRQ replies still resolve.

**If.** Upstream broadcasts to answering windows and handles `NOT_SHOWN_CODE`. This first Rust attach serves
one session-owning window per live turn. A decline ends that request immediately instead of selecting another window.

```json
{"jsonrpc":"2.0","id":"srq-example","method":"terminal.read","params":{"session_id":"s1","start":0,"count":5}}
{"jsonrpc":"2.0","id":"srq-example","result":{"value":"{\"text\":\"example\"}"}}
```

### D07b · Wire the desktop turn into the real agent · M **STRONG**

**Files.** Existing `crates/hermes-agent/src/turn_factory.rs` (`run_unattended_turn_inner`, new desktop entry).
Existing `crates/hermes-tui-gateway/src/state.rs` (`Responder`, `ClosureResponder` desktop hook).
Existing `crates/hermes-cli/src/main.rs` (`Command::TuiGateway`) and new
`crates/hermes-cli/src/tui_desktop.rs` (`GatewayApprovalPrompt`, `GatewayTurnObserver`, host adapters).

**Read first.** Rust `run_unattended_turn_inner`, `DenyPromptRegistry::dispatch`, `Agent::with_observer`,
`agent::TurnObserver`, `approval::ChannelApprovalPrompt` in the CLI, and
`hermes_bots::desktop::lease::{parse_lease_content,assert_agent_may_act}`.
Python `tui_gateway/agent_callbacks.py` callback table, `server.py::_approval_request_payload`,
and Electron `approval-request.ts::approval`.

**Tests first.** Add `desktop_adapter_denies_without_owner_reply` in `tui_desktop.rs`. Feed a declined
and then a once-approved SRQ into a fake turn. Expect one matching decision and no approval on disconnect.
Add `desktop_hook_is_absent_from_unattended_turn` in `turn_factory.rs`. There is no desktop hook today.

**Do.**

1. Reuse the real profile store, model, cancellation token and config from the existing TUI gateway arm.
   Add a per-turn registry installer and observer to shared turn construction. The desktop-only entry
   requires a server-provided hook. Preserve the unattended gate for terminal, file and execute-code tools.
   Register D04 and D08 tools only via the desktop hook. Cron, PTY and unauthenticated peers get none.
   Use the long-lived gateway runtime handle for desktop turns so registered pipe readers can outlive a turn.
2. Implement `GatewayApprovalPrompt` using `DesktopTurnIo::ask("approval", …)`, with existing
   `approval::ApprovalRequest` data projected as `{command,description,smart_denied}` plus trusted session ID,
   `request_id`, `allow_permanent:false`, and `choices:["once","session","deny"]`.
   Parse the renderer's `choice` string, optional deny reason, and allowed choices from the approval contract.
   Cap text, drop typed values and default unknown, declined or expired answers to deny. Use 60 seconds for
   screen confirmation. Rust caps it independently of generic terminal approvals.
3. Pass one host per profile/seat/session, retaining driver and session grants across turns, expiring on
   disconnect or close. Require a verified seat. The existing Bot Desktop lease API is a pattern for managed placement.
   An explicitly enabled native seat may operate only in the local graphical process environment.
   For this task reject managed Bot Desktop unless a host already supplies a verified lease epoch and placement.
   Never use a host display as fallback.
4. Publish real `on_text_delta` fragments. Publish observed tool start and completion with the upstream
   tool event fields and the current admission ID, redacting screenshot bodies and typed content.
   If real fragments were written, do not append the final full text as an extra delta. Preserve final completion.
5. Use the desktop hook to install the UI tools added in D08 as they land. Keep raw registry access private.

**Accept.** `cargo test -p hermes-cli desktop_adapter_` and
`cargo test -p hermes-agent desktop_hook_` pass with fake transports and no provider credential.

**If.** If a lease file or display placement cannot be verified in this process, expose GUI tools on an
eligible Electron session and withhold `computer_use`. Show the readiness reason through the existing probe UI.

### D07c · Feed native screenshot results to supported models · M

**Files.** Existing `crates/hermes-agent/src/agent.rs` (`value_to_content`, the tool loop in `Agent`).
Existing `crates/hermes-agent/src/turn_factory.rs` (desktop transport capability hook).
New `crates/hermes-agent/tests/desktop_capture_content.rs`.

**Read first.** Rust `agent::{value_to_content,build_image_content_parts}`, the use of
`MessageRecord` beside `on_tool_result_full`, and `vision_analyze::prepare_image`.
Python `tool.py::_capture_response`, `_should_route_through_aux_vision` and
`_route_capture_through_aux_vision`.

**Tests first.** Add `desktop_pixels_reach_vision_transport_only` and `desktop_history_persists_only_summary`.
Use a fake model that calls computer_use then inspects the next request. Expect an image block for the supported
route, text only for the unsupported route and no data URL in stored messages, event previews or log fixtures.
The current loop stringifies tool results.

**Do.**

1. Recognize the exact D03c envelope only on the trusted `computer_use` registry output. Validate image
   MIME, base64, size and image block count before threading content to the live model conversation. Use the
   same provider capability decision as existing vision handling if it supports native tool-result images.
2. Persist and emit `text_summary` only. Keep the correlation via the existing `tool_call_id`. Reattach
   the correct image block only to the working conversation and evict older capture images at compaction.
3. For a route whose adapter will reject tool-result image blocks, use explicitly enabled screen auxiliary
   vision or text fallback. Default `computer_use.allow_aux_vision:false`. Do not retry a failed provider call
   by changing delivery after the corresponding tool already sent screen input.

**Accept.** `cargo test -p hermes-agent --test desktop_capture_content` passes against transport spies.

**If.** If a provider's native tool-result image content cannot be verified, use text for that provider.
It can still drive through the AX metadata or a separately authorized auxiliary vision route.

### D08t · Give agent terminal views a session-scoped output source · M **STRONG**

**Files.** Existing `crates/hermes-tools/src/{terminal,process_registry}.rs` (`register_terminal`,
`terminal_handler_with_processes`, `ProcessRegistry::{start,list}`, `spawn_reader`).
Existing `crates/hermes-agent/src/turn_factory.rs` (desktop turn builder) and
`crates/hermes-cli/src/tui_desktop.rs` (desktop host ownership).

**Read first.** Rust `terminal::register_terminal`, `ProcessRegistry::{start,log,list}`, `spawn_reader`,
`Agent::with_observer`. Electron `desktop-bridge.ts::DESKTOP_BRIDGE_HANDLERS` entries
`agent.terminal.output` and `terminal.close`. Read Python's `ProcessRegistry.request_close_terminal`
in `terminal_backends/process_registry.py` plus
`gateway/local_desktop_ui.py::_install_process_sinks` and `tui_gateway/session_notifications.py::_wire_desktop_sinks`.

**Tests first.** Add `desktop_output_stays_with_process_owner` in `process_registry.rs`.
Use two fixture registries and an in-memory reader. Verify ordered chunks for the exact process ID,
no subprocess output in the other sink, and no stream after detaching its tab. The existing pipe reader
has no events or renderer subscription.

**Do.**

1. Allow the desktop builder to inject an `Arc<ProcessRegistry>` when it registers the standard terminal
   and process tools. Preserve the current constructor for existing callers. Reuse one process registry per
   authenticated desktop session and the long-lived gateway Tokio runtime, not a per-prompt worker runtime.
2. Add an optional output sink for tracked processes. Emit `agent.terminal.output {process_id,chunk}`
   through the desktop peer's session-owned writer as chunks arrive. Use the issued process registry ID,
   never a shell PID, and preserve the existing tail buffer. Send after releasing the tail buffer lock.
   Apply existing stream size limits, drop output for disconnected viewers, and skip replay.
3. Keep a session-owned set of open view IDs. Use exact membership for `close_terminal` in D08a. Closing the
   view suppresses future renderer chunks but leaves the process, pipes and log polling intact.
   Release the output sink on peer disconnect. Keep ordinary terminal approvals and process cleanup semantics.

**Accept.** `cargo test -p hermes-tools desktop_output_stays_with_process_owner` passes.
`cargo test -p hermes-cli desktop_adapter_` passes.

**If.** A slow renderer must not stall pipe drains. Close the event stream when its bounded queue fills,
and retain the existing process log for the owning session.

### D08a · Register GUI events and read-only pane tools · M

**Files.** New `crates/hermes-tools/src/desktop_ui.rs` (`DesktopUi`, `register_desktop_ui_base`).
Existing `crates/hermes-tools/src/lib.rs` (export module) and `crates/hermes-cli/src/tui_desktop.rs` (adapter/install).
New `crates/hermes-tools/tests/desktop_ui_base.rs`.

**Read first.** Rust `process_registry::ProcessRegistry::list`, `registry::register_with_handler`, and D07a
`DesktopTurnIo`. Python `desktop_ui.py::{emit,emit_or_error,user_enabled,passthrough_json}`,
`focus_pane_tool.py::focus_pane_tool`, `tip_tool.py::tip_tool`, `close_terminal_tool.py::close_terminal_tool`,
`read_terminal_tool.py::{read_terminal_tool,read_pane}`, `read_window_tool.py::read_window_below_tool`.
Electron `desktop-bridge.ts::handleDesktopBridgeEvent` and `server-requests.ts::{terminalRead,windowRead,answerValue}`.

**Tests first.** `desktop_base_sends_exact_session_scoped_frames`, `desktop_tip_config_withdraws_schema`,
`close_terminal_leaves_process_running`, and `terminal_read_unwraps_value` in the new integration test.
Use pane `review`, tip disabled, fake existing/foreign process, and `{"value":"{\"text\":\"ok\"}"}`
with clipped line arguments. Check scope, zero registration when disabled, view-only closure and unwrapped JSON.
None of these tools is registered today.

**Do.**

1. Introduce the `DesktopUi` seam in Interfaces. Register only via D07b after authenticated desktop capability.
   Copy all five Python schemas, messages and validation. Use `display.in_app_tips:true` by default.
2. `focus_pane` accepts chat/files/terminal/review/sessions (trim, lowercase), emits `pane.reveal {pane}`,
   returns `{success:true,pane}`. `show_tip` requires selector and text, emits `tip.show {selector,text,title?,side?}`.
   Read the supported sides from Python. Return `{success:true,selector}` if enqueued.
3. `close_terminal` validates a currently visible agent terminal ID owned by this session, then emits
   `terminal.close {process_id}`. Never kill a process or close another application's terminal.
   Return `status:"ok"`, `closed:<id>` and the exact Python `request_close_terminal` note.
   For unowned IDs use the unavailable result. Keep stable process identity from the trusted host.
4. `read_terminal` asks `terminal.read` with optional `start` floor 0 and `count` floor 1.
   `read_window_below` asks `window.read` with no caller params. Use 30s deadlines.
   Decode response `{value:"<JSON>"}` like `passthrough_json`, preserve useful browser/platform refusals,
   and use Python's no-answer message on missing/empty values. Never shell out to inspect OS windows.

**Accept.** `cargo test -p hermes-tools --test desktop_ui_base` passes.
`cargo test -p hermes-cli desktop_adapter_` passes after installing the five schemas.

**If.** No renderer response or terminal ownership means return the exact unavailable or refusal message.
A renderer enqueue acknowledgment cannot be reported as proof that a pane actually opened.

### D08b · Preview open, read, drive and annotate · M

**Files.** New `crates/hermes-tools/src/desktop_preview.rs` (`register_desktop_preview`).
Existing `crates/hermes-tools/src/lib.rs` (export module) and `crates/hermes-cli/src/tui_desktop.rs` (install).

**Read first.** Rust `registry::register_with_handler_opts`, `url_guard` and D08a `DesktopUi`.
Python `open_preview_tool.py::{_normalize_target,open_preview_tool}`, `preview_tool.py::{_handle_preview,preview_close}`,
`drive_preview_tool.py::{drive_preview_tool,ACT_PREVIEW_SCHEMA}` and
`annotate_preview_tool.py::{annotate_preview_tool,WIRE}`. Electron `server-requests.ts::{previewRead,previewAct}`.

**Tests first.** In the new file add `preview_open_uses_preview_event`, `preview_rejects_unowned_file`,
`drive_preview_validates_before_sending`, and `annotate_clear_sends_unpin_without_target`.
Use a bare test domain, workspace escape, type without text and clear with an old ref. Expect normalized
`https://`, rejection without a frame, exact type error, and `{action:"unpin"}`. These handlers are absent.

**Do.**

1. Register the three Python schemas. For desktop_preview accept open/close/read only. Open emits
   `preview.open {url,label}`, close emits `preview.close {url}` with blank meaning all. Reads send
   `preview.read {start?,count?}` (floor 0/1) for 45s. Decode the renderer's `value` envelope.
2. Keep Python target normalization for web URLs and localhost development. Allow files only in a
   trusted shared workspace, after canonicalizing and checking containment, existence and non-directory.
   Reject unsafe schemes, credential-bearing URLs and host file targets across unshared filesystems.
3. Copy `drive_preview` verb/ref/selector/key/text checks. Map `limit` to `max`, omit nulls, and use
   `preview.act`. For `annotate_preview` map add→pin, hold→hold, remove→unpin, clear→unpin with no target.
   Map label→text. Use a 10s first probe and then 45s once an owner renderer has answered.
   Match the 30s failed-probe cooldown in Python `gateway/local_desktop_ui.py` and reset on reattach.
4. Return the exact Python validation and no-answer messages. Apply the renderer's session target and reply
   redaction. No raw script, vault action or alternate browser protocol is exposed through this bridge.

**Accept.** `cargo test -p hermes-tools desktop_preview` passes. CLI registers three tools only on Desktop.

**If.** Leave a stopped renderer or absent shared preview target unavailable. Do not automate a different page.

### D08c · Tours and theme · M

**Files.** New `crates/hermes-tools/src/desktop_appearance.rs` (`register_desktop_appearance`).
Existing `crates/hermes-tools/src/lib.rs` (export module) and `crates/hermes-cli/src/tui_desktop.rs` (install).

**Read first.** Rust `registry::register_with_handler` and D08a `DesktopUi`.
Python `tour_tool.py::{tour_tool,TOUR_SCHEMA}`, `tour_presets.py::TourPreset`,
`set_theme_tool.py::{set_theme_tool,_accent_error,SET_THEME_SCHEMA}`,
`tui_gateway/theme_bridge.py::theme_request`, and Electron `server-requests.ts::{tour,themeApply,themePick}`.

**Tests first.** `tour_rejects_both_preset_and_steps`, `tour_cannot_start_preview_without_steps`, and
`theme_picker_cancel_is_distinct_from_timeout` in the new module. Expect Python's messages and distinct
`{cancelled:true}` / `{timed_out:true}` responses. Neither tool exists today.

**Do.**

1. Register `gui_tour` when `display.in_app_tours` is true (default true). Copy schema, preset enum, actions
   targets/show/start/next/prev/stop, app/preview surfaces, side enums, and validations from Python.
   Forward only present `action,surface,selector,title,text,side,steps,step_index,preset` fields as `tour`.
   Use 10s first probe then 45s once answered. Cache a confirmed unsupported tour until reconnection.
   Return the renderer value with Python unavailable errors.
2. Register `set_theme` and copy swatches, theme reset and hex validation from Python. Copy the mode,
   picker and layout schemas. Values send `theme.apply` with 15s timeout. A picker alone sends
   `theme.pick {picker}` with 300s timeout. Preserve the `picked`, `said`, `cancelled`, and `timed_out` outputs.
   Never write theme files in the gateway. The owning window applies the theme through its normal store.

**Accept.** `cargo test -p hermes-tools desktop_appearance` passes.

**If.** Retain the renderer's refusal for inactive windows and stop there. Never redirect a visible tour or theme action
to a different session.

### D08d · Persist and project message reactions · M

**Files.** Existing `crates/hermes-store/src/{holder,read_only}.rs` (`StoreHolder::set_desktop_agent_reaction`,
`TranscriptRow`, `load_transcript_rows`), `crates/hermes-daemon/src/dashboard_api.rs`
(`transcript_wire_row`), and `crates/hermes-cli/src/main.rs` (`tui_gateway_history`).

**Read first.** Rust `StoreHolder::with_connection`, `ReadOnlyStore::load_transcript_rows`,
`schema::SCHEMA_SQL` message and display metadata trigger. Python
`persistence/sqlite/conversation/_store/messages.py::{set_message_reaction,_reaction_row_query,latest_message_row_id}`
and `tools/react_to_message_tool.py::react_to_message_tool`. Read the same module's `_resume_lineage_ids` and
`_store/compression.py::_is_compression_child_row` before implementing lineage access.

**Tests first.** In `holder.rs` add `desktop_reaction_toggles_same_emoji` and
`desktop_reaction_keeps_other_author_and_rejects_foreign_row`. Seed two sessions plus arbitrary display metadata.
Set, repeat, replace and clear. Expect all untouched keys and human reactions to survive; cross-session writes
change no rows. No Rust reaction writer exists today.

**Do.**

1. Use a write transaction. Resolve default row from the latest active nonempty user message at a nonnegative
   offset. For explicit ID require a row visible in the supplied session's resume lineage. Use Python's
   active-or-compacted predicate and compression lineage rules. Follow at most 100 steps with cycle detection.
   Each parent must have ended `compression`. Reject explicit fork/delegate/tool children and enforce the profile.
   Put the verified lineage lookup in `read_only.rs` so D09d can reuse it.
2. Reuse `messages.display_metadata` under key `reactions`. Atomically replace only the agent entry.
   Same emoji again or empty emoji clears it. Preserve other authors and metadata, write NULL if the object is empty.
   Return row ID, role and post-write reactions. Keep existing display refresh triggers and schema version.
3. Project reactions into desktop history and HTTP message reads. Use one projection for durable rows.
   Preserve `{emoji,author,at,seen?}` and omit `reactions` when empty.

**Accept.** `cargo test -p hermes-store desktop_reaction` passes. The existing dashboard transcript test
still gives matching row IDs.

**If.** If the Rust store has no way to establish an inherited row's visibility, reject that ID explicitly
until the exact lineage helper is in place. Do not accept arbitrary ancestor IDs.

```rust
impl StoreHolder {
    pub fn set_desktop_agent_reaction(
        &self, session: &hermes_contracts::SessionId, row_id: Option<i64>, messages_back: u64, emoji: &str,
    ) -> StoreResult<Option<(i64, String, Vec<serde_json::Value>)>>;
}
```

### D08e · Register the reaction tool · S

**Files.** Existing `crates/hermes-tools/src/desktop_ui.rs` (`DesktopUi`, `register_desktop_reaction`) and
`crates/hermes-cli/src/tui_desktop.rs` (store adapter), with tests in the tools module.

**Read first.** Rust `StoreHolder::set_session_title` and D08d reaction writer. Python
`react_to_message_tool.py::{react_to_message_tool,check_react_requirements,REACT_TO_MESSAGE_SCHEMA}`.
Electron `desktop-bridge.ts::DESKTOP_BRIDGE_HANDLERS` entry `message.reaction`.

**Tests first.** Add `reaction_is_opt_in_and_emits_after_write`. Disabled config omits the schema. Enabled
with no row returns the Python no-message error. Successful writer emits row ID and role after the write.
The registry does not expose the tool yet.

**Do.**

1. Copy its schema and register only when `display.message_reactions:true` (default false).
   Trim emoji and floor `messages_back` at zero. Explicit row ID wins. Keep the Python storage and missing-row errors.
2. Call the session-bound store adapter installed by D07b. Emit `message.reaction {row_id,reactions,role}`
   after success. Return `{success:true,row_id,reactions}` even if the renderer disconnects after the write.

**Accept.** `cargo test -p hermes-tools reaction_is_opt_in_and_emits_after_write` passes.

**If.** Refuse a malformed ID instead of substituting the latest message.

### D09a · Supply Electron's legacy profile session list · M

**Files.** Existing `crates/hermes-daemon/src/dashboard_api.rs` (
`dashboard_api_routes`, new `get_profiles_sessions`).
New `crates/hermes-daemon/src/dashboard_api_desktop_sessions.rs` (query/merge handler).
Existing `crates/hermes-daemon/src/lib.rs` (module), and
`crates/hermes-daemon/tests/dashboard_surface.rs` (fixture request).

**Read first.** Rust `dashboard_api::{profile_names,profile_home,session_row_json,list_sessions,
get_profiles_sessions_sidebar}` and the read-only store query used by `list_sessions`.
Python `hermes_cli/web_routers/profiles.py::{get_profiles_sessions,_sidebar_sessions_payload}`.
Electron `apps/desktop/src/api/sessions.ts::listAllProfileSessions` and
`apps/desktop/electron/profile-session-routing.ts` page caps and aggregate fetch.

**Tests first.** Add `desktop_aggregate_sessions_preserves_owner_and_pagination` and
`desktop_aggregate_sessions_conditional_get`. Seed two profile DBs, interleave created/recent times,
include archived and cron rows, and request limit 1 offset 1. Assert the global second row, profile tags,
per-profile totals, then 304 on matching ETag. Current daemon has only direct and sidebar list routes.

**Do.**

1. Add `GET /api/profiles/sessions`. Decode limit=20 (0–500), offset=0, min_messages=0,
   archived=exclude, order=recent, profile=all. Accept source/sources/exclude_sources, full=false,
   search, active_before, max_messages and exclude_pinned=false, with Python's validation and error messages.
2. Resolve all or a single confined profile. Use per-profile reader and profile-tagged JSON rows.
   Push count, search and source filters to the same read snapshot. Merge by order before paging,
   with Python's pinned-window behavior. Preserve Python per-profile partial errors. Match its
   omit-heavy-fields default. Check overflow on offset+limit and bound memory with per-profile pages.
3. Return `{"sessions":[…],"total":N,"profile_totals":{"default":N},"limit":20,"offset":0,"errors":{}}`.
   Echo normalized search only when present. Match the upstream content ETag, no-cache and empty-body 304.

**Accept.** `cargo test -p hermes-daemon desktop_aggregate_sessions` passes.

**If.** If the normal read helper cannot express a filter, use the same read-only DB door and bind every filter.
Do not count only the selected page or let search include hidden tool payloads.

### D09b · Add the desktop preferences HTTP contract · M **STRONG**

**Files.** New `crates/hermes-daemon/src/dashboard_api_desktop_prefs.rs` (`get_ui_preferences`,
`patch_ui_preferences`, `merge_preferences`). Existing `crates/hermes-daemon/src/{lib,dashboard_api,
dashboard_api_stubs}.rs` (module, route wiring, remove exactly these stub handlers/expectations).

**Read first.** Rust `dashboard_api_stubs::ui_preferences_unavailable`,
`dashboard_api_config_raw` lock and atomic-write pattern, and `hermes_config::ConfigWriteLock`.
Python `hermes_cli/web_routers/ui_preferences.py::{PreferencesPatch,get_ui_preferences,patch_ui_preferences}`
and `hermes_cli/ui_preferences.py::{store_path,_store_lock,_merge,write_preferences}).
Electron `apps/desktop/electron/ui-preferences.ts::{uiPreferencesPath,writeUiPreferences}`.

**Tests first.** In new module add `preferences_seed_preserves_existing_value`,
`preferences_null_delete_and_three_way_rebase`, and `preferences_busy_does_not_replace_store`.
Use a temporary machine root, one preexisting key, and mixed list/record edits with explicit bases.
Verify both actors' disjoint changes and a 503 while another writer holds the shared lock.
The routes currently report unavailable.

**Do.**

1. `GET /api/ui-preferences` gives `{"exists":false,"revision":0,"values":{}}` for absent store,
   or `{"exists":true,"revision":1,"values":{"hermes.desktop.x":"value"},"generation":"uuid"}`.
   `PATCH` accepts `{"values":{"hermes.desktop.x":"value","hermes.desktop.y":null},"bases":{},"seed":false}`.
   Resolve `ui-preferences.json` at machine root, independent of profile. Preserve the revision and generation
   semantics, BOM read behavior and missing vs busy distinctions.
2. Enforce Python's three prefixes, 256-character key limit, 256 Ki character value, 512 keys, and 2 Mi total
   characters. Reject invalid writes with 400. Seed only absent non-null values. Regular null deletes.
   For JSON list/record strings rebase against explicit bases as in Python. Emit 503 on lock timeout or read failure.
3. Use Python's lock directory/owner token format and 3s wait, 10s stale threshold, 20ms poll; match the
   Electron writer's owner verification. Hold across read, merge and atomic replace. Never overwrite on
   access failure or ambiguous ownership. Keep the existing dashboard write guard.

**Accept.** `cargo test -p hermes-daemon preferences_` passes including dashboard stub inventory after updates.

**If.** Generic config lock semantics differ across processes. Reuse only compatible atomic-write primitives.
Do not use an unrelated lock file for a store that Electron can write concurrently.

### D09c · Profile metadata and truthful readiness · S

**Files.** Existing `crates/hermes-tui-gateway/src/{dispatch,state}.rs` (`profiles_list`, `runtime_describe`,
`Responder` profile descriptor). Existing `crates/hermes-cli/src/main.rs` (`Command::TuiGateway`).
Existing `crates/hermes-daemon/src/dashboard_api.rs` (auth provider capability route).

**Read first.** Rust `dispatch_method`, `runtime_describe`, `dashboard_api::{profile_row,list_profiles,get_status}`,
and daemon `http::dashboard_health`. Python `tui_gateway/methods_profiles.py` handler for `profiles.list`,
`hermes_cli/dashboard_auth/routes.py::api_auth_providers`, and
`apps/desktop/electron/connection-config.ts::authModeFromStatus`.

**Tests first.** Add `desktop_rpc_lists_only_served_profile` in dispatch tests and
`desktop_token_backend_reports_no_interactive_auth_providers` in dashboard tests.
Expect one configured profile, no advertising bot mode, and `{"providers":[]}` in token mode.
RPC presently reports not implemented and the HTTP route is absent.

**Do.**

1. Add `profiles.list` with optional boolean `include_sessions` default true. Return one verified served
   profile with name, path, is_default, model, provider, description, display_name, skill_count and previous_names.
   Supply known latest session from D06b when requested. Omit worker/bot canonical metadata with no Rust authority.
   Keep install ID equal to the daemon status where present. Never claim Bot Mode injection.
2. Register `GET /api/auth/providers` with `{"providers":[]}` under the loopback guard. There is no interactive
   login provider in this attach mode. Keep `GET /api/status` with `auth_required:false` and current status fields.
3. Keep `session_authority`, `resumed_handshake`, device bridge and project paging disabled. Keep `client.activity`
   false if presence is absent. The renderer then uses its verified legacy RPC and HTTP fallbacks.

**Accept.** `cargo test -p hermes-tui-gateway desktop_rpc_lists_only_served_profile` and
`cargo test -p hermes-daemon desktop_token_backend_reports_no_interactive_auth_providers` pass.

**If.** Keep the existing daemon health body fields required by other clients. Do not forge a Python checkout commit
or implement the Python managed-child handshake to appear healthy.

### D09d · Add the prompt timeline used by Electron · M

**Files.** Existing `crates/hermes-daemon/src/{dashboard_api,dashboard_api_stubs}.rs`
(`dashboard_api_routes`, add `get_session_timeline`, remove the timeline stub and its test).
Existing `crates/hermes-store/src/read_only.rs` (`ReadOnlyStore::read_session_timeline`).
Tests live with the handler and store reader.

**Read first.** Rust `dashboard_api::{open_session_reader,get_session_messages_around}`,
`ReadOnlyStore::load_transcript_rows` and Python `hermes_cli/web_routers/sessions.py::{_timeline_session_id,
get_session_timeline}`, `persistence/sqlite/conversation/messages.py` reader `read_session_timeline`,
and `persistence/sqlite/conversation/_store/timeline.py::{get_session_timeline,_lineage_resume_at,_row_preview}`.
Electron uses `src/components/assistant-ui/thread/timeline-index.ts::fetchTimelineIndex`.

**Tests first.** Add `desktop_timeline_uses_visible_prompt_rows_only` and
`desktop_timeline_cursor_and_profile_are_stable`. Seed interleaved user/tool rows, compacted history and a
rewound row, then request limit 1 twice with the first response cursor. Assert only visible prompt metadata,
stable order and a 404 for a foreign profile or partial ID. Today timeline returns unavailable.

**Do.**

1. Resolve an exact durable ID and effective profile as in `_timeline_session_id`. Follow only verified
   display continuation relationships. Use a read-only snapshot. Include compacted display prompts and
   suppress rewound, hidden and duplicate logical prompts using Python's timeline projection.
2. Copy Python cursor and preview rules, including the distinction between the logical first-row ID
   and `entries[].row_id` that the existing messages/around endpoint can look up. Read at most limit+1
   metadata rows and no tool body. For rewritten lineage IDs page after the logical cursor in display order.
   A cursor that disappeared restarts at the first prompt. Match limit=500 (1–500) and after_row_id=0 (nonnegative).
3. Replace the stub with `GET /api/sessions/{id}/timeline`. Return
   `{"session_id":"s","profile":"default","entries":[{"row_id":41,"preview":"Hello","timestamp":1.5}],
   "pagination":{"limit":1,"after_row_id":0,"returned":1,"total":2,"has_more":true,"next_cursor":41}}`.
   Return 404 for a missing exact session. Preserve the existing messages/around route and row identities.

**Accept.** `cargo test -p hermes-daemon desktop_timeline` and
`cargo test -p hermes-store desktop_timeline` pass.

**If.** Reuse the visible-lineage rules from D08d. If storage cannot prove a continuation relationship,
keep it outside the result. Never guess by title similarity.

### E01 · Attach check and conditional one-function Electron patch · S

**Files.** Only if needed, existing upstream `apps/desktop/electron/main.ts` (`freshGatewayWsUrl`) in a
separate checkout, and `apps/desktop/electron/local-gateway.test.ts` (native dial regression).
The Rust workspace carries no Electron copy. Keep the upstream reference checkout read-only.

**Read first.** Rust `get_ws`, `post_ws_ticket` and `dashboard_guard`. Electron
`main.ts::{freshGatewayWsUrl,ensureBackend,installRemoteHeaderRulesOnSession}`,
`local-gateway.ts::{createLocalGatewayDials,localGatewayDial}`, `connection-config.ts::buildGatewayWsUrl`,
and `apps/desktop/e2e/core/remote-helpers.ts`'s URL/token fixture.

**Tests first.** Prove unchanged Electron boots with the Final check. If its renderer WS is refused
specifically for cross-origin fetch metadata, add `loopbackRustTokenDialUsesFreshNativeTicket` in Electron's
local gateway tests. Fake mint, two sockets plus a foreign webContents. Expect two fresh tickets,
owner-only use, no permissive change to other connections. The existing legacy token path sends a cached URL.

**Do.**

1. Use the upstream saved remote URL/token setting or the equivalent env overrides. Leave Electron's own
   file dialogs, preview panes, updater and machine preferences entirely in Electron.
2. Apply the sole interoperability patch only after the Origin failure above. In `freshGatewayWsUrl`, before
   the cached token return, require `HERMES_DESKTOP_RUST_LOOPBACK=1`, token auth and an exact loopback URL
   with pathname `/`. POST `/api/auth/ws-ticket` via the existing backend-authenticated Node HTTP helper.
   Pass the fresh ticket and webContents ID to `localGatewayDials.prepare`. Keep redirect restrictions and
   use the existing one-use local native headers hook. The daemon browser guard stays as-is.
3. A patch changes no source-side credentials/CLI bootstrap. Use the same linked renderer and Electron build.
   Record whether the unpatched route was sufficient. State whether native window enumeration is available.

**Accept.** Run the Electron fixture with the same dependencies as the pinned upstream checkout.
`pnpm exec vitest run electron/local-gateway.test.ts` passes when patched, then run the Final check.

**If.** A fixture with a refused or absent model does not prove durable chat. An unverified native window platform
does not block the fake wire checks.

**Out of scope.** Electron source port, embedded Python gateway boot, updater, Homebrew/MSI packaging,
Cloud/SSH login, multi-machine user-device actuation, Bot Desktop provisioning, and browser-hosted native windows.
The supported Electron attach points at a single local Rust profile. The other upstream toolsets named
`project`, `onboarding` and `catalog` own `desktop_project`, `setup_beat` and `manage_catalog` respectively.
Their Python registration is in `tools/project_tools.py`, `tools/setup_beat_tool.py` and
`tools/connectors/tool.py`. Keep their real unavailability visible. They do not belong to the `desktop_ui` suite.

**Order and parallel work.** D01 and D05a may start independently, as may D09a. D05b follows D05a.
The driver tasks can proceed without Electron. D06b and D07a share gateway files, so run them in table order.
D07b can land with only D04 support. The later D08 tasks add their own registration. Serialize the daemon
route tasks and any tasks sharing `src/lib.rs` or CLI registration. Run E01 after the three paths converge.

**Final check.** Use prebuilt binaries, locally installed Electron dependencies, a new Rust-owned profile
directory with one model configured, free loopback ports, and a fake driver that logs only method names.
The dispatcher fixture supplies a matching `manifest`, MCP initialize/list/start/end, a list with one native
window, a valid small PNG plus AX element, and an input result. It never creates real input. Run these setup
commands in Bash with tracing disabled. Set `DESKTOP_APP` to the upstream checkout's `apps/desktop` directory,
`RUST_HERMES` to its Rust binary counterpart, `DESKTOP_TEST_HOME` to the disposable Rust profile root and
`FAKE_CUA` to the executable fixture. Use unoccupied values for both port variables in the test environment.

```bash
set -euo pipefail
: "${RUST_HERMES:?}" "${DESKTOP_APP:?}" "${DESKTOP_TEST_HOME:?}" "${FAKE_CUA:?}"
: "${DESKTOP_HTTP_PORT:?}" "${DESKTOP_RPC_PORT:?}"
export HERMES_DESKTOP_BRIDGE_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export HERMES_DESKTOP_OPERATOR_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export PORT_TUI_WS="$DESKTOP_RPC_PORT"
desktop_url="http://127.0.0.1:$DESKTOP_HTTP_PORT"
HERMES_HOME="$DESKTOP_TEST_HOME" HERMES_CUA_DRIVER_CMD="$FAKE_CUA" "$RUST_HERMES" tui-gateway &
desktop_rpc_pid=$!
HERMES_HOME="$DESKTOP_TEST_HOME" "$RUST_HERMES" dashboard --port "$DESKTOP_HTTP_PORT" --no-open &
desktop_http_pid=$!
trap 'kill "$desktop_rpc_pid" "$desktop_http_pid" 2>/dev/null || true' EXIT
curl --fail --silent --retry 10 --retry-connrefused "$desktop_url/api/health" |
  python3 -c 'import json,sys; assert json.load(sys.stdin)["status"]=="ok"; print("desktop health ok")'
(
  cd "$DESKTOP_APP"
  env -u HERMES_DESKTOP_BRIDGE_KEY -u HERMES_DESKTOP_OPERATOR_TOKEN \
    HERMES_HOME="$DESKTOP_TEST_HOME" HERMES_DESKTOP_USER_DATA_DIR="$DESKTOP_TEST_HOME/electron-test" \
    HERMES_DESKTOP_REMOTE_URL="$desktop_url" HERMES_DESKTOP_REMOTE_TOKEN="$HERMES_DESKTOP_OPERATOR_TOKEN" \
    pnpm run dev
)
```

1. Expect `desktop health ok` and a connected profile in Electron, followed by working session list,
   open, rename, stop and resume. Send `Reply only DESKTOP_READY`. Expect one assistant bubble containing
   `DESKTOP_READY`, live tool/turn completion and the same stored row after reconnect and app restart.
2. Enable `computer_use.enabled` for the fixture profile and start a fresh authenticated desktop turn.
   Request capture followed by an input. Expect a real approval card. Deny and confirm the fake-driver log
   contains no action call. Approve background once and see one input. Request foreground and confirm
   another card. Close the window at that prompt and confirm no foreground call made it to the driver.
3. Ask the agent to focus the files pane, open a harmless local preview served on loopback, read it, and close it.
   Check owner-only events. Enable `display.message_reactions`, react to the last user row, reload and check
   that it persists. Exercise tour, theme, terminal read and close-view with an owned test terminal.
4. Use an ordinary dashboard token and an unauthenticated socket in the integration fixture. Both fail to
   acquire Desktop authority or see the test approval. Replay lines keep one sequence per event. Link any
   conditional E01 patch and record Electron, Rust and driver versions used.

A live model test needs a real provider account or a compatible local model. Use a graphical console with a real,
permitted cua-driver to verify native capture and input on each supported OS. A real macOS test needs the operating
system's Screen Recording and Accessibility grants. Fake driver success verifies the wire and gating only.
