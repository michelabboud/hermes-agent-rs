# Dashboard kanban

**Goal.** Open Kanban in the dashboard, browse and change cards, inspect runs and artifacts, manage boards, and see
changes from other clients without reloading. The existing dashboard login applies to every operation.

**State today.** `hermes_daemon::http` merges the dashboard routers without a kanban router. `hermes-kanban` owns
`KanbanDb` and its task lifecycle. `register_kanban_tools_with_config` and `KanbanDriver` use profile-local
`kanban.db`. The Python plugin declares 48 routes, including one WebSocket.

**Upstream reference.** Rust base `2c2ff29`, Python reference `ecd19a0aa5`.

 `plugins/kanban/dashboard/plugin_api.py` owns the wire contract. The adjacent
`manifest.json` advertises the `/kanban` tab. `hermes_cli/kanban_db*.py` owns board storage and state transitions.

**Threat sketch.** Mode used for this plan is sensitive because cards and logs can contain personal data.
- Anonymous clients and other browser origins enter through HTTP and WebSocket. Reuse dashboard admission.
- A dashboard operator can change cards and run state. Bind every operation to one admitted profile and board.
- File paths, filenames, and import payloads enter through the API. Confine storage, bound bytes, and treat files as data.
- Tool and dispatcher writes can race requests. Use kernel transactions and compare run identities before changes.
- Logs and errors can contain credentials. Return only the dashboard-safe fields and redact diagnostic text.

**Decisions**

- Use native Axum handlers under the upstream prefix. Calling Python adds a second runtime and database writer.
- Use the Rust kernel and its schema as the source of truth. Use compatibility projections for Python wire shapes.
- Store named boards by profile. Reuse the profile default DB so existing cards stay visible.
- Pin board selection once per call. Process-wide environment changes would send concurrent calls to the wrong board.
- Keep transport, file and lifecycle judgement in small STRONG tasks. Handler tasks receive fixed interfaces.
- Confine transfer paths to board-exports staging so the API can handle portable artifacts without generic file access.
  The upstream native dialog's arbitrary server paths need a separate filesystem authorization model.
- Reclaim native turns cooperatively using their existing lease proof. Subprocess signals are the Python worker's
  mechanism, which cannot identify an independently owned Rust turn.
- Reuse the shipped Kanban plugin assets. Rebuilding or cloning the frontend introduces another UI to maintain.

**Interfaces**

All paths in the inventory below are relative to `/api/plugins/kanban`. Handler request/response details are in
the owning tasks. Coverage is 47 HTTP operations and one WebSocket, counted by decorators in `plugin_api.py`.

The API root file is `crates/hermes-daemon/src/dashboard_api_kanban.rs`. A task's "root router" means that file.
New endpoint modules live in `crates/hermes-daemon/src/dashboard_api_kanban/`; each exports
`fn routes() -> axum::Router<DashboardState>` to the API root. All status codes refer to the dashboard listener.

- `DashboardState = Arc<RuntimeState>` and `profile_home(&DashboardState, None) -> Result<PathBuf,Response>`
  are existing daemon interfaces. Bind normal dashboard HTTP and upgrades inside `http::dashboard_router`.
- Query `board` is optional for task/run/board-content operations. Default profile's DB stays
  `<home>/kanban.db`; its board dir is `<home>/kanban`. Named boards live in `<home>/kanban/boards/<slug>`.
  Explicit slug → `HERMES_KANBAN_BOARD` → `<home>/kanban/current` → `default`. An explicit value always wins.
  Runtime `HERMES_KANBAN_DB` and `HERMES_KANBAN_HOME` cannot redirect dashboard DB resolution. Worker pins
  are typed Rust grants. Kernel-owned tables are the only source of card/run/event state.
- `KResult<T> = Result<T,axum::response::Response>`. Domain body `{"detail":str}` for errors.
  HTTP success defaults to 200, including create/delete. Body optional fields accept null where declared
  as Option. No request body means absent. Unknown JSON fields are ignored like Pydantic's default.
  Extractor syntax/type failures give 422, size caps 413. HTTP guard refusals use the existing guard body.
- `board_call(state,board,f)` gives a resolved `BoardRef` and `KanbanDb` to a blocking closure. Capture
  `KanbanDb::board_identity()` for work spanning an await. `pinned_board_call(board,identity,f)` revalidates
  before mutation. The app never switches a process environment variable to serve a request.
- `Card` is K03's task projection. `Comment` is `{id,task_id,author,body,created_at}`. `Run` and `Event`
  have the Python keys, with `metadata` and `payload` decoded as JSON. `Attachment` uses `size` and the
  Python field names. Dates are Unix seconds or null, and numeric ids are signed 64-bit integers.
- Auth inputs are the existing `hermes_dashboard_token` cookie, `Authorization: Bearer <token>` and
  `X-Hermes-Token` for protected HTTP. WebSockets use `ticket` or `token`, with the same Host/Origin checks
  as chat. Model options requires a token on GET. Preserve the dashboard's loopback-only read admission.
- `BoardRef { home:PathBuf, slug:String, dir:PathBuf, db:PathBuf }` is daemon-owned. Kernel-owned
  `KanbanDb::board_identity(&self) -> KanbanResult<String>` guards stale work. An archived or replaced board
  cannot receive a delayed write or continue emitting events on the old cursor.
- Reuse `KanbanDb::get_task(&self,&str) -> KanbanResult<Option<Task>>` and the kernel's TaskStatus,
  TaskRun, TaskEvent and TaskAttachment from hermes-kanban. The transport helpers `wire::task_json`,
  `run_json`, `event_json`, `attachment_json`, and `read::require_task` live under the API root.
- `KanbanDb::link_tasks_with_gate(&self,&str,&str,i64) -> KanbanResult<bool>` yields the ready-to-todo gate.
  `KanbanDb::dashboard_drag(&self,&str,TaskStatus,i64) -> KanbanResult<bool>` handles atomic direct moves.
  Worker revocation is fenced by run id, and in-process turns see revocation via their existing heartbeat.
- Settings, request defaults and new SQL statements are specified in the tasks that own the writes.
  No dependency additions. Python archive interchange uses the existing tar/gzip crate, with explicit bounds.

| Method | Path | Python handler | Rust owner or missing kernel seam |
|---|---|---|---|
| GET | /board | get_board_endpoint | K03–K04 card_facts, K08c diagnostics |
| GET | /tasks/{task_id} | get_task | K04 get_task/list history, K08c diagnostics |
| POST | /tasks | create_task | K05 create_task/create_task_with_project |
| GET | /tasks/{task_id}/attachments | list_task_attachments | K12 list_attachments |
| POST | /tasks/{task_id}/attachments | upload_task_attachment | K11–K12 store_attachment + shared blob writer |
| GET | /attachments/{attachment_id} | download_attachment | K11–K12 add get_attachment |
| DELETE | /attachments/{attachment_id} | remove_attachment | K11–K12 add remove_attachment_row |
| PATCH | /tasks/{task_id} | update_task | K06–K07 status kernels, edit_task |
| DELETE | /tasks/{task_id} | delete_task | K05 delete_task |
| POST | /tasks/{task_id}/comments | add_comment | K05 add_comment |
| POST | /links | add_link | K05–K06 add link_tasks_with_gate |
| DELETE | /links | delete_link | K05 unlink_tasks |
| POST | /tasks/bulk | bulk_update | K07 status and edit kernels, K10a fenced reclaim |
| GET | /diagnostics | list_diagnostics | K08–K08c add pure diagnostics/projection |
| GET | /workers/active | list_active_workers | K09 add active_worker_rows |
| GET | /runs/{run_id} | get_run_endpoint | K09 add get_run |
| GET | /runs/{run_id}/inspect | inspect_run_endpoint | K09b add daemon process inspection |
| POST | /runs/{run_id}/terminate | terminate_run_endpoint | K10 add expected-run check in K10a |
| POST | /tasks/{task_id}/reclaim | reclaim_task_endpoint | K10 reclaim_dashboard_run |
| POST | /tasks/{task_id}/specify | specify_task_endpoint | K25 specify_triage_task + K23 aux |
| POST | /tasks/{task_id}/reassign | reassign_task_endpoint | K10 add reassign_dashboard_task in K10a |
| POST | /estimate | estimate_text_endpoint | K24 add estimator over K23 aux |
| POST | /tasks/{task_id}/estimate | estimate_task_endpoint | K24 get_task + estimator |
| GET | /config | get_config | K01 dashboard config read |
| GET | /home-channels | get_home_channels | K19 add home resolution, K18 list_notify_subs |
| POST | /tasks/{task_id}/home-subscribe/{platform} | subscribe_home | K19 add K18 subscribe_home |
| DELETE | /tasks/{task_id}/home-subscribe/{platform} | unsubscribe_home | K19 add K18 unsubscribe_home |
| GET | /stats | get_stats | K13 list_tasks + aggregation |
| GET | /assignees | get_assignees | K13 list_tasks + enumerate_profiles |
| GET | /tasks/{task_id}/log | get_task_log | K13 log read and K26l log production |
| POST | /dispatch | dispatch | K26d Dispatcher::tick_with_caps via K26c/K26e |
| GET | /model-options | model_options | K20 model inventory/curated listing |
| GET | /projects | list_kanban_projects | K14–K14a add list_board_projects |
| GET | /boards | list_boards | K14 discover_boards and status counts |
| POST | /boards | create_board_endpoint | K15 add put_board in K15a |
| PATCH | /boards/{slug} | rename_board | K15 put_board |
| DELETE | /boards/{slug} | delete_board | K15 add remove_board in K15a |
| POST | /boards/{slug}/export | export_board_endpoint | K17 add snapshot_board and tar boundary |
| POST | /boards/import | import_board_endpoint | K17 add import_board_rows and tar boundary |
| POST | /boards/{slug}/switch | switch_board | K15 add set_current_board in K15a |
| GET | /profiles | list_profile_roster | K21 profile_names/skills plus profile.yaml |
| PATCH | /profiles/{profile_name} | update_profile_description | K21 add write_description |
| POST | /profiles/{profile_name}/describe-auto | auto_describe_profile | K24b add K23 auxiliary describer |
| POST | /tasks/{task_id}/decompose | decompose_task_endpoint | K25b decompose_triage_task/specify_triage_task |
| GET | /workflow | get_workflow | K20 add default workflow projection |
| GET | /orchestration | get_orchestration_settings | K22 read config and resolve roster |
| PUT | /orchestration | set_orchestration_settings | K22 config write lock and validation |
| WS | /events | stream_events | K27 add cursor queries in K27a; use chat admission |

**Tasks**

| ID | Title | Size | Depends on | HOT files |
|---|---|---|---|---|
| K01 | Dashboard entry, admission and preferences | S **STRONG** | — | http.rs, dashboard_api.rs, daemon lib.rs |
| K02 | Select and open an owned board | M **STRONG** | K01 | kanban API root, daemon lib.rs, kanban db.rs |
| K03 | Board reads and wire projections | M | K02 | kanban API root, kernel lib.rs |
| K04 | Board and task drawer | M | K03 | kanban API root |
| K06 | Transactional dashboard moves | M **STRONG** | K03 | kernel.rs |
| K08 | Diagnostic inputs, graph and liveness rules | M | K03 | kernel lib.rs |
| K08b | Diagnostic failure and event rules | M | K08 | — |
| K08c | Diagnostic projections for three readers | M | K04, K08b | kanban API root, dashboard_read.rs |
| K09 | Run and active-worker reads | M | K03 | kanban API root, dashboard_read.rs |
| K09a | Record worker identity for inspection | S | K09 | kernel.rs, kanban_driver.rs |
| K09b | Inspect recorded workers | S **STRONG** | K09, K09a | runs.rs, daemon lib.rs |
| K10a | Fenced reclaim and reassignment in the kernel | M **STRONG** | K06 | kernel.rs |
| K10 | Run terminate, task reclaim and reassign | S | K09, K10a | runs.rs |
| K07 | Patch and bulk edits | M | K04, K06, K10a | kanban API root |
| K11 | Shared artifact services | M **STRONG** | K03 | kernel.rs, kanban_tools.rs |
| K12 | Multipart and attachment endpoints | M **STRONG** | K04, K11 | kanban API root, dashboard_api_files.rs |
| K13 | Stats, assignees and worker-log reads | M | K04 | kanban API root |
| K14a | Read project references | S | K02 | kernel.rs |
| K14 | Board metadata, list and projects | M | K14a | kanban API root, kanban_boards.rs, dashboard_api_files.rs |
| K05 | Create and delete cards, comments and links | M | K04, K06, K14 | kanban API root |
| K15a | Serialized board publication and removal | M **STRONG** | K14 | kanban API root, kanban_boards.rs, daemon lib.rs |
| K15 | Create, edit, switch and remove boards | M | K15a | boards.rs |
| K18 | Subscription rows and inheritance | M | K06 | kernel.rs, kernel lib.rs |
| K16 | Bounded Python-compatible archive framing | M **STRONG** | K01 | daemon lib.rs, skills tar.rs |
| K16b | Safe transfer of kanban rows | M **STRONG** | K18 | kernel lib.rs |
| K17 | Filesystem transfer endpoints | M **STRONG** | K15a, K16, K16b | kanban API root |
| K19 | Home-channel resource routes | M | K04, K18 | kanban API root, dashboard_api_messaging.rs |
| K20 | Workflow and curated model options | M | K01 | kanban API root, dashboard_api.rs, models.rs |
| K21 | Profile roster and description metadata | M | K01 | kanban API root, dashboard_api.rs |
| K22 | Orchestration settings | M | K21 | kanban API root, dashboard_api.rs |
| K23 | Auxiliary completion seam | M | K01 | kanban API root |
| K24 | Estimates from text and saved tasks | S | K04, K23 | kanban API root |
| K24b | Automatic profile description | S | K21, K23 | kanban API root, profiles.rs |
| K25 | Specify a triage card | S | K15a, K23 | kanban API root |
| K25b | Decompose a triage card | M | K21, K22, K25 | kanban API root |
| K26a | Trusted worker board binding | M **STRONG** | K11 | kanban_tools.rs |
| K26b | Thread the board grant into the production worker | M **STRONG** | K26a | kanban_driver.rs, turn_factory.rs |
| K26w | Compute an owned worker workspace | M **STRONG** | K26b | kanban_driver.rs, daemon lib.rs |
| K26l | Record bounded in-process worker logs | S | K26w | kanban_driver.rs, daemon lib.rs |
| K26p | Dispatch eligibility and receipt tuples | M | K06 | dispatch.rs |
| K27a | Board-wide event cursor queries | S | K03 | kanban db.rs, dashboard_read.rs |
| K26c | Board discovery and dispatch receipts | M **STRONG** | K15a, K26l, K26p, K27a | kanban_driver.rs, daemon lib.rs |
| K26e | Hook nudges to the active driver | M **STRONG** | K26c | state.rs, serve.rs, kanban_driver.rs |
| K26d | Dashboard dispatch and preview | M **STRONG** | K26e | kanban API root |
| K19b | Deliver home notifications | M **STRONG** | K19, K26c | supervisor.rs, daemon lib.rs, notify.rs |
| K27 | Authenticated live event stream | M **STRONG** | K15a, K27a | kanban API root, dashboard_api_chat.rs, http.rs |
| K28 | Existing dashboard plugin integration | S | K05, K27 | dashboard_api_ext.rs |

### K01 · Dashboard entry, admission and preferences · S · STRONG

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban.rs` (`routes`, `detail`, `blocking`, `get_config`);
  existing `crates/hermes-daemon/src/lib.rs` (module),
  `crates/hermes-daemon/src/dashboard_api.rs` (share `read_config_file`), and `crates/hermes-daemon/src/http.rs`
  (`dashboard_router`, `dashboard_guard`, router tests).
- **Read first.** Rust `dashboard_router`, `dashboard_guard`, `request_token_matches`, `profile_home`;
  Python `plugin_api.get_config`, `_load_config_or_empty`.
- **Do.**
  1. Declare module and merge `pub fn routes() -> axum::Router<DashboardState>` before the guard layer.
     Mount GET `/config` (no body or query) → 200
     `{"default_tenant":"","lane_by_profile":true,"include_archived_by_default":false,"render_markdown":true}`.
     Load `dashboard.kanban` via `dashboard_api::read_config_file` on the serving profile.
     Make that reader `pub(crate)` for reuse. Missing or
     unreadable config uses those defaults. Use the named keys only.
  2. Keep Host checks on every route, existing browser-origin and cookie/Bearer/X-Hermes-Token checks on writes.
     Extend the GET/HEAD token rule for `/api/model/options` to `/api/plugins/kanban/model-options`.
     Include `/api/plugins/kanban/events` in the existing WebSocket origin branch when that route lands.
     Other HTTP GETs inherit the read-only loopback exemption. Rust boot remains loopback-only.
  3. Define `type KResult<T> = Result<T, axum::response::Response>` and
     `fn detail(status: StatusCode, message: impl Into<String>) -> Response` with `{"detail":message}`.
     Define `async fn blocking<T: Send + 'static>(f: impl FnOnce() -> KResult<T> + Send + 'static)
     -> KResult<T>` via `tokio::task::spawn_blocking`. Join failure → 500 `kanban operation failed`.
     Add `fn storage_error(error: KanbanError) -> Response` for scrubbed 500 and
     `fn bad_body() -> Response` returning 422 `{"detail":"invalid request parameters"}`.
     For typed extraction use Axum `Result<Json<T>,JsonRejection>`, `Result<Query<T>,QueryRejection>` or path
     equivalent when coercion can fail. Map validation rejections to bad_body, preserve 413 for size and
     existing guard errors. Pydantic's field-by-field 422 array is a documented Rust difference.
     Each endpoint group registers exact full paths in its own `routes()` and merges them in this root.
- **Tests first.** In `http.rs`, `kanban_preferences_under_dashboard_guard`: default GET gives the four keys,
  `Host: outside.test` gives 403, and tokenless POST to a kanban path gives 401. GET would be 404 before.
- **Accept.** `cargo test -p hermes-daemon kanban_preferences_under_dashboard_guard` → 1 pass.
- **If.** The bootstrap profile is `default`. Resolve through `profile_home(&state, None)` for these upstream
  routes. Board is an independent selector. The actual listener guard owns local admission.

### K02 · Select and open an owned board · M · STRONG

- **Files.** New `crates/hermes-daemon/src/kanban_boards.rs` (`BoardRef`, `normalize_slug`, `select_board`);
  existing `crates/hermes-daemon/src/lib.rs` (module), `crates/hermes-kanban/src/db.rs` (`KanbanDb::board_identity`),
  and `crates/hermes-daemon/src/dashboard_api_kanban.rs` (`board_call`, `pinned_board_call`).
- **Read first.** Rust `profile_home`, `KanbanDb::open`, `KanbanDriver::tick_cycle_at`, `confine_named_profile`;
  Python `_resolve_board`, `_normalize_board_slug`, `board_dir`, `get_current_board`, `_dir_holds_board`.
- **Do.**
  1. `pub(crate) struct BoardRef { pub home: PathBuf, pub slug: String, pub dir: PathBuf, pub db: PathBuf }`.
     `pub(crate) fn normalize_slug(raw: &str) -> Result<Option<String>, String>` trims, ASCII lowercases and
     validates `[a-z0-9][a-z0-9_-]{0,63}`. Empty returns None. Failure text:
     `invalid board slug '<raw>': must be 1-64 chars, lowercase alphanumerics / hyphens / underscores,`
     ` not starting with '-' or '_'` (one line).
  2. `pub(crate) fn select_board(home: &Path, raw: Option<&str>) -> Result<BoardRef, BoardError>`.
     `BoardError` variants `Invalid(String), Missing(String), Archived(String), Storage`.
     Default dir `<home>/kanban`, DB `<home>/kanban.db`. Named dir `<home>/kanban/boards/<slug>`,
     DB `<dir>/kanban.db`. Named boards require regular `board.json`; read its boolean `archived` (default false).
     For omitted or blank raw, try a valid live `HERMES_KANBAN_BOARD`, then `<home>/kanban/current`
     (strip UTF-8 BOM, trim), then `default`. Use only a trusted daemon environment value as a slug.
     Ignore stale or archived pointers. Explicit unknown → 404 `board '<slug>' does not exist`.
     Explicit archived → 404 `board '<slug>' is archived`. Malformed explicit → 400 with slug message.
  3. Reject symlinks under the profile path in `kanban`, `boards`, the slug directory, DB, and metadata.
     Check ancestors before creating anything, including existing SQLite sidecars. A named read needs an existing DB.
     Default DB may initialize on first request. During schema initialization insert a UUID into kanban_meta
     via `INSERT OR IGNORE INTO kanban_meta(key,value) VALUES ('dashboard_board_id',?1)`.
     `pub fn board_identity(&self) -> KanbanResult<String>` reads that row. Snapshots can retain it;
     imports start with a new id in their owned, initialized database. Dashboard access uses the admitted
     profile directory. `HERMES_KANBAN_DB`, `HERMES_KANBAN_HOME` and client paths cannot redirect it.
     Worker DB pins remain scoped to the worker grant.
  4. `async fn board_call<T: Send + 'static>(state: DashboardState, board: Option<String>,`
     `f: impl FnOnce(BoardRef, KanbanDb) -> KResult<T> + Send + 'static) -> KResult<T>`.
     Resolve home and select/open inside `blocking`. `async fn pinned_board_call<T: Send + 'static>(
     board:BoardRef, identity:String, f:impl FnOnce(BoardRef,KanbanDb)->KResult<T>+Send+'static)
     -> KResult<T>` revalidates the explicit slug and UUID, returning 409 `board was replaced` on UUID change.
     Use the first call to capture the BoardRef and UUID before a provider call or multipart read.
     Map Storage and SQL/I/O failures to 500
     `kanban operation failed`. Log no paths, errors from storage, bodies or auth values to the client.
- **Tests first.** In `kanban_boards.rs`, `board_selection_confines_and_pins`: two fixtures with distinct DB paths,
  pointer switch after selection leaves first BoardRef intact, traversal is invalid, unknown/archived raises the named
  variant, Unix symlink to a temp sibling is refused. There is no selector today.
- **Accept.** `cargo test -p hermes-daemon board_selection_confines_and_pins` → 1 pass.
- **If.** A metadata-only or DB-only directory can be a failed publication. Treat it as missing; never initialize it.

### K03 · Board reads and wire projections · M

- **Files.** New `crates/hermes-kanban/src/dashboard_read.rs` (`BoardFilter`, `CardFacts`, `KanbanDb::card_facts`);
  existing `crates/hermes-kanban/src/lib.rs` (module), new `crates/hermes-daemon/src/dashboard_api_kanban/wire.rs`
  (`task_json`, `run_json`, `event_json`, `attachment_json`), root kanban router (`mod wire`).
- **Read first.** Rust `list_tasks`, `TASK_COLUMNS`, `task_from_row`, `run_from_row`, `TaskAttachment`;
  Python `_task_dict`, `_attachment_dict`, `task_age`, `get_board`, `Run.from_row`, `Event.from_row`.
- **Do.**
  1. Add `pub struct BoardFilter` with `tenant, workflow_template_id, current_step_key: Option<String>` and
     `include_archived: bool`, derive Default. Add `pub fn card_facts(&self, filter: &BoardFilter)
     -> KanbanResult<(Vec<CardFacts>, Vec<String>, i64)>`. Return the facts in dispatch order, all distinct
     non-null tenants in lexical order, and `COALESCE(MAX(task_events.id),0)`. Run in one SQLite read transaction.
     Filter via bound `(?N IS NULL OR column=?N)` predicates. Use `TASK_COLUMNS` and `task_from_row` with an
     outer SELECT or explicitly qualify columns. Archived filter is independent of tenant/workflow filters.
  2. `pub struct CardFacts` fields `task: Task`, `workflow_template_id, current_step_key, summary: Option<String>`,
     `current_run_started_at: Option<i64>`, `parents, children, children_done, comments: i64`.
     Load workflow columns already in `tasks`. For summary use non-null/nonempty rows ordered by
     `COALESCE(ended_at,started_at) DESC,id DESC`; partition by task id for batch lookup, and find the current run
     by `id=tasks.current_run_id AND task_id=tasks.id`. Roll up links and comments by id in aggregate queries.
     Count a child as done only when its status is `done`. Avoid one SQL call per card. Get tenant list and cursor
     from the same snapshot so an update cannot disappear between the board GET and WebSocket replay.
  3. `fn task_json(card: &CardFacts, now: i64, preview: bool) -> Value`. Serialize Python `Task` keys by name:
     start with Rust `Task`, drop `worker_started_at,pr_url,pr_expected_head_sha`, add the two workflow fields,
     `latest_summary` and `current_run_started_at`. Card summary is first 200 Unicode chars (empty → null).
     `age` has `created_age_seconds=now-created_at`, `started_age_seconds=now-started_at` or null, and
     `time_to_complete_seconds=completed_at-(started_at or created_at)` or null.
     Preview adds `link_counts:{parents,children},comment_count,progress:{done,total}|null`.
     `run_json(&TaskRun) -> Value` drops `worker_started_at`, decodes `metadata` to object or null.
     `event_json(&TaskEvent) -> Value` decodes `payload` to JSON or null. Preserve field names including `run_id`.
     `attachment_json(&TaskAttachment) -> Value` emits `id,task_id,filename,content_type,size,uploaded_by,stored_path,
     created_at` (one JSON object), with `size` from `size_bytes`. Diagnostic fields land in K08.
- **Tests first.** In `dashboard_read.rs`, `card_facts_filter_and_capture_cursor`: two tenants, archived row,
  linked child, comment and two runs, newest summary null. Expect filter, accurate counts and earlier non-null
  summary, correct active run and shared cursor. In `wire.rs`, `python_card_wire`: multibyte 201-char summary,
  object metadata and malformed event JSON. Helpers are absent before.
- **Accept.** `cargo test -p hermes-kanban card_facts_filter_and_capture_cursor` and
  `cargo test -p hermes-daemon python_card_wire` → one pass each.
- **If.** Keep the internal Task struct stable. Read workflow values separately within the transaction.

### K04 · Board and task drawer · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/read.rs` (`get_board`, `get_task`,
  `known_assignee_names`, `require_task`, `routes`); existing root kanban router (register).
- **Read first.** Rust `list_comments`, `list_runs`, `list_events`, `parent_ids`, `child_ids`,
  `list_attachments`, `enumerate_profiles`; Python `get_board`, `get_task`, `_links_for`, `_link_tasks`,
  `DEFAULT_WORKFLOW`.
- **Do.**
  1. GET `/board` query `board?,tenant?,include_archived=false,workflow_template_id?,current_step_key?`.
     Use `card_facts` → `{"columns":[{"name":str,"tasks":[Card]}],"tenants":[str],"assignees":[str],`
     `"latest_event_id":int,"now":int}`. Columns are `triage,todo,scheduled,ready,running,blocked,review,done`
     in that order, then `archived` iff requested. Done sorts by completed_at descending nulls last then id
     descending. Queue lanes preserve priority DESC, created_at ASC. Assignee names are a sorted union of
     installed profiles and assignees on non-archived cards. Define
     `fn known_assignee_names(db: &KanbanDb, home: &Path) -> KResult<Vec<String>>` for K13.
  2. GET `/tasks/{task_id}` query `board?,run_state_type?,run_state_name?` → `{"task":Card,"comments":[Comment],`
     `"events":[Event],"attachments":[Attachment],"links":{"parents":[str],"children":[str]},`
     `"link_tasks":[{"id":str,"title":str,"status":str}],"child_results":[{"id":str,"title":str,"status":str,`
     `"latest_summary":str|null,"result":str|null}],"runs":[Run]}`. Use kernel history reads and full summaries.
     Sort link ids, parents first in link_tasks, dedup there. Skip a linked row missing at read. Filter runs
     in memory on exact `status` or `outcome`, then order by started_at and id ascending. Use facts keyed by task id.
     If a linked child is archived, still include it and its summary in the drawer.
  3. `fn require_task(db: &KanbanDb, task_id: &str) -> KResult<Task>` → 404 `task <id> not found`.
     Return 400 `run_state_type and run_state_name must be passed together or omitted` for one missing;
     400 `run_state_type must be 'status' or 'outcome'` for an unknown type. Shared malformed/missing board errors apply.
- **Tests first.** In `read.rs`, `board_columns_and_drawer_wire`: create linked fixture with a finished parent,
  comments, archived row and overview filter. Expect ordering, drawer keys, invalid filter 400 and missing task 404.
  Before, both paths 404.
- **Accept.** `cargo test -p hermes-daemon board_columns_and_drawer_wire` → 1 pass.
- **If.** Never sort or gate by a run's outcome unless the query selects that field. A repeated drawer GET may see
  a later snapshot than the board.

### K06 · Transactional dashboard moves · M · STRONG

- **Files.** Existing `crates/hermes-kanban/src/kernel.rs` (`KanbanDb::dashboard_drag`,
  `KanbanDb::link_tasks_with_gate`, `link_tasks_at`); existing `crates/hermes-kanban/tests/kernel_tests.rs`.
- **Read first.** Rust `promote_task`, `reopen_review_task`, `reclaim_task`, `retry_status_for_run`, `end_run`,
  `link_tasks_at`, `db::parents_satisfied`; Python `_set_status_direct`,
  `invalidate_descendants_for_parent_reopen`, `link_tasks`, `_would_cycle`.
- **Do.**
  1. `pub fn dashboard_drag(&self, id: &str, target: TaskStatus, now: i64) -> KanbanResult<bool>`.
     Only ready/todo/triage. In one `write_txn`, read current status and guard ready on parents done/archived.
     Running→ready uses `retry_status_for_run`: review retry remains review with satisfied parents, todo otherwise.
     Clear claim lock/expiry, pid/fingerprint, close the current run as reclaimed with
     `status changed to <effective> (dashboard/direct)`, append `status` with `status,requested_status`.
     Book by old run identity and never by an HTTP-supplied PID. Kernel remains signal-free.
  2. On done/archived→open, recursively demote descendants in ready/review/running/done to todo. Use
     `WITH RECURSIVE descendants(id) AS (SELECT child_id FROM task_links WHERE parent_id=?1 UNION
     SELECT l.child_id FROM task_links l JOIN descendants d ON l.parent_id=d.id)` (one SQL statement).
     Close descendant running attempts as reclaimed in the same transaction. Copy event kind/payload and
     reset fields from Python `invalidate_descendants_for_parent_reopen`. Post-commit readiness uses the
     existing `recompute_ready`. Workers use the existing lease-loss cancellation and run-id fence.
  3. `pub fn link_tasks_with_gate(&self, parent: &str, child: &str, now: i64) -> KanbanResult<bool>` returns
     demoted, while the existing `link_tasks_at` continues returning inserted. Share a private txn helper
     giving both booleans. Dashboard variant checks self, missing ids, running child and cycle before insertion.
     Use Python messages `a task cannot depend on itself`, `unknown task(s): <ids>`,
     `cannot link <parent> -> <child>: child is already running`,
     `linking <parent> -> <child> would create a cycle`. Cycle means child can already reach parent.
     Record `linked` with `parent,child`; inherit subscriptions once K18 runs.
- **Tests first.** `dashboard_reopen_demotes_transitive_descendants`: done parent, done child, running grandchild,
  reopen to triage, assert two demotions, closed run, audit events and old run cannot complete.
  `dashboard_link_distinguishes_added_from_gated`: done parent creates edge with false gate, open parent gates,
  a back edge errors, and existing insert semantics survive. API absent before.
- **Accept.** `cargo test -p hermes-kanban dashboard_` → both kernel cases pass.
- **If.** Use the kernel's internal helpers on the existing transaction. A nested `write_txn` can deadlock.

### K08 · Diagnostic inputs, graph and liveness rules · M

- **Files.** New `crates/hermes-kanban/src/diagnostics.rs` (`Diagnostic`, `DiagnosticAction`, `DiagInput`,
  `DiagConfig`, `graph_and_liveness`), existing `crates/hermes-kanban/src/lib.rs` (module).
- **Read first.** Rust `Task`, `TaskEvent`, `TaskRun`, `unsatisfied_parents`;
  Python `Diagnostic`, `DiagnosticAction`, `_rule_stuck_in_blocked`, `_rule_stranded_in_ready`,
  `_rule_stale_running`, `_rule_review_dependency_deadlock`, `_rule_running_with_open_parents`.
- **Do.**
  1. Public `Diagnostic` serializes `kind,severity,title,detail:String; actions:Vec<DiagnosticAction>;`
     `first_seen_at,last_seen_at,count:i64; run_id:Option<i64>; data:Value`. Action has
     `kind,label:String,payload:Value,suggested:bool`. Use {} for empty payload/data and null run_id.
     `pub struct DiagInput<'a>`: `task:&'a Task,events:&'a [TaskEvent],runs:&'a [TaskRun],`
     `parents,children:&'a [(String,TaskStatus)],now:i64,local_host_prefix:&'a str,live_worker:bool,`
     `config:&'a DiagConfig`. `DiagConfig` carries `failure_threshold,crash_threshold,blocked_stale_hours,`
     `stranded_threshold_seconds,stale_running_grace_seconds` (defaults 2, 2, 24, 1800, 3600), and
     bools `auto_decompose,main_model_visible,decomposer_explicit,specifier_explicit,has_runtime_config`.
  2. `pub fn graph_and_liveness(input: &DiagInput<'_>) -> Vec<Diagnostic>`. Port the five named Python rules in
     source order including titles, detail, actions and data keys, with no writes. Only `todo` children count
     for review deadlock; `done` and `archived` parents satisfy the running card. Stuck blocked clears after
     later comment/unblock. Stranded excludes unassigned/claimed, uses latest created/promoted/reclaimed/unblocked
     or creation time. Stale claim excludes foreign host, recent heartbeat (≤3600s) and verified live worker;
     collect PID history from spawned/worker_bound on current run only. Severity ages at 1×, 2×, 6×.
     Never interpolate unsanitized errors into messages. Treat an unverified worker as live for stale diagnosis.
- **Tests first.** In `diagnostics.rs`, `diagnostic_graph_and_age_boundaries`: thresholds just below/at,
  archived parent excluded, 2× stranded is error, fresh heartbeat suppresses stale, comment clears blocked.
  Module absent before.
- **Accept.** `cargo test -p hermes-kanban diagnostic_graph_and_age_boundaries` → 1 pass.
- **If.** Linux process inspection belongs in daemon. The kernel consumes the host prefix and liveness verdict.

### K08b · Diagnostic failure and event rules · M

- **Files.** New `crates/hermes-kanban/src/diagnostics/issues.rs` (`event_issues`, `failure_issues`);
  existing `crates/hermes-kanban/src/diagnostics.rs` (`compute_task_diagnostics`).
- **Read first.** Rust `record_failure`, `route_block`, `TaskEvent`; Python `_active_hallucination_events`,
  `_rule_hallucinated_cards`, `_rule_prose_phantom_refs`, `_rule_repeated_failures`, `_rule_repeated_crashes`,
  `_rule_block_unblock_cycling`, `_rule_triage_aux_unavailable`, `compute_task_diagnostics`.
- **Do.**
  1. `pub fn compute_task_diagnostics(input: &DiagInput<'_>) -> Vec<Diagnostic>`. Add the remaining six rules in
     `issues.rs`. Transcribe each named rule's predicates, title/detail formatting, timestamps, actions, data and
     counts. Port helper semantics from the named Python rules, including outcome labels, legacy failure alias,
     terminal provider override, dedup of phantom ids, and clearing on newer lifecycle events.
  2. Use the exact `_RULES` order as the final tie-breaker. Sort critical/error/warning descending, then
     `last_seen_at` descending. Parse malformed evidence payload as {}. Diagnostics are pure functions over recorded
     facts. Redact the supplied failure excerpt before composing any field containing it.
- **Tests first.** In `issues.rs`, `diagnostic_issue_clearing_and_order`: phantom ids dedup, later clean completion
  clears them, threshold+mixed failure labels, terminal provider evidence, block-loop evidence and triage with no
  model. Assert kind, severity, action kind and data counts. Rules absent before.
- **Accept.** `cargo test -p hermes-kanban diagnostic_issue_clearing_and_order` → 1 pass.
- **If.** A Rust event kind missing from the Python inputs is no evidence for that rule. Keep the rule for imported history.

### K08c · Diagnostic projections for three readers · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/diagnostics.rs` (`attach_diagnostics`,
  `get_diagnostics`, `routes`), existing `crates/hermes-daemon/src/dashboard_api_kanban/read.rs`
  (board/drawer projection),
  existing `crates/hermes-kanban/src/dashboard_read.rs` (`KanbanDb::diagnostic_rows`), root router (register).
- **Read first.** Rust `event_from_row`, `run_from_row`, `pid_lock::process_start_time`, `card_facts`;
  Python `_compute_task_diagnostics`, `_warnings_summary_from_diagnostics`, `list_diagnostics`,
  `config_from_runtime_config`.
- **Do.**
  1. Kernel `pub fn diagnostic_rows(&self) -> KanbanResult<DiagnosticRows>` batches events (exclude heartbeat)
     by task/id, runs by id, and links with parent/child statuses. Reuse existing row decoders; use a single
     snapshot. `DiagnosticRows` contains task-id keyed maps to vecs of TaskEvent, TaskRun and parent/child tuples.
     Resolve config using `kanban.diagnostics.{failure_threshold,spawn_failure_threshold,crash_threshold,`
     `blocked_stale_hours,stranded_threshold_seconds,stale_running_grace_seconds}`. Check the Rust worker
     claim format in Dispatcher::tick_with_caps (`dispatch:<pid>:<task>`) and db::claimer_id's host prefix.
     Failure override wins over
     legacy alias then `kanban.failure_limit` default 2. Carry auxiliary slots and main model visibility.
  2. On board/drawer only attach non-empty `diagnostics` and `warnings:{count,kinds,latest_at,highest_severity}`.
     Counts sum Diagnostic.count by kind, latest_at max, severity max. Omit archive diagnostics on board as upstream.
  3. GET `/diagnostics` query `board?,severity?` → `{"diagnostics":[{"task_id":str,"task_title":str|null,`
     `"task_status":str|null,"task_assignee":str|null,"diagnostics":[Diagnostic]}],"count":int}`.
     Ignore archived. Severity is a minimum, unknown nonempty threshold yields an empty list. Sort tasks by first
     diagnostic severity descending then first last_seen_at descending. Count entries after filtering, not hits.
- **Tests first.** `diagnostics_filter_and_badge` in new module: archived stale row excluded, warning hidden by
  error threshold, bad threshold empty, drawer and board warnings agree. Route missing before.
- **Accept.** `cargo test -p hermes-daemon diagnostics_filter_and_badge` → 1 pass.
- **If.** Missing /proc or unreadable fingerprint is unknown. It cannot prove a worker is dead.

### K09 · Run and active-worker reads · M

- **Files.** Existing `crates/hermes-kanban/src/dashboard_read.rs` (`KanbanDb::get_run`,
  `KanbanDb::active_worker_rows`), new `crates/hermes-daemon/src/dashboard_api_kanban/runs.rs`
  (`require_run`, `get_run`, `list_active_workers`, `routes`), root router (register).
- **Read first.** Rust `list_runs`, `run_from_row`, `run_json`; Python `_require_run`, `get_run_endpoint`,
  `list_active_workers`.
- **Do.**
  1. `pub fn get_run(&self, run_id: i64) -> KanbanResult<Option<TaskRun>>` uses the `list_runs` columns
     and `run_from_row` with `WHERE id=?1`. `fn require_run(db: &KanbanDb, id: i64) -> KResult<TaskRun>`
     maps missing to 404 `run <id> not found`. GET `/runs/{run_id}` → `{"run":Run}`.
  2. `pub fn active_worker_rows(&self) -> KanbanResult<Vec<Value>>`. Join `task_runs r JOIN tasks t ON
     t.id=r.task_id` with `r.ended_at IS NULL AND r.worker_pid IS NOT NULL AND t.status='running'`.
     Order `r.started_at ASC,r.id ASC`. Project the exact keys `run_id,task_id,task_title,task_status,
     task_assignee,profile,worker_pid,started_at,claim_lock,claim_expires,last_heartbeat_at,max_runtime_seconds`.
     GET `/workers/active` → `{"workers":[row],"count":int,"checked_at":int}`. Both accept `board?`.
- **Tests first.** `active_workers_exclude_closed_and_run_lookup` in `runs.rs`: one open pid/run, ended sibling
  and one without PID; only first returned, closed run retrievable, unknown 404.
- **Accept.** `cargo test -p hermes-daemon active_workers_exclude_closed_and_run_lookup` → 1 pass.
- **If.** This is a recorded workers list. Live status belongs to inspection.

### K09a · Record worker identity for inspection · S

- **Files.** Existing `crates/hermes-kanban/src/kernel.rs` (`record_worker_fingerprint`), existing
  `crates/hermes-daemon/src/kanban_driver.rs` (`ProductionKanbanWorker::run`).
- **Read first.** Rust `record_worker_pid`, `Dispatcher::tick_with_caps`, `pid_lock::process_start_time`,
  `ProductionKanbanWorker::run`; Python `kanban_db_dispatch._worker_alive`, `inspect_run_endpoint`.
- **Do.**
  1. `pub fn record_worker_fingerprint(&self, task:&str, run:i64, lock:&str, pid:i64, started:i64) -> KanbanResult<bool>`.
     In one txn update task and task_runs worker_started_at with the recorded PID, same run, same lock and
     running/open predicates; return false if current claim, pid or run differs. Never substitute another PID.
  2. At entry to production `WorkerFn::run` sample current process start via the existing PID guard, attach
     to this WorkerContext's identity. Use no fallback fingerprint if platform has no support. Existing workers
     without a recorded identity remain uninspectable. Avoid provider calls if the claim was already released.
- **Tests first.** `worker_fingerprint_fenced_to_matching_run_and_pid`: current run updates both rows, old run id
  after reclaim cannot change new run, mismatched PID unchanged. API absent before.
- **Accept.** `cargo test -p hermes-kanban worker_fingerprint_fenced_to_matching_run_and_pid` → 1 pass.
- **If.** A PID recorded by the Rust dispatcher identifies its own process. A successful inspection says the
  process exists. The run's open row still controls whether the task owns the claim.

### K09b · Inspect recorded workers · S · STRONG

- **Files.** Existing `crates/hermes-daemon/src/dashboard_api_kanban/runs.rs` (`inspect_run`, `routes`);
  new `crates/hermes-daemon/src/kanban_process_inspect.rs` (`inspect_worker`); existing daemon `lib.rs` (module).
- **Read first.** Rust `pid_lock::process_start_time`, `proc_state_is_dead`;
  Python `inspect_run_endpoint` and `kanban_db_dispatch._worker_alive`.
- **Do.**
  1. GET `/runs/{run_id}/inspect?board=...`, no body. Unknown 404 via `require_run`.
     `fn inspect_worker(run: &TaskRun) -> Value`: 200 `{run_id,alive:false,reason,pid?}` with
     `run already ended`, `no worker_pid recorded` (both omit pid), or `process not found` (include pid).
     A recorded PID only identifies a process if its start fingerprint matches in both samples. An absent or
     unsupported fingerprint gives `reason:"worker identity unavailable"` in place of Python's psutil absence path.
  2. Verified live returns Python keys `run_id,alive:true,pid,cpu_percent,memory_rss_bytes,memory_vms_bytes,
     num_threads,num_fds,status,create_time,cmdline`. Linux read stat/status/fd using fixed numeric PID; report
     unavailable individual metrics as null. Use null CPU for a single sample and [] for command line to avoid
     printing credentials from process arguments. PermissionDenied → `{run_id,alive:true,pid,error:"access denied"}`.
     Non-Linux without a verified backend returns identity unavailable.
- **Tests first.** `inspection_never_reads_reused_pid`: fixture fingerprint mismatch, ended and missing PID all
  return false with their reasons. Inject the stat read in unit tests; never probe an arbitrary PID.
- **Accept.** `cargo test -p hermes-daemon inspection_never_reads_reused_pid` → 1 pass.
- **If.** Linux stat comm can contain spaces or parentheses. Use the existing last-right-parenthesis parser.

### K10a · Fenced reclaim and reassignment in the kernel · M · STRONG

- **Files.** Existing `crates/hermes-kanban/src/kernel.rs` (`reclaim_task`, `reclaim_dashboard_run`,
  `reassign_dashboard_task`), existing `crates/hermes-kanban/tests/kernel_tests.rs`.
- **Read first.** Rust `reclaim_task`, `assign_task`, `retry_status_for_run`, `end_run`, `record_heartbeat`;
  Python `reclaim_task`, `reassign_task`, `terminate_run_endpoint`.
- **Do.**
  1. `pub fn reclaim_dashboard_run(&self, task: &str, expected_run: Option<i64>, reason: Option<&str>,
     now: i64) -> KanbanResult<bool>`. Extract reclaim SQL and event into an internal transaction helper.
     If expected_run is Some, require `tasks.current_run_id` equals it and that run is open and owned by task.
     Do the same status/lock update as `reclaim_task` and clear failure counters in this transaction so a
     concurrent new worker's failure cannot be wiped. Existing public method uses None. A concurrent changed
     run is false. End run, release to correct retry state, append same audit.
  2. `pub fn reassign_dashboard_task(&self, task: &str, assignee: Option<&str>, reclaim_first: bool,
     reason: Option<&str>, now: i64) -> KanbanResult<bool>`. Same transaction for optional reclaim
     (default reason `reassign`) and `assign_task`'s mutation. Reuse normalization, assign event, conditional
     failure reset; missing/currently running without reclaim returns false. Never touch a process from here.
- **Tests first.** `dashboard_stale_run_cannot_reclaim_replacement`: A reclaimed, B begins, expected A is
  refused, B retains lock; exact B reclaim works. `dashboard_reassign_claim_is_atomic`: differs with and
  without reclaim_first. Functions absent before.
- **Accept.** `cargo test -p hermes-kanban dashboard_` → existing dashboard tests and both new cases pass.
- **If.** Production owns the board dispatch lock during its turn. The old turn observes lease loss via
  `ProductionKanbanWorker::spawn_heartbeat`, and its result cannot book into the replacement run.

### K10 · Run terminate, task reclaim and reassign · S

- **Files.** Existing `crates/hermes-daemon/src/dashboard_api_kanban/runs.rs` (`terminate_run`, `reclaim_task`,
  `reassign_task`, `routes`).
- **Read first.** Rust `require_run`, `ProductionKanbanWorker::spawn_heartbeat`, `KanbanDb::reclaim_task`;
  Python `terminate_run_endpoint`, `reclaim_task_endpoint`, `reassign_task_endpoint`.
- **Do.**
  1. POST `/runs/{run_id}/terminate` body `{"reason"?:str}` → `{"ok":true,"run_id":int,"task_id":str}`.
     Unknown 404 `run <id> not found`; closed 409 `run <id> already ended`; false fenced reclaim 409
     `cannot terminate run <id>: task <task_id> is no longer in a reclaimable state`.
     Use exact run id in K10a. Termination is cooperative through Rust lease loss; Python can signal a subprocess.
  2. POST `/tasks/{task_id}/reclaim` same body → `{"ok":true,"task_id":str}`; false → 409
     `cannot reclaim <id>: not in a claimable state (not running, or unknown id)`.
  3. POST `/tasks/{task_id}/reassign` body `{"profile"?:str,"reclaim_first"?:bool=false,"reason"?:str}`
     → `{"ok":true,"task_id":str,"assignee":str|null}`. Empty/null unassigns. Call K10a, false → 409
     `cannot reassign <id>: unknown id, or still running (pass reclaim_first=true to release the claim first)`.
     Each route takes optional `board`.
- **Tests first.** `operator_run_refusals_and_reassign`: unknown run 404, ended 409, exact live run succeeds;
  idle missing reclaim gives 409; assign then clear returns null. Now all three paths 404.
- **Accept.** `cargo test -p hermes-daemon operator_run_refusals_and_reassign` → 1 pass.
- **If.** Reclaim success means the durable claim ended. It may take one heartbeat interval for worker stop.

### K07 · Patch and bulk edits · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/edit.rs` (`UpdateTaskBody`, `BulkTaskBody`,
  `apply_status`, `update_task`, `bulk_update`, `routes`); existing root router (register).
- **Read first.** Rust `assign_task`, `edit_task`, `complete_task_with_metadata`, `request_review_with_metadata`,
  `set_model_override`, `set_reasoning_effort`, `schedule_task`, `block_task`, `reopen_review_task`;
  Python `_STATUS_HANDLERS`, `_patch_status`, `update_task`, `_bulk_apply_one`, `bulk_update`.
- **Do.**
  1. PATCH `/tasks/{task_id}` with `board?` and JSON optional strings `status,assignee,title,body,result,`
     `block_reason,summary,model_override,provider_override,reasoning_effort`, optional int `priority`,
     optional object `metadata`, bool `clear_model_override=false,clear_reasoning_effort=false`.
     Null = omitted. Empty assignee unassigns. Response `{"task":Card|null}`.
  2. `fn apply_status(db: &KanbanDb, id: &str, args: &UpdateTaskBody, now: i64) -> KResult<bool>`.
     Done → `complete_task_with_metadata`, `CompleteOpts{force:true,result,summary,..Default::default()}`;
     review → `request_review_with_metadata` with reviewer (empty → None), force true and metadata;
     blocked → `block_task`, scheduled → `schedule_task` with no deadline, pass reason to both. Keep Rust's
     live lease refusal for block/schedule and return 409. Archived → `archive_task` for PATCH only.
     Ready from blocked/scheduled → `unblock_task`; ready/todo from review → `reopen_review_task`;
     remaining ready/todo/triage → `dashboard_drag`. Running → 400
     `Cannot set status to 'running' directly; use the dispatcher/claim path`. Unknown → 400
     `unknown status: <s>`. False → 409 using Python `_patch_status` and `_open_parent_refusal` messages verbatim.
     Map EmptyCompletion/InvalidInput to 400 validation detail and LiveClaim/PrHeadMismatch to 409
     with the named kernel refusal. Strip `invalid input:` when forwarding the validation detail.
  3. PATCH order: require task, assign unless review defers assignee, status, model, reasoning, priority,
     then title/body. If explicitly empty reviewer and review lands, clear assignee after transition. Trim title;
     blank → 400 `title cannot be empty`. Use `EditTask` for priority and one call for title/body. Assignment
     refused while running → 409. Bad model/reasoning → 400. False mutator after disappearance → 404 `task not found`.
     Keep earlier successes on a later refusal as upstream does. Reasoning `none` is a value, clear is separate;
     provider alone does nothing on PATCH. Model trim/clear changes both model/provider.
  4. POST `/tasks/bulk` with `board?`, required `ids:[str]`, PATCH fields except `title,body,block_reason`,
     plus `archive=false,reclaim_first=false`. Remove empty ids, empty result → 400 `ids is required`.
     Return `{"results":[{"id":str,"ok":bool,"error"?:str}]}` in input order including repeats.
     Archive takes precedence over status. Continue assigning, setting priority and overrides after a false
     transition; a bad verb ends processing for that row. Use exact bulk errors from `_bulk_apply_one` and
     `bulk_update` including `not found`, `archive refused`, `unknown status '<s>'`,
     `transition to '<s>' refused`, `assign refused`, `model override refused`, `reasoning override refused`.
     Use K10's fenced reassign when reclaim_first, and schedule K10 before this task.
- **Tests first.** `patch_review_and_bulk_partial` in `edit.rs`: combined reviewer captures original implementer,
  unknown status 400, unfinished parent 409 with id, bulk valid/missing/refused in order, clear model preserves
  reasoning. Before, handlers 404.
- **Accept.** `cargo test -p hermes-daemon patch_review_and_bulk_partial` → 1 pass.
- **If.** Do not fake completion evidence or pass expected PR head from request metadata.

### K11 · Shared artifact services · M · STRONG

- **Files.** Existing `crates/hermes-tools/src/kanban_tools.rs` (expose shared storage core),
  `crates/hermes-tools/src/lib.rs` (re-export if private), `crates/hermes-kanban/src/kernel.rs`
  (`get_attachment`, `remove_attachment_row`), `crates/hermes-kanban/tests/kernel_tests.rs`.
- **Read first.** Rust `store_attachment_blob`, `verified_task_attachment_dir`, `verified_staging_dir`,
  `stage_and_publish_attachment`, `safe_attachment_name`, `store_attachment`, `list_attachments`;
  Python `_safe_attachment_name`, `_collision_free_path`, `store_attachment_bytes`, `delete_attachment`.
- **Do.**
  1. Extract a board-root form of the existing verified directory and publish path. Export
     `pub fn store_kanban_artifact(db: &KanbanDb, root: &Path, task_id: &str, filename: &str,`
     `data: &[u8], content_type: Option<&str>, uploader: &str, now: i64) -> Result<i64, String>`.
     Root is exactly `BoardRef.dir.join("attachments")`; validate task id as a safe single segment and refuse
     root/child symlinks. Retain byte-safe names, file sync and collision-safe no-replace publish. Refuse data
     >25 MiB with `attachment exceeds 25 MB limit` and empty sanitized basename with `invalid attachment filename`.
     Keep Rust's byte cap and filename suffix implementation where they differ from Python. Delete only the new
     blob on row-insert failure. The existing tool calls this with uploader `agent`, retains its JSON and errors.
  2. `pub fn get_attachment(&self, id: i64) -> KanbanResult<Option<TaskAttachment>>` uses the same columns and
     mapper as list, with `WHERE id=?1`. `pub fn remove_attachment_row(&self, id: i64, now: i64)
     -> KanbanResult<Option<(TaskAttachment,bool)>>` returns row and whether no other row refers to stored_path.
     In one transaction look up id, delete, check `SELECT EXISTS(SELECT 1 FROM task_attachments WHERE stored_path=?1)`,
     emit `attachment_removed` with `{"filename":...}`. Blob unlink belongs to the caller's confined file service.
- **Tests first.** `attachment_lookup_and_last_reference` in kernel tests: two rows share one blob path, first
  deletion false for unlink, last true, absent id None; assert event. In tools use `symlinked_task_attachment_dir_refused`
  and `direct_attach_keeps_extension_and_collision_space_for_long_utf8_names` as regression cases.
- **Accept.** `cargo test -p hermes-kanban attachment_lookup_and_last_reference` and
  `cargo test -p hermes-tools attachment` → all selected tests pass.
- **If.** Preserve other attachment callers (URL and review artifacts). Their source path policies are independent.

### K12 · Multipart and attachment endpoints · M · STRONG

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/attachments.rs` (`list_attachments`,
  `upload_attachment`, `download_attachment`, `remove_attachment`, `routes`), root router (register),
  existing `crates/hermes-daemon/src/dashboard_api_files.rs` (share `content_disposition` and confined file helpers).
- **Read first.** Rust `upload_stream`, `content_disposition`, `open_pinned_upload_parent`,
  `remove_staged_upload_file`, `KanbanDb::store_attachment`; Python `upload_task_attachment`,
  `download_attachment`, `remove_attachment`, `list_task_attachments`.
- **Do.**
  1. GET `/tasks/{task_id}/attachments` no body → `{"attachments":[Attachment]}`, require task 404.
     POST same path multipart field `file` exactly once, optional text `uploaded_by` default dashboard.
     Read chunks with running byte count, file cap 26,214,400 bytes; Axum multipart route limit 26,345,472
     bytes including envelope; cap author to 1024 UTF-8 bytes. Reject invalid form 422, oversize 413
     `attachment exceeds 25 MB limit`, invalid sanitized name 400. Resolve board once before reading body.
     After parsing, use pinned_board_call to run K11 off the runtime thread. Return
     `{"attachment":Attachment|null}`. Publish only after parsing finishes.
  2. GET `/attachments/{attachment_id}` → raw bytes, `Content-Disposition: attachment` with existing UTF-8
     encoder, recorded type or `application/octet-stream`, and `X-Content-Type-Options: nosniff`.
     Row missing → 404 `attachment not found`. A blob outside this board's attachment root or a symlink
     → 404 `attachment file unavailable`; regular file absent → 404 `attachment file missing on disk`.
     Validate and pin ancestor handles using the existing file service pattern. Return bytes from the opened
     file handle, with 25 MiB limit even for old rows; no client storage path is accepted.
  3. DELETE same id → `{"ok":true,"id":int}`, missing 404 as above. After row commit, unlink only if orphan,
     only a regular confined file by its pinned parent. Missing file is success. Record sanitized cleanup
     failure internally; the row remains deleted. All four take `board?`.
- **Tests first.** `attachment_multipart_and_download_guard`: two same-name uploads yield distinct payloads;
  oversize leaves no row, invalid name 400, escaped DB path 404, delete retains second blob, POST without
  dashboard token 401. Test via dashboard router; endpoints 404 before.
- **Accept.** `cargo test -p hermes-daemon attachment_multipart_and_download_guard` → 1 pass.
- **If.** The file browser uses a different root. Share confinement and headers, never route through /api/files.

### K13 · Stats, assignees and worker-log reads · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/ops.rs` (`get_stats`, `get_assignees`,
  `get_task_log`, `routes`), root router (register).
- **Read first.** Rust `list_tasks`, `enumerate_profiles`, `known_assignee_names`, `redact_script_output`;
  Python `board_stats`, `known_assignees`, `worker_log_path`, `read_worker_log`, `get_task_log`.
- **Do.**
  1. GET `/stats` → `{"by_status":{status:int},"by_assignee":{name:{status:int}},`
     `"oldest_ready_age_seconds":int|null,"now":int}`. Fold unarchived tasks, excluding null assignees only
     from assignee counts. Age = now minus minimum created_at among ready tasks. Use the same counts for
     GET `/assignees` → `{"assignees":[{"name":str,"on_disk":bool,"counts":{status:int}}]}` with names
     lexically sorted union of live profiles and assigned names. Include installed profiles with {}.
  2. GET `/tasks/{task_id}/log?tail=<1..2000000>` → `{"task_id":str,"path":str,"exists":bool,`
     `"size_bytes":int,"content":str,"truncated":bool}`. Optional tail, invalid/out of bounds 422.
     Require task 404, missing log is 200 null-equivalent `exists:false,size_bytes:0,content:"",truncated:false`.
     Use `<BoardRef.dir>/logs/<id>.log` only, validated task segment and confined regular file. Size from
     opened handle. Seek to last tail bytes, discard first partial line only if LF in window. Decode lossy UTF-8,
     strip BOM for full read; redact with in-tree output redactor. For no tail bound to last 2 MiB and report
     truncated when exceeded. This bounds old non-rotated logs. All three accept `board?`.
- **Tests first.** `stats_and_log_tail_wire`: ready+archive, installed unused profile, fixed log with three lines,
  seek into first line, single-line no LF, missing log, invalid tail and symlink. Missing routes before.
- **Accept.** `cargo test -p hermes-daemon stats_and_log_tail_wire` → 1 pass.
- **If.** Current Rust workers do not write per-task logs. K26l adds real log production; the missing-log
  response is still correct for old or unclaimed tasks.

### K14a · Read project references · S

- **Files.** Existing `crates/hermes-kanban/src/kernel.rs` (`resolve_project_link` is the pattern, add
  `list_board_projects`, `BoardProject`), existing `crates/hermes-kanban/tests/kernel_tests.rs`.
- **Read first.** Rust `resolve_project_link`, `ResolvedProject`; Python `projects_db.list_projects`,
  `projects_db.SCHEMA_SQL`, and `plugin_api.list_kanban_projects`.
- **Do.**
  1. `pub struct BoardProject` fields `id,slug,name,primary_path,icon,color:String`, `archived:bool`.
     `pub fn list_board_projects(db_path: &Path, include_archived: bool) -> KanbanResult<Vec<BoardProject>>`.
     Read-only open of fixed `projects.db`; absent → empty and no creation. Select
     `id,slug,name,COALESCE(primary_path,''),COALESCE(icon,''),COALESCE(color,''),archived` from projects,
     `WHERE (?1 OR archived=0) ORDER BY created_at ASC,id ASC`. Use column aliases or indices. Refuse symlink.
- **Tests first.** `kanban_project_listing_is_read_only`: absent path remains absent, then a schema fixture with
  one archived project and nullable icon, assert ordering, filter and empty strings. Missing function before.
- **Accept.** `cargo test -p hermes-kanban kanban_project_listing_is_read_only` → 1 pass.
- **If.** This reads the projects owner's known projection. Keep the table and migrations out of kanban.

### K14 · Board metadata, list and projects · M

- **Files.** Existing `crates/hermes-daemon/src/kanban_boards.rs` (`BoardMeta`, `read_meta`, `discover_boards`);
  new `crates/hermes-daemon/src/dashboard_api_kanban/boards.rs` (`list_boards`, `list_projects`,
  `annotate_board`, `routes`), root router (register), existing
  `crates/hermes-daemon/src/dashboard_api_files.rs` (share `find_git_root`).
- **Read first.** Rust `select_board`, `resolve_project_link`, `KanbanDb::count_status`, `find_git_root`;
  Python `read_board_metadata`, `list_boards` in both modules, `_board_counts`, `_default_workspace_kind`.
- **Do.**
  1. `pub(crate) struct BoardMeta` serializes `slug,name,description,icon,color:String`,
     `default_workdir,project_id:Option<String>,created_at:Option<i64>,archived:bool`. Read JSON with optional BOM;
     defaults: title-case slug words (hyphen and underscore delimit), empty display strings, null optional values,
     archived false. Never trust a slug or DB path from JSON. `fn read_meta(board: &BoardRef) -> BoardMeta`;
     `fn discover_boards(home: &Path, include_archived: bool) -> Result<Vec<BoardRef>,BoardError>` lists default
     first, then sorted valid slug directories. A live named board requires board.json plus DB, archived tombstone
     needs board.json only. Reject symlink entries. Do not open/migrate absent or archived DBs for counts.
  2. GET `/boards?include_archived=false` → `{"boards":[BoardMeta+fields],"current":str}`. Add
     `db_path:str,is_current:bool,counts:{status:int},total:int,default_workspace_kind:str,project_name:str|null`.
     Counts include archived rows, total excludes them. Missing or unreadable board count is {} as upstream.
     Workspace kind scratch when no workdir, worktree when existing git root, dir otherwise. Use the port's
     shared `dashboard_api_files::find_git_root` probe on the canonical workdir, bounded by its filesystem
     root. This value is a recommendation; worker admission verifies actual worktree identity.
     Missing project annotation is null on list.
  3. GET `/projects` → `{"projects":[{"id":str,"slug":str,"name":str,"primary_path":str,"icon":str,`
     `"color":str}]}` from K14a, active only. Storage → 500 `failed to list projects` without host errors.
     No body or board query for projects.
- **Tests first.** `board_switcher_counts_and_project_projection`: db-only stub excluded, default included,
  counts exclude archived from total, project name attached, archived toggle sees tombstone.
- **Accept.** `cargo test -p hermes-daemon board_switcher_counts_and_project_projection` → 1 pass.
- **If.** A missing projects store is an empty selector. Persist an explicit valid project only when it resolves.

### K05 · Create and delete cards, comments and links · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/create.rs` (`CreateTaskBody`, `create_task`,
  `delete_task`, `add_comment`, `add_link`, `delete_link`, `routes`); existing root router (register).
- **Read first.** Rust `CreateTask`, `create_task_with_project`, `resolve_project_link`, `delete_task`,
  `add_comment`, `link_tasks_at`, `unlink_tasks`; Python `CreateTaskBody`, matching route functions,
  `kanban._check_dispatcher_presence`.
- **Do.**
  1. POST `/tasks` body `{"title":str,"body"?:str,"assignee"?:str,"tenant"?:str,"priority"?:int=0,`
     `"workspace_kind"?:str,"workspace_path"?:str,"parents"?:[str]=[],"triage"?:bool=false,`
     `"idempotency_key"?:str,"max_runtime_seconds"?:int,"skills"?:[str],"goal_mode"?:bool=false,`
     `"goal_max_turns"?:int,"model_override"?:str,"provider_override"?:str,"reasoning_effort"?:str,`
     `"project_id"?:str}`. Use String/i64/bool/Vec and Option for nullable fields. Set `created_by="dashboard"`.
     Filter empty parent ids. Resolve explicit nonempty project id/slug read-only. Omitted project_id inherits
     board metadata except on explicit scratch. Empty project_id opts out. Unset dir/worktree path inherits
     board default_workdir if no resolved project supplies a path. Call `create_task_with_project` for a resolved
     row, `create_task` otherwise. Both return `{"task":Card}`; invalid kernel input → 400 with validation
     detail. Preserve idempotency and parent status gating.
     Copy the warning text and predicate in Python `_check_dispatcher_presence` for ready + assigned tasks.
     Use Rust driver readiness/config, with probe failure leaving `warning` absent.
  2. DELETE `/tasks/{task_id}` no body → `{"deleted":true,"task_id":str}` using `delete_task`.
     Missing → 404 `task <id> not found`. Archive remains a separate operation.
  3. POST `/tasks/{task_id}/comments` body `{"body":str,"author"?:str="dashboard"}` → `{"ok":true}`.
     Whitespace-only → 400 `body is required`; missing task → 404. Pass original body and default falsey author.
  4. POST `/links` body `{"parent_id":str,"child_id":str}` → `{"ok":true,"gated":bool}`.
     Call K06's `link_tasks_with_gate`. Its bool means ready child demoted to todo. The original
     `link_tasks_at` bool means the edge was inserted. Validation (self, running, cycle, missing id) → 400.
     DELETE `/links` query `parent_id,child_id`, no body → `{"ok":bool}` from `unlink_tasks`.
     All five routes accept optional `board`.
- **Tests first.** In `create.rs`, `create_and_link_task_wire`: create twice with same key, add open parent to
  ready child, assert gate, post blank then real comment, unlink twice, delete twice. Initial POST is 404 before.
- **Accept.** `cargo test -p hermes-daemon create_and_link_task_wire` → 1 pass.
- **If.** Preserve the existing PR-completion gate. The create API does not accept an observed head.

### K15a · Serialized board publication and removal · M · STRONG

- **Files.** Existing `crates/hermes-daemon/src/kanban_boards.rs` (`board_lifecycle_lock`),
  new `crates/hermes-daemon/src/kanban_board_lifecycle.rs` (`put_board`, `remove_board`, `set_current_board`),
  existing daemon `lib.rs` (module), root kanban router (`board_call`).
- **Read first.** Rust `dispatch_lock_path`, `atomic_write_with_mode`, `select_board`;
  Python `kanban_db_boards.create_board`, `write_board_metadata`, `remove_board`, `set_current_board`.
- **Do.**
  1. Use a stable `<home>/kanban/boards.lock` (existing `fd_lock` dependency). Confine its parents and refuse an
     existing symlink. Lock ordering is profile lifecycle lock, then per-board dispatch lock if needed.
     Ordinary `board_call` and `pinned_board_call` hold shared lifecycle access while opening and operating;
     the dispatcher shares the same discipline once wired.
     metadata changes, create, remove, import publication take exclusive access. No lock across an Axum body
     read or provider call. After such a wait use K02's pinned_board_call with the captured UUID.
  2. `pub(crate) struct BoardPatch` fields `name,description,icon,color,default_workdir,project_id:Option<String>`.
     `fn put_board(home:&Path, slug:&str, patch:BoardPatch, create:bool) -> KResult<BoardMeta>`.
     Trim name with empty falling back to slug display name. Null preserves, empty clears workdir/project.
     Set created_at only once. Create initializes a DB then publishes board.json last. Recreating from an
     archived tombstone makes a fresh DB without touching the previous archive. Atomic mode 0600 metadata write.
     `fn set_current_board(home:&Path, slug:&str) -> KResult<()>`: require live and atomically write slug+LF.
  3. `fn remove_board(home:&Path, slug:&str, delete:bool, now:i64) -> KResult<Value>`. Default → 400
     `the 'default' board cannot be removed`; unknown → 400 `board '<slug>' does not exist`. Busy lifecycle/dispatch
     lock or active claims → 409 `board is in use`. Rename to a confined `_archived/<slug>-<epoch>[-N]`, write
     an archived tombstone with existing display metadata, update current to default when affected. Preserve
     source on failure using rollback/recovery of own rename. Hard delete only the checked named board tree;
     detach to private staging before removal. Return `{slug,action:"archived",new_path:str}` or
     `{slug,action:"deleted",new_path:""}`. A delete never follows a child symlink or touches archive siblings.
- **Tests first.** `board_archive_tombstone_and_busy_guard`: lock-held or running blocks, archive preserves DB,
  current falls back, stale slug cannot reopen it, recreate gets empty DB, default delete rejected.
- **Accept.** `cargo test -p hermes-daemon board_archive_tombstone_and_busy_guard` → 1 pass.
- **If.** Pointer failure after publication must leave a valid board and return error. A stale pointer cannot reopen it.

### K15 · Create, edit, switch and remove boards · M

- **Files.** Existing `crates/hermes-daemon/src/dashboard_api_kanban/boards.rs`
  (`create_board`, `patch_board`, `delete_board`, `switch_board`, `routes`).
- **Read first.** Rust `profile_home`, `resolve_project_link`, K15a signatures;
  Python `CreateBoardBody`, `RenameBoardBody`, `_validate_workdir`, `_resolve_project` and four route functions.
- **Do.**
  1. POST `/boards` body `{"slug":str,"name"?:str,"description"?:str,"icon"?:str,"color"?:str,`
     `"default_workdir"?:str,"project_id"?:str,"switch"?:bool=false}` → `{"board":BoardMeta+fields,"current":str}`.
     Here the extra fields are `db_path,default_workspace_kind,project_name`. Same slug preserves the existing DB,
     applies provided display fields and can switch. Absent slug title defaults. Empty slug 400 `board slug is required`.
     Workdir: expand ~ under operator home, require absolute existing directory, canonicalize. Invalid 400 text
     `Project directory must be an absolute path.` or `Project directory must be an existing directory.`.
     Project id or slug absent/blank means no scope. Unknown → 400 `project '<ref>' does not exist`.
     A resolved project primary path becomes default unless an explicit workdir was passed.
  2. PATCH `/boards/{slug}` body same six display/scope fields without slug/switch → `{"board":BoardMeta+fields}`.
     Immutable slug, malformed 400, missing 404 `board '<slug>' does not exist`. Null preserves workdir/project;
     empty clears. A newly selected project's primary path supplies workdir iff the request omitted that field.
  3. POST `/boards/{slug}/switch` no body → `{"current":str}`; invalid slug 400 and missing/archived 404.
     DELETE `/boards/{slug}?delete=false` no body → `{"result":{slug,action,new_path},"current":str}`,
     delegates exact 400/409 errors to K15a. Unlike upstream's loose switch check, refuse archived slugs.
- **Tests first.** `board_mutation_wire`: normalized create, repeat preserves card, invalid workdir, missing
  project, clear metadata, switch, archive, stale read 404. POST and PATCH 404 before.
- **Accept.** `cargo test -p hermes-daemon board_mutation_wire` → 1 pass.
- **If.** Avoid process-global environment changes for switch. An operator env pin can still win on omitted query.

### K18 · Subscription rows and inheritance · M

- **Files.** Existing `crates/hermes-kanban/src/schema.rs` (owned schema), `crates/hermes-kanban/src/kernel.rs`
  (call inheritance on create/link/decompose and removal on delete), new
  `crates/hermes-kanban/src/notify.rs` (row APIs and tests), existing `crates/hermes-kanban/src/lib.rs` (module).
- **Read first.** Rust `create_task`/its txn helper, `link_tasks_at`, `decompose_triage_task`, `delete_task_relations`;
  Python `SCHEMA_SQL`, `_inherit_notify_subs`, `add_notify_sub`, `list_notify_subs`, `remove_notify_sub`.
- **Do.**
  1. Add `kanban_notify_subs` with `task_id,platform,chat_id,thread_id TEXT NOT NULL`, thread_id default '';
     nullable TEXT `user_id,user_id_alt,chat_type,notifier_profile,delivery_metadata`; `delivery_mode TEXT NOT NULL
     DEFAULT 'notify'`; `created_at INTEGER NOT NULL,last_event_id INTEGER NOT NULL DEFAULT 0,
     last_ping_event_id INTEGER NOT NULL DEFAULT 0`; PK `(task_id,platform,chat_id,thread_id)`.
     Add `idx_notify_task` on task_id. Create idempotently in migration and remove rows in `delete_task_relations`.
  2. `pub struct NotifySub` mirrors columns (required strings, optional strings, i64 clocks/cursors).
     `pub fn list_notify_subs(&self, task: Option<&str>) -> KanbanResult<Vec<NotifySub>>`.
     `pub fn subscribe_home(&self, task:&str, platform:&str, chat:&str, thread:&str,
     profile:&str, now:i64) -> KanbanResult<bool>` verifies task, inserts only if key absent with cursor
     `COALESCE(MAX(id),0)` of this task's event stream (no historical delivery). Returns false only for
     missing task. On conflict, retain cursor/routing and fill an unstamped notifier_profile.
     `pub fn unsubscribe_home(&self, task:&str, platform:&str, chat:&str, thread:&str)
     -> KanbanResult<bool>` uses exact PK, returns existence.
  3. Inherit all routing columns and delivery mode/metadata with the child cursor at its current max.
     Use `INSERT OR IGNORE ... SELECT` over bound parent IDs. Hook within kernel create, link and decompose
     transactions so a late link cannot replay the child's earlier events. Strip all subs during archive transfer.
- **Tests first.** `notify_rows_idempotently_inherit_without_replay`: re-subscribe preserves cursor, link child with
  preexisting event then assert inherited target and max child cursor, delete task removes its subscription.
- **Accept.** `cargo test -p hermes-kanban notify_rows_idempotently_inherit_without_replay` → 1 pass.
- **If.** Dashboard-created rows use notify only. Preserve other delivery modes from existing rows when idempotent.

### K16 · Bounded Python-compatible archive framing · M · STRONG

- **Files.** Existing `crates/hermes-skills/src/tar.rs` (`maybe_gunzip_bounded`), new
  `crates/hermes-daemon/src/kanban_archive.rs` (`BoardArchive`, `decode_board_archive`, `encode_board_archive`),
  existing daemon `lib.rs` (module).
- **Read first.** Rust `maybe_gunzip`, `parse_archive`, `build_archive`, `gzip_bytes`, `validate_member_name`;
  Python `kanban_transfer._read_manifest`, `export_board`, `archive_safe.safe_extract_targz`.
- **Do.**
  1. `pub fn maybe_gunzip_bounded(data:&[u8], limit:usize) -> Result<Vec<u8>,String>` uses the existing decoder
     with a limit+1 read. Reject excess even for uncompressed input. Preserve existing callers of unbounded API.
  2. `fn decode_board_archive(bytes:&[u8]) -> KResult<BoardArchive>`, `fn encode_board_archive(value:&BoardArchive)
     -> KResult<Vec<u8>>`. Struct holds `root:String,manifest:Value,meta:Value,db:Vec<u8>,files:Vec<TarMember>`.
     Gzip tar, one top-level directory, no links/devices, duplicate normalized paths, backslashes or traversal.
     Files only manifest.json, board.json, kanban.db, attachments/<task>/<filename>, logs/<leaf>. Validate
     all member names before any write. Apply 128 MiB compressed and expanded caps, 10,000 member cap, 25 MiB
     attachment cap. Use 0600 files regardless of archive permissions. Manifest format `hermes-kanban-board`,
     integer version ≤1. Require DB. Missing board.json → {}. Copy Python invalid archive messages in
     `_read_manifest` and `import_board`; 400 for other invalid inputs, 413 for size caps.
  3. Encode with `TarEntrySpec` plus gzip. Preserve manifest fields `format,format_version,board,board_name,`
     `exported_at,hermes_version,includes:{attachments,logs},counts`. Test representative nested names
     (the Rust ustar writer may need its existing PAX read support paired with PAX write for long names).
- **Tests first.** `board_archive_framing`: valid manifest/DB and artifact round trip, multi-root invalid,
  duplicate entry refused, bounded decompress refusal, no files extracted on error.
- **Accept.** `cargo test -p hermes-daemon board_archive_framing` → 1 pass.
- **If.** Size limits are a Rust difference. Use an explicit response when exceeding them.

### K16b · Safe transfer of kanban rows · M · STRONG

- **Files.** New `crates/hermes-kanban/src/board_transfer.rs` (`snapshot_board`, `import_board_rows`,
  `scrub_local_state`, `relocate_rows`); existing `crates/hermes-kanban/src/lib.rs` (module).
- **Read first.** Rust `KanbanDb::with_connection`, `schema::migrate`, `append_event`,
  CLI `vacuum_into_sqlite_path`; Python `_snapshot_db`, `_scrub_local_state`,
  `_relocate_imported_rows`.
- **Do.**
  1. `pub fn snapshot_board(db:&KanbanDb, private_output:&Path, now:i64)
     -> KanbanResult<BTreeMap<String,i64>>`: `VACUUM INTO ?1` to new staged file, then scrub snapshot in txn.
     Never copy a live main DB without WAL. Count `tasks,task_links,task_comments,task_events,task_runs,task_attachments`.
     Scrub SQL set task `claim_lock,claim_expires,worker_pid,worker_started_at,current_run_id,last_heartbeat_at,
     session_id,project_id,last_failure_error` NULL, failures=0, running→ready.
     Run rows status running→released, outcome COALESCE(outcome,'reclaimed'), ended_at COALESCE(ended_at,now),
     all run lock/expiry/pid/fingerprint/heartbeat NULL. Clear notify subs. Apply Python-equivalent scrub on import.
  2. `pub fn import_board_rows(input:&Path, target:&KanbanDb, final_dir:&Path, staged_dir:&Path,
     slug:&str, now:i64) -> KanbanResult<ImportRows>` where `ImportRows` has counts map, restored/parked i64,
     warnings Vec<String>. Open incoming DB read-only, trusted_schema OFF, never run its migrations/triggers.
     Validate application tables are ordinary SQLite tables, reject foreign schemas/unknown versions. Copy data
     through explicit columns from the six known tables, taking matching columns from inspected schema and
     defaults for optional Rust fields absent in Python archives. Build SQL only from kernel-owned identifiers.
     Preserve row ids and sequence, reject dangling task/run relationships. Do not copy DB schema, triggers,
     subscriptions or sqlite extensions. Copy into an empty owned staged DB in one write transaction.
  3. Reanchor only attachment filenames present as regular files under staged attachments belonging to row task.
     Set stored_path to final dir; drop other rows. Clear workspace_path/branch_name for all imported tasks.
     Park workspace kind dir/worktree in ready/running/todo/scheduled to triage. Each task gets `imported`
     event `{"board":slug,"parked":bool}`. Use exact dropped/parked warning strings in `_relocate_imported_rows`.
- **Tests first.** `board_transfer_relocates_and_scrubs`: active has WAL-only writes, pending claim, foreign paths,
  present and missing artifact; export sees commit, imported rows have no leases and correct local artifact path.
  Add malformed schema case proving target stays empty. Functions absent before.
- **Accept.** `cargo test -p hermes-kanban board_transfer_relocates_and_scrubs` → 1 pass.
- **If.** Statement bindings are required for paths. Recheck SQLite columns against both schema definitions.

### K17 · Filesystem transfer endpoints · M · STRONG

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/transfer.rs` (`export_board`, `import_board`,
  `routes`); root router (register).
- **Read first.** Rust `dashboard_api_files::download_file`, `upload_stream`,
  K15a lifecycle lock and K16 codec; Python `ExportBoardBody`, `ImportBoardBody`, `_run_transfer`, `_available_slug`.
- **Do.**
  1. POST `/boards/{slug}/export` JSON `{"output"?:str="","attachments"?:bool=true,"logs"?:bool=false}`
     → `{"board":str,"archive":str,"size":int,"counts":{table:int,"attachment_files":int,"log_files":int}}`.
     Default output `<home>/kanban/board-exports/<slug>-YYYYMMDD-HHMMSS.tar.gz`. Append canonical .tar.gz after
     stripping .tar.gz or .tgz. Relative/absolute requests can resolve only under this staging folder. Publish
     atomically without overwrite. Export metadata clears db_path/default_workdir/project_id. Copy regular
     files only; never include .staging, workspaces, credentials, or SQLite sidecars. Snapshot with K16b.
  2. POST `/boards/import` JSON `{"archive":str,"slug"?:str,"switch"?:bool=false}` → `{"board":str,`
     `"requested_board":str,"renamed":bool,"name":str,"path":str,"db_path":str,`
     `"source":{"board":str|null,"exported_at":int|null,"hermes_version":str|null},"counts":{table:int},`
     `"attachments_restored":int,"tasks_parked":int,"warnings":[str],"activated":bool,"current":str}`.
     Resolve input only beneath `<home>/kanban/board-exports` (stage native exports there). Blank archive →
     400 `archive path is required`; missing → 404 `archive not found: <path>`. Choose override slug, manifest slug,
     or archive root. Suffix collisions from -2, stem ≤58 chars. Default is taken. Stage all files under a private
     sibling directory, commit rows, write metadata (only display fields), atomically move into newly reserved slug,
     then optionally switch. Clean only this operation's staging files on error.
  3. Both routes run off async loop. Unknown export slug → 400, absent DB → 404, existing output → 409,
     invalid paths/manifest → 400, I/O or SQL failure → 500 with safe detail. This rust staging confinement differs
     from upstream's arbitrary native file paths. Use the actual returned path when importing an export.
- **Tests first.** `board_transfer_http_roundtrip`: export, import with collision, switch and view card, empty archive
  400, absent 404, concurrent identical output no overwrite. Before both POSTs 404.
- **Accept.** `cargo test -p hermes-daemon board_transfer_http_roundtrip` → 1 pass.
- **If.** Refuse a pre-existing staging symlink or DB shape mismatch. Never install archive-supplied metadata as code.

### K19 · Home-channel resource routes · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/home.rs` (`HomeChannel`, `configured_home_channels`,
  `get_home_channels`, `subscribe_home`, `unsubscribe_home`, `routes`), root router (register),
  existing `crates/hermes-daemon/src/dashboard_api_messaging.rs` (share platform config read).
- **Read first.** Rust `platform_config`, the code reading home_channel in messaging status, `ProfileSecrets`;
  Python `_configured_home_channels`, `get_home_channels`, `subscribe_home`, `unsubscribe_home`,
  `gateway.outbound.targets._HOME_CHANNEL_ENV_OVERRIDES`.
- **Do.**
  1. `fn configured_home_channels(home:&Path) -> Vec<HomeChannel>` with String fields
     `platform,chat_id,thread_id,name`. Read live platform configuration using the dashboard messaging
     resolver, merge configured home destinations from `platforms.<id>.home_channel` and the Python gateway
     config gateway overlay with precedence in `load_gateway_config`, including legacy gateway.json.
     Honor `<PLATFORM>_HOME_CHANNEL` (email `EMAIL_HOME_ADDRESS`) as in Python;
     thread id absent → "", name absent/empty → "Home". Sort by platform. No credentials appear in output.
  2. GET `/home-channels?task_id=<optional>&board=<optional>` → `{"home_channels":[HomeChannel+subscribed:bool]}`.
     Without task_id do not open a board. With it use existing rows for exact (platform,chat_id,thread_id);
     unknown task yields false for all. Malformed/unknown board errors apply only when opened.
  3. POST/DELETE `/tasks/{task_id}/home-subscribe/{platform}`, no body, optional board →
     `{"ok":true,"task_id":str,"home_channel":HomeChannel}`. Resolve from configured home before any mutation;
     POST missing home 404 `No home channel configured for platform '<platform>'. Set one from the messenger via
     /sethome, or configure gateway.platforms.<platform>.home_channel in config.yaml.` (one line).
     DELETE missing home 404 `No home channel configured for platform '<platform>'.`.
     POST requires task 404 and stamps serving profile; DELETE is idempotent even for an absent task.
- **Tests first.** `configured_home_subscription_roundtrip`: two fake home destinations, no credentials, subscribe
  twice then delete twice, empty thread normalization, missing platform/task named 404. Endpoints absent before.
- **Accept.** `cargo test -p hermes-daemon configured_home_subscription_roundtrip` → 1 pass.
- **If.** A configured home can exist while its platform adapter is offline. Keep the subscription for delivery.

### K20 · Workflow and curated model options · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/options.rs` (`get_workflow`,
  `get_model_options`, `routes`), existing root router (register), existing
  `crates/hermes-llm/src/models.rs` (add `pub fn curated_model_ids(provider_slug:&str,current_model:&str)
  -> Vec<String>` wrapping `curated_listing`), existing `crates/hermes-daemon/src/dashboard_api.rs`
  (share provider/config inventory and effective provider helper).
- **Read first.** Rust `dashboard_api::get_model_options`, `model_listing_for_provider_at`, `curated_listing`,
  `effective_model_provider_at`; Python `get_workflow`, `DEFAULT_WORKFLOW`, `Workflow.to_dict`,
  `plugin_api.model_options` and `inventory.build_models_payload`.
- **Do.**
  1. GET `/workflow` no query/body → `{"columns":[{"key":str,"label":str,"icon":str,"drag_target":bool}],`
     `"manual":{status:[status]},"archived":"archived"}`. Copy the eight column literals and icon glyphs, drag
     targets, and sorted arrays from Python `DEFAULT_WORKFLOW`. Review/todo is a UI affordance whose kernel move
     may resolve ready as in K07. This route defines UI affordances; do not use it to replace transition guards.
  2. GET `/model-options` no query/body → `{"providers":[{"slug":str,"label":str,"models":[ModelOption]}]}`.
     Reuse the provider/config inventory of Rust `get_model_options` in a pure curated mode. Keep configured
     providers and current, in canonical provider order, omit empty lists; never probe custom or live endpoints.
     `ModelOption = String` containing bare model id, verified by `ModelEditor` in the shipped plugin JS.
     A custom configured model comes from config, never discovery. On failure return
     `{"providers":[]}` and allow the UI's free text. Existing dashboard GET token rule is in K01.
  3. GET `/config` was delivered in K01. Keep `dashboard.kanban.{default_tenant,lane_by_profile,
     include_archived_by_default,render_markdown}` defaults "", true, false, true.
- **Tests first.** `kanban_workflow_and_options_are_offline`: compare workflow JSON against Python constants,
  fake configured provider, nonworking custom URL never contacted, provider with no models omitted, unauthenticated
  model-options GET 401. The two GETs 404 before.
- **Accept.** `cargo test -p hermes-daemon kanban_workflow_and_options_are_offline` → 1 pass.
- **If.** No fallback to an outbound listing to fill empty model rows. Reuse only the vetted curated inventory.

### K21 · Profile roster and description metadata · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/profiles.rs` (`profile_roster`, `read_profile_meta`,
  `write_description`, `list_profiles`, `patch_profile`, `routes`), root router (register),
  existing `crates/hermes-daemon/src/dashboard_api.rs` (reuse `profile_names` and model field reader).
- **Read first.** Rust `profile_home`, `profile_row`, `profile_names`, `SkillsManager::discover`,
  `ConfigWriteLock::acquire`; Python `list_profile_roster`, `update_profile_description`, `read_profile_meta`,
  `write_profile_meta`, `normalize_profile_name`.
- **Do.**
  1. GET `/profiles` no query/body → `{"profiles":[{"name":str,"is_default":bool,"model":str,"provider":str,`
     `"description":str,"description_auto":bool,"skill_count":int}]}`. Use actual profile dirs, model/provider
     read and skill discovery as existing dashboard. Missing strings "", description_auto false, skill_count 0
     when no skills. Load `<profile>/profile.yaml` top-level `description,description_auto`.
     `fn profile_roster(state:&DashboardState) -> KResult<Vec<ProfileRosterRow>>` (fields/types match JSON).
  2. `fn write_description(home:&Path, text:&str, auto:bool, overwrite:bool) -> KResult<bool>`.
     Under profile config lock, read/merge actual YAML and atomically write preserving file mode and all other
     keys. Refuse symlink or malformed existing YAML without replacement. For auto only, recheck manual text
     after LLM call and return false when nonempty manual and overwrite false.
  3. PATCH `/profiles/{profile_name}` JSON `{"description"?:str}` (null/absent clears). Normalize, validate,
     resolve with profile_home and verify dir. Missing 404 `profile '<profile_name>' not found`. Trim submitted
     text then write with auto=false. 200 `{"ok":true,"profile":str,"description":str}`. I/O failure → safe
     500 `failed to update profile`, roster failure 500 `failed to list profiles`.
- **Tests first.** `kanban_profile_metadata_roundtrip`: fixtures with model, existing ui_meta and one skill;
  PATCH manual then clear, other keys retained, nonexistent returns 404, roster shows actual metadata.
- **Accept.** `cargo test -p hermes-daemon kanban_profile_metadata_roundtrip` → 1 pass.
- **If.** Keep the general dashboard's existing roster compatibility keys. Reuse reads, not its placeholder values.

### K22 · Orchestration settings · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/orchestration.rs` (`OrchestrationSettingsBody`,
  `get_orchestration`, `put_orchestration`, `routes`), root router (register),
  existing `crates/hermes-daemon/src/dashboard_api.rs` (share `read_config_file`, `active_profile_name` as needed).
- **Read first.** Rust `put_config`, `write_config_file_locked`, `profile_names`, `active_profile_name`;
  Python `get_orchestration_settings`, `set_orchestration_settings`, `_validated_profile_name`.
- **Do.**
  1. GET `/orchestration` → `{"orchestrator_profile":str,"default_assignee":str,"auto_decompose":bool,`
     `"auto_promote_children":bool,"resolved_orchestrator_profile":str,"resolved_default_assignee":str,`
     `"active_profile":str}`. Config keys under `kanban`. Explicit profile strings trim and default "".
     Both bools default true. Resolved profiles fall back to active for blank or absent profiles, active default
     `default`. Read no board DB.
  2. PUT same route body all optional `orchestrator_profile,default_assignee:String`,
     `auto_decompose,auto_promote_children:bool`. Null leaves untouched, empty string clears, unknown profile
     400 `profile '<name>' does not exist`. Validate both before writing. Hold existing config lock across
     read/modify/write, preserve unrelated keys and return the GET payload. Replace non-map `kanban` only
     in this explicit PUT as upstream. A corrupt config fails with 500 `failed to load config`; write failure
     500 `failed to save config`. No credentials in result.
- **Tests first.** `kanban_orchestration_validates_before_write`: defaults, one edited bool, invalid profile +
  valid sibling field leaves exact file untouched, clear explicit name, unrelated config retained.
- **Accept.** `cargo test -p hermes-daemon kanban_orchestration_validates_before_write` → 1 pass.
- **If.** The decomposer's separate fallback uses a routable card assignee before active profile.

### K23 · Auxiliary completion seam · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/aux.rs` (`AuxSlot`, `AuxRequest`,
  `AuxReply`, `complete_aux`, `extract_json_object`), root router (`mod aux`).
- **Read first.** Rust `GoalJudgeTransport::complete_text`, `config_aux_timeout_at`, `make_goal_judge`,
  `make_aux_judge_transport`, `Transport::complete`, `NormalizedResponse`; Python `kanban_specify._call_aux`,
  `_extract_json_blob`, `agent.auxiliary_client.call_llm`.
- **Do.**
  1. `enum AuxSlot { Estimator, Specifier, Decomposer, Describer }` maps to `kanban_estimator`,
     `triage_specifier`, `kanban_decomposer`, `profile_describer`. `struct AuxRequest` fields `slot:AuxSlot,
     system:String,user:String,affinity:String,temperature:f32,max_tokens:u32,timeout:Duration`.
     `struct AuxReply { text:String, model:Option<String> }`.
     `async fn complete_aux(home:&Path, request:AuxRequest) -> Result<AuxReply,String>`.
  2. Same Rust slot resolution as goal judge, generalized to the named slot: `auxiliary.<slot>.{provider,model,
     base_url,api_key,reasoning_effort,max_tokens,timeout}`. Provider defaults auto, model fallback to main
     resolved chat model, timeout/cap otherwise supplied by caller. Read config and resolve credentials off
     the runtime thread, use the existing checked transport/key/base mapping, explicit Codex relay key rule,
     and `NormalizedRequest` with only system/user messages. Carry affinity on the request for transport
     adapters that support it. Current normalized Rust request has no affinity header field. Retain local
     routing and return named transport failure for a relay that rejects the unsupported affinity.
     Unknown/missing transport gives `auxiliary client unavailable`. Timeout or provider error
     → `LLM error: <safe classification>`, never echo body, credential or base URL. Return configured
     resolved model as the model label because the normalized Rust reply has no provider model field.
     Rust supports the same wire subset as its goal judge here. Avoid a new generic arbitrary extra_body path.
  3. `fn extract_json_object(raw:&str) -> Option<serde_json::Map<String,Value>>`: trim, strip single JSON fence,
     try full object then first balanced JSON object including quotes/escapes. Nonobject/malformed → None.
     Request handlers must use an injected completion function for unit tests and never call live provider fixtures.
- **Tests first.** `aux_slot_shape_and_error_sanitization`: fake Transport sees slot model, temperature, token cap,
  and no tools; malformed/fenced JSON parsing; injected error with a fixture value never leaks detail.
- **Accept.** `cargo test -p hermes-daemon aux_slot_shape_and_error_sanitization` → 1 pass.
- **If.** Unsupported Python retries/affinity options are transport differences. Keep provider routing local
  to trusted config. User body text is data sent to the selected auxiliary model only.

### K24 · Estimates from text and saved tasks · S

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/estimate.rs` (`estimate_text`, `estimate_task`,
  `estimate_result`, `routes`), root router (register).
- **Read first.** Rust `board_call`, `require_task`, K23 `complete_aux`; Python `_ESTIMATE_SYSTEM_PROMPT`,
  `_cap`, `_run_estimate`, `EstimateBody`.
- **Do.**
  1. POST `/estimate` JSON `{"title"?:str="","body"?:str}`. POST `/tasks/{task_id}/estimate?board=...`,
     no body, loads task or 404. Both → `{"ok":true,"est_tokens":int,"complexity":"S"|"M"|"L"|null,`
     `"rationale":str|null,"model":str|null}` or `{"ok":false,"reason":str}` (HTTP 200).
  2. Blank title → `a title is required to estimate`. Copy prompt exactly. Trim and cap title to 400 chars and
     description to 4000 chars plus ellipsis on truncation. User `Title: <title>\n\nDescription:\n<body-or-(none)>`.
     Slot estimator, 0.0, 300 tokens, 60 sec; affinity `kanban:<task-id-or-estimate>`. Parse JSON object.
     Parse failure/{} → `could not parse an estimate from the model`. Accept numeric/string int or default zero;
     uppercased trimmed complexity only S/M/L; trim rationale, empty → null.
- **Tests first.** `kanban_estimate_normalizes_and_refuses_empty`: mock fenced JSON with string tokens and lower
  case s, blank title skips transport, invalid JSON stays 200 with reason, saved missing task is 404.
- **Accept.** `cargo test -p hermes-daemon kanban_estimate_normalizes_and_refuses_empty` → 1 pass.
- **If.** Estimates are tokens, using the Python response names. No pricing lookup.

### K24b · Automatic profile description · S

- **Files.** Existing `crates/hermes-daemon/src/dashboard_api_kanban/profiles.rs` (`describe_auto`, `routes`),
  new `crates/hermes-daemon/src/dashboard_api_kanban/describe.rs` (prompt and parse), root router (module).
- **Read first.** Rust `SkillsManager::discover`, `profile_home`, K21 `write_description`;
  Python `profile_describer.describe_profile`, `_collect_skills`, `_sample_skills`, `_SYSTEM_PROMPT`,
  `_USER_TEMPLATE`, `_extract_json_blob`.
- **Do.**
  1. POST `/profiles/{profile_name}/describe-auto` JSON `{"overwrite"?:bool=false}` → 200
     `{"ok":bool,"profile":str,"reason":str,"description":str|null}`. Missing profile → inline
     `profile not found`. Current manual description + overwrite false →
     `profile already has a user-authored description (use --overwrite to replace)`.
  2. Copy the source templates and sampling of at most 60 skill names, no secret config or skill contents.
     Aux slot describer, temp 0.3, cap 400, timeout 60 sec. Parse object description, trim and cap at 280 chars.
     If not JSON-shaped, first nonempty paragraph fallback. Broken JSON-shaped response →
     `LLM returned malformed/truncated JSON response`; empty → `LLM returned an empty response`;
     object without nonblank field → `LLM response missing 'description' field`. Aux refusal inline.
  3. Set description_auto=true with K21's CAS-style recheck, including after the provider await. Safe write
     failure reason `failed to write profile.yaml`; return `described` on success. Unexpected handler error
     500 `describer crashed` without internals.
- **Tests first.** `auto_profile_describe_respects_manual_race`: manual preexisting skip, injected manual edit
  during model call refuses unless overwrite, truncated JSON does not persist, valid reply caps.
- **Accept.** `cargo test -p hermes-daemon auto_profile_describe_respects_manual_race` → 1 pass.
- **If.** Do not hold config lock while awaiting provider. Recheck current profile location before writing.

### K25 · Specify a triage card · S

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/triage.rs` (`specify_task`, `routes`,
  `triage_input`), root router (register).
- **Read first.** Rust `KanbanDb::specify_triage_task`, `get_task`; Python `specify_task_endpoint`,
  `_load_triage_task`, `_title_body`, `_task_prompt_fields`, `kanban_specify.specify_task`.
- **Do.**
  1. POST `/tasks/{task_id}/specify?board=...` JSON `{"author"?:str}` → 200
     `{"ok":bool,"task_id":str,"reason":str,"new_title":str|null}`. Resolve board once, read triage task.
     Missing inline `unknown task id`; wrong status inline `task is not in triage (status='<status>')`.
     Missing board still HTTP 404, invalid 400. Copy original prompts; title/body truncation 400/4000 chars,
     body default "(no body)". Use specifier, 0.3, timeout 120 sec and `kanban:<id>`. Token cap
     `HERMES_KANBAN_SPECIFY_MAX_TOKENS` integer default 6000, minimum 1500.
  2. Nonempty unparsed reply becomes body as a user-editable spec. Empty reply →
     `LLM returned an empty response`. Object fields trim, blank means absent. Neither field →
     `LLM response missing title and body`. Reopen pinned board after await, verify same board identity.
     Apply `specify_triage_task(id,title,body,None,author,now)` with profile default author, preserves existing
     assignment. False → `task moved out of triage before promotion`; success `specified`.
- **Tests first.** `specification_fallback_and_race`: mock plain text populates body; empty object inline refusal;
  status changes during provider await so no update. Response route missing before.
- **Accept.** `cargo test -p hermes-daemon specification_fallback_and_race` → 1 pass.
- **If.** Cache no ambient board. A concurrent board switch must not redirect the application of a reply.

### K25b · Decompose a triage card · M

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/decompose.rs` (`decompose_task`,
  `clean_children`, `resolve_routing`, `routes`), root router (register).
- **Read first.** Rust `KanbanDb::decompose_triage_task`, `KanbanDb::specify_triage_task`, `DecomposedChild`;
  Python `decompose_task_endpoint`, `kanban_decompose.decompose_task`, `_load_routing`, `_clean_children`,
  `_apply_single`, `_apply_fanout`, `_format_roster`.
- **Do.**
  1. POST `/tasks/{task_id}/decompose?board=...` JSON `{"author"?:str}` → 200
     `{"ok":bool,"task_id":str,"reason":str,"fanout":bool,"child_ids":[str],"new_title":str|null}`.
     Use K25 triage input and board pin. Route each profile knob configured existing → card's existing assignee
     → active. Include installed roster descriptions, aux `kanban_decomposer`, 0.3, cap 4000, timeout 180 sec,
     affinity `kanban:<id>`. Copy prompts and roster formatter. Bad JSON → inline `LLM returned malformed JSON`.
  2. Falsey fanout: trim title/body, only set a resolved assignee when root unassigned. Missing both →
     `decomposer returned fanout=false with no title/body`. Call `specify_triage_task`; false →
     `task moved out of triage before promotion`, success `single task (no fanout)`.
  3. Truthy fanout: require nonempty list, else `decomposer returned fanout=true with empty tasks list`.
     Nonobject row → `tasks[<i>] is not an object`; missing/blank title → `tasks[<i>].title is missing or empty`.
     Trim title then 200 chars, body string trim or empty, trim chosen assignee or default fallback if unknown.
     Discard non-integer/out-of-range/self parent indices. Call `decompose_triage_task` once with orchestrator,
     children, author and `kanban.auto_promote_children=true` unless configured false. Kernel validates graph cycle
     and creates atomically. Domain graph error → `DB rejected graph: <validation>`, safe store error →
     `DB error: <class>`, None → `task already decomposed or moved out of triage`. Success
     `decomposed into <n> children`, fanout true and ids. Refusals fanout false, [] and null by default.
- **Tests first.** `decomposition_single_and_graph_wire`: mock single and valid fanout (bad parent index ignored,
  unknown assignee fallback); cycle refuses with no children inserted. Before POST missing.
- **Accept.** `cargo test -p hermes-daemon decomposition_single_and_graph_wire` → 1 pass.
- **If.** Python auto-decompose is a background policy; this route executes manual decompose regardless of it.

### K26a · Trusted worker board binding · M · STRONG

- **Files.** Existing `crates/hermes-tools/src/kanban_tools.rs` (`open_ctx`, `KanbanCtx::attachments_root`,
  `check_board`, registry methods/tests); existing `crates/hermes-tools/src/lib.rs` (export board grant).
- **Read first.** Rust `KanbanToolConfig`, `register_kanban_tools_with_config`,
  `register_kanban_tools_with_identity`, `KanbanWorkerIdentity`, `check_board`;
  Python `kanban_db.scoped_current_board`, `kanban_db.kanban_db_path`.
- **Do.**
  1. Export `pub struct KanbanWorkerBoard { pub slug:String,pub db_path:PathBuf,pub attachments_root:PathBuf }`.
     Add `HermesToolRegistry::register_kanban_tools_for_worker_board(&self, profile_home:&Path,
     board:&KanbanWorkerBoard, resolver:WorkerIdentityResolver) -> ContractsResult<()>`. The daemon supplies
     this grant from a checked BoardRef. Reuse context creation/registration using a private optional board
     parameter. Preserve existing profile-local behavior and config fields for other callers.
  2. Tools in a bound turn use that DB and artifact root. `board` omitted/empty means the bound board;
     explicit exact slug also allowed. Refuse a different slug using existing named board refusal style.
     Route every kanban tool through the same `check_board` and keep existing task/run/role guards. A model
     never supplies path, board grant, lock, or a profile-home override. Avoid ambient env state.
- **Tests first.** `worker_board_grant_isolated_from_profile_default`: separate fixture DBs with one task each,
  trusted grant for named board stamps its card, refuses other slug, does not change default or create paths.
- **Accept.** `cargo test -p hermes-tools worker_board_grant_isolated_from_profile_default` → 1 pass.
- **If.** Keep the original orchestrator tool selection and profile-home defaults for all unbound callers.

### K26b · Thread the board grant into the production worker · M · STRONG

- **Files.** Existing `crates/hermes-agent/src/turn_factory.rs` (bound kanban turn and registry entry point),
  existing `crates/hermes-daemon/src/kanban_driver.rs` (`ProductionKanbanWorker::run`, factory,
  `build_kanban_worker_prompt_for`).
- **Read first.** Rust `run_unattended_turn_cancellable_with_kanban_identity`, `run_unattended_turn_inner`,
  `build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`, `kanban_worker_identity`;
  Python `kanban_db_dispatch._default_spawn`, `gateway/session_kanban.py::run_task`.
- **Do.**
  1. Add `pub async fn run_unattended_turn_bound_to_kanban` with the same first nine parameters and return
     type as `run_unattended_turn_cancellable_with_kanban_identity`, then
     `board: &KanbanWorkerBoard, identity: KanbanWorkerIdentityResolver`. Thread the optional board through
     existing inner/build helpers using private wrappers; existing public signatures and callers stay valid.
     Choose the bound registry for an explicit trusted board and identity. Remove claim-lock text
     from the prompt. Proof travels through the bound tool registry.
  2. In `ProductionKanbanWorker::run`, derive identity from WorkerContext, board grant from the driver path
     and args, use the new bound entry and stable session key containing board+task+run. Add last two
     optional inputs to the new entry only, `workspace:Option<&Path>, overrides:Option<&KanbanTurnOverrides>`.
     Define KanbanTurnOverrides with model, provider, reasoning_effort as `Option<String>`. Pass workspace
     as the core registry base_dir. Reuse `resolve_chat_model` then override explicit resolved fields before
     `make_transport`, validate through existing `chat_wire_for`, and keep profile-scoped secrets. Load transport config
     and credentials from selected assignee profile, and balance heartbeat/cancellation and result booking
     as before. Keep DB path of owner board separate from assignee home. Use task model/provider override and
     reasoning effort as explicit turn settings through existing resolved model/transport setters when present;
     if unresolved configuration, book existing typed infrastructure refusal. Never send in a tool prompt.
- **Tests first.** `production_worker_bound_registry_uses_named_board` in turn_factory tests uses fake grants
  with two temp stores and checks known task/denied cross-board call with no provider. Also run existing
  `core_registry_kanban_identity_scopes_task_default`. Bound API absent before.
- **Accept.** `cargo test -p hermes-agent kanban_identity` and
  `cargo test -p hermes-agent production_worker_bound_registry_uses_named_board` → pass.
- **If.** A dashboard patch may set metadata for a future run. Capture the selected fields at claim/admission;
  never change a running turn's provider because a card changed under it.

### K26w · Compute an owned worker workspace · M · STRONG

- **Files.** New `crates/hermes-daemon/src/kanban_workspace.rs` (`resolve_worker_workspace`), daemon
  `crates/hermes-daemon/src/lib.rs` (module), existing `crates/hermes-daemon/src/kanban_driver.rs` (worker call).
- **Read first.** Rust `effective_workspace_path`, `KanbanDb::get_task`, `ProductionKanbanWorker::run`,
  CLI `create_chat_worktree_in`; Python `kanban_db_workspace.resolve_workspace`,
  `_resolve_worktree_workspace`, `_ensure_git_worktree`, and caller `_dispatch_lane_task`.
- **Do.**
  1. `fn resolve_worker_workspace(board:&BoardRef, task:&Task) -> Result<PathBuf,String>`. Validate task id
     single segment. Scratch → `<board.dir>/workspaces/<task_id>`, create confined dir, never reuse an explicit
     task repo path. Dir → canonical existing absolute `task.workspace_path`. No fallback to process cwd.
     Worktree → canonical existing repo from task.workspace_path, target
     `<board.dir>/workspaces/<task_id>`. Resolve repo identity with fixed `git rev-parse` argv. Create missing
     worktree via `git -C <repo> worktree add --detach <target> HEAD` (no shell). If already present, require
     it is a real worktree with the repo's same common dir. If stored branch exists, validate with git
     check-ref-format and use its exact local ref. Never fetch or overwrite branches in this operation.
  2. Hold board dispatch lock during creation. Use resulting path as per-turn base directory of the existing
     core tool registry (thread this through K26b's new bound call). Do not change daemon cwd. A workspace
     refusal surfaces as the existing worker failed/spawn failure path with safe reason and no tool effects.
- **Tests first.** `kanban_workspaces_are_board_scoped`: two temp boards with same task id, scratch path differs,
  dir uses configured current directory, relative or symlinked scratch refused, git fixture worktree belongs to
  expected repo and can be reused, foreign repo refused. New function absent before.
- **Accept.** `cargo test -p hermes-daemon kanban_workspaces_are_board_scoped` → 1 pass.
- **If.** Never remove an existing worktree on a failed validation. Keep Python's richer worktree cleanup policy
  outside this dashboard change.

### K26l · Record bounded in-process worker logs · S

- **Files.** New `crates/hermes-daemon/src/kanban_worker_log.rs` (`append_worker_log`), existing
  `crates/hermes-daemon/src/kanban_driver.rs` (`ProductionKanbanWorker::run`), existing daemon `lib.rs`.
- **Read first.** Rust `UnattendedTurnOutcome`, `ProductionKanbanWorker::run`, `redact_script_output`;
  Python `kanban_db.read_worker_log`, `worker_logs_dir`, worker log rotation called by `_default_spawn`.
- **Do.**
  1. `fn append_worker_log(board:&BoardRef, task_id:&str, run_id:i64, text:&str) -> std::io::Result<()>`.
     Use confined `<board.dir>/logs/<task_id>.log` with existing safe file service and 0600. Prefix run id.
     Redact and limit to 2 MiB, rotate at cap to one .log.1 under dispatch lock, each operation acts only
     on that task's regular non-symlink files. From producer, log real outcome text and typed exit reason or
     safe failure class, no args, credentials or raw claim lock. Log failure does not alter task outcome.
- **Tests first.** `worker_log_has_bound_and_no_cross_board_append`: rotation, no write outside temp board,
  distinct boards with same id, redact fixture token-like content. Function absent before.
- **Accept.** `cargo test -p hermes-daemon worker_log_has_bound_and_no_cross_board_append` → 1 pass.
- **If.** This is an in-process turn log, while Python's is subprocess stdout/stderr.

### K26p · Dispatch eligibility and receipt tuples · M

- **Files.** Existing `crates/hermes-kanban/src/dispatch.rs` (`tick_with_caps`, `dry_tick`, `TickResult`,
  `tick_with_policy`), existing `crates/hermes-kanban/tests/dispatch_tests.rs`.
- **Read first.** Rust `tick_with_caps`, `dry_tick`, `claim_task`, `assign_task`;
  Python `_dispatch_lane_task`, `_dispatch_once_locked`, `DispatchResult`.
- **Do.**
  1. `pub enum DispatchEligibility { Eligible, Unassigned, Nonspawnable }`.
     `pub fn tick_with_policy(&self, db:&KanbanDb, worker:&dyn WorkerFn, now:i64, caps:&TickCaps,
     dry_run:bool, eligibility:&dyn Fn(&Task)->DispatchEligibility) -> KanbanResult<TickResult>`.
     Use the predicate before cap accounting and claim in both real and virtual-ready preview loops.
     Existing APIs pass Eligible and retain behavior. Add task-id vectors `skipped_unassigned`,
     `skipped_nonspawnable` to result; maintain cap bookkeeping by eligible actual assignee.
  2. Use a separate daemon default-assignee operation before tick only on eligible ready cards with no
     assignee. CAS it against a still-unassigned ready row and record assigned event in txn; expose
     `pub fn assign_ready_default(&self, task_id:&str, profile:&str, now:i64) -> KanbanResult<bool>`
     in dispatch.rs using db.write_txn. Dry preview may report candidates with resolved default assignee
     using a read-only per-task projection. Add run id/task id to a per-tick receipt for outcome arrays;
     use `(task_id:String,run_id:i64,outcome:String)` populated from owned run state after booking.
- **Tests first.** `dashboard_tick_filters_before_claim_and_preview`: skipped unassigned and unknown profile
  remain ready, one eligible invokes worker, preview writes nothing. `default_assignment_does_not_overwrite_race`:
  manually assigned sibling untouched. API absent before.
- **Accept.** `cargo test -p hermes-kanban dashboard_tick_filters_before_claim_and_preview` and
  `cargo test -p hermes-kanban default_assignment_does_not_overwrite_race` → one pass each.
- **If.** Preserve current kernel ready-lane order and failure bookkeeping. This plan does not replace its
  dispatcher with the Python multi-process scheduler.

### K27a · Board-wide event cursor queries · S

- **Files.** Existing `crates/hermes-kanban/src/dashboard_read.rs` (`latest_event_id`, `events_after`, tests),
  existing `crates/hermes-kanban/src/db.rs` (`KanbanDb::open_existing_read_only`).
- **Read first.** Rust `list_events`, `event_from_row`, `card_facts`; Python `_EventTail._latest`, `_EventTail._fetch`.
- **Do.**
  1. `pub fn latest_event_id(&self) -> KanbanResult<i64>` runs `SELECT COALESCE(MAX(id),0) FROM task_events`.
     `pub fn events_after(&self, id:i64) -> KanbanResult<Vec<TaskEvent>>` selects
     `id,task_id,run_id,kind,payload,created_at FROM task_events WHERE id > ?1 ORDER BY id ASC LIMIT 200`.
     Reuse event parser. Return no artificial cursor update on empty result.
  2. `pub fn open_existing_read_only(path:&Path) -> KanbanResult<KanbanDb>` uses SQLITE_OPEN_READ_ONLY
     after the existing refused-name guard. No mkdir, journal change or migrations. Existing snapshot schema only.
- **Tests first.** `board_event_cursor_pages_without_duplicates`: 201 mixed-card events, first 200 ascending from
  since=0, next one, then empty, latest matches. Methods absent before.
- **Accept.** `cargo test -p hermes-kanban board_event_cursor_pages_without_duplicates` → 1 pass.
- **If.** Task timestamps may tie or regress. Cursor is only the integer event id scoped to this board.

### K26c · Board discovery and dispatch receipts · M · STRONG

- **Files.** Existing `crates/hermes-daemon/src/kanban_driver.rs` (`tick_cycle_at`, `tick_board_at`,
  `ProductionKanbanWorker::run`); new `crates/hermes-daemon/src/kanban_tick_report.rs` (`DispatchReport`),
  existing daemon `lib.rs` (module).
- **Read first.** Rust `tick_cycle_at`, `KanbanDaemonConfig::at`, `running_across_boards`,
  `Dispatcher::tick_with_caps`, `UnattendedTurnOutcome`; Python `dispatch_once`, `DispatchResult`,
  `worker_logs_dir`.
- **Do.**
  1. `pub(crate) fn tick_board_at(&mut self, board:&BoardRef, max_spawn:usize, dry_run:bool, now:i64)
     -> KResult<DispatchReport>`. Extract one-board kernel call from `tick_cycle_at`; driver enumerates live
     board refs (skip absent default DB, skip archived). Retain fairness rotation, profile/host caps, failure limit,
     lock, shutdown/worker-slot/preflight, and resolve assignee by installed roster. Unknown assignee is
     skipped_nonspawnable; unassigned with valid configured kanban.default_assignee applies that assignment
     before claim in real tick only via K26p. Use `tick_with_policy` to skip missing/external profiles
     before any claim. Named board jobs use their own artifact and DB grant from K26b.
  2. Gate dispatch through same board/lifecycle locks across timer and HTTP. Hold an additional stable host
     dispatch lock at `<root>/kanban/host-dispatch.lock` while computing and enforcing a finite host cap,
     so other processes cannot claim against the same capacity. Always lock home lifecycle, host, then board.
     Dry runs use K27a's read-only connection and never start a provider or initialize a board.
     Use `max_spawn.min(board_bound)` and caps default per the existing driver.
     `effective_dry_run = query || config.dry_run`. Check `kanban.dispatch_in_gateway`, default true, on the timer.
     Lock lost → report `skipped_locked:true` without DB writes. Driver uses workspace validated by owned task row.
  3. `DispatchReport` serializes Python fields: ints `reclaimed,promoted`; arrays
     `reconciled_orphans,reaped_terminal_workers,spawned,skipped_unassigned,auto_assigned_default,
     skipped_nonspawnable,skipped_per_profile_capped,crashed,auto_blocked,timed_out,stale,respawn_guarded,
     rate_limited`; bool `skipped_locked`; `memory_pressure:String|null`.
     `spawned` triples id/assignee/workspace; cap and guard tuples as Python. Collect actual invoked worker triples
     from the wrapped WorkerFn and actual kernel event outcomes from the tick. Map lease_expired → reclaimed.
     For unsupported Python-only maintenance phases, empty arrays and null memory_pressure are the only values.
     Dry preview additionally exposes `dry_run:true,would_spawn:[[id,assignee]]`, never fabricated spawned rows.
- **Tests first.** `named_board_cycle_respects_cap`: fake worker across two board refs, intended
  board/assignee/cap, archived skipped, concurrent lock loser and no dry-run writes.
- **Accept.** `cargo test -p hermes-daemon named_board_cycle_respects_cap` → 1 pass.
- **If.** Existing driver executes worker turns in-process, so a real tick may wait for the turn to settle.
  Preserve that contract and don't report a spawn that never ran.

### K26e · Hook nudges to the active driver · M · STRONG

- **Files.** Existing `crates/hermes-daemon/src/state.rs` (`RuntimeState` nudge sender);
  `crates/hermes-daemon/src/serve.rs` (`serve_daemon_with`); `crates/hermes-daemon/src/kanban_driver.rs`
  (`KanbanDriver::run`, `run_with_nudges`, `DispatchNudge`).
- **Read first.** Rust `serve_daemon_with` effective_home diversion, `KanbanDriver::run`, `shutdown_waited`,
  `KanbanWorkerSlot::latch_shutdown`; Python `plugin_api.dispatch`, `dispatch_once`.
- **Do.**
  1. `pub(crate) struct DispatchNudge { pub board:BoardRef, pub max:usize,`
     `pub reply:tokio::sync::oneshot::Sender<KResult<DispatchReport>> }`.
     Register a bounded mpsc sender of capacity 1 in RuntimeState when the production driver starts. Under
     ticker_refused or shutdown leave sender absent or close receiver. Dashboard-only state has no sender.
  2. Keep existing `run(shutdown_rx)` as wrapper. Add
     `pub(crate) async fn run_with_nudges(self, shutdown_rx:ShutdownReceiver,
     requests:tokio::sync::mpsc::Receiver<DispatchNudge>)`. While sleeping between ticks select next nudge,
     timer or shutdown. Execute targeted tick through the same blocking driver and shutdown/cancellation select.
     Resume periodic deadline after nudge. Check `reply.is_closed()` before picking up a canceled request. Ignore
     a dropped response receiver after booking. Do not accept a new nudge after shutdown latch.
  3. `RuntimeState::kanban_nudge_sender(&self) -> Option<tokio::sync::mpsc::Sender<DispatchNudge>>` supplies K26d.
     Try-send full → 409 `kanban dispatcher busy`, absent or closed → 503 `kanban dispatcher unavailable`.
     Await the actual response for a real tick; if HTTP cancels before pickup the driver skips the request.
- **Tests first.** `kanban_nudge_runs_in_existing_driver`: fake worker and two boards, nudge targets only selected
  board, filled queue refuses, shutdown cancels producer, startup refusal installs no sender.
- **Accept.** `cargo test -p hermes-daemon kanban_nudge_runs_in_existing_driver` → 1 pass.
- **If.** The guard and driver may come up at different times. The route can return 503 before driver registration.

### K26d · Dashboard dispatch and preview · M · STRONG

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/dispatch.rs` (`dispatch`, `routes`), root router (register).
- **Read first.** Rust `KanbanDb::open`, `Dispatcher::tick_with_caps`, `KanbanDriver::production`,
  `tick_cycle_at`; Python `plugin_api.dispatch`, `dispatch_once`.
- **Do.**
  1. POST `/dispatch?dry_run=false&max=8&board=...`, no body, 200 DispatchReport. Numeric parse/negative →
     422, max=0 → no new work (maintenance follows kernel), effective cap never above configured caps.
     Apply profile and board resolution, default missing board dry-run → empty report. On real requests
     use RuntimeState::kanban_nudge_sender from K26e and return its status/messages. No new production driver.
     For dry_run=true use read-only preview through tick_board_at in a blocking call without registering a worker.
     Honor config dry_run when handling a nudge. Missing transport → 503 `kanban dispatcher unavailable`.
     Invalid/missing board errors as K02. Read-only preview permitted with no provider.
- **Tests first.** `dispatch_http_preview_has_no_writes`: ready task with no account, correct would_spawn,
  unchanged event cursor/run count, no DB initialized when absent, no token 401, invalid max 422.
- **Accept.** `cargo test -p hermes-daemon dispatch_http_preview_has_no_writes` → 1 pass.
- **If.** The dashboard may be hosted without a production dispatcher. Refuse real tick rather than sidestepping
  the daemon's unattended execution safety checks.

### K19b · Deliver home notifications through the gateway · M · STRONG

- **Files.** Existing `crates/hermes-kanban/src/notify.rs` (`pending_home_events`, `advance_home_cursor`),
  new `crates/hermes-daemon/src/kanban_notify_driver.rs` (`deliver_kanban_home_events`), existing
  `crates/hermes-daemon/src/supervisor.rs` (`Supervisor::run`), existing daemon `lib.rs` (module).
- **Read first.** Rust `Supervisor::run`, `PlatformAdapter::send`, `OutboundMessage`, `send_ledgered`;
  Python `gateway/kanban_watchers_notifier.py`, `_EVENT_FORMATTERS`, `_KanbanNotification`, `_notifier_collect`.
- **Do.**
  1. `pub fn pending_home_events(&self, profile:&str, limit:usize) -> KanbanResult<Vec<(NotifySub,TaskEvent)>>`
     joins task events on sub.task_id with id > last_event_id, ordered by id, only delivery_mode 'notify' and
     exact notifier_profile. Stable bounded batches of 100. `pub fn advance_home_cursor(&self, sub:&NotifySub,
     prior:i64, delivered:i64) -> KanbanResult<bool>` updates exact PK, owner, and old cursor. Advance over
     ignored events and send success only. On failure stop this target's batch and retry on later tick.
  2. `async fn deliver_kanban_home_events(home:&Path, adapters:&[&dyn PlatformAdapter])` pins one live board
     at a time and uses an independent per-board notifier lock across read/send/settle, with bounded network
     timeout. Only the serving profile's adapter and the subscription's configured destination are allowed.
     Recheck current routing before send. Render Python `_EVENT_FORMATTERS` for completed, blocked, gave_up,
     crashed, timed_out, status, review_requested, changes_requested, block_loop_detected with its truncation.
     Read translation strings by key. Sanitize reason and summary. Never send to a different channel/thread
     if routing cannot represent the original destination. Rust's OutboundMessage lacks thread_id; only send
     threaded notification through a verified thread-aware adapter seam. Leave unsupported targets pending.
  3. Call from the supervisor on a paced cadence, with shutdown select and bounded sends, only for open
     adapters. Reuse its registry/instances and do not initialize a second adapter. The cursor gives at-least-once
     semantics across a process crash after send. Keep notify+wake, user-origin session routing and fanout out of
     this plan because dashboard subscriptions only create notify rows.
- **Tests first.** `kanban_home_delivery_advances_only_after_receipt`: fake adapter fails once, then succeeds;
  no replay of older/other-profile/foreign-thread events; ignored kinds progress and restart sees no delivered row.
- **Accept.** `cargo test -p hermes-daemon kanban_home_delivery_advances_only_after_receipt` → 1 pass.
- **If.** A configured platform without an active adapter remains pending. Rust and Python support different adapter sets.

### K27 · Authenticated live event stream · M · STRONG

- **Files.** New `crates/hermes-daemon/src/dashboard_api_kanban/events.rs` (`stream_events`, `pump`, `routes`),
  root router (register), existing `crates/hermes-daemon/src/dashboard_api_chat.rs` (share
  `authenticate_subject`, `ws_browser_refusal`, `parse_query_map`), existing `crates/hermes-daemon/src/http.rs`
  (extend existing browser guard paths if K01 hasn't added it).
- **Read first.** Rust `get_ws`, `authenticate_subject`, `ws_browser_refusal`, `dashboard_guard`,
  `WebSocketUpgrade` use in chat; Python `_ws_upgrade_authorized`, `_since_param`, `_ws_board_live`,
  `stream_events`.
- **Do.**
  1. WS GET `/events?board=<optional>&since=<optional>&ticket=<ticket>` (or `token=<dashboard-session-token>`).
     Apply Host/Origin/Sec-Fetch-Site checks before upgrade via K01 and chat helper; verify ticket/token the same
     way as chat, ticket takes precedence. Missing/invalid credential → HTTP 401
     `invalid or missing websocket ticket`; browser refusal → 403. Loopback Rust has no `internal` auth.
     Malformed board → 400, missing/archived explicit → accept and close 1008 with no data as upstream.
  2. Pin board identity and connection for this socket. Parse since as integer, negative → 0, absent/blank/invalid
     → capture tail before first wait. An explicit 0 replays existing events. For currently absent default board,
     initialize via the same admitted default read as board GET then open read-only. Initial data frame only
     when events exist. Each text message `{"events":[Event],"cursor":int}`; cursor is last id in page.
  3. Poll every 300 ms using bounded batches of 200 and `spawn_blocking`, one read in flight per connection.
     Use read-only connection under Arc, no lock held across socket awaits. Check same live board identity
     before polling (on replacement/archive close 1008). Race socket receive/close against timer, ignore
     non-control client data, bounded message and send timeout, drop connection on exit. Storage failure closes
     1011 with generic reason. No logs of auth query, payload, or card data.
- **Tests first.** `kanban_ws_auth_replay_pin_and_disconnect`: ephemeral dashboard server, tokenless/cross-origin
  refuses, valid cookie-minted ticket and valid query token each get events, replay size 200, missing since neither
  replays history nor misses later event, wrong board never crosses, archive closes, disconnect stops reader.
- **Accept.** `cargo test -p hermes-daemon kanban_ws_auth_replay_pin_and_disconnect` → 1 pass.
- **If.** An archive/recreate at same slug has a different cursor domain. The correct response is close and resnapshot.

### K28 · Existing dashboard plugin integration · S

- **Files.** Existing `crates/hermes-daemon/src/dashboard_api_ext.rs` (`dashboard_plugin_entry`,
  `list_dashboard_plugins` and routing integration test).
- **Read first.** Rust `list_dashboard_plugins`, `scan_dashboard_plugins`, `serve_plugin_asset`,
  `dashboard_spa`; Python `plugins/kanban/dashboard/manifest.json`, `dist/index.js::KanbanPage`,
  `window.__HERMES_PLUGINS__.register`, `SDK.buildWsUrl`.
- **Do.**
  1. Use the shipped Python Kanban manifest and built JS/CSS through the existing Rust plugin loader.
     Point `HERMES_BUNDLED_PLUGINS_DIR` at a trusted directory holding `kanban/dashboard`, or install
     the three assets in the existing profile plugin directory. No Python API execution. The plugin registers
     name `kanban` and tab `/kanban`, after skills. `GET /api/dashboard/plugins` advertises it, assets from
     `/dashboard-plugins/kanban/dist/index.js` and `/dashboard-plugins/kanban/dist/style.css`.
     Respect `dashboard.hidden_plugins` and `plugins.disabled` in the existing loader.
     Advertise `has_api:true` for the bundled kanban native router even when the manifest omits api.
     Other plugins retain existing discovery behavior.
  2. Test fixture uses a minimal module registering Kanban via the SDK, plus a manifest with upstream shape.
     Assert menu manifest, asset content types, and successful board/create requests under the same listener.
     Do not add plugin source to the Rust router. Installed asset ownership is the existing loader's.
- **Tests first.** `kanban_plugin_asset_and_backend_share_one_dashboard`: fixture menu served, styles/JS served,
  unguarded write fails 401, authenticated card creation succeeds, GET board reflects it. The fixture
  intentionally omits the Python api field. Before this change that menu entry has has_api:false.
- **Accept.** `cargo test -p hermes-daemon kanban_plugin_asset_and_backend_share_one_dashboard` → 1 pass;
  browser smoke at /kanban with the actual assets must render columns and receive updates from another tab.
- **If.** The checked-in SPA is built output. If it lacks the upstream plugin SDK method, escalate the asset-version
  mismatch with the exact browser error and embedded asset revision. Do not replace compiled SPA files in this task.

**Out of scope**

- New dashboard login, cloud access, or exposing the local dashboard listener outside loopback.
- A redesigned UI or a second frontend build. The existing Kanban bundle is the client of these routes.
- Porting the Python gateway's complete subprocess owner, standalone daemon, wake/session routing, remote workspaces,
  and automatic triage scheduler. The dashboard uses the Rust driver's current worker and claim model.
- Python-only adapter backends and auxiliary provider wires. A configured channel without a thread-safe send path
  stays pending. The in-process dispatcher exposes supported counters, honest preview, and bounded turn logs.

**Order and parallel work**

Use the dependency table. The coordinator runs STRONG tasks on a stronger executor and sends other tasks to the
small executor. Close one accepted task before its dependents. The coordinator can assign disjoint tasks in
parallel where their table rows have no dependency or shared HOT file. Serialize every API-root merge and changes
to shared kernel/driver modules. Suitable independent work after prerequisites includes K08b diagnostics,
K14a project reads, K16 archive framing, K26p eligibility, and K27a event reads. Progress passes through the
orchestrator's per-task reports; each executor receives the header and its own task. No OWNER questions remain.

**Final check**

Run the task acceptance checks first, including `kanban_ws_auth_replay_pin_and_disconnect` and
`kanban_home_delivery_advances_only_after_receipt`. Run this smoke with the built `hermes-agent` and a trusted
copy of the Python plugin assets. It starts the real daemon with no credentials, binds ephemeral loopback ports,
uses the dashboard's own cookie, and keeps its temp fixture for inspection.

```bash
set -euo pipefail
fixture="$(mktemp -d)"
bundles="${HERMES_BUNDLED_PLUGINS_DIR:-$HOME/projects/hermes-agent/plugins}"
test -r "$bundles/kanban/dashboard/manifest.json"
printf 'kanban:\n  dry_run: true\n' > "$fixture/config.yaml"
HERMES_HOME="$fixture" HERMES_BUNDLED_PLUGINS_DIR="$bundles" \
  PORT_GATEWAY=127.0.0.1:0 PORT_DASHBOARD=127.0.0.1:0 \
  hermes-agent gateway run > "$fixture/gateway.log" 2>&1 &
daemon_pid=$!
trap 'kill -TERM "$daemon_pid" 2>/dev/null || true; wait "$daemon_pid" 2>/dev/null || true' EXIT
base=''
for attempt in {1..50}; do
  base="$(rg -o 'dashboard=http://127\.0\.0\.1:[0-9]+' "$fixture/gateway.log" | cut -d= -f2 || true)"
  if test -n "$base" && curl -fsS "$base/api/health" >/dev/null; then break; fi
  sleep 0.2
done
test -n "$base"
jar="$fixture/cookies"
curl -fsS -c "$jar" "$base/kanban" >/dev/null
api="$base/api/plugins/kanban"
req() { curl -fsS -b "$jar" "$@"; }
json() { req -H 'Content-Type: application/json' "$@"; }
req "$base/api/dashboard/plugins" | jq -e 'any(.[]; .name == "kanban" and .tab.path == "/kanban")' >/dev/null
req "$base/dashboard-plugins/kanban/dist/index.js" >/dev/null
test "$(curl -sS -o /dev/null -w '%{http_code}' -X POST "$api/dispatch?dry_run=true")" = 401

json -d '{"slug":"demo","switch":true}' "$api/boards" | jq -e '.current=="demo"' >/dev/null
id="$(json -d '{"title":"Smoke card","assignee":"default"}' "$api/tasks?board=demo" | jq -er '.task.id')"
json -d '{"body":"Smoke comment"}' "$api/tasks/$id/comments?board=demo" | jq -e '.ok' >/dev/null
printf 'example attachment\n' > "$fixture/example.txt"
aid="$(req -F "file=@$fixture/example.txt" "$api/tasks/$id/attachments?board=demo" | jq -er '.attachment.id')"
req "$api/attachments/$aid?board=demo" | cmp "$fixture/example.txt"
req "$api/tasks/$id?board=demo" | jq -e '.comments[0].body=="Smoke comment"' >/dev/null

before="$(req "$api/board?board=demo" | jq -er '.latest_event_id')"
req -X POST "$api/dispatch?board=demo&dry_run=true&max=1" |
  jq -e --arg id "$id" '.dry_run and .spawned==[] and any(.would_spawn[]; .[0]==$id)' >/dev/null
test "$(req "$api/board?board=demo" | jq -er '.latest_event_id')" = "$before"

archive="$(json -d '{}' "$api/boards/demo/export" | jq -er '.archive')"
jq -cn --arg path "$archive" '{archive:$path,switch:true}' |
  json -d @- "$api/boards/import" | jq -e '.board=="demo-2" and .current=="demo-2"' >/dev/null
req "$api/tasks/$id?board=demo-2" | jq -e '.task.title=="Smoke card" and (.attachments|length)==1' >/dev/null
req -X DELETE "$api/boards/demo" | jq -e '.result.action=="archived"' >/dev/null
test "$(curl -sS -o /dev/null -w '%{http_code}' -b "$jar" "$api/board?board=demo")" = 404
printf 'Kanban board, task, artifact, preview, transfer and archive checks passed\n'
```

Expected final line is `Kanban board, task, artifact, preview, transfer and archive checks passed`.
In a browser on the same temp daemon, select Kanban, open the drawer, add a comment from a second tab, and
confirm it arrives without reloading. Open the attachment and switch boards; the prior board's updates must stop.
Real unattended turns and estimate/specify/decompose/auto-describe need a configured supported model account.
Actual delivery needs a configured live gateway adapter and authorized home channel. Use fake transports for
tests and keep real-account observations separate from the offline acceptance result.
