# Close the known defects

**Goal** Users can save, clone and restore settings without mixing credentials and config. A failed forced import
restores earlier files. Cron, curator, gateway and provider fixes are observable through their normal interfaces.
The final script runs the regression scenarios against isolated profiles and loopback fixtures.

**State today** Verified at 2c2ff29. The repository records no dev mode in PLAN.md.
The twenty in-scope BACKLOG.md rows map to these source paths.

| Backlog row | Source evidence | Task |
|---|---|---|
| Forced restore partial publication | CLI main.rs `publish_staged_import` returns at the first failed rename | 11.07b |
| Settings pair writers | Daemon messaging/onboarding, `add_mcp_server`, `create_profile`; CLI import | 11.02–07c |
| Cron references a just-archived skill | Archive checks race `CronStore::create_job` | 11.10a–c |
| Curator CLI pause lock | CLI main.rs and tui.rs write stale state through `curator_save_state` | 11.08 |
| Redirected curator endpoint lock | `consolidation_stage` locks effective home; `ProfileInfo::secrets` reads both | 11.09 |
| Directory sync after commit | Fixed in `aux_pair::publish_aux_pair`; cleanup errors warn after commit | 11.01 |
| One-shot deadline drops settlement | `run_one_turn_budgeted` drops pending manual cron settlement | 11.11a–b |
| First kanban restore races WAL | `publish_db_locked_with_link` races an unfenced `KanbanDb::open` | 11.06 |
| Rotated Codex grant lost after 30 s | `install_refreshed_codex_tokens` drops the result on settings-lock timeout | 11.12 |
| Slash cron list is stale | TUI cron dispatcher calls `cron_lines` directly while `cron_mutate` queues | 11.13 |
| Native writer lock/upload/link checks | Native branches exist in `lock_exclusive_nb`, upload and DB swap | 11.15 |
| Git-dependent tests affect outer ignore | `worktree_creates_isolated_tree_in_temp_git_repo` negative case | 11.14 |
| Chrono advisory | Cargo.lock has chrono 0.4.45; see active graph gate below | 11.16 |
| Gateway alternate executable | `ProcIdentity::is_service` relies on `argv0_is_hermes` basename | 11.17 |
| Invalid troll registry is silent | `troll_env_map` discards nonzero status | 11.18 |
| Health version | `health_body` and `RuntimeState::status_payload` use daemon crate version | 11.19 |
| Partial summary/video accepted | Both CLI compression paths and `video_analyze_payload` accept text alone | 11.20a–b |
| Text repeats on tool retry | `run_turn` retries unconfirmed calls after observing their text | 11.21 |
| Responses reasoning order | `convert_messages` sorts by positions; Agent `tool_calls_value` has none | 11.22 |
| Chat Completions missing stream usage | `OpenAiChatTransport::build_body` sends the stream flag alone | 11.23 |

**Upstream reference** Python `hermes_cli/web_routers/{messaging,mcp}.py` defines settings routes and validation.
`hermes_cli/profiles.py::create_profile` stages before publishing. `hermes_cli/backup.py::_import_members_exclusive`
defines archive inputs and preserves keep-host files. `cron/jobs.py::_jobs_lock`, `create_job`, `update_job`, and
`cron/scheduler.py::_apply_monitor_gate` define mutation and monitor order. Provider and curator symbols are named
in their tasks. The paired journal, SQLite import locks, troll resolver and Rust release version are Rust-owned.

**Threat sketch**

- Profile credentials and config share a trust boundary. A crash or another writer can mix generations.
- Dashboard users and imported archives can supply values. Keep profile confinement and validate before updating.
- Journal only fixed targets under the config lock. Preserve existing modes and keep new secret files private.
- A local CLI, cron writer and curator can race. Fence the safety check with the mutation it protects.
- Provider data can end mid-call. Keep incomplete results away from history replacement, tool dispatch and video success.
- Gateway lifecycle may receive stale PID records. Keep exact command, executable and process-identity checks.

**Decisions**

- Reuse ADR 0001's settings journal. Independent atomic renames still permit a mixed pair on interruption.
- Give forced restore private preimages and roll back returned I/O failures. A whole-tree rename would change
  profile paths and bypass live DB writer locks. Whole-archive crash recovery is outside this plan.
- Order config locks root first and direct profile locks deterministically. A lock per call leaves cross-file gaps.
- Keep existing CLI and JSON envelopes. Python's live platform restarts and full clone policy are separate features.
- Preserve live streaming and suppress only a repeated retry prefix. Buffering every tool-capable stream adds latency.
- Keep ephemeral fallback with a diagnostic for a failed troll lookup. Forcing a valid registry would break optional setups.
- Require native and audit receipts for those rows. Cross-compile evidence and advisory ignores do not close them.
- Use the current scope and defaults below. There are no OWNER questions.

**Interfaces**

These signatures are internal to the named crate except where the existing callers cross crates. SQL schema is unchanged.
No new public config keys or environment variables. `platforms.<id>.enabled` remains optional and missing is disabled.
`PORT_GATEWAY` and `PORT_DASHBOARD` default to `127.0.0.1:0` when neither explicit nor leased.
`PORT_TUI_WS` keeps its existing unset behavior. CLI `--run-budget` still defaults to no deadline.

```rust
// hermes-config
pub fn publish_aux_pair(self, env: &[u8], config: &[u8]) -> Result<(), ConfigError>;
pub fn publish_aux_pair_with_modes(
    self, env: &[u8], config: &[u8], env_mode: u32, config_mode: u32,
) -> Result<(), ConfigError>;
pub fn publish_aux_pair_while_locked(
    &self, env: &[u8], config: &[u8], env_mode: u32, config_mode: u32,
) -> Result<(), ConfigError>;
pub fn recover_aux_pair_while_locked(&self) -> Result<(), ConfigError>;
pub fn acquire_waiting_for_writer(home: &Path) -> Result<Self, ConfigError>;

// hermes-daemon, dashboard_api_messaging.rs
fn save_platform_settings(
    home: &Path, id: &str, enabled: Option<bool>, updates: &[(&str, &str)], removes: &[&str],
) -> ApiResult<()>;

// hermes-kanban and hermes-cron
pub fn try_lock_board_open(path: &Path) -> KanbanResult<std::fs::File>;
pub fn persist_monitor_state_with_store(
    store: &CronStore, home: &Path, job_id: &str, hash: &str, output: &str, changed_ts: i64,
) -> CronResult<()>;
```

Existing requests and successful responses used for acceptance. Sample IDs and tokens are fixture strings.

| Route | Request JSON | Response JSON |
|---|---|---|
| PUT /api/messaging/platforms/discord | See messaging example below | See messaging example below |
| POST /api/messaging/telegram/onboarding/{id}/apply | `{"allowed_user_ids":["123"],"profile":"default"}` | See below |
| POST /api/messaging/whatsapp/onboarding/{id}/apply | `{"mode":"self-chat","allowed_users":""}` | See below |
| POST /api/mcp/servers | See MCP example below | See below |
| POST /api/profiles | `{"name":"cloned","clone_from_default":true}` | See below |
| GET /health | — | `{"status":"ok","platform":"hermes-agent","version":"<VERSION>"}` |

```json
{"profile":"default","enabled":true,"env":{"DISCORD_BOT_TOKEN":"fixture"},"clear_env":[]}
{"ok":true,"platform":"discord","hot_served":false,"live":{"applied":false,"state":null}}
{"ok":true,"platform":"telegram","bot_username":"fixture_bot","needs_restart":true}
{"ok":true,"platform":"whatsapp","needs_restart":true}
{"name":"fixture","url":"http://127.0.0.1:1/mcp","auth":"header","bearer_token":"fixture"}
{
  "name":"fixture","transport":"http","url":"http://127.0.0.1:1/mcp","command":null,"args":[],"env":{},
  "auth":"header","enabled":true,"tools":null,"source":"config","plugin":null,
  "state":"configured","registry_state":"configured"
}
{
  "ok":true,"name":"cloned","path":"<root>/profiles/cloned","model_set":false,"model_error":null,
  "mcp_written":false,"skills_disabled":false,"hub_installs":[],"soul_set":false,"warnings":[]
}
```

Messaging state in the example is nullable and computed after the update. Platform allowlists and profile
selection are unchanged. MCP defaults to `auth:"none"` with empty `args` and `env`. Its bearer slot is
`MCP_<NORMALIZED_NAME>_API_KEY` and YAML contains `Authorization: Bearer ${MCP_<NORMALIZED_NAME>_API_KEY}`.
The profile clone flag defaults to false. Pair files and manifest names remain `.env`, `config.yaml` and
`aux-pair-generation.json`. New staged update and clone secrets use Unix mode 0600.

**Tasks**

| ID | Title | Size | Depends on | HOT files |
|---|---|---|---|---|
| 11.01 | Cover post-commit directory sync failure | S | — | aux_pair.rs |
| 11.02 | Journal messaging settings **STRONG** | S | 11.01 | dashboard_api_messaging.rs |
| 11.03 | Journal Telegram and WhatsApp onboarding | S | 11.02 | dashboard_api_messaging.rs |
| 11.04 | Journal dashboard MCP server creation **STRONG** | S | 11.01 | dashboard_api_ext.rs |
| 11.05 | Journal profile cloning **STRONG** | M | 11.01 | dashboard_api.rs, main.rs |
| 11.06 | Serialize kanban open and restore **STRONG** | S | — | main.rs |
| 11.07a | Let forced import publish through a retained lock | S | 11.01 | write_lock.rs |
| 11.07b | Give forced restore a file rollback ledger **STRONG** | M | 11.06 | main.rs |
| 11.07c | Journal the forced import settings pair **STRONG** | M | 11.07a, 11.07b | main.rs |
| 11.08 | Merge CLI curator state under its pause lock | M | — | main.rs, tui.rs, curator_driver.rs |
| 11.09 | Lock both redirected curator settings sources **STRONG** | S | — | curator_driver.rs |
| 11.10a | Refuse new archived cron skill links **STRONG** | M | — | store.rs |
| 11.10b | Fence daemon archives against cron writers **STRONG** | S | 11.10a | curator_driver.rs |
| 11.10c | Fence CLI and TUI archives against cron writers **STRONG** | M | 11.08, 11.10a | main.rs, tui.rs |
| 11.11a | Drain started manual cron results at the one-shot deadline **STRONG** | M | — | main.rs |
| 11.11b | Drain started monitor detection writes **STRONG** | M | 11.11a | main.rs, scheduler.rs |
| 11.12 | Retain a rotated Codex grant through settings contention **STRONG** | S | — | turn_factory.rs, write_lock.rs |
| 11.13 | Order slash cron reads after queued mutations | S | — | tui.rs |
| 11.14 | Isolate Git-dependent tests from enclosing repositories | S | — | — |
| 11.15 | Close the platform validation row with native evidence | S | 11.06, 11.07b, Windows build | BACKLOG.md |
| 11.16 | Verify removal of the transitive chrono advisory | S | Upstream releases | BACKLOG.md |
| 11.17 | Identify gateway processes under an alternate name **STRONG** | M | — | pid_lock.rs, cli.rs |
| 11.18 | Surface invalid port registry input | S | — | config.rs |
| 11.19 | Report the release version in health output | S | — | — |
| 11.20a | Reject incomplete conversation summaries | M | — | main.rs, tui.rs |
| 11.20b | Reject incomplete video analysis | S | — | — |
| 11.21 | Prevent duplicate displayed text on output-cap retry **STRONG** | M | — | agent.rs, conversation.rs |
| 11.22 | Preserve Responses reasoning and call item order | M | 11.21 | agent.rs, conversation.rs, codex.rs |
| 11.23 | Request Chat Completions stream usage | M | — | client.rs |
| 11.24 | Record verified backlog closures | S | Accepted implementation tasks | BACKLOG.md |

### 11.01 Cover post-commit directory sync failure (S)

**Files** Existing `crates/hermes-config/src/aux_pair.rs` — `publish_aux_pair`, `cleanup_aux_artifacts`, tests.

**Read first** Rust `write_aux_manifest`, `recover_aux_pair_artifacts`, `committed_aux_publish_succeeds_when_cleanup_fails`.
Python `hermes_cli/web_routers/mcp.py::add_mcp_server` uses one lock scope. Commit recovery is Rust-specific.

**State today** Already fixed for cleanup after commit. `publish_aux_pair` warns and returns `Ok(())` when
`cleanup_aux_artifacts` fails. The existing test blocks artifact removal. The commit-marker fsync precedes commit.

**Tests first** In `aux_pair.rs`, add `committed_aux_publish_succeeds_when_cleanup_dir_sync_fails`. Seed two old files.
Inject `io::Error::other("injected cleanup directory sync failure")` on the first cleanup directory sync only.
Expect success, both new files, and committed debris. Acquire a fresh lock normally and expect clean debris and the new pair.
The regression is already fixed, so expect green against current behavior once the test seam exists.

**Do**

1. Let the private cleanup routine take `sync_dir: impl FnMut(&Path) -> std::io::Result<()>` for its three sync calls.
   Thread the callback through the private publisher. Production and recovery pass `sync_aux_dir`.
2. Keep every staging, data and commit-marker sync on its current path. Preserve the warning and success after commit.

**Accept** `cargo test -p hermes-config aux_pair` passes, including rollback and cleanup retry tests.
**If** A failure occurs during the commit-marker sync, keep the prepared-marker rollback. That is a pre-commit error.

### 11.02 Journal dashboard messaging settings (S) **STRONG**

**Files** Existing `crates/hermes-daemon/src/dashboard_api_messaging.rs` — `update_messaging_platform`, writers, tests.

**Read first** Rust `read_env_file`, `read_config_object`, `set_platform_enabled`, `write_config_object_locked`,
`ConfigWriteLock::publish_aux_pair_with_modes` in hermes-config. Python
`hermes_cli/web_routers/messaging.py::update_messaging_platform`.

**Tests first** In `dashboard_api_messaging.rs`, add `messaging_invalid_yaml_does_not_save_env`. Seed malformed YAML and
a fake env map, then PUT `discord` with `{"env":{"DISCORD_BOT_TOKEN":"fixture"},"enabled":true}`. Expect 500 and original
bytes for both files. Today the env update has already landed. Also verify env-only requests leave YAML byte-identical.

**Do**

1. Extract pure mutation `fn put_platform_enabled(config: &mut Map<String, Value>, id: &str, enabled: bool)`
   from `set_platform_enabled`. Keep the existing wrapper for onboarding until 11.03.
2. Add the file-local interface below. Under one `lock_profile_config`, read and merge env. Refuse read errors
   other than an absent file. Remove keys before applying updates. With `enabled: None`, keep the existing env-only writer.
   With `Some`, read and patch
   YAML and serialize both payloads before publication. Fresh files are 0600. Preserve each existing file's Unix
   mode using `hermes_config::config_mode_for_write` for each path. Use `publish_aux_pair_with_modes`.
3. Route the PUT handler through the helper. Preserve key allowlist, trimming, blank skipping, redaction rejection,
   profile selection and live status response. Reject new env values containing CR, LF or NUL before serialization.
   Use 400 with `Environment values must be single-line strings.` Never include the value in an error.

```rust
fn save_platform_settings(
    home: &Path, id: &str, enabled: Option<bool>, updates: &[(&str, &str)], removes: &[&str],
) -> ApiResult<()>;
```

**Accept** `cargo test -p hermes-daemon dashboard_api_messaging` passes.
**If** YAML fails to parse or emit, return its existing error before any env write. Keep parser and serializer behavior.

### 11.03 Journal Telegram and WhatsApp onboarding (S)

**Files** Existing `crates/hermes-daemon/src/dashboard_api_messaging.rs` — the two apply handlers and tests.

**Read first** Rust `apply_telegram_onboarding`, `apply_whatsapp_onboarding`, `save_platform_settings`,
`telegram_onboarding_with_stub_getme`, `whatsapp_onboarding_linked_session_and_bridge_error`. Python
`hermes_cli/web_routers/messaging.py::apply_telegram_onboarding` and `apply_whatsapp_onboarding`.

**Tests first** In the same module add `telegram_apply_save_failure_keeps_pairing` and
`whatsapp_apply_save_failure_keeps_pairing`. Reuse the successful mock pairing fixtures. Seed malformed YAML before apply.
Expect 500, original env and YAML bytes, and the same pairing record. Today each handler has already written env.
Fix the YAML and retry the same apply. Expect the existing success body and the pairing record consumed.

**Do**

1. In Telegram call `save_platform_settings(&home, "telegram", Some(true), &updates, &[])` with
   `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USERS`. Keep numeric IDs, stable deduplication and comma joining.
   Keep `Allowed Telegram user IDs must be numeric.` and `Add at least one allowed Telegram user ID.`
2. In WhatsApp call the same helper with `"whatsapp"` and its existing `updates` vector. Preserve
   `WHATSAPP_DM_POLICY=pairing`, `WHATSAPP_ENABLED=true`, mode and self-chat fallback. Blank list preserves old values.
3. Keep record removal after success, unchanged responses and `needs_restart: true`. Remove the old wrappers
   `save_env_updates`, `set_platform_enabled` and `write_config_object_locked` if their last callers are gone.

**Accept** `cargo test -p hermes-daemon dashboard_api_messaging` passes.
**If** A fixture expects Python's live gateway restart, preserve the Rust `needs_restart` contract.

### 11.04 Journal dashboard MCP server creation (S) **STRONG**

**Files** Existing `crates/hermes-daemon/src/dashboard_api_ext.rs` — `add_mcp_server`, `set_env_value`, tests.

**Read first** Rust `normalize_mcp_create`, `read_config`, `mutate_config`, `read_env_map`,
`mcp_crud_roundtrip_on_temp_config`.
Python `hermes_cli/web_routers/mcp.py::add_mcp_server` and `hermes_cli/mcp_config.py::_save_bearer_auth_token`.

**Tests first** Add `mcp_create_bearer_keeps_env_when_recovery_fails` in dashboard_api_ext.rs. Seed valid
YAML and fake env, then use a directory at `hermes_config::AUX_MANIFEST_TEMP` to block recovery cleanup.
POST the header-auth fixture and expect 500, identical env and YAML. Today the bearer is written before the
config lock fails. Remove the fixture blocker and retry. Verify 200, env interpolation and no token in the response.

**Do**

1. Acquire `lock_profile_config` after input validation. Read YAML and check for duplicates under the guard.
   Preserve 409 and `Server '{name}' already exists`. Insert in `section_mut(config, "mcp_servers")`.
2. With a bearer, use the existing env parser with a strict writer read. Treat only NotFound as absence.
   Reject CR, LF and NUL in normalized token with `Bearer token must be a single-line string`. Serialize both payloads.
   Stage with `publish_aux_pair_with_modes` and `config_mode_for_write` for each path. Fresh env is 0600 even
   though the prior generic env helper used 0644. Preserve the Authorization interpolation and redacted summary.
3. With no bearer call `write_config_locked` under the held guard. Do not call `mutate_config` from this guard.
   Delete `set_env_value` if unused and keep other MCP routes unchanged.

**Accept** `cargo test -p hermes-daemon mcp_` passes.
**If** The journal reports pending recovery, do not bypass it via a standalone env write.

### 11.05 Journal profile cloning (M) **STRONG**

**Files** Existing `crates/hermes-daemon/src/dashboard_api.rs` — `create_profile`, tests. Existing
`crates/hermes-cli/src/main.rs` — `profile_create_dir`, `profile_rename_dir`. Existing
`crates/hermes-daemon/src/dashboard_api_ext.rs` —
`unique_suffix` visibility only.

**Read first** Rust `profile_home`, `confine_named_profile`, `profile_tombstone_path`,
`retired_profile_home_refused_then_recreated`,
and hermes-config `ConfigWriteLock::publish_aux_pair_with_modes`. Python `hermes_cli/profiles.py::create_profile`
and `hermes_cli/profiles_initialization.py::publish_staging`.

**Tests first** Add `profile_clone_read_error_never_creates_visible_profile` in `dashboard_api.rs`. Source YAML is a
directory, source env is a fake fixture. `POST /api/profiles` with `{"name":"cloned","clone_from_default":true}`
returns 500 and no destination. Today it returns success with a partial profile. Add `profile_clone_copies_optional_pair`
for both files present, one absent and both absent. The destination has exactly the source setting files, mode 0600.

**Do**

1. Take the default config lock for dashboard creation and named CLI create/rename before collision checks.
   Check the profiles root with `symlink_metadata` and reject an existing non-directory or symlink.
   Read both source files under the root guard,
   handling only NotFound as absence. Keep the Rust API's selection of bytes. Python's channel stripping is a
   separate profile policy and would change existing Rust clone contents.
2. For clone requests make a private hidden sibling `.<name>.staging-<unique_suffix>` using exclusive `create_dir`.
   Create it with Unix mode 0700. Hold the root lock while taking the new staging home's lock. If both files exist,
   journal them with explicit 0600 modes. If just one exists, use `atomic_write_with_mode` with 0600 for that file.
   Write optional SOUL in staging and propagate failures before publication.
3. Check the destination leaf with `symlink_metadata` immediately before the staging directory rename. An existing
   file, directory or symlink returns the existing duplicate-name error. The root lock serializes cooperating CLI,
   dashboard and import writers. Clear the tombstone after publication. If clearing fails, report the published
   directory and its unresolved tombstone.
   Remove only this call's
   exclusively created staging directory on failure. Keep non-clone request and success fields as before.

**Accept** `cargo test -p hermes-daemon profile_clone` and `cargo test -p hermes-cli profile_create` pass.
**If** No profile identity file is requested and the pair is absent, keep the existing empty-profile result.

### 11.06 Serialize kanban open and restore (S) **STRONG**

**Files** Existing `crates/hermes-kanban/src/db.rs` and `src/lib.rs` in hermes-kanban. Existing
`crates/hermes-cli/src/main.rs` — `publish_staged_import`, `publish_db_locked_with_link`, restore tests.

**Read first** Rust `KanbanDb::open`, `try_lock_sqlite_for_import` in hermes-cron, and
`new_kanban_moves_stale_sidecars_before_link_and_leaves_them_aside_on_race`. Python
`hermes_cli/backup.py::_import_members_exclusive` dispatches by DB type.

**Tests first** In `main.rs`, add `restore_kanban_lifecycle_contention_leaves_board_and_sidecars`. Hold the new
kanban guard, populate staged DB and live stale sidecars, and force restore. Expect preflight refusal, sidecars
in place and no board publication. Retry after release and expect integrity OK and no `.import-old-wal`.
Today restore proceeds because it only locks the staged SQLite file when the destination is absent.

**Do**

1. In hermes-kanban expose `pub fn try_lock_board_open(path: &Path) -> KanbanResult<std::fs::File>`.
   Append `.open.lock` to the DB filename. Use `OpenOptions` read/write/create, truncate false, Unix mode 0600,
   and `File::try_lock` as in hermes-config. Hold the file through `KanbanDb::open` setup and schema migration.
   For normal opens, retry contention
   to the existing `BUSY_TIMEOUT_MS` budget. Restore uses the immediate try path.
2. In forced restore obtain the same guard before probing any kanban destination. Keep guards alive through publish
   and rollback. Open the canonical DB path using the same lock pathname. Keep the SQLite import lock for existing
   boards and the no-clobber hard link for first creation. Refuse busy before moving sidecars.
3. In the first-board link failure path, preserve sidecars as-is if a non-cooperating board has appeared; otherwise
   restore the moved sidecars. The old synthetic link-race test still covers a bypass of the advisory lock.

**Accept** `cargo test -p hermes-kanban` and `cargo test -p hermes-cli kanban` pass.
**If** Source import contains `kanban.db.open.lock`, `import_member_publishable` already skips the `.lock` suffix.

### 11.07a Let forced import publish through a retained lock (S)

**Files** Existing `crates/hermes-config/src/write_lock.rs` — `ConfigWriteLock`, tests.

**Read first** Rust `ConfigWriteLock::publish_aux_pair_with_modes` and `aux_pair::publish_aux_pair`. Python
`hermes_cli/backup.py::_import_members_exclusive` owns import dispatch but has no recovery journal.

**Tests first** Add `borrowed_pair_publish_keeps_config_lock` to `write_lock.rs`. Publish two fixture payloads,
then a second acquire with `Duration::ZERO` must fail until the original guard drops. Existing API consumes the guard.

**Do**

1. Add both methods below. Delegate to the private publisher and recovery routine. Keep the consuming methods. Have the
   consuming with-modes variant delegate to the borrowed one. Existing callers retain their drop timing.
2. Document that recovery can still be pending on failure. A caller must diagnose recovery before another publication.

```rust
pub fn publish_aux_pair_while_locked(
    &self, env: &[u8], config: &[u8], env_mode: u32, config_mode: u32,
) -> Result<(), ConfigError>;
pub fn recover_aux_pair_while_locked(&self) -> Result<(), ConfigError>;
```

**Accept** `cargo test -p hermes-config write_lock` passes.
**If** Cleanup leaves a committed manifest, initial publication remains successful. Recovery on the next acquire clears it.

### 11.07b Give forced restore a file rollback ledger (M) **STRONG**

**Files** Existing `crates/hermes-cli/src/main.rs` — `publish_staged_import`, DB publication tests. New
`crates/hermes-cli/src/import_rollback.rs` — `ImportRollback` and file snapshot/rollback helpers.

**Read first** Rust `publish_db_locked_with_link`, `check_import_target`, `copy_import_source`,
`backup_zip::partial_sibling_path`, `publish_db_locked_rollback_restores_main_and_sidecars_together`. Python
`hermes_cli/backup.py::_import_members_exclusive` accumulates per-member errors. Rust will roll them back.

**Tests first** Add `forced_import_restores_all_prior_members_on_publish_error` to `main.rs`. Give a test-only
publish callback an error before the third install, after an existing cron DB with sidecars and a new ordinary
file publish. Expect prior DB and sidecar bytes, new file absent, staging archive intact. Today both prior installs remain.
Cover a post-rename cleanup error on the failed member and expect rollback of that member too.

**Do**

1. After preparation and lock acquisition, create private same-filesystem preimages for all live targets and
   each supported DB's `-wal`, `-shm`, `-journal` siblings. Use exclusive 0600 partial siblings, sync content,
   record the old permissions for restoration and record absence explicitly. Keep preimages outside archive members.
   If capture fails, discard only preimages created by this run and refuse before publishing. Preserve filtering.
2. Track attempted entries before their first mutation. On any publish or private SQLite cleanup error, close
   private SQLite handles, retain live advisory locks and roll back attempted entries in reverse. Replace existing
   originals atomically, remove newly published paths whose preimage was absent, and restore sidecar sets as a unit
   under the board/DB guards. Restrict removal to files created by this publish. Restore former permissions.
3. Use a unique rollback-copy name and preserve copies until rollback succeeds. Only clean `.import-old*` files
   actually created by the current `publish_db_locked_with_link`; leave prior artifacts alone. Keep copies on a
   failed rollback, report every unrestored path and usable copy path, and distinguish full rollback from incomplete.
   Cleanup after successful commit can warn. It must not turn a committed restore into a failure.

```rust
impl ImportRollback {
    pub(crate) fn capture(target: &Path, db: bool) -> Result<Self, String>;
    pub(crate) fn restore(&self) -> Result<(), String>;
    pub(crate) fn discard(self) -> Result<(), String>;
}
```

**Accept** `cargo test -p hermes-cli publish_` and `cargo test -p hermes-cli forced_import` pass.
**If** The leaf that blocked an exclusive first-board link belongs to an uncooperating process, never unlink it.
Return incomplete with the retained sidecar paths. The rollback ledger covers I/O errors during this invocation.

### 11.07c Journal the forced import settings pair (M) **STRONG**

**Files** Existing `crates/hermes-cli/src/main.rs` — `publish_staged_import` and import tests. Existing
`crates/hermes-cli/src/import_rollback.rs` — grouped entries and settings rollback.

**Read first** Rust `import_member_publishable`, `publish_staged_import_recovers_root_and_named_profiles_before_publish`,
`keep_host_publish_preserves_host_files_only_when_hosted`, and hermes-config
`ConfigWriteLock::publish_aux_pair_while_locked`. Python `hermes_cli/backup.py::_import_members_exclusive`.

**Tests first** In `main.rs` add `force_import_pairs_root_and_named_profile_settings`. Use both pairs and one
config-only member for a second named profile. Expect count five and absent env for the config-only profile.
Use the publication injection seam to block named-pair staging via `AUX_MANIFEST_TEMP` after recovery. Assert the
failed pair stays intact and earlier DBs and pairs regain preimages. The config crate tests the second-rename fault.
Today the plain rename path leaves previously published bytes. Re-run the keep-host test with both settings in the archive.

**Do**

1. Create missing profile homes during preflight, as existing lock acquisition does. Canonicalize homes and
   deduplicate aliases before locking. Keep guards keyed by canonical parent. Acquire root first, then distinct
   named homes in sorted order. Classify pairs only at root and direct named
   profile homes after filtering. Preserve arbitrary nested files and single-member imports.
2. Read the two prepared temp payloads with 0600 modes. Publish both under the matching retained guard with
   `publish_aux_pair_while_locked`. Treat the pair as one attempt, count it as two files. Keep state.db ordering and use the
   same preinstall fault seam for ordinary and pair entries.
3. On failure roll back the group along with earlier members. For earlier pairs with both old files present,
   resolve any pending state via `recover_aux_pair_while_locked`, then republish captured bytes and modes.
   For partial/absent old pairs, restore exact presence under the retained guard from the rollback ledger.
   On journal recovery failure retain its artifacts, avoid raw overwrites of that pair and report incomplete rollback.
   Keep root-only `--keep-host` behavior. Drop guards only after all rollbacks and private-file disposal.

**Accept** `cargo test -p hermes-cli import` passes, including forced restore for root and named profiles.
**If** An alias makes two staged files resolve to the same leaf, retain the existing refusal before live publication.

### 11.08 Merge CLI curator writes under the pause lock (M)

**Files** Existing `crates/hermes-daemon/src/curator_driver.rs` — export `update_curator_state`. Existing
`crates/hermes-cli/src/main.rs` — `run_curator_at_home`, `run_curator_run`, tests. Existing
`crates/hermes-cli/src/tui.rs` — `curator_command`, `curator_run`, replace `curator_save_state`.

**Read first** Rust `update_curator_state`, `curator_state_path`, `curator_pass_reports_busy_state_lock_without_waiting`.
Python `hermes_cli/curator.py::_set_paused`, `_cmd_run`.

**Tests first** In main.rs add `cli_curator_pause_refuses_contended_state_lock`. Hold `skills/.curator_state.lock`
via an exclusive file lock, seed `paused:false`, call Pause and expect failure and identical state. Today it succeeds.
Add `cli_curator_run_merge_preserves_new_pause`. Set a concurrent pause and run count before recording a run.
Expect the pause to survive and latest count incremented. Today the run path writes its stale snapshot.

**Do**

1. Export the daemon's `update_curator_state` and use it from both CLI surfaces. Keep nonblocking locking,
   unreadable-file refusal and unrelated JSON fields.
2. Replace pause/resume with a merge changing only `paused`. Preserve `Curator paused.`, `Curator resumed.` and
   the named failure. Keep the pre-run paused/unreadable checks.
3. Replace the full-state writer with the function below and call it after transitions. Under the merge lock remove
   legacy `runs` and `summary`, increment the latest `run_count`, set last-run fields, and set `last_report_path`
   only when supplied. Preserve the message distinguishing applied transitions from a failed run-state write.

```rust
pub(crate) fn curator_record_run(
    home: &Path, at: &str, summary: &str, seconds: f64, report: Option<&Path>,
) -> Result<(), String>;
```

**Accept** `cargo test -p hermes-cli curator` and `cargo test -p hermes-daemon curator_driver` pass.
**If** The state is read solely for status or dry-run, use its read-only path.

### 11.09 Lock both sources of redirected curator settings (S) **STRONG**

**Files** Existing `crates/hermes-daemon/src/curator_driver.rs` — `consolidation_stage`, tests.

**Read first** Rust `ProfileInfo::secrets` in cron_ticker.rs, `ProfileSecrets::load` and `resolve_chat_model`
in turn_factory.rs, and `make_curator_consolidator` in curator_fork.rs. Python
`hermes_cli/web_routers/_common.py::config_write_scope` provides profile-scoped config access.

**Tests first** Add `redirected_curator_snapshot_respects_settings_source_lock` to curator_driver.rs.
Use separate effective and Python fixture roots. Hold the redirected lock. Invoke consolidation and expect
`auxiliary.curator config snapshot unavailable:` and zero fork calls. Today only the effective lock is taken.
With both roots aliasing the same directory expect a single acquisition and a configured judge.

**Do**

1. In the judge snapshot closure, canonicalize the effective home and the existing redirected Python root.
   Deduplicate and acquire effective first, then redirected. Treat a missing redirected root as absent input.
2. Hold both locks through secrets, env references, model resolution, and judge construction. Drop before remote
   work. Keep effective home for curator state, auxiliary config, skills and DBs.
3. On lock failure use the existing `auxiliary.curator config snapshot unavailable: {e}` prune-only path.
   This coordinates ADR 0001 writers. Python's process config scope uses a separate locking scheme.

**Accept** `cargo test -p hermes-daemon curator_driver` passes.
**If** The roots alias through a symlink, acquire the canonical lock exactly once.

### 11.10a Refuse newly attached archived skills in the cron store (M) **STRONG**

**Files** Existing `crates/hermes-cron/src/store.rs` — `CronStore::create_job`, `update_job`, tests. Existing
`crates/hermes-cron/Cargo.toml`, `Cargo.lock`. New `crates/hermes-cron/src/archived_skills.rs` as a store submodule.

**Read first** Rust `archive_skill_dir`, `discover_skills`, `parse_skill_file`, `UsageLedger::load`,
`CronStore::path`, `canonical_skill_names`. Python `cron/jobs.py::create_job`, `update_job` and `_jobs_lock`.

**Tests first** Add `create_and_edit_refuse_new_archived_skill_links` in store.rs. Put a fixture with its canonical
declared name in an archived directory whose basename differs. Attach the name in create and edit.
Expect no insert or update. Both succeed today. An installed replacement resolves. An unrelated legacy job edit succeeds.

**Do**

1. Add existing workspace crate `hermes-skills = { path = "../hermes-skills", default-features = false }` (0.1.0).
   From the DB parent inspect `skills/.archive` using `parse_skill_file` for canonical archived names and
   `UsageLedger` for archive records. Match the frontmatter name, falling back to the dirname. Use
   `discover_skills` and `entry_matches_key` for live profile matches.
   Check only when adding explicit links. Distinguish absent archives from unreadable ones.
2. Under the already held cron store writer ownership, refuse an archived name without a live match via
   `CronError::InvalidSchedule(format!("Skill '{name}' is archived; restore it before scheduling it."))`.
   On update check only newly added names after canonicalization. Keep established behavior for names never archived,
   including bundled skills. Existing legacy whole-word prompt pinning remains a curator rule.
3. Declare `#[path = "archived_skills.rs"] mod archived_skills;` in store.rs. The store seam covers CLI, slash, tool,
   dashboard and suggestions. Keep the schema and normal create/edit validation intact.

**Accept** `cargo test -p hermes-cron store::` passes.
**If** A live replacement has the same name, keep the link. Restored skills must be schedulable again.

### 11.10b Fence daemon archives against cron writers (S) **STRONG**

**Files** Existing `crates/hermes-daemon/src/curator_driver.rs` — `cron_referenced_skill_names`, `consolidation_stage`,
automatic transition call and tests.

**Read first** Rust `run_consolidation_fork` in hermes-skills and `try_acquire_writer_lock`, `create_job`
in hermes-cron. Python `cron/jobs.py::_jobs_lock`, `hermes_cli/curator.py::_cmd_prune`.

**Tests first** Add `curator_archive_refuses_while_cron_writer_owned` to curator_driver.rs. Hold
`try_acquire_writer_lock` with a stale eligible skill fixture. Expect no move. Release and create a referring job,
then rerun; expect the skill remains active. Today a read can miss the writer's uncommitted reference.

**Do**

1. Take the cron DB writer lock just before the final protected-set read for automatic transitions. On contention
   return the existing pre-transition refusal with the lock error. Hold through `apply_automatic_transitions`.
2. In `wrapped_runner` acquire the same fence after the inner fork returns and before its protection reread.
   Store the guard in a shared `Mutex<Option<WriterLockGuard>>` captured by the wrapper and kept by the caller
   through the synchronous `run_consolidation_fork` apply. Drop after apply or refusal on every path.

**Accept** `cargo test -p hermes-daemon curator_driver` passes.
**If** No `cron.db` exists, still take its sidecar lock to fence first creation.

### 11.10c Fence CLI and TUI archives against cron writers (M) **STRONG**

**Files** Existing `crates/hermes-cli/src/main.rs` — `run_curator_run`, tests. Existing
`crates/hermes-cli/src/tui.rs` — `curator_run`, `curator_consolidation_stage`, `curator_command`, tests.

**Read first** Rust `archive_skill_dir`, `apply_automatic_transitions`, `try_acquire_writer_lock`,
`cron_referenced_skill_names`, and `run_consolidation_fork`. Python `hermes_cli/curator.py::_cmd_run`,
`_cmd_prune`, and `cron/jobs.py::_jobs_lock`.

**Tests first** Add `curator_archive_and_prune_preserve_cron_skill` in tui.rs. Make a stale skill and seed a job
with that explicit link. Manual archive reports protected; confirmed prune leaves it active. Today archive moves it.
With the store writer held, both commands refuse rather than acting on a pre-commit snapshot.

**Do**

1. In both surfaces take the cron writer lock before the final reference read for non-dry automatic transitions.
   Hold through the transition call. Keep snapshot/preflight outside the guard. Drop before remote work.
2. In TUI manual archive and confirmed prune take the writer lock before checking references and hold it through
   archive and ledger writes. Archive refusal is `Skill '{name}' is referenced by a cron job; nothing was changed.`
   Skip protected candidates in prune. Dry-run excludes currently protected candidates without taking a writer lock.
3. In `curator_consolidation_stage`, acquire the writer guard after the fork returns, reread protections and
   keep the guard through apply as in daemon `consolidation_stage`. Refuse apply on newly protected names or a read error.

**Accept** `cargo test -p hermes-cli curator` passes.
**If** The store is busy, leave skill directories untouched and report the busy lock.

### 11.11a Drain started manual cron results at the one-shot deadline (M) **STRONG**

**Files** Existing `crates/hermes-cli/src/main.rs` — `run_one_turn_budgeted`, `ManualCronClaim`,
`claim_cron_job_for_run`, `execute_manual_cron_run`, tests.

**Read first** Rust `with_run_budget`, `start_manual_cron_heartbeat`, `finish_cron_run`,
`manual_cron_keeps_a_completed_result_after_the_caller_leaves` and `abandoned_manual_cron_claim_is_settled_without_a_turn`.
Python `cron/scheduler.py::run_job` and `cron/cancellation.py::run_job_unless_cancelled`.

**Tests first** Add `budget_expiry_waits_for_manual_cron_result` to main.rs. Fake a completed manual run, take the
cron writer guard before settlement, and let a short run budget expire. The budgeted future must remain pending.
Release the guard. Expect the named budget error and one durable successful attempt. Today the budget returns first.
Repeat for cancellation while the claim worker is acquiring; any claim it creates must be settled as cancelled.

**Do**

1. Add `tokio::task_local! { static CRON_DRAIN: tokio::sync::mpsc::UnboundedSender<String>; }` and wrap the
   budgeted future in its scope only when a budget is set. The receiver drains after the timeout drops the turn
   and destroys the scope sender. Unbounded channel messages are durable-settlement errors. Log each once.
2. Capture an optional scope sender before spawning claim work. Carry it in `ManualCronClaim` and into its
   drop-spawned settlement, the snapshot-mismatch release, and the detached completed settlement. Register
   before spawning or dropping the previous owner. Keep the heartbeat during normal result settlement.
3. Wait for channel close before publishing the terminal result. Keep the exact `--run-budget` error and status.
   No new tool turn starts after timeout. On permanent settlement errors, report them and release the drain.
   Retry actual contention via `retry_cron_claim_write`, as the manual result path already does.

**Accept** `cargo test -p hermes-cli budget_expiry` and `cargo test -p hermes-cli manual_cron` pass.
**If** No budget scope exists, retain normal TUI and standalone CLI cron behavior.

### 11.11b Drain started monitor detection writes (M) **STRONG**

**Files** Existing `crates/hermes-cli/src/main.rs` — `execute_manual_cron_run`, tests. Existing
`crates/hermes-cron/src/scheduler.rs` — monitor persistence helpers, tests.

**Read first** Rust `persist_monitor_state`, `persist_monitor_state_blocking`, `verified_job_output_dir`,
`retry_cron_claim_write`, and `manual_cron_monitor_fires_once_then_suppresses`. Python
`cron/scheduler.py::_apply_monitor_gate` keeps the detection stamp before starting the turn.

**Tests first** Add `budget_expiry_waits_for_monitor_detection` in main.rs. Block the cron writer after a manual
claim and changed detection, before persisting its hash. Let the budget elapse, release the writer and expect the
durable new hash, cancelled attempt, and zero fake runner calls. Today the blocking write can end busy and the
timeout can return while its result is unresolved. Verify the second run with identical output is suppressed.

**Do**

1. Expose the helper below in scheduler.rs. Use it from the existing open-and-write path and the manual writer
   retry path. Keep the timestamp, `MONITOR_SNAPSHOT_FILENAME`, verified output directory and existing warnings.
2. In the manual Changed branch, move the pending claim and heartbeat into an owned async task before waiting
   on `retry_cron_claim_write`. Check the current job's claim token and unexpired lease under the writer before
   persisting. A lost claim must stop the write and the turn. Return the owned claim and heartbeat with the
   result to the caller. If the caller timed out, the returned guard settles cancellation and still owns a drain sender.
3. A cancelled caller never receives a prompt with the monitor block. On successful persistence and a live
   caller, append the same block and proceed normally. Preserve unchanged and failed-monitor paths.

```rust
pub fn persist_monitor_state_with_store(
    store: &CronStore, home: &Path, job_id: &str, hash: &str, output: &str, changed_ts: i64,
) -> CronResult<()>;
```

**Accept** `cargo test -p hermes-cli monitor` and `cargo test -p hermes-cron monitor` pass.
**If** The output snapshot file is unwritable after the hash commits, preserve existing warn-and-continue behavior.

### 11.12 Retain a rotated Codex grant through settings contention (S) **STRONG**

**Files** Existing `crates/hermes-config/src/write_lock.rs` — `ConfigWriteLock`. Existing
`crates/hermes-agent/src/turn_factory.rs` — `install_refreshed_codex_tokens`, tests.

**Read first** Rust `acquire_with_timeout`, `install_codex_refresh_off_thread`,
`codex_refresh_persists_rotation_after_lock_outlives_normal_patience` and `write_codex_tokens`.
Python `hermes_cli/auth_codex.py::refresh_codex_oauth_pure`, `_refresh_codex_auth_tokens`.

**Tests first** Extend the existing rotation/contention test to hold the lock for 31 seconds after the fake exchange.
Expect pending while held, then both new values persisted after release. Current code returns at 30 seconds.
Run existing disconnect, concurrent-login and malformed-store tests against the new path.

**Do**

1. Internally change the lock patience to `Option<Duration>`. Keep public bounded acquisition forwarding
   `Some(patience)`. Add `pub fn acquire_waiting_for_writer(home: &Path) -> Result<Self, ConfigError>` with
   `None`. Retry WouldBlock and Interrupted at the existing cadence. Return all other I/O and recovery failures.
2. Use this API on the existing dedicated installer thread only when the response contains a different nonempty
   refresh token. Keep bounded acquisition for no exchange and unchanged grant. Do not issue a second exchange.
3. Re-read the stored grant after lock acquisition and keep the existing login/disconnect compare-and-set and
   0600 auth-file writer. Token bytes stay out of errors and logs. A normal 30-second timeout cannot discard a grant.

**Accept** `cargo test -p hermes-agent codex_refresh` and `cargo test -p hermes-config write_lock` pass.
**If** The process is killed while waiting, an in-memory pending token cannot be recovered. The row concerns live lock
contention. Keep hard persistence errors visible and preserve the newer login on a grant mismatch.

### 11.13 Order slash cron reads after queued mutations (S)

**Files** Existing `crates/hermes-cli/src/tui.rs` — the `"cron"` slash dispatch branch, `App::run_cron_mutation`, tests.

**Read first** Rust `App::queue_cron_work`, `cron_lines`, `cron_mutate`,
`tui_cron_run_waits_for_claim_and_settlement_in_background`. Python
`hermes_cli/cli_commands_mixin.py::_handle_cron_command`, `cron/jobs.py::list_jobs`.

**Tests first** Add `slash_cron_list_observes_queued_pause` in tui.rs. Hold a fixture writer until dispatch has
queued `/cron pause <id>` and `/cron list`. Release it and drain existing join events. The rendered list shows paused.
Today the list reads and renders immediately while the old scheduled row is committed.

**Do**

1. Use the same FIFO blocking-work path for `"" | "list" | "ls" | "overview"`, cloning the profile home into the closure.
   Rename `run_cron_mutation` and its callers to `run_cron_notice_work`. Keep its synchronous fallback for an app
   without a worker set. Reuse `CronWorkEvent::Notice`.
2. Preserve formatting, aliases, read-only CronReader and no-DB creation on a lookup. Claim settlement still bypasses
   the queue. A list waits for earlier work to release the queue, even when that operation failed.

**Accept** `cargo test -p hermes-cli slash_cron_list` and `cargo test -p hermes-cli tui_cron` pass.
**If** Join events arrive in a different display order, assert the list state and mutation status independently.

### 11.14 Isolate Git-dependent tests from enclosing repositories (S)

**Files** Existing `crates/hermes-cli/src/main.rs` — `worktree_creates_isolated_tree_in_temp_git_repo`.
Existing `crates/hermes-cli/tests/cli.rs` — Git ceiling regression.

**Read first** Rust `create_chat_worktree_in`, `setup_chat_worktree`, `git_capture`, and TUI
`diff_and_worktree_run_against_temp_repo`. Python `hermes_cli/worktree_ops.py::_ensure_worktrees_gitignored`
only writes the resolved checkout.

**Tests first** Add `worktree_outside_fixture_repo_refuses_without_changing_outer_gitignore` to cli.rs. Initialize a
fixture outer repo with a sentinel gitignore and make `scratch/plain` beneath it. Launch the CLI with cwd `plain`
and `GIT_CEILING_DIRECTORIES` set to the absolute `scratch` path on that child. Expect the Git-context refusal,
identical sentinel, and no .worktrees. Without the ceiling Git discovers the parent and writes its ignore file.
The existing unit negative test fails under a nested TMPDIR by touching the enclosing checkout.

**Do**

1. Move the old unit test's outside-repo case to the integration test. Keep its positive fixture initialized with
   `git init -q`. Assert `rev-parse --show-toplevel` canonicalizes to that fixture before any worktree creation.
2. Set `HERMES_HOME` to a separate fixture path in the child. Remove inherited Git directory/work-tree override
   variables from that command. Apply the ceiling only to the child. Leave the actual CLI's Git discovery unchanged.

**Accept** `cargo test -p hermes-cli worktree` passes with normal TMPDIR and a TMPDIR inside a disposable Git checkout.
The disposable outer .gitignore is byte-identical in both runs.
**If** Git is missing, the existing fixture already requires Git. Report it as a tool prerequisite.

### 11.15 Close the platform validation row with native evidence (S)

**Files** Existing `BACKLOG.md` — the Windows writer lock, upload, hard-link and macOS validation row only.

**Read first** Rust hermes-config `lock_exclusive_nb` and `held_writer_lock_refuses_second_acquire_and_release_frees_it`
in write_lock.rs. Rust daemon `windows_upload_pins_parent_names_until_publication` and
`json_and_multipart_upload_publish_new_files_and_conflict_without_overwrite` in dashboard_api_files.rs.
Rust CLI `new_kanban_moves_stale_sidecars_before_link_and_leaves_them_aside_on_race` in main.rs. Python
`hermes_cli/backup.py::_import_members_exclusive` is archive behavior; native Rust implementation provides this evidence.

**Tests first** Run the existing behavior tests below on native Windows and native macOS. There is no red code test
for a missing receipt. The source has a Windows-only upload test and a Windows std writer-lock branch.
Build records alone cannot establish native runtime behavior.

**Do**

1. On Windows after the separate Windows build fix, run each command below on a local NTFS volume.
   Repeat every command except the Windows-only test on macOS on APFS. Record OS version, commit and results.
2. If a command fails, return its output and keep the row open. If a platform is unavailable, record which platform
   remains due. Remove this row when both platforms pass. The Windows build fix and CI setup are separate lanes.

**Accept** Each listed command runs its matching test and reports zero failures on the required OS.

```sh
cargo test -p hermes-config held_writer_lock_refuses_second_acquire_and_release_frees_it
cargo test -p hermes-daemon windows_upload_pins_parent_names_until_publication
cargo test -p hermes-daemon json_and_multipart_upload_publish_new_files_and_conflict_without_overwrite
cargo test -p hermes-cli publish_replaces_kanban_with_unowned_live_wal_and_shm
cargo test -p hermes-cli restore_kanban_lifecycle_contention_leaves_board_and_sidecars
```

**If** Initial-board fixtures need additional race coverage, also run
`cargo test -p hermes-cli new_kanban_moves_stale_sidecars_before_link_and_leaves_them_aside_on_race` on both OSes.
Run the last command on both OSes. A fixture suite must include a successful first-board publication.

### 11.16 Close the transitive chrono row when upstream releases permit it (S)

**Files** Existing `BACKLOG.md` — advisory row only. Evidence-only unless every active edge has been removed
by a separately reviewed upstream update. This lane names no unverified replacement versions.

**Read first** Rust manifests `crates/hermes-platforms/Cargo.toml` (`irc` 1.1.0),
`crates/hermes-providers/Cargo.toml` (`oauth2-pkce` enables `oauth2` 5.0.0), and
`crates/hermes-extensions/Cargo.toml` (`rmcp` 3.13.0). In Cargo.lock the chrono package is 0.4.45 and
the packages `croner` 5.0.1 and `schemars` 1.2.3 also list it. Python has no corresponding Rust dependency.

**Tests first** Run `cargo tree --locked -e normal,build,dev -i chrono --workspace --all-features --target all`.
At the plan base the lockfile contains chrono. Confirm which extra lockfile edges are active in the resolved graph.
The desired final audit confirms the advisory is gone without an ignore entry.

**Do**

1. Record active inverse paths in the row. The backlog explicitly requests waiting for or helping upstream releases.
   Keep the advisory open until an upstream release for every active edge supports removing it.
2. Verify published dependency metadata, preserve gateway IRC, OAuth and MCP behavior and current workspace features,
   and have the coordinator specify reviewed version bumps in a successor dependency task. Recheck the closure
   commands once those versions land. Remove this row only with clean graph and audit evidence.

**Accept** The tree reports no package matching chrono and `cargo audit --no-fetch` against a refreshed advisory
database reports zero occurrences of `RUSTSEC-2026-0543`. The plan author verified the lockfile only.
**If** Any compatible removal is unavailable, retain the original advisory and measured inverse edges. Never mask it.

### 11.17 Identify gateway processes under an alternate executable name (M) **STRONG**

**Files** Existing `crates/hermes-daemon/src/pid_lock.rs` — `ProcIdentity::is_service`, `live_record_wins`, tests.
Existing `crates/hermes-cli/tests/cli.rs` — alternate-name lifecycle regression.

**Read first** Rust `argv_is_service`, `proc_exe`, `settled_service_identity`, `gateway_ready_poll_once`,
`signal_verified`, and CLI `start_gateway_detached`. Python `hermes_cli/gateway.py::get_gateway_runtime_snapshot`
uses the gateway runtime/status rather than a fixed Rust executable basename.

**Tests first** In cli.rs add Linux `renamed_gateway_start_status_stop`, copying the built binary into a tempdir as
`alternate-hermes`. Use a temp home and `PORT_GATEWAY=0`, `PORT_DASHBOARD=0`. Run start/status/stop through the copy.
Expect start success, same verified PID in status, successful stop and no live process. Today start reports failure
and leaves the child. Arrange an owned emergency teardown with the exact started identity on test assertion failure.
In pid_lock.rs test an unrelated executable with gateway argv and an exact executable match with argv[1]=chat.

**Do**

1. In `ProcIdentity::is_service`, keep the legacy `argv_is_service` check. Also accept an alternate name when
   argv[1] is exactly one of the expected service tokens and kernel `proc_exe` equals canonical
   `std::env::current_exe()`. This is the binary the CLI/dashboard start sites already spawn. No acceptance
   based on argv alone for the new case. Keep the start-time check and revalidation before signals.
2. For `live_record_wins` apply the same pure service predicate with kernel exe evidence when argv is available.
   Keep its previous liveness, own-PID and unavailable-procfs rules. No pid record schema change.
3. Run existing CLI lifecycle, dashboard lifecycle and concurrent-start tests. Readiness and stop share
   `settled_service_identity`. Verify the renamed loser never signals the winning PID.

**Accept** `cargo test -p hermes-cli gateway` and `cargo test -p hermes-daemon pid_lock` pass.
**If** Kernel executable identity is unavailable, preserve existing legacy behavior. A different renamed
binary at another path remains outside the new identity proof.

### 11.18 Surface invalid port registry input (S)

**Files** Existing `crates/hermes-daemon/src/config.rs` — `troll_env_output`, `troll_env_map`, tests.

**Read first** Rust `env_or_troll`, `BindConfig::from_env`, `parse_troll_env_text`. Troll source at
`~/projects/troll/crates/troll/src/commands/app.rs::build_env` calls registry load before app lookup.
`src/error.rs::CliError::kind_and_code` maps `InvalidRegistry` and `RegistryParse` to exit 1, separately from
`AppNotFound`. Python has no troll fallback.

**Tests first** Add `failed_troll_registry_lookup_explains_ephemeral_fallback` in config.rs. Pass synthetic failure
status and JSON error kind `RegistryParse` to the new pure diagnostic helper. Expect
`warning: troll port lookup for hermes-agent-rs failed (RegistryParse); unset ports use ephemeral loopback binds`.
Today nonzero returns None silently. Also test no warning for a missing executable or `AppNotFound`.

**Do**

1. Keep the current plain `troll env hermes-agent-rs` success path and PATH/install discovery. On unsuccessful
   execution of a discovered tool, retry once with `--json env hermes-agent-rs` using that same executable.
   Read `error.kind` in stdout JSON. If unavailable on an older binary, use its exit status.
2. Warn once inside the `OnceLock` initializer. Allow-list `RegistryParse`, `InvalidRegistry`, `RegistryIo`,
   `InvalidConfig`, `NewerSchema`, and `AppNotFound`. Keep unregistered app and missing tool as normal optional
   fallback. On any other failure report `exit status {code}` or `terminated by signal`. Print no raw stderr.
3. Preserve explicit environment precedence and loopback-only binding. For a successful second lookup use its
   validated `variables: Vec<(String, u16)>` instead of printing a failure. Leave other bind parsing unchanged.

**Accept** `cargo test -p hermes-daemon config::tests` passes.
**If** All port lookups are explicit, keep short-circuiting troll. The warning describes only unset ports.

### 11.19 Report the release version in health output (S)

**Files** Existing `crates/hermes-daemon/src/http.rs` — `health_body` and endpoint tests. Existing
`crates/hermes-daemon/src/state.rs` — status payload construction and field description.

**Read first** Rust `gateway_health`, `dashboard_health`, `gateway_health_detailed`, `RuntimeState::status_payload`,
`hermes_update::selfupdate::workspace_version`. Python `gateway/platforms/api_server.py::_handle_health`.

**Tests first** Update `gateway_health_endpoints_and_status_noise` and `dashboard_health_and_status_endpoints`
in http.rs. Expect root VERSION (trimmed) in each health body and detailed/status version field. Today they read 0.1.0.
Retain status/platform and route assertions.

**Do**

1. Use `hermes_update::selfupdate::workspace_version()` in `health_body` and `RuntimeState::status_payload`.
   This existing dependency reads the root VERSION at compile time, with no subprocess or per-request file read.
2. Keep `GET /health` JSON `{"status":"ok","platform":"hermes-agent","version":"<VERSION>"}`. Dashboard liveness
   still uses `hermes-dashboard`. Update field comments to say release version. Keep all auth and route bindings.

**Accept** `cargo test -p hermes-daemon health` passes.
**If** The crate Cargo.toml version differs from root VERSION, use root VERSION for every asserted payload.

### 11.20a Reject incomplete conversation summaries (M)

**Files** Existing `crates/hermes-cli/src/main.rs` — `maybe_proactive_compress` and tests. Existing
`crates/hermes-cli/src/tui.rs` — `run_compress_task` and tests.

**Read first** Rust `NormalizedResponse::has_complete_text_finish`, `compress_middle`,
`proactive_compression_fires_persists_and_cools_down_on_failure`. Python
`agent/context_compressor.py::_call_summary_llm` checks `finish_reason == "length"` before accepting text.

**Tests first** In main.rs add `proactive_compression_rejects_partial_summary`. Use the same eligible message
window and fake `text="half a summary"` with `finish_reason="length"`. Expect identical rows, `compression_failed`,
and armed cooldown. Today it replaces the center. In tui.rs add `manual_compression_rejects_partial_summary`,
injecting a fake transport at the summary call. Expect
`Compression failed: model returned an incomplete summary; history unchanged.` and unchanged history.
Use `incomplete` for that case. A complete `stop` summary still replaces the center.

**Do**

1. In both paths check `has_complete_text_finish()` before using text. Preserve compatible complete bodies with
   absent finish reason and no tool calls.
2. For proactive failure, arm the existing cooldown and emit `compression_failed` with
   `warning: proactive compression skipped: model returned an incomplete summary`.
3. For manual failure send the specified message over the status sender before `compress_middle`.
   Keep empty-text handling distinct. Rust keeps history intact because both entry points already handle
   summary failure without the Python compressor's static fallback.

**Accept** `cargo test -p hermes-cli compression` passes.
**If** A path uses deterministic `ContextCompressor::compress` without transport, leave it alone.

### 11.20b Reject incomplete video analysis (S)

**Files** Existing `crates/hermes-tools/src/video_analyze.rs` — `video_analyze_payload`, tests.

**Read first** Rust `failure`, `classified_failure`, `local_file_success_sends_video_url_data_url`,
and `NormalizedResponse::has_complete_text_finish`. Python
`tools/vision_tools.py::_call_vision_llm` and `_run_analysis` define the empty retry and failure envelope.

**Tests first** Add `video_analysis_refuses_incomplete_nonempty_text` in video_analyze.rs. Use the local MP4 fixture
and fake response `text="partial image description"` with `finish_reason="length"` or `"incomplete"`.
Expect `success:false`, `error:"Error analyzing video: Provider returned an incomplete video analysis"`, no partial
description, and one provider request. Today it returns success on the same bytes.

**Do**

1. Check `response.has_complete_text_finish()` before trimming text. On false return
   `failure("Provider returned an incomplete video analysis")`.
2. Keep the single retry for finished responses with empty text and the existing transport error classifier.
   Require a finished response where Python currently accepts partial video text.

**Accept** `cargo test -p hermes-tools video_analyze` passes.
**If** A compatible endpoint omits its finish reason on a complete response, the existing predicate accepts it.

### 11.21 Prevent duplicate displayed text on output-cap retry (M) **STRONG**

**Files** Existing `crates/hermes-agent/src/agent.rs` — `run_turn`, `call_model`, `call_model_inner`,
`ObserverAdapter`, `ModelOutcome`. Existing `crates/hermes-agent/tests/conversation.rs` — observer tests.

**Read first** Rust `forward_event`, `emit_response`, `replay_events`, `accumulate_model_response`,
`provider_streams_do_not_dispatch_unfinished_tool_rounds`. Python
`agent/turn_truncation.py::_retry_truncated_tool_call` reissues without appending the incomplete round.

**Tests first** Add `truncated_tool_retry_dedupes_visible_prefix` in conversation.rs. Stream `"Préface "`
and a truncated call with Finish length. Retry streams `["Pré","face plus"]` and the confirmed call.
The tool result precedes final reply `"Done"`. Expect observed text `"Préface plusDone"` and one dispatch.
Today the text is `"Préface Préface plusDone"`. Cover two retries, divergence, and a complete-body retry.

**Do**

1. Thread a per-attempt visible prefix from `run_turn` through `call_model`. Start empty. On the unconfirmed-tool
   retry only, extend it by fresh text actually sent in this attempt. Reset it when leaving that retry chain.
   Keep request messages, caps, stored assistant text and execution unchanged.
2. In a lock local to `ObserverAdapter`, keep a byte cursor on the prior prefix and a fresh emitted string.
   For each delta compare Unicode scalars. Skip only exact common leading scalars and emit new text at the first
   mismatch. Stop suppressing at mismatch or prefix exhaustion. Still track raw text for transport error
   classification. Preserve start, args and result events.
3. Route burst/replay text through the filter on the partial transport and complete seams. Put fresh emitted
   text in `ModelOutcome::Ok` so the retry branch can extend the prefix. Keep the initial stream live and the
   normal text continuation overlap algorithm unchanged.
4. Keep the existing bounded `max_length_continuations` behavior and
   `truncated tool call: refusing to execute incomplete tool arguments` terminal failure.

**Accept** `cargo test -p hermes-agent --test conversation truncated_tool` passes.
**If** Retry uses different wording, keep new text after the common prefix. Never suppress matching words later in a round.

### 11.22 Preserve Responses reasoning and call item order (M)

**Files** Existing `crates/hermes-llm/src/codex.rs` — `publish_metadata`, `parse_response`, `stream_observed`.
Existing `crates/hermes-agent/src/agent.rs` — `ObserverAdapter::outcome`, `ModelResponse`, `tool_calls_value`.
Existing `crates/hermes-agent/tests/conversation.rs` — provider replay tests.

**Read first** Rust `replay_position`, `convert_messages`, `response_tool_call`, `CodexCallSlot`,
`encrypted_responses_reasoning_replays_only_on_its_issuing_route`, `normalize_tool_calls` in tool_history.rs.
Python `agent/codex_responses_adapter.py::_replay_reasoning_items`, `_replay_tool_call_items` and
response output enumeration preserve order using `_codex_output_index`.

**Tests first** In conversation.rs add `responses_replay_preserves_interleaved_reasoning_and_calls`. Fixture output is
reasoning A, echo call A, reasoning B, echo call B, all with explicit IDs. Assert the next request and request
after reopening the fixture store have those assistant items in order, then matched outputs. Run for complete
and stream. Today both reasoning items sort before call A. Verify encrypted payloads still stay on the issuing
endpoint/model and private position markers stay off the wire.

**Do**

1. Add the metadata entries below to the existing observer side channel. In complete responses join
   `response.tool_calls` to function/custom output positions in original order. In streams use each completed
   slot's `event_id` and validated `output_index`. Omit missing or negative positions.
2. Collect positions by call ID in `ModelResponse` when the observer reads them. Pass the positions into
   `assistant_tool_calls_record`. Add `_codex_output_index` to matching stored tool call objects. Keep
   `ToolCallReq`, normalized events, database schema, and execution order unchanged.
3. `convert_messages` already sorts before emitting wire items. Keep issuer/model filtering and legacy fallbacks.
   Ensure the Chat Completions and Anthropic encoders still omit private position fields.

```json
{"type":"codex.tool_call_position","call_id":"call_a","_codex_output_index":1}
```

**Accept** `cargo test -p hermes-llm codex` and `cargo test -p hermes-agent --test conversation responses` pass.
**If** An existing history row has only reasoning indices, keep its current fallbacks. Match new positions by the
IDs visible to normalized dispatch, even when wire IDs needed canonicalization.

### 11.23 Request Chat Completions stream usage (M)

**Files** Existing `crates/hermes-llm/src/client.rs` — `OpenAiChatTransport`, `build_body`, `stream_observed`.
Existing `crates/hermes-llm/tests/openai_chat.rs` — SSE fixtures.

**Read first** Rust `SseAccumulator::usage`, choiceless frame handling in sse.rs,
`OpenAiChatTransport::with_client`, `error_body`, and `stream_events_over_http`. Python
`agent/request_compat.py::stream_usage_policy`, `apply_stream_policy` and
`agent/chat_completion_helpers.py::_rejects_stream_options`.

**Tests first** Extend `stream_events_over_http` to assert `{"stream_options":{"include_usage":true}}`.
Include a usage-only frame after the finish choice and before [DONE]. Assert usage appears once on the observer.
Today the request lacks the option. Add `stream_retries_once_without_usage_option`. Fake a 422 naming
`stream_options` as an extra field and return a valid stream on retry. Assert the second request omits only the
option, the subsequent request on that model omits it, and a 401 causes no retry. Complete requests omit the option.

**Do**

1. Add the option on streamed Chat Completions. Match Python's exclusion for native Gemini endpoints
   (`generativelanguage.googleapis.com` and Vertex express native, excluding the `/openai` compatibility path).
2. Add a per-transport `Mutex<HashSet<String>>` of wire models proven to reject the option. Both constructors
   start empty. For HTTP 400/422 only, retry once without the field if the sanitized detail contains
   `stream_options` and one of `extra`, `not supported`, `unrecognized`, `unexpected`, `unknown`.
   Record the model verdict and drop the mutex before sending. Never retry after emitting stream events.
3. Keep reading the final usage-only frame and [DONE] after a finish reason. Reuse accumulation and
   `on_response_metadata`. Leave usage absent for relays that omit it.

**Accept** `cargo test -p hermes-llm --test openai_chat` passes.
**If** A relay rejects the field for an unrelated reason, return its normal sanitized provider error.

### 11.24 Record verified backlog closures (S)

**Files** Existing `BACKLOG.md` — rows explicitly covered by completed implementation tasks here.

**Read first** The 0.19.36 and 0.19.37 review rows, accepted implementation receipts and their tested symbols.
Python references are recorded in each implementation task.

**Tests first** Compare the original rows to accepted fixes and their failing/passing evidence. The initial
backlog still lists them as open. Platform and chrono rows have separate closure criteria.

**Do**

1. Remove rows with complete evidence, including the source-verified post-commit cleanup row. Retain platform
   and chrono unless their gates passed. Preserve other open or planned rows verbatim.
2. Check `git diff -- BACKLOG.md`. Each removed row maps to a plan task and test receipt.

**Accept** The final check below passes. The diff preserves the excluded rows and any pending external rows.
**If** A receipt is missing, keep that row and name its missing test or external prerequisite.

**Out of scope** The two model picker rows, full-screen resume display, gateway install, Windows compilation, CI and
the planned simultaneous-chat store work. The platform row in this plan covers native runtime evidence. No general
profile cloning expansion, new credentials system or whole-archive crash recovery.

**Order and parallel work** After 11.01, 11.02, 11.04 and 11.05 can run together if their file sets are disjoint.
Run 11.03 after 11.02. The import sequence is 11.06 and 11.07a, then 11.07b, then 11.07c. Run 11.10b and
11.10c after their table prerequisites. Run 11.11b after 11.11a and 11.22 after 11.21. Independent tasks with
disjoint files can run alongside these sequences. Reserve the actual files in each task, including test files.
The coordinator starts the next ready task after accepting the prior task's receipt. Return completed file paths,
checks, and blockers in the lane's final message if a shared task board is unavailable. 11.24 closes accepted
implementation rows while 11.15 and 11.16 can wait for their independent external evidence.

**Final check** From the repository root after all implementation tasks pass, run this integration smoke script.
Each invocation must select at least one test. The script covers paired saves and recovery, interrupted publishing,
cron shutdown, renamed gateway lifecycle and provider wire handling without live secrets.

```bash
set -euo pipefail
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
check() {
    local result
    result=$(cargo test --offline "$@" 2>&1) || { printf '%s\n' "$result"; return 1; }
    printf '%s\n' "$result"
    rg -q 'test result: ok\. [1-9][0-9]* passed' <<<"$result"
}
check -p hermes-config committed_aux_publish
check -p hermes-daemon dashboard_api_messaging
check -p hermes-daemon mcp_create_bearer
check -p hermes-daemon profile_clone
check -p hermes-cli forced_import
check -p hermes-cli force_import_pairs
check -p hermes-cli restore_kanban_lifecycle
check -p hermes-cli curator
check -p hermes-daemon curator_driver
check -p hermes-cli budget_expiry
check -p hermes-agent codex_refresh
check -p hermes-cli slash_cron_list
check -p hermes-cli worktree
check -p hermes-cli --test cli renamed_gateway_start_status_stop
check -p hermes-daemon config::tests
check -p hermes-daemon health
check -p hermes-cli compression
check -p hermes-tools video_analyze
check -p hermes-agent --test conversation truncated_tool
check -p hermes-agent --test conversation responses
check -p hermes-llm --test openai_chat
printf '%s\n' 'Known-defect integration smoke passed.'
```

Expect matching old bytes after failed restore, matching new pairs after success, one durable settled cron attempt,
correct release version, no duplicate visible prefix, ordered replay and the usage frame counted once. Run the renamed
gateway smoke on Linux with procfs. Native platform commands are in 11.15. Live Bot API/linked-device onboarding,
remote bearer-auth MCP, actual Codex token rotation and relay billing verification require test accounts.
The scripted fixture checks need none. The chrono gate needs upstream releases and a fresh advisory database.
