//! Honest 501 stubs for dashboard route groups this build does not
//! serve yet (wave-10 W2).
//!
//! Every handler here mirrors the `not_implemented` shape in
//! `dashboard_api_files.rs` exactly: HTTP 501 with
//! `{ "detail": "<group> is not available in this build", "error":
//! "not_implemented" }`. Handlers take no state and perform no I/O,
//! so a stubbed call can never mutate a profile store, create a
//! file, or claim work happened. The exception is the three
//! sessions subroutes whose static paths collide with real
//! session ids (`search`/`import`/`prune`): those probe the
//! store read-only and defer GET/DELETE to the real handlers
//! when such a session exists, so a real session is never
//! shadowed by its namesake stub. Whole groups register a prefix
//! (`/api/<group>` plus `/api/<group>/{*path}`) so a future real
//! handler slots in by replacing the stub registration; subroutes
//! under groups that already have real handlers register their
//! exact upstream paths only, never shadowing a real sibling.
//!
//! Upstream shapes (Python `hermes_cli/web_routers/`): `audio.py`,
//! `cloud.py`, `desktop_plugins.py`, `display.py` (websocket),
//! `webapp.py` (`/api/host-terminal` websocket, `/api/webapp/*`),
//! `webapp_access.py`, `status.py` (`/api/learning/*`, `/api/ssh/*`,
//! `/api/host/identity`), `linear.py`, `ui_preferences.py`,
//! `chat_ws.py` (`/api/console` websocket), `sessions.py`
//! (search/export/prune/timeline/import), `profiles.py` subroutes,
//! `local_models.py` lifecycle, `ops.py`/`transfer.py`
//! (backup chunk/download, import, transfer), `cron.py`
//! (runs/cancel/fire/blueprints), `messaging.py` catalog install,
//! `messaging_relay.py`, and `gateway_connections_reach.py`
//! (oauth/ssh). Wave B6-1 adds named refusals for
//! `backend_migration.py` (apply/restore/status), `config_env.py`
//! egress status, `memory_providers.py`, the nous handoff in
//! `oauth.py`, credentials-pool delete and hooks writes in
//! `ops.py`, the profiles sessions views, the `sessions.py`
//! management subroutes, skills writes and hub routes in
//! `skills.py`, health idle/retirement and ops
//! dump/debug-share/config-migrate in `status.py`, and chat
//! file-upload in `uploads.py`. Page routes (`/webapp/*`) are deliberately not
//! registered here: the SPA fallback in `http.rs` keeps serving
//! them.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use axum::extract::{Path as AxPath, State};
use axum::http::{Method, Uri};

use crate::dashboard_api::DashboardState;

fn not_implemented(detail: &'static str) -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({ "detail": detail, "error": "not_implemented" })),
    )
        .into_response()
}

// ---- whole route groups -------------------------------------------------------

const AUDIO_UNAVAILABLE: &str = "audio is not available in this build";
/// `/api/audio/*` — upstream `web_routers/audio.py` (transcribe,
/// speak, voice-live, TTS/STT leases, streaming sockets).
pub async fn audio_unavailable() -> Response {
    not_implemented(AUDIO_UNAVAILABLE)
}

const CLOUD_UNAVAILABLE: &str = "cloud is not available in this build";
/// `/api/cloud/*` — upstream `web_routers/cloud.py`.
pub async fn cloud_unavailable() -> Response {
    not_implemented(CLOUD_UNAVAILABLE)
}

const DESKTOP_PLUGINS_UNAVAILABLE: &str = "desktop-plugins is not available in this build";
/// `/api/desktop-plugins/*` — upstream `web_routers/desktop_plugins.py`.
pub async fn desktop_plugins_unavailable() -> Response {
    not_implemented(DESKTOP_PLUGINS_UNAVAILABLE)
}

const DISPLAY_UNAVAILABLE: &str = "display is not available in this build";
/// `/api/display/*` — upstream `web_routers/display.py` websocket.
pub async fn display_unavailable() -> Response {
    not_implemented(DISPLAY_UNAVAILABLE)
}

const HOST_TERMINAL_UNAVAILABLE: &str = "host-terminal is not available in this build";
/// `/api/host-terminal` — upstream `web_routers/webapp.py` websocket.
pub async fn host_terminal_unavailable() -> Response {
    not_implemented(HOST_TERMINAL_UNAVAILABLE)
}

const CONSOLE_UNAVAILABLE: &str = "console is not available in this build";
/// `/api/console` — upstream `web_routers/chat_ws.py` websocket.
pub async fn console_unavailable() -> Response {
    not_implemented(CONSOLE_UNAVAILABLE)
}

const HOST_UNAVAILABLE: &str = "host is not available in this build";
/// `/api/host/*` — upstream `web_routers/status.py` `/api/host/identity`.
pub async fn host_unavailable() -> Response {
    not_implemented(HOST_UNAVAILABLE)
}

const LEARNING_UNAVAILABLE: &str = "learning is not available in this build";
/// `/api/learning/*` — upstream `web_routers/status.py`.
pub async fn learning_unavailable() -> Response {
    not_implemented(LEARNING_UNAVAILABLE)
}

const LINEAR_UNAVAILABLE: &str = "linear is not available in this build";
/// `/api/linear/*` — upstream `web_routers/linear.py`.
pub async fn linear_unavailable() -> Response {
    not_implemented(LINEAR_UNAVAILABLE)
}

const SSH_UNAVAILABLE: &str = "ssh is not available in this build";
/// `/api/ssh/*` — upstream `web_routers/status.py` `/api/ssh/ownership`.
pub async fn ssh_unavailable() -> Response {
    not_implemented(SSH_UNAVAILABLE)
}

const UI_PREFERENCES_UNAVAILABLE: &str = "ui-preferences is not available in this build";
/// `/api/ui-preferences` — upstream `web_routers/ui_preferences.py`.
pub async fn ui_preferences_unavailable() -> Response {
    not_implemented(UI_PREFERENCES_UNAVAILABLE)
}

const WEBAPP_UNAVAILABLE: &str = "webapp is not available in this build";
/// `/api/webapp/*` — upstream `web_routers/webapp.py` ticket routes.
/// Page routes under `/webapp/*` are not API routes and stay with
/// the SPA fallback.
pub async fn webapp_unavailable() -> Response {
    not_implemented(WEBAPP_UNAVAILABLE)
}

const WEBAPP_ACCESS_UNAVAILABLE: &str = "webapp-access is not available in this build";
/// `/api/webapp-access/*` — upstream `web_routers/webapp_access.py`.
pub async fn webapp_access_unavailable() -> Response {
    not_implemented(WEBAPP_ACCESS_UNAVAILABLE)
}

// ---- sessions subroutes ---------------------------------------------------------
//
// Upstream `web_routers/sessions.py` search needs an ID-match lane,
// FTS5 content hits, a title lane, and compression-lineage dedup;
// `hermes-store` exposes the FTS content lane only
// (`ReadOnlyStore::search_messages`), so none of the five is
// trivially real yet and all five stay honest 501s.

const SESSION_SEARCH_UNAVAILABLE: &str = "session search is not available in this build";
/// `GET /api/sessions/search` — upstream `sessions.py` search router.
///
/// The static stub path collides with a real session id named
/// `search` (the `/api/sessions/{id}` routes win nowhere against
/// a static segment), so GET/DELETE defer to the real
/// detail/delete handler whenever a session with that id
/// exists; every other method (and a definite absence) keeps
/// the honest 501.
pub async fn session_search_unavailable(
    State(state): State<DashboardState>,
    method: Method,
    uri: Uri,
) -> Response {
    session_stub_or_real(state, method, uri, "search", SESSION_SEARCH_UNAVAILABLE).await
}

const SESSION_EXPORT_UNAVAILABLE: &str = "session export is not available in this build";
/// `GET /api/sessions/{id}/export` — upstream `sessions.py`.
pub async fn session_export_unavailable() -> Response {
    not_implemented(SESSION_EXPORT_UNAVAILABLE)
}

const SESSION_PRUNE_UNAVAILABLE: &str = "session prune is not available in this build";
/// `POST /api/sessions/prune` — upstream `sessions.py`.
///
/// POST keeps the honest 501 always; GET/DELETE defer to the
/// real `/api/sessions/{id}` handlers when a session named
/// `prune` exists (see [`session_search_unavailable`]).
pub async fn session_prune_unavailable(
    State(state): State<DashboardState>,
    method: Method,
    uri: Uri,
) -> Response {
    session_stub_or_real(state, method, uri, "prune", SESSION_PRUNE_UNAVAILABLE).await
}

const SESSION_TIMELINE_UNAVAILABLE: &str = "session timeline is not available in this build";
/// `GET /api/sessions/{id}/timeline` — upstream `sessions.py`.
pub async fn session_timeline_unavailable() -> Response {
    not_implemented(SESSION_TIMELINE_UNAVAILABLE)
}

const SESSION_IMPORT_UNAVAILABLE: &str = "session import is not available in this build";
/// `POST /api/sessions/import` — upstream `sessions.py`.
///
/// POST keeps the honest 501 always; GET/DELETE defer to the
/// real `/api/sessions/{id}` handlers when a session named
/// `import` exists (see [`session_search_unavailable`]).
pub async fn session_import_unavailable(
    State(state): State<DashboardState>,
    method: Method,
    uri: Uri,
) -> Response {
    session_stub_or_real(state, method, uri, "import", SESSION_IMPORT_UNAVAILABLE).await
}

/// Shared deferral for the three stub paths that collide with
/// real session ids: GET/DELETE serve the real detail/delete
/// flow when the session exists, everything else is the 501.
async fn session_stub_or_real(
    state: DashboardState,
    method: Method,
    uri: Uri,
    id: &str,
    detail: &'static str,
) -> Response {
    if matches!(method, Method::GET | Method::DELETE) {
        let query = crate::dashboard_api::parse_query(uri.query().unwrap_or(""));
        match crate::dashboard_api::session_stub_probe(&state, id, query.profile.as_deref()) {
            crate::dashboard_api::SessionStubProbe::Found => {
                let path = AxPath(id.to_owned());
                return if method == Method::GET {
                    crate::dashboard_api::get_session(State(state), uri, path).await
                } else {
                    crate::dashboard_api::delete_session(State(state), uri, path).await
                };
            }
            crate::dashboard_api::SessionStubProbe::Absent => {}
            // Probe failure (e.g. corrupt store): propagate the
            // ordinary session handler's error shape — never a
            // misleading 501 for a store that could not be read.
            crate::dashboard_api::SessionStubProbe::Error(response) => return response,
        }
    }
    not_implemented(detail)
}

// ---- profiles subroutes -----------------------------------------------------------

const PROFILES_UNAVAILABLE: &str = "profiles is not available in this build";
/// `/api/profiles/{name}...` and `/api/profiles/import` — upstream
/// `web_routers/profiles.py` subroutes beyond list/create/active,
/// which stay real in `dashboard_api.rs`.
pub async fn profiles_unavailable() -> Response {
    not_implemented(PROFILES_UNAVAILABLE)
}

// ---- local-models lifecycle ---------------------------------------------------------

const LOCAL_MODELS_UNAVAILABLE: &str = "local-models is not available in this build";
/// `/api/local-models/{*path}` — upstream `web_routers/local_models.py`
/// lifecycle (download, server, activate, jobs, search, sideload).
/// The real `GET /api/local-models` list stays in
/// `dashboard_api_models.rs`.
pub async fn local_models_unavailable() -> Response {
    not_implemented(LOCAL_MODELS_UNAVAILABLE)
}

// ---- ops backup / import / transfer ---------------------------------------------------

const OPS_BACKUP_CHUNK_UNAVAILABLE: &str = "ops backup chunk is not available in this build";
/// `GET /api/ops/backup/chunk` — upstream `web_routers/transfer.py`.
pub async fn ops_backup_chunk_unavailable() -> Response {
    not_implemented(OPS_BACKUP_CHUNK_UNAVAILABLE)
}

const OPS_BACKUP_DOWNLOAD_UNAVAILABLE: &str = "ops backup download is not available in this build";
/// `GET /api/ops/backup/download` — upstream `web_routers/ops.py`.
pub async fn ops_backup_download_unavailable() -> Response {
    not_implemented(OPS_BACKUP_DOWNLOAD_UNAVAILABLE)
}

const OPS_IMPORT_UNAVAILABLE: &str = "ops import is not available in this build";
/// `/api/ops/import` and `/api/ops/import-upload` — upstream
/// `web_routers/ops.py`.
pub async fn ops_import_unavailable() -> Response {
    not_implemented(OPS_IMPORT_UNAVAILABLE)
}

const OPS_TRANSFER_UNAVAILABLE: &str = "ops transfer is not available in this build";
/// `/api/ops/transfer/chunk` and `/api/ops/transfer/restore` —
/// upstream `web_routers/transfer.py`.
pub async fn ops_transfer_unavailable() -> Response {
    not_implemented(OPS_TRANSFER_UNAVAILABLE)
}

// ---- cron subroutes -------------------------------------------------------------------

const CRON_RUNS_UNAVAILABLE: &str = "cron job runs is not available in this build";
/// `GET /api/cron/jobs/{id}/runs` — upstream `web_routers/cron.py`.
pub async fn cron_runs_unavailable() -> Response {
    not_implemented(CRON_RUNS_UNAVAILABLE)
}

const CRON_CANCEL_UNAVAILABLE: &str = "cron cancel is not available in this build";
/// `POST /api/cron/jobs/{id}/cancel` — upstream `web_routers/cron.py`.
pub async fn cron_cancel_unavailable() -> Response {
    not_implemented(CRON_CANCEL_UNAVAILABLE)
}

const CRON_FIRE_UNAVAILABLE: &str = "cron fire is not available in this build";
/// `POST /api/cron/fire` — upstream `web_routers/cron.py`.
pub async fn cron_fire_unavailable() -> Response {
    not_implemented(CRON_FIRE_UNAVAILABLE)
}

const CRON_BLUEPRINTS_UNAVAILABLE: &str = "cron blueprints is not available in this build";
/// `/api/cron/blueprints` and `/api/cron/blueprints/instantiate` —
/// upstream `web_routers/cron.py`.
pub async fn cron_blueprints_unavailable() -> Response {
    not_implemented(CRON_BLUEPRINTS_UNAVAILABLE)
}

// ---- messaging relay / catalog install --------------------------------------------------

const MESSAGING_RELAY_UNAVAILABLE: &str = "messaging relay is not available in this build";
/// `/api/messaging/relay/*` — upstream
/// `web_routers/messaging_relay.py`.
pub async fn messaging_relay_unavailable() -> Response {
    not_implemented(MESSAGING_RELAY_UNAVAILABLE)
}

const MESSAGING_CATALOG_INSTALL_UNAVAILABLE: &str =
    "messaging catalog install is not available in this build";
/// `POST /api/messaging/catalog/{name}/install` — upstream
/// `web_routers/messaging.py`.
pub async fn messaging_catalog_install_unavailable() -> Response {
    not_implemented(MESSAGING_CATALOG_INSTALL_UNAVAILABLE)
}

// ---- gateway-connections oauth / ssh ------------------------------------------------------

const GATEWAY_CONNECTIONS_OAUTH_UNAVAILABLE: &str =
    "gateway-connections oauth is not available in this build";
/// `/api/gateway-connections/{id}/oauth*` — upstream
/// `web_routers/gateway_connections_reach.py`.
pub async fn gateway_connections_oauth_unavailable() -> Response {
    not_implemented(GATEWAY_CONNECTIONS_OAUTH_UNAVAILABLE)
}

const GATEWAY_CONNECTIONS_SSH_UNAVAILABLE: &str =
    "gateway-connections ssh is not available in this build";
/// `/api/gateway-connections/{id}/ssh` — upstream
/// `web_routers/gateway_connections_reach.py`.
pub async fn gateway_connections_ssh_unavailable() -> Response {
    not_implemented(GATEWAY_CONNECTIONS_SSH_UNAVAILABLE)
}

// ---- wave B6-1: silent routes become named refusals ---------------------------
//
// Each route below exists upstream but had no Rust handler, so it
// fell through to the SPA fallback's generic 404 (or a bare 405 on
// a same-path GET route). Every one is now an explicit 501 naming
// what is not wired. Routes whose static segment collides with a
// real `/api/sessions/{id}` handler register only the upstream
// method, so a real session id spelling the same word still
// serves its GET/DELETE detail flows.

const BACKEND_MIGRATION_UNAVAILABLE: &str = "backend migration is not available in this build";
/// `/api/gateway/migrate/backends/{apply,restore,status}` —
/// upstream `web_routers/backend_migration.py`. The real
/// `GET .../plan` stays in `dashboard_api_migrate.rs`.
pub async fn backend_migration_unavailable() -> Response {
    not_implemented(BACKEND_MIGRATION_UNAVAILABLE)
}

const EGRESS_UNAVAILABLE: &str = "egress status is not available in this build";
/// `GET /api/egress/status` — upstream `web_routers/config_env.py`.
pub async fn egress_unavailable() -> Response {
    not_implemented(EGRESS_UNAVAILABLE)
}

const MEMORY_PROVIDERS_UNAVAILABLE: &str = "memory provider config is not available in this build";
/// `/api/memory/providers/{name}/{config,setup}` — upstream
/// `web_routers/memory_providers.py`. The real `/api/memory`
/// routes stay in `dashboard_api_ops.rs`.
pub async fn memory_providers_unavailable() -> Response {
    not_implemented(MEMORY_PROVIDERS_UNAVAILABLE)
}

const NOUS_HANDOFF_UNAVAILABLE: &str = "nous handoff is not available in this build";
/// `GET /api/providers/oauth/nous/handoff` — upstream
/// `web_routers/oauth.py`.
pub async fn nous_handoff_unavailable() -> Response {
    not_implemented(NOUS_HANDOFF_UNAVAILABLE)
}

const CREDENTIALS_POOL_DELETE_UNAVAILABLE: &str =
    "credentials pool delete is not available in this build";
/// `/api/credentials/pool/{provider}/{index}` — upstream
/// `web_routers/ops.py` DELETE. The real pool list stays in
/// `dashboard_api_models.rs`.
pub async fn credentials_pool_delete_unavailable() -> Response {
    not_implemented(CREDENTIALS_POOL_DELETE_UNAVAILABLE)
}

const HOOKS_WRITE_UNAVAILABLE: &str = "creating or deleting hooks is not available in this build";
/// `POST`/`DELETE /api/ops/hooks` — upstream `web_routers/ops.py`.
/// Registered on the real list route in `dashboard_api_ops.rs`;
/// the GET list stays real there.
pub async fn hooks_write_unavailable() -> Response {
    not_implemented(HOOKS_WRITE_UNAVAILABLE)
}

const PROFILES_SESSIONS_SIDEBAR_UNAVAILABLE: &str =
    "profile sessions sidebar is not available in this build";
/// `GET /api/profiles/sessions/sidebar` — upstream
/// `web_routers/profiles.py` sessions router.
pub async fn profiles_sessions_sidebar_unavailable() -> Response {
    not_implemented(PROFILES_SESSIONS_SIDEBAR_UNAVAILABLE)
}

const PROJECTS_TREE_UNAVAILABLE: &str = "projects tree is not available in this build";
/// `GET /api/profiles/projects/tree` — upstream
/// `web_routers/profiles.py` sessions router.
pub async fn projects_tree_unavailable() -> Response {
    not_implemented(PROJECTS_TREE_UNAVAILABLE)
}

const PROFILES_SESSIONS_PULL_REQUESTS_UNAVAILABLE: &str =
    "profile sessions pull-requests is not available in this build";
/// `POST /api/profiles/sessions/pull-requests` — upstream
/// `web_routers/profiles.py` sessions router.
pub async fn profiles_sessions_pull_requests_unavailable() -> Response {
    not_implemented(PROFILES_SESSIONS_PULL_REQUESTS_UNAVAILABLE)
}

const SESSION_BULK_DELETE_UNAVAILABLE: &str = "session bulk-delete is not available in this build";
/// `POST /api/sessions/bulk-delete` — upstream
/// `web_routers/sessions.py`. POST-only registration: a real
/// session id `bulk-delete` keeps its GET/DELETE detail flows.
pub async fn session_bulk_delete_unavailable() -> Response {
    not_implemented(SESSION_BULK_DELETE_UNAVAILABLE)
}

const SESSION_EMPTY_DELETE_UNAVAILABLE: &str =
    "session empty-delete is not available in this build";
/// `DELETE /api/sessions/empty` — upstream
/// `web_routers/sessions.py`. DELETE-only registration, matching
/// upstream's static-route shadowing of an id spelled `empty`;
/// the real `GET /api/sessions/empty/count` stays in
/// `dashboard_api_targets.rs`.
pub async fn session_empty_delete_unavailable() -> Response {
    not_implemented(SESSION_EMPTY_DELETE_UNAVAILABLE)
}

const SESSION_OWNER_BACKFILL_UNAVAILABLE: &str =
    "session owner-backfill is not available in this build";
/// `POST /api/sessions/owner-backfill` — upstream
/// `web_routers/sessions.py`. POST-only registration (see
/// [`session_bulk_delete_unavailable`]).
pub async fn session_owner_backfill_unavailable() -> Response {
    not_implemented(SESSION_OWNER_BACKFILL_UNAVAILABLE)
}

const SESSION_MUTATION_SNAPSHOT_UNAVAILABLE: &str =
    "session mutation-snapshot is not available in this build";
/// `GET /api/sessions/{id}/mutation-snapshot` — upstream
/// `web_routers/sessions.py`.
pub async fn session_mutation_snapshot_unavailable() -> Response {
    not_implemented(SESSION_MUTATION_SNAPSHOT_UNAVAILABLE)
}

const SESSION_LATEST_DESCENDANT_UNAVAILABLE: &str =
    "session latest-descendant is not available in this build";
/// `GET /api/sessions/{id}/latest-descendant` — upstream
/// `web_routers/sessions.py`.
pub async fn session_latest_descendant_unavailable() -> Response {
    not_implemented(SESSION_LATEST_DESCENDANT_UNAVAILABLE)
}

const SESSION_MESSAGES_AROUND_UNAVAILABLE: &str =
    "session messages-around is not available in this build";
/// `GET /api/sessions/{id}/messages/around` — upstream
/// `web_routers/sessions.py`.
pub async fn session_messages_around_unavailable() -> Response {
    not_implemented(SESSION_MESSAGES_AROUND_UNAVAILABLE)
}

const SESSION_MESSAGE_BY_ID_UNAVAILABLE: &str =
    "session message-by-id is not available in this build";
/// `GET /api/sessions/{id}/messages/{message_id}` — upstream
/// `web_routers/sessions.py`. The static `around` sibling above
/// wins over this param segment in axum's routing.
pub async fn session_message_by_id_unavailable() -> Response {
    not_implemented(SESSION_MESSAGE_BY_ID_UNAVAILABLE)
}

const SESSION_PATCH_UNAVAILABLE: &str = "session patch is not available in this build";
/// `PATCH /api/sessions/{id}` — upstream `web_routers/sessions.py`.
/// Registered on the real detail route in `dashboard_api.rs`;
/// GET/DELETE stay real there.
pub async fn session_patch_unavailable() -> Response {
    not_implemented(SESSION_PATCH_UNAVAILABLE)
}

const SKILL_CREATE_UNAVAILABLE: &str = "skill create is not available in this build";
/// `POST /api/skills` — upstream `web_routers/skills.py`.
/// Registered on the real list route in `dashboard_api.rs`.
pub async fn skill_create_unavailable() -> Response {
    not_implemented(SKILL_CREATE_UNAVAILABLE)
}

const SKILL_CONTENT_UPDATE_UNAVAILABLE: &str =
    "skill content update is not available in this build";
/// `PUT /api/skills/content` — upstream `web_routers/skills.py`.
/// Registered on the real content route in `dashboard_api.rs`.
pub async fn skill_content_update_unavailable() -> Response {
    not_implemented(SKILL_CONTENT_UPDATE_UNAVAILABLE)
}

const SKILL_LOCK_UNAVAILABLE: &str = "skill lock is not available in this build";
/// `PUT /api/skills/lock` — upstream `web_routers/skills.py`.
pub async fn skill_lock_unavailable() -> Response {
    not_implemented(SKILL_LOCK_UNAVAILABLE)
}

const SKILL_TOGGLE_UNAVAILABLE: &str = "skill toggle is not available in this build";
/// `PUT /api/skills/toggle` — upstream `web_routers/skills.py`.
pub async fn skill_toggle_unavailable() -> Response {
    not_implemented(SKILL_TOGGLE_UNAVAILABLE)
}

const SKILLS_HUB_UNAVAILABLE: &str = "skills hub is not available in this build";
/// `/api/skills/hub` and `/api/skills/hub/{*path}` — upstream
/// `web_routers/skills.py` hub router (install, uninstall,
/// update, updates, official, sources, search, preview, scan).
pub async fn skills_hub_unavailable() -> Response {
    not_implemented(SKILLS_HUB_UNAVAILABLE)
}

const HEALTH_IDLE_UNAVAILABLE: &str = "health idle is not available in this build";
/// `GET /api/health/idle` — upstream `web_routers/status.py`.
pub async fn health_idle_unavailable() -> Response {
    not_implemented(HEALTH_IDLE_UNAVAILABLE)
}

const HEALTH_RETIREMENT_UNAVAILABLE: &str = "health retirement is not available in this build";
/// `POST /api/health/retirement` — upstream
/// `web_routers/status.py`.
pub async fn health_retirement_unavailable() -> Response {
    not_implemented(HEALTH_RETIREMENT_UNAVAILABLE)
}

const OPS_DUMP_UNAVAILABLE: &str = "ops dump is not available in this build";
/// `POST /api/ops/dump` — upstream `web_routers/status.py`.
pub async fn ops_dump_unavailable() -> Response {
    not_implemented(OPS_DUMP_UNAVAILABLE)
}

const OPS_DEBUG_SHARE_UNAVAILABLE: &str = "ops debug-share is not available in this build";
/// `POST /api/ops/debug-share` — upstream `web_routers/status.py`.
pub async fn ops_debug_share_unavailable() -> Response {
    not_implemented(OPS_DEBUG_SHARE_UNAVAILABLE)
}

const OPS_CONFIG_MIGRATE_UNAVAILABLE: &str = "ops config-migrate is not available in this build";
/// `POST /api/ops/config-migrate` — upstream
/// `web_routers/status.py`.
pub async fn ops_config_migrate_unavailable() -> Response {
    not_implemented(OPS_CONFIG_MIGRATE_UNAVAILABLE)
}

const CHAT_FILE_UPLOAD_UNAVAILABLE: &str = "chat file-upload is not available in this build";
/// `POST /api/chat/file-upload` — upstream
/// `web_routers/uploads.py`. The real
/// `POST /api/chat/image-upload` stays in
/// `dashboard_api_files.rs`.
pub async fn chat_file_upload_unavailable() -> Response {
    not_implemented(CHAT_FILE_UPLOAD_UNAVAILABLE)
}

// ---- route registration ----------------------------------------------------------------

/// All wave-10 W2 stub routes (merged into the dashboard router by
/// the integrator alongside the real API routers, before the SPA
/// fallback). Whole groups use prefix wildcards so future real
/// handlers replace the stub at the same prefix; subroutes under
/// groups with real handlers use exact upstream paths only.
pub fn routes() -> axum::Router<DashboardState> {
    use axum::routing::{any, delete, patch, post};
    axum::Router::new()
        // Whole route groups (no real handler exists under these
        // prefixes in this build).
        .route("/api/audio", any(audio_unavailable))
        .route("/api/audio/{*path}", any(audio_unavailable))
        .route("/api/cloud", any(cloud_unavailable))
        .route("/api/cloud/{*path}", any(cloud_unavailable))
        .route("/api/desktop-plugins", any(desktop_plugins_unavailable))
        .route(
            "/api/desktop-plugins/{*path}",
            any(desktop_plugins_unavailable),
        )
        .route("/api/display", any(display_unavailable))
        .route("/api/display/{*path}", any(display_unavailable))
        .route("/api/host-terminal", any(host_terminal_unavailable))
        .route("/api/host-terminal/{*path}", any(host_terminal_unavailable))
        .route("/api/console", any(console_unavailable))
        .route("/api/console/{*path}", any(console_unavailable))
        .route("/api/host", any(host_unavailable))
        .route("/api/host/{*path}", any(host_unavailable))
        .route("/api/learning", any(learning_unavailable))
        .route("/api/learning/{*path}", any(learning_unavailable))
        .route("/api/linear", any(linear_unavailable))
        .route("/api/linear/{*path}", any(linear_unavailable))
        .route("/api/ssh", any(ssh_unavailable))
        .route("/api/ssh/{*path}", any(ssh_unavailable))
        .route("/api/ui-preferences", any(ui_preferences_unavailable))
        .route(
            "/api/ui-preferences/{*path}",
            any(ui_preferences_unavailable),
        )
        .route("/api/webapp", any(webapp_unavailable))
        .route("/api/webapp/{*path}", any(webapp_unavailable))
        .route("/api/webapp-access", any(webapp_access_unavailable))
        .route("/api/webapp-access/{*path}", any(webapp_access_unavailable))
        // Sessions subroutes (exact paths; the real list/detail/
        // stats/messages routes in `dashboard_api.rs` are untouched).
        .route("/api/sessions/search", any(session_search_unavailable))
        .route("/api/sessions/import", any(session_import_unavailable))
        .route("/api/sessions/prune", any(session_prune_unavailable))
        .route("/api/sessions/{id}/export", any(session_export_unavailable))
        .route(
            "/api/sessions/{id}/timeline",
            any(session_timeline_unavailable),
        )
        // Profiles subroutes beyond list/create/active.
        .route("/api/profiles/import", any(profiles_unavailable))
        .route(
            "/api/profiles/{name}",
            patch(profiles_unavailable).delete(profiles_unavailable),
        )
        .route(
            "/api/profiles/{name}/setup-command",
            any(profiles_unavailable),
        )
        .route(
            "/api/profiles/{name}/open-terminal",
            any(profiles_unavailable),
        )
        .route("/api/profiles/{name}/soul", any(profiles_unavailable))
        .route(
            "/api/profiles/{name}/description",
            any(profiles_unavailable),
        )
        .route("/api/profiles/{name}/model", any(profiles_unavailable))
        .route(
            "/api/profiles/{name}/describe-auto",
            any(profiles_unavailable),
        )
        .route("/api/profiles/{name}/export", any(profiles_unavailable))
        .route(
            "/api/profiles/{name}/export/download",
            any(profiles_unavailable),
        )
        .route(
            "/api/profiles/{name}/desktop-overlay",
            any(profiles_unavailable),
        )
        // Local-models lifecycle beyond the real list route.
        .route("/api/local-models/{*path}", any(local_models_unavailable))
        // Ops backup chunk/download, import, transfer.
        .route("/api/ops/backup/chunk", any(ops_backup_chunk_unavailable))
        .route(
            "/api/ops/backup/download",
            any(ops_backup_download_unavailable),
        )
        .route("/api/ops/import", any(ops_import_unavailable))
        .route("/api/ops/import-upload", any(ops_import_unavailable))
        .route("/api/ops/transfer/chunk", any(ops_transfer_unavailable))
        .route("/api/ops/transfer/restore", any(ops_transfer_unavailable))
        // Cron runs/cancel/fire/blueprints.
        .route("/api/cron/jobs/{id}/runs", any(cron_runs_unavailable))
        .route("/api/cron/jobs/{id}/cancel", any(cron_cancel_unavailable))
        .route("/api/cron/fire", any(cron_fire_unavailable))
        .route("/api/cron/blueprints", any(cron_blueprints_unavailable))
        .route(
            "/api/cron/blueprints/instantiate",
            any(cron_blueprints_unavailable),
        )
        // Messaging relay + catalog install.
        .route("/api/messaging/relay", any(messaging_relay_unavailable))
        .route(
            "/api/messaging/relay/{*path}",
            any(messaging_relay_unavailable),
        )
        .route(
            "/api/messaging/catalog/{name}/install",
            any(messaging_catalog_install_unavailable),
        )
        // Gateway-connections oauth / ssh (reach surface).
        .route(
            "/api/gateway-connections/{connection_id}/oauth",
            any(gateway_connections_oauth_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}/oauth/start",
            any(gateway_connections_oauth_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}/oauth/complete",
            any(gateway_connections_oauth_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}/ssh",
            any(gateway_connections_ssh_unavailable),
        )
        // Wave B6-1 named refusals (backend-migration apply/restore/
        // status, egress, memory providers, nous handoff,
        // credentials-pool delete, profile-session views, session
        // management subroutes, skills writes + hub, health
        // idle/retirement, ops dump/debug-share/config-migrate,
        // chat file-upload). Hooks writes, session PATCH, and
        // skill create/content-update register on their real
        // same-path routes in `dashboard_api_ops.rs` /
        // `dashboard_api.rs` instead.
        .route(
            "/api/gateway/migrate/backends/apply",
            any(backend_migration_unavailable),
        )
        .route(
            "/api/gateway/migrate/backends/restore",
            any(backend_migration_unavailable),
        )
        .route(
            "/api/gateway/migrate/backends/status",
            any(backend_migration_unavailable),
        )
        .route("/api/egress/status", any(egress_unavailable))
        .route(
            "/api/memory/providers/{name}/config",
            any(memory_providers_unavailable),
        )
        .route(
            "/api/memory/providers/{name}/setup",
            any(memory_providers_unavailable),
        )
        .route(
            "/api/providers/oauth/nous/handoff",
            any(nous_handoff_unavailable),
        )
        .route(
            "/api/credentials/pool/{provider}/{index}",
            any(credentials_pool_delete_unavailable),
        )
        .route(
            "/api/profiles/sessions/sidebar",
            any(profiles_sessions_sidebar_unavailable),
        )
        .route(
            "/api/profiles/projects/tree",
            any(projects_tree_unavailable),
        )
        .route(
            "/api/profiles/sessions/pull-requests",
            any(profiles_sessions_pull_requests_unavailable),
        )
        .route(
            "/api/sessions/bulk-delete",
            post(session_bulk_delete_unavailable),
        )
        .route(
            "/api/sessions/empty",
            delete(session_empty_delete_unavailable),
        )
        .route(
            "/api/sessions/owner-backfill",
            post(session_owner_backfill_unavailable),
        )
        .route(
            "/api/sessions/{id}/mutation-snapshot",
            any(session_mutation_snapshot_unavailable),
        )
        .route(
            "/api/sessions/{id}/latest-descendant",
            any(session_latest_descendant_unavailable),
        )
        .route(
            "/api/sessions/{id}/messages/around",
            any(session_messages_around_unavailable),
        )
        .route(
            "/api/sessions/{id}/messages/{message_id}",
            any(session_message_by_id_unavailable),
        )
        .route("/api/skills/lock", any(skill_lock_unavailable))
        .route("/api/skills/toggle", any(skill_toggle_unavailable))
        .route("/api/skills/hub", any(skills_hub_unavailable))
        .route("/api/skills/hub/{*path}", any(skills_hub_unavailable))
        .route("/api/health/idle", any(health_idle_unavailable))
        .route("/api/health/retirement", any(health_retirement_unavailable))
        .route("/api/ops/dump", any(ops_dump_unavailable))
        .route("/api/ops/debug-share", any(ops_debug_share_unavailable))
        .route(
            "/api/ops/config-migrate",
            any(ops_config_migrate_unavailable),
        )
        .route("/api/chat/file-upload", any(chat_file_upload_unavailable))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::net::SocketAddr;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    async fn body_json(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    /// Bind a router on an ephemeral loopback port (never a
    /// reserved permanent port), mirroring `http.rs` tests.
    async fn serve_on_ephemeral(router: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr: SocketAddr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    fn http_client() -> reqwest::Client {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client")
    }

    /// Recursive snapshot of a tempdir home (relative path to file
    /// bytes; directories as empty markers) so a test can prove a
    /// barrage of stub calls mutated nothing on disk.
    fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
        fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
            let entries = match std::fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(_) => return,
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let rel = path
                    .strip_prefix(root)
                    .expect("under root")
                    .display()
                    .to_string();
                if path.is_dir() {
                    out.insert(format!("{rel}/"), Vec::new());
                    walk(&path, root, out);
                } else if let Ok(bytes) = std::fs::read(&path) {
                    out.insert(rel, bytes);
                }
            }
        }
        let mut out = BTreeMap::new();
        walk(root, root, &mut out);
        out
    }

    #[tokio::test]
    async fn every_stub_handler_is_501_and_names_its_group() {
        // The three colliding session stubs probe the store: a
        // home with no state.db is a definite absence, so they
        // still answer their honest 501 here.
        let stub_state = State(test_state(Path::new("/nonexistent-hermes-home")));
        let stub_uri: Uri = "/api/sessions/search".parse().expect("uri");
        let cases: Vec<(&str, Response)> = vec![
            ("audio", audio_unavailable().await),
            ("cloud", cloud_unavailable().await),
            ("desktop-plugins", desktop_plugins_unavailable().await),
            ("display", display_unavailable().await),
            ("host-terminal", host_terminal_unavailable().await),
            ("console", console_unavailable().await),
            ("host", host_unavailable().await),
            ("learning", learning_unavailable().await),
            ("linear", linear_unavailable().await),
            ("ssh", ssh_unavailable().await),
            ("ui-preferences", ui_preferences_unavailable().await),
            ("webapp", webapp_unavailable().await),
            ("webapp-access", webapp_access_unavailable().await),
            (
                "session search",
                session_search_unavailable(stub_state.clone(), Method::GET, stub_uri.clone()).await,
            ),
            ("session export", session_export_unavailable().await),
            (
                "session prune",
                session_prune_unavailable(stub_state.clone(), Method::POST, stub_uri.clone()).await,
            ),
            ("session timeline", session_timeline_unavailable().await),
            (
                "session import",
                session_import_unavailable(stub_state, Method::POST, stub_uri).await,
            ),
            ("profiles", profiles_unavailable().await),
            ("local-models", local_models_unavailable().await),
            ("ops backup chunk", ops_backup_chunk_unavailable().await),
            (
                "ops backup download",
                ops_backup_download_unavailable().await,
            ),
            ("ops import", ops_import_unavailable().await),
            ("ops transfer", ops_transfer_unavailable().await),
            ("cron job runs", cron_runs_unavailable().await),
            ("cron cancel", cron_cancel_unavailable().await),
            ("cron fire", cron_fire_unavailable().await),
            ("cron blueprints", cron_blueprints_unavailable().await),
            ("messaging relay", messaging_relay_unavailable().await),
            (
                "messaging catalog install",
                messaging_catalog_install_unavailable().await,
            ),
            (
                "gateway-connections oauth",
                gateway_connections_oauth_unavailable().await,
            ),
            (
                "gateway-connections ssh",
                gateway_connections_ssh_unavailable().await,
            ),
            ("backend migration", backend_migration_unavailable().await),
            ("egress status", egress_unavailable().await),
            (
                "memory provider config",
                memory_providers_unavailable().await,
            ),
            ("nous handoff", nous_handoff_unavailable().await),
            (
                "credentials pool delete",
                credentials_pool_delete_unavailable().await,
            ),
            (
                "creating or deleting hooks",
                hooks_write_unavailable().await,
            ),
            (
                "profile sessions sidebar",
                profiles_sessions_sidebar_unavailable().await,
            ),
            ("projects tree", projects_tree_unavailable().await),
            (
                "profile sessions pull-requests",
                profiles_sessions_pull_requests_unavailable().await,
            ),
            (
                "session bulk-delete",
                session_bulk_delete_unavailable().await,
            ),
            (
                "session empty-delete",
                session_empty_delete_unavailable().await,
            ),
            (
                "session owner-backfill",
                session_owner_backfill_unavailable().await,
            ),
            (
                "session mutation-snapshot",
                session_mutation_snapshot_unavailable().await,
            ),
            (
                "session latest-descendant",
                session_latest_descendant_unavailable().await,
            ),
            (
                "session messages-around",
                session_messages_around_unavailable().await,
            ),
            (
                "session message-by-id",
                session_message_by_id_unavailable().await,
            ),
            ("session patch", session_patch_unavailable().await),
            ("skill create", skill_create_unavailable().await),
            (
                "skill content update",
                skill_content_update_unavailable().await,
            ),
            ("skill lock", skill_lock_unavailable().await),
            ("skill toggle", skill_toggle_unavailable().await),
            ("skills hub", skills_hub_unavailable().await),
            ("health idle", health_idle_unavailable().await),
            ("health retirement", health_retirement_unavailable().await),
            ("ops dump", ops_dump_unavailable().await),
            ("ops debug-share", ops_debug_share_unavailable().await),
            ("ops config-migrate", ops_config_migrate_unavailable().await),
            ("chat file-upload", chat_file_upload_unavailable().await),
        ];
        assert_eq!(cases.len(), 60, "one direct case per stub handler");
        for (group, resp) in cases {
            let (status, body) = body_json(resp).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{group}");
            assert_eq!(body["error"], "not_implemented", "{group}");
            let detail = body["detail"].as_str().expect("detail string");
            assert_eq!(
                detail,
                format!("{group} is not available in this build"),
                "{group}"
            );
        }
    }

    /// HTTP barrage through the full dashboard router: every
    /// stubbed group and subroute answers 501 naming its group,
    /// no file in the seeded tempdir home changes, and real
    /// routes plus the SPA fallback still serve afterwards.
    #[tokio::test]
    async fn stubbed_routes_over_http_501_and_leave_store_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let home = dir.path();
        std::fs::write(home.join("config.yaml"), "{}\n").expect("seed config");
        std::fs::create_dir_all(home.join("profiles").join("work")).expect("seed profile");
        std::fs::write(
            home.join("profiles").join("work").join("config.yaml"),
            "{}\n",
        )
        .expect("seed work config");
        // Sentinel bytes stand in for the profile's own store file:
        // stub handlers must never open, create, or modify it.
        std::fs::write(home.join("state.db"), b"own-profile-store-sentinel")
            .expect("seed store sentinel");
        let state = test_state(home);
        // Snapshot after state construction (which persists the
        // dashboard token file under home): stub calls must not
        // change anything from here on.
        let before = snapshot(home);
        let dashboard_token = state.dashboard_session_token().to_owned();

        let base = serve_on_ephemeral(crate::http::dashboard_router(state)).await;
        let client = http_client();

        // (method, path, expected detail) — one probe per stubbed
        // group or subroute family, upstream method where one exists.
        let probes: Vec<(&str, String, &str)> = vec![
            ("POST", "/api/audio/transcribe".into(), "audio"),
            ("GET", "/api/audio/voice-config".into(), "audio"),
            ("POST", "/api/audio/speak".into(), "audio"),
            ("GET", "/api/cloud/machines".into(), "cloud"),
            ("POST", "/api/cloud/machines/refresh".into(), "cloud"),
            ("GET", "/api/desktop-plugins/list".into(), "desktop-plugins"),
            ("GET", "/api/display/ws".into(), "display"),
            ("GET", "/api/host-terminal".into(), "host-terminal"),
            ("GET", "/api/console".into(), "console"),
            ("GET", "/api/host/identity".into(), "host"),
            ("GET", "/api/learning/graph".into(), "learning"),
            ("GET", "/api/linear/issue".into(), "linear"),
            ("GET", "/api/ssh/ownership".into(), "ssh"),
            ("GET", "/api/ui-preferences".into(), "ui-preferences"),
            ("PATCH", "/api/ui-preferences".into(), "ui-preferences"),
            ("POST", "/api/webapp/window-ticket".into(), "webapp"),
            ("GET", "/api/webapp-access/status".into(), "webapp-access"),
            // GET /api/sessions/search is deliberately NOT in
            // this uniform-501 barrage: its id collides with a
            // real session id, so it probes the store — and the
            // seeded sentinel store is corrupt, which must
            // surface the ordinary handler's 500 (see the
            // dedicated probe assertion after the loop).
            ("GET", "/api/sessions/abc/export".into(), "session export"),
            ("POST", "/api/sessions/prune".into(), "session prune"),
            (
                "GET",
                "/api/sessions/abc/timeline".into(),
                "session timeline",
            ),
            ("POST", "/api/sessions/import".into(), "session import"),
            ("GET", "/api/profiles/work/soul".into(), "profiles"),
            ("PUT", "/api/profiles/work/soul".into(), "profiles"),
            ("PUT", "/api/profiles/work/description".into(), "profiles"),
            ("POST", "/api/profiles/work/export".into(), "profiles"),
            ("POST", "/api/profiles/import".into(), "profiles"),
            ("PATCH", "/api/profiles/work".into(), "profiles"),
            ("DELETE", "/api/profiles/work".into(), "profiles"),
            ("POST", "/api/local-models/download".into(), "local-models"),
            ("POST", "/api/local-models/server".into(), "local-models"),
            ("POST", "/api/local-models/activate".into(), "local-models"),
            ("GET", "/api/local-models/jobs".into(), "local-models"),
            ("GET", "/api/local-models/status".into(), "local-models"),
            ("GET", "/api/ops/backup/chunk".into(), "ops backup chunk"),
            (
                "GET",
                "/api/ops/backup/download".into(),
                "ops backup download",
            ),
            ("POST", "/api/ops/import".into(), "ops import"),
            ("POST", "/api/ops/import-upload".into(), "ops import"),
            ("POST", "/api/ops/transfer/chunk".into(), "ops transfer"),
            ("POST", "/api/ops/transfer/restore".into(), "ops transfer"),
            ("GET", "/api/cron/jobs/job1/runs".into(), "cron job runs"),
            ("POST", "/api/cron/jobs/job1/cancel".into(), "cron cancel"),
            ("POST", "/api/cron/fire".into(), "cron fire"),
            ("GET", "/api/cron/blueprints".into(), "cron blueprints"),
            (
                "POST",
                "/api/cron/blueprints/instantiate".into(),
                "cron blueprints",
            ),
            ("GET", "/api/messaging/relay".into(), "messaging relay"),
            (
                "POST",
                "/api/messaging/relay/telegram/link".into(),
                "messaging relay",
            ),
            (
                "POST",
                "/api/messaging/catalog/whatsapp/install".into(),
                "messaging catalog install",
            ),
            (
                "GET",
                "/api/gateway-connections/conn1/oauth".into(),
                "gateway-connections oauth",
            ),
            (
                "POST",
                "/api/gateway-connections/conn1/oauth/start".into(),
                "gateway-connections oauth",
            ),
            (
                "POST",
                "/api/gateway-connections/conn1/ssh".into(),
                "gateway-connections ssh",
            ),
            // Wave B6-1 named refusals, probed at upstream methods.
            (
                "POST",
                "/api/gateway/migrate/backends/apply".into(),
                "backend migration",
            ),
            (
                "POST",
                "/api/gateway/migrate/backends/restore".into(),
                "backend migration",
            ),
            (
                "GET",
                "/api/gateway/migrate/backends/status".into(),
                "backend migration",
            ),
            ("GET", "/api/egress/status".into(), "egress status"),
            (
                "GET",
                "/api/memory/providers/honcho/config".into(),
                "memory provider config",
            ),
            (
                "PUT",
                "/api/memory/providers/honcho/config".into(),
                "memory provider config",
            ),
            (
                "POST",
                "/api/memory/providers/honcho/setup".into(),
                "memory provider config",
            ),
            (
                "GET",
                "/api/providers/oauth/nous/handoff".into(),
                "nous handoff",
            ),
            (
                "DELETE",
                "/api/credentials/pool/openrouter/0".into(),
                "credentials pool delete",
            ),
            (
                "POST",
                "/api/ops/hooks".into(),
                "creating or deleting hooks",
            ),
            (
                "DELETE",
                "/api/ops/hooks".into(),
                "creating or deleting hooks",
            ),
            (
                "GET",
                "/api/profiles/sessions/sidebar".into(),
                "profile sessions sidebar",
            ),
            ("GET", "/api/profiles/projects/tree".into(), "projects tree"),
            (
                "POST",
                "/api/profiles/sessions/pull-requests".into(),
                "profile sessions pull-requests",
            ),
            (
                "POST",
                "/api/sessions/bulk-delete".into(),
                "session bulk-delete",
            ),
            (
                "DELETE",
                "/api/sessions/empty".into(),
                "session empty-delete",
            ),
            (
                "POST",
                "/api/sessions/owner-backfill".into(),
                "session owner-backfill",
            ),
            (
                "GET",
                "/api/sessions/abc/mutation-snapshot".into(),
                "session mutation-snapshot",
            ),
            (
                "GET",
                "/api/sessions/abc/latest-descendant".into(),
                "session latest-descendant",
            ),
            (
                "GET",
                "/api/sessions/abc/messages/around".into(),
                "session messages-around",
            ),
            (
                "GET",
                "/api/sessions/abc/messages/42".into(),
                "session message-by-id",
            ),
            ("PATCH", "/api/sessions/abc".into(), "session patch"),
            ("POST", "/api/skills".into(), "skill create"),
            ("PUT", "/api/skills/content".into(), "skill content update"),
            ("PUT", "/api/skills/lock".into(), "skill lock"),
            ("PUT", "/api/skills/toggle".into(), "skill toggle"),
            ("POST", "/api/skills/hub/install".into(), "skills hub"),
            ("GET", "/api/skills/hub/search".into(), "skills hub"),
            ("GET", "/api/health/idle".into(), "health idle"),
            ("POST", "/api/health/retirement".into(), "health retirement"),
            ("POST", "/api/ops/dump".into(), "ops dump"),
            ("POST", "/api/ops/debug-share".into(), "ops debug-share"),
            (
                "POST",
                "/api/ops/config-migrate".into(),
                "ops config-migrate",
            ),
            ("POST", "/api/chat/file-upload".into(), "chat file-upload"),
        ];
        for (method, path, group) in &probes {
            let req = match *method {
                "GET" => client.get(format!("{base}{path}")),
                "POST" => client.post(format!("{base}{path}")).json(&json!({})),
                "PUT" => client.put(format!("{base}{path}")).json(&json!({})),
                "PATCH" => client.patch(format!("{base}{path}")).json(&json!({})),
                "DELETE" => client.delete(format!("{base}{path}")),
                other => panic!("unsupported probe method {other}"),
            };
            // Mutating /api/* probes carry the dashboard token the
            // HTTP guard requires (handler-direct cases above do not).
            let req = if matches!(*method, "POST" | "PUT" | "PATCH" | "DELETE") {
                req.bearer_auth(&dashboard_token)
            } else {
                req
            };
            let resp = req.send().await.expect("stub probe responds");
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::NOT_IMPLEMENTED,
                "{method} {path}"
            );
            let body: Value = resp.json().await.expect("501 json body");
            assert_eq!(body["error"], "not_implemented", "{method} {path}");
            assert_eq!(
                body["detail"],
                format!("{group} is not available in this build"),
                "{method} {path}"
            );
        }

        // The colliding session-search probe against the
        // corrupt sentinel store surfaces the ordinary session
        // handler's real 500 (typed probe Error), never the
        // stub's 501 — and still mutates nothing.
        let resp = client
            .get(format!("{base}/api/sessions/search?q=needle"))
            .send()
            .await
            .expect("GET colliding id, corrupt sentinel store");
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            "corrupt-store probe must propagate the real error"
        );
        let body: Value = resp.json().await.expect("500 json body");
        assert_eq!(body["error"], "api_error", "ordinary shape: {body}");

        // No stub call created or modified anything under home.
        assert_eq!(snapshot(home), before, "stub barrage mutated the home");

        // Real routes are unaffected by the stub registrations:
        // static siblings still win over stub captures, the real
        // local-models list still serves, and unknown API paths
        // stay JSON 404s.
        for path in [
            "/api/status",
            "/api/profiles",
            "/api/profiles/active",
            "/api/sessions",
            "/api/sessions/stats",
            "/api/local-models",
            "/api/cron/jobs",
            "/api/messaging/platforms",
            "/api/ops/doctor",
        ] {
            let resp = client
                .get(format!("{base}{path}"))
                .send()
                .await
                .expect("real route responds");
            assert_ne!(
                resp.status(),
                reqwest::StatusCode::NOT_IMPLEMENTED,
                "real route shadowed by a stub: GET {path}"
            );
            assert_ne!(
                resp.status(),
                reqwest::StatusCode::NOT_FOUND,
                "real route lost behind stubs: GET {path}"
            );
        }
        let missing = client
            .get(format!("{base}/api/does-not-exist"))
            .send()
            .await
            .expect("unknown api responds");
        assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);
        let missing_json: Value = missing.json().await.expect("404 json body");
        assert_eq!(missing_json["error"], "not_found");

        // Page routes keep the SPA fallback (never a stub 501):
        // a client route and the `/webapp/*` page family both
        // serve the SPA document.
        for path in ["/sessions", "/webapp/launch", "/webapp/window"] {
            let resp = client
                .get(format!("{base}{path}"))
                .send()
                .await
                .expect("page route responds");
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "page route must keep SPA serving: GET {path}"
            );
            let body = resp.text().await.expect("page body");
            assert!(
                body.contains("Hermes Agent - Dashboard"),
                "SPA shell for {path}"
            );
        }
    }

    #[test]
    fn stub_router_constructs_without_state() {
        let _router: axum::Router = routes().with_state(test_state(Path::new("/tmp")));
    }

    /// A real session whose id collides with a stub path
    /// (`search`) must be served by the real detail/delete flow,
    /// not shadowed by the static stub: GET returns the session,
    /// DELETE removes it, while POST (the actual upstream search
    /// surface) and unknown colliding ids stay honest 501s.
    #[tokio::test]
    async fn colliding_session_id_serves_real_detail_and_delete() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let home = dir.path();
        {
            let holder =
                hermes_store::StoreHolder::open_own_db(&home.join("state.db")).expect("holder");
            holder
                .with_connection(|conn| {
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at) VALUES (?1, 'tui', 1.0)",
                        ["search"],
                    )?;
                    Ok(())
                })
                .expect("seed session");
        }
        let base = serve_on_ephemeral(routes().with_state(test_state(home))).await;
        let client = http_client();

        let resp = client
            .get(format!("{base}/api/sessions/search"))
            .send()
            .await
            .expect("GET colliding id");
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "real detail must win"
        );
        let body: Value = resp.json().await.expect("detail json");
        assert_eq!(body["id"], "search");

        let resp = client
            .post(format!("{base}/api/sessions/search"))
            .send()
            .await
            .expect("POST colliding id");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        let body: Value = resp.json().await.expect("501 json");
        assert_eq!(
            body["detail"],
            "session search is not available in this build"
        );

        let resp = client
            .delete(format!("{base}/api/sessions/search"))
            .send()
            .await
            .expect("DELETE colliding id");
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "real delete must win"
        );
        let body: Value = resp.json().await.expect("delete json");
        assert_eq!(body["ok"], true);

        // Deleted: the probe now answers definite absence, so
        // GET falls back to the honest stub 501 again.
        let resp = client
            .get(format!("{base}/api/sessions/search"))
            .send()
            .await
            .expect("GET deleted colliding id");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_IMPLEMENTED);

        // Unknown colliding id + subroute POST: always the stub.
        let resp = client
            .post(format!("{base}/api/sessions/import"))
            .send()
            .await
            .expect("POST unknown colliding id");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        let body: Value = resp.json().await.expect("501 json");
        assert_eq!(
            body["detail"],
            "session import is not available in this build"
        );
    }

    /// A colliding id against a CORRUPT store must surface the
    /// ordinary session handler's real error (500 from the probe
    /// load/open), never the stub's 501: existence is unknown,
    /// and guessing 501 would hide store corruption. The same
    /// corruption through the ordinary detail route answers the
    /// same shape/status (ordinary GET path semantics).
    #[tokio::test]
    async fn colliding_id_with_corrupt_store_surfaces_real_error_not_501() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let home = dir.path();
        std::fs::write(home.join("state.db"), b"this is not a sqlite database")
            .expect("seed corrupt store");
        let base = serve_on_ephemeral(routes().with_state(test_state(home))).await;
        let client = http_client();

        let resp = client
            .get(format!("{base}/api/sessions/search"))
            .send()
            .await
            .expect("GET colliding id, corrupt store");
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            "probe error must propagate, not 501"
        );
        let body: Value = resp.json().await.expect("error json");
        assert_eq!(body["error"], "api_error", "ordinary shape: {body}");
        let detail = body["detail"].as_str().expect("detail");
        assert!(
            detail.contains("state.db") || detail.contains("load session"),
            "ordinary handler detail preserved: {detail}"
        );

        // DELETE takes the same probe-error path (not 501, and
        // nothing is deleted from an unreadable store).
        let resp = client
            .delete(format!("{base}/api/sessions/prune"))
            .send()
            .await
            .expect("DELETE colliding id, corrupt store");
        assert_eq!(resp.status(), reqwest::StatusCode::INTERNAL_SERVER_ERROR);
    }
}
