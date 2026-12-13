//! Cron delivery targets + empty-session count dashboard APIs.
//!
//! Mirrors Python `hermes_cli/web_routers/cron.py` GET
//! `/api/cron/delivery-targets` (the handler prepends the implicit
//! `local` target, then extends with
//! `cron/scheduler_delivery.py::cron_delivery_targets`) and
//! `hermes_cli/web_routers/sessions.py` GET
//! `/api/sessions/empty/count` (`store.sessions.count_empty()`).
//! SPA contract: `CronDeliveryTarget {id, name, home_target_set,
//! home_env_var}` and `{count}` in `web/src/lib/api.ts`, rendered by
//! the delivery dropdown in `web/src/pages/CronPage.tsx` (targets
//! with `home_target_set: false` are listed with a "set a home
//! channel first" hint, so a configured platform without a home
//! channel still appears).
//!
//! Targets derive from the managed profile's OWN files only, under
//! the same presence semantics as `dashboard_api_messaging`:
//! required credentials present in `<home>/.env` plus
//! `platforms.<id>.enabled` in `<home>/config.yaml` decide listing
//! (Python `get_connected_platforms`: enabled + configured);
//! `home_target_set` is home-channel presence only — the profile
//! `.env` home var non-empty, or `platforms.<id>.home_channel`
//! carrying a `chat_id` — and secret values are never returned,
//! only the home env var name. Python's bot-chat per-profile
//! targets are not emitted: this port has no bot-chat adapter or
//! delivery lane to deliver to. Config read/parse failure fails
//! open to the `local`-only list, as the Python route swallows
//! platform-list errors; an explicit unknown `?profile=` is the
//! scope 404 Python raises. The count reads the profile's own
//! `state.db` through the never-create reader door; a missing
//! database counts as zero, like `list_sessions`.
//!
//! The `DELETE /api/sessions/empty` sibling is deliberately out of
//! scope (destructive; needs its own audit pass).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

// ---- profile file reads (own home only; presence, never values) --

fn env_path_of(home: &Path) -> PathBuf {
    home.join(".env")
}

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

/// Read the profile's own `.env` (same parsing as
/// `dashboard_api_messaging`); a missing/unreadable file is empty.
fn read_env_file(home: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(env_path_of(home)) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_start_matches("export ").trim();
        if key.is_empty() {
            continue;
        }
        let mut value = value.trim().to_owned();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = value[1..value.len() - 1].to_owned();
        }
        out.insert(key.to_owned(), value);
    }
    out
}

/// Raw profile config as a JSON object. Fails open (empty object)
/// on any read/parse problem: the Python route logs and returns
/// the `local` target alone when the platform list is unavailable.
fn read_config_object(home: &Path) -> Map<String, Value> {
    let Ok(text) = std::fs::read_to_string(config_path_of(home)) else {
        return Map::new();
    };
    if text.trim().is_empty() {
        return Map::new();
    }
    match hermes_yaml::parse_yaml_to_value(&text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

fn env_is_set(env: &BTreeMap<String, String>, key: &str) -> bool {
    env.get(key).is_some_and(|v| !v.trim().is_empty())
}

fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "true" | "1" | "yes"
    )
}

fn platform_config(config: &Map<String, Value>, platform_id: &str) -> Map<String, Value> {
    match config
        .get("platforms")
        .and_then(Value::as_object)
        .and_then(|p| p.get(platform_id))
    {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    }
}

// ---- cron delivery platform catalog --------------------------------

/// One platform that can auto-deliver cron output to its home
/// channel. `required_env` mirrors the adapter catalog in
/// `dashboard_api_messaging` (each adapter's `from_env` contract);
/// `home_env_var` is the Python `PlatformEntry.cron_deliver_env_var`
/// for the same platform (shared profile `.env` contract). Raft is
/// absent: its Python registration declares no cron home env var,
/// so Python never lists it. Platforms with no Rust adapter
/// (dingtalk, feishu, wecom, weixin, qqbot, whatsapp_cloud,
/// google_chat) cannot be configured in a Rust profile and never
/// appear.
struct TargetPlatform {
    id: &'static str,
    required_env: &'static [&'static str],
    home_env_var: &'static str,
}

static TARGET_PLATFORMS: &[TargetPlatform] = &[
    TargetPlatform {
        id: "telegram",
        required_env: &["TELEGRAM_BOT_TOKEN"],
        home_env_var: "TELEGRAM_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "discord",
        required_env: &["DISCORD_BOT_TOKEN"],
        home_env_var: "DISCORD_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "slack",
        required_env: &["SLACK_BOT_TOKEN", "SLACK_APP_TOKEN"],
        home_env_var: "SLACK_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "mattermost",
        required_env: &["MATTERMOST_URL", "MATTERMOST_TOKEN"],
        home_env_var: "MATTERMOST_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "matrix",
        required_env: &["MATRIX_HOMESERVER", "MATRIX_ACCESS_TOKEN"],
        home_env_var: "MATRIX_HOME_ROOM",
    },
    TargetPlatform {
        id: "whatsapp",
        required_env: &[],
        home_env_var: "WHATSAPP_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "signal",
        required_env: &["SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT"],
        home_env_var: "SIGNAL_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "bluebubbles",
        required_env: &["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_PASSWORD"],
        home_env_var: "BLUEBUBBLES_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "email",
        required_env: &["EMAIL_ADDRESS"],
        home_env_var: "EMAIL_HOME_ADDRESS",
    },
    TargetPlatform {
        id: "sms",
        required_env: &[
            "TWILIO_ACCOUNT_SID",
            "TWILIO_AUTH_TOKEN",
            "TWILIO_PHONE_NUMBER",
        ],
        home_env_var: "SMS_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "a2a",
        required_env: &[],
        home_env_var: "A2A_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "buzz",
        required_env: &[],
        home_env_var: "BUZZ_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "irc",
        required_env: &["IRC_SERVER", "IRC_CHANNEL"],
        home_env_var: "IRC_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "line",
        required_env: &["LINE_CHANNEL_ACCESS_TOKEN"],
        home_env_var: "LINE_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "ntfy",
        required_env: &["NTFY_TOPIC"],
        home_env_var: "NTFY_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "photon",
        required_env: &["PHOTON_SIDECAR_URL"],
        home_env_var: "PHOTON_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "simplex",
        required_env: &["SIMPLEX_WS_URL"],
        home_env_var: "SIMPLEX_HOME_CHANNEL",
    },
    TargetPlatform {
        id: "teams",
        required_env: &["TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET", "TEAMS_TENANT_ID"],
        home_env_var: "TEAMS_HOME_CHANNEL",
    },
];

/// Python `_HOME_TARGET_PRIORITY` (scheduler_delivery.py): home
/// targets are offered in this order; the rest follow by name.
const HOME_TARGET_PRIORITY: &[&str] = &[
    "matrix",
    "telegram",
    "discord",
    "slack",
    "signal",
    "mattermost",
    "sms",
    "email",
    "dingtalk",
    "feishu",
    "wecom",
    "weixin",
    "bluebubbles",
    "qqbot",
    "whatsapp",
    "whatsapp_cloud",
];

fn priority_rank(id: &str) -> usize {
    HOME_TARGET_PRIORITY
        .iter()
        .position(|p| *p == id)
        .unwrap_or(usize::MAX)
}

/// Python `name.replace("_", " ").title()` over the platform id.
fn display_name(id: &str) -> String {
    id.split('_')
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Required-credential presence, with the alias env names the
/// adapters accept interchangeably (matrix homeserver, signal
/// sidecar), exactly as `dashboard_api_messaging` decides it.
fn required_set(def: &TargetPlatform, env: &BTreeMap<String, String>) -> bool {
    match def.id {
        "matrix" => {
            (env_is_set(env, "MATRIX_HOMESERVER") || env_is_set(env, "MATRIX_HOMESERVER_URL"))
                && env_is_set(env, "MATRIX_ACCESS_TOKEN")
        }
        "signal" => {
            (env_is_set(env, "SIGNAL_HTTP_URL") || env_is_set(env, "SIGNAL_SIDECAR_URL"))
                && env_is_set(env, "SIGNAL_ACCOUNT")
        }
        _ => def.required_env.iter().all(|k| env_is_set(env, k)),
    }
}

/// Python `get_connected_platforms` (enabled + configured) under
/// this port's enablement semantics: setup writes credentials
/// without a platforms entry, so configured implies enabled unless
/// explicitly disabled; WhatsApp is flag-enabled via
/// `WHATSAPP_ENABLED`. The token-free adapters (a2a, buzz) carry no
/// credential gate in this port — Python connects a2a on an
/// enabled entry or `A2A_PORT`, buzz on relay+key env evidence the
/// Rust CLI adapter does not read — so they count as configured
/// only when the profile declares a `platforms.<id>` entry (the
/// gateway-config membership Python's connected walk starts from);
/// a fresh profile therefore lists neither.
fn platform_connected(
    def: &TargetPlatform,
    env: &BTreeMap<String, String>,
    plat_cfg: &Map<String, Value>,
    has_entry: bool,
) -> bool {
    let explicit_enabled = plat_cfg.get("enabled").and_then(Value::as_bool);
    if def.id == "whatsapp" {
        return explicit_enabled
            .unwrap_or_else(|| env.get("WHATSAPP_ENABLED").is_some_and(|v| truthy(v)));
    }
    if def.required_env.is_empty() {
        return has_entry && explicit_enabled != Some(false);
    }
    required_set(def, env) && explicit_enabled != Some(false)
}

/// Config home presence: `platforms.<id>.home_channel` carrying a
/// chat id (Python `HomeChannel.chat_id`). Presence only — the id
/// itself is never returned.
fn config_home_set(plat_cfg: &Map<String, Value>) -> bool {
    match plat_cfg.get("home_channel") {
        Some(Value::Object(map)) => match map.get("chat_id") {
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Number(_)) => true,
            _ => false,
        },
        Some(Value::String(s)) => !s.trim().is_empty(),
        _ => false,
    }
}

/// The full SPA target list for one profile home: implicit `local`
/// first, then connected platforms in Python priority order.
fn delivery_targets_json(home: &Path) -> Vec<Value> {
    let env = read_env_file(home);
    let config = read_config_object(home);
    let mut targets = vec![json!({
        "id": "local",
        "name": "Local (save only)",
        "home_target_set": true,
        "home_env_var": null,
    })];
    let mut connected: Vec<&TargetPlatform> = TARGET_PLATFORMS
        .iter()
        .filter(|def| {
            let plat_cfg = platform_config(&config, def.id);
            let has_entry = config
                .get("platforms")
                .and_then(Value::as_object)
                .and_then(|p| p.get(def.id))
                .is_some();
            platform_connected(def, &env, &plat_cfg, has_entry)
        })
        .collect();
    connected.sort_by(|a, b| {
        priority_rank(a.id)
            .cmp(&priority_rank(b.id))
            .then_with(|| a.id.cmp(b.id))
    });
    for def in connected {
        let plat_cfg = platform_config(&config, def.id);
        targets.push(json!({
            "id": def.id,
            "name": display_name(def.id),
            "home_target_set": env_is_set(&env, def.home_env_var) || config_home_set(&plat_cfg),
            "home_env_var": def.home_env_var,
        }));
    }
    targets
}

/// True when `?profile=` names a profile whose home does not exist
/// (Python `_config_profile_scope` raises its 404 for an unknown
/// profile; `default`/`current`/absent mean this daemon's root).
fn named_profile_missing(profile: Option<&str>, home: &Path) -> bool {
    match profile.map(str::trim) {
        None | Some("") | Some("default") | Some("current") => false,
        Some(_) => !home.exists(),
    }
}

/// `GET /api/cron/delivery-targets` — SPA shape `{targets: [...]}`.
pub async fn get_cron_delivery_targets(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    if named_profile_missing(query.profile.as_deref(), &home) {
        return not_found("no such profile");
    }
    Json(json!({ "targets": delivery_targets_json(&home) })).into_response()
}

/// `GET /api/sessions/empty/count` — SPA shape `{count}`: empty,
/// ended, non-archived own-profile sessions (Python
/// `store.sessions.count_empty()`).
pub async fn get_empty_sessions_count(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let db = home.join("state.db");
    if !db.exists() {
        return Json(json!({ "count": 0 })).into_response();
    }
    let store = match hermes_store::ReadOnlyStore::open_read_only(&db) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own state.db: {e}")),
    };
    match store.count_empty() {
        Ok(count) => Json(json!({ "count": count })).into_response(),
        Err(e) => server_err(format!("count empty sessions: {e}")),
    }
}

/// Cron delivery-targets + sessions empty-count routes.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route("/api/cron/delivery-targets", get(get_cron_delivery_targets))
        .route("/api/sessions/empty/count", get(get_empty_sessions_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::state::RuntimeState;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    fn write_file(home: &Path, name: &str, text: &str) {
        std::fs::write(home.join(name), text).expect("write fixture");
    }

    fn target_ids(body: &Value) -> Vec<String> {
        body["targets"]
            .as_array()
            .expect("targets array")
            .iter()
            .filter_map(|t| t["id"].as_str().map(str::to_owned))
            .collect()
    }

    #[tokio::test]
    async fn delivery_targets_local_only_without_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let body = body_json(
            get_cron_delivery_targets(
                State(state),
                uri("/api/cron/delivery-targets?profile=default"),
            )
            .await,
        )
        .await;
        let targets = body["targets"].as_array().expect("targets array");
        assert_eq!(targets.len(), 1);
        assert_eq!(
            targets[0],
            json!({
                "id": "local",
                "name": "Local (save only)",
                "home_target_set": true,
                "home_env_var": null,
            })
        );
    }

    #[tokio::test]
    async fn delivery_targets_configured_platforms_with_home_env() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(
            dir.path(),
            ".env",
            "TELEGRAM_BOT_TOKEN=tok-secret-value\n\
             TELEGRAM_HOME_CHANNEL=chat-secret-value\n\
             DISCORD_BOT_TOKEN=discord-secret-value\n",
        );
        let state = test_state(dir.path());
        let resp = get_cron_delivery_targets(
            State(state),
            uri("/api/cron/delivery-targets?profile=default"),
        )
        .await;
        let raw = body_json(resp).await.to_string();
        // Secret values never leave the profile home.
        assert!(!raw.contains("tok-secret-value"), "token leaked: {raw}");
        assert!(!raw.contains("chat-secret-value"), "chat id leaked: {raw}");
        assert!(!raw.contains("discord-secret-value"), "token leaked: {raw}");
        let body: Value = serde_json::from_str(&raw).expect("json");
        // Telegram before Discord (Python home-target priority).
        assert_eq!(target_ids(&body), vec!["local", "telegram", "discord"]);
        assert_eq!(
            body["targets"][1],
            json!({
                "id": "telegram",
                "name": "Telegram",
                "home_target_set": true,
                "home_env_var": "TELEGRAM_HOME_CHANNEL",
            })
        );
        // Configured but no home channel anywhere: still listed,
        // flagged unset so the SPA can say so.
        assert_eq!(body["targets"][2]["home_target_set"], false);
        assert_eq!(body["targets"][2]["home_env_var"], "DISCORD_HOME_CHANNEL");
    }

    #[tokio::test]
    async fn delivery_targets_home_from_config_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(dir.path(), ".env", "TELEGRAM_BOT_TOKEN=tok-secret-value\n");
        write_file(
            dir.path(),
            "config.yaml",
            "platforms:\n  telegram:\n    home_channel:\n      platform: telegram\n      chat_id: \"999\"\n      name: Home\n",
        );
        let state = test_state(dir.path());
        let body = body_json(
            get_cron_delivery_targets(
                State(state),
                uri("/api/cron/delivery-targets?profile=default"),
            )
            .await,
        )
        .await;
        assert_eq!(target_ids(&body), vec!["local", "telegram"]);
        assert_eq!(body["targets"][1]["home_target_set"], true);
    }

    #[tokio::test]
    async fn delivery_targets_disabled_platform_excluded() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(
            dir.path(),
            ".env",
            "TELEGRAM_BOT_TOKEN=tok-secret-value\nTELEGRAM_HOME_CHANNEL=123\n",
        );
        write_file(
            dir.path(),
            "config.yaml",
            "platforms:\n  telegram:\n    enabled: false\n",
        );
        let state = test_state(dir.path());
        let body = body_json(
            get_cron_delivery_targets(
                State(state),
                uri("/api/cron/delivery-targets?profile=default"),
            )
            .await,
        )
        .await;
        assert_eq!(target_ids(&body), vec!["local"]);
    }

    #[tokio::test]
    async fn delivery_targets_unknown_named_profile_is_404() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let resp = get_cron_delivery_targets(
            State(state),
            uri("/api/cron/delivery-targets?profile=ghost"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn empty_count_missing_db_is_zero() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let body = body_json(
            get_empty_sessions_count(State(state), uri("/api/sessions/empty/count")).await,
        )
        .await;
        assert_eq!(body, json!({ "count": 0 }));
    }

    #[tokio::test]
    async fn empty_count_fixtures() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let db = home.join("state.db");
        {
            let holder = hermes_store::StoreHolder::open(&db).expect("open own db");
            let seed = |sql: &str| {
                holder
                    .write_transaction(hermes_store::WritePatience::Routine, |conn| {
                        Ok(conn.execute(sql, [])?)
                    })
                    .expect("seed");
            };
            // Counted: ended, zero counter, zero message rows.
            seed(
                "INSERT INTO sessions (id, source, started_at, ended_at) \
                 VALUES ('empty-ended', 'test', 1.0, 100.0)",
            );
            // Excluded: still active (ended_at NULL).
            seed(
                "INSERT INTO sessions (id, source, started_at, ended_at) \
                 VALUES ('empty-active', 'test', 1.0, NULL)",
            );
            // Excluded: archived.
            seed(
                "INSERT INTO sessions (id, source, started_at, ended_at, archived) \
                 VALUES ('empty-archived', 'test', 1.0, 100.0, 1)",
            );
            // Excluded: has a message row.
            seed(
                "INSERT INTO sessions (id, source, started_at, ended_at, message_count) \
                 VALUES ('with-messages', 'test', 1.0, 100.0, 1)",
            );
            seed(
                "INSERT INTO messages (session_id, role, content, timestamp) \
                 VALUES ('with-messages', 'user', 'hello', 1.0)",
            );
        }
        let state = test_state(home);
        let body = body_json(
            get_empty_sessions_count(State(state), uri("/api/sessions/empty/count")).await,
        )
        .await;
        assert_eq!(body, json!({ "count": 1 }));
    }
}
