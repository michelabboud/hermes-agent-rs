//! Home-channel resource routes (K19): `GET /home-channels` and
//! `POST|DELETE /tasks/{task_id}/home-subscribe/{platform}`.
//!
//! A *home channel* is the one messenger destination an operator
//! configured per platform for proactive messages. These routes let the
//! kanban UI subscribe a task's lifecycle events to that destination
//! through the kernel's notify rows (`hermes_kanban` `subscribe_home` /
//! `unsubscribe_home` / `list_notify_subs`).
//!
//! # Where a home channel comes from
//!
//! [`configured_home_channels`] reads the serving profile's own files
//! only, through the dashboard messaging resolver
//! (`dashboard_api_messaging`): never another profile's, never the
//! daemon process environment. Layers, lowest to highest precedence —
//! a higher layer replaces a lower layer's entry for the same platform
//! as a whole:
//!
//! 1. the legacy `<home>/gateway.json` (`platforms.<id>.home_channel`),
//! 2. the `gateway.platforms.<id>.home_channel` overlay in `config.yaml`
//!    (the key the 404 message points operators at),
//! 3. `platforms.<id>.home_channel` in `config.yaml` — the live platform
//!    configuration the messaging status already reports,
//! 4. the profile `.env`: `<PLATFORM>_HOME_CHANNEL` (email:
//!    `EMAIL_HOME_ADDRESS`) as the chat id, with the optional
//!    `<VAR>_NAME` and `<VAR>_THREAD_ID` companions.
//!
//! Only the four destination fields ever leave this module; every other
//! key in those files (tokens, passwords, webhooks) is never copied into
//! a value, a response or a log line.
//!
//! # Board and mutation discipline
//!
//! `GET` opens a board only when `task_id` is given, so a malformed or
//! unknown `?board=` is an error only then. The write routes resolve the
//! configured destination *before* opening the board, so a platform with
//! no home channel changes nothing. A configured home whose platform
//! adapter is offline is still a valid destination: the subscription is
//! kept for delivery.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use hermes_kanban::now_unix;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{KResult, blocking, board_call, detail, path_params, query_params, storage_error};
use crate::dashboard_api::{DashboardState, profile_home, serving_profile_name};
use crate::dashboard_api_messaging::{
    platform_config, read_config_object, read_env_file, registry_platform_ids,
};

/// Full path of the home-channel listing.
const LIST_PATH: &str = "/api/plugins/kanban/home-channels";
/// Full path of the subscribe / unsubscribe pair.
const SUBSCRIBE_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/home-subscribe/{platform}";

/// Display name when a configured home carries none (Python's default).
const DEFAULT_HOME_NAME: &str = "Home";
/// The email adapter's home variable is an address, not a channel.
const EMAIL_PLATFORM: &str = "email";
const EMAIL_HOME_ENV_VAR: &str = "EMAIL_HOME_ADDRESS";
/// Suffixes of the optional companions of a home env variable.
const HOME_ENV_NAME_SUFFIX: &str = "_NAME";
const HOME_ENV_THREAD_SUFFIX: &str = "_THREAD_ID";
/// The legacy gateway configuration file, under the profile home.
const LEGACY_GATEWAY_FILE: &str = "gateway.json";

/// One configured home destination. Exactly these four fields are ever
/// serialized — no credential field exists to leak.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct HomeChannel {
    pub platform: String,
    pub chat_id: String,
    pub thread_id: String,
    pub name: String,
}

/// A config scalar as a trimmed string: strings and integers (YAML ids
/// such as `-100123` or `12345` arrive as numbers), nothing else.
fn scalar_text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(text) => Some(text.trim().to_owned()),
        Value::Number(number) if number.is_i64() || number.is_u64() => Some(number.to_string()),
        _ => None,
    }
}

/// A `home_channel` config value as a destination: the object form
/// (`chat_id` required and non-empty) or a bare non-empty string taken
/// as the chat id. Missing thread id → `""`; missing/blank name →
/// `"Home"`.
fn home_from_value(platform: &str, value: &Value) -> Option<HomeChannel> {
    let (chat_id, thread_id, name) = match value {
        Value::Object(map) => (
            scalar_text(map.get("chat_id")),
            scalar_text(map.get("thread_id")),
            scalar_text(map.get("name")),
        ),
        Value::String(_) => (scalar_text(Some(value)), None, None),
        _ => return None,
    };
    let chat_id = chat_id.filter(|id| !id.is_empty())?;
    Some(HomeChannel {
        platform: platform.to_owned(),
        chat_id,
        thread_id: thread_id.unwrap_or_default(),
        name: name
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| DEFAULT_HOME_NAME.to_owned()),
    })
}

/// Home destinations declared under `platforms.<id>.home_channel` of a
/// config-shaped map (`config.yaml`, its `gateway` overlay, or the
/// legacy `gateway.json`). Candidate ids are the registry's adapters
/// plus every key the config itself declares.
fn homes_from_config(config: &Map<String, Value>) -> BTreeMap<String, HomeChannel> {
    let declared = config
        .get("platforms")
        .and_then(Value::as_object)
        .map(|platforms| platforms.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    let mut homes = BTreeMap::new();
    for id in registry_platform_ids()
        .map(str::to_owned)
        .chain(declared)
        .filter(|id| !id.trim().is_empty())
    {
        if let Some(home) = platform_config(config, &id)
            .get("home_channel")
            .and_then(|value| home_from_value(&id, value))
        {
            homes.insert(id, home);
        }
    }
    homes
}

/// The `<PLATFORM>_HOME_CHANNEL` variable name for a platform (Python
/// `_HOME_CHANNEL_ENV_OVERRIDES`; email uses `EMAIL_HOME_ADDRESS`).
fn home_env_var(platform: &str) -> String {
    if platform == EMAIL_PLATFORM {
        return EMAIL_HOME_ENV_VAR.to_owned();
    }
    format!(
        "{}_HOME_CHANNEL",
        platform.to_ascii_uppercase().replace('-', "_")
    )
}

/// Home destinations from the profile's own `.env` map.
fn homes_from_env(env: &BTreeMap<String, String>) -> BTreeMap<String, HomeChannel> {
    let text = |key: &str| env.get(key).map(|v| v.trim().to_owned());
    let mut homes = BTreeMap::new();
    for id in registry_platform_ids() {
        let var = home_env_var(id);
        let Some(chat_id) = text(&var).filter(|v| !v.is_empty()) else {
            continue;
        };
        homes.insert(
            id.to_owned(),
            HomeChannel {
                platform: id.to_owned(),
                chat_id,
                thread_id: text(&format!("{var}{HOME_ENV_THREAD_SUFFIX}")).unwrap_or_default(),
                name: text(&format!("{var}{HOME_ENV_NAME_SUFFIX}"))
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| DEFAULT_HOME_NAME.to_owned()),
            },
        );
    }
    homes
}

/// The legacy `gateway.json`, when present. An unreadable or malformed
/// file is logged (path-free, content-free) and skipped; the layers
/// above it still apply.
fn read_legacy_gateway(home: &Path) -> Map<String, Value> {
    let path = home.join(LEGACY_GATEWAY_FILE);
    match std::fs::read_to_string(&path) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(map)) => map,
            Ok(_) => Map::new(),
            Err(error) => {
                eprintln!("hermes-agent dashboard: kanban home channels: gateway.json: {error}");
                Map::new()
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Map::new(),
        Err(error) => {
            eprintln!("hermes-agent dashboard: kanban home channels: gateway.json: {error}");
            Map::new()
        }
    }
}

/// Every configured home destination of the profile at `home`, sorted
/// by platform. Layer order and precedence: see the module docs. An
/// unparsable `config.yaml` is logged and its layers skipped — the
/// messaging status degrades the same way — so a broken file cannot
/// disclose or invent a destination.
pub(crate) fn configured_home_channels(home: &Path) -> Vec<HomeChannel> {
    let mut merged = homes_from_config(&read_legacy_gateway(home));
    match read_config_object(home) {
        Ok(config) => {
            if let Some(Value::Object(overlay)) = config.get("gateway") {
                merged.extend(homes_from_config(overlay));
            }
            merged.extend(homes_from_config(&config));
        }
        Err(_) => eprintln!(
            "hermes-agent dashboard: kanban home channels: config.yaml unreadable; \
             skipping its home channels"
        ),
    }
    merged.extend(homes_from_env(&read_env_file(home)));
    merged.into_values().collect()
}

/// The configured destinations of the serving profile, off the async loop.
async fn resolve_homes(state: DashboardState) -> KResult<Vec<HomeChannel>> {
    blocking(move || {
        let home = profile_home(&state, None)?;
        Ok(configured_home_channels(&home))
    })
    .await
}

/// The configured destination for `platform`, or the named 404 built by
/// `missing`.
async fn resolve_home(
    state: DashboardState,
    platform: &str,
    missing: impl FnOnce(&str) -> String,
) -> KResult<HomeChannel> {
    resolve_homes(state)
        .await?
        .into_iter()
        .find(|home| home.platform == platform)
        .ok_or_else(|| detail(StatusCode::NOT_FOUND, missing(platform)))
}

/// `?board=` on the write routes. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// `?task_id=&board=` on the listing. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct ListQuery {
    task_id: Option<String>,
    board: Option<String>,
}

/// A handler result as a response.
fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// `GET /api/plugins/kanban/home-channels`.
async fn get_home_channels(
    State(state): State<DashboardState>,
    query: Result<Query<ListQuery>, QueryRejection>,
) -> Response {
    respond(list_response(state, query).await)
}

async fn list_response(
    state: DashboardState,
    query: Result<Query<ListQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let channels = resolve_homes(state.clone()).await?;
    // The board is opened only when a task id asks about subscriptions.
    let subscribed: HashSet<(String, String, String)> =
        match query.task_id.filter(|id| !id.is_empty()) {
            None => HashSet::new(),
            Some(task_id) => {
                board_call(state, query.board, move |_board, db| {
                    db.list_notify_subs(Some(&task_id))
                        .map(|rows| {
                            rows.into_iter()
                                .map(|row| (row.platform, row.chat_id, row.thread_id))
                                .collect()
                        })
                        .map_err(storage_error)
                })
                .await?
            }
        };
    let rows: Vec<Value> = channels
        .into_iter()
        .map(|home| {
            let key = (
                home.platform.clone(),
                home.chat_id.clone(),
                home.thread_id.clone(),
            );
            json!({
                "platform": home.platform,
                "chat_id": home.chat_id,
                "thread_id": home.thread_id,
                "name": home.name,
                "subscribed": subscribed.contains(&key),
            })
        })
        .collect();
    Ok(json!({ "home_channels": rows }))
}

/// `POST /api/plugins/kanban/tasks/{task_id}/home-subscribe/{platform}`.
async fn subscribe_home(
    State(state): State<DashboardState>,
    path: Result<AxPath<(String, String)>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    respond(subscribe_response(state, path, query).await)
}

async fn subscribe_response(
    state: DashboardState,
    path: Result<AxPath<(String, String)>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let (task_id, platform) = path_params(path)?;
    let query = query_params(query)?;
    let channel = resolve_home(state.clone(), &platform, |platform| {
        format!(
            "No home channel configured for platform '{platform}'. Set one from the \
             messenger via /sethome, or configure gateway.platforms.{platform}.home_channel \
             in config.yaml."
        )
    })
    .await?;
    let profile = serving_profile_name(None);
    let task = task_id.clone();
    let target = channel.clone();
    board_call(state, query.board, move |_board, db| {
        let found = db
            .subscribe_home(
                &task,
                &target.platform,
                &target.chat_id,
                &target.thread_id,
                &profile,
                now_unix(),
            )
            .map_err(storage_error)?;
        if found {
            Ok(())
        } else {
            Err(detail(
                StatusCode::NOT_FOUND,
                format!("task {task} not found"),
            ))
        }
    })
    .await?;
    Ok(json!({ "ok": true, "task_id": task_id, "home_channel": channel }))
}

/// `DELETE /api/plugins/kanban/tasks/{task_id}/home-subscribe/{platform}`.
async fn unsubscribe_home(
    State(state): State<DashboardState>,
    path: Result<AxPath<(String, String)>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    respond(unsubscribe_response(state, path, query).await)
}

async fn unsubscribe_response(
    state: DashboardState,
    path: Result<AxPath<(String, String)>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let (task_id, platform) = path_params(path)?;
    let query = query_params(query)?;
    let channel = resolve_home(state.clone(), &platform, |platform| {
        format!("No home channel configured for platform '{platform}'.")
    })
    .await?;
    let task = task_id.clone();
    let target = channel.clone();
    // Idempotent: whether a row existed (or the task does) is not an error.
    board_call(state, query.board, move |_board, db| {
        db.unsubscribe_home(&task, &target.platform, &target.chat_id, &target.thread_id)
            .map(|_existed| ())
            .map_err(storage_error)
    })
    .await?;
    Ok(json!({ "ok": true, "task_id": task_id, "home_channel": channel }))
}

/// The home-channel routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(LIST_PATH, get(get_home_channels))
        .route(
            SUBSCRIBE_PATH,
            post(subscribe_home).delete(unsubscribe_home),
        )
}

#[cfg(test)]
mod tests {
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, now_unix};
    use serde_json::{Value, json};
    use std::path::Path;
    use std::sync::Arc;

    /// Fake credential values that must never appear in any response.
    const FAKE_CONFIG_TOKEN: &str = "cfg-token-FAKE-0123456789";
    const FAKE_ENV_TOKEN: &str = "xoxb-FAKE-env-secret-9876543210";

    async fn serve(home: &Path) -> String {
        let state: crate::dashboard_api::DashboardState =
            Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = crate::dashboard_api_kanban::routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/api/plugins/kanban")
    }

    async fn send(request: reqwest::RequestBuilder) -> (u16, Value, String) {
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let text = response.text().await.expect("body text");
        let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
        (status, body, text)
    }

    async fn get(base: &str, query: &str) -> (u16, Value, String) {
        send(reqwest::Client::new().get(format!("{base}/home-channels{query}"))).await
    }

    async fn subscribe(
        base: &str,
        task: &str,
        platform: &str,
        query: &str,
    ) -> (u16, Value, String) {
        send(reqwest::Client::new().post(format!(
            "{base}/tasks/{task}/home-subscribe/{platform}{query}"
        )))
        .await
    }

    async fn unsubscribe(
        base: &str,
        task: &str,
        platform: &str,
        query: &str,
    ) -> (u16, Value, String) {
        send(reqwest::Client::new().delete(format!(
            "{base}/tasks/{task}/home-subscribe/{platform}{query}"
        )))
        .await
    }

    fn write_fixture(home: &Path) {
        std::fs::write(
            home.join("config.yaml"),
            format!(
                "platforms:\n  telegram:\n    enabled: true\n    token: {FAKE_CONFIG_TOKEN}\n    \
                 home_channel:\n      platform: telegram\n      chat_id: \"111\"\n      name: Ops\n"
            ),
        )
        .expect("write config");
        std::fs::write(
            home.join(".env"),
            format!("SLACK_BOT_TOKEN={FAKE_ENV_TOKEN}\nSLACK_HOME_CHANNEL=C0123\n"),
        )
        .expect("write env");
    }

    fn home_json(platform: &str, chat: &str, name: &str) -> Value {
        json!({"platform": platform, "chat_id": chat, "thread_id": "", "name": name})
    }

    #[tokio::test]
    async fn configured_home_subscription_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_fixture(home);
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let task = db
            .create_task(
                &CreateTask {
                    title: "notify me".to_owned(),
                    ..CreateTask::default()
                },
                now_unix(),
            )
            .expect("create task")
            .id;
        let base = serve(home).await;

        // Listing: sorted by platform, normalized fields, no credentials,
        // and no board is opened without a task id (a malformed board
        // selector is therefore not an error here).
        let (status, body, text) = get(&base, "?board=not%20a%20slug!").await;
        assert_eq!(status, 200, "{text}");
        let slack = json!({"platform": "slack", "chat_id": "C0123", "thread_id": "",
                           "name": "Home", "subscribed": false});
        let telegram = json!({"platform": "telegram", "chat_id": "111", "thread_id": "",
                              "name": "Ops", "subscribed": false});
        assert_eq!(body, json!({"home_channels": [slack, telegram]}));
        for secret in [FAKE_CONFIG_TOKEN, FAKE_ENV_TOKEN] {
            assert!(!text.contains(secret), "credential leaked: {text}");
        }

        // With a task id: unknown task → all false; unknown board → 404.
        let (status, body, _) = get(&base, "?task_id=t_missing").await;
        assert_eq!(status, 200);
        assert!(
            body["home_channels"]
                .as_array()
                .expect("array")
                .iter()
                .all(|h| h["subscribed"] == json!(false))
        );
        let (status, _, _) = get(&base, &format!("?task_id={task}&board=nosuchboard")).await;
        assert_eq!(status, 404);

        // Subscribe twice: idempotent, one row, stamped with the serving profile.
        let expected = json!({"ok": true, "task_id": task,
                              "home_channel": home_json("telegram", "111", "Ops")});
        for _ in 0..2 {
            let (status, body, text) = subscribe(&base, &task, "telegram", "").await;
            assert_eq!(status, 200, "{text}");
            assert_eq!(body, expected);
            for secret in [FAKE_CONFIG_TOKEN, FAKE_ENV_TOKEN] {
                assert!(!text.contains(secret), "credential leaked: {text}");
            }
        }
        let rows = db.list_notify_subs(Some(&task)).expect("rows");
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(
            (
                rows[0].platform.as_str(),
                rows[0].chat_id.as_str(),
                rows[0].thread_id.as_str()
            ),
            ("telegram", "111", "")
        );
        assert_eq!(rows[0].notifier_profile.as_deref(), Some("default"));

        // The list reflects the flags for that task only.
        let (_, body, _) = get(&base, &format!("?task_id={task}")).await;
        assert_eq!(
            body["home_channels"],
            json!([
                {"platform": "slack", "chat_id": "C0123", "thread_id": "",
                 "name": "Home", "subscribed": false},
                {"platform": "telegram", "chat_id": "111", "thread_id": "",
                 "name": "Ops", "subscribed": true},
            ])
        );

        // Named 404s, resolved before any mutation.
        let (status, body, _) = subscribe(&base, &task, "matrix", "").await;
        assert_eq!(status, 404);
        assert_eq!(
            body["detail"],
            "No home channel configured for platform 'matrix'. Set one from the messenger via \
             /sethome, or configure gateway.platforms.matrix.home_channel in config.yaml."
        );
        let (status, body, _) = subscribe(&base, "t_missing", "slack", "").await;
        assert_eq!(status, 404);
        assert_eq!(body["detail"], "task t_missing not found");
        assert!(
            db.list_notify_subs(Some("t_missing"))
                .expect("rows")
                .is_empty()
        );
        let (status, _, _) = subscribe(&base, &task, "slack", "?board=nosuchboard").await;
        assert_eq!(status, 404);
        assert_eq!(db.list_notify_subs(Some(&task)).expect("rows").len(), 1);

        // Delete twice: idempotent; an absent task is fine too.
        for _ in 0..2 {
            let (status, body, _) = unsubscribe(&base, &task, "telegram", "").await;
            assert_eq!(status, 200);
            assert_eq!(body, expected);
        }
        assert!(db.list_notify_subs(Some(&task)).expect("rows").is_empty());
        let (status, body, _) = unsubscribe(&base, "t_missing", "slack", "").await;
        assert_eq!(status, 200);
        assert_eq!(
            body,
            json!({"ok": true, "task_id": "t_missing",
                   "home_channel": home_json("slack", "C0123", "Home")})
        );
        let (status, body, _) = unsubscribe(&base, &task, "matrix", "").await;
        assert_eq!(status, 404);
        assert_eq!(
            body["detail"],
            "No home channel configured for platform 'matrix'."
        );
    }

    #[test]
    fn configured_home_layers_merge_by_precedence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Lowest layer: legacy gateway.json (telegram, discord, signal).
        std::fs::write(
            home.join("gateway.json"),
            r#"{"platforms": {
                "telegram": {"token": "legacy-FAKE", "home_channel": {"chat_id": "1", "name": "Legacy"}},
                "discord": {"home_channel": {"chat_id": 2}},
                "signal": {"home_channel": {"chat_id": "   "}}
            }}"#,
        )
        .expect("write gateway.json");
        // Overlay (telegram, discord) then live platforms (telegram).
        std::fs::write(
            home.join("config.yaml"),
            "gateway:\n  platforms:\n    telegram:\n      home_channel:\n        chat_id: \"10\"\n    \
             discord:\n      home_channel:\n        chat_id: 20\n        thread_id: 7\n        name: \"\"\n\
             platforms:\n  telegram:\n    home_channel:\n      chat_id: \"100\"\n      thread_id: \"5\"\n      name: Live\n",
        )
        .expect("write config");
        // Env wins: email uses EMAIL_HOME_ADDRESS; discord replaced whole.
        std::fs::write(
            home.join(".env"),
            "EMAIL_HOME_ADDRESS=ops@example.invalid\nEMAIL_HOME_ADDRESS_NAME=Ops mail\n\
             DISCORD_HOME_CHANNEL=999\nDISCORD_HOME_CHANNEL_THREAD_ID=3\nSMS_HOME_CHANNEL=\n",
        )
        .expect("write env");

        let homes = super::configured_home_channels(home);
        let summary: Vec<(&str, &str, &str, &str)> = homes
            .iter()
            .map(|h| {
                (
                    h.platform.as_str(),
                    h.chat_id.as_str(),
                    h.thread_id.as_str(),
                    h.name.as_str(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("discord", "999", "3", "Home"),
                ("email", "ops@example.invalid", "", "Ops mail"),
                ("telegram", "100", "5", "Live"),
            ]
        );
    }
}
