//! Kanban orchestration settings (K22): `GET` and `PUT`
//! `/api/plugins/kanban/orchestration`.
//!
//! Four keys under the `kanban` mapping of the serving profile's
//! `config.yaml` steer how the board hands work out:
//!
//! * `orchestrator_profile` — the profile that decomposes triage cards;
//! * `default_assignee` — the profile a card is assigned to when the
//!   creator names none;
//! * `auto_decompose` / `auto_promote_children` — booleans, both on by
//!   default.
//!
//! An explicit profile of `""` means "follow the active profile", and the
//! response carries both the explicit value and the value it resolves to.
//! Nothing here opens a board database.
//!
//! # Writes
//!
//! `PUT` is validate-then-write. Under the same config write lock that
//! `PUT /api/config` takes, the handler re-reads `config.yaml`, checks
//! **every** supplied profile name against the real profile directories,
//! and only then edits the `kanban` mapping and publishes the file with
//! the shared atomic writer. A request that names an unknown profile
//! therefore changes nothing, even when a sibling field in the same
//! request is valid. Unrelated config keys are carried through untouched.
//!
//! # Failure shape
//!
//! Details are fixed strings (`failed to load config`,
//! `failed to save config`); the underlying cause (a path, a parser
//! message) goes to the daemon log, never to the client. The response
//! holds only these seven fields, so no other config value can leak.

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{KResult, blocking, detail, json_body};
use crate::dashboard_api::{
    DashboardState, active_profile_name, profile_names, read_config_file, root_of,
    write_config_file_locked,
};

/// Full path of the settings resource.
const ORCHESTRATION_PATH: &str = "/api/plugins/kanban/orchestration";

/// Config key holding the kanban mapping.
const KANBAN_KEY: &str = "kanban";
/// Key of the decomposing profile.
const ORCHESTRATOR_PROFILE_KEY: &str = "orchestrator_profile";
/// Key of the default card assignee.
const DEFAULT_ASSIGNEE_KEY: &str = "default_assignee";
/// Key of the auto-decompose switch.
const AUTO_DECOMPOSE_KEY: &str = "auto_decompose";
/// Key of the auto-promote switch.
const AUTO_PROMOTE_CHILDREN_KEY: &str = "auto_promote_children";

/// Both switches are on until someone turns them off.
const DEFAULT_AUTO_DECOMPOSE: bool = true;
const DEFAULT_AUTO_PROMOTE_CHILDREN: bool = true;

/// Detail for a config that could not be read or parsed.
const LOAD_FAILED_DETAIL: &str = "failed to load config";
/// Detail for a config that could not be written.
const SAVE_FAILED_DETAIL: &str = "failed to save config";

/// Body of `PUT /orchestration`. Every field is optional: an absent or
/// `null` field is left untouched, `""` clears a profile.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct OrchestrationSettingsBody {
    pub(crate) orchestrator_profile: Option<String>,
    pub(crate) default_assignee: Option<String>,
    pub(crate) auto_decompose: Option<bool>,
    pub(crate) auto_promote_children: Option<bool>,
}

impl OrchestrationSettingsBody {
    /// True when the request changes nothing.
    fn is_empty(&self) -> bool {
        self.orchestrator_profile.is_none()
            && self.default_assignee.is_none()
            && self.auto_decompose.is_none()
            && self.auto_promote_children.is_none()
    }
}

/// Scrubbed 500: log the cause, tell the client only `message`.
fn failure(message: &'static str, context: &str, cause: &dyn std::fmt::Display) -> Response {
    eprintln!("hermes-agent dashboard: kanban orchestration ({context}): {cause}");
    detail(StatusCode::INTERNAL_SERVER_ERROR, message)
}

/// The profile's config, or the scrubbed `failed to load config`.
fn load_config(home: &std::path::Path) -> KResult<Value> {
    read_config_file(home).map_err(|refusal| {
        failure(
            LOAD_FAILED_DETAIL,
            "read config.yaml",
            &format_args!("status {}", refusal.status()),
        )
    })
}

/// An explicit profile string from the `kanban` mapping: trimmed, `""`
/// when absent or not a string.
fn explicit_profile(kanban: Option<&Map<String, Value>>, key: &str) -> String {
    kanban
        .and_then(|section| section.get(key))
        .and_then(Value::as_str)
        .map(|text| text.trim().to_owned())
        .unwrap_or_default()
}

/// A switch from the `kanban` mapping; absent or non-boolean reads as
/// the default.
fn switch(kanban: Option<&Map<String, Value>>, key: &str, default: bool) -> bool {
    kanban
        .and_then(|section| section.get(key))
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

/// The response payload for `config`, read without side effects. A
/// missing or non-mapping `kanban` value reads as all defaults.
fn settings_payload(config: &Value, active: &str) -> Value {
    let kanban = config.get(KANBAN_KEY).and_then(Value::as_object);
    let orchestrator = explicit_profile(kanban, ORCHESTRATOR_PROFILE_KEY);
    let assignee = explicit_profile(kanban, DEFAULT_ASSIGNEE_KEY);
    let resolve = |explicit: &str| {
        if explicit.is_empty() {
            active.to_owned()
        } else {
            explicit.to_owned()
        }
    };
    json!({
        "orchestrator_profile": orchestrator,
        "default_assignee": assignee,
        "auto_decompose": switch(kanban, AUTO_DECOMPOSE_KEY, DEFAULT_AUTO_DECOMPOSE),
        "auto_promote_children": switch(
            kanban,
            AUTO_PROMOTE_CHILDREN_KEY,
            DEFAULT_AUTO_PROMOTE_CHILDREN,
        ),
        "resolved_orchestrator_profile": resolve(&orchestrator),
        "resolved_default_assignee": resolve(&assignee),
        "active_profile": active,
    })
}

/// Trim a supplied profile name and require it to be `""` (clear) or an
/// existing profile. `Err` is the finished 400.
fn validated_profile(raw: &str, known: &[String]) -> KResult<String> {
    let name = raw.trim();
    if name.is_empty() || known.iter().any(|known_name| known_name == name) {
        Ok(name.to_owned())
    } else {
        Err(detail(
            StatusCode::BAD_REQUEST,
            format!("profile '{name}' does not exist"),
        ))
    }
}

/// `GET /orchestration`: the settings of the serving profile.
async fn get_orchestration(State(state): State<DashboardState>) -> Response {
    let result = blocking(move || {
        let home = root_of(&state);
        let config = load_config(&home)?;
        Ok(settings_payload(&config, &active_profile_name(&home)))
    })
    .await;
    match result {
        Ok(payload) => Json(payload).into_response(),
        Err(response) => response,
    }
}

/// `PUT /orchestration`: validate every supplied profile, then edit the
/// `kanban` mapping and publish the config — all under one config write
/// lock. Returns the same payload as `GET`.
async fn put_orchestration(
    State(state): State<DashboardState>,
    body: Result<Json<OrchestrationSettingsBody>, JsonRejection>,
) -> Response {
    let body = match json_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let result = blocking(move || apply_settings(&state, body)).await;
    match result {
        Ok(payload) => Json(payload).into_response(),
        Err(response) => response,
    }
}

/// The locked read-validate-modify-write of `PUT`.
fn apply_settings(state: &DashboardState, body: OrchestrationSettingsBody) -> KResult<Value> {
    let home = root_of(state);
    // The same per-home lock `PUT /api/config` holds, kept across the
    // read, the validation and the write so no other writer's edit is
    // lost and no validation result goes stale.
    let _lock = hermes_config::ConfigWriteLock::acquire(&home)
        .map_err(|e| failure(SAVE_FAILED_DETAIL, "config write lock", &e))?;
    let mut config = load_config(&home)?;
    let active = active_profile_name(&home);
    if body.is_empty() {
        return Ok(settings_payload(&config, &active));
    }

    // Validate everything before the first change, so a bad name leaves
    // both memory and disk as they were.
    let known = profile_names(&home);
    let orchestrator = body
        .orchestrator_profile
        .as_deref()
        .map(|raw| validated_profile(raw, &known))
        .transpose()?;
    let assignee = body
        .default_assignee
        .as_deref()
        .map(|raw| validated_profile(raw, &known))
        .transpose()?;

    let Some(top) = config.as_object_mut() else {
        return Err(failure(
            LOAD_FAILED_DETAIL,
            "config.yaml shape",
            &"top level is not a mapping",
        ));
    };
    let section = top
        .entry(KANBAN_KEY.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !section.is_object() {
        // Upstream replaces a non-mapping `kanban` value on an explicit
        // write; a read never does.
        *section = Value::Object(Map::new());
    }
    let Some(kanban) = section.as_object_mut() else {
        return Err(failure(
            SAVE_FAILED_DETAIL,
            "kanban section",
            &"not a mapping after replacement",
        ));
    };
    if let Some(name) = orchestrator {
        kanban.insert(ORCHESTRATOR_PROFILE_KEY.to_owned(), Value::String(name));
    }
    if let Some(name) = assignee {
        kanban.insert(DEFAULT_ASSIGNEE_KEY.to_owned(), Value::String(name));
    }
    if let Some(flag) = body.auto_decompose {
        kanban.insert(AUTO_DECOMPOSE_KEY.to_owned(), Value::Bool(flag));
    }
    if let Some(flag) = body.auto_promote_children {
        kanban.insert(AUTO_PROMOTE_CHILDREN_KEY.to_owned(), Value::Bool(flag));
    }

    write_config_file_locked(&home, &config).map_err(|refusal| {
        failure(
            SAVE_FAILED_DETAIL,
            "write config.yaml",
            &format_args!("status {}", refusal.status()),
        )
    })?;
    Ok(settings_payload(&config, &active))
}

/// Routes of this module, merged into the kanban router.
pub fn routes() -> Router<DashboardState> {
    Router::new().route(
        ORCHESTRATION_PATH,
        get(get_orchestration).put(put_orchestration),
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use crate::state::RuntimeState;

    /// Fake credential that must never appear in any response.
    const FAKE_KEY: &str = "sk-FAKE-orchestration-515151";

    struct Dashboard {
        url: String,
        token: String,
        client: reqwest::Client,
    }

    impl Dashboard {
        async fn serve(home: &Path) -> Dashboard {
            let state = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
            let token = state.dashboard_session_token().to_owned();
            let app = crate::http::dashboard_router(state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Dashboard {
                url: format!("http://{addr}/api/plugins/kanban/orchestration"),
                token,
                client: reqwest::Client::new(),
            }
        }

        async fn finish(request: reqwest::RequestBuilder) -> (u16, Value, String) {
            let response = request.send().await.expect("transport");
            let status = response.status().as_u16();
            let text = response.text().await.expect("body text");
            let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
            (status, body, text)
        }

        async fn get(&self) -> (u16, Value, String) {
            Self::finish(self.client.get(&self.url).bearer_auth(&self.token)).await
        }

        async fn put(&self, body: &Value) -> (u16, Value, String) {
            Self::finish(
                self.client
                    .put(&self.url)
                    .bearer_auth(&self.token)
                    .json(body),
            )
            .await
        }
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, text).expect("write fixture");
    }

    fn read_yaml(path: &Path) -> Value {
        hermes_yaml::parse_yaml_to_value(&std::fs::read_to_string(path).expect("read yaml"))
            .expect("parse yaml")
    }

    /// Home with profiles `alpha` and `beta` and no config file at all.
    fn fixture() -> tempfile::TempDir {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(home.path().join("profiles/alpha")).expect("alpha");
        std::fs::create_dir_all(home.path().join("profiles/beta")).expect("beta");
        home
    }

    #[tokio::test]
    async fn kanban_orchestration_validates_before_write() {
        let home = fixture();
        let root = home.path();
        let config_path = root.join("config.yaml");
        let dash = Dashboard::serve(root).await;

        // Defaults on an empty (absent) config; resolved = default profile.
        let (status, body, _) = dash.get().await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({
                "orchestrator_profile": "",
                "default_assignee": "",
                "auto_decompose": true,
                "auto_promote_children": true,
                "resolved_orchestrator_profile": "default",
                "resolved_default_assignee": "default",
                "active_profile": "default",
            })
        );
        assert!(!config_path.exists(), "GET must not create the config");

        // Seed unrelated keys (one holding a fake secret) plus a sibling
        // `kanban` key, and make `alpha` the active profile.
        write(
            &config_path,
            &format!(
                "model:\n  default: m1\napi_keys:\n  openai: {FAKE_KEY}\n\
                 kanban:\n  dispatch_in_gateway: false\n"
            ),
        );
        write(&root.join("active_profile"), "alpha\n");

        // One edited bool persists; everything else is kept.
        let (status, body, text) = dash.put(&json!({ "auto_decompose": false })).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["auto_decompose"], false);
        assert_eq!(body["auto_promote_children"], true);
        assert_eq!(body["orchestrator_profile"], "");
        assert_eq!(body["resolved_orchestrator_profile"], "alpha");
        assert_eq!(body["resolved_default_assignee"], "alpha");
        assert_eq!(body["active_profile"], "alpha");
        assert!(!text.contains(FAKE_KEY), "credential leaked: {text}");
        let saved = read_yaml(&config_path);
        assert_eq!(saved["kanban"]["auto_decompose"], false);
        assert_eq!(saved["kanban"]["dispatch_in_gateway"], false);
        assert_eq!(saved["model"]["default"], "m1");
        assert_eq!(saved["api_keys"]["openai"], FAKE_KEY);
        let (_, reread, _) = dash.get().await;
        assert_eq!(reread, body, "GET reflects the PUT payload");

        // Explicit profiles are trimmed and resolve to themselves.
        let (status, body, _) = dash
            .put(&json!({ "orchestrator_profile": "  beta ", "default_assignee": "default" }))
            .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["orchestrator_profile"], "beta");
        assert_eq!(body["default_assignee"], "default");
        assert_eq!(body["resolved_orchestrator_profile"], "beta");
        assert_eq!(body["resolved_default_assignee"], "default");
        assert_eq!(body["auto_decompose"], false, "untouched field survives");

        // Invalid profile next to a valid sibling field: 400 and the file
        // is byte-identical afterwards, whichever profile field is bad.
        let before = std::fs::read(&config_path).expect("read before");
        for body in [
            json!({ "orchestrator_profile": "ghost", "auto_promote_children": false }),
            json!({ "default_assignee": "ghost", "auto_promote_children": false }),
            json!({
                "orchestrator_profile": "alpha",
                "default_assignee": "ghost",
                "auto_decompose": true,
            }),
        ] {
            let (status, response, text) = dash.put(&body).await;
            assert_eq!(status, 400, "{response}");
            assert_eq!(response["detail"], "profile 'ghost' does not exist");
            assert!(!text.contains(FAKE_KEY));
            assert_eq!(
                std::fs::read(&config_path).expect("read after"),
                before,
                "rejected PUT {body} must leave the config byte-identical"
            );
        }

        // Empty string clears an explicit name; null leaves it alone.
        let (status, body, _) = dash
            .put(&json!({ "orchestrator_profile": null, "default_assignee": "" }))
            .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["orchestrator_profile"], "beta", "null is untouched");
        assert_eq!(body["default_assignee"], "");
        assert_eq!(body["resolved_default_assignee"], "alpha");
        let (status, body, _) = dash.put(&json!({ "orchestrator_profile": "" })).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["orchestrator_profile"], "");
        assert_eq!(body["resolved_orchestrator_profile"], "alpha");

        // Unrelated keys survived every write above.
        let saved = read_yaml(&config_path);
        assert_eq!(saved["kanban"]["dispatch_in_gateway"], false);
        assert_eq!(saved["model"]["default"], "m1");
        assert_eq!(saved["api_keys"]["openai"], FAKE_KEY);

        // A non-mapping `kanban` value reads as defaults and is replaced
        // only by an explicit PUT.
        write(&config_path, "model:\n  default: m1\nkanban: nonsense\n");
        let (status, body, _) = dash.get().await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["auto_decompose"], true);
        assert_eq!(
            read_yaml(&config_path)["kanban"],
            "nonsense",
            "GET must not rewrite"
        );
        let (status, body, _) = dash.put(&json!({ "auto_promote_children": false })).await;
        assert_eq!(status, 200, "{body}");
        let saved = read_yaml(&config_path);
        assert_eq!(saved["kanban"], json!({ "auto_promote_children": false }));
        assert_eq!(saved["model"]["default"], "m1");

        // A corrupt config is a scrubbed 500 for both verbs, untouched.
        write(&config_path, "model: [unclosed\n  - : :\n");
        let corrupt = std::fs::read(&config_path).expect("read corrupt");
        let (status, body, text) = dash.get().await;
        assert_eq!(status, 500, "{body}");
        assert_eq!(body["detail"], "failed to load config");
        assert!(!text.contains(root.to_str().expect("utf8 root")));
        let (status, body, _) = dash.put(&json!({ "auto_decompose": true })).await;
        assert_eq!(status, 500, "{body}");
        assert_eq!(body["detail"], "failed to load config");
        assert_eq!(std::fs::read(&config_path).expect("read"), corrupt);
    }
}
