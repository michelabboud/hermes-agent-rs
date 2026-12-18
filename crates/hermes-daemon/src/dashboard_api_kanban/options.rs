//! Workflow and curated model options (K20): `GET /workflow` and
//! `GET /model-options`.
//!
//! Both are read-only and offline. The workflow route describes the
//! board's UI affordances; the model-options route feeds the card
//! editor's model pickers from the profile's own configuration and the
//! built-in curated lists, and never contacts a provider.
//!
//! # Workflow
//!
//! The workflow is the board's static presentation contract: the eight
//! columns in rendering order, an icon glyph and a drag-target flag per
//! column, the manual moves a person may attempt from each status, and
//! the name of the archived pseudo-status. It defines **affordances
//! only**. The kernel's transition guards (`dashboard_drag`, the PATCH
//! status handlers) still decide every move, and may refuse or resolve
//! it differently: dropping a card on `review` or `todo` from a gated
//! state, for example, can land on `ready` there.
//!
//! # Model options
//!
//! `GET /model-options` is the dashboard picker's inventory
//! ([`crate::dashboard_api::curated_model_inventory_at`]) in pure
//! curated mode: configured providers plus the effective provider with
//! its configured model, bare model ids only. It deliberately does not
//! probe the live or custom catalogs the full dashboard picker uses, so
//! a configured `model.base_url` is never dereferenced and no
//! credential or endpoint appears in the response. Any failure answers
//! `{"providers":[]}` and the editor falls back to free text. The
//! dashboard token guard (K01) refuses a tokenless GET with 401.

use std::collections::BTreeMap;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Value, json};

use crate::dashboard_api::{DashboardState, curated_model_inventory_at, profile_home};

/// Full path of the workflow read.
const WORKFLOW_PATH: &str = "/api/plugins/kanban/workflow";
/// Full path of the curated model options read.
const MODEL_OPTIONS_PATH: &str = "/api/plugins/kanban/model-options";

/// The pseudo-status archived cards are filed under; it is not a column.
const ARCHIVED_STATUS: &str = "archived";

/// One board column of the workflow.
struct WorkflowColumn {
    /// Kernel status the column shows.
    key: &'static str,
    /// Column heading.
    label: &'static str,
    /// Heading glyph.
    icon: &'static str,
    /// Whether a card may be dropped on the column. `running` is the
    /// dispatcher's: the PATCH status handler refuses it outright.
    drag_target: bool,
}

/// The eight columns, in the order the board route renders them.
const WORKFLOW_COLUMNS: [WorkflowColumn; 8] = [
    WorkflowColumn {
        key: "triage",
        label: "Triage",
        icon: "\u{25c7}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "todo",
        label: "To do",
        icon: "\u{25cb}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "scheduled",
        label: "Scheduled",
        icon: "\u{25f7}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "ready",
        label: "Ready",
        icon: "\u{25c9}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "running",
        label: "Running",
        icon: "\u{25b6}",
        drag_target: false,
    },
    WorkflowColumn {
        key: "blocked",
        label: "Blocked",
        icon: "\u{2298}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "review",
        label: "Review",
        icon: "\u{25ce}",
        drag_target: true,
    },
    WorkflowColumn {
        key: "done",
        label: "Done",
        icon: "\u{2713}",
        drag_target: true,
    },
];

/// The workflow document. `manual` maps every column status to the
/// sorted statuses a person may attempt to move its cards to: every
/// drag-target column but the card's own.
fn workflow_json() -> Value {
    let columns: Vec<Value> = WORKFLOW_COLUMNS
        .iter()
        .map(|column| {
            json!({
                "key": column.key,
                "label": column.label,
                "icon": column.icon,
                "drag_target": column.drag_target,
            })
        })
        .collect();
    let manual: BTreeMap<&str, Vec<&str>> = WORKFLOW_COLUMNS
        .iter()
        .map(|source| {
            let mut targets: Vec<&str> = WORKFLOW_COLUMNS
                .iter()
                .filter(|target| target.drag_target && target.key != source.key)
                .map(|target| target.key)
                .collect();
            targets.sort_unstable();
            (source.key, targets)
        })
        .collect();
    json!({
        "columns": columns,
        "manual": manual,
        "archived": ARCHIVED_STATUS,
    })
}

/// `GET /workflow`: the static workflow; no query, no body, no I/O.
async fn get_workflow() -> Response {
    Json(workflow_json()).into_response()
}

/// The empty model inventory every failure degrades to.
fn no_providers() -> Response {
    Json(json!({ "providers": [] })).into_response()
}

/// `GET /model-options`: curated, offline model ids per configured
/// provider. Never fails: an unreadable profile, an unreadable config
/// or a failed blocking task answers an empty inventory (logged), so
/// the editor keeps working with free text.
async fn get_model_options(State(state): State<DashboardState>) -> Response {
    let home = match profile_home(&state, None) {
        Ok(home) => home,
        Err(response) => {
            eprintln!(
                "hermes-agent dashboard: kanban model options: serving profile unavailable ({})",
                response.status()
            );
            return no_providers();
        }
    };
    let inventory = tokio::task::spawn_blocking(move || curated_model_inventory_at(&home)).await;
    match inventory {
        Ok(Ok(rows)) => {
            let providers: Vec<Value> = rows
                .into_iter()
                .map(|row| {
                    json!({
                        "slug": row.slug,
                        "label": row.label,
                        "models": row.models,
                    })
                })
                .collect();
            Json(json!({ "providers": providers })).into_response()
        }
        Ok(Err(reason)) => {
            eprintln!("hermes-agent dashboard: kanban model options unavailable: {reason}");
            no_providers()
        }
        Err(join_error) => {
            eprintln!("hermes-agent dashboard: kanban model options task failed: {join_error}");
            no_providers()
        }
    }
}

/// Every route of this group, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(WORKFLOW_PATH, get(get_workflow))
        .route(MODEL_OPTIONS_PATH, get(get_model_options))
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use crate::state::RuntimeState;

    /// Fake credential values that must never appear in any response.
    const FAKE_ANTHROPIC_KEY: &str = "sk-ant-FAKE-0123456789abcdef";
    const FAKE_OPENAI_KEY: &str = "sk-FAKE-openai-9876543210";
    const FAKE_OPENROUTER_KEY: &str = "sk-or-FAKE-5555555555";

    /// The eight board columns, in rendering order (the kernel status
    /// set the board route splits cards into).
    const COLUMN_KEYS: [&str; 8] = [
        "triage",
        "todo",
        "scheduled",
        "ready",
        "running",
        "blocked",
        "review",
        "done",
    ];

    struct Dashboard {
        base: String,
        token: String,
        client: reqwest::Client,
    }

    impl Dashboard {
        /// Serve the full dashboard router (token guard included) over `home`.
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
                base: format!("http://{addr}/api/plugins/kanban"),
                token,
                client: reqwest::Client::new(),
            }
        }

        async fn get(&self, path: &str, authed: bool) -> (u16, Value, String) {
            let mut request = self.client.get(format!("{}{path}", self.base));
            if authed {
                request = request.bearer_auth(&self.token);
            }
            let response = request.send().await.expect("transport");
            let status = response.status().as_u16();
            let text = response.text().await.expect("body text");
            let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
            (status, body, text)
        }
    }

    fn providers_of(body: &Value) -> Vec<(String, String, Vec<String>)> {
        body["providers"]
            .as_array()
            .expect("providers array")
            .iter()
            .map(|p| {
                (
                    p["slug"].as_str().expect("slug").to_owned(),
                    p["label"].as_str().expect("label").to_owned(),
                    p["models"]
                        .as_array()
                        .expect("models array")
                        .iter()
                        .map(|m| m.as_str().expect("bare id string").to_owned())
                        .collect(),
                )
            })
            .collect()
    }

    fn sorted(values: &[Value]) -> bool {
        let strings: Vec<&str> = values.iter().filter_map(Value::as_str).collect();
        strings.len() == values.len() && strings.windows(2).all(|w| w[0] < w[1])
    }

    /// A loopback listener that records whether anything ever connects.
    struct Canary {
        listener: TcpListener,
        url: String,
    }

    impl Canary {
        fn new() -> Canary {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind canary");
            listener.set_nonblocking(true).expect("nonblocking");
            let port = listener.local_addr().expect("addr").port();
            Canary {
                listener,
                url: format!("http://127.0.0.1:{port}/v1"),
            }
        }

        fn was_contacted(&self) -> bool {
            match self.listener.accept() {
                Ok(_) => true,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
                Err(e) => panic!("canary accept failed: {e}"),
            }
        }
    }

    #[tokio::test]
    async fn kanban_workflow_and_options_are_offline() {
        // ---- workflow: eight columns, UI affordances only ----------------
        let quiet = tempfile::tempdir().expect("tempdir");
        let dash = Dashboard::serve(quiet.path()).await;
        let (status, workflow, _) = dash.get("/workflow?ignored=1", false).await;
        assert_eq!(status, 200, "{workflow}");
        let columns = workflow["columns"].as_array().expect("columns");
        let keys: Vec<&str> = columns
            .iter()
            .map(|c| c["key"].as_str().expect("key"))
            .collect();
        assert_eq!(keys, COLUMN_KEYS);
        for column in columns {
            let object = column.as_object().expect("column object");
            let mut fields: Vec<&str> = object.keys().map(String::as_str).collect();
            fields.sort_unstable();
            assert_eq!(fields, ["drag_target", "icon", "key", "label"], "{column}");
            assert!(!column["label"].as_str().expect("label").is_empty());
            assert!(!column["icon"].as_str().expect("icon").is_empty());
            assert!(column["drag_target"].is_boolean());
        }
        // A running card is claimed by the dispatcher, never dropped on.
        let drag: Vec<(&str, bool)> = columns
            .iter()
            .map(|c| {
                (
                    c["key"].as_str().expect("key"),
                    c["drag_target"].as_bool().expect("bool"),
                )
            })
            .collect();
        assert!(drag.contains(&("running", false)), "{drag:?}");
        assert!(drag.contains(&("ready", true)), "{drag:?}");
        assert!(drag.contains(&("todo", true)), "{drag:?}");
        assert_eq!(workflow["archived"], "archived");
        let manual = workflow["manual"].as_object().expect("manual");
        assert_eq!(manual.len(), COLUMN_KEYS.len());
        for (source, targets) in manual {
            let targets = targets.as_array().expect("target array");
            assert!(sorted(targets), "{source}: {targets:?} must be sorted");
            for target in targets {
                let target = target.as_str().expect("target");
                assert_ne!(target, source, "a status is not its own manual move");
                assert!(
                    drag.contains(&(target, true)),
                    "{source} -> {target} must land on a drag target"
                );
            }
        }
        assert_eq!(
            manual["review"],
            json!(["blocked", "done", "ready", "scheduled", "todo", "triage"])
        );
        assert_eq!(
            manual["running"],
            json!([
                "blocked",
                "done",
                "ready",
                "review",
                "scheduled",
                "todo",
                "triage"
            ])
        );
        let mut top_level: Vec<&str> = workflow
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        top_level.sort_unstable();
        assert_eq!(top_level, ["archived", "columns", "manual"]);

        // ---- model options: unauthenticated is refused --------------------
        let (status, _, _) = dash.get("/model-options", false).await;
        assert_eq!(status, 401);
        let (status, _, _) = dash.get("/model-options?x=1", false).await;
        assert_eq!(status, 401);
        // The sibling workflow read keeps the open-GET rule of its peers.
        let (status, _, _) = dash.get("/workflow", true).await;
        assert_eq!(status, 200);

        // ---- a custom provider and a provider with no models --------------
        let canary = Canary::new();
        let custom = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            custom.path().join("config.yaml"),
            format!(
                "model:\n  provider: acme-gateway\n  default: acme-gateway/team-model-1\n  \
                 base_url: {}\n",
                canary.url
            ),
        )
        .expect("write config");
        std::fs::write(
            custom.path().join(".env"),
            format!(
                "ANTHROPIC_API_KEY={FAKE_ANTHROPIC_KEY}\nOPENROUTER_API_KEY={FAKE_OPENROUTER_KEY}\n"
            ),
        )
        .expect("write env");
        let dash = Dashboard::serve(custom.path()).await;
        let (status, body, text) = dash.get("/model-options", true).await;
        assert_eq!(status, 200, "{text}");
        let providers = providers_of(&body);
        let slugs: Vec<&str> = providers.iter().map(|p| p.0.as_str()).collect();
        let acme = providers
            .iter()
            .find(|p| p.0 == "acme-gateway")
            .expect("custom provider listed");
        assert_eq!(acme.1, "acme-gateway");
        assert_eq!(acme.2, ["team-model-1"], "custom model comes from config");
        let anthropic = providers
            .iter()
            .find(|p| p.0 == "anthropic")
            .expect("configured anthropic listed");
        let curated: Vec<String> = hermes_llm::ANTHROPIC_CURATED_MODELS
            .iter()
            .map(|id| (*id).to_owned())
            .collect();
        assert_eq!(anthropic.2, curated, "bare curated ids");
        // Configured but with no known models: omitted, never an empty row.
        assert!(!slugs.contains(&"openrouter"), "{slugs:?}");
        assert!(providers.iter().all(|p| !p.2.is_empty()), "{providers:?}");
        // Canonical order: registry providers first, then the effective one.
        let position = |slug: &str| slugs.iter().position(|s| *s == slug).expect(slug);
        assert!(
            position("anthropic") < position("acme-gateway"),
            "{slugs:?}"
        );
        for secret in [FAKE_ANTHROPIC_KEY, FAKE_OPENROUTER_KEY, canary.url.as_str()] {
            assert!(!text.contains(secret), "response leaked {secret}");
        }
        assert!(!canary.was_contacted(), "custom endpoint was contacted");

        // ---- a keyed OpenAI route with a dead custom URL is never dialed ---
        let keyed = tempfile::tempdir().expect("tempdir");
        let openai_canary = Canary::new();
        std::fs::write(
            keyed.path().join("config.yaml"),
            format!(
                "model:\n  provider: openai\n  default: gpt-4o\n  base_url: {}\n",
                openai_canary.url
            ),
        )
        .expect("write config");
        std::fs::write(
            keyed.path().join(".env"),
            format!("OPENAI_API_KEY={FAKE_OPENAI_KEY}\n"),
        )
        .expect("write env");
        let dash = Dashboard::serve(keyed.path()).await;
        let (status, body, text) = dash.get("/model-options", true).await;
        assert_eq!(status, 200, "{text}");
        let providers = providers_of(&body);
        let openai = providers
            .iter()
            .find(|p| p.0 == "openai")
            .expect("openai listed");
        let curated: Vec<String> = hermes_llm::OPENAI_CURATED_MODELS
            .iter()
            .map(|(id, _)| (*id).to_owned())
            .collect();
        assert_eq!(openai.2, curated);
        for secret in [FAKE_OPENAI_KEY, openai_canary.url.as_str()] {
            assert!(!text.contains(secret), "response leaked {secret}");
        }
        assert!(!openai_canary.was_contacted(), "keyed route was contacted");

        // ---- failure degrades to free text, with a 200 ---------------------
        let broken = tempfile::tempdir().expect("tempdir");
        std::fs::write(broken.path().join("config.yaml"), "model: [unclosed\n")
            .expect("write config");
        let dash = Dashboard::serve(broken.path()).await;
        let (status, body, text) = dash.get("/model-options", true).await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(body, json!({ "providers": [] }));
    }
}
