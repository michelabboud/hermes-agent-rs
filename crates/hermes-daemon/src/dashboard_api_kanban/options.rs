//! Workflow and curated model option routes (K20).

use axum::Router;

use crate::dashboard_api::DashboardState;

pub fn routes() -> Router<DashboardState> {
    Router::new()
}

#[cfg(test)]
mod tests {
    use crate::http::dashboard_router;
    use crate::state::RuntimeState;
    use serde_json::{Value, json};
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::Arc;

    /// Fake credential that must never appear in any response.
    const FAKE_KEY: &str = "sk-ant-FAKE-k20-0123456789abcdef";

    struct Served {
        base: String,
        token: String,
    }

    /// Serve the full guarded dashboard router for one profile home.
    async fn serve(home: &Path) -> Served {
        let state = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let token = state.dashboard_session_token().to_owned();
        let app = dashboard_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Served {
            base: format!("http://{addr}/api/plugins/kanban"),
            token,
        }
    }

    async fn get(url: String, token: Option<&str>) -> (u16, Value, String) {
        let mut request = reqwest::Client::new().get(url);
        if let Some(token) = token {
            request = request.header("x-hermes-token", token);
        }
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let text = response.text().await.expect("body text");
        let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
        (status, body, text)
    }

    fn provider<'a>(body: &'a Value, slug: &str) -> Option<&'a Value> {
        body["providers"]
            .as_array()
            .expect("providers array")
            .iter()
            .find(|p| p["slug"] == slug)
    }

    fn model_ids(entry: &Value) -> Vec<String> {
        entry["models"]
            .as_array()
            .expect("models array")
            .iter()
            .map(|m| m.as_str().expect("bare model id string").to_owned())
            .collect()
    }

    /// A loopback listener that must never be contacted.
    fn trap() -> (TcpListener, u16) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("trap bind");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().expect("trap addr").port();
        (listener, port)
    }

    fn assert_untouched(listener: &TcpListener) {
        match listener.accept() {
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => panic!("trap accept failed unexpectedly: {e}"),
            Ok((_, peer)) => panic!("model-options contacted the configured URL from {peer}"),
        }
    }

    fn expected_workflow() -> Value {
        json!({
            "columns": [
                {"key": "triage", "label": "Triage", "icon": "◇", "drag_target": true},
                {"key": "todo", "label": "Todo", "icon": "○", "drag_target": true},
                {"key": "scheduled", "label": "Scheduled", "icon": "◷", "drag_target": true},
                {"key": "ready", "label": "Ready", "icon": "▷", "drag_target": true},
                {"key": "running", "label": "Running", "icon": "▶", "drag_target": false},
                {"key": "blocked", "label": "Blocked", "icon": "⊘", "drag_target": true},
                {"key": "review", "label": "Review", "icon": "◉", "drag_target": true},
                {"key": "done", "label": "Done", "icon": "✓", "drag_target": true},
            ],
            "manual": {
                "triage": ["blocked", "done", "ready", "review", "scheduled", "todo"],
                "todo": ["blocked", "done", "ready", "review", "scheduled", "triage"],
                "scheduled": ["blocked", "done", "ready", "review", "todo", "triage"],
                "ready": ["blocked", "done", "review", "scheduled", "todo", "triage"],
                "running": ["blocked", "done", "ready", "review", "scheduled", "todo", "triage"],
                "blocked": ["done", "ready", "review", "scheduled", "todo", "triage"],
                "review": ["blocked", "done", "ready", "scheduled", "todo", "triage"],
                "done": ["blocked", "ready", "review", "scheduled", "todo", "triage"],
            },
            "archived": "archived",
        })
    }

    #[tokio::test]
    async fn kanban_workflow_and_options_are_offline() {
        // ---- workflow: eight-column shape, no auth needed (loopback GET).
        let dir = tempfile::tempdir().expect("tempdir");
        let served = serve(dir.path()).await;
        let (status, workflow, _) = get(format!("{}/workflow", served.base), None).await;
        assert_eq!(status, 200, "workflow route registered");
        assert_eq!(workflow, expected_workflow());

        // ---- unauthenticated model-options GET is refused at the guard.
        let (status, _, _) = get(format!("{}/model-options", served.base), None).await;
        assert_eq!(status, 401, "tokenless model-options must 401");

        // ---- configured native provider with a URL that must never be hit:
        // curated bare ids plus the current model, nothing contacted.
        let (trap_listener, port) = trap();
        let anthropic_home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            anthropic_home.path().join("config.yaml"),
            format!(
                "model:\n  provider: anthropic\n  default: claude-custom-9\n  \
                 base_url: http://127.0.0.1:{port}\n"
            ),
        )
        .expect("write config");
        std::fs::write(
            anthropic_home.path().join(".env"),
            format!("ANTHROPIC_API_KEY={FAKE_KEY}\nANTHROPIC_BASE_URL=http://127.0.0.1:{port}\n"),
        )
        .expect("write env");
        let served = serve(anthropic_home.path()).await;
        let (status, options, text) = get(
            format!("{}/model-options", served.base),
            Some(&served.token),
        )
        .await;
        assert_eq!(status, 200, "tokened model-options: {text}");
        let entry = provider(&options, "anthropic").expect("anthropic listed");
        let ids = model_ids(entry);
        let mut expected: Vec<String> = hermes_llm::ANTHROPIC_CURATED_MODELS
            .iter()
            .map(|id| (*id).to_owned())
            .collect();
        assert!(!expected.is_empty(), "curated anthropic list is non-empty");
        expected.push("claude-custom-9".to_owned());
        assert_eq!(ids, expected, "curated ids in listing order + current model");
        assert!(ids.iter().all(|id| !id.contains('/')), "bare ids only");
        assert!(entry["label"].as_str().is_some_and(|l| !l.is_empty()));
        assert!(!text.contains(FAKE_KEY), "no credential material: {text}");
        assert_untouched(&trap_listener);

        // ---- configured custom provider: model comes from config only.
        let (trap_listener, port) = trap();
        let custom_home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            custom_home.path().join("config.yaml"),
            format!(
                "model:\n  provider: acme-llm\n  default: acme/acme-large-2\n  \
                 base_url: http://127.0.0.1:{port}\n"
            ),
        )
        .expect("write config");
        // A second, authenticated built-in provider sits after the
        // effective one in canonical order.
        std::fs::write(
            custom_home.path().join(".env"),
            format!("ANTHROPIC_API_KEY={FAKE_KEY}\n"),
        )
        .expect("write env");
        let served = serve(custom_home.path()).await;
        let (status, options, text) = get(
            format!("{}/model-options", served.base),
            Some(&served.token),
        )
        .await;
        assert_eq!(status, 200, "{text}");
        let acme = provider(&options, "acme-llm").expect("custom provider listed");
        assert_eq!(model_ids(acme), vec!["acme-large-2".to_owned()]);
        let slugs: Vec<&str> = options["providers"]
            .as_array()
            .expect("providers")
            .iter()
            .map(|p| p["slug"].as_str().expect("slug"))
            .collect();
        let acme_at = slugs.iter().position(|s| *s == "acme-llm").expect("acme");
        let anthropic_at = slugs
            .iter()
            .position(|s| *s == "anthropic")
            .expect("anthropic");
        assert!(acme_at < anthropic_at, "canonical order: {slugs:?}");
        assert!(!text.contains(FAKE_KEY), "no credential material: {text}");
        assert_untouched(&trap_listener);

        // ---- a provider with no models (non-chat current model) is omitted.
        let (trap_listener, port) = trap();
        let empty_home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            empty_home.path().join("config.yaml"),
            format!(
                "model:\n  provider: acme-llm\n  default: text-embedding-3-small\n  \
                 base_url: http://127.0.0.1:{port}\n"
            ),
        )
        .expect("write config");
        let served = serve(empty_home.path()).await;
        let (status, options, text) = get(
            format!("{}/model-options", served.base),
            Some(&served.token),
        )
        .await;
        assert_eq!(status, 200, "{text}");
        assert!(
            provider(&options, "acme-llm").is_none(),
            "empty provider omitted: {text}"
        );
        assert_untouched(&trap_listener);

        // ---- failure degrades to an empty provider list (free text UI).
        let broken_home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            broken_home.path().join("config.yaml"),
            "model: [unterminated\n  : : :\n",
        )
        .expect("write config");
        let served = serve(broken_home.path()).await;
        let (status, options, text) = get(
            format!("{}/model-options", served.base),
            Some(&served.token),
        )
        .await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(options, json!({"providers": []}));
    }
}
