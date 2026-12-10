//! Shared-metrics consent for the dashboard SPA (package P1).
//!
//! Mirrors Python `hermes_cli/web_routers/shared_metrics.py` and the
//! consent semantics of
//! `hermes_cli/observability/shared_metrics_consent.py`:
//!
//! - `GET /api/shared-metrics/consent?profile=` returns
//!   `{enabled, send, decided, reask, managed}` computed from the
//!   RAW `telemetry.shared_metrics` section of the managed profile's
//!   own `config.yaml` (no defaults merged): `enabled` is true only
//!   when the key is literally `true`; `send` additionally requires
//!   `enabled`; the question counts as answered (`decided`) once
//!   either key is written explicitly, except a pre-fix "No thanks"
//!   (off, without the current `offer_version`) which reads as
//!   undecided with `reask: true` so every surface offers it once
//!   more. `managed` is always `false`: this port has no
//!   managed-install concept.
//! - `PUT /api/shared-metrics/consent?profile=` accepts
//!   `{enabled, send}` (`send` defaults to `false`, as in Python's
//!   `ConsentAnswer`), writes `telemetry.shared_metrics.enabled`
//!   and `.send` (send forced off when not enabled: sending cannot
//!   outlive collection) plus `offer_version` into that profile's
//!   own `config.yaml` — atomically, preserving every other key —
//!   and returns the same state object.
//!
//! SPA contract: `SharedMetricsConsent` and
//! `getSharedMetricsConsent`/`saveSharedMetricsConsent` in
//! `web/src/lib/api.ts`, consumed by
//! `web/src/components/SharedMetricsConsentBanner.tsx`.
//!
//! Profile scoping follows the Rust siblings: `profile_home` +
//! `parse_query` from `dashboard_api` (no `?profile=` = the daemon's
//! own profile; invalid names are a 400 from `hermes-home`
//! validation). A validly named but nonexistent profile is a 404,
//! matching Python's `_resolve_profile_dir`.
//!
//! Python's `save_consent` also records a send-consent change and
//! purges pending metric receipts when switching off; this port has
//! no shared-metrics sender, so those side effects have nothing to
//! act on and are not reproduced.

use std::path::{Path, PathBuf};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

// ---- local config.yaml helpers (profile's own file) -------------------
// Same duplicated-helper pattern as the sibling dashboard modules:
// `dashboard_api`'s config helpers are private to that module.

/// Python `OFFER_VERSION`: bumped only when every earlier answer
/// must be asked again; 2 = after the type-ahead fix.
const OFFER_VERSION: i64 = 2;

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

fn read_config_file(home: &Path) -> ApiResult<Value> {
    let path = config_path_of(home);
    match std::fs::read_to_string(&path) {
        Ok(text) if !text.trim().is_empty() => hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|e| server_err(format!("config.yaml parse: {e}"))),
        Ok(_) => Ok(Value::Object(Map::new())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Object(Map::new())),
        Err(e) => Err(server_err(format!("config.yaml read: {e}"))),
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> ApiResult<()> {
    use std::io::Write as _;
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| server_err(format!("create {}: {e}", parent.display())))?;
    let tmp = path.with_extension("tmp");
    {
        let mut file = std::fs::File::create(&tmp)
            .map_err(|e| server_err(format!("write {}: {e}", tmp.display())))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| server_err(format!("sync {}: {e}", tmp.display())))?;
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| server_err(format!("rename to {}: {e}", path.display())))
}

fn write_config_file(home: &Path, value: &Value) -> ApiResult<()> {
    let yaml_text =
        hermes_yaml::emit_yaml(value).map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    atomic_write(&config_path_of(home), yaml_text.as_bytes())
}

// ---- consent state (Python `consent_state` / `set_answer`) -----------

fn shared_metrics_section(config: &Value) -> Option<&Map<String, Value>> {
    config
        .get("telemetry")
        .and_then(Value::as_object)
        .and_then(|telemetry| telemetry.get("shared_metrics"))
        .and_then(Value::as_object)
}

fn is_true(section: &Map<String, Value>, key: &str) -> bool {
    section.get(key) == Some(&Value::Bool(true))
}

fn has_current_offer_version(section: &Map<String, Value>) -> bool {
    match section.get("offer_version") {
        Some(Value::Number(n)) => {
            n.as_i64() == Some(OFFER_VERSION) || n.as_u64() == Some(OFFER_VERSION as u64)
        }
        _ => false,
    }
}

/// `{enabled, send, decided, reask, managed}` from a raw config
/// value (no defaults merged), exactly as Python's `consent_state`
/// plus its `"managed": is_managed()` field (always false here).
fn consent_state(config: &Value) -> Value {
    let empty = Map::new();
    let section = shared_metrics_section(config).unwrap_or(&empty);
    let enabled = is_true(section, "enabled");
    let answered = section.contains_key("enabled") || section.contains_key("send");
    let reask = answered && !enabled && !has_current_offer_version(section);
    json!({
        "enabled": enabled,
        "send": enabled && is_true(section, "send"),
        "decided": answered && !reask,
        "reask": reask,
        "managed": false,
    })
}

/// Write one answer into a config mapping: both opt-ins (send
/// forced off unless enabled) plus the offer version that settles
/// it. Non-mapping `telemetry`/`shared_metrics` nodes are replaced,
/// mirroring Python's `set_answer`; sibling keys are preserved.
fn set_answer(config: &mut Value, enabled: bool, send: bool) {
    let root = config
        .as_object_mut()
        .expect("caller ensures an object root");
    let telemetry = root
        .entry("telemetry".to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !telemetry.is_object() {
        *telemetry = Value::Object(Map::new());
    }
    let section = telemetry
        .as_object_mut()
        .expect("telemetry ensured object")
        .entry("shared_metrics".to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !section.is_object() {
        *section = Value::Object(Map::new());
    }
    let section = section.as_object_mut().expect("section ensured object");
    section.insert("enabled".to_owned(), Value::Bool(enabled));
    section.insert("send".to_owned(), Value::Bool(enabled && send));
    section.insert(
        "offer_version".to_owned(),
        Value::Number(OFFER_VERSION.into()),
    );
}

// ---- profile resolution -------------------------------------------------

fn resolve_home(state: &DashboardState, profile: Option<&str>) -> ApiResult<PathBuf> {
    let home = profile_home(state, profile)?;
    let named = profile.map(str::trim).filter(|n| !n.is_empty());
    if let Some(name) = named
        && name != "default"
        && name != "current"
        && !home.exists()
    {
        return Err(not_found(format!("Profile '{name}' does not exist.")));
    }
    Ok(home)
}

// ---- handlers -------------------------------------------------------------

/// `GET /api/shared-metrics/consent` — the managed profile's
/// current answer; undecided (never 404-shaped) when never answered.
pub async fn get_shared_metrics_consent(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match resolve_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    match read_config_file(&home) {
        Ok(config) => Json(consent_state(&config)).into_response(),
        Err(e) => e,
    }
}

/// `PUT /api/shared-metrics/consent` — write `{enabled, send}` into
/// the managed profile's own `config.yaml` and return the new state.
pub async fn put_shared_metrics_consent(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let Some(enabled) = body.get("enabled").and_then(Value::as_bool) else {
        return bad("missing or non-boolean `enabled`");
    };
    let send = match body.get("send") {
        None => false,
        Some(value) => match value.as_bool() {
            Some(send) => send,
            None => return bad("non-boolean `send`"),
        },
    };
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match resolve_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(config) => config,
        Err(e) => return e,
    };
    if config.is_null() {
        config = Value::Object(Map::new());
    }
    if !config.is_object() {
        return server_err("config.yaml root is not a mapping");
    }
    set_answer(&mut config, enabled, send);
    if let Err(e) = write_config_file(&home, &config) {
        return e;
    }
    Json(consent_state(&config)).into_response()
}

// ---- route registration ---------------------------------------------------

pub fn routes() -> Router<DashboardState> {
    Router::new().route(
        "/api/shared-metrics/consent",
        get(get_shared_metrics_consent).put(put_shared_metrics_consent),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use std::sync::Arc;

    fn test_state(root: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, root.to_path_buf()))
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

    fn write_home_config(home: &Path, text: &str) {
        std::fs::create_dir_all(home).expect("create home");
        std::fs::write(home.join("config.yaml"), text).expect("seed config");
    }

    #[tokio::test]
    async fn get_unset_keys_is_undecided() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // No config.yaml at all.
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["enabled"], false);
        assert_eq!(got["send"], false);
        assert_eq!(got["decided"], false);
        assert_eq!(got["reask"], false);
        assert_eq!(got["managed"], false);

        // Config present but no telemetry.shared_metrics section.
        write_home_config(dir.path(), "model:\n  provider: openai\n");
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["decided"], false);
        assert_eq!(got["enabled"], false);
    }

    #[tokio::test]
    async fn get_set_keys_and_reask_semantics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());

        write_home_config(
            dir.path(),
            "telemetry:\n  shared_metrics:\n    enabled: true\n    send: true\n    offer_version: 2\n",
        );
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["enabled"], true);
        assert_eq!(got["send"], true);
        assert_eq!(got["decided"], true);
        assert_eq!(got["reask"], false);
        assert_eq!(got["managed"], false);

        // Collect-only (pre-send-choice) stays decided, send off.
        write_home_config(
            dir.path(),
            "telemetry:\n  shared_metrics:\n    enabled: true\n    send: false\n",
        );
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["enabled"], true);
        assert_eq!(got["send"], false);
        assert_eq!(got["decided"], true);

        // Send cannot outlive collection when read back.
        write_home_config(
            dir.path(),
            "telemetry:\n  shared_metrics:\n    enabled: false\n    send: true\n    offer_version: 2\n",
        );
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["enabled"], false);
        assert_eq!(got["send"], false);
        assert_eq!(got["decided"], true);

        // Pre-fix "No thanks" (off, no offer_version) reasks once.
        write_home_config(
            dir.path(),
            "telemetry:\n  shared_metrics:\n    enabled: false\n    send: false\n",
        );
        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got["enabled"], false);
        assert_eq!(got["decided"], false);
        assert_eq!(got["reask"], true);
    }

    #[tokio::test]
    async fn put_round_trip_preserves_other_keys() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_home_config(
            dir.path(),
            "model:\n  provider: openai\ntelemetry:\n  other_key: keep-me\n  shared_metrics:\n    custom: also-keep\n",
        );
        let state = test_state(dir.path());

        let put = body_json(
            put_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent"),
                Json(json!({ "enabled": true, "send": true })),
            )
            .await,
        )
        .await;
        assert_eq!(put["enabled"], true);
        assert_eq!(put["send"], true);
        assert_eq!(put["decided"], true);
        assert_eq!(put["reask"], false);
        assert_eq!(put["managed"], false);

        let on_disk = read_config_file(dir.path()).expect("config readable");
        assert_eq!(on_disk["model"]["provider"], "openai");
        assert_eq!(on_disk["telemetry"]["other_key"], "keep-me");
        assert_eq!(
            on_disk["telemetry"]["shared_metrics"]["custom"],
            "also-keep"
        );
        assert_eq!(on_disk["telemetry"]["shared_metrics"]["enabled"], true);
        assert_eq!(on_disk["telemetry"]["shared_metrics"]["send"], true);
        assert_eq!(on_disk["telemetry"]["shared_metrics"]["offer_version"], 2);

        let got = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(got, put);

        // "No thanks" with send=true still stores send=false and
        // settles decided via offer_version (Python set_answer).
        let put = body_json(
            put_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent"),
                Json(json!({ "enabled": false, "send": true })),
            )
            .await,
        )
        .await;
        assert_eq!(put["enabled"], false);
        assert_eq!(put["send"], false);
        assert_eq!(put["decided"], true);
        assert_eq!(put["reask"], false);
        let on_disk = read_config_file(dir.path()).expect("config readable");
        assert_eq!(on_disk["telemetry"]["shared_metrics"]["send"], false);

        // Missing `send` defaults to false (ConsentAnswer default).
        let put = body_json(
            put_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent"),
                Json(json!({ "enabled": true })),
            )
            .await,
        )
        .await;
        assert_eq!(put["enabled"], true);
        assert_eq!(put["send"], false);
        assert_eq!(put["decided"], true);
    }

    #[tokio::test]
    async fn put_validation_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        for body in [
            json!({ "send": true }),
            json!({ "enabled": "yes", "send": true }),
            json!({ "enabled": true, "send": "yes" }),
            json!([]),
        ] {
            let resp = put_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent"),
                Json(body),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }
        // Nothing was written.
        assert!(!dir.path().join("config.yaml").exists());
    }

    #[tokio::test]
    async fn profile_isolation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        write_home_config(
            root,
            "telemetry:\n  shared_metrics:\n    enabled: false\n    send: false\n    offer_version: 2\n",
        );
        write_home_config(
            &root.join("profiles").join("alpha"),
            "telemetry:\n  shared_metrics:\n    enabled: true\n    send: true\n    offer_version: 2\n",
        );
        write_home_config(
            &root.join("profiles").join("beta"),
            "model:\n  provider: anthropic\n",
        );
        let state = test_state(root);

        let default = body_json(
            get_shared_metrics_consent(State(state.clone()), uri("/api/shared-metrics/consent"))
                .await,
        )
        .await;
        assert_eq!(default["decided"], true);
        assert_eq!(default["enabled"], false);

        let alpha = body_json(
            get_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent?profile=alpha"),
            )
            .await,
        )
        .await;
        assert_eq!(alpha["enabled"], true);
        assert_eq!(alpha["send"], true);

        let beta = body_json(
            get_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent?profile=beta"),
            )
            .await,
        )
        .await;
        assert_eq!(beta["decided"], false);

        // PUT to alpha must not touch default or beta.
        let put = body_json(
            put_shared_metrics_consent(
                State(state.clone()),
                uri("/api/shared-metrics/consent?profile=alpha"),
                Json(json!({ "enabled": false, "send": false })),
            )
            .await,
        )
        .await;
        assert_eq!(put["decided"], true);
        assert_eq!(put["enabled"], false);

        let alpha_disk =
            read_config_file(&root.join("profiles").join("alpha")).expect("alpha config");
        assert_eq!(alpha_disk["telemetry"]["shared_metrics"]["enabled"], false);
        let beta_disk = read_config_file(&root.join("profiles").join("beta")).expect("beta");
        assert_eq!(beta_disk["model"]["provider"], "anthropic");
        assert!(
            beta_disk["telemetry"].is_null(),
            "beta untouched: {beta_disk}"
        );
        let default_disk = read_config_file(root).expect("default config");
        assert_eq!(
            default_disk["telemetry"]["shared_metrics"]["offer_version"],
            2
        );
        assert_eq!(
            default_disk["telemetry"]["shared_metrics"]["enabled"],
            false
        );
    }

    #[tokio::test]
    async fn unknown_and_invalid_profiles_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());

        // Valid name, no such profile: Python `_resolve_profile_dir` 404.
        let resp = get_shared_metrics_consent(
            State(state.clone()),
            uri("/api/shared-metrics/consent?profile=ghost"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let resp = put_shared_metrics_consent(
            State(state.clone()),
            uri("/api/shared-metrics/consent?profile=ghost"),
            Json(json!({ "enabled": true, "send": true })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        assert!(!dir.path().join("profiles").join("ghost").exists());

        // Invalid name: sibling `profile_home` validation 400.
        let resp = get_shared_metrics_consent(
            State(state.clone()),
            uri("/api/shared-metrics/consent?profile=Bad"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = get_shared_metrics_consent(
            State(state.clone()),
            uri("/api/shared-metrics/consent?profile=..%2Fetc"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn consent_state_pure_semantics() {
        // Non-mapping sections read as undecided, never panic.
        for config in [
            json!(null),
            json!([]),
            json!({ "telemetry": "x" }),
            json!({ "telemetry": { "shared_metrics": 3 } }),
            json!({ "telemetry": { "shared_metrics": { "enabled": 1 } } }),
        ] {
            let state = consent_state(&config);
            assert_eq!(state["enabled"], false, "{config}");
            assert_eq!(state["send"], false, "{config}");
            assert_eq!(state["managed"], false, "{config}");
        }
        // `send` alone answers the question (decided), enabled stays false.
        let state = consent_state(&json!({
            "telemetry": { "shared_metrics": { "send": true, "offer_version": 2 } }
        }));
        assert_eq!(state["enabled"], false);
        assert_eq!(state["send"], false);
        assert_eq!(state["decided"], true);
    }
}
