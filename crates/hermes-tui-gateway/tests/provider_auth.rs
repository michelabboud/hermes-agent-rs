use hermes_tui_gateway::dispatch::dispatch_value_from;
use hermes_tui_gateway::state::PeerId;
use hermes_tui_gateway::{AppState, ProviderAuthBackend};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn health(profile: Value, provider: &str, status: &str, checked: u64) -> Value {
    json!({"provider": provider, "provider_label": "Nous", "status": status,
        "cli_command": "hermes auth add nous", "checked_at": checked,
        "profile": profile, "reason": null, "detail": null})
}

struct Backend {
    rows: Mutex<Result<Vec<Value>, String>>,
    refreshed: Mutex<Result<Value, String>>,
    reads: AtomicUsize,
    refreshes: AtomicUsize,
}
impl Backend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            rows: Mutex::new(Ok(vec![health(json!("alpha"), "nous", "stale", 1)])),
            refreshed: Mutex::new(Ok(health(json!("alpha"), "nous", "healthy", 2))),
            reads: AtomicUsize::new(0),
            refreshes: AtomicUsize::new(0),
        })
    }
}
impl ProviderAuthBackend for Backend {
    fn snapshot(&self) -> Result<Vec<Value>, String> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.rows.lock().unwrap().clone()
    }
    fn refresh(&self, provider: &str) -> Result<Value, String> {
        assert_eq!(provider, "nous");
        self.refreshes.fetch_add(1, Ordering::SeqCst);
        self.refreshed.lock().unwrap().clone()
    }
}
fn call(state: &AppState, caller: Option<PeerId>, method: &str, params: Value) -> Value {
    dispatch_value_from(
        state,
        caller,
        &json!({"jsonrpc":"2.0", "id": 1, "method":method,"params":params}),
    )
    .unwrap()
}

#[test]
fn provider_auth_subscribes_successful_requesters_and_never_broadcasts_to_other_peers() {
    let backend = Backend::new();
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend.clone());
    let (first, mut first_events) = state.register_peer();
    let (second, mut second_events) = state.register_peer();
    let (untouched, mut untouched_events) = state.register_peer();
    assert_eq!(
        call(
            &state,
            Some(first),
            "provider.auth.status",
            json!({"profile":"alpha"})
        )["result"]["providers"][0]["status"],
        "stale"
    );
    assert_eq!(
        call(&state, Some(second), "provider.auth.status", json!({}))["result"]["providers"][0]["provider"],
        "nous"
    );
    assert!(first_events.try_recv().is_err());
    assert!(second_events.try_recv().is_err());
    let denied = call(
        &state,
        Some(untouched),
        "provider.auth.status",
        json!({"profile":"beta"}),
    );
    assert_eq!(denied["error"]["code"], -32602);
    let refreshed = call(
        &state,
        Some(first),
        "provider.auth.refresh",
        json!({"provider":" NOUS ","profile":"alpha"}),
    );
    assert_eq!(refreshed["result"]["health"]["status"], "healthy");
    for events in [&mut first_events, &mut second_events] {
        let event: Value = serde_json::from_str(&events.try_recv().unwrap()).unwrap();
        assert_eq!(event["params"]["type"], "provider.auth.changed");
        assert_eq!(event["params"]["payload"]["profile"], "alpha");
        assert_eq!(event["params"]["payload"]["status"], "healthy");
    }
    assert!(untouched_events.try_recv().is_err());
    assert_eq!(backend.reads.load(Ordering::SeqCst), 2);
    assert_eq!(backend.refreshes.load(Ordering::SeqCst), 1);
}

#[test]
fn provider_auth_rejects_foreign_rows_wrong_refresh_provider_and_backend_secret_errors() {
    let backend = Backend::new();
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend.clone());
    let (caller, mut events) = state.register_peer();
    for bad in [
        health(json!("beta"), "nous", "healthy", 1),
        health(Value::Null, "nous", "healthy", 1),
        json!({"provider":"nous", "status":"healthy", "profile":"alpha"}),
        {
            let mut row = health(json!("alpha"), "nous", "healthy", 1);
            row["access_token"] = json!("sensitive-canary");
            row
        },
    ] {
        *backend.rows.lock().unwrap() = Ok(vec![health(json!("alpha"), "nous", "stale", 1), bad]);
        let response = call(&state, Some(caller), "provider.auth.status", json!({}));
        assert_eq!(response["error"]["code"], 5410, "{response}");
        assert!(!response.to_string().contains("sensitive-canary"));
        assert!(events.try_recv().is_err());
    }
    *backend.refreshed.lock().unwrap() = Ok(health(json!("alpha"), "xai-oauth", "healthy", 2));
    assert_eq!(
        call(
            &state,
            Some(caller),
            "provider.auth.refresh",
            json!({"provider":"nous"})
        )["error"]["code"],
        5410
    );
    *backend.rows.lock().unwrap() = Err("secret sensitive-canary".to_owned());
    let failed = call(&state, Some(caller), "provider.auth.status", json!({}));
    assert_eq!(failed["error"]["code"], 5410);
    assert!(!failed.to_string().contains("sensitive-canary"));
    assert!(events.try_recv().is_err());
}

#[test]
fn provider_auth_scope_and_parameter_validation_happen_before_backend_access() {
    let backend = Backend::new();
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend.clone());
    let (caller, _events) = state.register_peer();
    for (method, params, code) in [
        ("provider.auth.status", json!({"profile":"beta"}), -32602),
        ("provider.auth.status", json!({"profile":42}), -32602),
        ("provider.auth.status", json!({"unexpected":true}), 4000),
        ("provider.auth.refresh", json!({}), 4002),
        ("provider.auth.refresh", json!({"provider":" "}), 4002),
        ("provider.auth.refresh", json!({"provider":42}), 4002),
        (
            "provider.auth.refresh",
            json!({"provider":"nous","profile":"beta"}),
            -32602,
        ),
    ] {
        assert_eq!(
            call(&state, Some(caller), method, params)["error"]["code"],
            code
        );
    }
    let foreign_clone = state.clone().with_profile("beta");
    assert_eq!(
        call(
            &foreign_clone,
            Some(caller),
            "provider.auth.status",
            json!({})
        )["error"]["code"],
        5410
    );
    state.unregister_peer(caller);
    assert_eq!(
        call(&state, Some(caller), "provider.auth.status", json!({}))["error"]["code"],
        4009
    );
    assert_eq!(backend.reads.load(Ordering::SeqCst), 0);
    assert_eq!(backend.refreshes.load(Ordering::SeqCst), 0);
}

#[test]
fn provider_auth_default_scope_timestamp_noise_and_disconnect_are_safe() {
    let backend = Backend::new();
    *backend.rows.lock().unwrap() = Ok(vec![health(Value::Null, "nous", "healthy", 1)]);
    *backend.refreshed.lock().unwrap() = Ok(health(Value::Null, "nous", "healthy", 9));
    let state = AppState::with_echo()
        .with_profile("default")
        .with_provider_auth_backend(backend.clone());
    let (peer, mut events) = state.register_peer();
    assert!(
        call(&state, Some(peer), "provider.auth.status", json!({}))
            .get("result")
            .is_some()
    );
    assert!(
        call(
            &state,
            Some(peer),
            "provider.auth.refresh",
            json!({"provider":"nous"})
        )
        .get("result")
        .is_some()
    );
    assert!(
        events.try_recv().is_err(),
        "checked_at alone is not a change"
    );
    state.unregister_peer(peer);
    let (new_peer, mut new_events) = state.register_peer();
    *backend.refreshed.lock().unwrap() = Ok(health(Value::Null, "nous", "stale", 10));
    assert!(
        call(
            &state,
            None,
            "provider.auth.refresh",
            json!({"provider":"nous"})
        )
        .get("result")
        .is_some()
    );
    assert!(
        new_events.try_recv().is_err(),
        "unsubscribed replacement peer receives nothing"
    );
    assert_eq!(
        call(
            &state,
            Some(new_peer),
            "provider.auth.refresh",
            json!({"provider":"nous"})
        )["result"]["health"]["status"],
        "stale"
    );
    assert!(
        new_events.try_recv().is_err(),
        "identical status need not emit"
    );
}
