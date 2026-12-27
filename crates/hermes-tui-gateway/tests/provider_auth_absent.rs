use hermes_tui_gateway::dispatch::dispatch_value_from;
use hermes_tui_gateway::{AppState, ProviderAuthBackend};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
struct Backend {
    rows: Mutex<Vec<Value>>,
}
fn health(status: &str, checked: u64) -> Value {
    json!({"provider":"nous","provider_label":"Nous","status":status,"checked_at":checked,
        "profile":"alpha","cli_command":"hermes auth add nous","reason":null,"detail":null})
}
impl ProviderAuthBackend for Backend {
    fn snapshot(&self) -> Result<Vec<Value>, String> {
        Ok(self.rows.lock().unwrap().clone())
    }
    fn refresh(&self, _provider: &str) -> Result<Value, String> {
        Ok(health("absent", 100))
    }
}
#[test]
fn provider_auth_disappearance_emits_clean_absent_once_and_explicit_absent_is_not_repeated() {
    for explicit_refresh in [false, true] {
        let mut stale = health("stale", 1);
        stale["reason"] = json!("old reason");
        stale["detail"] = json!("old detail");
        let backend = Arc::new(Backend {
            rows: Mutex::new(vec![stale]),
        });
        let state = AppState::with_echo()
            .with_profile("alpha")
            .with_provider_auth_backend(backend.clone());
        let (peer, mut events) = state.register_peer();
        let call = |method: &str, params: Value| {
            dispatch_value_from(
                &state,
                Some(peer),
                &json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}),
            )
            .unwrap()
        };
        assert!(
            call("provider.auth.status", json!({}))
                .get("result")
                .is_some()
        );
        assert!(events.try_recv().is_err());
        backend.rows.lock().unwrap().clear();
        if explicit_refresh {
            assert_eq!(
                call("provider.auth.refresh", json!({"provider":"nous"}))["result"]["health"]["status"],
                "absent"
            );
        } else {
            assert_eq!(
                call("provider.auth.status", json!({}))["result"]["providers"],
                json!([])
            );
        }
        let changed: Value =
            serde_json::from_str(&events.try_recv().expect("one absence change")).unwrap();
        assert_eq!(changed["params"]["type"], "provider.auth.changed");
        let absent = &changed["params"]["payload"];
        assert_eq!(absent["provider"], "nous");
        assert_eq!(absent["provider_label"], "Nous");
        assert_eq!(absent["profile"], "alpha");
        assert_eq!(absent["status"], "absent");
        assert!(absent["reason"].is_null());
        assert!(absent["detail"].is_null());
        assert!(absent["checked_at"].is_number());
        for _ in 0..2 {
            assert_eq!(
                call("provider.auth.status", json!({}))["result"]["providers"],
                json!([])
            );
            assert!(
                events.try_recv().is_err(),
                "missing provider is reported absent only once"
            );
        }
        assert_eq!(
            call("provider.auth.refresh", json!({"provider":"nous"}))["result"]["health"]["status"],
            "absent"
        );
        assert!(
            events.try_recv().is_err(),
            "an explicit absent refresh must not duplicate the absence event"
        );
    }
}
