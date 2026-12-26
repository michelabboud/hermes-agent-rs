//! Integration tests for base desktop UI tools (plan 10 D08a).

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_tools::HermesToolRegistry;
use hermes_tools::desktop_ui::{DesktopUi, READ_TIMEOUT, passthrough_json, user_enabled};
use serde_json::{Value, json};

const CLOSE_TERMINAL_NOTE: &str = "Closed the read-only terminal tab. The process was not killed; its output remains available and the user can reopen the tab from the status stack.";
const CLOSE_TERMINAL_UNAVAILABLE: &str =
    "close_terminal is only available in the Hermes desktop app.";
const READ_TERMINAL_EMPTY: &str = "No in-app terminal answered: nothing is open, or the bridge timed out. If the terminal pane IS open, the desktop app may be older than this backend — update it and retry.";
const READ_WINDOW_BELOW_EMPTY: &str = "Could not determine the window underneath (the desktop app did not answer, or window enumeration is unavailable on this system).";

#[derive(Default)]
struct FakeDesktopUi {
    emit_ok: Mutex<bool>,
    emitted: Mutex<Vec<(String, Value)>>,
    asks: Mutex<Vec<(String, Value, Duration)>>,
    replies: Mutex<VecDeque<Result<Value, String>>>,
    owned_terminals: Mutex<HashSet<String>>,
}

impl FakeDesktopUi {
    fn new(emit_ok: bool) -> Arc<Self> {
        Arc::new(Self {
            emit_ok: Mutex::new(emit_ok),
            ..Self::default()
        })
    }

    fn set_emit_ok(&self, ok: bool) {
        *self.emit_ok.lock().unwrap() = ok;
    }

    fn own_terminal(&self, id: &str) {
        self.owned_terminals.lock().unwrap().insert(id.to_string());
    }

    fn push_reply(&self, reply: Result<Value, String>) {
        self.replies.lock().unwrap().push_back(reply);
    }

    fn emitted(&self) -> Vec<(String, Value)> {
        self.emitted.lock().unwrap().clone()
    }

    fn take_emitted(&self) -> Vec<(String, Value)> {
        std::mem::take(&mut *self.emitted.lock().unwrap())
    }

    fn take_asks(&self) -> Vec<(String, Value, Duration)> {
        std::mem::take(&mut *self.asks.lock().unwrap())
    }
}

#[async_trait]
impl DesktopUi for FakeDesktopUi {
    fn emit(&self, event: &str, payload: Value) -> bool {
        let ok = *self.emit_ok.lock().unwrap();
        if ok {
            self.emitted
                .lock()
                .unwrap()
                .push((event.to_string(), payload));
        }
        ok
    }

    async fn ask(&self, method: &str, payload: Value, timeout: Duration) -> Result<Value, String> {
        self.asks
            .lock()
            .unwrap()
            .push((method.to_string(), payload, timeout));
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Err("no queued reply".to_string()))
    }

    fn owns_terminal(&self, process_id: &str) -> bool {
        self.owned_terminals.lock().unwrap().contains(process_id)
    }
}

fn call(name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        name: name.to_string(),
        arguments,
    }
}

#[tokio::test]
async fn desktop_base_sends_exact_session_scoped_frames() {
    let ui = FakeDesktopUi::new(true);
    let registry = HermesToolRegistry::new();
    registry
        .register_desktop_ui_base(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
        .unwrap();

    // focus_pane trims and lowercases before validating and emitting.
    let focused = registry
        .dispatch(call("focus_pane", json!({"pane": " Review "})))
        .await
        .unwrap();
    assert_eq!(focused["is_error"], json!(false), "{focused}");
    assert_eq!(
        focused["content"],
        json!({"success": true, "pane": "review"}),
        "{focused}"
    );
    assert_eq!(
        ui.take_emitted(),
        vec![("pane.reveal".to_string(), json!({"pane": "review"}))]
    );

    // Invalid pane emits nothing.
    let bad_pane = registry
        .dispatch(call("focus_pane", json!({"pane": "settings"})))
        .await
        .unwrap();
    assert_eq!(bad_pane["is_error"], json!(true), "{bad_pane}");
    assert_eq!(
        bad_pane["error"],
        json!("pane must be one of: chat, files, terminal, review, sessions.")
    );
    assert!(ui.emitted().is_empty());

    // show_tip forwards optional fields when non-empty.
    let tipped = registry
        .dispatch(call(
            "show_tip",
            json!({
                "selector": " [data-tour='chat-input'] ",
                "text": " Type here ",
                "title": "Composer",
                "side": "bottom",
            }),
        ))
        .await
        .unwrap();
    assert_eq!(tipped["is_error"], json!(false), "{tipped}");
    assert_eq!(
        tipped["content"],
        json!({"success": true, "selector": "[data-tour='chat-input']"}),
        "{tipped}"
    );
    assert_eq!(
        ui.take_emitted(),
        vec![(
            "tip.show".to_string(),
            json!({
                "selector": "[data-tour='chat-input']",
                "text": "Type here",
                "title": "Composer",
                "side": "bottom",
            }),
        )]
    );

    // Optional empty fields are omitted from tip.show.
    let minimal = registry
        .dispatch(call(
            "show_tip",
            json!({"selector": "[data-tour='send']", "text": "Send"}),
        ))
        .await
        .unwrap();
    assert_eq!(minimal["is_error"], json!(false), "{minimal}");
    assert_eq!(
        ui.take_emitted(),
        vec![(
            "tip.show".to_string(),
            json!({"selector": "[data-tour='send']", "text": "Send"}),
        )]
    );

    // Invalid side, empty text, and empty selector fail without emitting.
    let bad_side = registry
        .dispatch(call(
            "show_tip",
            json!({"selector": "[data-tour='send']", "text": "Hi", "side": "center"}),
        ))
        .await
        .unwrap();
    assert_eq!(bad_side["is_error"], json!(true), "{bad_side}");
    assert_eq!(
        bad_side["error"],
        json!("side must be one of: top, right, bottom, left.")
    );
    let blank_text = registry
        .dispatch(call(
            "show_tip",
            json!({"selector": "[data-tour='send']", "text": "   "}),
        ))
        .await
        .unwrap();
    assert_eq!(blank_text["is_error"], json!(true), "{blank_text}");
    assert_eq!(
        blank_text["error"],
        json!("tip needs text — the one line the bubble says.")
    );
    let blank_sel = registry
        .dispatch(call("show_tip", json!({"selector": "  ", "text": "Hi"})))
        .await
        .unwrap();
    assert_eq!(blank_sel["is_error"], json!(true), "{blank_sel}");
    assert_eq!(
        blank_sel["error"],
        json!(
            "tip needs a selector to point at. Call tour(action='targets') to see what's on screen and prefer a target reporting stable: true."
        )
    );
    assert!(ui.emitted().is_empty());

    // Emit failure returns desktop-only errors rather than claiming success.
    ui.set_emit_ok(false);
    let focus_fail = registry
        .dispatch(call("focus_pane", json!({"pane": "chat"})))
        .await
        .unwrap();
    assert_eq!(focus_fail["is_error"], json!(true), "{focus_fail}");
    assert_eq!(
        focus_fail["error"],
        json!("Pane focus is only available in the Hermes desktop app.")
    );
    let tip_fail = registry
        .dispatch(call(
            "show_tip",
            json!({"selector": "[data-tour='send']", "text": "Hi"}),
        ))
        .await
        .unwrap();
    assert_eq!(tip_fail["is_error"], json!(true), "{tip_fail}");
    assert_eq!(
        tip_fail["error"],
        json!("tip is only available in the Hermes desktop app.")
    );
}

#[tokio::test]
async fn desktop_tip_config_withdraws_schema() {
    let ui = FakeDesktopUi::new(true);

    // Default config enables show_tip (all 5 tools registered).
    let enabled_registry = HermesToolRegistry::new();
    enabled_registry
        .register_desktop_ui_base(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
        .unwrap();
    let enabled_names: Vec<String> = enabled_registry
        .list()
        .into_iter()
        .map(|spec| spec.name)
        .collect();
    assert_eq!(
        enabled_names,
        [
            "close_terminal",
            "focus_pane",
            "read_terminal",
            "read_window_below",
            "show_tip",
        ]
    );

    // display.in_app_tips: false omits show_tip completely.
    let disabled_registry = HermesToolRegistry::new();
    disabled_registry
        .register_desktop_ui_base(
            Arc::clone(&ui) as Arc<dyn DesktopUi>,
            &json!({"display": {"in_app_tips": false}}),
        )
        .unwrap();
    let disabled_names: Vec<String> = disabled_registry
        .list()
        .into_iter()
        .map(|spec| spec.name)
        .collect();
    assert_eq!(
        disabled_names,
        [
            "close_terminal",
            "focus_pane",
            "read_terminal",
            "read_window_below",
        ]
    );
    assert!(disabled_registry.describe("show_tip").is_none());
    let unknown = disabled_registry
        .dispatch(call(
            "show_tip",
            json!({"selector": "[data-tour='x']", "text": "hi"}),
        ))
        .await
        .unwrap();
    assert_eq!(unknown["is_error"], json!(true), "{unknown}");
    assert_eq!(unknown["error"], json!("Unknown tool: show_tip"));
    assert!(ui.emitted().is_empty());

    // Direct user_enabled helper matches Python display.<key> semantics.
    assert!(user_enabled(&json!({}), "in_app_tips", true));
    assert!(!user_enabled(&json!({}), "other_flag", false));
    assert!(user_enabled(
        &json!({"display": "bad"}),
        "in_app_tips",
        true
    ));
    assert!(!user_enabled(
        &json!({"display": {"in_app_tips": false}}),
        "in_app_tips",
        true
    ));
    assert!(!user_enabled(
        &json!({"display": {"in_app_tips": 0}}),
        "in_app_tips",
        true
    ));
    assert!(user_enabled(
        &json!({"display": {"in_app_tips": 1}}),
        "in_app_tips",
        false
    ));
    assert!(!user_enabled(
        &json!({"display": {"in_app_tips": null}}),
        "in_app_tips",
        true
    ));
}

#[tokio::test]
async fn close_terminal_leaves_process_running() {
    let ui = FakeDesktopUi::new(true);
    ui.own_terminal("proc_owned");
    let registry = HermesToolRegistry::new();
    registry
        .register_desktop_ui_base(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
        .unwrap();

    // Owned terminal emits terminal.close and returns Python's view-only note.
    let closed = registry
        .dispatch(call(
            "close_terminal",
            json!({"process_id": " proc_owned "}),
        ))
        .await
        .unwrap();
    assert_eq!(closed["is_error"], json!(false), "{closed}");
    assert_eq!(
        closed["content"],
        json!({
            "status": "ok",
            "closed": "proc_owned",
            "note": CLOSE_TERMINAL_NOTE,
        }),
        "{closed}"
    );
    assert_eq!(
        ui.take_emitted(),
        vec![(
            "terminal.close".to_string(),
            json!({"process_id": "proc_owned"}),
        )]
    );

    // Foreign terminal emits nothing and returns unavailable.
    let foreign = registry
        .dispatch(call(
            "close_terminal",
            json!({"process_id": "proc_foreign"}),
        ))
        .await
        .unwrap();
    assert_eq!(foreign["is_error"], json!(true), "{foreign}");
    assert_eq!(foreign["status"], json!("error"), "{foreign}");
    assert_eq!(foreign["error"], json!(CLOSE_TERMINAL_UNAVAILABLE));
    assert!(ui.emitted().is_empty());

    // Blank process_id emits nothing.
    let blank = registry
        .dispatch(call("close_terminal", json!({"process_id": "   "})))
        .await
        .unwrap();
    assert_eq!(blank["is_error"], json!(true), "{blank}");
    assert_eq!(
        blank["error"],
        json!("process_id is required (the background process whose tab to close).")
    );
    assert!(ui.emitted().is_empty());

    // Emit failure on an owned terminal also reports unavailable.
    ui.set_emit_ok(false);
    let dropped = registry
        .dispatch(call("close_terminal", json!({"process_id": "proc_owned"})))
        .await
        .unwrap();
    assert_eq!(dropped["is_error"], json!(true), "{dropped}");
    assert_eq!(dropped["status"], json!("error"), "{dropped}");
    assert_eq!(dropped["error"], json!(CLOSE_TERMINAL_UNAVAILABLE));
}

#[tokio::test]
async fn terminal_read_unwraps_value() {
    let ui = FakeDesktopUi::new(true);
    let registry = HermesToolRegistry::new();
    registry
        .register_desktop_ui_base(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
        .unwrap();

    // Negative start_line and zero count clamp to floor 0 and floor 1.
    ui.push_reply(Ok(json!({"value": "{\"text\":\"ok\"}"})));
    let res = registry
        .dispatch(call("read_terminal", json!({"start_line": -5, "count": 0})))
        .await
        .unwrap();
    assert_eq!(res["is_error"], json!(false), "{res}");
    assert_eq!(res["content"], json!({"text": "ok"}), "{res}");
    assert_eq!(
        ui.take_asks(),
        vec![(
            "terminal.read".to_string(),
            json!({"start": 0, "count": 1}),
            READ_TIMEOUT,
        )]
    );

    // Omitted bounds send empty params.
    ui.push_reply(Ok(json!({"value": "plain text"})));
    let plain = registry
        .dispatch(call("read_terminal", json!({})))
        .await
        .unwrap();
    assert_eq!(plain["is_error"], json!(false), "{plain}");
    assert_eq!(plain["content"], json!({"text": "plain text"}), "{plain}");
    assert_eq!(
        ui.take_asks(),
        vec![("terminal.read".to_string(), json!({}), READ_TIMEOUT)]
    );

    // Invalid integer args refuse locally without asking the renderer.
    let bad_int = registry
        .dispatch(call("read_terminal", json!({"start_line": "nope"})))
        .await
        .unwrap();
    assert_eq!(bad_int["is_error"], json!(true), "{bad_int}");
    assert_eq!(
        bad_int["error"],
        json!("start_line and count must be integers.")
    );
    let bad_float = registry
        .dispatch(call("read_terminal", json!({"count": 2.5})))
        .await
        .unwrap();
    assert_eq!(bad_float["is_error"], json!(true), "{bad_float}");
    assert_eq!(
        bad_float["error"],
        json!("start_line and count must be integers.")
    );
    assert!(ui.take_asks().is_empty());

    // Empty, null, or missing value returns Python's no-answer message.
    for empty_reply in [json!({"value": ""}), json!({"value": null}), json!({})] {
        ui.push_reply(Ok(empty_reply));
        let empty = registry
            .dispatch(call("read_terminal", json!({})))
            .await
            .unwrap();
        assert_eq!(empty["is_error"], json!(true), "{empty}");
        assert_eq!(empty["error"], json!(READ_TERMINAL_EMPTY));
    }
    let _ = ui.take_asks();

    // Bridge errors preserve refusal details.
    ui.push_reply(Err("bridge closed".to_string()));
    let failed = registry
        .dispatch(call("read_terminal", json!({})))
        .await
        .unwrap();
    assert_eq!(failed["is_error"], json!(true), "{failed}");
    assert_eq!(
        failed["error"],
        json!("Failed to read terminal: bridge closed")
    );
    let _ = ui.take_asks();

    // read_window_below asks window.read with no caller params.
    ui.push_reply(Ok(json!({
        "value": "{\"window\":{\"app\":\"Code\",\"title\":\"main.rs\"},\"frontmost\":true,\"platform\":\"linux\"}"
    })));
    let win = registry
        .dispatch(call("read_window_below", json!({})))
        .await
        .unwrap();
    assert_eq!(win["is_error"], json!(false), "{win}");
    assert_eq!(
        win["content"],
        json!({
            "window": {"app": "Code", "title": "main.rs"},
            "frontmost": true,
            "platform": "linux",
        }),
        "{win}"
    );
    assert_eq!(
        ui.take_asks(),
        vec![("window.read".to_string(), json!({}), READ_TIMEOUT)]
    );

    // Window enumeration refusal preserves {error, platform}.
    ui.push_reply(Ok(json!({
        "value": "{\"error\":\"Wayland forbids enumeration\",\"platform\":\"linux\"}"
    })));
    let win_refused = registry
        .dispatch(call("read_window_below", json!({})))
        .await
        .unwrap();
    assert_eq!(win_refused["is_error"], json!(true), "{win_refused}");
    assert_eq!(win_refused["error"], json!("Wayland forbids enumeration"));
    assert_eq!(win_refused["platform"], json!("linux"));

    // Empty window.read value returns Python's no-answer message.
    ui.push_reply(Ok(json!({"value": ""})));
    let win_empty = registry
        .dispatch(call("read_window_below", json!({})))
        .await
        .unwrap();
    assert_eq!(win_empty["is_error"], json!(true), "{win_empty}");
    assert_eq!(win_empty["error"], json!(READ_WINDOW_BELOW_EMPTY));

    // Direct passthrough_json cases.
    assert_eq!(
        passthrough_json(json!({"value": "{\"a\":1}"})),
        json!({"a": 1})
    );
    assert_eq!(
        passthrough_json(json!({"value": "not-json"})),
        json!({"text": "not-json"})
    );
    assert_eq!(
        passthrough_json(json!({"already": "decoded"})),
        json!({"already": "decoded"})
    );
    assert_eq!(passthrough_json(json!("{\"b\":2}")), json!({"b": 2}));
    assert_eq!(passthrough_json(json!("raw")), json!({"text": "raw"}));
    assert_eq!(passthrough_json(json!(null)), json!({"text": "null"}));
}
