use super::*;
use serde_json::{Value, json};

fn policy(rules: Value) -> Value {
    json!({"approvals": {"tools": rules}})
}

#[test]
fn policy_strictest_matching_verb_wins_and_explains_all_matches() {
    let config = policy(json!({
        "send_message": "allow",
        "send_*": " ASK ",
        "send_message(target=telegram:*)": "deny",
        "unrelated": "deny"
    }));
    let asked = evaluate(&config, "SEND_MESSAGE", &json!({"target": "mail"})).unwrap();
    assert_eq!(asked.verb, Verb::Ask);
    assert_eq!(asked.deciding_rules, ["send_*"]);
    assert_eq!(asked.matched.len(), 2);
    assert!(
        asked
            .matched
            .iter()
            .any(|entry| entry.rule == "send_message" && entry.verb == Verb::Allow)
    );
    let blocked = evaluate(
        &config,
        "send_message",
        &json!({"target": "  TELEGRAM:123  "}),
    )
    .unwrap();
    assert_eq!(blocked.verb, Verb::Deny);
    assert_eq!(blocked.deciding_rules, ["send_message(target=telegram:*)"]);
    assert_eq!(blocked.matched.len(), 3);
    assert_eq!(serde_json::to_value(Verb::Deny).unwrap(), "deny");
    assert_eq!(
        serde_json::to_value(&blocked.matched)
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let tied = evaluate(
        &policy(json!({"send_*": "deny", "send_message": "deny"})),
        "send_message",
        &json!({}),
    )
    .unwrap();
    assert_eq!(tied.deciding_rules.len(), 2);
}

#[test]
fn policy_empty_or_absent_maps_allow_but_every_invalid_rule_fails_closed() {
    for config in [
        json!({}),
        json!({"approvals": null}),
        json!({"approvals": {}}),
        json!({"approvals": {"tools": null}}),
        policy(json!({})),
    ] {
        let result = evaluate(&config, "anything", &json!({})).unwrap();
        assert_eq!(result.verb, Verb::Allow);
        assert!(result.matched.is_empty());
    }
    for config in [
        json!(null),
        json!([]),
        json!({"approvals": []}),
        json!({"approvals": true}),
        policy(json!([])),
        policy(json!("allow")),
        policy(json!({"": "allow"})),
        policy(json!({"   ": "deny"})),
        policy(json!({"unrelated": "maybe"})),
        policy(json!({"unrelated": false})),
        policy(json!({"unrelated": {"verb": "deny"}})),
        policy(json!({"foo(": "allow"})),
        policy(json!({"foo)": "allow"})),
        policy(json!({"foo(path=x": "deny"})),
        policy(json!({"foo(1path=x)": "deny"})),
        policy(json!({"foo(path=x\ny)": "deny"})),
        policy(json!({"foo()(path=x)": "deny"})),
    ] {
        assert!(
            evaluate(&config, "different_tool", &json!({})).is_err(),
            "{config}"
        );
    }
}

#[test]
fn policy_targeted_values_keep_parentheses_and_match_scalars_and_nested_values() {
    let config = policy(json!({"read_file(path=file(1).txt)": "deny"}));
    assert_eq!(
        evaluate(&config, "read_file", &json!({"path": "file(1).txt"}))
            .unwrap()
            .verb,
        Verb::Deny
    );
    assert_eq!(
        evaluate(&config, "read_file", &json!({"path": "file.txt"}))
            .unwrap()
            .verb,
        Verb::Allow
    );
    assert_eq!(
        evaluate(
            &policy(json!({"t(argé=x)": "deny"})),
            "t",
            &json!({"argé": "x"})
        )
        .unwrap()
        .verb,
        Verb::Deny
    );
    for (glob, args) in [
        ("true", json!({"value": true})),
        ("42", json!({"value": 42})),
        ("", json!({})),
        ("", json!({"value": null})),
        (
            "needle",
            json!({"value": {"one": ["safe", {"two": "needle"}]}}),
        ),
        ("*needle*", json!({"value": ["safe", "needle"]})),
    ] {
        let key = format!("tool(value={glob})");
        assert_eq!(
            evaluate(&policy(json!({(key): "deny"})), "tool", &args)
                .unwrap()
                .verb,
            Verb::Deny
        );
    }
    assert_eq!(
        evaluate(
            &policy(json!({"t(Value=x)": "deny"})),
            "t",
            &json!({"value": "x"})
        )
        .unwrap()
        .verb,
        Verb::Allow
    );
}

#[test]
fn policy_recipient_rules_see_every_address_without_losing_exact_value_matching() {
    let config =
        policy(json!({"deliver(to=*@blocked.example)": "deny", "deliver(path=notes.txt)": "deny"}));
    let addresses = [
        json!("bad@blocked.example, ok@a.example"),
        json!("ok@a.example; bad@blocked.example"),
        json!("Bob <bad@BLOCKED.example>"),
        json!(["ok@a.example", {"email": "Bob <bad@blocked.example>"}]),
        json!({"primary": "ok@a.example", "cc": ["bad@blocked.example"]}),
        json!("  bad@blocked.example \n"),
        json!("\"Bob, Jr\" <bad@blocked.example>"),
        json!("bad@blocked.example (Bob, Jr)"),
        json!("bad @ blocked.example"),
        json!("Bob <bad@(c)blocked.example>"),
        json!("Bob <bad@ (work) blocked.example>"),
        json!("bad@blocked . example"),
        json!(format!(
            "{}bad@blocked.example{}",
            "(".repeat(3000),
            ")".repeat(3000)
        )),
        json!(format!(
            "{}bad@blocked.example",
            "ok@a.example, ".repeat(20_000)
        )),
    ];
    for recipient in addresses {
        assert_eq!(
            evaluate(&config, "deliver", &json!({"to": recipient}))
                .unwrap()
                .verb,
            Verb::Deny
        );
    }
    for args in [
        json!({"to": "ok@a.example, Bob <bob@ok.example>"}),
        json!({"path": "notes.txt.bak"}),
    ] {
        assert_eq!(
            evaluate(&config, "deliver", &args).unwrap().verb,
            Verb::Allow
        );
    }
    assert_eq!(
        evaluate(&config, "deliver", &json!({"path": "notes.txt"}))
            .unwrap()
            .verb,
        Verb::Deny
    );
}

#[test]
fn policy_send_message_action_uses_the_handlers_exact_default_behavior() {
    let config = policy(json!({"send_message(action=send)": "ask"}));
    for args in [
        json!({}),
        json!({"action": null}),
        json!({"action": false}),
        json!({"action": " list "}),
        json!({"action": "LIST"}),
        json!({"action": "invalid"}),
    ] {
        assert_eq!(
            evaluate(&config, "send_message", &args).unwrap().verb,
            Verb::Ask
        );
    }
    for action in ["list", "react", "unreact"] {
        assert_eq!(
            evaluate(&config, "send_message", &json!({"action": action}))
                .unwrap()
                .verb,
            Verb::Allow
        );
    }
}

#[test]
fn policy_globs_match_python_fnmatch_character_classes_and_literal_unclosed_brackets() {
    for (pattern, value, expected) in [
        ("tool[ab]", "toola", true),
        ("tool[ab]", "toolc", false),
        ("tool[!ab]", "toolc", true),
        ("tool[!ab]", "toola", false),
        ("tool[]a]", "tool]", true),
        ("tool[", "tool[", true),
        ("tool[z-a]", "toolz", false),
        ("tool[!z-a]", "toolz", true),
        ("tool[a--b]", "toola", false),
        ("tool[a--b]", "toolb", true),
        ("tool[&|~]", "tool&", true),
        ("t??l*", "tool_name", true),
        ("tool\\*", "tool\\suffix", true),
    ] {
        let config = policy(json!({(pattern): "deny"}));
        let result = evaluate(&config, value, &json!({})).unwrap();
        assert_eq!(result.verb == Verb::Deny, expected, "{pattern}/{value}");
    }
}

#[test]
fn policy_grant_keys_are_canonical_exact_invocation_bound_and_match_python_fixture() {
    let args = json!({"to": "alice", "amount": 1, "labels": ["é", "β"]});
    assert_eq!(
        grant_key("send_message", &args),
        "tool_policy:send_message:1e634db3d78426b5"
    );
    let reordered: Value =
        serde_json::from_str(r#"{"labels":["é","β"],"amount":1,"to":"alice"}"#).unwrap();
    assert_eq!(
        grant_key("send_message", &args),
        grant_key("send_message", &reordered)
    );
    assert_ne!(
        grant_key("send_message", &args),
        grant_key(
            "send_message",
            &json!({"to": "bob", "amount": 1, "labels": ["é", "β"]})
        )
    );
    assert_ne!(
        grant_key("send_message", &args),
        grant_key("draft_message", &args)
    );
    assert_ne!(
        grant_key("t", &json!({"api_key": "secret-one"})),
        grant_key("t", &json!({"api_key": "secret-two"}))
    );
    assert!(!grant_key("t", &json!({"password": "secret-one"})).contains("secret-one"));
    assert_eq!(
        grant_key(
            "t",
            &json!({"tiny": 1e-5, "large": 1e20, "zero": -0.0, "whole": 1.0})
        ),
        "tool_policy:t:f5920444fc6b5d56"
    );
}

#[test]
fn policy_invocation_display_redacts_nested_secret_fields_and_shapes_before_unicode_cap() {
    let token = [
        "sk",
        "-proj-",
        "0123456789AbCdEfGhIjKlMnOpQrStUvWxYzNbY3",
        "4567890123456789",
    ]
    .concat();
    let args = json!({"a": "é".repeat(552), "body": token, "nested": {"clientSecret": "unshaped-client-secret", "password": "small-passphrase"}});
    let shown = display_invocation("deliver", &args);
    for secret in [
        token.as_str(),
        "NbY3",
        "unshaped-client-secret",
        "small-passphrase",
    ] {
        assert!(!shown.contains(secret), "{shown}");
    }
    assert!(shown.starts_with("deliver "));
    assert!(shown.chars().count() < 700);
    let short = display_invocation(
        "deliver",
        &json!({"to": "alice", "auth": {"refresh_token": "tiny-secret"}}),
    );
    assert!(short.contains("alice"));
    assert!(!short.contains("tiny-secret"));
}

#[test]
fn policy_invocation_display_hides_browser_typed_values_but_keeps_targets() {
    for (name, args, target) in [
        (
            "browser_exec",
            json!({"action": "fill_input", "selector": "#pin", "text": "unshaped-private-input"}),
            "#pin",
        ),
        (
            "browser_exec",
            json!({"action": "fill_ref", "ref": "field-42", "text": "unshaped-private-input"}),
            "field-42",
        ),
        (
            "browser_exec",
            json!({"action": "fill_form", "selector": "#form", "fields": [{"selector": "#pin", "value": "unshaped-private-input"}]}),
            "#form",
        ),
        (
            "browser_cdp",
            json!({"method": "Input.insertText", "params": {"text": "unshaped-private-input"}}),
            "Input.insertText",
        ),
        (
            "browser_cdp",
            json!({"method": "Input.dispatchKeyEvent", "params": {"text": "unshaped-private-input", "unmodifiedText": "unshaped-private-input"}}),
            "Input.dispatchKeyEvent",
        ),
    ] {
        let shown = display_invocation(name, &args);
        assert!(!shown.contains("unshaped-private-input"), "{shown}");
        assert!(shown.contains(target), "{shown}");
    }
}
