//! SimpleX platform factory: builds one profile's SimpleX [`Binding`]
//! over an operator-run `simplex-chat` daemon WebSocket.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.simplex`)
//! and its isolated secrets are read — never the process environment
//! or another profile.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the
//! platform. An explicit `ws_url` (`SIMPLEX_WS_URL`) is required; the
//! upstream conventional `ws://127.0.0.1:5225` is not an ambient
//! default. URLs must pass [`trusted_ws_url`] (`wss://` anywhere, or
//! `ws://` on a literal loopback IP; no credentials or fragment).
//!
//! **Unsupported.** Explicitly setting `auto_accept` /
//! `SIMPLEX_AUTO_ACCEPT` to `true` fails with
//! [`ERR_AUTO_ACCEPT_UNSUPPORTED`].
//!
//! **Grants.** `allowed_users` / `SIMPLEX_ALLOWED_USERS` accepts
//! numeric contact ids; `allow_all_users` / `SIMPLEX_ALLOW_ALL_USERS`
//! defaults to `false`. `group_allowed` / `SIMPLEX_GROUP_ALLOWED`
//! defaults empty (no groups) and is enforced by [`SimplexAdapter`]
//! against numeric group ids (or `"*"`) without granting sender access
//! in [`Binding::group_users`].

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::simplex::{
    PLATFORM, SimplexAdapter, SimplexConfig, WsSimplexTransport, is_decimal_id,
};
use hermes_platforms::transport::ws::trusted_ws_url;
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "simplex: profile name is invalid";
/// Enabled (or partially configured) without an explicit WebSocket URL.
pub const ERR_NOT_CONFIGURED: &str = "simplex: configure ws_url (or SIMPLEX_WS_URL)";
/// The configured WebSocket URL is refused by the WebSocket URL policy.
pub const ERR_WS_URL: &str = "simplex: ws_url is refused (use wss, or ws on a literal \
     loopback IP; no credentials or fragment)";
/// Contact auto-accept is not supported by this text adapter.
pub const ERR_AUTO_ACCEPT_UNSUPPORTED: &str =
    "simplex: auto_accept / SIMPLEX_AUTO_ACCEPT is not supported";
/// `auto_accept` / `SIMPLEX_AUTO_ACCEPT` is not a recognised boolean.
pub const ERR_AUTO_ACCEPT: &str =
    "simplex: auto_accept / SIMPLEX_AUTO_ACCEPT must be true or false";
/// `allow_all_users` / `SIMPLEX_ALLOW_ALL_USERS` is not a recognised boolean.
pub const ERR_ALLOW_ALL: &str =
    "simplex: allow_all_users / SIMPLEX_ALLOW_ALL_USERS must be true or false";
/// `allowed_users` / `SIMPLEX_ALLOWED_USERS` contains a non-numeric id.
pub const ERR_ALLOWED_USERS: &str =
    "simplex: allowed_users / SIMPLEX_ALLOWED_USERS entries must be numeric contact ids";
/// `group_allowed` / `SIMPLEX_GROUP_ALLOWED` contains an invalid entry.
pub const ERR_GROUP_ALLOWED: &str =
    "simplex: group_allowed / SIMPLEX_GROUP_ALLOWED entries must be numeric group ids or '*'";

/// The registered [`super::Factory`]: build the SimpleX adapter and
/// its single WebSocket worker. No network happens here.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_inner(boot).map(|opt| opt.map(|(binding, _)| binding))
}

fn build_inner(
    boot: &Boot<'_>,
) -> Result<Option<(Binding, Arc<WsSimplexTransport>)>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    if bool_setting(
        boot,
        extra,
        "auto_accept",
        "SIMPLEX_AUTO_ACCEPT",
        false,
        ERR_AUTO_ACCEPT,
    )? {
        return Err(ERR_AUTO_ACCEPT_UNSUPPORTED);
    }

    let ws_url = setting(boot, PLATFORM, "ws_url", "SIMPLEX_WS_URL");
    let Some(ws_url) = ws_url else {
        let partial = has_any_setting(boot, extra);
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if partial => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    };

    let parsed_url = trusted_ws_url(&ws_url).map_err(|_| ERR_WS_URL)?;
    let validated_url = if parsed_url.path() == "/" && parsed_url.query().is_none() {
        parsed_url.as_str().trim_end_matches('/').to_owned()
    } else {
        parsed_url.as_str().to_owned()
    };

    let allowed_users = parse_id_list(
        boot,
        extra,
        "allowed_users",
        "SIMPLEX_ALLOWED_USERS",
        false,
        ERR_ALLOWED_USERS,
    )?;
    let group_allowed_set = parse_id_list(
        boot,
        extra,
        "group_allowed",
        "SIMPLEX_GROUP_ALLOWED",
        true,
        ERR_GROUP_ALLOWED,
    )?;
    let mut group_allow_from: Vec<String> = group_allowed_set.into_iter().collect();
    group_allow_from.sort();

    let allow_all_users = bool_setting(
        boot,
        extra,
        "allow_all_users",
        "SIMPLEX_ALLOW_ALL_USERS",
        false,
        ERR_ALLOW_ALL,
    )?;
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = SimplexConfig {
        ws_url: Some(validated_url.clone()),
        group_allow_from,
    };
    let ws = Arc::new(WsSimplexTransport::new(validated_url.clone()));
    let inner = Arc::new(SimplexAdapter::new(ws.clone(), config));
    let worker_ws = Arc::clone(&ws);
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), move |adapter| {
        Box::pin(async move {
            worker_ws.run_ws_loop(adapter).await;
        })
    }));

    let binding = Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: validated_url,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::Off,
    };
    Ok(Some((binding, ws)))
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn has_any_setting(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> bool {
    let extra_set = extra.is_some_and(|map| {
        [
            "ws_url",
            "group_allowed",
            "allowed_users",
            "allow_all_users",
            "auto_accept",
        ]
        .iter()
        .any(|key| map.get(*key).is_some_and(|value| !value.is_null()))
    });
    let env_set = [
        "SIMPLEX_WS_URL",
        "SIMPLEX_GROUP_ALLOWED",
        "SIMPLEX_ALLOWED_USERS",
        "SIMPLEX_ALLOW_ALL_USERS",
        "SIMPLEX_AUTO_ACCEPT",
    ]
    .iter()
    .any(|key| secret_text(boot, key).is_some());
    extra_set || env_set
}

fn parse_id_list(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    allow_wildcard: bool,
    err: &'static str,
) -> Result<HashSet<String>, &'static str> {
    let ids = match secret_text(boot, env) {
        Some(text) => parse_allowlist(&text),
        None => match extra.and_then(|map| map.get(key)) {
            None | Some(Value::Null) => HashSet::new(),
            Some(Value::Array(items)) => {
                let mut set = HashSet::new();
                for item in items {
                    let id = match item {
                        Value::String(s) => s.trim().to_owned(),
                        Value::Number(n) => n.to_string(),
                        _ => return Err(err),
                    };
                    if !id.is_empty() {
                        set.insert(id);
                    }
                }
                set
            }
            Some(Value::String(text)) => parse_allowlist(text),
            Some(Value::Number(id)) => [id.to_string()].into(),
            Some(_) => return Err(err),
        },
    };
    if ids
        .iter()
        .any(|id| !((allow_wildcard && id == "*") || is_decimal_id(id)))
    {
        return Err(err);
    }
    Ok(ids)
}

fn bool_setting(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    default: bool,
    err: &'static str,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_flag(&raw).ok_or(err);
    }
    match extra.and_then(|map| map.get(key)) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(err),
        Some(_) => Err(err),
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use futures::{SinkExt, StreamExt};
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{AdapterError, Kind, OutboundMessage};
    use hermes_platforms::simplex::SimplexTransport;
    use serde_json::{Value, json};
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;
    use tokio_tungstenite::tungstenite::Message;

    use super::{
        ERR_ALLOW_ALL, ERR_ALLOWED_USERS, ERR_AUTO_ACCEPT, ERR_AUTO_ACCEPT_UNSUPPORTED,
        ERR_GROUP_ALLOWED, ERR_NOT_CONFIGURED, ERR_WS_URL, build, build_inner,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Boot, ReplyMode};

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn boot<'a>(
        profile: &'a ProfileInfo,
        config: &'a Value,
        secrets: &'a ProfileSecrets,
    ) -> Boot<'a> {
        Boot {
            profile,
            config,
            secrets,
        }
    }

    #[tokio::test]
    async fn simplex_websocket_receives_and_writes_to_numeric_chat() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ws");
        let port = listener.local_addr().expect("addr").port();
        let (received_send_tx, received_send_rx) = tokio::sync::oneshot::channel::<Value>();
        let (call_closed_tx, call_closed_rx) = tokio::sync::oneshot::channel::<Value>();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("accept ws");
            let mut ws = accept_async(stream).await.expect("ws handshake");

            let batch = json!({
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [
                        {
                            "chatInfo": {
                                "type": "direct",
                                "contact": {"contactId": 5, "localDisplayName": "Alice"}
                            },
                            "chatItem": {
                                "chatDir": {"type": "directRcv"},
                                "meta": {"itemId": 12, "itemTs": "2026-01-02T03:04:05Z"},
                                "content": {
                                    "type": "rcvMsgContent",
                                    "msgContent": {"type": "text", "text": "hi"}
                                }
                            }
                        },
                        {
                            "chatInfo": {
                                "type": "direct",
                                "contact": {"contactId": 5}
                            },
                            "chatItem": {
                                "chatDir": {"type": "directSnd"},
                                "meta": {"itemId": 13, "itemTs": "2026-01-02T03:04:06Z"},
                                "content": {
                                    "type": "rcvMsgContent",
                                    "msgContent": {"type": "text", "text": "own echo"}
                                }
                            }
                        }
                    ]
                }
            });
            ws.send(Message::Text(batch.to_string().into()))
                .await
                .expect("send batch");

            // Read outbound /_send frame and deliberately send no reply.
            let send_msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("send frame in time")
                .expect("stream item")
                .expect("ws ok");
            let Message::Text(send_text) = send_msg else {
                panic!("expected text frame, got {send_msg:?}");
            };
            let send_frame = serde_json::from_str::<Value>(send_text.as_str()).expect("send json");
            let _ = received_send_tx.send(send_frame);

            // Wait for the pending call frame, then close immediately without replying.
            let call_msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("call frame in time")
                .expect("stream item")
                .expect("ws ok");
            let Message::Text(call_text) = call_msg else {
                panic!("expected text frame, got {call_msg:?}");
            };
            let call_frame = serde_json::from_str::<Value>(call_text.as_str()).expect("call json");
            let _ = call_closed_tx.send(call_frame);
            let _ = ws.close(None).await;
            drop(ws);
        });

        let home = tempfile::tempdir().expect("profile home");
        let ws_url = format!("ws://127.0.0.1:{port}");
        let config = json!({
            "platforms": {
                "simplex": {
                    "extra": {
                        "ws_url": ws_url,
                        "allowed_users": ["5"]
                    }
                }
            }
        });
        let info = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let (binding, transport) = build_inner(&boot(&info, &config, &secrets))
            .expect("factory ok")
            .expect("simplex binding");

        assert_eq!(binding.account, ws_url);
        assert!(binding.webhook.is_none());
        assert_eq!(binding.reply, ReplyMode::Off);
        assert_eq!(binding.adapter.platform(), "simplex");

        binding.adapter.start().await.expect("adapter start");

        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("event in time")
            .expect("one event");
        assert_eq!(event.event_id, "12");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, "5");
        assert_eq!(event.msg.user_id, "5");
        assert_eq!(event.msg.text, "hi");
        assert_eq!(event.msg.message_id.as_deref(), Some("12"));

        // Non-numeric target is refused without touching the socket.
        let bad = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "5 /delete".to_owned(),
                text: "blocked".to_owned(),
                reply_to: None,
            })
            .await
            .expect_err("non-numeric chat id refused");
        assert!(matches!(bad, AdapterError::Malformed { .. }));

        // Outgoing send completes right after socket write even with no daemon reply.
        let receipt = tokio::time::timeout(
            Duration::from_secs(5),
            binding.adapter.send(&OutboundMessage {
                chat_id: "5".to_owned(),
                text: "pong".to_owned(),
                reply_to: None,
            }),
        )
        .await
        .expect("send completes promptly")
        .expect("send ok");
        assert!(!receipt.is_empty());

        let sent = received_send_rx.await.expect("server got send frame");
        assert!(
            sent["corrId"]
                .as_str()
                .expect("corrId")
                .starts_with("hermes-")
        );
        let cmd = sent["cmd"].as_str().expect("cmd");
        let items_raw = cmd
            .strip_prefix("/_send @5 json ")
            .expect("structured numeric send cmd");
        let items = serde_json::from_str::<Value>(items_raw).expect("items json");
        assert_eq!(
            items,
            json!([{"msgContent": {"type": "text", "text": "pong"}}])
        );

        // Own echo was filtered so no second event arrives.
        assert!(
            tokio::time::timeout(Duration::from_millis(200), binding.adapter.next_event())
                .await
                .is_err(),
            "expected exactly one inbound event"
        );

        // Close connection while a correlated call is pending: fails promptly with Unavailable.
        let ws_call = Arc::clone(&transport);
        let pending_call =
            tokio::spawn(async move { ws_call.call_checked(&json!({"cmd": "/contacts"})).await });
        let call_frame = tokio::time::timeout(Duration::from_secs(5), call_closed_rx)
            .await
            .expect("server received call frame")
            .expect("call frame delivered");
        assert!(
            call_frame["corrId"]
                .as_str()
                .expect("corrId")
                .starts_with("hermes-")
        );
        assert_eq!(call_frame["cmd"], "/contacts");

        let call_err = tokio::time::timeout(Duration::from_secs(5), pending_call)
            .await
            .expect("pending call fails promptly on EOF")
            .expect("call task joins")
            .expect_err("call must fail on EOF");
        assert!(
            matches!(call_err, AdapterError::Unavailable(_)),
            "expected Unavailable, got {call_err:?}"
        );

        binding.adapter.shutdown().await;
        server.abort();
    }

    #[test]
    fn simplex_factory_gating_and_policy_validation() {
        let home = tempfile::tempdir().expect("profile home");
        let info = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Absent config stays omitted (no ambient ws://127.0.0.1:5225 default).
        assert!(
            build(&boot(&info, &json!({}), &secrets))
                .expect("ok")
                .is_none()
        );

        // Explicit enabled=false wins over valid config and over auto_accept=true.
        let disabled = json!({
            "platforms": {
                "simplex": {
                    "enabled": false,
                    "extra": {
                        "ws_url": "ws://127.0.0.1:5225",
                        "auto_accept": true
                    }
                }
            }
        });
        assert!(
            build(&boot(&info, &disabled, &secrets))
                .expect("ok")
                .is_none()
        );

        // Partial config and enabled=true without ws_url fail loudly.
        let enabled_empty = json!({"platforms": {"simplex": {"enabled": true}}});
        assert_eq!(
            build(&boot(&info, &enabled_empty, &secrets)).err(),
            Some(ERR_NOT_CONFIGURED)
        );
        let partial = json!({"platforms": {"simplex": {"extra": {"allowed_users": ["5"]}}}});
        assert_eq!(
            build(&boot(&info, &partial, &secrets)).err(),
            Some(ERR_NOT_CONFIGURED)
        );

        // auto_accept=true is refused via config and scoped env.
        let auto_cfg = json!({
            "platforms": {
                "simplex": {
                    "extra": {
                        "ws_url": "ws://127.0.0.1:5225",
                        "auto_accept": true
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&info, &auto_cfg, &secrets)).err(),
            Some(ERR_AUTO_ACCEPT_UNSUPPORTED)
        );
        let auto_secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("SIMPLEX_AUTO_ACCEPT", "true")]),
            home.path(),
            None,
        );
        let auto_off_cfg = json!({
            "platforms": {
                "simplex": {
                    "extra": {
                        "ws_url": "ws://127.0.0.1:5225",
                        "auto_accept": false
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&info, &auto_off_cfg, &auto_secrets)).err(),
            Some(ERR_AUTO_ACCEPT_UNSUPPORTED)
        );

        // Invalid boolean flags fail with fixed errors.
        let bad_auto = json!({
            "platforms": {"simplex": {"extra": {"ws_url": "ws://127.0.0.1:5225", "auto_accept": "maybe"}}}
        });
        assert_eq!(
            build(&boot(&info, &bad_auto, &secrets)).err(),
            Some(ERR_AUTO_ACCEPT)
        );
        let bad_allow_all = json!({
            "platforms": {"simplex": {"extra": {"ws_url": "ws://127.0.0.1:5225", "allow_all_users": 2}}}
        });
        assert_eq!(
            build(&boot(&info, &bad_allow_all, &secrets)).err(),
            Some(ERR_ALLOW_ALL)
        );

        // Non-loopback ws://, hostname localhost, credentials, and fragments are refused.
        for bad_url in [
            "ws://example.com:5225",
            "ws://localhost:5225",
            "wss://user:pass@example.com:5225",
            "wss://example.com:5225#frag",
        ] {
            let cfg = json!({"platforms": {"simplex": {"extra": {"ws_url": bad_url}}}});
            assert_eq!(
                build(&boot(&info, &cfg, &secrets)).err(),
                Some(ERR_WS_URL),
                "bad url must be refused: {bad_url}"
            );
        }

        // Non-numeric allowlist entries are rejected.
        let bad_users = json!({
            "platforms": {"simplex": {"extra": {"ws_url": "ws://127.0.0.1:5225", "allowed_users": ["alice"]}}}
        });
        assert_eq!(
            build(&boot(&info, &bad_users, &secrets)).err(),
            Some(ERR_ALLOWED_USERS)
        );
        let bad_groups = json!({
            "platforms": {"simplex": {"extra": {"ws_url": "ws://127.0.0.1:5225", "group_allowed": ["dev"]}}}
        });
        assert_eq!(
            build(&boot(&info, &bad_groups, &secrets)).err(),
            Some(ERR_GROUP_ALLOWED)
        );

        // Valid config sets account, keeps group_allowed out of sender grants, defaults allow_all=false.
        let valid = json!({
            "platforms": {
                "simplex": {
                    "extra": {
                        "ws_url": "ws://127.0.0.1:5225",
                        "allowed_users": ["5"],
                        "group_allowed": ["42"]
                    }
                }
            }
        });
        let binding = build(&boot(&info, &valid, &secrets))
            .expect("valid ok")
            .expect("binding");
        assert_eq!(binding.account, "ws://127.0.0.1:5225");
        assert!(binding.admission.allowed_users.contains("5"));
        assert!(!binding.admission.allow_all_users);
        assert!(binding.admission.allowed_chats.is_empty());
        assert!(binding.group_users.is_empty());
    }
}
