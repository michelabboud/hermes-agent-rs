//! Integration tests for the Slack adapter over the in-memory fake
//! transport. No network, no bound ports, dummy tokens only.

use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_gateway::{InboundMessage, OutboundMessage, PlatformAdapter};
use hermes_slack::block_kit::{actions_block, button_block, section_block};
use hermes_slack::transport::{FakeTransport, TransportError};
use hermes_slack::{STALE_AFTER, SlackAdapter, SlackConfig};

fn fake_adapter() -> (SlackAdapter, Arc<FakeTransport>) {
    let fake = Arc::new(FakeTransport::new());
    let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone());
    (adapter, fake)
}

fn outbound(chat_id: &str, text: &str, reply_to: Option<&str>) -> OutboundMessage {
    OutboundMessage {
        chat_id: chat_id.to_owned(),
        text: text.to_owned(),
        reply_to: reply_to.map(ToOwned::to_owned),
    }
}

fn message_frame(envelope_id: &str, ts: &str, thread_ts: Option<&str>, text: &str) -> String {
    let mut event = serde_json::json!({
        "type": "message", "user": "U1", "channel": "C1",
        "text": text, "ts": ts, "channel_type": "channel",
    });
    if let Some(thread) = thread_ts {
        event["thread_ts"] = serde_json::json!(thread);
    }
    serde_json::json!({
        "envelope_id": envelope_id,
        "type": "events_api",
        "accepts_response_payload": false,
        "payload": {"type": "event_callback", "event": event},
    })
    .to_string()
}

#[tokio::test]
async fn send_returns_ts_receipt_and_posts_chat_payload() {
    let (adapter, fake) = fake_adapter();
    assert_eq!(adapter.platform(), "slack");
    let receipt = adapter
        .send(&outbound("C1", "hello slack", Some("1700000000.000100")))
        .await
        .expect("send ok");
    assert_eq!(receipt, "1700000000.000000"); // first fake ts
    let posted = fake.posted_payloads();
    assert_eq!(posted.len(), 1);
    assert_eq!(posted[0]["channel"], "C1");
    assert_eq!(posted[0]["text"], "hello slack");
    assert_eq!(posted[0]["thread_ts"], "1700000000.000100");
    assert_eq!(posted[0]["mrkdwn"], true);
}

#[tokio::test]
async fn send_chunks_long_text_and_returns_last_ts() {
    let (adapter, fake) = fake_adapter();
    let long = "a".repeat(40_000);
    let receipt = adapter
        .send(&outbound("C1", &long, None))
        .await
        .expect("send ok");
    // Two chunks (39000 + 1000); receipt is the final chunk's ts.
    assert_eq!(receipt, "1700000000.000001");
    let posted = fake.posted_payloads();
    assert_eq!(posted.len(), 2);
    assert_eq!(posted[0]["text"].as_str().unwrap().chars().count(), 39000);
    assert_eq!(posted[1]["text"].as_str().unwrap().chars().count(), 1000);
}

#[tokio::test]
async fn send_rejects_empty_and_maps_api_errors() {
    let (adapter, fake) = fake_adapter();
    let err = adapter
        .send(&outbound("C1", "   ", None))
        .await
        .expect_err("empty must fail");
    assert!(matches!(err, hermes_gateway::AdapterError::Platform { .. }));
    assert!(fake.posted_payloads().is_empty());

    fake.queue_post_result(Err(TransportError::Api("channel_not_found".into())));
    let err = adapter
        .send(&outbound("Cnope", "hi", None))
        .await
        .expect_err("api error must fail");
    match err {
        hermes_gateway::AdapterError::Platform { platform, message } => {
            assert_eq!(platform, "slack");
            assert_eq!(message, "channel_not_found");
        }
        other => panic!("expected Platform error, got {other:?}"),
    }
}

#[tokio::test]
async fn send_blocks_falls_back_without_blocks_on_rejection() {
    let (adapter, fake) = fake_adapter();
    fake.queue_post_result(Err(TransportError::Api("invalid_blocks".into())));
    fake.queue_post_result(Ok("1700000009.000009".into()));
    let blocks = vec![
        section_block("pick one"),
        actions_block(vec![button_block("Yes", "act_yes", "1", Some("primary"))]),
    ];
    let receipt = adapter
        .send_blocks("C1", "pick one", &blocks, None)
        .await
        .expect("fallback send ok");
    assert_eq!(receipt, "1700000009.000009");
    let posted = fake.posted_payloads();
    assert_eq!(posted.len(), 2);
    assert_eq!(posted[0]["blocks"][0]["type"], "section");
    assert!(posted[1].get("blocks").is_none(), "retry must drop blocks");
    assert_eq!(posted[1]["text"], "pick one"); // text fallback preserved
}

#[tokio::test]
async fn inbound_loop_acks_normalizes_and_tracks_watermark() {
    let (adapter, fake) = fake_adapter();
    adapter.start().await.expect("start ok");
    fake.push_socket_frame(message_frame(
        "env-42",
        "1700000005.000005",
        Some("1700000000.000100"),
        "in thread",
    ));

    let msg: InboundMessage = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("inbound within timeout")
        .expect("one inbound");
    assert_eq!(msg.platform, "slack");
    assert_eq!(msg.chat_id, "C1");
    assert_eq!(msg.user_id, "U1");
    assert_eq!(msg.text, "in thread");
    assert_eq!(msg.message_id.as_deref(), Some("1700000005.000005"));

    // Envelope was acked on the socket.
    let sent = fake.sent_frames();
    assert_eq!(sent, vec!["{\"envelope_id\":\"env-42\"}".to_owned()]);

    // Watermark advanced to the threaded reply ts.
    assert_eq!(
        adapter
            .watermarks()
            .watermark("C1", "1700000000.000100")
            .as_deref(),
        Some("1700000005.000005")
    );

    // An older replay does not rewind the watermark.
    fake.push_socket_frame(message_frame(
        "env-43",
        "1700000001.000001",
        Some("1700000000.000100"),
        "replay",
    ));
    let replay = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("replay within timeout")
        .expect("replay inbound");
    assert_eq!(replay.text, "replay");
    assert_eq!(
        adapter
            .watermarks()
            .watermark("C1", "1700000000.000100")
            .as_deref(),
        Some("1700000005.000005")
    );
    adapter.shutdown().await;
}

#[tokio::test]
async fn malformed_frames_are_dropped_and_counted_not_fatal() {
    let (adapter, fake) = fake_adapter();
    adapter.start().await.expect("start ok");
    fake.push_socket_frame("{not json at all");
    fake.push_socket_frame(
        r#"{"envelope_id":"bad-1","type":"events_api","payload":{"type":"event_callback","event":{"type":"message","user":"U1","text":"no channel","ts":"1700000000.1"}}}"#,
    );
    fake.push_socket_frame(message_frame(
        "env-good",
        "1700000010.000010",
        None,
        "still alive",
    ));

    let msg = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("valid frame within timeout")
        .expect("valid inbound");
    assert_eq!(msg.text, "still alive");

    // Both bad frames were counted; the bad envelope was still acked.
    assert_eq!(adapter.malformed_count(), 2);
    assert!(fake.sent_frames().iter().any(|f| f.contains("bad-1")));
    adapter.shutdown().await;
}

fn managed_live(team: &str) -> hermes_slack::SlackLive {
    hermes_slack::SlackLive {
        mode: hermes_slack::SlackMode::Socket,
        team: team.to_owned(),
        checkpoint: std::path::PathBuf::from("slack-T1.json"),
        require_mention: true,
        thread_require_mention: false,
        strict_mention: false,
        ignore_other_user_mentions: false,
        thread_followup_silence: false,
        disable_dms: false,
        reply_in_thread: true,
        dm_top_level_threads_as_sessions: true,
        allowed_channels: Vec::new(),
        ignored_channels: Vec::new(),
        free_response_channels: Vec::new(),
        require_mention_channels: Vec::new(),
        commands: Vec::new(),
    }
}

fn managed_frame(envelope_id: &str, ts: &str, text: &str) -> String {
    serde_json::json!({
        "envelope_id": envelope_id,
        "type": "events_api",
        "accepts_response_payload": false,
        "payload": {
            "type": "event_callback",
            "team_id": "T1",
            "event_id": "Ev1",
            "event": {
                "type": "app_mention", "user": "U1", "channel": "C1",
                "text": text, "ts": ts, "channel_type": "channel",
            },
        },
    })
    .to_string()
}

#[tokio::test]
async fn managed_socket_ack_follows_settlement() {
    let fake = Arc::new(FakeTransport::new());
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true, "team_id": "T1", "user_id": "UBOT",
        "team": "t1", "user": "bot",
    })));
    let adapter =
        SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(managed_live("T1"));
    // Resolved by auth.test in the managed path; preset here so the RED run
    // against the legacy ack-first loop reaches intake at all.
    adapter.set_bot_user_id("UBOT");
    // Hello first: the managed socket waits up to 30 s for it.
    fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
    adapter.start().await.expect("managed start ok");

    fake.push_socket_frame(managed_frame("e1", "1.000001", "<@UBOT> hi"));
    let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("managed event within timeout")
        .expect("one managed event");
    assert_eq!(event.event_id, "1.000001");

    // Settlement-driven ACK: nothing is acknowledged before settlement.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        fake.sent_frames().iter().all(|f| !f.contains("e1")),
        "no ACK before settlement, got: {:?}",
        fake.sent_frames()
    );

    adapter.settled(&event.event_id, true).await;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if fake.sent_frames().iter().any(|f| f.contains("e1")) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "ACK never sent after settled(true)"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        fake.sent_frames()
            .iter()
            .filter(|f| f.contains("e1"))
            .count(),
        1,
        "exactly one ACK, got: {:?}",
        fake.sent_frames()
    );
    adapter.shutdown().await;
}

#[tokio::test]
async fn managed_disconnect_cancels_old_reader() {
    use hermes_gateway::messaging::LiveState;

    let fake = Arc::new(FakeTransport::new());
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true, "team_id": "T1", "user_id": "UBOT",
        "team": "t1", "user": "bot",
    })));
    let adapter =
        SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(managed_live("T1"));
    adapter.set_bot_user_id("UBOT");
    fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
    adapter.start().await.expect("managed start ok");
    assert_eq!(adapter.live_state(), Some(LiveState::Running));
    assert_eq!(fake.dial_urls().len(), 1);

    // Server-side disconnect: the managed lifecycle must cancel the
    // old reader, close the old socket, and redial a fresh URL.
    fake.set_socket_url("wss://wss-backup.slack.com/link/?ticket=fake2");
    fake.push_socket_frame(r#"{"type":"disconnect","reason":"test"}"#.to_owned());

    // Wait for the redial's fresh dial, then feed its hello + traffic.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if fake.dial_urls().len() >= 2 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no redial after disconnect"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
    fake.push_socket_frame(managed_frame("e2", "2.000002", "<@UBOT> after redial"));

    let event = tokio::time::timeout(Duration::from_secs(10), adapter.next_event())
        .await
        .expect("event after redial within timeout")
        .expect("one event after redial");
    assert_eq!(event.event_id, "2.000002");

    // Fresh URL dialed, old socket closed before the new reader ran,
    // and the lifecycle is Running again.
    let dials = fake.dial_urls();
    assert_eq!(dials.len(), 2, "exactly one redial, got: {dials:?}");
    assert_eq!(dials[1], "wss://wss-backup.slack.com/link/?ticket=fake2");
    assert!(fake.close_count() >= 1, "old socket must close");
    let events = fake.events();
    let close_at = events
        .iter()
        .position(|e| e == "close")
        .expect("a close event");
    let redial_at = events
        .iter()
        .enumerate()
        .filter(|(_, e)| *e == "dial")
        .map(|(i, _)| i)
        .nth(1)
        .expect("a second dial event");
    assert!(
        close_at < redial_at,
        "old socket must close before the new reader dials, got: {events:?}"
    );
    assert_eq!(adapter.live_state(), Some(LiveState::Running));

    // Settlement still ACKs on the new connection.
    adapter.settled(&event.event_id, true).await;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if fake.sent_frames().iter().any(|f| f.contains("e2")) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no ACK on new connection"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    adapter.shutdown().await;
}

#[tokio::test]
async fn shutdown_is_cancel_before_close_and_idempotent() {
    let (adapter, fake) = fake_adapter();
    adapter.start().await.expect("start ok");
    fake.push_socket_frame(message_frame(
        "env-1",
        "1700000001.000001",
        None,
        "before shutdown",
    ));
    let _ = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("inbound within timeout")
        .expect("one inbound");

    adapter.shutdown().await;
    // Ordered proof: ack loop cancelled (and awaited) BEFORE socket close.
    assert_eq!(
        adapter.shutdown_events(),
        vec!["ack-loop-cancelled".to_owned(), "socket-closed".to_owned()]
    );
    assert!(fake.socket_closed());

    // Channel closed: next_inbound yields None promptly.
    let after = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("next_inbound must not hang after shutdown");
    assert!(after.is_none());

    // Sends fail closed after shutdown.
    let err = adapter
        .send(&outbound("C1", "too late", None))
        .await
        .expect_err("send after shutdown must fail");
    assert!(matches!(err, hermes_gateway::AdapterError::Unavailable(_)));

    // Idempotent: second shutdown changes nothing.
    adapter.shutdown().await;
    assert_eq!(adapter.shutdown_events().len(), 2);
}

#[tokio::test]
async fn watchdog_detects_stale_socket_and_redials() {
    let (adapter, fake) = fake_adapter();
    adapter.start().await.expect("start ok");
    let now = Instant::now();
    assert!(!adapter.watchdog_stale(now), "fresh socket is not stale");
    let stale_now = now + STALE_AFTER + Duration::from_secs(1);
    assert!(adapter.watchdog_stale(stale_now));

    let redialed = adapter.tick_watchdog(stale_now).await;
    assert!(redialed, "stale tick must redial");

    // Loop is live again on the new socket.
    fake.push_socket_frame(message_frame(
        "env-wd",
        "1700000020.000020",
        None,
        "after redial",
    ));
    let msg = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("inbound after redial within timeout")
        .expect("inbound after redial");
    assert_eq!(msg.text, "after redial");
    adapter.shutdown().await;
}

#[tokio::test]
async fn ssrf_guard_blocks_fetch_before_transport() {
    let (adapter, fake) = fake_adapter();
    fake.set_fetch_result(Ok(b"png-bytes".to_vec()));

    for bad in [
        "https://user:pass@example.com/x.png",
        "ftp://example.com/x.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1/internal",
        "https://metadata.google.internal/x",
    ] {
        let err = adapter
            .fetch_media(bad)
            .await
            .expect_err("unsafe url must be rejected");
        assert!(
            matches!(err, hermes_gateway::AdapterError::Platform { .. }),
            "expected Platform error for {bad}: {err:?}"
        );
    }
    assert!(
        fake.fetch_calls().is_empty(),
        "rejected URLs must never fetch"
    );

    // Slack-CDN-only fetch: non-Slack host rejected even though generic-safe.
    let err = adapter
        .fetch_slack_file("https://example.com/files-pri/T-F/x.png")
        .await
        .expect_err("non-CDN slack file must be rejected");
    assert!(matches!(err, hermes_gateway::AdapterError::Platform { .. }));
    assert!(fake.fetch_calls().is_empty());

    // Allowed URLs reach the transport exactly once each.
    let bytes = adapter
        .fetch_media("https://example.com/x.png")
        .await
        .expect("safe fetch ok");
    assert_eq!(bytes, b"png-bytes");
    let bytes = adapter
        .fetch_slack_file("https://files.slack.com/files-pri/T123-F456/img.png")
        .await
        .expect("slack file fetch ok");
    assert_eq!(bytes, b"png-bytes");
    assert_eq!(fake.fetch_calls().len(), 2);
}

#[tokio::test]
async fn adapter_is_object_safe() {
    let (adapter, _fake) = fake_adapter();
    let boxed: Box<dyn PlatformAdapter> = Box::new(adapter);
    assert_eq!(boxed.platform(), "slack");
    let receipt = boxed
        .send(&outbound("C1", "via trait object", None))
        .await
        .expect("send via dyn");
    assert_eq!(receipt, "1700000000.000000");
    boxed.shutdown().await;
}

#[test]
fn config_requires_both_tokens() {
    // from_vars is the from_env core; exercise every missing-token branch
    // without mutating process env (unsafe set_var in edition 2024).
    let err = SlackConfig::from_vars(None, None).expect_err("missing tokens must fail");
    match &err {
        hermes_gateway::AdapterError::Unavailable(msg) => {
            assert!(msg.contains("SLACK_BOT_TOKEN"), "got: {msg}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
    let err =
        SlackConfig::from_vars(Some("xoxb-dummy".into()), None).expect_err("missing app token");
    match &err {
        hermes_gateway::AdapterError::Unavailable(msg) => {
            assert!(msg.contains("SLACK_APP_TOKEN"), "got: {msg}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
    // Blank counts as missing.
    assert!(SlackConfig::from_vars(Some("  ".into()), Some("xapp-dummy".into())).is_err());
    let cfg = SlackConfig::from_vars(Some("xoxb-dummy".into()), Some("xapp-dummy".into()))
        .expect("both tokens ok");
    assert_eq!(cfg.bot_token, "xoxb-dummy");
    assert_eq!(cfg.app_token, "xapp-dummy");
}

fn media_msg(source: hermes_gateway::MediaSource) -> hermes_gateway::MediaMessage {
    hermes_gateway::MediaMessage {
        chat_id: "C1".to_owned(),
        source,
        caption: Some("look".to_owned()),
        file_name: Some("pic.png".to_owned()),
        reply_to: None,
    }
}

#[tokio::test]
async fn edit_and_delete_call_chat_update_and_delete() {
    let (adapter, fake) = fake_adapter();
    let receipt = adapter
        .edit_message("C1", "1700000000.000100", "edited")
        .await
        .expect("edit ok");
    assert_eq!(receipt, "1700000000.000100");
    adapter
        .delete_message("C1", "1700000000.000100")
        .await
        .expect("delete ok");
    let calls = fake.api_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "chat.update");
    assert_eq!(calls[0].1["channel"], "C1");
    assert_eq!(calls[0].1["ts"], "1700000000.000100");
    assert_eq!(calls[0].1["text"], "edited");
    assert_eq!(calls[1].0, "chat.delete");
    assert_eq!(calls[1].1["ts"], "1700000000.000100");
}

#[tokio::test]
async fn edit_over_limit_is_named_error_without_call() {
    let (adapter, fake) = fake_adapter();
    let long = "a".repeat(39_001);
    let err = adapter
        .edit_message("C1", "1700000000.000100", &long)
        .await
        .expect_err("over-limit edit rejected");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert!(fake.api_calls().is_empty());
}

#[tokio::test]
async fn reactions_strip_colons_and_call_add_remove() {
    let (adapter, fake) = fake_adapter();
    adapter
        .add_reaction("C1", "1700000000.000100", ":thumbsup:")
        .await
        .expect("add ok");
    adapter
        .remove_reaction("C1", "1700000000.000100", "thumbsup")
        .await
        .expect("remove ok");
    let calls = fake.api_calls();
    assert_eq!(calls[0].0, "reactions.add");
    assert_eq!(calls[0].1["name"], "thumbsup");
    assert_eq!(calls[0].1["timestamp"], "1700000000.000100");
    assert_eq!(calls[1].0, "reactions.remove");
}

#[tokio::test]
async fn get_chat_info_maps_conversations_info() {
    let (adapter, fake) = fake_adapter();
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "channel": {"name": "general", "is_im": false}
    })));
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "channel": {"is_im": true}
    })));
    let info = adapter.get_chat_info("C1").await.expect("chat info ok");
    assert_eq!(info.name, "general");
    assert_eq!(info.chat_type, "group");
    let dm = adapter.get_chat_info("D1").await.expect("dm info ok");
    assert_eq!(dm.name, "D1");
    assert_eq!(dm.chat_type, "dm");
    assert_eq!(fake.api_calls()[0].0, "conversations.info");
}

#[tokio::test]
async fn send_media_runs_external_upload_flow() {
    let (adapter, fake) = fake_adapter();
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "upload_url": "https://upload.slack.test/abc",
        "file_id": "F123"
    })));
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "files": [{"id": "F123"}]
    })));
    let receipt = adapter
        .send_media(&media_msg(hermes_gateway::MediaSource::Bytes(
            b"PNGDATA".to_vec(),
        )))
        .await
        .expect("upload ok");
    assert_eq!(receipt, "F123");
    let calls = fake.api_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "files.getUploadURLExternal");
    assert_eq!(calls[0].1["filename"], "pic.png");
    assert_eq!(calls[0].1["length"], 7);
    let puts = fake.put_calls();
    assert_eq!(puts.len(), 1);
    assert_eq!(puts[0].0, "https://upload.slack.test/abc");
    assert_eq!(puts[0].1, b"PNGDATA");
    assert_eq!(calls[1].0, "files.completeUploadExternal");
    assert_eq!(calls[1].1["files"][0]["id"], "F123");
    assert_eq!(calls[1].1["channel_id"], "C1");
    assert_eq!(calls[1].1["initial_comment"], "look");
}

#[tokio::test]
async fn send_voice_uploads_like_media_and_typing_is_named_refusal() {
    let (adapter, fake) = fake_adapter();
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "upload_url": "https://upload.slack.test/xyz",
        "file_id": "F999"
    })));
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "files": [{"id": "F999"}]
    })));
    let mut voice = media_msg(hermes_gateway::MediaSource::Bytes(b"OGG".to_vec()));
    voice.file_name = Some("note.ogg".to_owned());
    let receipt = adapter.send_voice(&voice).await.expect("voice ok");
    assert_eq!(receipt, "F999");

    let caps = adapter.capabilities();
    assert!(caps.media_send && caps.voice_send && caps.edit_message);
    assert!(caps.delete_message && caps.reactions && caps.chat_info);
    assert!(!caps.typing, "slack typing needs a thread_ts");
    let err = adapter
        .send_typing("C1")
        .await
        .expect_err("typing refused by name");
    match err {
        hermes_gateway::AdapterError::Unsupported {
            platform,
            operation,
        } => {
            assert_eq!(platform, "slack");
            assert!(operation.contains("send_typing"), "{operation}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}
