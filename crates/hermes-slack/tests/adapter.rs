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

fn slash_live() -> hermes_slack::SlackLive {
    hermes_slack::SlackLive {
        mode: hermes_slack::SlackMode::Events,
        team: "T1".to_owned(),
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
        commands: vec!["model".to_owned(), "compress".to_owned(), "help".to_owned()],
    }
}

/// Minimal `application/x-www-form-urlencoded` encoder for the test
/// fixtures below (unreserved chars pass through, space becomes `+`).
fn form_encode(raw: &str) -> String {
    let mut out = String::new();
    for byte in raw.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn slash_form(command: &str, text: &str, trigger_id: &str) -> String {
    format!(
        "team_id=T1&channel_id=C1&user_id=U1&command={}&text={}&trigger_id={}",
        form_encode(command),
        form_encode(text),
        form_encode(trigger_id),
    )
}

fn sha_hex(raw: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn block_actions_form(trigger_id: &str, action_value: &str, prompt_ts: &str) -> String {
    let payload = serde_json::json!({
        "type": "block_actions",
        "team": {"id": "T1"},
        "user": {"id": "U1", "name": "alice"},
        "channel": {"id": "C1", "name": "general"},
        "trigger_id": trigger_id,
        "message": {"ts": prompt_ts, "text": "pick one"},
        "container": {"message_ts": prompt_ts},
        "actions": [{"action_id": "hermes_choice", "value": action_value}],
    });
    format!("payload={}", form_encode(&payload.to_string()))
}

async fn next_event(adapter: &hermes_slack::SlackAdapter) -> hermes_gateway::messaging::Event {
    tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("event within timeout")
        .expect("one event")
}

/// S4: `/hermes <subcommand>` maps to its slash (private), while other
/// text after `/hermes` is an ordinary public question. Private command
/// replies leave through `chat.postEphemeral`; public answers through
/// the public `chat.postMessage` path.
#[tokio::test]
async fn slash_hermes_maps_command_and_free_text() {
    let fake = Arc::new(FakeTransport::new());
    let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(slash_live());
    adapter.set_bot_user_id("UBOT");

    // `/hermes model x` is the `/model x` command: private.
    let body = slash_form("/hermes", "model x", "trig-command-1");
    let settled = adapter
        .offer_form(&body)
        .expect("slash admitted")
        .expect("slash enqueued");
    let event = next_event(&adapter).await;
    assert_eq!(event.msg.text, "/model x");
    assert_eq!(event.msg.user_id, "U1");
    assert_eq!(event.msg.chat_id, "C1");
    assert_eq!(
        event.event_id,
        format!("slash:{}", sha_hex("trig-command-1"))
    );
    assert!(event.addressed);
    assert!(adapter.private_reply(&event));
    let serialized = serde_json::to_string(&event).expect("event serializes");
    assert!(
        !serialized.contains("trig-command-1"),
        "trigger id must not persist in the event: {serialized}"
    );
    assert!(
        !serialized.contains("response_url"),
        "capability URL must not persist in the event: {serialized}"
    );
    adapter.settled(&event.event_id, true).await;
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), settled)
            .await
            .expect("settlement within timeout")
            .expect("settlement channel open"),
        true
    );
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "message_ts": "1.000100",
    })));
    let receipt = adapter
        .send_for(&event, &outbound("C1", "model answer", None))
        .await
        .expect("private reply ok");
    assert_eq!(receipt, "1.000100");

    // `/hermes explain the code` is a free-form question: public.
    let body = slash_form("/hermes", "explain the code", "trig-question-2");
    let settled = adapter
        .offer_form(&body)
        .expect("question admitted")
        .expect("question enqueued");
    let event = next_event(&adapter).await;
    assert_eq!(event.msg.text, "explain the code");
    assert_eq!(
        event.event_id,
        format!("ask:{}", sha_hex("trig-question-2"))
    );
    assert!(!adapter.private_reply(&event));
    adapter.settled(&event.event_id, true).await;
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), settled)
            .await
            .expect("settlement within timeout")
            .expect("settlement channel open"),
        true
    );
    adapter
        .send_for(&event, &outbound("C1", "public answer", None))
        .await
        .expect("public reply ok");

    // Private versus public API calls: the command reply left through
    // chat.postEphemeral scoped to the channel and the invoking actor,
    // the question through the public post path — never the reverse.
    let calls = fake.api_calls();
    let ephemeral = calls
        .iter()
        .find(|(method, _)| method == "chat.postEphemeral")
        .expect("one ephemeral reply");
    assert_eq!(ephemeral.1["channel"], "C1");
    assert_eq!(ephemeral.1["user"], "U1");
    assert_eq!(ephemeral.1["text"], "model answer");
    let posted = fake.posted_payloads();
    assert!(
        posted
            .iter()
            .any(|payload| payload["channel"] == "C1" && payload["text"] == "public answer"),
        "public answer must use the public post path, got: {posted:?}"
    );
    assert!(
        posted
            .iter()
            .all(|payload| payload["text"] != "model answer"),
        "private command reply must never touch the public path, got: {posted:?}"
    );
    adapter.shutdown().await;
}

/// S4: a button click preserves the actor and the prompt receipt, and
/// carries the opaque action token — with no trigger id or response
/// URL stored in the event.
#[tokio::test]
async fn block_action_preserves_actor_and_receipt() {
    let fake = Arc::new(FakeTransport::new());
    let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(slash_live());
    adapter.set_bot_user_id("UBOT");

    let body = block_actions_form("trig-click-9", "ea:once:req-1", "1.000001");
    let settled = adapter
        .offer_form(&body)
        .expect("click admitted")
        .expect("click enqueued");
    let event = next_event(&adapter).await;
    assert_eq!(event.msg.user_id, "U1");
    assert_eq!(event.msg.chat_id, "C1");
    assert_eq!(event.msg.message_id.as_deref(), Some("1.000001"));
    assert_eq!(
        event.callback,
        Some(("1.000001".to_owned(), "ea:once:req-1".to_owned()))
    );
    assert_eq!(
        event.event_id,
        format!("button:{}", sha_hex("trig-click-9"))
    );
    assert!(event.addressed);
    let serialized = serde_json::to_string(&event).expect("event serializes");
    assert!(
        !serialized.contains("trig-click-9"),
        "trigger id must not persist in the event: {serialized}"
    );
    assert!(
        !serialized.contains("response_url") && !serialized.contains("response-url"),
        "capability URL must not persist in the event: {serialized}"
    );
    adapter.settled(&event.event_id, true).await;
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), settled)
            .await
            .expect("settlement within timeout")
            .expect("settlement channel open"),
        true
    );
    adapter.shutdown().await;
}

fn prompt_route() -> hermes_gateway::messaging::Route {
    hermes_gateway::messaging::Route {
        chat: "C1".to_owned(),
        kind: hermes_gateway::messaging::Kind::Group,
        thread: None,
        scope: Some("T1".to_owned()),
    }
}

async fn wait_for_api_call(fake: &FakeTransport, method: &str) -> serde_json::Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some((_, payload)) = fake.api_calls().into_iter().find(|(m, _)| m == method) {
            return payload;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no {method} call within timeout"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// S4: `send_choices` posts a section plus one `hermes_choice` actions
/// row through the sanitized block path; an authorized verdict retires
/// the prompt with empty blocks (repeat verdicts are no-ops), while an
/// unauthorized click gets a private refusal without a prompt mutation.
#[tokio::test]
async fn send_choices_posts_block_kit_and_verdict_retires() {
    use hermes_gateway::messaging::Choice;

    let fake = Arc::new(FakeTransport::new());
    let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(slash_live());
    adapter.set_bot_user_id("UBOT");

    let choices = vec![
        Choice {
            label: "Approve".to_owned(),
            action: "ea:once:req-7".to_owned(),
        },
        Choice {
            label: "Deny".to_owned(),
            action: "ea:deny:req-7".to_owned(),
        },
    ];
    let receipt = adapter
        .send_choices(&prompt_route(), "Ship it?", &choices)
        .await
        .expect("choices send ok");

    let posted = fake.posted_payloads();
    assert_eq!(posted.len(), 1);
    assert_eq!(posted[0]["channel"], "C1");
    assert_eq!(posted[0]["text"], "Ship it?");
    assert_eq!(posted[0]["blocks"][0]["type"], "section");
    assert_eq!(posted[0]["blocks"][0]["text"]["text"], "Ship it?");
    let elements = posted[0]["blocks"][1]["elements"]
        .as_array()
        .expect("actions elements");
    assert_eq!(elements.len(), 2);
    assert!(elements.iter().all(|e| e["action_id"] == "hermes_choice"));
    assert_eq!(elements[0]["text"]["text"], "Approve");
    assert_eq!(elements[0]["value"], "ea:once:req-7");
    assert_eq!(elements[1]["value"], "ea:deny:req-7");

    // An authorized click retires the prompt with empty blocks.
    let body = block_actions_form("trig-pick-1", "ea:once:req-7", &receipt);
    adapter
        .offer_form(&body)
        .expect("click admitted")
        .expect("click enqueued");
    let event = next_event(&adapter).await;
    assert_eq!(event.msg.message_id.as_deref(), Some(receipt.as_str()));
    adapter.report_verdict(&event, true);
    let update = wait_for_api_call(&fake, "chat.update").await;
    assert_eq!(update["channel"], "C1");
    assert_eq!(update["ts"], receipt);
    assert_eq!(update["blocks"], serde_json::json!([]));

    // A repeat verdict for the retired prompt changes nothing.
    let updates_before = fake
        .api_calls()
        .iter()
        .filter(|(m, _)| m == "chat.update")
        .count();
    adapter.report_verdict(&event, true);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        fake.api_calls()
            .iter()
            .filter(|(m, _)| m == "chat.update")
            .count(),
        updates_before,
        "retired prompt stays retired"
    );

    // An unauthorized click gets a private refusal; the prompt keeps
    // its controls (no chat.update for the new prompt).
    let receipt2 = adapter
        .send_choices(&prompt_route(), "Ship this too?", &choices)
        .await
        .expect("second choices send ok");
    let body = block_actions_form("trig-pick-2", "ea:deny:req-7", &receipt2);
    adapter
        .offer_form(&body)
        .expect("second click admitted")
        .expect("second click enqueued");
    let event2 = next_event(&adapter).await;
    adapter.report_verdict(&event2, false);
    let refusal = wait_for_api_call(&fake, "chat.postEphemeral").await;
    assert_eq!(refusal["channel"], "C1");
    assert_eq!(refusal["user"], "U1");
    assert!(
        !refusal["text"].as_str().unwrap_or_default().is_empty(),
        "refusal must say something"
    );
    assert!(
        fake.api_calls()
            .iter()
            .all(|(m, p)| m != "chat.update" || p["ts"] != receipt2),
        "unauthorized clicks never mutate the prompt"
    );
    adapter.shutdown().await;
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

/// S5: inbound files map to durable refs carrying only the workspace
/// team and the file id — never a URL — with forwarded (shared-message)
/// files merged in order and deduped by id. `slack_audio` subtypes and
/// `audio_message*` names classify as Voice even when Slack mislabels
/// the mimetype as video.
fn managed_file_frame(envelope_id: &str, ts: &str) -> String {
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
                "text": "<@UBOT> see these", "ts": ts, "channel_type": "channel",
                "files": [
                    {"id": "F1", "name": "pic.png", "mimetype": "image/png",
                     "size": 1234,
                     "url_private": "https://files.slack.com/files-pri/T1-F1/pic.png"},
                    {"id": "F2", "name": "audio_message_1.m4a",
                     "mimetype": "video/mp4", "size": 99,
                     "url_private": "https://files.slack.com/files-pri/T1-F2/a.m4a"},
                    {"id": "F1", "name": "pic.png", "mimetype": "image/png",
                     "size": 1234},
                ],
                "attachments": [
                    {"is_share": true, "files": [
                        {"id": "F3", "name": "doc.pdf",
                         "mimetype": "application/pdf", "size": 55,
                         "url_private_download": "https://files.slack.com/files-pri/T1-F3/d.pdf"},
                        {"id": "F2", "name": "dup", "mimetype": "video/mp4",
                         "size": 1},
                    ]},
                    {"is_msg_unfurl": true, "files": [
                        {"id": "F9", "name": "unfurl.png", "mimetype": "image/png",
                         "size": 7,
                         "url_private": "https://files.slack.com/files-pri/T1-F9/u.png"},
                    ]},
                ],
            },
        },
    })
    .to_string()
}

#[tokio::test]
async fn slack_file_ref_uses_workspace_and_file_id() {
    use hermes_gateway::messaging::FileKind;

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
    fake.push_socket_frame(managed_file_frame("efile-1", "3.000003"));

    let event = next_event(&adapter).await;
    assert_eq!(event.event_id, "3.000003");
    assert_eq!(event.files.len(), 3, "got: {:?}", event.files);

    let ids: Vec<serde_json::Value> = event
        .files
        .iter()
        .map(|file| serde_json::from_str::<serde_json::Value>(&file.id).expect("ref is JSON"))
        .collect();
    assert_eq!(ids[0], serde_json::json!(["T1", "F1"]));
    assert_eq!(ids[1], serde_json::json!(["T1", "F2"]));
    assert_eq!(ids[2], serde_json::json!(["T1", "F3"]));
    assert_eq!(event.files[0].kind, FileKind::Image);
    assert_eq!(event.files[1].kind, FileKind::Voice);
    assert_eq!(event.files[2].kind, FileKind::Document);

    // The durable event persists no URL anywhere.
    let serialized = serde_json::to_string(&event).expect("event serializes");
    for needle in ["http", "url_private", "files.slack.com", "slack-files.com"] {
        assert!(
            !serialized.contains(needle),
            "event leaks {needle}: {serialized}"
        );
    }
    adapter.shutdown().await;
}

/// S5: `download` resolves the ref through `files.info` on the same
/// workspace bot, refuses a foreign team before any API call, requires
/// a known size for documents, and surfaces the fixed notice — never a
/// URL — on every failure.
#[tokio::test]
async fn slack_private_download_uses_files_info_and_caps_bytes() {
    use hermes_gateway::PlatformAdapter;
    use hermes_gateway::messaging::{FileKind, RemoteFile};

    let fake = Arc::new(FakeTransport::new());
    let adapter =
        SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(managed_live("T1"));
    adapter.set_bot_user_id("UBOT");

    let file = RemoteFile {
        id: serde_json::json!(["T1", "F1"]).to_string(),
        kind: FileKind::Image,
        name: Some("pic.png".to_owned()),
        mime: Some("image/png".to_owned()),
        size: Some(5),
    };
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "file": {"id": "F1", "name": "pic.png", "mimetype": "image/png",
                 "size": 5,
                 "url_private": "https://files.slack.com/files-pri/T1-F1/pic.png"},
    })));
    fake.set_private_fetch_result(Ok(b"PNGDATA".to_vec()));
    let download = adapter.download(&file, 1024).await.expect("download ok");
    assert_eq!(download.bytes, b"PNGDATA");
    assert_eq!(download.mime, "image/png");

    let calls = fake.api_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "files.info");
    assert_eq!(calls[0].1["file"], "F1");
    let fetched = fake.private_fetch_calls();
    assert_eq!(fetched.len(), 1);
    assert_eq!(
        fetched[0].0,
        "https://files.slack.com/files-pri/T1-F1/pic.png"
    );
    assert_eq!(fetched[0].1, 1024);

    // Foreign team refused before any API call; the fixed notice names
    // the scope but never the URL.
    let foreign = RemoteFile {
        id: serde_json::json!(["T2", "F1"]).to_string(),
        kind: FileKind::Image,
        name: None,
        mime: None,
        size: None,
    };
    let err = adapter
        .download(&foreign, 1024)
        .await
        .expect_err("foreign team refused");
    match &err {
        hermes_gateway::AdapterError::Platform { platform, message } => {
            assert_eq!(platform, "slack");
            assert_eq!(message, hermes_slack::adapter::FILE_UNAVAILABLE);
            assert!(!message.contains("http"), "notice leaks URL: {message}");
        }
        other => panic!("expected Platform error, got {other:?}"),
    }
    assert_eq!(fake.api_calls().len(), 1, "refused before files.info");

    // A document with unknown size is refused without fetching bytes.
    fake.queue_api_result(Ok(serde_json::json!({
        "ok": true,
        "file": {"id": "F9", "mimetype": "application/pdf",
                 "url_private": "https://files.slack.com/files-pri/T1-F9/d.pdf"},
    })));
    let unsized_doc = RemoteFile {
        id: serde_json::json!(["T1", "F9"]).to_string(),
        kind: FileKind::Document,
        name: None,
        mime: None,
        size: None,
    };
    let err = adapter
        .download(&unsized_doc, 1024)
        .await
        .expect_err("unsized document refused");
    match &err {
        hermes_gateway::AdapterError::Platform { message, .. } => {
            assert_eq!(message, hermes_slack::adapter::FILE_UNAVAILABLE);
        }
        other => panic!("expected Platform error, got {other:?}"),
    }
    assert_eq!(fake.private_fetch_calls().len(), 1, "no bytes fetched");
    adapter.shutdown().await;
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
