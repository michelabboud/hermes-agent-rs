//! Buzz adapter (Nostr-based communities via the external `buzz` CLI).
//!
//! The `buzz` binary stays an external process: sends shell out to
//! `buzz messages send --channel <id> --content -` with the message on
//! stdin and an optional `--reply-to`, exactly like Python. The CLI
//! invocation sits behind [`BuzzCliTransport`] so tests inject a fake.
//! Inbound normalisation covers the Python dispatch kinds (9 chat,
//! 45001 forum post, 45003 forum comment): self-echoes and other kinds
//! are dropped; the signed-event verification Python relies on the
//! relay/CLI for is out of scope here (see unresolved).

use crate::common::{Inbox, json_str_nonempty, malformed, now_unix_secs, resolve_setting};
use async_trait::async_trait;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "buzz";

/// Chat message kind.
pub const CHAT_KIND: i64 = 9;

/// Event kinds dispatched to the agent (Python `_DISPATCH_KINDS`).
pub const DISPATCH_KINDS: &[i64] = &[9, 45001, 45003];

/// Output of one CLI invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct CliOutput {
    /// Process exit code.
    pub code: i32,
    /// Captured stdout.
    pub stdout: String,
    /// Captured stderr.
    pub stderr: String,
}

/// External buzz CLI seam: runs the binary with args and stdin text.
#[async_trait]
pub trait BuzzCliTransport: Send + Sync {
    /// Run the CLI once. `Err` means the process could not be spawned.
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String>;
}

/// Production transport spawning the real `buzz` binary from
/// `BUZZ_CLI_PATH` (or `buzz` on PATH).
pub struct CommandBuzzTransport {
    binary: String,
}

impl CommandBuzzTransport {
    /// Transport using the given binary path.
    pub fn new(binary: impl Into<String>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    /// Transport resolving `BUZZ_CLI_PATH`/`buzz` like Python.
    pub fn from_env() -> Self {
        Self::new(resolve_setting(None, "BUZZ_CLI_PATH", "buzz"))
    }
}

impl Default for CommandBuzzTransport {
    fn default() -> Self {
        Self::from_env()
    }
}

#[async_trait]
impl BuzzCliTransport for CommandBuzzTransport {
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
        use tokio::io::AsyncWriteExt;
        let mut child = tokio::process::Command::new(&self.binary)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", self.binary))?;
        if let Some(mut sin) = child.stdin.take() {
            let _ = sin.write_all(stdin.as_bytes()).await;
        }
        let output = child
            .wait_with_output()
            .await
            .map_err(|e| format!("buzz CLI failed: {e}"))?;
        Ok(CliOutput {
            code: output.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// Test double recording invocations and answering canned output.
pub struct FakeBuzzTransport {
    calls: Mutex<Vec<(Vec<String>, String)>>,
    output: CliOutput,
    spawn_error: Option<String>,
}

impl FakeBuzzTransport {
    /// Fake returning `output` for every invocation.
    pub fn new(output: CliOutput) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            output,
            spawn_error: None,
        }
    }

    /// Fake that fails to spawn, like a missing binary.
    pub fn failing(message: &str) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            output: CliOutput {
                code: -1,
                stdout: String::new(),
                stderr: String::new(),
            },
            spawn_error: Some(message.to_owned()),
        }
    }

    /// Every invocation as `(args, stdin)`, in order.
    pub fn calls(&self) -> Vec<(Vec<String>, String)> {
        self.calls.lock().expect("lock").clone()
    }
}

#[async_trait]
impl BuzzCliTransport for FakeBuzzTransport {
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
        self.calls
            .lock()
            .expect("lock")
            .push((args.to_vec(), stdin.to_owned()));
        match &self.spawn_error {
            Some(m) => Err(m.clone()),
            None => Ok(self.output.clone()),
        }
    }
}

/// Buzz adapter configuration.
#[derive(Debug, Clone)]
pub struct BuzzConfig {
    /// CLI path override (`BUZZ_CLI_PATH`); `None` means `buzz` on PATH.
    pub cli_path: Option<String>,
    /// Our own pubkey (echo suppression of inbound events).
    pub self_pubkey: Option<String>,
    /// Reply anchoring: `"thread"` (default-ish Python resolution),
    /// `"off"` disables `--reply-to`. Python resolves the anchor from
    /// metadata; here `OutboundMessage.reply_to` is the anchor.
    pub reply_to_mode: String,
}

impl Default for BuzzConfig {
    fn default() -> Self {
        Self {
            cli_path: None,
            self_pubkey: None,
            reply_to_mode: "thread".to_owned(),
        }
    }
}

impl BuzzConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            cli_path: Some(resolve_setting(None, "BUZZ_CLI_PATH", "")),
            self_pubkey: Some(resolve_setting(None, "BUZZ_SELF_PUBKEY", "")),
            reply_to_mode: "thread".to_owned(),
        }
    }
}

/// Build `messages send` CLI args (Python `send` + `_reply_args`):
/// `["messages","send","--channel",chat,"--content","-"]` plus
/// `["--reply-to", anchor]` unless mode is `off` or no anchor.
pub fn build_send_args(
    chat_id: &str,
    reply_anchor: Option<&str>,
    reply_to_mode: &str,
) -> Vec<String> {
    let mut args = vec![
        "messages".to_owned(),
        "send".to_owned(),
        "--channel".to_owned(),
        chat_id.to_owned(),
        "--content".to_owned(),
        "-".to_owned(),
    ];
    if reply_to_mode != "off"
        && let Some(anchor) = reply_anchor.filter(|s| !s.trim().is_empty())
    {
        args.push("--reply-to".to_owned());
        args.push(anchor.to_owned());
    }
    args
}

/// Validate a `buzz messages send` stdout receipt (Python
/// `_parse_send_receipt`): JSON object with `accepted: true` and a
/// non-blank string `event_id`. Returns the event id or an error detail.
pub fn parse_send_receipt(stdout: &str) -> Result<String, String> {
    let data: Value =
        serde_json::from_str(stdout.trim()).map_err(|_| "invalid CLI response".to_owned())?;
    if !data.is_object() {
        return Err("invalid CLI response".to_owned());
    }
    if data.get("accepted").and_then(Value::as_bool) == Some(false) {
        let detail = data
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("message was not accepted");
        return Err(truncate_detail(detail));
    }
    let event_id = data.get("event_id").and_then(Value::as_str).map(str::trim);
    if data.get("accepted").and_then(Value::as_bool) != Some(true)
        || event_id.is_none_or(|s| s.is_empty())
    {
        return Err("invalid CLI response".to_owned());
    }
    Ok(event_id.expect("checked").to_owned())
}

/// Bound a CLI/provider detail string (Python `_bounded_cli_message`
/// keeps a short excerpt; 500 chars here).
fn truncate_detail(detail: &str) -> String {
    detail.chars().take(500).collect()
}

/// Normalise one Buzz/Nostr event for `channel_id` (Python
/// `_handle_event` dispatch subset).
///
/// Returns `Ok(None)` for non-dispatch kinds, missing ids/content,
/// self-echoes (when `self_pubkey` known), and blank content;
/// `Err(Malformed)` only for non-object payloads.
pub fn parse_event(
    channel_id: &str,
    event: &Value,
    self_pubkey: Option<&str>,
) -> Result<Option<InboundMessage>, AdapterError> {
    if !event.is_object() {
        return Err(malformed(PLATFORM, "buzz event is not an object"));
    }
    let kind = event.get("kind").and_then(Value::as_i64).unwrap_or(0);
    if !DISPATCH_KINDS.contains(&kind) {
        return Ok(None);
    }
    let event_id = json_str_nonempty(event, "id");
    let pubkey = json_str_nonempty(event, "pubkey").map(|s| s.to_ascii_lowercase());
    let content = event.get("content").and_then(Value::as_str);
    let (Some(event_id), Some(pubkey), Some(content)) = (event_id, pubkey, content) else {
        return Ok(None);
    };
    if content.trim().is_empty() {
        return Ok(None);
    }
    if let Some(me) = self_pubkey
        && !me.is_empty()
        && pubkey == me.to_ascii_lowercase()
    {
        return Ok(None);
    }
    let created_at = event.get("created_at").and_then(Value::as_i64).unwrap_or(0);
    let timestamp = if created_at > 0 {
        created_at as f64
    } else {
        now_unix_secs()
    };
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel_id.to_owned(),
        user_id: pubkey,
        text: content.to_owned(),
        message_id: Some(event_id),
        timestamp,
    }))
}

/// Buzz adapter implementing the frozen F3a contract over the CLI seam.
pub struct BuzzAdapter {
    cli: Arc<dyn BuzzCliTransport>,
    config: BuzzConfig,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
}

impl BuzzAdapter {
    /// Adapter over the given CLI transport and config.
    pub fn new(cli: Arc<dyn BuzzCliTransport>, config: BuzzConfig) -> Self {
        Self {
            cli,
            config,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one event for `channel_id` and queue it when dispatchable.
    pub fn ingest_event(
        &self,
        channel_id: &str,
        event: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_event(channel_id, event, self.config.self_pubkey.as_deref())?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }
}

#[async_trait]
impl PlatformAdapter for BuzzAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "buzz adapter shut down".to_owned(),
            ));
        }
        if msg.text.is_empty() {
            return Err(crate::common::platform_error(PLATFORM, "Empty message"));
        }
        let args = build_send_args(
            &msg.chat_id,
            msg.reply_to.as_deref(),
            &self.config.reply_to_mode,
        );
        let output = self
            .cli
            .run(&args, &msg.text)
            .await
            .map_err(|e| crate::common::platform_error(PLATFORM, e))?;
        if output.code != 0 {
            let detail = if output.stderr.trim().is_empty() {
                format!("buzz CLI exited with code {}", output.code)
            } else {
                truncate_detail(output.stderr.trim())
            };
            return Err(crate::common::platform_error(PLATFORM, detail));
        }
        parse_send_receipt(&output.stdout).map_err(|d| crate::common::platform_error(PLATFORM, d))
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_fake(event_id: &str) -> Arc<FakeBuzzTransport> {
        Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 0,
            stdout: format!(r#"{{"accepted": true, "event_id": "{event_id}"}}"#),
            stderr: String::new(),
        }))
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "chan-1".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_invokes_cli_with_content_on_stdin_and_returns_event_id() {
        let fake = ok_fake("evt-123");
        let adapter = BuzzAdapter::new(fake.clone(), BuzzConfig::default());
        let receipt = adapter
            .send(&outbound("hello buzz"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "evt-123");
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].0,
            vec!["messages", "send", "--channel", "chan-1", "--content", "-"]
        );
        assert_eq!(calls[0].1, "hello buzz");
    }

    #[tokio::test]
    async fn reply_anchor_and_mode_off() {
        let fake = ok_fake("evt-2");
        let adapter = BuzzAdapter::new(fake.clone(), BuzzConfig::default());
        let msg = OutboundMessage {
            chat_id: "chan-1".to_owned(),
            text: "threaded".to_owned(),
            reply_to: Some("root-evt".to_owned()),
        };
        adapter.send(&msg).await.expect("ok");
        assert_eq!(
            fake.calls()[0].0,
            vec![
                "messages",
                "send",
                "--channel",
                "chan-1",
                "--content",
                "-",
                "--reply-to",
                "root-evt"
            ]
        );

        let fake2 = ok_fake("evt-3");
        let config = BuzzConfig {
            reply_to_mode: "off".to_owned(),
            ..Default::default()
        };
        let adapter2 = BuzzAdapter::new(fake2.clone(), config);
        adapter2.send(&msg).await.expect("ok");
        assert!(!fake2.calls()[0].0.iter().any(|a| a == "--reply-to"));
    }

    #[tokio::test]
    async fn cli_failure_receipt_failure_and_spawn_failure_map_to_errors() {
        // Non-zero exit: stderr becomes the detail.
        let fake = Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 2,
            stdout: String::new(),
            stderr: "channel not found".to_owned(),
        }));
        let adapter = BuzzAdapter::new(fake, BuzzConfig::default());
        let err = adapter.send(&outbound("x")).await.expect_err("exit 2");
        assert!(
            matches!(err, AdapterError::Platform { .. })
                && err.to_string().contains("channel not found")
        );

        // Exit 0 but rejected receipt.
        let fake2 = Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 0,
            stdout: r#"{"accepted": false, "message": "not a member"}"#.to_owned(),
            stderr: String::new(),
        }));
        let adapter2 = BuzzAdapter::new(fake2, BuzzConfig::default());
        let err = adapter2.send(&outbound("x")).await.expect_err("rejected");
        assert!(err.to_string().contains("not a member"));

        // Spawn failure.
        let fake3 = Arc::new(FakeBuzzTransport::failing(
            "No such file or directory (os error 2)",
        ));
        let adapter3 = BuzzAdapter::new(fake3, BuzzConfig::default());
        let err = adapter3.send(&outbound("x")).await.expect_err("spawn");
        assert!(matches!(err, AdapterError::Platform { .. }));

        // Empty message never reaches the CLI.
        let fake4 = ok_fake("evt-x");
        let adapter4 = BuzzAdapter::new(fake4.clone(), BuzzConfig::default());
        assert!(adapter4.send(&outbound("")).await.is_err());
        assert_eq!(fake4.calls().len(), 0);
    }

    #[test]
    fn receipt_parsing_cases() {
        assert_eq!(
            parse_send_receipt(r#"{"accepted":true,"event_id":" e1 "}"#).expect("ok"),
            "e1"
        );
        assert_eq!(
            parse_send_receipt("not json").expect_err("bad"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"{"accepted":false}"#).expect_err("rej"),
            "message was not accepted"
        );
        assert_eq!(
            parse_send_receipt(r#"{"accepted":true}"#).expect_err("no id"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"{"event_id":"x"}"#).expect_err("no accepted"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"["array"]"#).expect_err("arr"),
            "invalid CLI response"
        );
    }

    #[test]
    fn parse_event_dispatch_kinds_and_filters() {
        let event = serde_json::json!({
            "id": "ev1", "kind": 9, "pubkey": "ABCDEF0123", "content": "hello channel",
            "created_at": 1767000000_i64
        });
        let msg = parse_event("chan-1", &event, Some("someoneelse"))
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "buzz");
        assert_eq!(msg.chat_id, "chan-1");
        assert_eq!(msg.user_id, "abcdef0123", "pubkey lowercased like Python");
        assert_eq!(msg.text, "hello channel");
        assert_eq!(msg.message_id.as_deref(), Some("ev1"));
        assert_eq!(msg.timestamp, 1767000000.0);

        for kind in [45001_i64, 45003] {
            let forum = serde_json::json!({"id":"e","kind":kind,"pubkey":"pk","content":"post"});
            assert!(
                parse_event("c", &forum, None).expect("ok").is_some(),
                "kind {kind} dispatches"
            );
        }
        // Housekeeping kinds never dispatch.
        for kind in [0_i64, 1, 22242, 44100, 46010] {
            let hk = serde_json::json!({"id":"e","kind":kind,"pubkey":"pk","content":"x"});
            assert!(
                parse_event("c", &hk, None).expect("ok").is_none(),
                "kind {kind} dropped"
            );
        }
        // Self-echo dropped (case-insensitive pubkey compare).
        let own = serde_json::json!({"id":"e","kind":9,"pubkey":"MEKEY","content":"echo"});
        assert!(parse_event("c", &own, Some("mekey")).expect("ok").is_none());
        // Blank content / missing fields dropped, non-object malformed.
        let blank = serde_json::json!({"id":"e","kind":9,"pubkey":"pk","content":"  "});
        assert!(parse_event("c", &blank, None).expect("ok").is_none());
        let missing = serde_json::json!({"kind":9,"content":"x"});
        assert!(parse_event("c", &missing, None).expect("ok").is_none());
        assert!(matches!(
            parse_event("c", &json_str_value(), None),
            Err(AdapterError::Malformed { .. })
        ));
    }

    fn json_str_value() -> Value {
        Value::String("nope".to_owned())
    }

    #[tokio::test]
    async fn ingest_queues_and_shutdown_blocks_send() {
        let fake = ok_fake("evt-9");
        let config = BuzzConfig {
            self_pubkey: Some("ours".to_owned()),
            ..Default::default()
        };
        let adapter = BuzzAdapter::new(fake, config);
        let event = serde_json::json!({"id":"e9","kind":9,"pubkey":"peer","content":"queued","created_at":5});
        let queued = adapter
            .ingest_event("chan-1", &event)
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        adapter.shutdown().await;
        assert!(matches!(
            adapter.send(&outbound("late")).await,
            Err(AdapterError::Unavailable(_))
        ));
    }
}
