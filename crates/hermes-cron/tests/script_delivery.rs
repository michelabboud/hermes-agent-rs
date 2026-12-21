//! Wave 11.4 B6-9: script jobs execute for real (confined, bounded,
//! delivered) and delivery lanes dispatch for real (webhook POST to a
//! loopback fake server; SSRF refusal and HTTP failure settle the
//! attempt failed — never fake-delivered). Job pins roundtrip the
//! store and reach the turn port. All stores are TempDir-owned; the
//! only sockets are loopback listeners on ephemeral ports.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_cron::store::{CronStore, Job, NewJob};
use hermes_cron::{
    AgentCronRunner, CronDeliveryRegistry, CronTurnOverrides, CronTurnPort, Schedule,
    TurnTickOutcome, default_ssrf_validator,
};
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

fn at(secs: i64) -> ZonedDateTime {
    Timestamp::new(secs, 0)
        .unwrap()
        .to_zoned_datetime(TimeZone::UTC)
}

const T0: i64 = 1_767_225_600;

struct FakePort {
    prompts: Arc<Mutex<Vec<String>>>,
    turn_calls: Arc<Mutex<usize>>,
    overrides_seen: Arc<Mutex<Vec<CronTurnOverrides>>>,
    turn_text: String,
}

impl FakePort {
    fn new(turn_text: &str) -> Self {
        Self {
            prompts: Arc::new(Mutex::new(Vec::new())),
            turn_calls: Arc::new(Mutex::new(0)),
            overrides_seen: Arc::new(Mutex::new(Vec::new())),
            turn_text: turn_text.to_owned(),
        }
    }
}

#[async_trait::async_trait]
impl CronTurnPort for FakePort {
    async fn assemble(
        &self,
        _home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
    ) -> Result<String, String> {
        let mut assembled = job.payload.clone();
        if let Some(extra) = extra_prompt.filter(|e| !e.trim().is_empty()) {
            assembled.push_str(&format!("\n\n## Run Context\n{extra}"));
        }
        Ok(assembled)
    }

    async fn run_turn(
        &self,
        _home: &Path,
        _session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        *self.turn_calls.lock().unwrap() += 1;
        self.prompts.lock().unwrap().push(prompt.to_owned());
        Ok(self.turn_text.clone())
    }

    async fn run_turn_with_overrides(
        &self,
        home: &Path,
        session_id: &str,
        prompt: &str,
        overrides: &CronTurnOverrides,
    ) -> Result<String, String> {
        self.overrides_seen.lock().unwrap().push(overrides.clone());
        self.run_turn(home, session_id, prompt).await
    }
}

fn write_script(home: &Path, name: &str, body: &str) -> PathBuf {
    let scripts = home.join("scripts");
    std::fs::create_dir_all(&scripts).expect("scripts dir");
    let path = scripts.join(name);
    std::fs::write(&path, body).expect("script body");
    path
}

fn create_job(home: &Path, job: &NewJob) -> hermes_cron::Job {
    let store = CronStore::open(&home.join("cron.db")).expect("store");
    let created = store.create_job(job, &at(T0)).expect("job created");
    drop(store);
    created
}

async fn tick(home: &Path, port: Arc<FakePort>) -> Vec<hermes_cron::TurnDueJob> {
    let runner = AgentCronRunner::new(port, "script-delivery-test");
    runner.tick_profile(home, &at(T0 + 61)).await.expect("tick")
}

fn attempts(home: &Path, job_id: &str) -> Vec<hermes_cron::Attempt> {
    let store = CronStore::open(&home.join("cron.db")).expect("store");
    store.list_attempts(job_id).expect("attempts")
}

#[tokio::test]
async fn no_agent_script_executes_and_delivers_stdout_locally() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(home, "watchdog.sh", "#!/bin/sh\necho disk-ok-42\n");
    let job = create_job(
        home,
        &NewJob::script_only(Schedule::interval(1).expect("interval"), "watchdog.sh"),
    );
    let port = Arc::new(FakePort::new("must-not-run"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(fired.len(), 1);
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Delivered,
        "{:?}",
        fired[0].error
    );
    assert_eq!(
        *port.turn_calls.lock().unwrap(),
        0,
        "no_agent jobs never invoke a model turn"
    );
    let file = fired[0].delivery_file.clone().expect("local output file");
    let content = std::fs::read_to_string(&file).expect("output file readable");
    assert!(content.contains("disk-ok-42"), "{content}");
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].status, "delivered");
    assert_eq!(
        attempts[0].receipt_id.as_deref(),
        Some(file.display().to_string().as_str())
    );
}

#[tokio::test]
async fn agent_script_output_is_injected_as_prompt_context() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(home, "data.sh", "#!/bin/sh\necho metric=7\n");
    let mut input = NewJob::prompt(
        Schedule::interval(1).expect("interval"),
        "analyze the metric",
    );
    input.script = Some("data.sh".to_owned());
    create_job(home, &input);
    let port = Arc::new(FakePort::new("the report"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Delivered,
        "{:?}",
        fired[0].error
    );
    let prompts = port.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].contains("## Script Output"), "{}", prompts[0]);
    assert!(prompts[0].contains("metric=7"), "{}", prompts[0]);
    assert!(prompts[0].contains("analyze the metric"), "{}", prompts[0]);
}

#[tokio::test]
async fn agent_script_empty_output_skips_the_turn_silently() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(home, "empty.sh", "#!/bin/sh\nexit 0\n");
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "analyze");
    input.script = Some("empty.sh".to_owned());
    let job = create_job(home, &input);
    let port = Arc::new(FakePort::new("must-not-run"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Silent,
        "{:?}",
        fired[0].error
    );
    assert_eq!(
        *port.turn_calls.lock().unwrap(),
        0,
        "empty script output skips the AI call"
    );
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "delivered");
}

#[tokio::test]
async fn agent_script_failure_injects_vetted_error_block_not_captured_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(
        home,
        "bad.sh",
        "#!/bin/sh\necho boom-secret-value >&2\nexit 2\n",
    );
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "analyze");
    input.script = Some("bad.sh".to_owned());
    create_job(home, &input);
    let port = Arc::new(FakePort::new("explained"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Delivered,
        "{:?}",
        fired[0].error
    );
    let prompts = port.prompts.lock().unwrap();
    assert!(prompts[0].contains("## Script Error"), "{}", prompts[0]);
    assert!(
        prompts[0].contains("Script exited with code 2"),
        "{}",
        prompts[0]
    );
    assert!(
        !prompts[0].contains("boom-secret-value"),
        "captured stderr must never reach the prompt: {}",
        prompts[0]
    );
}

#[tokio::test]
async fn no_agent_script_failure_settles_attempt_failed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(home, "bad.sh", "#!/bin/sh\necho nope >&2\nexit 3\n");
    let job = create_job(
        home,
        &NewJob::script_only(Schedule::interval(1).expect("interval"), "bad.sh"),
    );
    let port = Arc::new(FakePort::new("must-not-run"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(fired[0].outcome, TurnTickOutcome::TurnFailed);
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "failed");
    let error = attempts[0].error.clone().expect("failure text booked");
    assert!(error.contains("Script exited with code 3"), "{error}");
}

#[tokio::test]
async fn script_path_escape_is_blocked_and_settles_failed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    std::fs::write(home.join("outside.sh"), "#!/bin/sh\necho escaped\n").expect("outside");
    let job = create_job(
        home,
        &NewJob::script_only(Schedule::interval(1).expect("interval"), "../outside.sh"),
    );
    let port = Arc::new(FakePort::new("must-not-run"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(fired[0].outcome, TurnTickOutcome::TurnFailed);
    let attempts = attempts(home, &job.id);
    let error = attempts[0].error.clone().expect("blocked text booked");
    assert!(
        error.contains("resolves outside the scripts directory"),
        "{error}"
    );
    let file = fired[0].delivery_file.clone();
    assert!(file.is_none(), "blocked script publishes nothing");
}

/// Loopback fake webhook server: captures each request body and
/// replies with the given status line (e.g. "200 OK").
async fn spawn_webhook_server(status_line: &str) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let port = listener.local_addr().expect("addr").port();
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let sink = bodies.clone();
    let status = status_line.to_owned();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let sink = sink.clone();
            let status = status.clone();
            tokio::spawn(async move {
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                loop {
                    match tokio::time::timeout_at(deadline, socket.read(&mut chunk)).await {
                        Ok(Ok(0)) | Err(_) => break,
                        Ok(Ok(n)) => {
                            buf.extend_from_slice(&chunk[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(header_end) = text.find("\r\n\r\n") {
                                let headers = &text[..header_end];
                                let content_length: usize = headers
                                    .lines()
                                    .find_map(|l| {
                                        l.to_lowercase()
                                            .strip_prefix("content-length:")
                                            .map(|v| v.trim().parse().unwrap_or(0))
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= header_end + 4 + content_length {
                                    break;
                                }
                            }
                        }
                        Ok(Err(_)) => break,
                    }
                }
                let text = String::from_utf8_lossy(&buf).into_owned();
                if let Some(split) = text.find("\r\n\r\n") {
                    sink.lock().unwrap().push(text[split + 4..].to_owned());
                }
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}"
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    (format!("http://127.0.0.1:{port}/hook"), bodies)
}

fn allow_loopback_validator() -> hermes_cron::UrlValidator {
    Arc::new(|_url: &str| Ok(()))
}

#[tokio::test]
async fn webhook_delivery_posts_real_json_and_settles_delivered() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    let (url, bodies) = spawn_webhook_server("200 OK").await;
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "report please");
    input.platform = "webhook".to_owned();
    input.target = url.clone();
    let job = create_job(home, &input);
    let port: Arc<dyn CronTurnPort> = Arc::new(FakePort::new("report-42"));
    let runner = AgentCronRunner::new(port, "webhook-test").with_delivery_registry(Arc::new(
        CronDeliveryRegistry::with_webhook(allow_loopback_validator()),
    ));
    let fired = runner.tick_profile(home, &at(T0 + 61)).await.expect("tick");
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Delivered,
        "{:?}",
        fired[0].error
    );
    // The fake server really received the POST body.
    let captured = bodies.lock().unwrap();
    assert_eq!(captured.len(), 1, "exactly one webhook POST");
    let body: serde_json::Value = serde_json::from_str(&captured[0]).expect("valid JSON body");
    assert_eq!(body["text"], "report-42");
    assert_eq!(body["job_id"], job.id.as_str());
    assert_eq!(body["platform"], "webhook");
    drop(captured);
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "delivered");
    let receipt = attempts[0].receipt_id.clone().expect("webhook receipt");
    assert!(receipt.starts_with("webhook:"), "{receipt}");
    assert!(receipt.ends_with(":200"), "{receipt}");
}

#[tokio::test]
async fn webhook_ssrf_refusal_settles_failed_without_posting() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    let (url, bodies) = spawn_webhook_server("200 OK").await;
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "report please");
    input.platform = "webhook".to_owned();
    input.target = url.clone();
    let job = create_job(home, &input);
    let port: Arc<dyn CronTurnPort> = Arc::new(FakePort::new("report-42"));
    // Production default guard: loopback/http is refused before any POST.
    let runner = AgentCronRunner::new(port, "webhook-test").with_delivery_registry(Arc::new(
        CronDeliveryRegistry::with_webhook(default_ssrf_validator()),
    ));
    let fired = runner.tick_profile(home, &at(T0 + 61)).await.expect("tick");
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::DeliveryFailed,
        "{:?}",
        fired[0].error
    );
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "failed");
    let error = attempts[0].error.clone().expect("refusal booked");
    assert!(error.contains("delivery to webhook failed"), "{error}");
    assert!(error.contains("refused"), "{error}");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        bodies.lock().unwrap().is_empty(),
        "refused URL must receive no POST"
    );
}

#[tokio::test]
async fn webhook_http_500_settles_failed_naming_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    let (url, _bodies) = spawn_webhook_server("500 Internal Server Error").await;
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "report please");
    input.platform = "webhook".to_owned();
    input.target = url;
    let job = create_job(home, &input);
    let port: Arc<dyn CronTurnPort> = Arc::new(FakePort::new("report-42"));
    let runner = AgentCronRunner::new(port, "webhook-test").with_delivery_registry(Arc::new(
        CronDeliveryRegistry::with_webhook(allow_loopback_validator()),
    ));
    let fired = runner.tick_profile(home, &at(T0 + 61)).await.expect("tick");
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::DeliveryFailed,
        "{:?}",
        fired[0].error
    );
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "failed");
    let error = attempts[0].error.clone().expect("status booked");
    assert!(error.contains("HTTP 500"), "{error}");
}

#[tokio::test]
async fn platform_without_adapter_refuses_before_the_turn() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "report please");
    input.platform = "telegram".to_owned();
    input.target = "12345".to_owned();
    let job = create_job(home, &input);
    let port = Arc::new(FakePort::new("must-not-run"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(fired[0].outcome, TurnTickOutcome::DeliveryFailed);
    assert_eq!(
        *port.turn_calls.lock().unwrap(),
        0,
        "no token spent on an unwired lane"
    );
    let attempts = attempts(home, &job.id);
    assert_eq!(attempts[0].status, "failed");
    assert!(
        attempts[0]
            .error
            .clone()
            .expect("booked")
            .contains("not wired"),
        "{:?}",
        attempts[0].error
    );
}

#[tokio::test]
async fn job_pins_reach_the_turn_port() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    let mut input = NewJob::prompt(Schedule::interval(1).expect("interval"), "report please");
    input.model = Some("claude-test-1".to_owned());
    input.provider = Some("anthropic".to_owned());
    input.base_url = Some("https://proxy.example.test/v1".to_owned());
    create_job(home, &input);
    let port = Arc::new(FakePort::new("pinned report"));
    let fired = tick(home, port.clone()).await;
    assert_eq!(
        fired[0].outcome,
        TurnTickOutcome::Delivered,
        "{:?}",
        fired[0].error
    );
    let seen = port.overrides_seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0],
        CronTurnOverrides {
            model: Some("claude-test-1".to_owned()),
            provider: Some("anthropic".to_owned()),
            base_url: Some("https://proxy.example.test/v1".to_owned()),
            reasoning_effort: Ok(None),
        }
    );
}

#[tokio::test]
async fn manual_run_executes_no_agent_script() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path();
    write_script(home, "manual.sh", "#!/bin/sh\necho manual-stdout\n");
    let job = create_job(
        home,
        &NewJob::script_only(Schedule::interval(1).expect("interval"), "manual.sh"),
    );
    let port = Arc::new(FakePort::new("must-not-run"));
    let runner = AgentCronRunner::new(port.clone(), "manual-test");
    let outcome = runner
        .run_manual(home, &job, None, &at(T0 + 61))
        .await
        .expect("manual run executes");
    assert!(outcome.success, "{:?}", outcome.error);
    assert_eq!(*port.turn_calls.lock().unwrap(), 0);
    let output = outcome.output.clone().expect("stdout surfaced as output");
    assert!(output.contains("manual-stdout"), "{output}");
}
