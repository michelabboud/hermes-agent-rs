//! Plan 03 P03-20 integration check: boots the real daemon via
//! `serve::start_live_daemon` (using `FACTORIES`, `Supervisor`,
//! `ChatHandler`, and `Outbox`) with isolated temp profiles, loopback
//! provider fixtures, and a mock OpenAI-compatible model returning the
//! fixed answer `pong`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::response::IntoResponse;
use axum::routing::post;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_daemon::serve::start_live_daemon;
use hermes_platforms::sms::twilio_signature;
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{Value, json};
use sha2::Sha256;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

const SMS_SID: &str = "AC00000000000000000000000000000001";
const SMS_TOKEN: &str = "sms-secret-tok-value";
const SMS_FROM: &str = "+15550100";
const SMS_SENDER: &str = "+15550199";
const SMS_WEBHOOK_URL: &str = "https://hooks.example.test/webhooks/sms/ops";

const WA_TOKEN: &str = "wa-bridge-secret-value";
const WA_CHAT: &str = "15550123456@s.whatsapp.net";
const WA_MSG_ID: &str = "wamid.gw.in1";

const PATIENCE: Duration = Duration::from_secs(20);

fn sha256_hex(secret: &[u8], data: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).expect("hmac-sha256 key");
    mac.update(data);
    mac.finalize()
        .into_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn form_encode(params: &[(&str, &str)]) -> String {
    params
        .iter()
        .map(|(k, v)| {
            let enc = |s: &str| {
                s.bytes()
                    .flat_map(|b| {
                        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                            vec![b as char]
                        } else {
                            format!("%{b:02X}").chars().collect()
                        }
                    })
                    .collect::<String>()
            };
            format!("{}={}", enc(k), enc(v))
        })
        .collect::<Vec<_>>()
        .join("&")
}

async fn mock_model() -> (String, Arc<AtomicUsize>) {
    let turns = Arc::new(AtomicUsize::new(0));
    let turns_clone = Arc::clone(&turns);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("model listener");
    let base = format!("http://{}/v1", listener.local_addr().expect("model addr"));
    let app = Router::new().fallback(move |body: String| {
        let turns = Arc::clone(&turns_clone);
        async move {
            turns.fetch_add(1, Ordering::SeqCst);
            let request: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
            let text = "pong";
            if request["stream"] != true {
                let message = json!({"role": "assistant", "content": text});
                return axum::Json(
                    json!({"choices": [{"message": message, "finish_reason": "stop"}]}),
                )
                .into_response();
            }
            let delta = json!({"choices": [{"delta": {"content": text}}]});
            let finish = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
            let sse = format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n");
            (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                sse,
            )
                .into_response()
        }
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, turns)
}

async fn mock_twilio() -> (String, Arc<Mutex<Vec<String>>>) {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let sent_clone = Arc::clone(&sent);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("twilio listener");
    let base = format!("http://{}", listener.local_addr().expect("twilio addr"));
    let path = format!("/{SMS_SID}/Messages.json");
    let app = Router::new().route(
        &path,
        post(move |body: String| {
            let sent = Arc::clone(&sent_clone);
            async move {
                sent.lock().await.push(body);
                axum::Json(json!({"sid": "SM_OUT_1", "status": "sent"}))
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, sent)
}

async fn read_http_req(stream: &mut tokio::net::TcpStream) -> (String, String) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            return (String::new(), String::new());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let content_len = head
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = stream.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..buf.len().min(header_end + content_len)])
        .into_owned();
    (head, body)
}

fn header_val(head: &str, name: &str) -> String {
    head.lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case(name)
                .then(|| v.trim().to_owned())
        })
        .unwrap_or_default()
}

async fn mock_whatsapp_bridge() -> (u16, Arc<Mutex<Vec<Value>>>) {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let sent_clone = Arc::clone(&sent);
    let polled = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("wa listener");
    let port = listener.local_addr().expect("wa addr").port();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                continue;
            };
            let sent = Arc::clone(&sent_clone);
            let polled = Arc::clone(&polled);
            tokio::spawn(async move {
                let (head, body) = read_http_req(&mut stream).await;
                let path = head
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .split('?')
                    .next()
                    .unwrap_or("/");
                let resp_body = match path {
                    "/auth-proof" => {
                        let challenge = header_val(&head, "x-hermes-bridge-challenge");
                        let proof = sha256_hex(WA_TOKEN.as_bytes(), challenge.as_bytes());
                        format!(r#"{{"authProof":"{proof}"}}"#)
                    }
                    "/messages" => {
                        if polled.fetch_add(1, Ordering::SeqCst) == 0 {
                            format!(
                                r#"[{{"chatId":"{WA_CHAT}","body":"ping wa","senderId":"{WA_CHAT}","messageId":"{WA_MSG_ID}"}}]"#
                            )
                        } else {
                            "[]".to_owned()
                        }
                    }
                    "/send" => {
                        if let Ok(val) = serde_json::from_str::<Value>(&body) {
                            sent.lock().await.push(val);
                        }
                        r#"{"messageId":"wamid.gw.out1"}"#.to_owned()
                    }
                    _ => "{}".to_owned(),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    (port, sent)
}

async fn wait_for<F, Fut>(what: &str, mut cond: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = tokio::time::Instant::now() + PATIENCE;
    loop {
        if cond().await {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn gateway_other_platforms_round_trip() {
    let (model_base, _turns) = mock_model().await;
    let (twilio_base, sms_sent) = mock_twilio().await;
    let (wa_port, wa_sent) = mock_whatsapp_bridge().await;

    let root = tempfile::tempdir().expect("temp root");
    let ops_home = root.path().join("profiles").join("ops");
    std::fs::create_dir_all(&ops_home).expect("create ops profile dir");

    // Default profile stays completely unconfigured for SMS and WhatsApp.
    let ops_env = format!(
        "OPENAI_API_KEY=gw-test-model-key\n\
         HERMES_LLM_BASE_URL={model_base}\n\
         TWILIO_ACCOUNT_SID={SMS_SID}\n\
         TWILIO_AUTH_TOKEN={SMS_TOKEN}\n\
         TWILIO_PHONE_NUMBER={SMS_FROM}\n\
         TWILIO_API_BASE_URL={twilio_base}\n\
         SMS_WEBHOOK_URL={SMS_WEBHOOK_URL}\n\
         SMS_ALLOWED_USERS={SMS_SENDER}\n\
         WHATSAPP_BRIDGE_PORT={wa_port}\n\
         WHATSAPP_BRIDGE_TOKEN={WA_TOKEN}\n\
         WHATSAPP_ALLOWED_USERS={WA_CHAT}\n"
    );
    std::fs::write(ops_home.join(".env"), ops_env).expect("write ops .env");

    let env = Arc::new(ProcessEnvSnapshot::from_vars(std::iter::empty::<(
        &str,
        &str,
    )>()));
    let daemon = start_live_daemon(root.path().to_path_buf(), env)
        .await
        .expect("boot live daemon");

    // Wait until both secondary-profile platforms are connected.
    wait_for("ops platforms connected", || {
        let state = Arc::clone(&daemon.state);
        async move { state.all_platform_counts() == (2, 2) }
    })
    .await;

    // Default profile registry map stays empty/untouched.
    assert!(
        daemon.state.platforms().is_empty(),
        "default profile must remain untouched: {:?}",
        daemon.state.platforms()
    );

    let client = reqwest::Client::new();
    let gw_sms_url = format!("http://{}/webhooks/sms/ops", daemon.gateway);
    let dash_sms_url = format!("http://{}/webhooks/sms/ops", daemon.dashboard);

    // SMS webhook exists on gateway listener ONLY (not on dashboard).
    let params = [
        ("From", SMS_SENDER),
        ("To", SMS_FROM),
        ("Body", "hello sms"),
        ("MessageSid", "SM_GW_1"),
    ];
    let body = form_encode(&params);
    let sig_params: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let sig = twilio_signature(SMS_WEBHOOK_URL, &sig_params, SMS_TOKEN);

    let dash_resp = client
        .post(&dash_sms_url)
        .header("content-type", "application/x-www-form-urlencoded")
        .header("x-twilio-signature", &sig)
        .body(body.clone())
        .send()
        .await
        .expect("dashboard sms probe");
    let dash_ct = dash_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let dash_body = dash_resp.text().await.expect("dashboard probe body");
    assert!(
        dash_ct.contains("text/html") && !dash_body.contains("<Response"),
        "SMS webhook must not be mounted on the dashboard listener (got {dash_ct})"
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        sms_sent.lock().await.is_empty(),
        "dashboard probe must not trigger an SMS turn"
    );

    // Rejected delivery (bad signature) yields 403 and zero replies.
    let bad_resp = client
        .post(&gw_sms_url)
        .header("content-type", "application/x-www-form-urlencoded")
        .header("x-twilio-signature", "invalid-signature")
        .body(body.clone())
        .send()
        .await
        .expect("bad sms delivery");
    assert_eq!(bad_resp.status(), reqwest::StatusCode::FORBIDDEN);

    // Accepted delivery -> fixed answer `pong` back to the original SMS sender.
    let ok_resp = client
        .post(&gw_sms_url)
        .header("content-type", "application/x-www-form-urlencoded")
        .header("x-twilio-signature", &sig)
        .body(body.clone())
        .send()
        .await
        .expect("accepted sms delivery");
    assert_eq!(ok_resp.status(), reqwest::StatusCode::OK);

    // Replayed delivery with identical MessageSid -> 200 TwiML, zero extra replies.
    let replay_resp = client
        .post(&gw_sms_url)
        .header("content-type", "application/x-www-form-urlencoded")
        .header("x-twilio-signature", &sig)
        .body(body)
        .send()
        .await
        .expect("replayed sms delivery");
    assert_eq!(replay_resp.status(), reqwest::StatusCode::OK);

    wait_for("SMS pong reply", || {
        let sms_sent = Arc::clone(&sms_sent);
        async move { !sms_sent.lock().await.is_empty() }
    })
    .await;
    wait_for("WhatsApp bridge pong reply", || {
        let wa_sent = Arc::clone(&wa_sent);
        async move { !wa_sent.lock().await.is_empty() }
    })
    .await;

    // Brief settle window so any accidental duplicate turn would appear.
    tokio::time::sleep(Duration::from_millis(300)).await;

    let sms_replies = sms_sent.lock().await.clone();
    assert_eq!(
        sms_replies.len(),
        1,
        "exactly one SMS reply: {sms_replies:?}"
    );
    assert!(
        sms_replies[0].contains("pong"),
        "SMS reply text: {}",
        sms_replies[0]
    );
    assert!(
        sms_replies[0].contains("15550199"),
        "SMS reply targets original sender: {}",
        sms_replies[0]
    );

    let wa_replies = wa_sent.lock().await.clone();
    assert_eq!(
        wa_replies.len(),
        1,
        "exactly one WhatsApp reply: {wa_replies:?}"
    );
    assert_eq!(wa_replies[0]["chatId"], WA_CHAT);
    assert!(
        wa_replies[0]["replyTo"].is_null(),
        "WhatsApp factory sets ReplyMode::Off so DM reply omits replyTo: {}",
        wa_replies[0]
    );
    assert!(
        wa_replies[0]["message"]
            .as_str()
            .unwrap_or("")
            .contains("pong"),
        "WhatsApp reply text: {}",
        wa_replies[0]
    );

    // Health endpoint reports both active platforms and leaks no secrets or accounts.
    let health = client
        .get(format!("http://{}/health/detailed", daemon.gateway))
        .send()
        .await
        .expect("health/detailed")
        .text()
        .await
        .expect("health body");
    let health_json: Value = serde_json::from_str(&health).expect("health json");
    assert_eq!(health_json["status"], "ok", "{health}");
    assert_eq!(health_json["components"]["platforms"]["configured"], 2);
    assert_eq!(health_json["components"]["platforms"]["connected"], 2);
    for secret in [SMS_SID, SMS_TOKEN, SMS_FROM, SMS_SENDER, WA_TOKEN, WA_CHAT] {
        assert!(!health.contains(secret), "health leaked {secret}: {health}");
    }

    let report = daemon.stop().await.expect("clean drain");
    assert!(report.drained_clean);
}
