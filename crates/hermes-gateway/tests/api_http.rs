//! Live HTTP test for the gateway API server on an OS-assigned port
//! (`127.0.0.1:0` — never a permanent port, hard constraint 2).

use std::net::SocketAddr;
use std::time::Duration;

use futures::StreamExt;
use hermes_gateway::api::{ApiState, bind};
use serde_json::Value;

#[tokio::test(flavor = "multi_thread")]
async fn health_runs_and_sse_events_over_real_http() {
    let (addr, server) = bind(
        ApiState::with_in_memory_starter(),
        SocketAddr::from(([127, 0, 0, 1], 0)),
    )
    .await
    .expect("bind port 0");
    assert_ne!(addr.port(), 0, "OS must assign a concrete port");
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // GET /health
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .expect("health request")
        .error_for_status()
        .expect("health 2xx")
        .json()
        .await
        .expect("health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["platform"], "gateway");

    // POST /runs starts a run.
    let resp = client
        .post(format!("{base}/runs"))
        .json(&serde_json::json!({ "input": "hello gateway" }))
        .send()
        .await
        .expect("post runs");
    assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
    let started: Value = resp.json().await.expect("runs json");
    let run_id = started["run_id"]
        .as_str()
        .expect("run_id present")
        .to_owned();
    assert_eq!(started["status"], "started");

    // GET /runs/{id}/events streams SSE; read until the terminal event
    // (the in-memory starter publishes started → delta → completed).
    let mut stream = client
        .get(format!("{base}/runs/{run_id}/events"))
        .send()
        .await
        .expect("events request")
        .error_for_status()
        .expect("events 2xx")
        .bytes_stream();
    let mut body = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !body.contains("run.completed") {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for run.completed; received:\n{body}"
        );
        match tokio::time::timeout(Duration::from_secs(2), stream.next()).await {
            Ok(Some(Ok(chunk))) => body.push_str(&String::from_utf8_lossy(&chunk)),
            Ok(Some(Err(err))) => panic!("stream error: {err}"),
            Ok(None) => break,
            Err(_) => panic!("timed out on SSE chunk; received:\n{body}"),
        }
    }
    assert!(body.contains("run.started"), "missing started:\n{body}");
    assert!(body.contains("message.delta"), "missing delta:\n{body}");
    assert!(
        body.contains("hello gateway"),
        "delta must echo input:\n{body}"
    );
    assert!(body.contains("data:"), "SSE data frames expected:\n{body}");

    // Malformed JSON is a client error, never a panic or 500.
    let malformed = client
        .post(format!("{base}/runs"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .expect("malformed post");
    assert!(
        malformed.status().is_client_error(),
        "malformed JSON must be 4xx, got {}",
        malformed.status()
    );

    // Empty input is refused by the handler itself.
    let empty = client
        .post(format!("{base}/runs"))
        .json(&serde_json::json!({ "input": "   " }))
        .send()
        .await
        .expect("empty post");
    assert_eq!(empty.status(), reqwest::StatusCode::BAD_REQUEST);

    // Unknown run id is 404, not 500.
    let missing = client
        .get(format!("{base}/runs/run-9999/events"))
        .send()
        .await
        .expect("missing run request");
    assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn v1_aliases_serve_the_same_surface() {
    let (addr, server) = bind(
        ApiState::with_in_memory_starter(),
        SocketAddr::from(([127, 0, 0, 1], 0)),
    )
    .await
    .expect("bind port 0");
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let health = client
        .get(format!("{base}/v1/health"))
        .send()
        .await
        .expect("v1 health");
    assert_eq!(health.status(), reqwest::StatusCode::OK);

    let resp = client
        .post(format!("{base}/v1/runs"))
        .json(&serde_json::json!({ "input": "via v1" }))
        .send()
        .await
        .expect("v1 runs");
    assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);

    server.abort();
}
