//! Live websocket test: tokio-tungstenite client against the axum
//! server bound on the ephemeral loopback address.

use futures::{SinkExt, StreamExt};
use hermes_tui_gateway::state::AppState;
use serde_json::{Value, json};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

async fn recv_json<S>(stream: &mut S) -> Value
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let next = tokio::time::timeout(Duration::from_secs(10), stream.next())
        .await
        .expect("frame within timeout")
        .expect("stream item")
        .expect("websocket frame ok");
    match next {
        Message::Text(text) => serde_json::from_str(&text).expect("server frame is json"),
        other => panic!("expected text frame, got {other:?}"),
    }
}

async fn call<S>(stream: &mut S, id: u64, method: &str, params: Value) -> Value
where
    S: SinkExt<Message>
        + StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
        + Unpin,
    S::Error: std::fmt::Debug,
{
    let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    stream
        .send(Message::Text(req.to_string().into()))
        .await
        .expect("send request");
    loop {
        let frame = recv_json(stream).await;
        if frame.get("id").and_then(Value::as_u64) == Some(id) {
            return frame;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn live_initialize_session_prompt_replay() {
    let (addr, handle) =
        hermes_tui_gateway::serve(AppState::with_echo(), "127.0.0.1:0".parse().unwrap())
            .await
            .expect("serve");
    let url = format!("ws://{addr}/ws");
    let (mut stream, _) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("connect websocket");

    let ready = recv_json(&mut stream).await;
    assert_eq!(ready["method"], "event");
    assert_eq!(ready["params"]["type"], "gateway.ready");
    let epoch = ready["params"]["replay_epoch"]
        .as_str()
        .expect("epoch")
        .to_owned();

    let hello = call(&mut stream, 1, "client.hello", json!({})).await;
    assert_eq!(hello["result"]["protocol"], "hermes-gateway-v1");
    assert_eq!(hello["result"]["replay_epoch"].as_str().unwrap(), epoch);

    let created = call(&mut stream, 2, "session.create", json!({"title": "live"})).await;
    let session_id = created["result"]["session_id"]
        .as_str()
        .expect("session id")
        .to_owned();

    let submit = call(
        &mut stream,
        3,
        "prompt.submit",
        json!({"session_id": session_id, "text": "ping over ws"}),
    )
    .await;
    assert_eq!(submit["result"]["status"], "streaming");
    assert_eq!(submit["result"]["assistant_text"], "echo: ping over ws");

    let replay = call(
        &mut stream,
        4,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    let events = replay["result"]["events"].as_array().expect("events array");
    assert_eq!(events.len(), 3);
    assert_eq!(events[0]["type"], "message.start");
    assert_eq!(events[1]["type"], "message.delta");
    assert_eq!(events[1]["payload"]["text"], "echo: ping over ws");
    assert_eq!(events[2]["type"], "message.complete");
    assert_eq!(events[2]["payload"]["text"], "echo: ping over ws");
    assert_eq!(events[2]["payload"]["status"], "ok");
    assert_eq!(replay["result"]["epoch"].as_str().unwrap(), epoch);

    // Malformed text answers a parse error instead of dropping the socket.
    stream
        .send(Message::Text("{broken".into()))
        .await
        .expect("send broken");
    let parse_error = recv_json(&mut stream).await;
    assert_eq!(parse_error["error"]["code"], -32700);

    stream.send(Message::Close(None)).await.expect("send close");
    handle.abort();
}
