//! `hermes-tui-gateway` binary: websocket JSON-RPC server on the
//! `PORT_TUI_WS` environment address (loopback ephemeral fallback).

use hermes_tui_gateway::state::AppState;

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let state = AppState::with_echo();
    if let Err(error) = hermes_tui_gateway::run(state).await {
        eprintln!("hermes-tui-gateway failed: {error}");
        std::process::exit(1);
    }
}
