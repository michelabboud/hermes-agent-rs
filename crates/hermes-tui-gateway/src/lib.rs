//! Hermes TUI gateway server (Rust port of the Python `tui_gateway`
//! websocket transport; the Ink TypeScript frontend stays as-is).
//!
//! The crate owns the JSON-RPC surface only: a dispatch table keyed by
//! method name covering the full upstream inventory (59 canonical
//! `hermes-gateway-v1` methods plus 270 legacy methods, extracted from
//! `~/projects/hermes-agent/tui_gateway/contracts/` — see
//! [`inventory`]), [`AppState`] session/prompt state, the server-request
//! (SRQ) modal queue, and bounded per-session replay rings with
//! sequence numbers. Fully implemented: negotiation (`client.hello` /
//! `initialize`, `ping`, capabilities, `runtime.describe`), session
//! create/list/resume/status/history/info/close, prompt submit through
//! an injected [`Responder`] (the binary wires the real agent turn
//! runner; [`EchoResponder`] is a test-only seam and is never served
//! in production), cancel/interrupt,
//! SRQ answering (`request.answer`, `clarify.lock`/`respond`,
//! `approval.respond`, and `srq-*` response frames), and replay fetch
//! (`session.events.since` / `session.events.stats`), and profile-bound
//! `provider.auth.status` / `provider.auth.refresh` with requester-only
//! `provider.auth.changed` notifications. Every other
//! inventoried method answers `-32601` with `data.not_implemented`.
//!
//! Hard constraints honored: this crate opens no database file — all
//! state is in memory and persistence, when wired, goes through the
//! `hermes-contracts` `SessionPort` trait only. The listen port is
//! consumed solely from the `PORT_TUI_WS` environment variable
//! ([`server::bind_addr_from_env`]), falling back to `127.0.0.1:0`.

pub mod dispatch;
pub mod inventory;
pub mod server;
pub mod state;

pub use dispatch::{dispatch_raw, dispatch_value};
pub use inventory::{
    CANONICAL_METHODS, LEGACY_METHODS, METHOD_ALIASES, SERVER_REQUEST_METHODS, is_inventoried,
    resolve_alias,
};
pub use server::{ServeError, bind_addr_from_env, router, serve};
pub use state::provider_auth::ProviderAuthBackend;
pub use state::{
    AppState, ClosureResponder, Config, EchoResponder, ReplayPage, Responder, RpcError,
    SessionState,
};

/// Run the gateway on the `PORT_TUI_WS` address until interrupted by
/// task abort. Used by the binary; tests use [`serve`] directly.
pub async fn run(state: AppState) -> Result<(), ServeError> {
    let addr = bind_addr_from_env();
    let (local_addr, handle) = serve(state, addr).await?;
    eprintln!("hermes-tui-gateway listening on ws://{local_addr}/ws");
    match handle.await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(ServeError::Bind {
            addr: local_addr,
            source: error,
        }),
        Err(join_error) => Err(ServeError::Bind {
            addr: local_addr,
            source: std::io::Error::other(join_error.to_string()),
        }),
    }
}
