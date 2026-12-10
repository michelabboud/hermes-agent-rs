//! `hermes-acp` stdio entry point.
//!
//! Production default (gateway-projection) needs a daemon-backed
//! `SessionPort` + gateway responder, which are wired by the integrator
//! (Wave 3 daemon crate) — this binary does not fake them. The only mode
//! this standalone binary can honestly run today is the explicit
//! `--echo-responder` smoke mode, labelled as such on stderr.

use std::sync::Arc;

use hermes_acp::responder::EchoResponder;
use hermes_acp::server::AcpServer;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("hermes-acp {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if !args.iter().any(|a| a == "--echo-responder") {
        eprintln!(
            "hermes-acp: gateway-projection mode requires the daemon-wired \
             SessionPort/responder (integrator follow-up); refusing to fake \
             an agent. Pass --echo-responder for a labelled smoke test."
        );
        std::process::exit(2);
    }
    eprintln!("hermes-acp: ECHO RESPONDER smoke mode (not a model-backed agent)");
    let server = AcpServer::in_process(Arc::new(EchoResponder::new()));
    if let Err(e) = server.run_stdio().await {
        eprintln!("hermes-acp: stdio serve failed: {e}");
        std::process::exit(1);
    }
}
