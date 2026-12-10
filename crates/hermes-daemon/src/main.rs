//! `hermes-gateway` daemon binary.
//!
//! Startup order (mirrors the Python daemon's ownership-first boot):
//! 1. Resolve the profile home (`HERMES_HOME` via `hermes-home`).
//! 2. Take the per-home PID lock — a second instance fails fast here,
//!    before touching any port.
//! 3. Resolve binds from `PORT_GATEWAY` / `PORT_DASHBOARD` env vars
//!    (unset falls back to `127.0.0.1:0` ephemeral loopback).
//! 4. Bind both listeners, serve gateway + dashboard routers, and
//!    run the tick supervisor over the adapter registry.
//! 5. On SIGINT/SIGTERM: flip the shutdown flag — listeners stop
//!    accepting, the supervisor stops polling, in-flight handlers
//!    drain to their deadline, adapters close, PID lock releases.
//!
//! Integrator seams (explicit placeholders, not finished wiring):
//! - the adapter registry is EMPTY: real `PlatformAdapter` impls
//!   (Telegram/Discord/...) register here at merge;
//! - [`LoggingHandler`] logs and drops inbound messages instead of
//!   persisting via `hermes-contracts` `SessionPort` and running a
//!   turn. No database is opened by this binary (constraint 1).

use std::future::IntoFuture;
use std::process::ExitCode;
use std::sync::Arc;

use async_trait::async_trait;
use hermes_daemon::{
    BindConfig, DaemonError, InboundHandler, PidLock, RuntimeState, Supervisor, SupervisorConfig,
    dashboard_router, gateway_router,
};
use hermes_gateway::InboundMessage;
use hermes_home::HomeResolver;

const USAGE: &str = "usage: hermes-gateway [--version] [--help]";

/// Placeholder inbound handler: counts/ids only, never message
/// bodies (logs could otherwise leak user content). Replaced at
/// integration by a `SessionPort`-backed turn handler.
struct LoggingHandler;

#[async_trait]
impl InboundHandler for LoggingHandler {
    async fn handle(&self, msg: InboundMessage) {
        eprintln!(
            "hermes-gateway: inbound platform={} chat={} user={} text_len={}",
            msg.platform,
            msg.chat_id,
            msg.user_id,
            msg.text.len()
        );
    }
}

fn exit_code_for(err: &DaemonError) -> ExitCode {
    match err {
        // Bad operator configuration: distinct, scriptable code
        // (mirrors the Python daemon's corrupt-config SystemExit(2)).
        DaemonError::InvalidBind { .. } => ExitCode::from(2),
        _ => ExitCode::from(1),
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for arg in &args {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("hermes-gateway {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("hermes-gateway: unknown option {other:?}\n{USAGE}");
                return ExitCode::from(2);
            }
            _ => {}
        }
    }

    match run().await {
        Ok(report) => {
            eprintln!(
                "hermes-gateway: stopped received={} completed={} failures={} abandoned={} clean_drain={}",
                report.received,
                report.completed,
                report.handler_failures,
                report.abandoned,
                report.drained_clean
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("hermes-gateway: {err}");
            exit_code_for(&err)
        }
    }
}

async fn run() -> Result<hermes_daemon::DrainReport, DaemonError> {
    let home = HomeResolver::process()
        .hermes_home()
        .map_err(|source| DaemonError::Io {
            path: std::path::PathBuf::from("<hermes-home>"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, source.to_string()),
        })?;

    // Ownership first: refuse a second instance before binding.
    let _pid_lock = PidLock::acquire(&home)?;

    let binds = BindConfig::from_env()?;
    let state = Arc::new(RuntimeState::new(std::process::id(), home.clone()));
    let (shutdown_tx, shutdown_rx) = hermes_daemon::shutdown_pair();

    let gateway_listener =
        tokio::net::TcpListener::bind(binds.gateway)
            .await
            .map_err(|source| DaemonError::Bind {
                addr: binds.gateway,
                listener: "gateway".to_owned(),
                source,
            })?;
    let dashboard_listener = tokio::net::TcpListener::bind(binds.dashboard)
        .await
        .map_err(|source| DaemonError::Bind {
            addr: binds.dashboard,
            listener: "dashboard".to_owned(),
            source,
        })?;
    eprintln!(
        "hermes-gateway: home={} gateway={} dashboard={}",
        home.display(),
        gateway_listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| binds.gateway.to_string()),
        dashboard_listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| binds.dashboard.to_string()),
    );

    #[cfg(feature = "systemd")]
    {
        let _ = hermes_daemon::systemd::notify_ready();
    }

    // Signal watcher: SIGINT/SIGTERM flip the shared shutdown flag.
    {
        let tx = shutdown_tx.clone();
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                let mut term =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                        .expect("SIGTERM handler registration");
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
            #[cfg(feature = "systemd")]
            {
                let _ = hermes_daemon::systemd::notify_stopping();
            }
            let _ = tx.send(true);
        });
    }

    // HTTP servers stop accepting on the same flag the supervisor
    // drains on, so one signal drives the whole shutdown ordering.
    let mut gw_rx = shutdown_tx.subscribe();
    let gateway_server = axum::serve(gateway_listener, gateway_router(Arc::clone(&state)))
        .with_graceful_shutdown(async move {
            let _ = gw_rx.wait_for(|v| *v).await;
        });
    let mut dash_rx = shutdown_tx.subscribe();
    let dashboard_server = axum::serve(dashboard_listener, dashboard_router(Arc::clone(&state)))
        .with_graceful_shutdown(async move {
            let _ = dash_rx.wait_for(|v| *v).await;
        });

    // Integrator seam: real adapters register here at merge.
    let supervisor = Supervisor::new(
        Vec::new(),
        Arc::new(LoggingHandler),
        SupervisorConfig::default(),
    );

    let supervisor_task = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));
    let gateway_task = tokio::spawn(gateway_server.into_future());
    let dashboard_task = tokio::spawn(dashboard_server.into_future());

    let report = supervisor_task.await.map_err(|join| DaemonError::Serve {
        listener: "supervisor".to_owned(),
        source: std::io::Error::other(format!("supervisor task ended: {join}")),
    })?;
    let _ = gateway_task.await;
    let _ = dashboard_task.await;

    state.set_gateway_state(hermes_daemon::state::STATE_STOPPED);
    // _pid_lock drops here: pid file removed, flock released last.
    Ok(report)
}
