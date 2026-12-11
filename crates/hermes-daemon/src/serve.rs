//! Gateway daemon serving entry, invoked by the `hermes-agent`
//! binary's `gateway` subcommand (one binary for the whole product).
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
//! Seam (honest): the adapter registry is empty in this process and
//! [`LoggingHandler`] logs/drops inbound messages; no database is
//! opened here (constraint 1 — sessions flow through the gateway
//! core's `SessionPort` trait, not this supervisor loop).

use std::future::IntoFuture;
use std::process::ExitCode;
use std::sync::Arc;

use async_trait::async_trait;
use hermes_gateway::InboundMessage;
use hermes_home::HomeResolver;

use crate::{
    BindConfig, DaemonError, InboundHandler, PidLock, RuntimeState, Supervisor, SupervisorConfig,
    dashboard_router, gateway_router,
};

/// Logging inbound handler: counts/ids only, never message bodies
/// (logs could otherwise leak user content).
struct LoggingHandler;

#[async_trait]
impl InboundHandler for LoggingHandler {
    async fn handle(&self, msg: InboundMessage) {
        eprintln!(
            "hermes-agent gateway: inbound platform={} chat={} user={} text_len={}",
            msg.platform,
            msg.chat_id,
            msg.user_id,
            msg.text.len()
        );
    }
}

/// Map a daemon error to the CLI process exit code.
pub fn exit_code_for(err: &DaemonError) -> ExitCode {
    match err {
        // Bad operator configuration: distinct, scriptable code
        // (mirrors the Python daemon's corrupt-config SystemExit(2)).
        DaemonError::InvalidBind { .. } => ExitCode::from(2),
        _ => ExitCode::from(1),
    }
}

/// Startup warning for a missing tui upstream: `Some(line)` when the
/// `PORT_TUI_WS` value is unset/empty/unparseable (the exact predicate
/// the `/api/ws` proxy applies via
/// [`crate::dashboard_api_chat::upstream_url_from_value`]), `None`
/// when the value resolves. Pure over the raw env value so tests need
/// no process-env mutation and no stderr capture.
fn tui_ws_startup_warning(raw: Option<&str>) -> Option<String> {
    if crate::dashboard_api_chat::upstream_url_from_value(raw).is_some() {
        return None;
    }
    Some(format!(
        "hermes-agent gateway: warning: {} is unset or invalid; dashboard chat socket (/api/ws) will return 503 until the tui-gateway upstream is configured",
        crate::dashboard_api_chat::PORT_TUI_WS_ENV
    ))
}

/// CLI entry for `hermes-agent gateway`: serve until SIGINT/SIGTERM,
/// printing the drain report like the former standalone binary did.
pub async fn run_gateway() -> ExitCode {
    match serve_daemon().await {
        Ok(report) => {
            eprintln!(
                "hermes-agent gateway: stopped received={} completed={} failures={} abandoned={} clean_drain={}",
                report.received,
                report.completed,
                report.handler_failures,
                report.abandoned,
                report.drained_clean
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("hermes-agent gateway: {err}");
            exit_code_for(&err)
        }
    }
}

/// Bind both listeners and run the supervisor until shutdown.
pub async fn serve_daemon() -> Result<crate::DrainReport, DaemonError> {
    let resolved_home =
        HomeResolver::process()
            .hermes_home()
            .map_err(|source| DaemonError::Io {
                path: std::path::PathBuf::from("<hermes-home>"),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, source.to_string()),
            })?;
    // Python-live diversion BEFORE anything opens a database
    // (the cron ticker opens cron.db/state.db per profile): a
    // home resolving onto `~/.hermes` diverts to `~/.hermes-rs`;
    // ambiguous diversion refuses ticking (serving continues,
    // `scheduler_active` stays false) rather than risking the
    // Python DB. Via the CLI binary the env is usually already
    // diverted, making this a pass-through.
    let (home, python_root, ticker_refused) = match crate::cron_ticker::effective_home(
        &resolved_home,
    ) {
        Ok((home, python_root)) => {
            if let Some(python_root) = &python_root {
                eprintln!(
                    "note: {} is the Python live home; using {} for Rust data (set HERMES_HOME to choose a different root)",
                    python_root.display(),
                    home.display()
                );
            }
            (home, python_root, false)
        }
        Err(error) => {
            eprintln!(
                "hermes-agent gateway: warning: unattended drivers disabled: {error}; scheduled cron jobs will not fire automatically, the kanban dispatcher will not tick, and idle goals/loops will not continue"
            );
            (resolved_home, None, true)
        }
    };

    // Ownership first: refuse a second instance before binding.
    let _pid_lock = PidLock::acquire(&home)?;

    let binds = BindConfig::from_env()?;
    // Loud at startup, not on first chat connect: without a valid
    // tui upstream the dashboard chat socket can only 503. The
    // lease default counts (same resolution as the chat socket).
    let tui_ws_raw = crate::config::env_or_troll(crate::dashboard_api_chat::PORT_TUI_WS_ENV);
    if let Some(warning) = tui_ws_startup_warning(tui_ws_raw.as_deref()) {
        eprintln!("{warning}");
    }
    // The cron ticker spawns below alongside the supervisor; when
    // diversion was refused it stays off and the dashboard keeps
    // reporting `scheduler_active: false` (already warned above).
    // Profiles without a configured provider key are skipped per
    // cycle by the ticker's preflight (warned once per profile).
    let state = Arc::new(RuntimeState::new(std::process::id(), home.clone()));
    state.set_python_root(python_root.clone());
    let (shutdown_tx, shutdown_rx) = crate::shutdown_pair();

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
        "hermes-agent gateway: home={} gateway={} dashboard=http://{}/",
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
        let _ = crate::systemd::notify_ready();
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
                let _ = crate::systemd::notify_stopping();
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

    // Seam: real adapters register here at merge.
    let supervisor = Supervisor::new(
        Vec::new(),
        Arc::new(LoggingHandler),
        SupervisorConfig::default(),
    );

    let supervisor_task = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));
    // Cron ticker: real agent turns per profile on the 60 s
    // cadence. `scheduler_active` flips true only after the task
    // is actually spawned (never when diversion refused ticking).
    let ticker_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::cron_ticker::CronTicker::production(home.clone(), python_root.clone())
                .run(shutdown_tx.subscribe()),
        );
        state.set_scheduler_active(true);
        eprintln!(
            "hermes-agent gateway: cron ticker active: scheduled jobs run real agent turns every {}s per profile",
            hermes_cron::TICK_INTERVAL_SECS
        );
        Some(task)
    };
    // Kanban dispatcher: real agent-turn workers per profile
    // board on the 60 s cadence, per-board flock +
    // `skipped_locked` skip, per-profile cap from config
    // (default 1, noted per profile by the driver). Same
    // diversion refusal as the cron ticker: never tick the
    // Python-live board.
    let kanban_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::kanban_driver::KanbanDriver::production(home.clone(), python_root.clone())
                .run(shutdown_tx.subscribe()),
        );
        eprintln!(
            "hermes-agent gateway: kanban dispatcher active: ticks every {}s per profile board (per-profile cap from kanban.max_in_progress_per_profile, default {})",
            crate::kanban_driver::KANBAN_DISPATCH_INTERVAL_SECS,
            crate::kanban_driver::DEFAULT_KANBAN_PER_PROFILE_CAP
        );
        Some(task)
    };
    // Goals/loop watcher: idle goals and due loops continue via
    // real unattended turns every 5 s. Honest surface gap: this
    // daemon has no synthetic gateway-message injection (no
    // platform routing, busy-session deferral, or status
    // notices) — turns run unattended in the persisted session
    // and verdicts log to stderr.
    let goals_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::goals_watcher::GoalsWatcher::production(home.clone(), python_root.clone())
                .run(shutdown_tx.subscribe()),
        );
        eprintln!(
            "hermes-agent gateway: goals watcher active: idle goals/loops continue every {}s per profile via real turns; note: no synthetic gateway-message surface in this daemon (continuations run unattended in-session, verdicts log here)",
            crate::goals_watcher::GOALS_WATCHER_INTERVAL_SECS
        );
        Some(task)
    };
    let gateway_task = tokio::spawn(gateway_server.into_future());
    let dashboard_task = tokio::spawn(dashboard_server.into_future());

    let report = supervisor_task.await.map_err(|join| DaemonError::Serve {
        listener: "supervisor".to_owned(),
        source: std::io::Error::other(format!("supervisor task ended: {join}")),
    })?;
    let _ = gateway_task.await;
    let _ = dashboard_task.await;
    if let Some(task) = kanban_task {
        // Shutdown already flipped: an in-flight worker turn is
        // abandoned at its next await point; its claim simply
        // expires (lease) for a later tick — never fake-settled.
        task.abort();
        let _ = task.await;
    }
    if let Some(task) = goals_task {
        // Abort bounds the wait like the cron ticker; a blocking
        // cycle already running settles through the stores on
        // its own thread (see goals_watcher::run docs).
        task.abort();
    }
    if let Some(task) = ticker_task {
        // Shutdown already flipped: the ticker exits after its
        // current cycle; abort bounds the wait for a long turn.
        // An aborted mid-turn claim simply expires (300 s lease)
        // with its slot already advanced — never fake-settled.
        task.abort();
        let _ = task.await;
        state.set_scheduler_active(false);
    }

    state.set_gateway_state(crate::state::STATE_STOPPED);
    // _pid_lock drops here: pid file removed, flock released last.
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tui_ws_warning_names_env_and_503_consequence() {
        // Unset, empty, and unparseable all warn (same predicate the
        // /api/ws proxy applies), on exactly one line.
        for raw in [None, Some(""), Some("  "), Some("not a port")] {
            let warning = tui_ws_startup_warning(raw).expect("warning for unset/invalid upstream");
            assert!(warning.contains("PORT_TUI_WS"), "{warning}");
            assert!(warning.contains("/api/ws"), "{warning}");
            assert!(warning.contains("503"), "{warning}");
            assert!(!warning.contains('\n'), "one line: {warning}");
        }
        // Resolvable values (bare port and host:port) stay silent.
        for raw in [Some("10002"), Some("127.0.0.1:10002"), Some("[::1]:0")] {
            assert_eq!(tui_ws_startup_warning(raw), None, "{raw:?}");
        }
    }
}
