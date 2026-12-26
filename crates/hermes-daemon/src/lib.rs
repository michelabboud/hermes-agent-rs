//! Hermes gateway daemon crate (`hermes-gateway` binary + dashboard
//! HTTP surface).
//!
//! Owns process supervision only:
//! - per-profile-home PID lock (`gateway.lock` flock + `gateway.pid`
//!   record) so a second instance fails fast;
//! - a tick-based supervision loop over `Box<dyn PlatformAdapter>`
//!   registries (the frozen F3a trait from `hermes-gateway`) with
//!   bounded polls and graceful drain-before-close on shutdown;
//! - two HTTP listeners: gateway routes on the gateway listener
//!   and the dashboard operations console (embedded HTML/CSS/JS,
//!   `/health`, `/api/status`) on its own listener. Binds come from
//!   `PORT_GATEWAY` / `PORT_DASHBOARD` env vars (troll reservation),
//!   falling back to `127.0.0.1:0`; no port number is hardcoded.
//!
//! Database ownership: this crate opens no database file directly.
//! The unattended drivers delegate every open to the owning crate
//! on that profile's own files under the Python-live diversion
//! guard (`effective_home` refuses ambiguous diversion and the
//! drivers stay off): the cron ticker drives `cron.db` through
//! `hermes-cron`, the kanban driver ticks `kanban.db` through
//! `hermes-kanban`, and the goals watcher reads/writes goal/loop
//! rows in `state.db` through the `hermes-store` `state_meta`
//! adapter. Turn persistence flows through the same
//! `hermes-contracts` `SessionPort` seam (hard constraint 1) —
//! the binary ships a logging placeholder handler and an empty
//! adapter registry as explicit seams, labelled as such in
//! `src/main.rs`.
//!
//! Optional systemd notification (`sd_notify` datagrams, feature
//! `systemd`) lives in [`systemd`]; without the feature the module
//! is inert.

pub mod chat_access;
pub mod chat_cron;
pub mod commands;
pub mod config;
pub mod cron_ticker;
pub mod curator_driver;
pub mod dashboard_api;
pub mod dashboard_api_chat;
pub mod dashboard_api_config_raw;
pub mod dashboard_api_consent;
pub mod dashboard_api_desktop_prefs;
pub mod dashboard_api_desktop_sessions;
pub mod dashboard_api_ext;
pub mod dashboard_api_files;
pub mod dashboard_api_kanban;
pub mod dashboard_api_messaging;
pub mod dashboard_api_migrate;
pub mod dashboard_api_models;
pub mod dashboard_api_oauth;
pub mod dashboard_api_ops;
pub mod dashboard_api_ops2;
pub mod dashboard_api_stubs;
pub mod dashboard_api_targets;
pub(crate) mod dashboard_auth;
pub(crate) mod dashboard_auth_jwt;
pub(crate) mod dashboard_auth_oidc;
pub(crate) mod dashboard_auth_routes;
pub(crate) mod dashboard_socket_auth;
pub mod delivery;
pub mod error;
pub mod goals_watcher;
pub mod http;
pub mod kanban_archive;
pub mod kanban_board_lifecycle;
pub mod kanban_boards;
pub mod kanban_driver;
pub mod kanban_notify_driver;
pub mod kanban_process_inspect;
pub mod kanban_tick_report;
pub mod kanban_worker_log;
pub mod kanban_workspace;
pub mod messaging;
pub mod pid_lock;
pub mod platforms;
pub mod serve;
pub mod state;
pub mod subscription_proxy;
pub mod supervisor;

#[cfg(all(target_os = "linux", feature = "systemd"))]
pub mod systemd;

pub use config::{BindConfig, PORT_DASHBOARD_ENV, PORT_GATEWAY_ENV};
pub use cron_ticker::{
    CronTicker, DaemonCronTurnPort, ProfileInfo, effective_home, enumerate_profiles,
    production_port,
};
pub use curator_driver::{
    CURATOR_DRIVER_INTERVAL_SECS, CuratorConfig, CuratorCycleReport, CuratorDriver, CuratorIdleFn,
    CuratorProfileOutcome, curator_claim_path, curator_state_path,
};
pub use error::{DaemonError, DaemonResult};
pub use goals_watcher::{
    GOALS_WATCHER_INTERVAL_SECS, GOALS_WATCHER_MAX_DRIVEN_TICKS_PER_CYCLE, GoalsTurnPort,
    GoalsWatcher, ProductionGateRunner, ProductionGoalJudge, ProductionGoalsTurnPort,
    WatcherCycleReport, production_gate_factory, production_gate_factory_with_env_snapshot,
    production_store_factory,
};
pub use http::{
    DASHBOARD_CSS, DASHBOARD_FAVICON_SVG, DASHBOARD_HTML, DASHBOARD_INDEX_HTML, DASHBOARD_JS,
    dashboard_router, gateway_router,
};
pub use kanban_driver::{
    DEFAULT_KANBAN_PER_PROFILE_CAP, KANBAN_DISPATCH_INTERVAL_SECS, KANBAN_HEARTBEAT_INTERVAL_SECS,
    KanbanDaemonConfig, KanbanDriver, KanbanTickOutcome, ProductionKanbanWorker,
    build_kanban_worker_prompt, dispatch_lock_path,
};
pub use pid_lock::{PidLock, PidRecord};
pub use serve::{exit_code_for, run_gateway, run_gateway_with, serve_daemon, serve_daemon_with};
pub use state::RuntimeState;
pub use supervisor::{
    DrainReport, InboundHandler, ShutdownReceiver, ShutdownSender, Supervisor, SupervisorConfig,
    shutdown_pair,
};
