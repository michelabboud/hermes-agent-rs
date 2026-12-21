//! Daemon error types. Every failure is a typed value; nothing here
//! panics on bad input (garbage PID files, malformed bind env, ...).

use std::path::PathBuf;

/// Errors produced by the daemon crate (PID-lock, bind config, server).
#[derive(Debug, thiserror::Error)]
pub enum DaemonError {
    /// Filesystem failure while creating/opening the profile home or
    /// its PID/lock files.
    #[error("io error at {path}: {source}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Another live instance already owns this profile home. Raised
    /// instead of blocking: the second instance fails fast.
    #[error(
        "hermes-gateway already running for home {home} (pid {pid_label}, lock {lock_path}); \
         refusing second instance{suspect_note}",
        pid_label = pid.map(|p| p.to_string()).unwrap_or_else(|| "unknown".to_owned()),
        suspect_note = if *stale_suspected {
            " [recorded pid looks stale/dead; lock still held]"
        } else {
            ""
        }
    )]
    AlreadyRunning {
        /// Profile home the lock belongs to.
        home: PathBuf,
        /// PID recorded in the existing `gateway.pid`, when readable.
        pid: Option<u32>,
        /// Path of the held lock file.
        lock_path: PathBuf,
        /// True when the recorded PID is dead or its start-time
        /// fingerprint no longer matches (PID-reuse suspicion). The
        /// flock is still authoritative, so acquisition still refuses.
        stale_suspected: bool,
    },

    /// A `PORT_*` bind variable (or an explicit bind string) could not
    /// be parsed as a socket address or port number.
    #[error("invalid bind address in {var}={value:?}: {detail}")]
    InvalidBind {
        /// Environment variable name (or `"<explicit>"`).
        var: String,
        /// Offending value.
        value: String,
        /// Why it did not parse (kept as text; the parse error
        /// itself is not chained as a `#[source]`).
        detail: String,
    },

    /// The troll port registry lookup failed (nonzero exit, spawn
    /// denial, invalid UTF-8, or a malformed/duplicate/partial
    /// lease), so no value could be resolved for `key`. The reason
    /// carries only a scrubbed category, a known key, or an exit
    /// status — never raw troll stdout or stderr.
    #[error(
        "{key}: troll port lookup failed ({reason}); run troll env hermes-agent-rs or set {key}"
    )]
    PortRegistry {
        /// Port environment variable that could not be resolved.
        key: String,
        /// Scrubbed failure category (known key and/or exit status).
        reason: String,
    },

    /// Binding a listener failed (address in use, permission, ...).
    #[error("failed to bind {addr} for {listener}: {source}")]
    Bind {
        /// Address that was requested.
        addr: std::net::SocketAddr,
        /// Listener name, e.g. `"gateway"` or `"dashboard"`.
        listener: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Serving an accepting listener returned an error.
    #[error("server {listener} failed: {source}")]
    Serve {
        /// Listener name.
        listener: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Dashboard auth settings are invalid, incomplete, or
    /// unreadable. Fixed literal only — never formatted config
    /// values, which may contain raw secrets.
    #[error("dashboard auth config: {0}")]
    DashboardAuthConfig(&'static str),
}

/// Convenience alias used across the crate.
pub type DaemonResult<T> = Result<T, DaemonError>;
