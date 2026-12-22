//! Live-socket revocation leases (D9b): one [`SocketLease`] per
//! open dashboard socket, bound to the session family (or expiry
//! deadline) behind its redeemed [`SocketGrant`].
//!
//! - Session sockets (family `Some`) subscribe to the family's
//!   `watch` channel via `DashboardAuth::subscribe_family`.
//!   Logout, terminal refresh failure, and expiry purge all funnel
//!   through `drop_family`, which flips the channel to `false`;
//!   the lease observes it and the socket closes. Rotation never
//!   touches the channel, so leases survive rotation.
//! - Provisioned sockets (family `None` in gated mode) have no
//!   family to watch; their lease is a timer at the grant's
//!   24 h provisioned cap.
//! - Off-mode sockets are perpetually live: loopback has no
//!   families, and the legacy ticket's redemption window is not a
//!   socket lifetime, so no subscription and no timer.
//!
//! No background per-ticket tasks: the lease is a receiver plus
//! an optional deadline, polled (`is_live`) and awaited (`wait`)
//! by the socket loops themselves.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::dashboard_api_chat::SocketGrant;
use crate::dashboard_auth::DashboardAuth;

/// Close code a revoked socket sends: application-scoped
/// unauthorized, with [`SOCKET_REVOKED_CLOSE_REASON`].
pub(crate) const SOCKET_REVOKED_CLOSE_CODE: u16 = 4401;
/// Close reason a revoked socket sends.
pub(crate) const SOCKET_REVOKED_CLOSE_REASON: &str = "Unauthorized";

/// One live socket's revocation lease: an optional family
/// `watch` receiver plus an optional expiry deadline. `live` is
/// the subscription-time verdict: a family already dead at
/// subscribe time yields a lease that is dead on arrival (no
/// receiver, no wait).
pub(crate) struct SocketLease {
    live: bool,
    rx: Option<tokio::sync::watch::Receiver<bool>>,
    deadline: Option<tokio::time::Instant>,
}

impl SocketLease {
    /// Bind a lease to a redeemed grant. Off mode is perpetually
    /// live; gated session grants subscribe to their family
    /// (dead family = dead lease); gated provisioned grants arm
    /// the grant's expiry as a timer (`u64::MAX` = no timer).
    pub(crate) fn for_grant(auth: &DashboardAuth, grant: &SocketGrant) -> Self {
        if !auth.required() {
            return Self::perpetual();
        }
        match &grant.family {
            Some(family) => match auth.subscribe_family(family) {
                Some(rx) => Self {
                    live: true,
                    rx: Some(rx),
                    deadline: deadline_for(grant.expires_at),
                },
                None => Self::dead(),
            },
            None => Self {
                live: true,
                rx: None,
                deadline: deadline_for(grant.expires_at),
            },
        }
    }

    /// Perpetually live: no family, no timer. Off mode only.
    fn perpetual() -> Self {
        Self {
            live: true,
            rx: None,
            deadline: None,
        }
    }

    /// Dead on arrival: the family was already gone at subscribe
    /// time. Fails closed: `is_live` is false and `wait`
    /// resolves at once.
    fn dead() -> Self {
        Self {
            live: false,
            rx: None,
            deadline: None,
        }
    }

    /// Whether the lease is still live: subscribed and neither
    /// the family watch nor the deadline has fired.
    pub(crate) fn is_live(&self) -> bool {
        if !self.live {
            return false;
        }
        if let Some(rx) = &self.rx {
            // A dropped sender (fail closed) or a flipped value
            // (logout, terminal refresh failure, expiry) both end
            // the socket.
            if rx.has_changed().is_err() || !*rx.borrow() {
                return false;
            }
        }
        if let Some(deadline) = self.deadline
            && tokio::time::Instant::now() >= deadline
        {
            return false;
        }
        true
    }

    /// Resolve when the lease fires: the family watch flips (or
    /// its sender drops) or the deadline passes. A dead lease
    /// resolves at once; a perpetual lease never resolves.
    pub(crate) async fn wait(&mut self) {
        if !self.is_live() {
            return;
        }
        match (&mut self.rx, self.deadline) {
            (Some(rx), Some(deadline)) => {
                tokio::select! {
                    _ = rx.changed() => {}
                    _ = tokio::time::sleep_until(deadline) => {}
                }
            }
            (Some(rx), None) => {
                let _ = rx.changed().await;
            }
            (None, Some(deadline)) => {
                tokio::time::sleep_until(deadline).await;
            }
            (None, None) => std::future::pending().await,
        }
    }
}

/// Grant expiry as a monotonic deadline: `u64::MAX` (family
/// liveness governs) arms no timer; anything else arms one at
/// the remaining wall-clock duration (already passed = due now).
fn deadline_for(expires_at: u64) -> Option<tokio::time::Instant> {
    if expires_at == u64::MAX {
        return None;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    Some(tokio::time::Instant::now() + Duration::from_secs(expires_at.saturating_sub(now)))
}
