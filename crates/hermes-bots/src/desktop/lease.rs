//! Who may drive a profile's bot-desktop screen: the agent, or one human.
//!
//! Pure core of Python `bots/desktop/lease.py`. Python keeps the lease in
//! `<home>/bot-desktop/lease.json` under an fcntl lock and re-reads the
//! file on every decision; this module ports the *decisions* — parsing
//! (fail-closed), the public view, and the acquire/release transitions
//! including the epoch rule — as pure functions over [`Lease`] values.
//! File locking and persistence stay with the caller that owns the
//! profile home; nothing here touches the filesystem.
//!
//! Semantics carried over verbatim:
//!
//! - Missing file = fresh profile, agent holds. (The caller maps ENOENT
//!   to [`Lease::default`] — see [`parse_lease_content`] for content.)
//! - Unparseable or wrong-shape content fails *closed*: a synthetic
//!   human lease (`viewer_id = "unreadable-lease"`) so the agent can
//!   never act on a screen a human may be using. The next successful
//!   write repairs it.
//! - `epoch` increments on every actual transition and never on a no-op
//!   (same-viewer re-acquire, releasing an already-agent lease, a stale
//!   viewer's release, an epoch-guarded release of a newer generation).
//!   Callers compare epochs across an admitted action to detect a
//!   takeover underneath it.
//! - The viewer id is a capability, so [`public_view`] replaces it with
//!   the first 12 hex chars of its SHA-256.

use sha2::{Digest, Sha256};

/// Holder id for the agent.
pub const AGENT: &str = "agent";
/// Holder id for a human viewer.
pub const HUMAN: &str = "human";
/// Synthetic viewer id of a fail-closed (unreadable/corrupt) lease.
pub const UNREADABLE_VIEWER: &str = "unreadable-lease";

/// One desktop control lease.
#[derive(Debug, Clone, PartialEq)]
pub struct Lease {
    /// [`AGENT`] or [`HUMAN`].
    pub holder: String,
    /// The human viewer's id (a capability), when a human holds.
    pub viewer_id: Option<String>,
    /// Seconds since the Unix epoch when this holder took control.
    pub since: f64,
    /// Human sentence shown on screen (e.g. the agent's ask).
    pub reason: String,
    /// Generation counter; bumps on every real transition.
    pub epoch: u64,
}

impl Default for Lease {
    /// Fresh-profile lease: the agent holds, epoch 0.
    fn default() -> Self {
        Self {
            holder: AGENT.to_owned(),
            viewer_id: None,
            since: 0.0,
            reason: String::new(),
            epoch: 0,
        }
    }
}

impl Lease {
    /// The fail-closed lease for unreadable/corrupt content.
    fn fail_closed(reason: &str) -> Self {
        Self {
            holder: HUMAN.to_owned(),
            viewer_id: Some(UNREADABLE_VIEWER.to_owned()),
            since: 0.0,
            reason: reason.to_owned(),
            epoch: 0,
        }
    }

    /// Whether a human currently holds control.
    pub fn human_holds(&self) -> bool {
        self.holder == HUMAN
    }

    /// Serialise to the on-disk JSON shape Python writes.
    pub fn to_json(&self) -> String {
        serde_json::json!({
            "holder": self.holder,
            "viewer_id": self.viewer_id,
            "since": self.since,
            "reason": self.reason,
            "epoch": self.epoch,
        })
        .to_string()
    }
}

/// Parse lease file content the way Python `_read` does, minus IO:
/// invalid JSON, a non-object, an unknown holder, or wrongly-typed fields
/// all fail closed as a human-held `"lease file corrupt"` lease. Unknown
/// keys are ignored, as Python's field filter does. (Python also accepts
/// a UTF-8 BOM via `utf-8-sig`; strip one here for parity.)
pub fn parse_lease_content(raw: &str) -> Lease {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let value: serde_json::Value = match serde_json::from_str(raw) {
        Ok(value) => value,
        Err(_) => return Lease::fail_closed("lease file corrupt"),
    };
    let Some(obj) = value.as_object() else {
        return Lease::fail_closed("lease file corrupt");
    };
    let Some(holder) = obj.get("holder").and_then(serde_json::Value::as_str) else {
        return Lease::fail_closed("lease file corrupt");
    };
    if holder != AGENT && holder != HUMAN {
        return Lease::fail_closed("lease file corrupt");
    }

    let viewer_id = match obj.get("viewer_id") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(_) => return Lease::fail_closed("lease file corrupt"),
    };
    let since = match obj.get("since") {
        None => 0.0,
        Some(v) => match v.as_f64() {
            Some(n) if n.is_finite() => n,
            _ => return Lease::fail_closed("lease file corrupt"),
        },
    };
    let reason = match obj.get("reason") {
        None => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(_) => return Lease::fail_closed("lease file corrupt"),
    };
    let epoch = match obj.get("epoch") {
        None => 0,
        Some(v) => match v.as_u64() {
            Some(n) => n,
            _ => return Lease::fail_closed("lease file corrupt"),
        },
    };

    Lease {
        holder: holder.to_owned(),
        viewer_id,
        since,
        reason,
        epoch,
    }
}

/// The lease as anything outside the gateway may see it: the viewer id
/// (a capability) is replaced by a short hash the holder can match
/// against its own id to know it is in control.
#[derive(Debug, Clone, PartialEq)]
pub struct PublicLease {
    /// [`AGENT`] or [`HUMAN`].
    pub holder: String,
    /// First 12 hex chars of SHA-256(viewer id), when a human holds.
    pub viewer_hash: Option<String>,
    /// Seconds since the Unix epoch when this holder took control.
    pub since: f64,
    /// Human sentence shown on screen.
    pub reason: String,
    /// Generation counter.
    pub epoch: u64,
}

/// Project a lease to its public view.
pub fn public_view(lease: &Lease) -> PublicLease {
    let viewer_hash = lease.viewer_id.as_ref().map(|id| {
        let digest = Sha256::digest(id.as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        hex[..12].to_owned()
    });
    PublicLease {
        holder: lease.holder.clone(),
        viewer_hash,
        since: lease.since,
        reason: lease.reason.clone(),
        epoch: lease.epoch,
    }
}

/// Human `viewer_id` takes control (last writer wins: a second viewer
/// evicts the first). Returns the new lease and whether anything
/// changed; a same-viewer re-acquire changes nothing — no epoch bump,
/// and `since`/`reason` stay put, matching Python.
///
/// On a real transition the reason becomes `reason` (empty when the
/// caller passes none), `since` becomes `now`, and `epoch` increments.
pub fn acquire(lease: &Lease, viewer_id: &str, reason: &str, now: f64) -> (Lease, bool) {
    if lease.holder == HUMAN && lease.viewer_id.as_deref() == Some(viewer_id) {
        return (lease.clone(), false);
    }
    (
        Lease {
            holder: HUMAN.to_owned(),
            viewer_id: Some(viewer_id.to_owned()),
            since: now,
            reason: reason.to_owned(),
            epoch: lease.epoch + 1,
        },
        true,
    )
}

/// Return control to the agent. Returns the resulting lease and whether
/// anything changed. Guards mirror Python `lease.release`:
///
/// - `epoch`: release only that exact generation; any transition since
///   (a takeover, a hand-back and re-take by the same viewer) keeps the
///   lease.
/// - `unless_human`: a bare release is a no-op while any human holds.
/// - `viewer_id`: only that holder may release; a stale viewer's release
///   is ignored, not an error — the returned lease shows the real holder.
/// - Releasing an already-agent lease is a no-op (no epoch bump), so a
///   double-clicked hand-back cannot void a legitimately admitted
///   in-flight agent action.
pub fn release(
    lease: &Lease,
    viewer_id: Option<&str>,
    unless_human: bool,
    epoch: Option<u64>,
    now: f64,
) -> (Lease, bool) {
    if let Some(expected) = epoch
        && lease.epoch != expected
    {
        return (lease.clone(), false);
    }
    if unless_human && lease.holder == HUMAN {
        return (lease.clone(), false);
    }
    if let Some(viewer) = viewer_id
        && lease.holder == HUMAN
        && lease.viewer_id.as_deref() != Some(viewer)
    {
        return (lease.clone(), false);
    }
    if lease.holder == AGENT {
        return (lease.clone(), false);
    }
    (
        Lease {
            holder: AGENT.to_owned(),
            viewer_id: None,
            since: now,
            reason: String::new(),
            epoch: lease.epoch + 1,
        },
        true,
    )
}

/// Human-holds check, as a free function over a lease value.
pub fn human_holds(lease: &Lease) -> bool {
    lease.human_holds()
}

/// Whether `viewer_id` currently holds the lease and may send input
/// (the RFB bridge rule).
pub fn viewer_may_send_input(lease: &Lease, viewer_id: &str) -> bool {
    lease.holder == HUMAN && lease.viewer_id.as_deref() == Some(viewer_id)
}

/// Raised by screen-driving tools while a human holds the lease.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "A human has taken over this desktop (they may be entering a credential). Screen actions \
     and captures are refused until they hand control back. Tell the user what you need in \
     your reply."
)]
pub struct HumanHasControl;

/// The lease as of now, or [`HumanHasControl`]. Callers keep the returned
/// `epoch` and compare it after an admitted action: a change means a
/// human took over mid-flight.
pub fn assert_agent_may_act(lease: &Lease) -> Result<&Lease, HumanHasControl> {
    if lease.holder == HUMAN {
        Err(HumanHasControl)
    } else {
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_lease_is_agent_held_epoch_zero() {
        let lease = Lease::default();
        assert_eq!(lease.holder, AGENT);
        assert_eq!(lease.epoch, 0);
        assert!(!lease.human_holds());
        assert!(assert_agent_may_act(&lease).is_ok());
    }

    #[test]
    fn corrupt_content_fails_closed() {
        for raw in [
            "not json",
            "",
            "[]",
            "\"agent\"",
            "{\"holder\":\"robot\"}",
            "{\"holder\":\"human\",\"epoch\":\"three\"}",
            "{\"holder\":\"agent\",\"viewer_id\":7}",
            "{\"holder\":\"agent\",\"since\":\"soon\"}",
        ] {
            let lease = parse_lease_content(raw);
            assert_eq!(lease.holder, HUMAN, "raw={raw:?}");
            assert_eq!(
                lease.viewer_id.as_deref(),
                Some(UNREADABLE_VIEWER),
                "raw={raw:?}"
            );
            assert_eq!(lease.reason, "lease file corrupt", "raw={raw:?}");
        }
    }

    #[test]
    fn valid_content_parses_and_unknown_keys_are_ignored() {
        let lease = parse_lease_content(
            "{\"holder\":\"human\",\"viewer_id\":\"v1\",\"since\":12.5,\
             \"reason\":\"please log in\",\"epoch\":3,\"future_field\":true}",
        );
        assert_eq!(lease.holder, HUMAN);
        assert_eq!(lease.viewer_id.as_deref(), Some("v1"));
        assert_eq!(lease.since, 12.5);
        assert_eq!(lease.reason, "please log in");
        assert_eq!(lease.epoch, 3);

        // BOM parity with Python's utf-8-sig read.
        let bom = parse_lease_content("\u{feff}{\"holder\":\"agent\"}");
        assert_eq!(bom.holder, AGENT);
    }

    #[test]
    fn json_round_trips() {
        let lease = Lease {
            holder: HUMAN.to_owned(),
            viewer_id: Some("viewer-9".to_owned()),
            since: 42.0,
            reason: "hi".to_owned(),
            epoch: 7,
        };
        assert_eq!(parse_lease_content(&lease.to_json()), lease);
    }

    #[test]
    fn acquire_takes_control_and_bumps_epoch_once() {
        let (lease, changed) = acquire(&Lease::default(), "v1", "please log in", 100.0);
        assert!(changed);
        assert_eq!(lease.holder, HUMAN);
        assert_eq!(lease.viewer_id.as_deref(), Some("v1"));
        assert_eq!(lease.since, 100.0);
        assert_eq!(lease.reason, "please log in");
        assert_eq!(lease.epoch, 1);

        // Same viewer again: no change, no bump, since/reason stay put.
        let (again, changed) = acquire(&lease, "v1", "different", 200.0);
        assert!(!changed);
        assert_eq!(again, lease);

        // A second viewer evicts the first (last writer wins).
        let (evicting, changed) = acquire(&lease, "v2", "", 300.0);
        assert!(changed);
        assert_eq!(evicting.viewer_id.as_deref(), Some("v2"));
        assert_eq!(evicting.epoch, 2);
        assert_eq!(evicting.reason, "");
    }

    #[test]
    fn release_hands_back_and_bumps_epoch() {
        let (held, _) = acquire(&Lease::default(), "v1", "r", 100.0);
        let (released, changed) = release(&held, Some("v1"), false, None, 150.0);
        assert!(changed);
        assert_eq!(released.holder, AGENT);
        assert_eq!(released.viewer_id, None);
        assert_eq!(released.reason, "");
        assert_eq!(released.epoch, held.epoch + 1);

        // Releasing again is a no-op: no second bump.
        let (again, changed) = release(&released, None, false, None, 160.0);
        assert!(!changed);
        assert_eq!(again, released);
    }

    #[test]
    fn release_guards_hold_the_lease() {
        let (held, _) = acquire(&Lease::default(), "v1", "r", 100.0);

        // Stale viewer cannot yank control from the current holder.
        let (after, changed) = release(&held, Some("v0"), false, None, 110.0);
        assert!(!changed);
        assert_eq!(after, held);

        // Bare release with unless_human is a no-op while a human holds.
        let (after, changed) = release(&held, None, true, None, 110.0);
        assert!(!changed);
        assert_eq!(after, held);

        // Epoch-guarded release of an older generation is ignored.
        let (after, changed) = release(&held, None, false, Some(held.epoch - 1), 110.0);
        assert!(!changed);
        assert_eq!(after, held);

        // Epoch-guarded release of the current generation works.
        let (_, changed) = release(&held, Some("v1"), false, Some(held.epoch), 110.0);
        assert!(changed);
    }

    #[test]
    fn public_view_hashes_viewer_capability() {
        let (held, _) = acquire(&Lease::default(), "v1", "r", 100.0);
        let public = public_view(&held);
        assert_eq!(public.holder, HUMAN);
        // sha256("v1") begins 31eb79b... — assert shape + determinism,
        // and that the raw id never appears.
        assert_eq!(public.viewer_hash.as_deref().map(str::len), Some(12));
        assert!(
            public
                .viewer_hash
                .as_ref()
                .expect("hash")
                .chars()
                .all(|c| c.is_ascii_hexdigit())
        );
        assert_eq!(public_view(&held), public);

        let agent_public = public_view(&Lease::default());
        assert_eq!(agent_public.viewer_hash, None);
    }

    #[test]
    fn agent_act_is_refused_while_human_holds() {
        let (held, _) = acquire(&Lease::default(), "v1", "r", 100.0);
        assert!(human_holds(&held));
        assert!(viewer_may_send_input(&held, "v1"));
        assert!(!viewer_may_send_input(&held, "v2"));
        let err = assert_agent_may_act(&held).expect_err("human holds");
        assert!(err.to_string().contains("taken over"), "{err}");
    }
}
