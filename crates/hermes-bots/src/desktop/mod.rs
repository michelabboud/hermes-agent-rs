//! Desktop-shared pure modules, ported from Python `bots/desktop/`.
//!
//! Only the platform-independent decision logic lives here: placement
//! resolution, the control-lease transitions, the RFB byte filter, and
//! idle-stop arithmetic. Process supervision, Xvnc launching, sandbox
//! hosting, and package installation stay in their runtime owners
//! (Python `runtime.py` / `sandbox_host.py` / `install.py` have no pure
//! core to port and are out of scope for this crate).

pub mod idle;
pub mod lease;
pub mod placement;
pub mod rfb_filter;

pub use idle::{
    DEFAULT_IDLE_STOP_MINUTES, HUMAN_LEASE_ABANDONED_MIN_S, HUMAN_LEASE_ABANDONED_WINDOWS,
    abandoned_after_s, idle_due, idle_stop_seconds,
};
pub use lease::{
    AGENT, HUMAN, HumanHasControl, Lease, PublicLease, UNREADABLE_VIEWER, acquire,
    assert_agent_may_act, human_holds, parse_lease_content, public_view, release,
    viewer_may_send_input,
};
pub use placement::{
    Placement, PlacementInputs, PlacementSetting, PlacementWhere, parse_setting, resolve_placement,
};
pub use rfb_filter::{INPUT_TYPES, MAX_CUT_TEXT, RfbClientFilter, RfbError};
