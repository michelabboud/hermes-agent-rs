//! Room classification and the DM-only admission rule.
//!
//! Python classifies a room by joined-member count first: `<= 2` members
//! is a DM regardless of `m.direct` account data or room name (clients
//! auto-name DMs like "Alice & Bot", so the name cannot be trusted). This
//! port's task rule is stricter than Python's defaults: group rooms are
//! rejected unless explicitly allowed by config (`allow_group_rooms`, or
//! the room id is in `allowed_rooms`). Unknown member counts fail closed
//! under the same rule.

use crate::config::MatrixConfig;

/// Admission decision for one room.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomAdmission {
    /// Room is a DM (<= 2 joined members): always admitted.
    Dm,
    /// Group room explicitly allowed by config.
    GroupAllowed,
    /// Group room not allowed by config: reject.
    GroupRejected,
}

impl RoomAdmission {
    /// Whether the room may be interacted with at all.
    pub fn is_admitted(self) -> bool {
        !matches!(self, RoomAdmission::GroupRejected)
    }
}

/// Classify `room_id` given its joined-member count (`None` = unknown).
pub fn classify_room(
    room_id: &str,
    joined_member_count: Option<usize>,
    config: &MatrixConfig,
) -> RoomAdmission {
    if let Some(count) = joined_member_count
        && count <= 2
    {
        return RoomAdmission::Dm;
    }
    if config.allow_group_rooms || config.allowed_rooms.contains(room_id) {
        RoomAdmission::GroupAllowed
    } else {
        RoomAdmission::GroupRejected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn dm_only_cfg() -> MatrixConfig {
        MatrixConfig::new("https://hs.example").unwrap()
    }

    #[test]
    fn dm_matrix_dm_only_default() {
        let cfg = dm_only_cfg();
        // <= 2 members (including degenerate 0/1) is a DM.
        for count in [0usize, 1, 2] {
            assert_eq!(
                classify_room("!r:hs.example", Some(count), &cfg),
                RoomAdmission::Dm,
                "count {count}"
            );
        }
        // > 2 rejected by default.
        for count in [3usize, 4, 100] {
            assert_eq!(
                classify_room("!r:hs.example", Some(count), &cfg),
                RoomAdmission::GroupRejected,
                "count {count}"
            );
        }
        // Unknown count fails closed.
        assert_eq!(
            classify_room("!r:hs.example", None, &cfg),
            RoomAdmission::GroupRejected
        );
    }

    #[test]
    fn dm_matrix_allow_group_rooms() {
        let mut cfg = dm_only_cfg();
        cfg.allow_group_rooms = true;
        assert_eq!(
            classify_room("!r:hs", Some(50), &cfg),
            RoomAdmission::GroupAllowed
        );
        assert_eq!(
            classify_room("!r:hs", None, &cfg),
            RoomAdmission::GroupAllowed
        );
        // DMs stay DMs even when groups are allowed.
        assert_eq!(classify_room("!r:hs", Some(2), &cfg), RoomAdmission::Dm);
    }

    #[test]
    fn dm_matrix_allowed_rooms_whitelist() {
        let mut cfg = dm_only_cfg();
        cfg.allowed_rooms = HashSet::from(["!ok:hs".to_owned()]);
        assert_eq!(
            classify_room("!ok:hs", Some(10), &cfg),
            RoomAdmission::GroupAllowed
        );
        assert_eq!(
            classify_room("!other:hs", Some(10), &cfg),
            RoomAdmission::GroupRejected
        );
        assert_eq!(
            classify_room("!ok:hs", None, &cfg),
            RoomAdmission::GroupAllowed
        );
        // Whitelist membership does not demote a DM to a group.
        assert_eq!(classify_room("!ok:hs", Some(2), &cfg), RoomAdmission::Dm);
    }

    #[test]
    fn admission_helper() {
        assert!(RoomAdmission::Dm.is_admitted());
        assert!(RoomAdmission::GroupAllowed.is_admitted());
        assert!(!RoomAdmission::GroupRejected.is_admitted());
    }
}
