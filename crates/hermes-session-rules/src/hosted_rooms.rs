//! Pure hosted-room rules ported from `session_rules/hosted_rooms.py`:
//! leaf validators, canonical JSON bounds, actor rules, room settings,
//! grant scope keys, authority history, and the work-record validator.
//! Persistence (the store transactions these rules ran inside) is not
//! ported here.

use serde_json::{Map, Value};

use crate::{Result, RulesError, canonical_json, py_str, sha256_hex, truthy};

pub const PROTOCOL_VERSION: u32 = 2;
pub const MAX_ROOM_ID_CHARS: usize = 128;
pub const MAX_EVENT_ID_CHARS: usize = 128;
pub const MAX_ROOM_NAME_CHARS: usize = 200;
pub const MAX_EVENT_KIND_CHARS: usize = 64;
pub const MAX_ACTOR_ID_CHARS: usize = 128;
pub const MAX_ACTOR_LABEL_CHARS: usize = 200;
pub const MAX_MEMBERS: usize = 128;
pub const MAX_MEMBERS_JSON_BYTES: usize = 128 * 1024;
pub const MAX_EVENT_JSON_BYTES: usize = 256 * 1024;
pub const MAX_LOG_LIMIT: usize = 500;
pub const MAX_LOG_PAGE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_ROOM_LIST_LIMIT: usize = 500;
pub const MAX_ACTIVE_ROOMS: usize = 256;
pub const MAX_DISBANDED_ROOM_TOMBSTONES: usize = 512;
pub const DISBANDED_ROOM_RETENTION_SECONDS: i64 = 90 * 24 * 60 * 60;
pub const MAX_EVENTS_PER_ROOM: usize = 50_000;
pub const MAX_ROOM_EVENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_GATEWAY_EVENT_BYTES: usize = 16 * 1024 * 1024;
pub const CONTROL_EVENT_COUNT_RESERVE: usize = 64;
pub const CONTROL_EVENT_BYTE_RESERVE: usize = 1024 * 1024;

pub const MAX_PURPOSE_CHARS: usize = 500;
pub const MAX_NOTES_BYTES: usize = 4 * 1024;
pub const ROUTING_MODES: [&str; 3] = ["everyone", "lead", "auto"];
pub const CONTEXT_EVENT_KIND: &str = "room.context_set";
pub const MAX_AUTHORITY_SPANS: usize = 1024;

pub const CONTROL_EVENT_KINDS: [&str; 4] = [
    "authority.claimed",
    "authority.lost",
    "room.disbanded",
    "room.stop_requested",
];

/// Event kinds each actor kind may append (`_EVENT_KINDS_BY_ACTOR`).
pub fn event_kinds_for_actor(actor_kind: &str) -> Option<&'static [&'static str]> {
    match actor_kind {
        "user" => Some(&["message.user"]),
        "member" => Some(&["message.member"]),
        "gateway" => Some(&[
            "member.unavailable",
            "room.activity",
            "room.assignment",
            "room.continued",
            "room.routed",
            "room.stop_requested",
            "turn.deferred",
            "turn.reassigned",
            "turn.cancelled",
            "turn.failed",
            "turn.settled",
            "turn.started",
            "turn.tools",
        ]),
        "system" => Some(&[
            "authority.claimed",
            "authority.lost",
            "room.context_set",
            "room.created",
            "room.disbanded",
            "room.members_changed",
            "room.renamed",
        ]),
        _ => None,
    }
}

/// Identifier shapes: the default `^[A-Za-z0-9][A-Za-z0-9._:-]*$`, the
/// event-kind `^[a-z][a-z0-9_.-]*$`, or none (length only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentifierPattern {
    Default,
    EventKind,
    None,
}

fn matches_pattern(value: &str, pattern: IdentifierPattern) -> bool {
    match pattern {
        IdentifierPattern::None => true,
        IdentifierPattern::Default => {
            let mut chars = value.chars();
            match chars.next() {
                Some(c) if c.is_ascii_alphanumeric() => {}
                _ => return false,
            }
            chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-'))
        }
        IdentifierPattern::EventKind => {
            let mut chars = value.chars();
            match chars.next() {
                Some(c) if c.is_ascii_lowercase() => {}
                _ => return false,
            }
            chars.all(|c| {
                c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-')
            })
        }
    }
}

/// Python `identifier()`: strip, require non-empty, bounded length in
/// characters, and the pattern shape.
pub fn identifier(
    value: &str,
    label: &str,
    max_chars: usize,
    pattern: IdentifierPattern,
) -> Result<String> {
    let value = value.trim();
    if value.is_empty() || value.chars().count() > max_chars || !matches_pattern(value, pattern) {
        return Err(RulesError::invalid(format!("invalid {label}")));
    }
    Ok(value.to_owned())
}

/// Python `bounded_int()`: rejects bools, non-integers and out-of-range
/// values with exactly `message`.
pub fn bounded_int(value: &Value, low: i64, high: Option<i64>, message: &str) -> Result<i64> {
    let fail = || RulesError::invalid(message.to_owned());
    let Some(n) = value.as_i64() else {
        // u64 values beyond i64::MAX also land here via as_i64 == None.
        return Err(fail());
    };
    if value.is_boolean() || n < low || high.is_some_and(|h| n > h) {
        return Err(fail());
    }
    Ok(n)
}

/// Python `exact_fields()`: require exactly `required` (+ `optional`)
/// keys; messages name the offenders sorted.
pub fn exact_fields<'a>(
    value: &'a Value,
    label: &str,
    required: &[&str],
    optional: &[&str],
) -> Result<&'a Map<String, Value>> {
    let map = value
        .as_object()
        .ok_or_else(|| RulesError::invalid(format!("{label} must be an object")))?;
    let mut missing: Vec<&str> = required
        .iter()
        .filter(|k| !map.contains_key(**k))
        .copied()
        .collect();
    let mut unknown: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|k| !required.contains(k) && !optional.contains(k))
        .collect();
    missing.sort_unstable();
    unknown.sort_unstable();
    if !missing.is_empty() {
        return Err(RulesError::invalid(format!(
            "{label} is missing fields: {}",
            missing.join(", ")
        )));
    }
    if !unknown.is_empty() {
        return Err(RulesError::invalid(format!(
            "{label} has unknown fields: {}",
            unknown.join(", ")
        )));
    }
    Ok(map)
}

/// Python `text()`: non-blank string bounded by UTF-8 bytes.
pub fn text(value: &str, label: &str, max_bytes: usize, strip: bool) -> Result<String> {
    if value.trim().is_empty() {
        return Err(RulesError::invalid(format!("{label} must not be empty")));
    }
    let value = if strip { value.trim() } else { value };
    if value.len() > max_bytes {
        return Err(RulesError::TooLarge {
            label: label.to_owned(),
        });
    }
    Ok(value.to_owned())
}

/// Python `canonical_json()`: sorted compact JSON bounded by UTF-8
/// bytes; non-finite floats are unserializable.
pub fn canonical_json_bounded(value: &Value, label: &str, max_bytes: usize) -> Result<String> {
    let encoded = canonical_json(value).map_err(|e| match e {
        RulesError::NonFinite => RulesError::NotSerializable {
            label: label.to_owned(),
        },
        other => other,
    })?;
    if encoded.len() > max_bytes {
        return Err(RulesError::TooLarge {
            label: label.to_owned(),
        });
    }
    Ok(encoded)
}

/// Python `utf8_len(*parts)`.
pub fn utf8_len(parts: &[&str]) -> usize {
    parts.iter().map(|p| p.len()).sum()
}

// --- Room / event / actor identifiers ---------------------------------

pub fn room_id(value: &str) -> Result<String> {
    identifier(
        value,
        "room_id",
        MAX_ROOM_ID_CHARS,
        IdentifierPattern::Default,
    )
}

pub fn event_id(value: &str) -> Result<String> {
    identifier(
        value,
        "event_id",
        MAX_EVENT_ID_CHARS,
        IdentifierPattern::Default,
    )
}

pub fn actor_id(value: &str, label: &str) -> Result<String> {
    identifier(value, label, MAX_ACTOR_ID_CHARS, IdentifierPattern::Default)
}

pub fn room_name(value: &str) -> Result<String> {
    let v = value.trim();
    if v.is_empty() || v.chars().count() > MAX_ROOM_NAME_CHARS {
        return Err(RulesError::invalid("invalid room name"));
    }
    Ok(v.to_owned())
}

pub fn event_kind(value: &str) -> Result<String> {
    let v = value.trim();
    if v.is_empty()
        || v.chars().count() > MAX_EVENT_KIND_CHARS
        || !matches_pattern(v, IdentifierPattern::EventKind)
    {
        return Err(RulesError::invalid("invalid event kind"));
    }
    Ok(v.to_owned())
}

pub fn require_positive_int(value: &Value, label: &str) -> Result<i64> {
    bounded_int(
        value,
        1,
        None,
        &format!("{label} must be a positive integer"),
    )
}

pub fn bounded_limit(value: &Value, maximum: i64) -> Result<i64> {
    bounded_int(
        value,
        1,
        Some(maximum),
        &format!("limit must be between 1 and {maximum}"),
    )
}

pub fn non_negative(value: &Value, label: &str) -> Result<i64> {
    bounded_int(
        value,
        0,
        None,
        &format!("{label} must be a non-negative integer"),
    )
}

/// Python `user_event_id()`: `user:` + SHA-256 hex of the client key.
pub fn user_event_id(client_event_id: &str) -> Result<String> {
    let key = event_id(client_event_id)?;
    Ok(format!("user:{}", sha256_hex(key.as_bytes())))
}

/// A validated room actor (`_validate_actor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Actor {
    pub kind: String,
    pub id: String,
    pub display_name: Option<String>,
    pub profile: Option<String>,
    pub connection_id: Option<String>,
}

const ACTOR_FIELDS: [&str; 5] = ["kind", "id", "display_name", "profile", "connection_id"];
const ACTOR_OPTIONAL: [(&str, usize); 3] = [
    ("display_name", MAX_ACTOR_LABEL_CHARS),
    ("profile", MAX_ACTOR_ID_CHARS),
    ("connection_id", MAX_ACTOR_ID_CHARS),
];

pub fn validate_actor(value: &Value, kind: &str) -> Result<Actor> {
    let map = value
        .as_object()
        .ok_or_else(|| RulesError::invalid("actor must be an object"))?;
    let mut unknown: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|k| !ACTOR_FIELDS.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(RulesError::invalid(format!(
            "unknown actor fields: {}",
            unknown.join(", ")
        )));
    }
    let actor_kind = map.get("kind").and_then(Value::as_str).unwrap_or("");
    let Some(kinds) = event_kinds_for_actor(actor_kind) else {
        return Err(RulesError::invalid("invalid actor.kind"));
    };
    if !kinds.contains(&kind) {
        return Err(RulesError::invalid(format!(
            "actor kind '{actor_kind}' cannot append '{kind}'"
        )));
    }
    let id_raw = map.get("id").and_then(Value::as_str).unwrap_or("");
    let id = actor_id(id_raw, "actor.id")?;
    let mut actor = Actor {
        kind: actor_kind.to_owned(),
        id,
        display_name: None,
        profile: None,
        connection_id: None,
    };
    for (field, max_chars) in ACTOR_OPTIONAL {
        let Some(raw) = map.get(field) else { continue };
        if raw.is_null() {
            continue;
        }
        let Some(s) = raw.as_str() else {
            return Err(RulesError::invalid(format!(
                "actor.{field} must be a string"
            )));
        };
        let trimmed = s.trim();
        if trimmed.chars().count() > max_chars {
            return Err(RulesError::invalid(format!("actor.{field} is too long")));
        }
        if !trimmed.is_empty() {
            match field {
                "display_name" => actor.display_name = Some(trimmed.to_owned()),
                "profile" => actor.profile = Some(trimmed.to_owned()),
                _ => actor.connection_id = Some(trimmed.to_owned()),
            }
        }
    }
    Ok(actor)
}

impl Actor {
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("kind".into(), Value::String(self.kind.clone()));
        map.insert("id".into(), Value::String(self.id.clone()));
        if let Some(v) = &self.display_name {
            map.insert("display_name".into(), Value::String(v.clone()));
        }
        if let Some(v) = &self.profile {
            map.insert("profile".into(), Value::String(v.clone()));
        }
        if let Some(v) = &self.connection_id {
            map.insert("connection_id".into(), Value::String(v.clone()));
        }
        Value::Object(map)
    }

    /// Canonical actor JSON, bounded at 4 KiB like Python's `_actor_json`.
    pub fn to_json(&self) -> Result<String> {
        canonical_json_bounded(&self.to_value(), "actor", 4 * 1024)
    }
}

pub fn system_actor_json(actor_id: &str) -> Result<String> {
    Actor {
        kind: "system".into(),
        id: actor_id.to_owned(),
        display_name: None,
        profile: None,
        connection_id: None,
    }
    .to_json()
}

/// Python `room_tool_name()`.
pub fn room_tool_name(name: &str) -> String {
    if !name.starts_with("mcp__") {
        return name.to_owned();
    }
    let rest = &name["mcp__".len()..];
    if name.chars().count() == 64 && has_hash_suffix(name) {
        return "mcp__tool".to_owned();
    }
    match rest.rsplit_once("__") {
        Some((_, tool)) => format!("mcp__{tool}"),
        None => format!("mcp__{rest}"),
    }
}

fn has_hash_suffix(name: &str) -> bool {
    // Python: re.search(r"_[0-9a-f]{8}$", name)
    let suffix: String = name
        .chars()
        .rev()
        .take(9)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let mut chars = suffix.chars();
    chars.next() == Some('_') && chars.all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
}

// --- Room settings record ----------------------------------------------

/// One room settings record (`validate_context`): purpose, shared
/// notes, routing and lead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoomContext {
    pub purpose: String,
    pub notes: String,
    pub routing: String,
    pub lead_member_id: String,
}

impl Default for RoomContext {
    fn default() -> Self {
        Self {
            purpose: String::new(),
            notes: String::new(),
            routing: "everyone".to_owned(),
            lead_member_id: String::new(),
        }
    }
}

pub fn validate_context(
    purpose: &str,
    notes: &str,
    routing: &str,
    lead_member_id: &str,
) -> Result<RoomContext> {
    let purpose = purpose.split_whitespace().collect::<Vec<_>>().join(" ");
    let notes = notes.trim().to_owned();
    if purpose.chars().count() > MAX_PURPOSE_CHARS {
        return Err(RulesError::invalid(format!(
            "purpose must be at most {MAX_PURPOSE_CHARS} characters"
        )));
    }
    if notes.len() > MAX_NOTES_BYTES {
        return Err(RulesError::invalid(format!(
            "notes must be at most {MAX_NOTES_BYTES} bytes"
        )));
    }
    if !ROUTING_MODES.contains(&routing) {
        return Err(RulesError::invalid(
            "routing must be 'everyone', 'lead' or 'auto'",
        ));
    }
    if routing == "lead" && lead_member_id.trim().is_empty() {
        return Err(RulesError::invalid("lead routing needs a lead_member_id"));
    }
    Ok(RoomContext {
        purpose,
        notes,
        routing: routing.to_owned(),
        lead_member_id: if routing == "lead" {
            lead_member_id.trim().to_owned()
        } else {
            String::new()
        },
    })
}

impl RoomContext {
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("purpose".into(), Value::String(self.purpose.clone()));
        map.insert("notes".into(), Value::String(self.notes.clone()));
        map.insert("routing".into(), Value::String(self.routing.clone()));
        map.insert(
            "lead_member_id".into(),
            Value::String(self.lead_member_id.clone()),
        );
        Value::Object(map)
    }

    /// `context_from_payload()`: a stored settings payload, or the empty
    /// record for `None` (a room with no settings event). Falsy stored
    /// values fall back to the defaults, like Python's `or`.
    pub fn from_payload(payload: Option<&Value>) -> Self {
        let Some(map) = payload.and_then(Value::as_object) else {
            return Self::default();
        };
        let field = |key: &str, default: &str| match map.get(key) {
            Some(v) if truthy(v) => py_str(v),
            _ => default.to_owned(),
        };
        Self {
            purpose: field("purpose", ""),
            notes: field("notes", ""),
            routing: field("routing", "everyone"),
            lead_member_id: field("lead_member_id", ""),
        }
    }

    /// `retry_fields()`: this context in the schema of `original` — a
    /// field still at its default is left out when `original` lacks it.
    pub fn retry_fields(&self, original: &Map<String, Value>) -> Map<String, Value> {
        let empty = Self::default();
        let mut out = Map::new();
        for (key, value) in self.to_value().as_object().unwrap() {
            let default = empty.to_value();
            let default = default.as_object().unwrap().get(key).unwrap();
            if original.contains_key(key) || value != default {
                out.insert(key.clone(), value.clone());
            }
        }
        out
    }
}

/// Python `room_grant_scope_key()`: SHA-256 over the compact JSON of the
/// seven scope claims; incomplete scopes are refused.
pub fn room_grant_scope_key(claims: &Map<String, Value>) -> Result<String> {
    const KEYS: [&str; 7] = [
        "room_id",
        "home_install_id",
        "authority_gateway_id",
        "authority_epoch",
        "member_id",
        "target_install_id",
        "target_profile",
    ];
    let mut fields = Map::new();
    for key in KEYS {
        let value = match claims.get(key) {
            Some(v) if truthy(v) => py_str(v),
            _ => String::new(),
        };
        fields.insert(key.to_owned(), Value::String(value));
    }
    if fields.values().any(|v| v.as_str() == Some("")) {
        return Err(RulesError::invalid("room grant scope is incomplete"));
    }
    let encoded = canonical_json(&Value::Object(fields))?;
    Ok(sha256_hex(encoded.as_bytes()))
}

// --- Authority history ---------------------------------------------------

/// One epoch span of a room's authority (`AuthoritySpan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthoritySpan {
    pub gateway_id: String,
    pub epoch: i64,
    pub from_seq: i64,
}

impl AuthoritySpan {
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("gateway_id".into(), Value::String(self.gateway_id.clone()));
        map.insert("epoch".into(), serde_json::json!(self.epoch));
        map.insert("from_seq".into(), serde_json::json!(self.from_seq));
        Value::Object(map)
    }
}

fn history_int(value: Option<&Value>) -> Option<i64> {
    // Python `type(v) is int` also rejects bools.
    match value {
        Some(Value::Number(n)) if !n.is_f64() => n.as_i64(),
        _ => None,
    }
}

/// Python `validate_history()`: contextual epochs; possession of this
/// data grants no control rights.
pub fn validate_history(
    value: Option<&Value>,
    gateway_id: &str,
    epoch: i64,
) -> Result<Vec<AuthoritySpan>> {
    let Some(raw) = value else {
        return Ok(vec![AuthoritySpan {
            gateway_id: gateway_id.to_owned(),
            epoch,
            from_seq: 0,
        }]);
    };
    let Some(items) = raw.as_array() else {
        return Err(RulesError::invalid(
            "authority history exceeds its bound or is absent",
        ));
    };
    if items.is_empty() || items.len() > MAX_AUTHORITY_SPANS {
        return Err(RulesError::invalid(
            "authority history exceeds its bound or is absent",
        ));
    }
    let mut spans: Vec<AuthoritySpan> = Vec::new();
    for item in items {
        let Some(map) = item.as_object() else {
            return Err(RulesError::invalid("authority history fields are invalid"));
        };
        if map.len() != 3
            || !map.contains_key("gateway_id")
            || !map.contains_key("epoch")
            || !map.contains_key("from_seq")
        {
            return Err(RulesError::invalid("authority history fields are invalid"));
        }
        let raw_gateway = map.get("gateway_id").and_then(Value::as_str).unwrap_or("");
        let gateway = identifier(
            raw_gateway,
            "authority gateway",
            MAX_ACTOR_ID_CHARS,
            IdentifierPattern::Default,
        )
        .map_err(|_| RulesError::invalid("authority gateway must be canonical"))?;
        if gateway != raw_gateway {
            return Err(RulesError::invalid("authority gateway must be canonical"));
        }
        let (Some(generation), Some(start)) = (
            history_int(map.get("epoch")),
            history_int(map.get("from_seq")),
        ) else {
            return Err(RulesError::invalid(
                "authority history coordinates are invalid",
            ));
        };
        // Python bounds are `< 2**63`; every i64 already satisfies that.
        if generation < 1 || start < 0 {
            return Err(RulesError::invalid(
                "authority history coordinates are invalid",
            ));
        }
        match spans.last() {
            None => {
                if generation != 1 || start != 0 {
                    return Err(RulesError::invalid(
                        "authority history has no verified starting point",
                    ));
                }
            }
            Some(prev) => {
                if generation != prev.epoch + 1 || start <= prev.from_seq {
                    return Err(RulesError::invalid(
                        "authority history has a gap or unordered boundary",
                    ));
                }
            }
        }
        spans.push(AuthoritySpan {
            gateway_id: gateway,
            epoch: generation,
            from_seq: start,
        });
    }
    let last = spans.last().expect("non-empty checked");
    if last.gateway_id != gateway_id || last.epoch != epoch {
        return Err(RulesError::invalid(
            "authority history does not reach the current owner",
        ));
    }
    Ok(spans)
}

/// Python `at_sequence()`.
pub fn at_sequence(history: &[AuthoritySpan], seq: i64) -> Result<AuthoritySpan> {
    for span in history.iter().rev() {
        if seq >= span.from_seq {
            return Ok(span.clone());
        }
    }
    Err(RulesError::invalid(
        "event precedes the known authority history",
    ))
}

// --- Member roster edits -------------------------------------------------

fn member_str(member: &Value, key: &str) -> String {
    member
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

fn casefold(s: &str) -> String {
    s.to_lowercase()
}

fn target_kind(member: &Value) -> String {
    member
        .get("target")
        .and_then(|t| t.get("kind"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// Python `_kept_seat_gains_local_target()`: an older seat stored
/// without a target may only gain its own local target.
fn kept_seat_gains_local_target(old: &Value, member: &Value) -> bool {
    let old_target = old.get("target");
    let target_absent = matches!(old_target, None | Some(Value::Null))
        || old_target.is_some_and(|t| t.as_object().is_some_and(|o| o.is_empty()));
    if !target_absent {
        return false;
    }
    let Some(profile) = old.get("profile") else {
        return false;
    };
    let mut expected = old.as_object().cloned().unwrap_or_default();
    let mut target = Map::new();
    target.insert("kind".into(), Value::String("local".into()));
    target.insert("profile".into(), profile.clone());
    expected.insert("target".into(), Value::Object(target));
    Value::Object(expected) == *member
}

/// Python `check_member_edit()`: refuse a roster edit that changes a
/// kept seat, adds or drops a peer seat, gives a former member's handle
/// or id to a different Bot, or removes the lead. `former_rosters` is
/// each earlier `room.members_changed` event's `previous_members`.
/// `routing` / `lead_member_id` come from the room context.
pub fn check_member_edit(
    members: &[Value],
    previous: &[Value],
    former_rosters: &[Vec<Value>],
    routing: &str,
    lead_member_id: &str,
) -> Result<()> {
    let mut proposed: std::collections::HashMap<String, &Value> = std::collections::HashMap::new();
    for m in members {
        proposed.insert(casefold(&member_str(m, "member_id")), m);
    }
    let mut retained: std::collections::HashMap<String, &Value> = std::collections::HashMap::new();
    for m in previous {
        retained.insert(casefold(&member_str(m, "member_id")), m);
    }
    for (member_id, member) in &proposed {
        let old = retained.get(member_id).copied();
        if old == Some(*member) {
            continue;
        }
        if target_kind(member) == "peer" && old.is_none_or(|o| target_kind(o) != "peer") {
            return Err(RulesError::invalid(
                "Adding a Bot from another gateway is only available when creating a room.",
            ));
        }
        if let Some(old) = old
            && !kept_seat_gains_local_target(old, member)
        {
            return Err(RulesError::invalid(
                "Existing member identities must be kept unchanged.",
            ));
        }
    }
    for (member_id, member) in &retained {
        if target_kind(member) == "peer" && !proposed.contains_key(member_id) {
            return Err(RulesError::invalid(
                "A Bot from another gateway cannot be removed from this room yet.",
            ));
        }
    }
    let added: std::collections::HashMap<&String, &&Value> = proposed
        .iter()
        .filter(|(k, _)| !retained.contains_key(*k))
        .collect();
    if !added.is_empty() {
        let added_handles: std::collections::HashMap<String, String> = added
            .values()
            .map(|m| {
                (
                    casefold(&member_str(m, "handle")),
                    member_str(m, "member_id"),
                )
            })
            .collect();
        let former: Vec<&Value> = previous
            .iter()
            .chain(former_rosters.iter().flat_map(|r| r.iter()))
            .collect();
        for old in former {
            let owner = added_handles.get(&casefold(&member_str(old, "handle")));
            if let Some(owner) = owner
                && *owner != member_str(old, "member_id")
            {
                return Err(RulesError::invalid(
                    "A former member's handle cannot be reused for a different Bot.",
                ));
            }
            if let Some(member) = added.get(&casefold(&member_str(old, "member_id"))) {
                let old_target = old.get("target");
                let target_differs =
                    old_target.is_some_and(truthy) && old_target != member.get("target");
                if member_str(old, "member_id") != member_str(member, "member_id")
                    || member_str(old, "profile") != member_str(member, "profile")
                    || target_differs
                    || member_str(old, "handle") != member_str(member, "handle")
                {
                    return Err(RulesError::invalid(
                        "A former member's identity cannot be reused for a different Bot.",
                    ));
                }
            }
        }
    }
    if routing == "lead"
        && !members
            .iter()
            .any(|m| member_str(m, "member_id") == lead_member_id)
    {
        return Err(RulesError::invalid(
            "Change the room's lead before removing it.",
        ));
    }
    Ok(())
}

// --- Work records ---------------------------------------------------------

pub const WORK_RECORD_MAX_TASKS: usize = 128;
pub const WORK_RECORD_MAX_RECEIPTS: usize = 256;
pub const WORK_RECORD_MAX_BYTES: usize = 128 * 1024;
pub const WORK_RECORD_LIMITATIONS: [&str; 5] = [
    "process_local_approvals_not_captured",
    "field_journals_not_captured",
    "external_effects_not_captured",
    "absent_record_is_not_non_admission",
    "not_execution_checkpoint",
];

const WORK_RECORD_FIELDS: [&str; 14] = [
    "version",
    "room_id",
    "home_install_id",
    "authority",
    "roster_sha256",
    "history",
    "revision",
    "digest",
    "availability",
    "reason",
    "tasks",
    "receipts",
    "stop",
    "limitations",
];
const WORK_RECORD_TASK_FIELDS: [&str; 12] = [
    "task_id",
    "thread_id",
    "turn_id",
    "source_event_seq",
    "payload_sha256",
    "member_id",
    "profile",
    "execution_generation",
    "cancel_generation",
    "phase",
    "settlement_id",
    "cancel_id",
];
const WORK_RECORD_RECEIPT_FIELDS: [&str; 11] = [
    "room_id",
    "home_install_id",
    "authority_gateway_id",
    "authority_epoch",
    "member_id",
    "target_install_id",
    "target_profile",
    "task_id",
    "execution_generation",
    "run_id",
    "session_id",
];
const WORK_RECORD_PHASES: [&str; 8] = [
    "queued",
    "running",
    "indeterminate",
    "stopping",
    "deferred",
    "settled",
    "failed",
    "cancelled",
];

/// Python `encode()`: canonical JSON (sorted keys, compact,
/// `allow_nan=False`).
pub fn work_record_encode(value: &Value) -> Result<String> {
    canonical_json(value)
}

/// Python `digest()`: SHA-256 hex of the canonical encoding.
pub fn work_record_digest_of(value: &Value) -> Result<String> {
    Ok(sha256_hex(work_record_encode(value)?.as_bytes()))
}

fn wr_fields<'a>(value: &'a Value, fields: &[&str]) -> Result<&'a Map<String, Value>> {
    let map = value
        .as_object()
        .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?;
    let exact = map.len() == fields.len() && fields.iter().all(|f| map.contains_key(*f));
    if !exact {
        return Err(RulesError::invalid("work record fields are invalid"));
    }
    Ok(map)
}

fn wr_int(value: Option<&Value>, minimum: i64) -> Result<i64> {
    // Python: `type(value) is int` (bools excluded) and `< 2**63`.
    match value {
        Some(Value::Number(n)) if !n.is_f64() => match n.as_i64() {
            Some(i) if i >= minimum => Ok(i),
            _ => Err(RulesError::invalid("work record integer is invalid")),
        },
        _ => Err(RulesError::invalid("work record integer is invalid")),
    }
}

fn wr_id(value: Option<&Value>) -> Result<String> {
    let Some(Value::String(s)) = value else {
        return Err(RulesError::invalid("record identity must be a string"));
    };
    match identifier(s, "record identity", 256, IdentifierPattern::Default) {
        Ok(v) if v == *s => Ok(v),
        Ok(_) => Err(RulesError::invalid("work record identity is not canonical")),
        Err(e) => Err(e),
    }
}

fn wr_sha(value: Option<&Value>) -> Result<String> {
    match value.and_then(Value::as_str) {
        Some(s) if crate::automation::is_sha256_hex(s) => Ok(s.to_owned()),
        _ => Err(RulesError::invalid("work record digest is invalid")),
    }
}

fn wr_str<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    map.get(key).and_then(Value::as_str)
}

/// Python `validate()` for work records. Returns `()` (Python returns
/// the record itself after validation).
pub fn validate_work_record(record: &Value) -> Result<()> {
    let version_raw = record.get("version");
    let v2 = matches!(version_raw, Some(Value::Number(n)) if !n.is_f64() && n.as_i64() == Some(2));
    let mut fields: Vec<&str> = WORK_RECORD_FIELDS.to_vec();
    if v2 {
        fields.push("lineage_sha256");
        fields.push("incompleteness");
    }
    let map = wr_fields(record, &fields)?;
    let version = wr_int(map.get("version"), 0)?;
    if version != 1 && version != 2 {
        return Err(RulesError::invalid("work record version is unsupported"));
    }
    let room_id = wr_id(map.get("room_id"))?;
    let home_install_id = wr_id(map.get("home_install_id"))?;
    let authority = wr_fields(
        map.get("authority")
            .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?,
        &["gateway_id", "epoch"],
    )?;
    let auth_epoch = wr_int(authority.get("epoch"), 1)?;
    if wr_id(authority.get("gateway_id"))? != home_install_id || (!v2 && auth_epoch != 1) {
        return Err(RulesError::invalid("work record authority is unsupported"));
    }
    if v2 {
        wr_sha(map.get("lineage_sha256"))?;
        if map.get("incompleteness") != Some(&serde_json::json!(["prior_authority_work_unknown"])) {
            return Err(RulesError::invalid(
                "work record incompleteness is required",
            ));
        }
    }
    wr_sha(map.get("roster_sha256"))?;
    wr_int(map.get("revision"), 1)?;
    let history = wr_fields(
        map.get("history")
            .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?,
        &["seq", "event_sha256"],
    )?;
    let history_seq = wr_int(history.get("seq"), 0)?;
    wr_sha(history.get("event_sha256"))?;
    if map.get("limitations")
        != Some(&Value::Array(
            WORK_RECORD_LIMITATIONS
                .iter()
                .map(|s| Value::String((*s).into()))
                .collect(),
        ))
    {
        return Err(RulesError::invalid("work record limitations are required"));
    }
    validate_work_availability(map)?;
    validate_work_tasks(map, history_seq)?;
    validate_work_receipts(map, &room_id, &home_install_id, auth_epoch, v2)?;
    validate_work_stop(map, history_seq)?;
    let digest = wr_sha(map.get("digest"))?;
    let mut filtered = map.clone();
    filtered.remove("revision");
    filtered.remove("digest");
    if digest != work_record_digest_of(&Value::Object(filtered))? {
        return Err(RulesError::invalid("work record content digest conflicts"));
    }
    if work_record_encode(record)?.len() > WORK_RECORD_MAX_BYTES {
        return Err(RulesError::invalid("work record exceeds its byte bound"));
    }
    Ok(())
}

fn validate_work_availability(map: &Map<String, Value>) -> Result<()> {
    let availability = wr_str(map, "availability").unwrap_or("");
    let reason = map.get("reason");
    let reason_ok = match reason {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => matches!(
            s.as_str(),
            "task_store_missing" | "unsupported_task" | "bounds_exceeded"
        ),
        _ => false,
    };
    if !matches!(availability, "available" | "unavailable") || !reason_ok {
        return Err(RulesError::invalid("work record availability is invalid"));
    }
    let available = availability == "available";
    let reason_none = matches!(reason, None | Some(Value::Null));
    if available != reason_none {
        return Err(RulesError::invalid("work record availability conflicts"));
    }
    let tasks = map.get("tasks").and_then(Value::as_array);
    let receipts = map.get("receipts").and_then(Value::as_array);
    match (tasks, receipts) {
        (Some(t), Some(r))
            if t.len() <= WORK_RECORD_MAX_TASKS && r.len() <= WORK_RECORD_MAX_RECEIPTS => {}
        _ => return Err(RulesError::invalid("work record list exceeds its bound")),
    }
    if !available
        && !(tasks.is_some_and(|t| t.is_empty()) && receipts.is_some_and(|r| r.is_empty()))
    {
        return Err(RulesError::invalid(
            "unavailable work record must not appear complete",
        ));
    }
    Ok(())
}

fn validate_work_tasks(map: &Map<String, Value>, history_seq: i64) -> Result<()> {
    let Some(tasks) = map.get("tasks").and_then(Value::as_array) else {
        return Err(RulesError::invalid("work record list exceeds its bound"));
    };
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for task in tasks {
        let t = wr_fields(task, &WORK_RECORD_TASK_FIELDS)?;
        for name in ["task_id", "thread_id", "turn_id", "member_id", "profile"] {
            wr_id(t.get(name))?;
        }
        for name in ["settlement_id", "cancel_id"] {
            if !matches!(t.get(name), Some(Value::Null)) {
                wr_id(t.get(name))?;
            }
        }
        wr_int(t.get("execution_generation"), 0)?;
        wr_int(t.get("cancel_generation"), 0)?;
        let seq = wr_int(t.get("source_event_seq"), 1)?;
        wr_sha(t.get("payload_sha256"))?;
        let phase = wr_str(t, "phase").unwrap_or("");
        let task_id = wr_str(t, "task_id").unwrap_or("").to_owned();
        if seq > history_seq || !WORK_RECORD_PHASES.contains(&phase) || !seen.insert(task_id) {
            return Err(RulesError::invalid("work record task conflicts"));
        }
    }
    Ok(())
}

fn validate_work_receipts(
    map: &Map<String, Value>,
    room_id: &str,
    home_install_id: &str,
    _auth_epoch: i64,
    v2: bool,
) -> Result<()> {
    let Some(receipts) = map.get("receipts").and_then(Value::as_array) else {
        return Err(RulesError::invalid("work record list exceeds its bound"));
    };
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for receipt in receipts {
        let r = wr_fields(receipt, &WORK_RECORD_RECEIPT_FIELDS)?;
        for name in WORK_RECORD_RECEIPT_FIELDS {
            if name != "authority_epoch" && name != "execution_generation" {
                wr_id(r.get(name))?;
            }
        }
        wr_int(r.get("execution_generation"), 1)?;
        let epoch = wr_int(r.get("authority_epoch"), 1)?;
        let lineage_bad = wr_str(r, "room_id") != Some(room_id)
            || wr_str(r, "authority_gateway_id") != wr_str(r, "home_install_id")
            || (!v2 && (wr_str(r, "home_install_id") != Some(home_install_id) || epoch != 1));
        if lineage_bad {
            return Err(RulesError::invalid("work record receipt lineage conflicts"));
        }
        let mut subset = Map::new();
        for k in WORK_RECORD_RECEIPT_FIELDS {
            if k != "run_id" && k != "session_id" {
                subset.insert(k.to_owned(), r.get(k).cloned().unwrap_or(Value::Null));
            }
        }
        let key = canonical_json(&Value::Object(subset))?;
        if !seen.insert(key) {
            return Err(RulesError::invalid("work record receipt is duplicated"));
        }
    }
    Ok(())
}

fn validate_work_stop(map: &Map<String, Value>, history_seq: i64) -> Result<()> {
    let stop = wr_fields(
        map.get("stop")
            .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?,
        &["closing", "revocation_complete", "seq", "cancel_id"],
    )?;
    for key in ["closing", "revocation_complete"] {
        if !stop.get(key).is_some_and(Value::is_boolean) {
            return Err(RulesError::invalid("work record closing fact is invalid"));
        }
    }
    let seq = wr_int(stop.get("seq"), 0)?;
    if seq > history_seq {
        return Err(RulesError::invalid("work record stop is beyond its prefix"));
    }
    if !matches!(stop.get("cancel_id"), Some(Value::Null)) {
        wr_id(stop.get("cancel_id"))?;
    }
    Ok(())
}

/// Python `scope(record)`: `(room_id, authority gateway_id, epoch)`.
pub fn work_record_scope(record: &Value) -> Result<(String, String, i64)> {
    let room_id = wr_id(record.get("room_id"))?;
    let auth = record.get("authority");
    let gateway = wr_id(auth.and_then(|a| a.get("gateway_id")))?;
    let epoch = wr_int(auth.and_then(|a| a.get("epoch")), 1)?;
    Ok((room_id, gateway, epoch))
}

/// Python `validate_provenance(record, spans)`.
pub fn validate_work_provenance(record: &Value, spans: &[AuthoritySpan]) -> Result<()> {
    if let Some(tasks) = record.get("tasks").and_then(Value::as_array) {
        for task in tasks {
            let seq = wr_int(task.get("source_event_seq"), 1)?;
            at_sequence(spans, seq)
                .map_err(|_| RulesError::invalid("event precedes the known authority history"))?;
        }
    }
    if let Some(receipts) = record.get("receipts").and_then(Value::as_array) {
        for receipt in receipts {
            let home = wr_str(
                receipt
                    .as_object()
                    .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?,
                "home_install_id",
            )
            .unwrap_or("");
            let auth_gw =
                wr_str(receipt.as_object().unwrap(), "authority_gateway_id").unwrap_or("");
            let epoch = wr_int(receipt.get("authority_epoch"), 1)?;
            let ok = spans
                .iter()
                .any(|s| s.gateway_id == home && home == auth_gw && s.epoch == epoch);
            if !ok {
                return Err(RulesError::invalid(
                    "work record receipt has no original authority span",
                ));
            }
        }
    }
    Ok(())
}

/// Python `roster_digest(members)`.
pub fn roster_digest(members: &[Value]) -> Result<String> {
    if members.len() > MAX_MEMBERS {
        return Err(RulesError::invalid("too many room members"));
    }
    if !members.iter().all(Value::is_object) {
        return Err(RulesError::invalid("each room member must be an object"));
    }
    let encoded = canonical_json_bounded(
        &Value::Array(members.to_vec()),
        "members",
        MAX_MEMBERS_JSON_BYTES,
    )?;
    Ok(sha256_hex(encoded.as_bytes()))
}

/// Python `validate_roster(record, members)`.
pub fn validate_work_roster(record: &Value, members: &[Value]) -> Result<()> {
    if roster_digest(members)?
        != wr_str(
            record
                .as_object()
                .ok_or_else(|| RulesError::invalid("work record fields are invalid"))?,
            "roster_sha256",
        )
        .unwrap_or("")
    {
        return Err(RulesError::invalid("work record roster conflicts"));
    }
    let mut roster: std::collections::HashMap<String, &Value> = std::collections::HashMap::new();
    for m in members {
        let key = m
            .get("member_id")
            .and_then(Value::as_str)
            .or_else(|| m.get("profile").and_then(Value::as_str))
            .unwrap_or("");
        roster.insert(key.to_owned(), m);
    }
    if let Some(tasks) = record.get("tasks").and_then(Value::as_array) {
        for task in tasks {
            let member_id = task.get("member_id").and_then(Value::as_str).unwrap_or("");
            let profile = roster
                .get(member_id)
                .and_then(|m| m.get("profile"))
                .and_then(Value::as_str);
            if profile != task.get("profile").and_then(Value::as_str) {
                return Err(RulesError::invalid("work record task target conflicts"));
            }
        }
    }
    if let Some(receipts) = record.get("receipts").and_then(Value::as_array) {
        for receipt in receipts {
            let member_id = receipt
                .get("member_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let target = roster.get(member_id).and_then(|m| m.get("target"));
            let kind = target.and_then(|t| t.get("kind")).and_then(Value::as_str);
            let inst = target
                .and_then(|t| t.get("installation_id"))
                .and_then(Value::as_str);
            let prof = target
                .and_then(|t| t.get("profile"))
                .and_then(Value::as_str);
            if kind != Some("peer")
                || inst != receipt.get("target_install_id").and_then(Value::as_str)
                || prof != receipt.get("target_profile").and_then(Value::as_str)
            {
                return Err(RulesError::invalid("work record receipt target conflicts"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn identifier_and_bounds() {
        assert_eq!(
            identifier(" room1 ", "room_id", 128, IdentifierPattern::Default).unwrap(),
            "room1"
        );
        assert_eq!(
            identifier("bad/name", "room_id", 128, IdentifierPattern::Default)
                .unwrap_err()
                .to_string(),
            "invalid room_id"
        );
        assert_eq!(
            bounded_int(&json!(true), 0, None, "must be int")
                .unwrap_err()
                .to_string(),
            "must be int"
        );
        assert_eq!(
            bounded_int(&json!(1.0), 0, None, "must be int")
                .unwrap_err()
                .to_string(),
            "must be int"
        );
        assert_eq!(
            bounded_int(&json!(3), 0, Some(5), "must be int").unwrap(),
            3
        );
        assert_eq!(room_name("My Room").unwrap(), "My Room");
        assert!(room_name("  ").is_err());
        assert_eq!(event_kind("message.user").unwrap(), "message.user");
        assert!(event_kind("Message.User").is_err());
    }

    #[test]
    fn exact_fields_messages() {
        let v = json!({"a": 1, "z": 2});
        assert_eq!(
            exact_fields(&v, "thing", &["a", "b"], &[])
                .unwrap_err()
                .to_string(),
            "thing is missing fields: b"
        );
        assert_eq!(
            exact_fields(&v, "thing", &["a"], &[])
                .unwrap_err()
                .to_string(),
            "thing has unknown fields: z"
        );
        assert!(exact_fields(&v, "thing", &["a"], &["z"]).is_ok());
        assert_eq!(
            exact_fields(&json!(5), "thing", &[], &[])
                .unwrap_err()
                .to_string(),
            "thing must be an object"
        );
    }

    #[test]
    fn canonical_json_sorted_and_bounded() {
        assert_eq!(
            canonical_json(&json!({"b": 1, "a": [true, null]})).unwrap(),
            r#"{"a":[true,null],"b":1}"#
        );
        assert!(canonical_json_bounded(&json!({"a": "xxxxxxxxxx"}), "payload", 5).is_err());
        // serde_json cannot even hold a non-finite Number (json!(inf)
        // becomes null); overflow literals must fail at parse time.
        assert!(crate::parse_json("1e999").is_err());
        assert_eq!(canonical_json(&json!(null)).unwrap(), "null");
    }

    #[test]
    fn context_validation_goldens() {
        let ctx = validate_context("  a  b ", " note ", "lead", " m1 ").unwrap();
        assert_eq!(ctx.purpose, "a b");
        assert_eq!(ctx.notes, "note");
        assert_eq!(ctx.lead_member_id, "m1");
        let ctx = validate_context("", "", "everyone", "m1").unwrap();
        assert_eq!(ctx.lead_member_id, "");
        assert!(validate_context("", "", "lead", "").is_err());
        assert!(validate_context("", "", "bogus", "").is_err());
        assert_eq!(RoomContext::from_payload(None), RoomContext::default());
        let from = RoomContext::from_payload(Some(&json!({"purpose": "p", "routing": "lead"})));
        assert_eq!(from.purpose, "p");
        assert_eq!(from.routing, "lead");
        // retry_fields: defaults omitted when original lacks the key.
        let original: Map<String, Value> = json!({"purpose": "old", "notes": "old"})
            .as_object()
            .unwrap()
            .clone();
        let retried = RoomContext::default().retry_fields(&original);
        assert!(retried.contains_key("purpose"));
        assert!(!retried.contains_key("routing"));
    }

    #[test]
    fn actor_rules() {
        let actor = validate_actor(
            &json!({"kind": "user", "id": " u1 ", "profile": " p1 "}),
            "message.user",
        )
        .unwrap();
        assert_eq!(actor.id, "u1");
        assert_eq!(actor.profile.as_deref(), Some("p1"));
        assert_eq!(
            actor.to_json().unwrap(),
            r#"{"id":"u1","kind":"user","profile":"p1"}"#
        );
        assert_eq!(
            validate_actor(&json!({"kind": "user", "id": "u1"}), "message.member")
                .unwrap_err()
                .to_string(),
            "actor kind 'user' cannot append 'message.member'"
        );
        assert_eq!(
            validate_actor(
                &json!({"kind": "user", "id": "u1", "zzz": 1}),
                "message.user"
            )
            .unwrap_err()
            .to_string(),
            "unknown actor fields: zzz"
        );
        assert_eq!(
            validate_actor(&json!({"kind": "nobody", "id": "u1"}), "message.user")
                .unwrap_err()
                .to_string(),
            "invalid actor.kind"
        );
        for (kind, ev) in [
            ("member", "message.member"),
            ("gateway", "turn.started"),
            ("system", "room.created"),
        ] {
            assert!(
                validate_actor(&json!({"kind": kind, "id": "x1"}), ev).is_ok(),
                "{kind}"
            );
        }
        assert_eq!(
            system_actor_json("gw1").unwrap(),
            r#"{"id":"gw1","kind":"system"}"#
        );
    }

    #[test]
    fn tool_name_and_event_id_goldens() {
        assert_eq!(room_tool_name("mcp__srv__mytool"), "mcp__mytool");
        assert_eq!(room_tool_name("plain"), "plain");
        assert_eq!(room_tool_name("mcp__mytool"), "mcp__mytool");
        // Python: user_event_id("client-key-1")
        assert_eq!(
            user_event_id("client-key-1").unwrap(),
            "user:64dbdc38ede19b85cac8beccc15d52debb1a30e42c2fa15716ce95ac0913ad09"
        );
    }

    #[test]
    fn grant_scope_key_golden() {
        let claims = json!({
            "room_id": "room1", "home_install_id": "home1",
            "authority_gateway_id": "gw1", "authority_epoch": 1,
            "member_id": "m1", "target_install_id": "t1", "target_profile": "p1"
        })
        .as_object()
        .unwrap()
        .clone();
        assert_eq!(
            room_grant_scope_key(&claims).unwrap(),
            "6a599cce3b8b959f60f245fbc29d5e87b01d00a28adfa703ee6532b207eae211"
        );
        let mut incomplete = claims;
        incomplete.remove("member_id");
        assert_eq!(
            room_grant_scope_key(&incomplete).unwrap_err().to_string(),
            "room grant scope is incomplete"
        );
    }

    #[test]
    fn authority_history_rules() {
        let spans = validate_history(None, "gw1", 2).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].from_seq, 0);
        let raw = json!([
            {"gateway_id": "gw0", "epoch": 1, "from_seq": 0},
            {"gateway_id": "gw1", "epoch": 2, "from_seq": 10}
        ]);
        let spans = validate_history(Some(&raw), "gw1", 2).unwrap();
        assert_eq!(at_sequence(&spans, 9).unwrap().epoch, 1);
        assert_eq!(at_sequence(&spans, 10).unwrap().epoch, 2);
        let gap = json!([
            {"gateway_id": "gw0", "epoch": 1, "from_seq": 0},
            {"gateway_id": "gw1", "epoch": 3, "from_seq": 10}
        ]);
        assert_eq!(
            validate_history(Some(&gap), "gw1", 3)
                .unwrap_err()
                .to_string(),
            "authority history has a gap or unordered boundary"
        );
        let raw2 = json!([{"gateway_id": "gw0", "epoch": 2, "from_seq": 0}]);
        assert_eq!(
            validate_history(Some(&raw2), "gw0", 2)
                .unwrap_err()
                .to_string(),
            "authority history has no verified starting point"
        );
    }

    #[test]
    fn member_edit_rules() {
        let m1 = json!({"member_id": "m1", "handle": "h1", "profile": "p1"});
        let m2 = json!({"member_id": "m2", "handle": "h2", "profile": "p2"});
        assert!(
            check_member_edit(
                &[m1.clone(), m2.clone()],
                std::slice::from_ref(&m1),
                &[],
                "everyone",
                ""
            )
            .is_ok()
        );
        // Changed kept seat refused.
        let changed = json!({"member_id": "m1", "handle": "other", "profile": "p1"});
        assert!(
            check_member_edit(&[changed], std::slice::from_ref(&m1), &[], "everyone", "").is_err()
        );
        // Adding a peer seat refused outside creation.
        let peer = json!({"member_id": "m3", "handle": "h3", "profile": "p3", "target": {"kind": "peer", "profile": "p3"}});
        assert_eq!(
            check_member_edit(
                &[m1.clone(), peer],
                std::slice::from_ref(&m1),
                &[],
                "everyone",
                ""
            )
            .unwrap_err()
            .to_string(),
            "Adding a Bot from another gateway is only available when creating a room."
        );
        // Reusing a former handle for a different Bot refused.
        let reuse = json!({"member_id": "m9", "handle": "h1", "profile": "p9"});
        assert!(
            check_member_edit(
                &[m1.clone(), reuse],
                std::slice::from_ref(&m1),
                &[vec![
                    json!({"member_id": "m0", "handle": "h1", "profile": "p0"})
                ]],
                "everyone",
                ""
            )
            .is_err()
        );
        // Removing the lead refused.
        assert_eq!(
            check_member_edit(
                std::slice::from_ref(&m2),
                &[m1.clone(), m2.clone()],
                &[],
                "lead",
                "m1"
            )
            .unwrap_err()
            .to_string(),
            "Change the room's lead before removing it."
        );
        // Kept seat gaining its own local target allowed.
        let gained = json!({"member_id": "m1", "handle": "h1", "profile": "p1", "target": {"kind": "local", "profile": "p1"}});
        assert!(check_member_edit(&[gained], &[m1], &[], "everyone", "").is_ok());
    }

    // Golden generated by Python's hosted_rooms.digest()/validate().
    const WORK_RECORD_GOLDEN: &str = r#"{"authority": {"epoch": 1, "gateway_id": "home1"}, "availability": "available", "digest": "a56ead587a71e6152952670d88d36fe09902e7c9e4e28295c9269f4e0cbd6cc3", "history": {"event_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "seq": 5}, "home_install_id": "home1", "limitations": ["process_local_approvals_not_captured", "field_journals_not_captured", "external_effects_not_captured", "absent_record_is_not_non_admission", "not_execution_checkpoint"], "reason": null, "receipts": [], "revision": 1, "room_id": "room1", "roster_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "stop": {"cancel_id": null, "closing": false, "revocation_complete": false, "seq": 0}, "tasks": [], "version": 1}"#;

    #[test]
    fn work_record_golden_validates() {
        let record: Value = serde_json::from_str(WORK_RECORD_GOLDEN).unwrap();
        validate_work_record(&record).unwrap();
        assert_eq!(
            work_record_scope(&record).unwrap(),
            ("room1".into(), "home1".into(), 1)
        );
        let mut tampered = record.clone();
        tampered["history"]["seq"] = json!(6);
        assert_eq!(
            validate_work_record(&tampered).unwrap_err().to_string(),
            "work record content digest conflicts"
        );
        // Python roster_digest([{"member_id":"m1","profile":"p1"}])
        assert_eq!(
            roster_digest(&[json!({"member_id": "m1", "profile": "p1"})]).unwrap(),
            "ae2522119affe3fad66e447871ee99d1125f46cae670f313222ff04586497c40"
        );
    }
}
