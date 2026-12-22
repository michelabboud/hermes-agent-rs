//! Projected Discord read results (T5): allowlist-shaped views over the
//! provider JSON returned by each read action, ported from Python
//! `tools/discord_tool.py` (`_listing`, `_member_summary`,
//! `_message_summary`, `_list_guilds`, `_server_info`, `_list_channels`,
//! `_channel_info`, `_list_roles`, `_list_pins`, `_CHANNEL_TYPE_NAMES`).
//!
//! Security: only selected fields are returned (never provider objects
//! passed through), attachment `url` values are replaced with null so
//! signed CDN links cannot reach tool history, and shapes the projection
//! does not recognise yield the fixed invalid-result message with no
//! body echo.

use serde_json::{Map, Value, json};

/// Fixed error text when the provider JSON does not match the shape the
/// action projects (never echoes the body).
pub const INVALID_RESULT: &str = "Discord API returned an invalid result.";

/// Project provider JSON for `action` into the narrow result shape.
/// `Err` carries the fixed [`INVALID_RESULT`] text.
pub fn project(action: &str, body: Value) -> Result<Value, &'static str> {
    match action {
        "list_guilds" => project_guilds(body),
        "server_info" => project_server(body),
        "list_channels" => project_channels(body),
        "channel_info" => project_channel(body),
        "list_roles" => project_roles(body),
        "member_info" => body_as_object(body).map(|member| member_row(&member, true)),
        "search_members" => project_members(body),
        "fetch_messages" => project_messages(body),
        "list_pins" => project_pins(body),
        // Fail closed: T1's dispatch only projects the nine read actions,
        // and anything else (including future T2 mutations, which shape
        // their own results) must not pass provider JSON through.
        _ => Err(INVALID_RESULT),
    }
}

/// Named-array listing envelope plus its count (`_listing` in Python).
fn listing(key: &str, items: Vec<Value>) -> Value {
    let mut out = Map::with_capacity(2);
    out.insert("count".to_string(), json!(items.len()));
    out.insert(key.to_string(), Value::Array(items));
    Value::Object(out)
}

/// String field or null when absent or not a string.
fn pick_str(obj: &Map<String, Value>, key: &str) -> Value {
    match obj.get(key).and_then(Value::as_str) {
        Some(text) => Value::String(text.to_string()),
        None => Value::Null,
    }
}

/// Boolean field with an upstream-style default.
fn pick_bool(obj: &Map<String, Value>, key: &str, default: bool) -> Value {
    json!(obj.get(key).and_then(Value::as_bool).unwrap_or(default))
}

/// Cloned field or null when absent (no provider objects pass through:
/// every caller names scalar or flat-array fields only).
fn pick_value(obj: &Map<String, Value>, key: &str) -> Value {
    obj.get(key).cloned().unwrap_or(Value::Null)
}

/// Borrow the body as an object or reject it without echoing it.
fn body_as_object(body: Value) -> Result<Map<String, Value>, &'static str> {
    match body {
        Value::Object(obj) => Ok(obj),
        _ => Err(INVALID_RESULT),
    }
}

/// Borrow the body as an array or reject it without echoing it.
fn body_as_array(body: Value) -> Result<Vec<Value>, &'static str> {
    match body {
        Value::Array(items) => Ok(items),
        _ => Err(INVALID_RESULT),
    }
}

/// Integer field with an upstream-style default.
fn position_of(item: &Value) -> i64 {
    item.get("position").and_then(Value::as_i64).unwrap_or(0)
}

/// Channel type id to its display name (`_CHANNEL_TYPE_NAMES` in Python).
fn channel_type_name(channel: &Value) -> Value {
    let name = match channel.get("type").and_then(Value::as_u64) {
        Some(0) => "text".to_string(),
        Some(2) => "voice".to_string(),
        Some(4) => "category".to_string(),
        Some(5) => "announcement".to_string(),
        Some(10) => "announcement_thread".to_string(),
        Some(11) => "public_thread".to_string(),
        Some(12) => "private_thread".to_string(),
        Some(13) => "stage".to_string(),
        Some(15) => "forum".to_string(),
        Some(16) => "media".to_string(),
        Some(other) => format!("unknown({other})"),
        None => "unknown".to_string(),
    };
    Value::String(name)
}

fn project_guilds(body: Value) -> Result<Value, &'static str> {
    let mut guilds = Vec::new();
    for guild in body_as_array(body)? {
        let guild = guild.as_object().ok_or(INVALID_RESULT)?;
        let mut row = Map::with_capacity(5);
        row.insert("id".to_string(), pick_str(guild, "id"));
        row.insert("name".to_string(), pick_str(guild, "name"));
        row.insert("icon".to_string(), pick_str(guild, "icon"));
        row.insert("owner".to_string(), pick_bool(guild, "owner", false));
        row.insert("permissions".to_string(), pick_value(guild, "permissions"));
        guilds.push(Value::Object(row));
    }
    Ok(listing("guilds", guilds))
}

fn project_server(body: Value) -> Result<Value, &'static str> {
    let guild = body_as_object(body)?;
    let mut out = Map::with_capacity(11);
    out.insert("id".to_string(), pick_str(&guild, "id"));
    out.insert("name".to_string(), pick_str(&guild, "name"));
    out.insert("description".to_string(), pick_str(&guild, "description"));
    out.insert("icon".to_string(), pick_str(&guild, "icon"));
    out.insert("owner_id".to_string(), pick_str(&guild, "owner_id"));
    out.insert(
        "member_count".to_string(),
        pick_value(&guild, "approximate_member_count"),
    );
    out.insert(
        "online_count".to_string(),
        pick_value(&guild, "approximate_presence_count"),
    );
    out.insert(
        "features".to_string(),
        match guild.get("features") {
            Some(Value::Array(_)) => pick_value(&guild, "features"),
            _ => Value::Array(Vec::new()),
        },
    );
    out.insert(
        "premium_tier".to_string(),
        pick_value(&guild, "premium_tier"),
    );
    out.insert(
        "premium_subscription_count".to_string(),
        pick_value(&guild, "premium_subscription_count"),
    );
    out.insert(
        "verification_level".to_string(),
        pick_value(&guild, "verification_level"),
    );
    Ok(Value::Object(out))
}

/// One channel row inside a group (`_list_channels` in Python).
fn group_channel_row(channel: &Map<String, Value>) -> Value {
    let mut row = Map::with_capacity(6);
    row.insert("id".to_string(), pick_str(channel, "id"));
    row.insert(
        "name".to_string(),
        match channel.get("name").and_then(Value::as_str) {
            Some(name) => Value::String(name.to_string()),
            None => Value::String(String::new()),
        },
    );
    row.insert(
        "type".to_string(),
        channel_type_name(&Value::Object(channel.clone())),
    );
    row.insert(
        "position".to_string(),
        json!(channel.get("position").and_then(Value::as_i64).unwrap_or(0)),
    );
    row.insert("topic".to_string(), pick_value(channel, "topic"));
    row.insert("nsfw".to_string(), pick_bool(channel, "nsfw", false));
    Value::Object(row)
}

fn project_channels(body: Value) -> Result<Value, &'static str> {
    let items = body_as_array(body)?;
    let mut categories: Vec<&Map<String, Value>> = items
        .iter()
        .filter_map(|item| item.as_object())
        .filter(|channel| channel.get("type").and_then(Value::as_u64) == Some(4))
        .collect();
    categories.sort_by_key(|category| {
        category
            .get("position")
            .and_then(Value::as_i64)
            .unwrap_or(0)
    });
    let mut grouped: Vec<Vec<Value>> = vec![Vec::new(); categories.len() + 1];
    for item in &items {
        let Some(channel) = item.as_object() else {
            return Err(INVALID_RESULT);
        };
        if channel.get("type").and_then(Value::as_u64) == Some(4) {
            continue;
        }
        let row = group_channel_row(channel);
        let slot = channel
            .get("parent_id")
            .and_then(Value::as_str)
            .and_then(|parent| {
                categories
                    .iter()
                    .position(|cat| cat.get("id").and_then(Value::as_str) == Some(parent))
            })
            .map(|index| index + 1)
            .unwrap_or(0);
        grouped[slot].push(row);
    }
    for channels in grouped.iter_mut() {
        channels.sort_by_key(position_of);
    }
    let mut groups = Vec::with_capacity(categories.len() + 1);
    if !grouped[0].is_empty() {
        let mut uncategorized = Map::with_capacity(2);
        uncategorized.insert("category".to_string(), Value::Null);
        uncategorized.insert("channels".to_string(), Value::Array(grouped[0].clone()));
        groups.push(Value::Object(uncategorized));
    }
    for (index, category) in categories.iter().enumerate() {
        let mut entry = Map::with_capacity(2);
        let mut meta = Map::with_capacity(2);
        meta.insert("id".to_string(), pick_str(category, "id"));
        meta.insert("name".to_string(), pick_str(category, "name"));
        entry.insert("category".to_string(), Value::Object(meta));
        entry.insert(
            "channels".to_string(),
            Value::Array(grouped[index + 1].clone()),
        );
        groups.push(Value::Object(entry));
    }
    let total: usize = groups
        .iter()
        .filter_map(|group| group.get("channels").and_then(Value::as_array))
        .map(Vec::len)
        .sum();
    let mut out = Map::with_capacity(2);
    out.insert("channel_groups".to_string(), Value::Array(groups));
    out.insert("total_channels".to_string(), json!(total));
    Ok(Value::Object(out))
}

fn project_channel(body: Value) -> Result<Value, &'static str> {
    let channel = body_as_object(body)?;
    let mut out = Map::with_capacity(10);
    out.insert("id".to_string(), pick_str(&channel, "id"));
    out.insert("name".to_string(), pick_value(&channel, "name"));
    out.insert(
        "type".to_string(),
        channel_type_name(&Value::Object(channel.clone())),
    );
    out.insert("guild_id".to_string(), pick_value(&channel, "guild_id"));
    out.insert("topic".to_string(), pick_value(&channel, "topic"));
    out.insert("nsfw".to_string(), pick_bool(&channel, "nsfw", false));
    out.insert("position".to_string(), pick_value(&channel, "position"));
    out.insert("parent_id".to_string(), pick_value(&channel, "parent_id"));
    out.insert(
        "rate_limit_per_user".to_string(),
        match channel.get("rate_limit_per_user").and_then(Value::as_i64) {
            Some(limit) => json!(limit),
            None => json!(0),
        },
    );
    out.insert(
        "last_message_id".to_string(),
        pick_value(&channel, "last_message_id"),
    );
    Ok(Value::Object(out))
}

/// Nonzero color as lowercase six-digit hex prefixed with `#`
/// (`_list_roles` in Python); zero or missing stays null.
fn role_color(role: &Map<String, Value>) -> Value {
    match role.get("color").and_then(Value::as_u64) {
        Some(color) if color != 0 => Value::String(format!("#{color:06x}")),
        _ => Value::Null,
    }
}

fn project_roles(body: Value) -> Result<Value, &'static str> {
    let mut items = body_as_array(body)?;
    items.sort_by_key(position_of);
    items.reverse();
    let mut roles = Vec::with_capacity(items.len());
    for item in &items {
        let role = item.as_object().ok_or(INVALID_RESULT)?;
        let mut row = Map::with_capacity(8);
        row.insert("id".to_string(), pick_str(role, "id"));
        row.insert("name".to_string(), pick_str(role, "name"));
        row.insert("color".to_string(), role_color(role));
        row.insert(
            "position".to_string(),
            json!(role.get("position").and_then(Value::as_i64).unwrap_or(0)),
        );
        row.insert(
            "mentionable".to_string(),
            pick_bool(role, "mentionable", false),
        );
        row.insert("managed".to_string(), pick_bool(role, "managed", false));
        row.insert("member_count".to_string(), pick_value(role, "member_count"));
        row.insert("hoist".to_string(), pick_bool(role, "hoist", false));
        roles.push(Value::Object(row));
    }
    Ok(listing("roles", roles))
}

/// Member row; `full` adds the avatar/join fields `member_info` exposes
/// (`_member_summary` in Python).
fn member_row(member: &Map<String, Value>, full: bool) -> Value {
    let user = member.get("user").and_then(Value::as_object);
    let nothing = Map::new();
    let user = user.unwrap_or(&nothing);
    let mut row = Map::with_capacity(9);
    row.insert("user_id".to_string(), pick_str(user, "id"));
    row.insert("username".to_string(), pick_str(user, "username"));
    row.insert("display_name".to_string(), pick_str(user, "global_name"));
    row.insert("nickname".to_string(), pick_str(member, "nick"));
    if full {
        row.insert("avatar".to_string(), pick_str(user, "avatar"));
    }
    row.insert("bot".to_string(), pick_bool(user, "bot", false));
    row.insert(
        "roles".to_string(),
        match member.get("roles") {
            Some(Value::Array(_)) => pick_value(member, "roles"),
            _ => Value::Array(Vec::new()),
        },
    );
    if full {
        row.insert("joined_at".to_string(), pick_value(member, "joined_at"));
        row.insert(
            "premium_since".to_string(),
            pick_value(member, "premium_since"),
        );
    }
    Value::Object(row)
}

fn project_members(body: Value) -> Result<Value, &'static str> {
    let mut members = Vec::new();
    for member in body_as_array(body)? {
        let member = member.as_object().ok_or(INVALID_RESULT)?;
        members.push(member_row(member, false));
    }
    Ok(listing("members", members))
}

/// Author block shared by messages and pins (`_message_summary` in Python).
fn author_row(message: &Map<String, Value>) -> Value {
    let nothing = Map::new();
    let author = message
        .get("author")
        .and_then(Value::as_object)
        .unwrap_or(&nothing);
    let mut row = Map::with_capacity(4);
    row.insert("id".to_string(), pick_str(author, "id"));
    row.insert("username".to_string(), pick_str(author, "username"));
    row.insert("display_name".to_string(), pick_str(author, "global_name"));
    row.insert("bot".to_string(), pick_bool(author, "bot", false));
    Value::Object(row)
}

/// Attachment row with the URL replaced by null so signed CDN links
/// cannot reach tool history.
fn attachment_row(attachment: &Value) -> Value {
    let nothing = Map::new();
    let attachment = attachment.as_object().unwrap_or(&nothing);
    let mut row = Map::with_capacity(3);
    row.insert("filename".to_string(), pick_value(attachment, "filename"));
    row.insert("url".to_string(), Value::Null);
    row.insert("size".to_string(), pick_value(attachment, "size"));
    Value::Object(row)
}

fn reaction_row(reaction: &Value) -> Value {
    let nothing = Map::new();
    let reaction = reaction.as_object().unwrap_or(&nothing);
    let nothing_emoji = Map::new();
    let emoji = reaction
        .get("emoji")
        .and_then(Value::as_object)
        .unwrap_or(&nothing_emoji);
    let mut row = Map::with_capacity(2);
    row.insert("name".to_string(), pick_str(emoji, "name"));
    row.insert(
        "count".to_string(),
        json!(reaction.get("count").and_then(Value::as_u64).unwrap_or(0)),
    );
    Value::Object(row)
}

fn array_field(message: &Map<String, Value>, key: &str, row: fn(&Value) -> Value) -> Value {
    match message.get(key) {
        Some(Value::Array(items)) => Value::Array(items.iter().map(row).collect()),
        _ => Value::Array(Vec::new()),
    }
}

/// Message row; pins clip `content` to 200 characters (`_list_pins`).
fn message_row(message: &Map<String, Value>, clip_content: bool) -> Value {
    let full = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let shortened: String = if clip_content {
        full.chars().take(200).collect()
    } else {
        full.to_string()
    };
    let mut row = Map::with_capacity(8);
    row.insert("id".to_string(), pick_str(message, "id"));
    row.insert("content".to_string(), Value::String(shortened));
    row.insert("author".to_string(), author_row(message));
    row.insert("timestamp".to_string(), pick_value(message, "timestamp"));
    row.insert(
        "edited_timestamp".to_string(),
        pick_value(message, "edited_timestamp"),
    );
    row.insert(
        "attachments".to_string(),
        array_field(message, "attachments", attachment_row),
    );
    row.insert(
        "reactions".to_string(),
        array_field(message, "reactions", reaction_row),
    );
    row.insert("pinned".to_string(), pick_bool(message, "pinned", false));
    Value::Object(row)
}

fn project_messages(body: Value) -> Result<Value, &'static str> {
    let mut messages = Vec::new();
    for message in body_as_array(body)? {
        let message = message.as_object().ok_or(INVALID_RESULT)?;
        messages.push(message_row(message, false));
    }
    Ok(listing("messages", messages))
}

fn project_pins(body: Value) -> Result<Value, &'static str> {
    let items = match body {
        Value::Array(items) => items,
        Value::Object(ref pins) => pins
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .ok_or(INVALID_RESULT)?,
        _ => return Err(INVALID_RESULT),
    };
    let mut pinned = Vec::with_capacity(items.len());
    for item in &items {
        let message = item
            .get("message")
            .unwrap_or(item)
            .as_object()
            .ok_or(INVALID_RESULT)?;
        pinned.push(message_row(message, true));
    }
    Ok(listing("pinned_messages", pinned))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn discord_channel_groups_keep_order() {
        let body = json!([
            {"id": "cat2", "name": "Second", "type": 4, "position": 2},
            {"id": "cat1", "name": "First", "type": 4, "position": 1},
            {"id": "c3", "name": "third", "type": 0, "position": 3, "parent_id": "cat1"},
            {"id": "c1", "name": "first", "type": 0, "position": 1, "parent_id": "cat1"},
            {"id": "c2", "name": "second", "type": 0, "position": 2, "parent_id": "cat1"},
            {"id": "orph", "name": "lone", "type": 0, "position": 0}
        ]);
        let out = project("list_channels", body).expect("project channels");
        let groups = out["channel_groups"].as_array().expect("groups array");
        assert_eq!(groups.len(), 3, "uncategorized plus two categories");
        assert_eq!(groups[0]["category"], json!(null));
        assert_eq!(
            groups[0]["channels"].as_array().expect("channels")[0]["id"],
            json!("orph")
        );
        assert_eq!(
            groups[1]["category"],
            json!({"id": "cat1", "name": "First"})
        );
        assert_eq!(
            groups[2]["category"],
            json!({"id": "cat2", "name": "Second"})
        );
        let names: Vec<&str> = groups[1]["channels"]
            .as_array()
            .expect("channels")
            .iter()
            .map(|ch| ch["name"].as_str().expect("name"))
            .collect();
        assert_eq!(names, vec!["first", "second", "third"]);
        assert!(
            groups[2]["channels"]
                .as_array()
                .expect("channels")
                .is_empty()
        );
        assert_eq!(out["total_channels"], json!(4));
    }

    #[test]
    fn discord_read_projection_redacts_signed_attachment_url() {
        let body = json!([{
            "id": "5",
            "content": "hello",
            "author": {"id": "9", "username": "amy", "global_name": "Amy", "bot": false},
            "timestamp": "2024-01-01T00:00:00.000Z",
            "attachments": [
                {"filename": "a.png", "url": "https://cdn.discordapp.com/signed?x=1", "size": 10}
            ],
            "reactions": [{"emoji": {"name": "thumbsup"}, "count": 2}],
            "pinned": false
        }]);
        let out = project("fetch_messages", body).expect("project messages");
        let msg = &out["messages"][0];
        assert_eq!(
            msg["author"],
            json!({"id": "9", "username": "amy", "display_name": "Amy", "bot": false})
        );
        assert_eq!(
            msg["attachments"],
            json!([{"filename": "a.png", "url": null, "size": 10}])
        );
        assert_eq!(msg["reactions"], json!([{"name": "thumbsup", "count": 2}]));
        assert_eq!(out["count"], json!(1));
    }

    #[test]
    fn discord_projection_rejects_invalid_shapes() {
        // Wrong top-level shape for the action.
        assert_eq!(
            project("list_guilds", json!({"oops": 1})).unwrap_err(),
            INVALID_RESULT
        );
        // Non-object item inside a channels array.
        assert_eq!(
            project("list_channels", json!([{"id": "1"}, null])).unwrap_err(),
            INVALID_RESULT
        );
        // Unknown actions fail closed instead of passing JSON through.
        assert_eq!(
            project("nope", json!([{"id": "1"}])).unwrap_err(),
            INVALID_RESULT
        );
    }
}
