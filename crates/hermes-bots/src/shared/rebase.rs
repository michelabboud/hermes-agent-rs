//! Three-way rebase of a stored JSON preference write.
//!
//! Pure port of TypeScript `apps/shared/src/ui-preferences-merge.ts`.
//! A store that reads its value once keeps what it read when a newer
//! machine value lands later; its next edit, written whole, would drop
//! every entry the user never touched. Rebasing keeps the user's edit
//! *and* the store's other entries: for a list, entries the user removed
//! go and entries they added join; for a record, properties they changed
//! win.
//!
//! Equality of list entries and record values uses canonical JSON
//! serialisation (`serde_json::to_string`), mirroring TypeScript's
//! `JSON.stringify` keying. Malformed input never panics: any side that
//! does not parse as a list or record makes the whole value the user's
//! choice (`mine` wins), exactly as upstream.

use std::collections::HashSet;

use serde_json::{Map, Value};

/// What one side of the merge parses to: absent (`None` in the API),
/// a list/record, or unmergeable.
enum Side {
    Absent,
    List(Vec<Value>),
    Record(Map<String, Value>),
    Unmergeable,
}

fn parse(raw: Option<&str>) -> Side {
    let Some(raw) = raw else {
        return Side::Absent;
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => Side::List(items),
        Ok(Value::Object(map)) => Side::Record(map),
        _ => Side::Unmergeable,
    }
}

/// True when a serialized preference value is a JSON list or record that
/// can be three-way rebased.
pub fn is_mergeable_json(raw: Option<&str>) -> bool {
    matches!(parse(raw), Side::List(_) | Side::Record(_))
}

fn key_of(value: &Value) -> String {
    // Values came from parsed JSON, so serialisation cannot fail.
    serde_json::to_string(value).unwrap_or_default()
}

fn rebase_list(base: &[Value], theirs: &[Value], mine: &[Value]) -> Vec<Value> {
    let base_keys: Vec<String> = base.iter().map(key_of).collect();
    let theirs_keys: Vec<String> = theirs.iter().map(key_of).collect();
    let mine_keys: Vec<String> = mine.iter().map(key_of).collect();
    let base_set: HashSet<&str> = base_keys.iter().map(String::as_str).collect();
    let theirs_set: HashSet<&str> = theirs_keys.iter().map(String::as_str).collect();
    let mine_set: HashSet<&str> = mine_keys.iter().map(String::as_str).collect();

    let reordered = |keys: &[String], key_set: &HashSet<&str>| -> bool {
        let kept_in_side: Vec<&String> = keys
            .iter()
            .filter(|k| base_set.contains(k.as_str()))
            .collect();
        let kept_in_base: Vec<&String> = base_keys
            .iter()
            .filter(|k| key_set.contains(k.as_str()))
            .collect();
        kept_in_side.len() != kept_in_base.len()
            || kept_in_side
                .iter()
                .zip(kept_in_base.iter())
                .any(|(a, b)| a != b)
    };

    // Order is the reordering side's, unless both reordered (then mine).
    let (first, first_keys, second, second_keys): (&[Value], &[String], &[Value], &[String]) =
        if reordered(&theirs_keys, &theirs_set) && !reordered(&mine_keys, &mine_set) {
            (theirs, &theirs_keys, mine, &mine_keys)
        } else {
            (mine, &mine_keys, theirs, &theirs_keys)
        };

    // Both sides' removals apply: an entry either side removed stays out.
    let removed: HashSet<&str> = base_keys
        .iter()
        .map(String::as_str)
        .filter(|k| !theirs_set.contains(k) || !mine_set.contains(k))
        .collect();

    let mut merged: Vec<Value> = Vec::new();
    let mut merged_set: HashSet<&str> = HashSet::new();
    for (value, key) in first.iter().zip(first_keys.iter()) {
        if !removed.contains(key.as_str()) {
            merged.push(value.clone());
            merged_set.insert(key.as_str());
        }
    }
    for (value, key) in second.iter().zip(second_keys.iter()) {
        if !merged_set.contains(key.as_str()) && !base_set.contains(key.as_str()) {
            merged.push(value.clone());
        }
    }
    merged
}

fn rebase_record(
    base: &Map<String, Value>,
    theirs: &Map<String, Value>,
    mine: &Map<String, Value>,
) -> Map<String, Value> {
    let mut result = theirs.clone();
    let mut names: HashSet<&str> = HashSet::new();
    names.extend(base.keys().map(String::as_str));
    names.extend(mine.keys().map(String::as_str));
    for name in names {
        if base.get(name) != mine.get(name) {
            match mine.get(name) {
                Some(value) => {
                    result.insert(name.to_owned(), value.clone());
                }
                None => {
                    result.remove(name);
                }
            }
        }
    }
    result
}

/// `mine` (this window's write) rebased from `base` (the value this
/// window's store last saw) onto `theirs` (the store's current value).
///
/// - `theirs == base` fast path: `mine` wins untouched.
/// - A scalar, or any value that is not a list or record on all sides,
///   is the user's choice: `mine` wins.
/// - An absent (`None`) side reads as an empty list or record; when
///   `mine` is absent and the rebase is empty, the result stays absent
///   (`None`) rather than an empty container.
pub fn rebase_write(
    base: Option<&str>,
    theirs: Option<&str>,
    mine: Option<&str>,
) -> Option<String> {
    if theirs == base {
        return mine.map(str::to_owned);
    }

    let sides = [parse(base), parse(theirs), parse(mine)];
    let is_list = match sides.iter().find(|s| !matches!(s, Side::Absent)) {
        None => return mine.map(str::to_owned),
        Some(Side::List(_)) => true,
        Some(Side::Record(_)) => false,
        // Absent cannot be found here (the find predicate excludes it);
        // folding it into the fallback keeps the match exhaustive.
        Some(Side::Unmergeable) | Some(Side::Absent) => return mine.map(str::to_owned),
    };
    let shape_ok = sides.iter().all(|side| match side {
        Side::Absent => true,
        Side::List(_) => is_list,
        Side::Record(_) => !is_list,
        Side::Unmergeable => false,
    });
    if !shape_ok {
        return mine.map(str::to_owned);
    }

    // Absent sides read as the empty container of the agreed shape.
    let mut iter = sides.into_iter();
    let (base_side, theirs_side, mine_side) = (
        iter.next().expect("base side"),
        iter.next().expect("theirs side"),
        iter.next().expect("mine side"),
    );
    let rebased: Value = if is_list {
        let items = |side: Side| match side {
            Side::List(items) => items,
            _ => Vec::new(),
        };
        Value::Array(rebase_list(
            &items(base_side),
            &items(theirs_side),
            &items(mine_side),
        ))
    } else {
        let records_of = |side: Side| match side {
            Side::Record(map) => map,
            _ => Map::new(),
        };
        Value::Object(rebase_record(
            &records_of(base_side),
            &records_of(theirs_side),
            &records_of(mine_side),
        ))
    };

    let empty = match &rebased {
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => true,
    };
    if mine.is_none() && empty {
        None
    } else {
        Some(rebased.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theirs_unchanged_fast_path_returns_mine_verbatim() {
        assert_eq!(
            rebase_write(Some("[1,2]"), Some("[1,2]"), Some("[3]")),
            Some("[3]".to_owned())
        );
        assert_eq!(rebase_write(None, None, None), None);
        assert_eq!(
            rebase_write(Some("x"), Some("x"), None),
            None,
            "mine absent stays absent on the fast path"
        );
    }

    #[test]
    fn unmergeable_shapes_fall_back_to_mine() {
        // Scalars on any side: mine wins.
        assert_eq!(
            rebase_write(Some("1"), Some("2"), Some("3")),
            Some("3".to_owned())
        );
        // Malformed JSON on a side: mine wins.
        assert_eq!(
            rebase_write(Some("[1]"), Some("oops"), Some("[2]")),
            Some("[2]".to_owned())
        );
        // Mixed list/record shapes: mine wins.
        assert_eq!(
            rebase_write(Some("[1]"), Some("{\"a\":1}"), Some("[2]")),
            Some("[2]".to_owned())
        );
    }

    #[test]
    fn list_rebase_applies_both_sides_removals_and_additions() {
        // base [a,b,c]; theirs removed b, added d; mine removed c, added e.
        // Expected: removals union {b,c}; order mine's kept [a] then
        // theirs' addition d, then mine's addition e appended in second pass.
        let result = rebase_write(
            Some("[\"a\",\"b\",\"c\"]"),
            Some("[\"a\",\"c\",\"d\"]"),
            Some("[\"a\",\"b\",\"e\"]"),
        )
        .expect("rebased");
        let values: Vec<Value> = serde_json::from_str(&result).expect("json");
        assert_eq!(
            values,
            vec![
                Value::String("a".to_owned()),
                Value::String("e".to_owned()),
                Value::String("d".to_owned()),
            ]
        );
    }

    #[test]
    fn list_rebase_keeps_reordering_sides_order() {
        // Only theirs reordered: order from theirs, additions appended.
        let result = rebase_write(
            Some("[\"a\",\"b\"]"),
            Some("[\"b\",\"a\",\"c\"]"),
            Some("[\"a\",\"b\"]"),
        )
        .expect("rebased");
        assert_eq!(result, "[\"b\",\"a\",\"c\"]");
    }

    #[test]
    fn record_rebase_changed_keys_win_and_deletions_remove() {
        // base {x:1,y:2}; theirs changed y->20, added z; mine changed x->10, deleted y.
        let result = rebase_write(
            Some("{\"x\":1,\"y\":2}"),
            Some("{\"x\":1,\"y\":20,\"z\":3}"),
            Some("{\"x\":10}"),
        )
        .expect("rebased");
        let value: Value = serde_json::from_str(&result).expect("json");
        assert_eq!(
            value,
            serde_json::json!({"x": 10, "z": 3}),
            "mine's x wins, mine's y deletion removes theirs' y, theirs' z survives"
        );
    }

    #[test]
    fn absent_sides_read_as_empty_containers() {
        // base absent, theirs [1], mine [2]: both additions join.
        let result = rebase_write(None, Some("[1]"), Some("[2]")).expect("rebased");
        let values: Vec<Value> = serde_json::from_str(&result).expect("json");
        assert_eq!(values.len(), 2);
        assert!(values.contains(&Value::from(1)));
        assert!(values.contains(&Value::from(2)));

        // mine absent + empty rebase -> stays absent.
        assert_eq!(rebase_write(Some("[1]"), Some("[]"), None), None);
    }

    #[test]
    fn is_mergeable_json_detects_containers() {
        assert!(is_mergeable_json(Some("[1,2]")));
        assert!(is_mergeable_json(Some("{\"a\":1}")));
        assert!(!is_mergeable_json(Some("42")));
        assert!(!is_mergeable_json(Some("\"text\"")));
        assert!(!is_mergeable_json(Some("oops")));
        assert!(!is_mergeable_json(None));
    }
}
