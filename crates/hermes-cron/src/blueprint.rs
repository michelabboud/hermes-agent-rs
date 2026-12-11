//! Automation Blueprints: one slot-schema definition per automation
//! (upstream `cron/blueprint_catalog.py`). `fill_blueprint` validates
//! slot values into a create-job spec — there is no second job engine.
//!
//! Scope notes (honest deviations, playbook 1.1):
//! - Plugin blueprints (`<plugin>:<key>` from the Python plugin
//!   registry) are NOT ported: this build has no blueprint plugin
//!   registry, so [`crate::blueprint_catalog::CATALOG`] is the whole
//!   list. TODO(proto): port `cron/blueprint_plugins.py` when a Rust
//!   plugin-blueprint host lands.
//! - `blueprint_form_schema` / `blueprint_deeplink` dashboard
//!   renderers are not ported: no dashboard consumer exists for them
//!   in this slice. TODO(proto): port with the dashboard surface.
//! - Fuzzy matching uses a Levenshtein-ratio pass instead of Python
//!   `difflib.SequenceMatcher` (documented deviation; near-identical
//!   picks for short blueprint keys).

use std::collections::BTreeMap;

use crate::{CronError, CronResult};

/// Slot types the renderers understand (upstream `_SLOT_TYPES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    Time,
    Enum,
    Text,
    Weekdays,
}

impl SlotKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Time => "time",
            Self::Enum => "enum",
            Self::Text => "text",
            Self::Weekdays => "weekdays",
        }
    }
}

/// A single fillable field on a blueprint (upstream `BlueprintSlot`).
#[derive(Debug, Clone, PartialEq)]
pub struct BlueprintSlot {
    pub name: &'static str,
    pub kind: SlotKind,
    pub label: &'static str,
    pub default: Option<&'static str>,
    /// For `kind == Enum`: allowed values.
    pub options: &'static [&'static str],
    pub optional: bool,
    pub help: &'static str,
    /// When false, `options` are suggestions rather than a closed set
    /// (the deliver slot; validated downstream by the platform name).
    pub strict: bool,
}

/// A parameterized automation blueprint (upstream
/// `AutomationBlueprint`).
#[derive(Debug, Clone, PartialEq)]
pub struct AutomationBlueprint {
    pub key: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub category: &'static str,
    /// Cron expression with `{slot}` placeholders.
    pub schedule_template: &'static str,
    /// Job prompt template; may contain `{slot}` placeholders.
    pub prompt_template: &'static str,
    pub slots: &'static [BlueprintSlot],
    pub deliver_default: &'static str,
    /// Skills the job loads before running (upstream `skills`).
    pub skills: &'static [&'static str],
    pub tags: &'static [&'static str],
    /// Registering plugin key prefix; empty for the in-repo catalog.
    pub plugin: &'static str,
}

/// Named weekday recurrences -> cron day-of-week field
/// (upstream `WEEKDAY_PRESETS`).
pub const WEEKDAY_PRESETS: &[(&str, &str)] =
    &[("everyday", "*"), ("weekdays", "1-5"), ("weekends", "0,6")];

/// Options shared by every `weekdays` slot (upstream
/// `tuple(WEEKDAY_PRESETS.keys())`).
pub const WEEKDAY_PRESET_NAMES: &[&str] = &["everyday", "weekdays", "weekends"];

/// The shared deliver slot (upstream `_DELIVER`).
pub const DELIVER_SLOT: BlueprintSlot = BlueprintSlot {
    name: "deliver",
    kind: SlotKind::Enum,
    label: "Where to deliver?",
    default: Some("origin"),
    options: &["origin", "local", "telegram", "discord", "email"],
    optional: false,
    help: "origin = the chat you set this up from (or your configured home channel \
        when created from the dashboard); local = save only, no message; \
        or any connected platform name",
    strict: false,
};

/// The shared time slot with a per-blueprint default (upstream `_TIME`).
pub const fn time_slot(default: &'static str) -> BlueprintSlot {
    BlueprintSlot {
        name: "time",
        kind: SlotKind::Time,
        label: "What time?",
        default: Some(default),
        options: &[],
        optional: false,
        help: "24h local time, e.g. 08:00",
        strict: true,
    }
}

/// A filled blueprint ready to become [`crate::store::NewJob`] fields
/// (upstream `fill_blueprint` return dict).
#[derive(Debug, Clone, PartialEq)]
pub struct BlueprintSpec {
    pub prompt: String,
    pub schedule: String,
    pub name: String,
    pub deliver: String,
    pub skills: Vec<String>,
}

fn fill_err(detail: String) -> CronError {
    CronError::BlueprintFill(detail)
}

/// Map a `deliver` value to a stored `(platform, origin_mapped)`.
/// `origin` has no chat routing in this build, so it honestly maps to
/// `local` (job runs, result saved) and callers must say so — never
/// claim chat delivery. `local`/empty map to `local`; any other value
/// is stored verbatim as the platform name (delivery decides later).
pub fn platform_for_deliver(deliver: &str) -> (String, bool) {
    let value = deliver.trim().to_lowercase();
    match value.as_str() {
        "origin" => ("local".to_owned(), true),
        "" | "local" => ("local".to_owned(), false),
        _ => (value, false),
    }
}

/// Substitute `{name}` placeholders from `values`, honoring Python
/// `str.format` escapes (`{{` -> `{`, `}}` -> `}`). Unknown names are
/// an error naming the placeholder.
fn format_template(
    template: &str,
    values: &BTreeMap<String, String>,
    what: &str,
) -> CronResult<String> {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '{' => {
                let mut name = String::new();
                let mut closed = false;
                for next in chars.by_ref() {
                    if next == '}' {
                        closed = true;
                        break;
                    }
                    name.push(next);
                }
                if !closed {
                    return Err(fill_err(format!("{what} has an unclosed placeholder")));
                }
                match values.get(&name) {
                    Some(v) => out.push_str(v),
                    None => {
                        return Err(fill_err(format!("{what} missing value for {{{name}}}")));
                    }
                }
            }
            _ => out.push(c),
        }
    }
    Ok(out)
}

/// Placeholder names in a template (for schedule resolution).
fn template_placeholders(template: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find('}') {
            names.push(after[..close].to_owned());
            rest = &after[close + 1..];
        } else {
            break;
        }
    }
    names
}

/// Validate an `HH:MM` time value (upstream `_TIME_RE`
/// `^([01]?\d|2[0-3]):([0-5]\d)$`); returns `(hour, minute)` with no
/// leading zeros when rendered.
fn parse_time_value(raw: &str) -> Option<(i64, i64)> {
    let (hour_s, minute_s) = raw.trim().split_once(':')?;
    if hour_s.is_empty() || hour_s.len() > 2 || !hour_s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if minute_s.len() != 2 || !minute_s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let hour: i64 = hour_s.parse().ok()?;
    let minute: i64 = minute_s.parse().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }
    Some((hour, minute))
}

const DAY_TO_DOW: &[(&str, &str)] = &[
    ("sunday", "0"),
    ("monday", "1"),
    ("tuesday", "2"),
    ("wednesday", "3"),
    ("thursday", "4"),
    ("friday", "5"),
    ("saturday", "6"),
];

/// Fill `schedule_template` placeholders from resolved slot values
/// (upstream `_resolve_schedule`).
fn resolve_schedule(
    bp: &AutomationBlueprint,
    resolved: &BTreeMap<String, String>,
) -> CronResult<String> {
    let sched = bp.schedule_template;
    // A free-text `schedule` slot passes through verbatim.
    if let Some(free) = resolved.get("schedule")
        && !free.is_empty()
    {
        return Ok(free.clone());
    }
    let mut repl: BTreeMap<String, String> = BTreeMap::new();
    if sched.contains("{minute}") || sched.contains("{hour}") {
        let time_val = resolved
            .get("time")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| fill_err("a time is required".into()))?;
        let (hour, minute) = parse_time_value(time_val)
            .ok_or_else(|| fill_err(format!("invalid time {time_val:?} — use HH:MM (24h)")))?;
        repl.insert("hour".into(), hour.to_string());
        repl.insert("minute".into(), minute.to_string());
    }
    if sched.contains("{dow}") {
        if let Some(recurrence) = resolved.get("recurrence") {
            let preset = recurrence.to_lowercase();
            let dow = WEEKDAY_PRESETS
                .iter()
                .find(|(name, _)| *name == preset)
                .map(|(_, dow)| *dow)
                .ok_or_else(|| {
                    fill_err(format!(
                        "unknown recurrence {preset:?} — one of {}",
                        WEEKDAY_PRESETS
                            .iter()
                            .map(|(n, _)| *n)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                })?;
            repl.insert("dow".into(), dow.to_owned());
        } else if let Some(day) = resolved.get("day") {
            let lowered = day.to_lowercase();
            let dow = DAY_TO_DOW
                .iter()
                .find(|(name, _)| *name == lowered)
                .map(|(_, dow)| *dow)
                .ok_or_else(|| fill_err(format!("unknown day {lowered:?}")))?;
            repl.insert("dow".into(), dow.to_owned());
        } else {
            repl.insert("dow".into(), "*".into());
        }
    }
    if sched.contains("{interval_min}") {
        let iv = resolved
            .get("interval_min")
            .map(|v| v.trim().to_owned())
            .unwrap_or_default();
        let valid = !iv.is_empty()
            && iv.chars().all(|c| c.is_ascii_digit())
            && iv.parse::<i64>().is_ok_and(|n| n > 0);
        if !valid {
            return Err(fill_err(format!(
                "invalid interval {iv:?} — minutes as a positive integer"
            )));
        }
        repl.insert("interval_min".into(), iv);
    }
    // Remaining {slot} placeholders fill verbatim from resolved values.
    for name in template_placeholders(sched) {
        if !repl.contains_key(&name)
            && let Some(v) = resolved.get(&name)
        {
            repl.insert(name, v.clone());
        }
    }
    format_template(sched, &repl, "schedule template")
}

/// Validate `values` against `bp` and return the create-job spec
/// (upstream `fill_blueprint`): unknown slots rejected, defaults
/// filled, missing required slots error, strict enums checked.
pub fn fill_blueprint(
    bp: &AutomationBlueprint,
    values: &BTreeMap<String, String>,
) -> CronResult<BlueprintSpec> {
    let known: Vec<&str> = bp.slots.iter().map(|s| s.name).collect();
    let unknown: Vec<&String> = values
        .keys()
        .filter(|k| !known.contains(&k.as_str()))
        .collect();
    if !unknown.is_empty() {
        let names: Vec<&str> = unknown.iter().map(|s| s.as_str()).collect();
        return Err(fill_err(format!(
            "unknown slot{}: {} — valid: {}",
            if names.len() > 1 { "s" } else { "" },
            names.join(", "),
            known.join(", ")
        )));
    }
    let mut resolved: BTreeMap<String, String> = BTreeMap::new();
    for slot in bp.slots {
        let raw: Option<String> = values
            .get(slot.name)
            .cloned()
            .or_else(|| slot.default.map(str::to_owned));
        let raw = match raw {
            Some(v) if !v.is_empty() => v,
            _ => {
                if slot.optional {
                    continue;
                }
                return Err(fill_err(format!(
                    "missing required value: {} ({})",
                    slot.name, slot.label
                )));
            }
        };
        if slot.kind == SlotKind::Enum
            && slot.strict
            && !slot.options.is_empty()
            && !slot.options.contains(&raw.as_str())
        {
            return Err(fill_err(format!(
                "{}={raw:?} not allowed — one of {}",
                slot.name,
                slot.options.join(", ")
            )));
        }
        resolved.insert(slot.name.to_owned(), raw);
    }
    let schedule = resolve_schedule(bp, &resolved)?;
    let prompt = format_template(bp.prompt_template, &resolved, "blueprint prompt")?;
    Ok(BlueprintSpec {
        prompt,
        schedule,
        name: bp.title.to_owned(),
        deliver: resolved
            .get("deliver")
            .cloned()
            .unwrap_or_else(|| bp.deliver_default.to_owned()),
        skills: bp.skills.iter().map(|s| (*s).to_owned()).collect(),
    })
}

/// Build the flattened `/blueprint <key> slot=val …` command string
/// (upstream `blueprint_slash_command`); text/space values quoted.
pub fn blueprint_slash_command(
    bp: &AutomationBlueprint,
    values: &BTreeMap<String, String>,
) -> String {
    let mut parts = vec![format!("/blueprint {}", bp.key)];
    for slot in bp.slots {
        let val = values
            .get(slot.name)
            .cloned()
            .or_else(|| slot.default.map(str::to_owned));
        let val = match val {
            Some(v) if !v.is_empty() => v,
            _ if slot.optional => continue,
            _ => String::new(),
        };
        let sval = if slot.kind == SlotKind::Text || val.contains(' ') {
            format!("\"{}\"", val.replace('"', "\\\""))
        } else {
            val
        };
        parts.push(format!("{}={sval}", slot.name));
    }
    parts.join(" ")
}

fn slot_default<'a>(bp: &'a AutomationBlueprint, names: &[&str]) -> Option<&'a str> {
    bp.slots
        .iter()
        .find(|s| names.contains(&s.name))
        .and_then(|s| s.default)
}

/// Short human-readable schedule description from slot defaults
/// (upstream `_humanize_schedule`).
pub fn humanize_schedule(bp: &AutomationBlueprint) -> String {
    let sched = bp.schedule_template;
    if let Some(rest) = sched.strip_prefix("*/") {
        let every = slot_default(bp, &["interval_min"])
            .unwrap_or_else(|| rest.split('/').next().unwrap_or(""));
        return format!("every {every} minutes");
    }
    if sched.contains("{interval_hours}") {
        let every = slot_default(bp, &["interval_hours"]).unwrap_or("1");
        let scope = if sched.contains("* * 1-5") {
            "weekdays, "
        } else {
            ""
        };
        return if every == "1" {
            format!("{scope}every hour")
        } else {
            format!("{scope}every {every} hours")
        };
    }
    let when = bp
        .slots
        .iter()
        .find(|s| s.kind == SlotKind::Time)
        .and_then(|s| s.default);
    if sched.contains("* * 1-5") {
        return match when {
            Some(w) => format!("weekdays at {w}"),
            None => "every weekday".to_owned(),
        };
    }
    if sched.contains("{dow}") {
        let scope = slot_default(bp, &["day", "recurrence"]).unwrap_or("");
        if !scope.is_empty()
            && let Some(w) = when
        {
            return format!("{scope} at {w}");
        }
        return match when {
            Some(w) => format!("at {w}"),
            None => "on a schedule".to_owned(),
        };
    }
    match when {
        Some(w) => format!("daily at {w}"),
        None => "on a schedule".to_owned(),
    }
}

/// Outcome of [`match_blueprint`] (upstream returns
/// `(picked, candidates)`; the no-match close list rides along here).
#[derive(Debug, Clone, PartialEq)]
pub enum BlueprintMatch {
    One(&'static AutomationBlueprint),
    Many(Vec<&'static AutomationBlueprint>),
    None { close: Vec<String> },
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur: Vec<usize> = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn ratio(a: &str, b: &str) -> f64 {
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    1.0 - (levenshtein(a, b) as f64 / max_len as f64)
}

/// Fuzzy close keys at `cutoff`, best first, at most 3 (deviation
/// from `difflib.get_close_matches`: Levenshtein ratio).
fn close_keys(query: &str, keys: &[&str], cutoff: f64) -> Vec<String> {
    let mut scored: Vec<(f64, &str)> = keys
        .iter()
        .map(|k| (ratio(query, k), *k))
        .filter(|(score, _)| *score >= cutoff)
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(b.1))
    });
    scored
        .into_iter()
        .take(3)
        .map(|(_, k)| k.to_owned())
        .collect()
}

/// Resolve a free-typed blueprint name: exact key, then prefix on key
/// (incl. the bare half of `<plugin>:<key>`) or any title word, then
/// substring in key/title/description, then fuzzy on keys
/// (upstream `match_blueprint`).
pub fn match_blueprint(query: &str, catalog: &'static [AutomationBlueprint]) -> BlueprintMatch {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return BlueprintMatch::None { close: Vec::new() };
    }
    let pick = |candidates: Vec<&'static AutomationBlueprint>| -> Option<BlueprintMatch> {
        match candidates.len() {
            1 => Some(BlueprintMatch::One(candidates[0])),
            0 => None,
            _ => Some(BlueprintMatch::Many(candidates)),
        }
    };
    let keys: Vec<&str> = catalog.iter().map(|bp| bp.key).collect();
    if let Some(exact) = catalog.iter().find(|bp| bp.key.to_lowercase() == q) {
        return BlueprintMatch::One(exact);
    }
    let prefix_hits: Vec<&AutomationBlueprint> = catalog
        .iter()
        .filter(|bp| {
            let key = bp.key.to_lowercase();
            let bare = key.rsplit(':').next().unwrap_or(&key);
            key.starts_with(&q)
                || bare.starts_with(&q)
                || bp
                    .title
                    .split_whitespace()
                    .any(|w| w.to_lowercase().starts_with(&q))
        })
        .collect();
    if let Some(found) = pick(prefix_hits) {
        return found;
    }
    let substring_hits: Vec<&AutomationBlueprint> = catalog
        .iter()
        .filter(|bp| {
            bp.key.to_lowercase().contains(&q)
                || bp.title.to_lowercase().contains(&q)
                || bp.description.to_lowercase().contains(&q)
        })
        .collect();
    if let Some(found) = pick(substring_hits) {
        return found;
    }
    let close = close_keys(&q, &keys, 0.6);
    if close.len() == 1
        && let Some(bp) = catalog.iter().find(|bp| bp.key == close[0])
    {
        return BlueprintMatch::One(bp);
    }
    if !close.is_empty() {
        let candidates: Vec<&AutomationBlueprint> = close
            .iter()
            .filter_map(|k| catalog.iter().find(|bp| bp.key == k.as_str()))
            .collect();
        if !candidates.is_empty() {
            return BlueprintMatch::Many(candidates);
        }
    }
    BlueprintMatch::None {
        close: close_keys(&q, &keys, 0.4),
    }
}

/// The catalog entries (builtins only — see module scope notes).
pub fn list_blueprints() -> &'static [AutomationBlueprint] {
    crate::blueprint_catalog::CATALOG
}

/// Exact-key lookup (upstream `get_blueprint` builtin path; plugin
/// `<plugin>:<key>` lookups cannot occur — no plugin registry).
pub fn get_blueprint(key: &str) -> Option<&'static AutomationBlueprint> {
    crate::blueprint_catalog::CATALOG
        .iter()
        .find(|bp| bp.key == key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blueprint_catalog::CATALOG;

    fn bp(key: &str) -> &'static AutomationBlueprint {
        CATALOG.iter().find(|b| b.key == key).expect("catalog key")
    }

    fn vals(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn fill_time_and_dow_render_without_leading_zeros() {
        let spec = fill_blueprint(bp("morning-brief"), &vals(&[("time", "08:00")])).expect("fill");
        assert_eq!(spec.schedule, "0 8 * * *");
        let spec = fill_blueprint(bp("workday-start"), &vals(&[("time", "9:05")])).expect("fill");
        assert_eq!(spec.schedule, "5 9 * * 1-5");
        // Day enum -> dow.
        let spec = fill_blueprint(
            bp("weekly-review"),
            &vals(&[("day", "monday"), ("time", "18:30")]),
        )
        .expect("fill");
        assert_eq!(spec.schedule, "30 18 * * 1");
        // Recurrence preset -> dow.
        let spec = fill_blueprint(bp("custom-reminder"), &vals(&[("recurrence", "weekends")]))
            .expect("fill");
        assert_eq!(spec.schedule, "0 14 * * 0,6");
    }

    #[test]
    fn fill_interval_min_and_verbatim_enum_slots() {
        let spec = fill_blueprint(
            bp("important-mail"),
            &vals(&[("interval_min", "15"), ("criteria", "urgent only")]),
        )
        .expect("fill");
        assert_eq!(spec.schedule, "*/15 * * * *");
        assert!(spec.prompt.contains("urgent only"), "{}", spec.prompt);
        assert_eq!(spec.skills, vec!["email-inbox-triage".to_owned()]);
        let spec = fill_blueprint(bp("hydration-move"), &vals(&[])).expect("fill");
        assert_eq!(spec.schedule, "0 9-17/1 * * 1-5");
        let spec = fill_blueprint(bp("price-watch"), &vals(&[("interval_h", "12")])).expect("fill");
        assert_eq!(spec.schedule, "0 */12 * * *");
    }

    #[test]
    fn fill_validation_errors() {
        // Unknown slot names the valid set.
        let err =
            fill_blueprint(bp("morning-brief"), &vals(&[("tiem", "07:15")])).expect_err("unknown");
        assert!(err.to_string().contains("unknown slot"), "{err}");
        assert!(err.to_string().contains("time"), "{err}");
        // Invalid times.
        for bad in ["24:00", "9:5", "noon", "08:60"] {
            let err =
                fill_blueprint(bp("morning-brief"), &vals(&[("time", bad)])).expect_err("time");
            assert!(err.to_string().contains("invalid time"), "{bad}: {err}");
        }
        // Strict enum rejects; deliver (strict=false) accepts any platform.
        let err = fill_blueprint(bp("important-mail"), &vals(&[("interval_min", "45")]))
            .expect_err("enum");
        assert!(err.to_string().contains("not allowed"), "{err}");
        let spec = fill_blueprint(bp("morning-brief"), &vals(&[("deliver", "telegram")]))
            .expect("deliver free");
        assert_eq!(spec.deliver, "telegram");
        // Unknown recurrence / day errors.
        let err = fill_blueprint(bp("custom-reminder"), &vals(&[("recurrence", "fridays")]))
            .expect_err("recurrence");
        assert!(err.to_string().contains("unknown recurrence"), "{err}");
        let err = fill_blueprint(bp("meal-plan"), &vals(&[("diet", "keto")])).expect_err("diet");
        assert!(err.to_string().contains("not allowed"), "{err}");
    }

    #[test]
    fn full_catalog_fills_with_defaults_except_upstream_recurrence_bug() {
        // Upstream verbatim quirk: competitor-watch defaults its
        // `recurrence` slot to "monday", which is not a
        // WEEKDAY_PRESETS key, so upstream fill({}) raises too.
        // Ported faithfully; supplying a valid preset fills fine.
        for entry in CATALOG {
            let result = fill_blueprint(entry, &BTreeMap::new());
            if entry.key == "competitor-watch" {
                let err = result.expect_err("upstream bug");
                assert!(err.to_string().contains("unknown recurrence"), "{err}");
                let fixed = fill_blueprint(entry, &vals(&[("recurrence", "weekdays")]))
                    .expect("fixed fill");
                assert_eq!(fixed.schedule, "0 9 * * 1-5");
            } else {
                let spec =
                    result.unwrap_or_else(|e| panic!("{} defaults must fill: {e}", entry.key));
                assert!(!spec.prompt.trim().is_empty(), "{}", entry.key);
                assert!(
                    crate::schedule::parse_schedule_str(
                        &spec.schedule,
                        &jiff::tz::TimeZone::UTC,
                        &"2026-01-01T00:00:00+00:00[UTC]".parse().expect("now")
                    )
                    .is_ok(),
                    "{} schedule {:?} must parse",
                    entry.key,
                    spec.schedule
                );
            }
        }
    }

    #[test]
    fn slash_command_quoting_and_match_passes() {
        let cmd = blueprint_slash_command(bp("custom-reminder"), &vals(&[("what", "stretch now")]));
        assert!(cmd.starts_with("/blueprint custom-reminder "), "{cmd}");
        assert!(cmd.contains("what=\"stretch now\""), "{cmd}");
        assert!(
            matches!(match_blueprint("morning-brief", CATALOG), BlueprintMatch::One(b) if b.key == "morning-brief")
        );
        assert!(
            matches!(match_blueprint("morn", CATALOG), BlueprintMatch::One(b) if b.key == "morning-brief")
        );
        assert!(
            matches!(match_blueprint("gratitude", CATALOG), BlueprintMatch::One(b) if b.key == "gratitude-journal")
        );
        match match_blueprint("watch", CATALOG) {
            BlueprintMatch::Many(cands) => {
                let keys: Vec<&str> = cands.iter().map(|b| b.key).collect();
                assert!(
                    keys.contains(&"price-watch") && keys.contains(&"competitor-watch"),
                    "{keys:?}"
                );
            }
            other => panic!("expected many, got {other:?}"),
        }
        match match_blueprint("mornng-brief", CATALOG) {
            BlueprintMatch::One(b) => assert_eq!(b.key, "morning-brief"),
            other => panic!("expected fuzzy one, got {other:?}"),
        }
        assert!(matches!(
            match_blueprint("zzzzzz", CATALOG),
            BlueprintMatch::None { .. }
        ));
        assert!(matches!(
            match_blueprint("", CATALOG),
            BlueprintMatch::None { .. }
        ));
    }

    #[test]
    fn humanize_covers_template_kinds() {
        assert_eq!(humanize_schedule(bp("important-mail")), "every 30 minutes");
        assert_eq!(
            humanize_schedule(bp("hydration-move")),
            "weekdays, every hour"
        );
        assert_eq!(humanize_schedule(bp("workday-start")), "weekdays at 09:00");
        assert_eq!(humanize_schedule(bp("morning-brief")), "daily at 08:00");
        assert_eq!(
            humanize_schedule(bp("custom-reminder")),
            "everyday at 14:00"
        );
    }
}
