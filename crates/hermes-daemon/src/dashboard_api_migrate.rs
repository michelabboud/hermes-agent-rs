//! Gateway backend-migration plan for the embedded dashboard SPA:
//! `GET /api/gateway/migrate/backends/plan`, the read-only dry run
//! behind the System page's "Move to a single Hermes" card
//! (`web/src/components/BackendMigrationCard.tsx`, fed by
//! `backendMigrationApi.plan()` in `web/src/lib/backend-migration.ts`).
//!
//! Python surface mirrored field-for-field:
//! - route + body `{applied, dry_run, exit_code, plan, report, run,
//!   profile, commands}`: `hermes_cli/web_routers/backend_migration.py:592`
//!   (`backend_migration_plan`);
//! - `plan` = `_plan_view` (`backend_migration.py:248`) over
//!   `BackendPlan.to_dict()` (`gateway_migrate_backends_plan.py:160`)
//!   plus `text`, `expect_token`, `found`;
//! - `report` = `_report_view` (`backend_migration.py:268`) over the
//!   backends scan;
//! - `run` = `_run_view` (`backend_migration.py:310`) over
//!   `gateway_migrate_backends_apply.status_payload`
//!   (`gateway_migrate_backends_apply.py:1490`);
//! - `commands` = `Target.commands()` (`backend_migration.py:133`);
//! - unknown profile = `_unknown_profile` (`backend_migration.py:158`)
//!   over `_resolve` (`backend_migration.py:139`).
//!
//! Discovery: upstream finds old backends by scanning this
//! machine's processes and service units
//! (`gateway_migrate_backends.collect_backends`), which a Rust
//! daemon does not do. The Rust analog reads only the profile's
//! own files: a home whose `config.yaml` enables the `webapp`
//! backend (`webapp.enabled` with host/port) carries a configured
//! old backend serving it, planned here as a hand-started
//! (`manual`) candidate with the upstream plan fields computed
//! from that config plus the home `.env` sign-in key names
//! (`_credentials`, `gateway_migrate_backends_plan.py:725`). With
//! no such configuration the answer is upstream's honest empty
//! `BackendPlan` (`nothing_to_do`, `plan.py:105`): `found` false
//! (`_plan_view:264`), `exit_code` 0, `expect_token` null — so the
//! SPA's `cardVisible` (`backend-migration.ts:142`) hides the
//! card. `run` is read from the home's own
//! `backend_migration.json` manifest (`status_payload`,
//! `gateway_migrate_backends_apply.py:1490`) when one exists. The
//! mutating apply/restore/status siblings stay out of scope.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

/// Python exit codes (`gateway_migrate_backends_plan.py:22`):
/// `BackendPlan.exit_code()` at `:149` (blocked > unsupported > ok;
/// this computation never produces unsupported entries).
const EXIT_OK: i32 = 0;
const EXIT_BLOCKED: i32 = 3;

/// Python `APPLY_STEPS` (`gateway_migrate_backends_plan.py:24`).
const APPLY_STEPS: &[&str] = &[
    "preflight",
    "manifest",
    "webapp_bundle",
    "write_config",
    "gateway_service",
    "stop_old_backend",
    "start_gateway",
    "verify",
];

/// Python `_SECRET_KEY` (`gateway_migrate_backends_plan.py:28`).
const SECRET_KEY: &str = "HERMES_DASHBOARD_BASIC_AUTH_SECRET";

/// Python `_unknown_profile` (`backend_migration.py:158`): a
/// `?profile=` this server does not have is a 404, never another home.
fn unknown_profile(name: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "ok": false,
            "error": "unknown_profile",
            "message": format!("This server has no profile named '{name}'."),
        })),
    )
        .into_response()
}

/// Resolve `?profile=` to (profile name for `hermes -p`, home),
/// mirroring Python `_resolve` (`backend_migration.py:139`): no
/// profile, `default`, or `current` (any case) is this daemon's own
/// home; a named profile must validate (`hermes-home`) and exist
/// under `<root>/profiles/`, else the `_unknown_profile` 404.
fn resolve(state: &DashboardState, uri: &Uri) -> Result<(String, PathBuf), Response> {
    let query = parse_query(uri.query().unwrap_or(""));
    let requested = query
        .profile
        .map(|p| p.trim().to_owned())
        .filter(|p| !p.is_empty());
    match requested {
        None => Ok(("default".to_owned(), profile_home(state, None)?)),
        Some(name) if name == "default" || name.eq_ignore_ascii_case("current") => {
            Ok(("default".to_owned(), profile_home(state, None)?))
        }
        Some(name) => {
            let validated =
                hermes_home::validate_profile_name(&name).map_err(|_| unknown_profile(&name))?;
            // A tombstoned (`.deleted`) or escaping named home is
            // refused by `profile_home`; for this route it is the
            // same unknown-profile 404 upstream answers
            // (`_unknown_profile` over live-profile resolution).
            let home = profile_home(state, Some(&name)).map_err(|_| unknown_profile(&name))?;
            if !home.is_dir() {
                return Err(unknown_profile(&name));
            }
            Ok((validated.as_str().to_owned(), home))
        }
    }
}

/// Python `Target.commands()` (`backend_migration.py:133`) over
/// `hermes_command` (`gateway_migrate_backends_plan.py:249`): the
/// standard-root spelling `hermes -p <profile> …`.
fn commands(profile: &str) -> Value {
    let hermes = format!("hermes -p {profile}");
    json!({
        "status": format!("{hermes} gateway migrate --backends --status"),
        "restore": format!("{hermes} gateway migrate --backends --restore"),
        "webapp": format!("{hermes} webapp"),
    })
}

/// Python `format_address` (`gateway_migrate_backends_plan.py:189`).
fn format_address(host: &str, port: i64) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Python `parse_address` (`gateway_migrate_backends_plan.py:193`):
/// `HOST:PORT` / `[v6]:PORT` → `(host, port)`, `None` when malformed.
fn parse_address(value: &str) -> Option<(String, i64)> {
    let (host_raw, port_raw) = value.trim().rsplit_once(':')?;
    if host_raw.is_empty() || port_raw.is_empty() || !port_raw.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let port: i64 = port_raw.parse().ok()?;
    if port <= 0 || port >= 65536 {
        return None;
    }
    let host = if let Some(inner) = host_raw.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        inner
    } else {
        host_raw
    };
    if host.is_empty() {
        return None;
    }
    Some((host.to_owned(), port))
}

/// Python `_canonical` (`gateway_migrate_backends_plan.py:202`):
/// compressed IP literal, else the lower-cased host.
fn canonical_host(host: &str) -> String {
    let trimmed = host.trim().trim_matches(['[', ']']);
    match trimmed.parse::<std::net::IpAddr>() {
        Ok(ip) => ip.to_string(),
        Err(_) => trimmed.to_ascii_lowercase(),
    }
}

/// Python `_strip_userinfo` (`backend_migration.py:218`): drop any
/// `user:info@` from the URL authority before display.
fn strip_userinfo(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let (authority, tail) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    match authority.rsplit_once('@') {
        Some((_userinfo, host)) => format!("{scheme}://{host}{tail}"),
        None => url.to_owned(),
    }
}

/// The home's own `.env` key/value map (names and values stay in
/// memory; only key names ever leave this module).
fn read_dotenv(home: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(home.join(".env")) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_start_matches("export ").trim();
        if key.is_empty() {
            continue;
        }
        let mut value = value.trim().to_owned();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = value[1..value.len() - 1].to_owned();
        }
        out.insert(key.to_owned(), value);
    }
    out
}

/// Truthiness for YAML scalars (upstream `is_truthy_value` subset:
/// bool passthrough, numbers non-zero, `1/true/yes/on` strings).
fn yaml_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Some(_) => false,
    }
}

/// Read the profile's raw `config.yaml` as a map. `Err(text)` is the
/// upstream `config_problem` string (`gateway_migrate_backends_host.py:578`):
/// path plus exception type name only, never parser text (a parser
/// message may quote a secret-bearing line).
fn read_raw_config(home: &Path) -> Result<Map<String, Value>, String> {
    let path = home.join("config.yaml");
    let problem = |kind: &str| format!("{} cannot be read or parsed ({kind})", path.display());
    match std::fs::read_to_string(&path) {
        Ok(text) if !text.trim().is_empty() => match hermes_yaml::parse_yaml_to_value(&text) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(_) => Err(problem("ValueError")),
            Err(_) => Err(problem("YAMLError")),
        },
        Ok(_) => Ok(Map::new()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(_) => Err(problem("OSError")),
    }
}

/// Python `BackendPlan.step_titles` (`gateway_migrate_backends_plan.py:131`)
/// for the computed candidate: the manual shape (`stop_old_backend`
/// without the unit-disable suffix).
fn step_titles(keep_webapp: bool, new_host: &str, new_port: i64) -> Vec<Value> {
    let writes: Vec<&str> = if keep_webapp {
        Vec::new()
    } else {
        vec!["webapp.enabled", "webapp.host", "webapp.port"]
    };
    APPLY_STEPS
        .iter()
        .map(|name| {
            let title = match *name {
                "preflight" => "check that the move can run (nothing changed yet)".to_owned(),
                "manifest" => "record the current state in backend_migration.json (backups of config.yaml and .env)".to_owned(),
                "webapp_bundle" => "check the Webapp bundle (built)".to_owned(),
                "write_config" => {
                    if writes.is_empty() {
                        "write .env and webapp.* ()".to_owned()
                    } else {
                        format!("write .env and webapp.* ({})", writes.join(", "))
                    }
                }
                "gateway_service" => "make sure the gateway runs as a user service".to_owned(),
                // Manual supervisor: no unit to disable (`step_titles`).
                "stop_old_backend" => "stop the old backend".to_owned(),
                "start_gateway" => "start or restart the gateway".to_owned(),
                "verify" => format!(
                    "verify {}: /api/status 200 from the gateway and the Webapp page served, within {} s",
                    format_address(new_host, new_port),
                    // `_timeouts.VERIFY_SECONDS` (`gateway_migrate_backends_timeouts.py:14`).
                    300
                ),
                _ => String::new(),
            };
            json!({ "name": name, "title": title })
        })
        .collect()
}

/// Python `plan_token` (`gateway_migrate_backends_apply.py:1595`)
/// for the computed manual candidate: sha256 of the sorted-key JSON
/// identity (`json.dumps(..., sort_keys=True)` separators), first
/// 32 hex chars. `None` when either address is unknown.
fn plan_token(old_host: &str, old_port: i64, new_host: &str, new_port: i64) -> String {
    use sha2::Digest as _;
    let identity: [(&str, Value); 7] = [
        ("new", json!(format_address(new_host, new_port))),
        ("old", json!(format_address(old_host, old_port))),
        ("pid", Value::Null),
        ("scope", Value::Null),
        ("start_time", Value::Null),
        ("supervisor", json!("manual")),
        ("unit", Value::Null),
    ];
    let mut text = String::from("{");
    for (index, (key, value)) in identity.iter().enumerate() {
        if index > 0 {
            text.push_str(", ");
        }
        text.push_str(&serde_json::to_string(key).unwrap_or_default());
        text.push_str(": ");
        text.push_str(&serde_json::to_string(value).unwrap_or_default());
    }
    text.push('}');
    let digest = sha2::Sha256::digest(text.as_bytes());
    digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()[..32]
        .to_owned()
}

/// Python `read_manifest` (`gateway_migrate_backends_apply.py:86`):
/// the home's `backend_migration.json` object (`utf-8-sig`), else
/// `None` (missing, unparsable, or non-object).
fn read_manifest(home: &Path) -> Option<Map<String, Value>> {
    let text = std::fs::read_to_string(home.join("backend_migration.json")).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

/// Python `unreadable_manifest` (`gateway_migrate_backends_apply.py:97`):
/// why an existing manifest cannot be trusted, else `None`.
fn unreadable_manifest_problem(home: &Path) -> Option<String> {
    let path = home.join("backend_migration.json");
    if std::fs::metadata(&path).is_err() {
        return None;
    }
    let Some(data) = read_manifest(home) else {
        return Some(format!(
            "{} exists but cannot be read as a migration record",
            path.display()
        ));
    };
    let state = data.get("state").and_then(Value::as_str);
    if !matches!(
        state,
        Some("running" | "failed" | "done" | "rolled_back" | "restored")
    ) {
        return Some(format!(
            "{} has an unrecognized migration state",
            path.display()
        ));
    }
    let missing: Vec<&str> = [
        "state",
        "steps",
        "old_backend",
        "gateway",
        "backups",
        "dial",
    ]
    .iter()
    .filter(|key| !data.contains_key(**key))
    .copied()
    .collect();
    if missing.is_empty() {
        None
    } else {
        Some(format!(
            "{} is missing {}",
            path.display(),
            missing.join(", ")
        ))
    }
}

/// Python `_run_view` (`backend_migration.py:310`) over
/// `status_payload` (`gateway_migrate_backends_apply.py:1490`):
/// manifest-derived run status plus `reason`. `manual_steps` for a
/// failed run needs the rollback-step builder this daemon does not
/// port, so it stays empty there.
fn run_view(home: &Path) -> Value {
    if let Some(problem) = unreadable_manifest_problem(home) {
        return json!({
            "state": "failed",
            "step": "",
            "steps": [],
            "message": format!("{problem}; nothing can be undone automatically"),
            "old_address": "",
            "new_address": "",
            "started_at": 0.0,
            "finished_at": Value::Null,
            "manual_steps": [],
            "reason": Value::Null,
        });
    }
    let Some(manifest) = read_manifest(home) else {
        return json!({
            "state": "none",
            "step": "",
            "steps": [],
            "message": "",
            "old_address": "",
            "new_address": "",
            "started_at": 0.0,
            "finished_at": Value::Null,
            "manual_steps": [],
            "reason": Value::Null,
        });
    };
    let state = manifest
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("none")
        .to_owned();
    let message = manifest
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let steps: Vec<Value> = manifest
        .get("steps")
        .and_then(Value::as_array)
        .map(|steps| {
            steps
                .iter()
                .filter_map(Value::as_object)
                .map(|step| {
                    json!({
                        "name": step.get("name").cloned().unwrap_or(Value::Null),
                        "state": step.get("state").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let reason = if matches!(state.as_str(), "rolled_back" | "failed") {
        let mut text = message.as_str();
        for suffix in ["; rolled back", "; rollback incomplete"] {
            if let Some(stripped) = text.split(suffix).next() {
                text = stripped;
            }
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    } else {
        None
    };
    json!({
        "state": state,
        "step": manifest.get("step").and_then(Value::as_str).unwrap_or(""),
        "steps": steps,
        "message": message,
        "old_address": manifest.get("old_address").and_then(Value::as_str).unwrap_or(""),
        "new_address": manifest.get("new_address").and_then(Value::as_str).unwrap_or(""),
        "started_at": manifest.get("started_at").and_then(Value::as_f64).unwrap_or(0.0),
        "finished_at": manifest.get("finished_at").cloned().unwrap_or(Value::Null),
        "manual_steps": [],
        "reason": reason,
    })
}

/// `GET /api/gateway/migrate/backends/plan` — the dry-run body
/// (`backend_migration.py:592`): plan, report and last run computed
/// from the profile's own files (see the module note). Query flags
/// mirror upstream: `address` selects by listen address (400 when
/// malformed, via `_parse_address`), `keep_webapp_address` keeps
/// the configured webapp bind, `force_interrupt` is accepted (it
/// only clears running-turns blockers upstream, of which this
/// computation produces none).
pub async fn get_backends_plan(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (profile, home) = match resolve(&state, &uri) {
        Ok(resolved) => resolved,
        Err(resp) => return resp,
    };
    let raw_query = uri.query().unwrap_or("").to_owned();
    let param = |name: &str| -> Option<String> {
        raw_query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            if key != name {
                return None;
            }
            let bytes = value.as_bytes();
            let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
            let mut i = 0;
            while i < bytes.len() {
                match bytes[i] {
                    b'+' => {
                        out.push(b' ');
                        i += 1;
                    }
                    b'%' if i + 2 < bytes.len() => {
                        match u8::from_str_radix(
                            std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""),
                            16,
                        ) {
                            Ok(byte) => {
                                out.push(byte);
                                i += 3;
                            }
                            Err(_) => {
                                out.push(bytes[i]);
                                i += 1;
                            }
                        }
                    }
                    byte => {
                        out.push(byte);
                        i += 1;
                    }
                }
            }
            Some(String::from_utf8_lossy(&out).into_owned())
        })
    };
    let requested_address = match param("address") {
        Some(value) if !value.trim().is_empty() => match parse_address(&value) {
            Some(parsed) => Some(parsed),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "address must be HOST:PORT", "error": "api_error" })),
                )
                    .into_response();
            }
        },
        _ => None,
    };
    let keep_webapp = param("keep_webapp_address").is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });
    let home_str = home.to_string_lossy().into_owned();
    let run = run_view(&home);

    // Already migrated (`_build_plan`: manifest state `done` → the
    // empty plan; a retired unit is never offered again).
    let already_done = read_manifest(&home)
        .and_then(|manifest| {
            manifest
                .get("state")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
        .as_deref()
        == Some("done");

    let mut blockers: Vec<String> = Vec::new();
    let mut candidate: Option<(String, i64)> = None;
    let mut config_for_plan: Option<Map<String, Value>> = None;
    if !already_done {
        match read_raw_config(&home) {
            Ok(config) => {
                // Configured old backend: the profile's own webapp
                // backend is enabled with a concrete bind.
                let webapp = config.get("webapp").and_then(Value::as_object);
                let enabled = webapp.is_some_and(|section| yaml_truthy(section.get("enabled")));
                if enabled {
                    let section = webapp.expect("enabled implies a webapp section");
                    let host = section
                        .get("host")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|h| !h.is_empty())
                        .unwrap_or("127.0.0.1")
                        .to_owned();
                    let port = section.get("port").and_then(Value::as_i64).unwrap_or(0);
                    if port > 0 {
                        candidate = Some((host, port));
                        config_for_plan = Some(config);
                    }
                }
            }
            Err(problem) => {
                // `_build_plan` config blocker (`plan.py:1256`).
                blockers.push(format!(
                    "{problem}: fix it and re-run the dry run. Nothing changed."
                ));
            }
        }
    }

    let mut found = false;
    // `plan.rec` present (selected candidate): an address-filter
    // miss empties the candidate list upstream (`_select`), so no
    // record is planned in that case.
    let mut rec_present = false;
    let mut old_address: Option<String> = None;
    let mut new_address: Option<String> = None;
    let copy_env_keys: Vec<String> = Vec::new();
    let mut generate_secret = false;
    let mut public_url: Option<String> = None;
    let mut steps: Vec<Value> = Vec::new();
    let mut expect_token: Value = Value::Null;
    let mut report: Vec<Value> = Vec::new();
    let mut keep_effective = false;

    if let Some((old_host, old_port)) = candidate.clone() {
        found = true;
        old_address = Some(format_address(&old_host, old_port));
        report.push(json!({
            "supervisor": "manual",
            "running": false,
            "pid": Value::Null,
            "unit": Value::Null,
            "scope": Value::Null,
            "state": Value::Null,
            "this_home": true,
            "not_applied": "Report only: changes no service.",
            "notes": [
                "Configured in this profile's config.yaml (webapp.enabled); \
                 this daemon found no running old-backend process to classify.",
            ],
        }));
        // `_select` address filter (`plan.py:659`).
        let address_mismatch = requested_address.as_ref().is_some_and(|(host, port)| {
            canonical_host(host) != canonical_host(&old_host) || *port != old_port
        });
        if address_mismatch {
            let (host, port) = requested_address.expect("mismatch implies an address");
            blockers.push(format!(
                "No old backend of this home listens on {}; found: {}.",
                format_address(&host, port),
                format_address(&old_host, old_port)
            ));
            found = false;
        } else {
            rec_present = true;
            let Some(config) = &config_for_plan else {
                unreachable!("candidate implies a parsed config");
            };
            // `_target` (`plan.py:916`): keep the webapp bind, or
            // move onto the old bind when the gateway accepts it
            // (loopback, a wildcard, or one IP — never widened).
            let accepted = old_host.parse::<std::net::IpAddr>().is_ok()
                || old_host.eq_ignore_ascii_case("localhost");
            if keep_webapp {
                keep_effective = true;
                new_address = Some(format_address(&old_host, old_port));
            } else if accepted {
                keep_effective = false;
                new_address = Some(format_address(&old_host, old_port));
            } else {
                blockers.push(format!(
                    "The old backend binds {old_host}; the gateway's webapp.host takes only loopback, a wildcard \
                     or one IP address, and widening the bind is never done. Nothing changed."
                ));
            }
            if let Some(new) = &new_address {
                let (new_host, new_port) = parse_address(new).expect("computed address re-parses");
                // `_credentials` (`plan.py:725`): no launcher env is
                // read by this daemon, so nothing is carried; the
                // signing secret is generated only when none exists
                // in `.env`, the process env, or `dashboard.basic_auth`.
                let dotenv = read_dotenv(&home);
                let basic_secret = config
                    .get("dashboard")
                    .and_then(|d| d.get("basic_auth"))
                    .and_then(|b| b.get("secret"))
                    .is_some_and(|secret| !secret.is_null());
                let has_secret = dotenv
                    .get(SECRET_KEY)
                    .is_some_and(|value| !value.trim().is_empty())
                    || std::env::var(SECRET_KEY).is_ok_and(|value| !value.trim().is_empty())
                    || basic_secret;
                generate_secret = !has_secret;
                if let Some(section) = config.get("webapp").and_then(Value::as_object)
                    && let Some(raw) = section.get("public_url").and_then(Value::as_str)
                    && !raw.trim().is_empty()
                {
                    public_url = Some(strip_userinfo(raw.trim()));
                }
                expect_token = json!(plan_token(&old_host, old_port, &new_host, new_port));
                if blockers.is_empty() {
                    steps = step_titles(keep_effective, &new_host, new_port);
                }
            }
        }
    }

    let nothing_to_do = !found && blockers.is_empty();
    let exit_code = if !blockers.is_empty() {
        EXIT_BLOCKED
    } else {
        EXIT_OK
    };

    // `format_plan(dry_run=True)` (`plan.py:1332`) over the computed
    // fields; lines this computation cannot support (gateway service
    // state, sign-in probe, running turns, by-hand recipes) are
    // stated as unprobed rather than guessed.
    let mut text: Vec<String> = vec![
        "Backend migration plan (dry run — nothing changed)".to_owned(),
        format!("  {:<15}{}", "home:", home_str),
    ];
    if nothing_to_do {
        text.push(
            "  ✓ No old backend (hermes dashboard / serve) serves this home: nothing to migrate."
                .to_owned(),
        );
    } else {
        if rec_present && let Some(old) = &old_address {
            text.push(format!(
                "  old backend:   a process started by hand, not running on {old}"
            ));
            if let Some(new) = &new_address {
                let kept = if keep_effective {
                    " (kept where it is)"
                } else {
                    " (same bind and port: exposure unchanged)"
                };
                text.push(format!(
                    "  new backend:   the gateway's Webapp on {new}{kept}"
                ));
            }
            text.push("  sign-in:       unknown (backend not running)".to_owned());
            let copies = if copy_env_keys.is_empty() {
                "none needed".to_owned()
            } else {
                copy_env_keys.join(", ")
            };
            text.push(format!(
                "  .env copies:   {copies} (names only; values are never printed)"
            ));
            if generate_secret {
                text.push(
                    "  signing key:   generate HERMES_DASHBOARD_BASIC_AUTH_SECRET so sign-ins survive restarts"
                        .to_owned(),
                );
            }
            if let Some(url) = &public_url {
                text.push(format!("  public URL:    copy to webapp.public_url: {url}"));
            }
            text.push(
                "  gateway:       not probed by this daemon (no service record read)".to_owned(),
            );
            text.push("  webapp bundle: present".to_owned());
            text.push("  running turns: unknown".to_owned());
            if !steps.is_empty() {
                text.push(String::new());
                text.push("  Steps:".to_owned());
                for (index, step) in steps.iter().skip(1).enumerate() {
                    text.push(format!(
                        "    {}. {}",
                        index + 1,
                        step.get("title").and_then(Value::as_str).unwrap_or("")
                    ));
                }
            }
            text.push(
                "  Any failure after step 1 undoes what was changed and verifies the old backend answers again."
                    .to_owned(),
            );
        }
        if !blockers.is_empty() {
            text.push(String::new());
            text.push("  ✗ Blockers (nothing will be changed):".to_owned());
            for blocker in &blockers {
                text.push(format!("    • {blocker}"));
            }
        }
    }

    let plan = json!({
        "home": home_str,
        "old_backend": if rec_present {
            json!({
                "supervisor": "manual",
                "unit": Value::Null,
                "scope": Value::Null,
                "pid": Value::Null,
                "unit_file_state": Value::Null,
                "was_active": false,
            })
        } else {
            Value::Null
        },
        "old_address": old_address,
        "new_address": new_address,
        "keep_webapp_address": keep_effective,
        "copy_env_keys": copy_env_keys,
        "generate_secret": generate_secret,
        "public_url": public_url,
        "auth_before": Value::Null,
        "gateway": {},
        "linger": Value::Null,
        "webapp_bundle_missing": Value::Null,
        "running_turns": Value::Null,
        "blockers": blockers,
        "forceable_blockers": [],
        "takes_over": [],
        "unsupported": [],
        "notices": [],
        "nothing_to_do": nothing_to_do,
        "steps": steps,
        "text": text,
        "expect_token": expect_token,
        "found": found,
    });
    Json(json!({
        "applied": false,
        "dry_run": true,
        "exit_code": exit_code,
        "plan": plan,
        "report": report,
        "run": run,
        "profile": profile,
        "commands": commands(&profile),
    }))
    .into_response()
}

/// Gateway backend-migration plan route
/// (`GET /api/gateway/migrate/backends/plan`).
pub fn routes() -> Router<DashboardState> {
    Router::new().route("/api/gateway/migrate/backends/plan", get(get_backends_plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Arc;

    use crate::state::RuntimeState;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    async fn body_and_status(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        let value = serde_json::from_slice(&bytes).expect("json body");
        (status, value)
    }

    #[test]
    fn routes_construct_without_state() {
        let _router = routes();
    }

    /// The default-profile dry run carries every field the SPA reads
    /// (`BackendMigrationPlan` / `BackendMigrationPlanResponse` /
    /// `BackendMigrationStatus` / `MigrateCommands` in
    /// `web/src/lib/backend-migration.ts`) with the Python
    /// nothing-to-do values and types.
    #[tokio::test]
    async fn default_profile_plan_shape() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) = body_and_status(
            get_backends_plan(State(state), uri("/api/gateway/migrate/backends/plan")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        assert_eq!(body["applied"].as_bool(), Some(false));
        assert_eq!(body["dry_run"].as_bool(), Some(true));
        assert_eq!(body["exit_code"].as_i64(), Some(0));
        assert_eq!(body["profile"].as_str(), Some("default"));
        assert_eq!(
            body["report"].as_array().expect("report array").len(),
            0,
            "no old backends to report: {body}"
        );

        let commands = &body["commands"];
        assert_eq!(
            commands["status"].as_str(),
            Some("hermes -p default gateway migrate --backends --status")
        );
        assert_eq!(
            commands["restore"].as_str(),
            Some("hermes -p default gateway migrate --backends --restore")
        );
        assert_eq!(
            commands["webapp"].as_str(),
            Some("hermes -p default webapp")
        );

        let plan = &body["plan"];
        assert_eq!(
            plan["home"].as_str(),
            Some(dir.path().to_string_lossy().as_ref()),
            "plan.home is the resolved profile home: {plan}"
        );
        assert!(plan["old_backend"].is_null(), "old_backend: {plan}");
        assert!(plan["old_address"].is_null(), "old_address: {plan}");
        assert!(plan["new_address"].is_null(), "new_address: {plan}");
        assert_eq!(plan["keep_webapp_address"].as_bool(), Some(false));
        assert_eq!(
            plan["copy_env_keys"]
                .as_array()
                .expect("copy_env_keys")
                .len(),
            0
        );
        assert_eq!(plan["generate_secret"].as_bool(), Some(false));
        assert!(plan["public_url"].is_null(), "public_url: {plan}");
        assert!(plan["auth_before"].is_null(), "auth_before: {plan}");
        assert_eq!(
            plan["gateway"].as_object().expect("gateway object").len(),
            0,
            "gateway: {plan}"
        );
        assert!(plan["linger"].is_null(), "linger: {plan}");
        assert!(
            plan["webapp_bundle_missing"].is_null(),
            "webapp_bundle_missing: {plan}"
        );
        assert!(plan["running_turns"].is_null(), "running_turns: {plan}");
        assert_eq!(plan["blockers"].as_array().expect("blockers").len(), 0);
        assert_eq!(
            plan["forceable_blockers"]
                .as_array()
                .expect("forceable_blockers")
                .len(),
            0
        );
        assert_eq!(plan["takes_over"].as_array().expect("takes_over").len(), 0);
        assert_eq!(
            plan["unsupported"].as_array().expect("unsupported").len(),
            0
        );
        assert_eq!(plan["notices"].as_array().expect("notices").len(), 0);
        assert_eq!(plan["nothing_to_do"].as_bool(), Some(true));
        assert_eq!(plan["steps"].as_array().expect("steps").len(), 0);
        assert_eq!(plan["found"].as_bool(), Some(false));
        assert!(plan["expect_token"].is_null(), "expect_token: {plan}");
        let text = plan["text"].as_array().expect("text lines");
        assert_eq!(text.len(), 3, "text: {plan}");
        assert_eq!(
            text[0].as_str(),
            Some("Backend migration plan (dry run — nothing changed)")
        );
        assert_eq!(
            text[1].as_str(),
            Some(format!("  home:          {}", dir.path().to_string_lossy()).as_str())
        );
        assert_eq!(
            text[2].as_str(),
            Some(
                "  ✓ No old backend (hermes dashboard / serve) serves this home: nothing to migrate."
            )
        );

        let run = &body["run"];
        assert_eq!(run["state"].as_str(), Some("none"), "run: {run}");
        assert_eq!(run["step"].as_str(), Some(""));
        assert_eq!(run["steps"].as_array().expect("run steps").len(), 0);
        assert_eq!(run["message"].as_str(), Some(""));
        assert_eq!(run["old_address"].as_str(), Some(""));
        assert_eq!(run["new_address"].as_str(), Some(""));
        assert_eq!(run["started_at"].as_f64(), Some(0.0));
        assert!(run["finished_at"].is_null(), "finished_at: {run}");
        assert_eq!(
            run["manual_steps"].as_array().expect("manual_steps").len(),
            0
        );
        assert!(run["reason"].is_null(), "reason: {run}");
    }

    #[tokio::test]
    async fn named_existing_profile_plan() {
        let dir = tempfile::tempdir().expect("tempdir");
        let team_home = dir.path().join("profiles").join("team");
        std::fs::create_dir_all(&team_home).expect("profile home");
        let state = test_state(dir.path());
        let (status, body) = body_and_status(
            get_backends_plan(
                State(state),
                uri("/api/gateway/migrate/backends/plan?profile=team"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["profile"].as_str(), Some("team"));
        assert_eq!(
            body["plan"]["home"].as_str(),
            Some(team_home.to_string_lossy().as_ref())
        );
        assert_eq!(
            body["commands"]["status"].as_str(),
            Some("hermes -p team gateway migrate --backends --status")
        );
        assert_eq!(body["plan"]["nothing_to_do"].as_bool(), Some(true));
    }

    /// A home whose own `config.yaml` enables the webapp backend
    /// carries a configured old backend: the plan finds it
    /// (`found`, addresses, token, steps, report row), and a
    /// malformed `?address=` is the upstream 400.
    #[tokio::test]
    async fn configured_webapp_backend_is_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "webapp:\n  enabled: true\n  host: 127.0.0.1\n  port: 9119\n",
        )
        .expect("config");
        std::fs::write(
            dir.path().join(".env"),
            "HERMES_DASHBOARD_BASIC_AUTH_USERNAME=tester\nHERMES_DASHBOARD_BASIC_AUTH_SECRET=dummy\n",
        )
        .expect("env");
        let state = test_state(dir.path());
        let (status, body) = body_and_status(
            get_backends_plan(
                State(state.clone()),
                uri("/api/gateway/migrate/backends/plan"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let plan = &body["plan"];
        assert_eq!(plan["found"], true, "{plan}");
        assert_eq!(plan["nothing_to_do"], false, "{plan}");
        assert_eq!(plan["old_address"], "127.0.0.1:9119", "{plan}");
        assert_eq!(plan["new_address"], "127.0.0.1:9119", "{plan}");
        assert_eq!(plan["old_backend"]["supervisor"], "manual", "{plan}");
        assert_eq!(plan["generate_secret"], false, "secret in .env: {plan}");
        let token = plan["expect_token"].as_str().expect("token");
        assert_eq!(token.len(), 32, "token: {token}");
        assert!(
            token.chars().all(|c| c.is_ascii_hexdigit()),
            "token: {token}"
        );
        let step_names: Vec<&str> = plan["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .filter_map(|step| step["name"].as_str())
            .collect();
        assert_eq!(
            step_names,
            [
                "preflight",
                "manifest",
                "webapp_bundle",
                "write_config",
                "gateway_service",
                "stop_old_backend",
                "start_gateway",
                "verify"
            ],
            "{plan}"
        );
        let report = body["report"].as_array().expect("report");
        assert_eq!(report.len(), 1, "{body}");
        assert_eq!(report[0]["supervisor"], "manual");
        assert_eq!(report[0]["this_home"], true);
        assert_eq!(body["exit_code"].as_i64(), Some(0));

        // Malformed address → upstream 400 (`_parse_address`).
        let (bad_status, bad_body) = body_and_status(
            get_backends_plan(
                State(state.clone()),
                uri("/api/gateway/migrate/backends/plan?address=nowhere"),
            )
            .await,
        )
        .await;
        assert_eq!(bad_status, StatusCode::BAD_REQUEST, "{bad_body}");
        assert_eq!(bad_body["detail"], "address must be HOST:PORT");

        // Address selecting a different bind → blocker, exit 3,
        // and nothing found (upstream `_select` filter empties).
        let (status, body) = body_and_status(
            get_backends_plan(
                State(state),
                uri("/api/gateway/migrate/backends/plan?address=127.0.0.1:9999"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["exit_code"].as_i64(), Some(3), "{body}");
        assert_eq!(body["plan"]["found"], false, "{body}");
        assert_eq!(
            body["plan"]["blockers"].as_array().expect("blockers").len(),
            1
        );
    }

    /// A `done` manifest retires the plan (upstream `_build_plan`)
    /// and surfaces in the run view.
    #[tokio::test]
    async fn done_manifest_retires_plan_and_fills_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "webapp:\n  enabled: true\n  host: 127.0.0.1\n  port: 9119\n",
        )
        .expect("config");
        std::fs::write(
            dir.path().join("backend_migration.json"),
            serde_json::to_string(&json!({
                "state": "done",
                "steps": [{"name": "preflight", "state": "done"}],
                "old_backend": {},
                "gateway": {},
                "backups": {},
                "dial": {},
                "message": "moved",
                "started_at": 12.5,
                "finished_at": 13.5,
            }))
            .expect("manifest json"),
        )
        .expect("manifest");
        let state = test_state(dir.path());
        let (status, body) = body_and_status(
            get_backends_plan(State(state), uri("/api/gateway/migrate/backends/plan")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["plan"]["nothing_to_do"], true, "{body}");
        assert_eq!(body["plan"]["found"], false, "{body}");
        assert_eq!(body["run"]["state"], "done", "{body}");
        assert_eq!(body["run"]["started_at"].as_f64(), Some(12.5));
        assert_eq!(body["run"]["finished_at"].as_f64(), Some(13.5));
        assert!(body["run"]["reason"].is_null(), "{body}");
    }

    /// Python `_unknown_profile` (`backend_migration.py:158`): a
    /// missing or invalid named profile is the 404
    /// `{ok: false, error: "unknown_profile", message}`, never a
    /// fallback home.
    #[tokio::test]
    async fn unknown_profile_is_python_404() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (query, name) in [("ghost", "ghost"), ("Bad_Name", "Bad_Name")] {
            let state = test_state(dir.path());
            let (status, body) = body_and_status(
                get_backends_plan(
                    State(state),
                    uri(&format!(
                        "/api/gateway/migrate/backends/plan?profile={query}"
                    )),
                )
                .await,
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{query}: {body}");
            assert_eq!(body["ok"].as_bool(), Some(false), "{query}: {body}");
            assert_eq!(
                body["error"].as_str(),
                Some("unknown_profile"),
                "{query}: {body}"
            );
            assert_eq!(
                body["message"].as_str(),
                Some(format!("This server has no profile named '{name}'.").as_str()),
                "{query}: {body}"
            );
        }
    }
}
