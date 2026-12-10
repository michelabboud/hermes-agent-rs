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
//! A Rust home has no older Python (`hermes dashboard` / `hermes
//! serve`) backends to move, so this always answers Python's honest
//! nothing-to-do plan: empty `BackendPlan`
//! (`gateway_migrate_backends_plan.py:73`, `nothing_to_do` at `:105`
//! with no candidates, unsupported or blockers), whose `exit_code()`
//! (`:149`) is `EXIT_OK = 0` (`:22`) and whose `plan_token`
//! (`gateway_migrate_backends_apply.py:1595`) is `None`. `found` is
//! `false` (`_plan_view:264`) and `run` is the no-manifest status
//! (`state: "none"`, `started_at: 0.0`, `finished_at`/`reason` null),
//! so the SPA's `cardVisible` (`backend-migration.ts:142`) hides the
//! card. The mutating apply/restore/status siblings stay out of
//! scope.

use std::path::PathBuf;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

/// Python `EXIT_OK`: `BackendPlan.exit_code()` with no blockers and
/// no unsupported backends (`gateway_migrate_backends_plan.py:22,149`).
const EXIT_OK: i32 = 0;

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
            let home = profile_home(state, Some(&name))?;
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

/// `GET /api/gateway/migrate/backends/plan` — the dry-run body
/// (`backend_migration.py:604`) with the nothing-to-do plan a Rust
/// home honestly has. Query flags `address`, `keep_webapp_address`
/// and `force_interrupt` are accepted as Python accepts them; they
/// cannot change an empty plan.
pub async fn get_backends_plan(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (profile, home) = match resolve(&state, &uri) {
        Ok(resolved) => resolved,
        Err(resp) => return resp,
    };
    let home_str = home.to_string_lossy().into_owned();
    // `BackendPlan.to_dict()` (`gateway_migrate_backends_plan.py:160`)
    // for an empty plan, through `_plan_view` (`backend_migration.py:248`):
    // `old_backend` filtered to `_BACKEND_FIELDS` is null, `unsupported`
    // is empty, `text` is `format_plan(dry_run=True)` (`:1332`, the
    // nothing-to-do lines), `expect_token` is `plan_token` (null: no
    // `rec`), `found` is false (no candidates or unsupported).
    let plan = json!({
        "home": home_str,
        "old_backend": Value::Null,
        "old_address": Value::Null,
        "new_address": Value::Null,
        "keep_webapp_address": false,
        "copy_env_keys": [],
        "generate_secret": false,
        "public_url": Value::Null,
        "auth_before": Value::Null,
        "gateway": {},
        "linger": Value::Null,
        "webapp_bundle_missing": Value::Null,
        "running_turns": Value::Null,
        "blockers": [],
        "forceable_blockers": [],
        "takes_over": [],
        "unsupported": [],
        "notices": [],
        "nothing_to_do": true,
        "steps": [],
        "text": [
            "Backend migration plan (dry run — nothing changed)",
            format!("  {:<15}{}", "home:", home_str),
            "  ✓ No old backend (hermes dashboard / serve) serves this home: nothing to migrate.",
        ],
        "expect_token": Value::Null,
        "found": false,
    });
    // `status_payload` with no manifest (`gateway_migrate_backends_apply.py:1498`)
    // through `_run_view` (`backend_migration.py:310`): the `none`
    // status plus `reason: null`.
    let run = json!({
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
    Json(json!({
        "applied": false,
        "dry_run": true,
        "exit_code": EXIT_OK,
        "plan": plan,
        "report": [],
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
