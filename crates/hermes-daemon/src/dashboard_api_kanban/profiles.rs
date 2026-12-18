//! Profile roster and description metadata (K21): `GET /profiles` and
//! `PATCH /profiles/{profile_name}`.
//!
//! The roster lists the daemon's real profiles — the default profile
//! first, then every named profile directory under `<home>/profiles` in
//! name order — with the model and provider each profile's own
//! `config.yaml` configures, the number of skills its roots discover,
//! and the human description kept in its `profile.yaml`.
//!
//! # `profile.yaml`
//!
//! `<profile>/profile.yaml` is a YAML mapping that belongs to the
//! profile, not to this module: it carries `ui_meta`, display names and
//! other keys this module neither reads nor understands. The module owns
//! exactly two top-level keys:
//!
//! * `description` — free text shown on the board's lane header;
//! * `description_auto` — `true` when the text was machine generated,
//!   `false` when a person wrote it.
//!
//! Every write takes the profile's config write lock, re-reads the file
//! under it, changes only those two keys and publishes the result with a
//! temp-file-and-rename that keeps the file's Unix mode. A symlinked
//! `profile.yaml`, a non-regular file, malformed YAML and a document
//! that is not a mapping are all refused without touching the file. The
//! YAML adapter works on values, so comments in `profile.yaml` do not
//! survive a write; keys and values do.
//!
//! # Failure shape
//!
//! Details are fixed strings. The underlying error (a path, a parser
//! message) is logged and never sent to the client.

use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{KResult, detail, json_body, path_params};
use crate::dashboard_api::{
    DashboardState, profile_home, profile_model_provider, read_config_file, root_of, skill_roots,
};

/// Full path of the roster read.
const LIST_PATH: &str = "/api/plugins/kanban/profiles";
/// Full path of the description update.
const PROFILE_PATH: &str = "/api/plugins/kanban/profiles/{profile_name}";

/// The per-profile metadata file, directly under the profile home.
const PROFILE_META_FILE: &str = "profile.yaml";
/// Top-level key of the description text.
const DESCRIPTION_KEY: &str = "description";
/// Top-level key of the generated-text flag.
const DESCRIPTION_AUTO_KEY: &str = "description_auto";
/// The default profile's name: the daemon home itself.
const DEFAULT_PROFILE: &str = "default";
/// A name `profile_home` resolves to the daemon home. It is an alias for
/// the active profile, not a profile, so it is never listed or edited.
const CURRENT_ALIAS: &str = "current";
/// Unix mode of a `profile.yaml` this module creates. The file holds no
/// credentials; an existing file keeps whatever mode it has.
const NEW_META_FILE_MODE: u32 = 0o644;
/// Longest description accepted from a client, in characters. A lane
/// header shows a sentence or two; this bounds what a request can make
/// the daemon write to disk and every roster read parse.
const MAX_DESCRIPTION_CHARS: usize = 2000;

/// Detail for a roster that could not be built.
const LIST_FAILED_DETAIL: &str = "failed to list profiles";
/// Detail for a metadata write that could not be completed.
const UPDATE_FAILED_DETAIL: &str = "failed to update profile";
/// Detail for a profile name that is not a valid profile name.
const INVALID_NAME_DETAIL: &str = "invalid profile name";
/// Detail for a description over [`MAX_DESCRIPTION_CHARS`].
const DESCRIPTION_TOO_LONG_DETAIL: &str = "description too long";

/// One roster entry. Field names and types are the wire contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ProfileRosterRow {
    pub name: String,
    pub is_default: bool,
    /// Configured model id, `""` when none is configured.
    pub model: String,
    /// Configured provider slug, `""` when none is configured.
    pub provider: String,
    pub description: String,
    pub description_auto: bool,
    pub skill_count: usize,
}

/// The two `profile.yaml` keys this module owns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ProfileMeta {
    pub description: String,
    pub description_auto: bool,
}

/// Why `profile.yaml` could not be used as a metadata mapping.
#[derive(Debug)]
enum MetaFileError {
    Symlink,
    NotRegularFile,
    Io(std::io::Error),
    Parse(String),
    NotAMapping,
}

impl std::fmt::Display for MetaFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetaFileError::Symlink => write!(f, "{PROFILE_META_FILE} is a symlink"),
            MetaFileError::NotRegularFile => {
                write!(f, "{PROFILE_META_FILE} is not a regular file")
            }
            MetaFileError::Io(e) => write!(f, "{PROFILE_META_FILE} read: {e}"),
            MetaFileError::Parse(e) => write!(f, "{PROFILE_META_FILE} parse: {e}"),
            MetaFileError::NotAMapping => {
                write!(f, "{PROFILE_META_FILE} is not a YAML mapping")
            }
        }
    }
}

/// Load `profile.yaml` as a mapping: `None` when the file does not
/// exist, an empty mapping for an empty or comments-only file.
/// Never follows a symlink.
fn load_meta_file(path: &Path) -> Result<Option<Map<String, Value>>, MetaFileError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => return Err(MetaFileError::Symlink),
        Ok(meta) if !meta.is_file() => return Err(MetaFileError::NotRegularFile),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(MetaFileError::Io(e)),
    }
    let text = std::fs::read_to_string(path).map_err(MetaFileError::Io)?;
    match hermes_yaml::parse_yaml_to_value(&text) {
        Ok(Value::Object(map)) => Ok(Some(map)),
        Ok(Value::Null) => Ok(Some(Map::new())),
        Ok(_) => Err(MetaFileError::NotAMapping),
        Err(e) => Err(MetaFileError::Parse(e.to_string())),
    }
}

/// The metadata keys of an already-loaded mapping. A key of the wrong
/// type reads as its default.
fn meta_of(map: &Map<String, Value>) -> ProfileMeta {
    ProfileMeta {
        description: map
            .get(DESCRIPTION_KEY)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        description_auto: map
            .get(DESCRIPTION_AUTO_KEY)
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

/// Read a profile's description metadata. Never fails: a missing file
/// is the empty default, and an unusable one (symlink, malformed YAML,
/// not a mapping, unreadable) is the empty default plus a log line, so
/// one broken profile cannot hide the rest of the roster.
pub(crate) fn read_profile_meta(home: &Path) -> ProfileMeta {
    match load_meta_file(&home.join(PROFILE_META_FILE)) {
        Ok(Some(map)) => meta_of(&map),
        Ok(None) => ProfileMeta::default(),
        Err(error) => {
            eprintln!(
                "hermes-agent dashboard: kanban profile metadata unreadable in {}: {error}",
                home.display()
            );
            ProfileMeta::default()
        }
    }
}

/// Scrubbed 500 for a failed metadata write.
fn update_failed(context: &str, error: &dyn std::fmt::Display) -> Response {
    eprintln!("hermes-agent dashboard: kanban profile update failed ({context}): {error}");
    detail(StatusCode::INTERNAL_SERVER_ERROR, UPDATE_FAILED_DETAIL)
}

/// Scrubbed 500 for a roster that could not be built.
fn list_failed(context: &str, error: &dyn std::fmt::Display) -> Response {
    eprintln!("hermes-agent dashboard: kanban profile roster failed ({context}): {error}");
    detail(StatusCode::INTERNAL_SERVER_ERROR, LIST_FAILED_DETAIL)
}

/// Set (or clear) a profile's description.
///
/// Runs entirely under the profile's config write lock: read, merge
/// and publish are one step, so a concurrent writer's keys are never
/// lost. Only `description` and `description_auto` change; every other
/// key is kept, and the file keeps its mode.
///
/// * `text` is trimmed. Empty text clears both keys (and creates no
///   file when there is none).
/// * `auto` marks the text as machine generated. A person's text is
///   written with `auto = false`.
/// * `overwrite` matters for `auto` writes only: a generated text that
///   was produced while a person typed their own must not replace it,
///   so an auto write with `overwrite = false` is declined when the
///   file already holds non-empty text that is not itself generated.
///
/// Returns `Ok(true)` when the stored state now matches the request and
/// `Ok(false)` when an auto write was declined. A refusal (symlink,
/// malformed YAML, a lock that stayed contended, an I/O error) is a
/// scrubbed 500 and the file is untouched.
pub(crate) fn write_description(
    home: &Path,
    text: &str,
    auto: bool,
    overwrite: bool,
) -> KResult<bool> {
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|e| update_failed("config write lock", &e))?;
    let path = home.join(PROFILE_META_FILE);
    let existing = load_meta_file(&path).map_err(|e| update_failed("load metadata", &e))?;
    let had_file = existing.is_some();
    let mut map = existing.unwrap_or_default();

    if auto && !overwrite {
        let current = meta_of(&map);
        if !current.description.trim().is_empty() && !current.description_auto {
            return Ok(false);
        }
    }

    let text = text.trim();
    if text.is_empty() {
        let has_keys = map.contains_key(DESCRIPTION_KEY) || map.contains_key(DESCRIPTION_AUTO_KEY);
        if !had_file || !has_keys {
            return Ok(true);
        }
        map.remove(DESCRIPTION_KEY);
        map.remove(DESCRIPTION_AUTO_KEY);
    } else {
        map.insert(DESCRIPTION_KEY.to_owned(), Value::String(text.to_owned()));
        map.insert(DESCRIPTION_AUTO_KEY.to_owned(), Value::Bool(auto));
    }

    let yaml = hermes_yaml::emit_yaml(&Value::Object(map))
        .map_err(|e| update_failed("emit metadata", &e))?;
    hermes_config::atomic_write_preserving_mode(&path, yaml.as_bytes(), NEW_META_FILE_MODE)
        .map_err(|e| update_failed("publish metadata", &e))?;
    Ok(true)
}

/// The roster: the default profile, then each named profile directory
/// in name order. Reads are the dashboard's own — `profile_names` for
/// the directories, the profile's `config.yaml` for model and provider,
/// the dashboard's skill roots for the skill count — so this agrees with
/// the rest of the dashboard.
///
/// One profile's unreadable config, failed skill scan or broken
/// `profile.yaml` degrades that row to empty values (logged); it never
/// fails the roster. Directory names that are not profile names (the
/// `.deleted` tombstone folder), reserved aliases, deleted profiles and
/// profiles whose directory escapes the daemon home are not listed.
/// Only an unreadable `profiles/` directory fails the whole call.
pub(crate) fn profile_roster(state: &DashboardState) -> KResult<Vec<ProfileRosterRow>> {
    let root = root_of(state);
    match std::fs::read_dir(root.join("profiles")) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(list_failed("read profiles directory", &e)),
    }

    let mut rows = Vec::new();
    for name in crate::dashboard_api::profile_names(&root) {
        let is_default = name == DEFAULT_PROFILE;
        if !is_default
            && (name == CURRENT_ALIAS || hermes_home::validate_profile_name(&name).is_err())
        {
            continue;
        }
        let home = match profile_home(state, Some(&name)) {
            Ok(home) => home,
            Err(refusal) => {
                eprintln!(
                    "hermes-agent dashboard: kanban roster skips profile '{name}' ({})",
                    refusal.status()
                );
                continue;
            }
        };
        let config = read_config_file(&home).unwrap_or_else(|refusal| {
            eprintln!(
                "hermes-agent dashboard: kanban roster: config of '{name}' unreadable ({})",
                refusal.status()
            );
            json!({})
        });
        let (model, provider) = profile_model_provider(&config);
        let skill_count = match hermes_skills::discover_skills(&skill_roots(state, &home)) {
            Ok(report) => report.entries.len(),
            Err(e) => {
                eprintln!(
                    "hermes-agent dashboard: kanban roster: skill scan of '{name}' failed: {e}"
                );
                0
            }
        };
        let meta = read_profile_meta(&home);
        rows.push(ProfileRosterRow {
            name,
            is_default,
            model: model.unwrap_or_default(),
            provider: provider.unwrap_or_default(),
            description: meta.description,
            description_auto: meta.description_auto,
            skill_count,
        });
    }
    Ok(rows)
}

/// Run `work` off the async runtime; a panicked or cancelled task is a
/// scrubbed 500 with `failed_detail`.
async fn run_blocking<T: Send + 'static>(
    failed_detail: &'static str,
    work: impl FnOnce() -> KResult<T> + Send + 'static,
) -> KResult<T> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(join_error) => {
            eprintln!("hermes-agent dashboard: kanban profile task failed: {join_error}");
            Err(detail(StatusCode::INTERNAL_SERVER_ERROR, failed_detail))
        }
    }
}

/// `GET /profiles`: the roster. No query, no body.
async fn list_profiles(State(state): State<DashboardState>) -> Response {
    match run_blocking(LIST_FAILED_DETAIL, move || profile_roster(&state)).await {
        Ok(rows) => Json(json!({ "profiles": rows })).into_response(),
        Err(response) => response,
    }
}

/// Body of `PATCH /profiles/{profile_name}`. A missing or `null`
/// `description` clears it.
#[derive(Debug, Deserialize)]
struct PatchProfileBody {
    description: Option<String>,
}

/// The canonical form of a client-supplied profile name: trimmed and
/// ASCII-lowercased, then validated. `Err` is the finished 400.
fn normalize_profile_name(raw: &str) -> Result<String, Response> {
    let name = raw.trim().to_ascii_lowercase();
    match hermes_home::validate_profile_name(&name) {
        Ok(valid) => Ok(valid.as_str().to_owned()),
        Err(_) => Err(detail(StatusCode::BAD_REQUEST, INVALID_NAME_DETAIL)),
    }
}

fn profile_not_found(name: &str) -> Response {
    detail(StatusCode::NOT_FOUND, format!("profile '{name}' not found"))
}

/// `PATCH /profiles/{profile_name}`: set or clear the manual
/// description.
async fn patch_profile(
    State(state): State<DashboardState>,
    path: Result<AxPath<String>, PathRejection>,
    body: Result<Json<PatchProfileBody>, JsonRejection>,
) -> Response {
    let raw_name = match path_params(path) {
        Ok(name) => name,
        Err(response) => return response,
    };
    let body = match json_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let name = match normalize_profile_name(&raw_name) {
        Ok(name) => name,
        Err(response) => return response,
    };
    let description = body.description.unwrap_or_default().trim().to_owned();
    if description.chars().count() > MAX_DESCRIPTION_CHARS {
        return detail(
            StatusCode::UNPROCESSABLE_ENTITY,
            DESCRIPTION_TOO_LONG_DETAIL,
        );
    }
    if name == CURRENT_ALIAS {
        return profile_not_found(&name);
    }
    let home = match profile_home(&state, Some(&name)) {
        Ok(home) => home,
        Err(refusal) if refusal.status() == StatusCode::NOT_FOUND => {
            return profile_not_found(&name);
        }
        Err(refusal) => return refusal,
    };

    let stored = description.clone();
    let outcome = run_blocking(UPDATE_FAILED_DETAIL, move || {
        match std::fs::metadata(&home) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(WriteOutcome::ProfileMissing),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(WriteOutcome::ProfileMissing);
            }
            Err(e) => return Err(update_failed("stat profile directory", &e)),
        }
        let written = write_description(&home, &stored, false, true)?;
        Ok(if written {
            WriteOutcome::Written
        } else {
            WriteOutcome::Declined
        })
    })
    .await;
    match outcome {
        Ok(WriteOutcome::Written) => {
            Json(json!({ "ok": true, "profile": name, "description": description })).into_response()
        }
        Ok(WriteOutcome::Declined) => {
            detail(StatusCode::CONFLICT, "profile description was not updated")
        }
        Ok(WriteOutcome::ProfileMissing) => profile_not_found(&name),
        Err(response) => response,
    }
}

/// What the blocking half of the PATCH found.
enum WriteOutcome {
    /// The profile directory does not exist (or is not a directory).
    ProfileMissing,
    Written,
    /// `write_description` declined the write.
    Declined,
}

/// Every route of this group, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(LIST_PATH, get(list_profiles))
        .route(PROFILE_PATH, patch(patch_profile))
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use crate::state::RuntimeState;

    /// Fake credential that must never appear in any response.
    const FAKE_KEY: &str = "sk-FAKE-profile-env-424242";

    struct Dashboard {
        base: String,
        token: String,
        client: reqwest::Client,
    }

    impl Dashboard {
        async fn serve(home: &Path) -> Dashboard {
            let state = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
            let token = state.dashboard_session_token().to_owned();
            let app = crate::http::dashboard_router(state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Dashboard {
                base: format!("http://{addr}/api/plugins/kanban"),
                token,
                client: reqwest::Client::new(),
            }
        }

        async fn finish(request: reqwest::RequestBuilder) -> (u16, Value, String) {
            let response = request.send().await.expect("transport");
            let status = response.status().as_u16();
            let text = response.text().await.expect("body text");
            let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
            (status, body, text)
        }

        async fn get(&self, path: &str, authed: bool) -> (u16, Value, String) {
            let mut request = self.client.get(format!("{}{path}", self.base));
            if authed {
                request = request.bearer_auth(&self.token);
            }
            Self::finish(request).await
        }

        async fn patch(&self, path: &str, body: &Value) -> (u16, Value, String) {
            Self::finish(
                self.client
                    .patch(format!("{}{path}", self.base))
                    .bearer_auth(&self.token)
                    .json(body),
            )
            .await
        }
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, text).expect("write fixture");
    }

    fn read_yaml(path: &Path) -> Value {
        hermes_yaml::parse_yaml_to_value(&std::fs::read_to_string(path).expect("read yaml"))
            .expect("parse yaml")
    }

    fn row<'a>(body: &'a Value, name: &str) -> &'a Value {
        body["profiles"]
            .as_array()
            .expect("profiles array")
            .iter()
            .find(|p| p["name"] == name)
            .unwrap_or_else(|| panic!("profile {name} missing from {body}"))
    }

    /// Home with the default profile, `alpha` (model, ui_meta, one skill,
    /// an auto description) and `beta` (nothing configured).
    fn fixture() -> tempfile::TempDir {
        let home = tempfile::tempdir().expect("tempdir");
        let root = home.path();
        write(
            &root.join("config.yaml"),
            "model:\n  default: root-model\n  provider: root-provider\n",
        );
        let alpha = root.join("profiles/alpha");
        write(
            &alpha.join("config.yaml"),
            "model:\n  default: alpha-model\n  provider: alpha-provider\n",
        );
        write(&alpha.join(".env"), &format!("OPENAI_API_KEY={FAKE_KEY}\n"));
        write(
            &alpha.join("profile.yaml"),
            "display_name: Alpha\nui_meta:\n  color: blue\n  order:\n    - 1\n    - 2\n\
             description: generated words\ndescription_auto: true\n",
        );
        write(
            &alpha.join("skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: A demo skill\n---\nbody\n",
        );
        std::fs::create_dir_all(root.join("profiles/beta")).expect("beta dir");
        home
    }

    #[tokio::test]
    async fn kanban_profile_metadata_roundtrip() {
        let home = fixture();
        let root = home.path();
        let dash = Dashboard::serve(root).await;

        // ---- the mutating route needs the dashboard token ----------------
        // (Read-only GETs stay open on loopback like every other dashboard
        // roster read; the roster carries no credential material.)
        let unauthenticated = reqwest::Client::new()
            .patch(format!("{}/profiles/alpha", dash.base))
            .json(&json!({"description": "no token"}))
            .send()
            .await
            .expect("transport");
        assert_eq!(unauthenticated.status().as_u16(), 401);
        assert_eq!(
            read_yaml(&root.join("profiles/alpha/profile.yaml"))["description"],
            "generated words"
        );

        // ---- roster shows actual metadata --------------------------------
        let (status, body, text) = dash.get("/profiles", true).await;
        assert_eq!(status, 200, "{text}");
        assert!(!text.contains(FAKE_KEY), "credential leaked: {text}");
        let names: Vec<&str> = body["profiles"]
            .as_array()
            .expect("array")
            .iter()
            .map(|p| p["name"].as_str().expect("name"))
            .collect();
        assert_eq!(names, ["default", "alpha", "beta"]);
        assert_eq!(
            row(&body, "default"),
            &json!({
                "name": "default", "is_default": true,
                "model": "root-model", "provider": "root-provider",
                "description": "", "description_auto": false, "skill_count": 0,
            })
        );
        assert_eq!(
            row(&body, "alpha"),
            &json!({
                "name": "alpha", "is_default": false,
                "model": "alpha-model", "provider": "alpha-provider",
                "description": "generated words", "description_auto": true,
                "skill_count": 1,
            })
        );
        assert_eq!(
            row(&body, "beta"),
            &json!({
                "name": "beta", "is_default": false,
                "model": "", "provider": "",
                "description": "", "description_auto": false, "skill_count": 0,
            })
        );

        // ---- PATCH a manual description (trimmed, auto=false) ------------
        let profile_yaml = root.join("profiles/alpha/profile.yaml");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&profile_yaml, std::fs::Permissions::from_mode(0o640))
                .expect("chmod");
        }
        let (status, body, text) = dash
            .patch(
                "/profiles/alpha",
                &json!({"description": "  Manual words \n"}),
            )
            .await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            body,
            json!({"ok": true, "profile": "alpha", "description": "Manual words"})
        );
        let on_disk = read_yaml(&profile_yaml);
        assert_eq!(on_disk["description"], "Manual words");
        assert_eq!(on_disk["description_auto"], false);
        assert_eq!(on_disk["display_name"], "Alpha");
        assert_eq!(
            on_disk["ui_meta"],
            json!({"color": "blue", "order": [1, 2]})
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&profile_yaml)
                .expect("meta")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o640, "file mode preserved");
        }
        let (_, body, _) = dash.get("/profiles", true).await;
        assert_eq!(row(&body, "alpha")["description"], "Manual words");
        assert_eq!(row(&body, "alpha")["description_auto"], false);

        // ---- clear with null, then again with an absent key --------------
        let (status, body, _) = dash
            .patch("/profiles/alpha", &json!({"description": null}))
            .await;
        assert_eq!(status, 200);
        assert_eq!(
            body,
            json!({"ok": true, "profile": "alpha", "description": ""})
        );
        let on_disk = read_yaml(&profile_yaml);
        assert_eq!(on_disk["display_name"], "Alpha");
        assert_eq!(
            on_disk["ui_meta"],
            json!({"color": "blue", "order": [1, 2]})
        );
        assert!(on_disk.get("description").is_none(), "{on_disk}");
        let (_, body, _) = dash.get("/profiles", true).await;
        assert_eq!(row(&body, "alpha")["description"], "");
        assert_eq!(row(&body, "alpha")["description_auto"], false);

        let (status, _, _) = dash
            .patch("/profiles/alpha", &json!({"description": "again"}))
            .await;
        assert_eq!(status, 200);
        let (status, body, _) = dash.patch("/profiles/alpha", &json!({})).await;
        assert_eq!(status, 200);
        assert_eq!(body["description"], "");
        assert_eq!(read_yaml(&profile_yaml)["display_name"], "Alpha");

        // ---- a profile with no profile.yaml gets one on first write ------
        let (status, _, _) = dash
            .patch("/profiles/beta", &json!({"description": "Beta lane"}))
            .await;
        assert_eq!(status, 200);
        assert_eq!(
            read_yaml(&root.join("profiles/beta/profile.yaml")),
            json!({"description": "Beta lane", "description_auto": false})
        );
        // Clearing where nothing exists creates nothing.
        let (status, _, _) = dash.patch("/profiles/default", &json!({})).await;
        assert_eq!(status, 200);
        assert!(!root.join("profile.yaml").exists());

        // ---- unknown and invalid profiles --------------------------------
        let (status, body, _) = dash
            .patch("/profiles/ghost", &json!({"description": "x"}))
            .await;
        assert_eq!(status, 404);
        assert_eq!(body, json!({"detail": "profile 'ghost' not found"}));
        assert!(!root.join("profiles/ghost").exists(), "404 creates nothing");
        let (status, _, _) = dash
            .patch("/profiles/bad.name", &json!({"description": "x"}))
            .await;
        assert_eq!(status, 400);
        let (status, _, _) = dash
            .patch("/profiles/alpha", &json!({"description": 7}))
            .await;
        assert_eq!(status, 422);
    }

    #[tokio::test]
    async fn kanban_profile_metadata_refuses_unsafe_files() {
        let home = fixture();
        let root = home.path();
        let dash = Dashboard::serve(root).await;

        // Malformed YAML is never replaced; the roster still lists it.
        let broken = root.join("profiles/broken/profile.yaml");
        write(&broken, "description: [unclosed\n");
        let (status, body, text) = dash
            .patch("/profiles/broken", &json!({"description": "x"}))
            .await;
        assert_eq!(status, 500);
        assert_eq!(body, json!({"detail": "failed to update profile"}));
        assert!(!text.contains(root.to_str().expect("utf8")), "{text}");
        assert_eq!(
            std::fs::read_to_string(&broken).expect("read"),
            "description: [unclosed\n"
        );
        let (status, body, _) = dash.get("/profiles", true).await;
        assert_eq!(status, 200);
        assert_eq!(row(&body, "broken")["description"], "");

        // A non-mapping document is refused too.
        let listy = root.join("profiles/listy/profile.yaml");
        write(&listy, "- a\n- b\n");
        let (status, _, _) = dash
            .patch("/profiles/listy", &json!({"description": "x"}))
            .await;
        assert_eq!(status, 500);
        assert_eq!(std::fs::read_to_string(&listy).expect("read"), "- a\n- b\n");

        // A symlinked profile.yaml is refused and its target untouched.
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().expect("outside");
            let target = outside.path().join("elsewhere.yaml");
            std::fs::write(&target, "keep: me\n").expect("target");
            let linked = root.join("profiles/linked");
            std::fs::create_dir_all(&linked).expect("dir");
            std::os::unix::fs::symlink(&target, linked.join("profile.yaml")).expect("symlink");
            let (status, body, _) = dash
                .patch("/profiles/linked", &json!({"description": "x"}))
                .await;
            assert_eq!(status, 500);
            assert_eq!(body, json!({"detail": "failed to update profile"}));
            assert_eq!(
                std::fs::read_to_string(&target).expect("read"),
                "keep: me\n"
            );
            assert!(
                std::fs::symlink_metadata(linked.join("profile.yaml"))
                    .expect("meta")
                    .file_type()
                    .is_symlink()
            );
            // The roster never reads through the link.
            let (_, body, _) = dash.get("/profiles", true).await;
            assert_eq!(row(&body, "linked")["description"], "");
        }
    }

    #[test]
    fn write_description_auto_rechecks_manual_text() {
        let home = tempfile::tempdir().expect("tempdir");
        let path = home.path().join("profile.yaml");
        write(
            &path,
            "description: by hand\ndescription_auto: false\nkeep: 1\n",
        );

        // An auto write must not clobber manual text unless told to.
        assert!(!super::write_description(home.path(), "generated", true, false).expect("ok"));
        assert_eq!(read_yaml(&path)["description"], "by hand");
        // Overwrite wins, and records that the text is now generated.
        assert!(super::write_description(home.path(), "generated", true, true).expect("ok"));
        let on_disk = read_yaml(&path);
        assert_eq!(on_disk["description"], "generated");
        assert_eq!(on_disk["description_auto"], true);
        assert_eq!(on_disk["keep"], 1);
        // Generated text may be regenerated without overwrite.
        assert!(super::write_description(home.path(), "regenerated", true, false).expect("ok"));
        assert_eq!(read_yaml(&path)["description"], "regenerated");
        // A manual write is never refused.
        assert!(super::write_description(home.path(), "mine", false, false).expect("ok"));
        assert_eq!(read_yaml(&path)["description_auto"], false);
    }
}
