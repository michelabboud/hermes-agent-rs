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
//! # Automatic descriptions (K24b)
//!
//! `POST /profiles/{profile_name}/describe-auto` asks the `Describer`
//! auxiliary slot (see [`super::describe`]) to write the description from
//! the names of the profile's skills and stores it with
//! `description_auto: true`. Its outcome is HTTP 200
//! `{"ok", "profile", "reason", "description"}` — a refusal is a `reason`
//! the dashboard shows inline, not an error status.
//!
//! A person's text is never replaced behind their back. The manual-text
//! check runs twice: before the model is asked (so a hand-written
//! description costs no provider call) and again inside
//! [`write_description`], under the config write lock, after the model
//! has answered (so an edit that landed during the call wins). The
//! profile's location is resolved again for that write, and no lock is
//! held while the provider is awaited. The provider call runs on its own
//! task, so a panic in it is a scrubbed 500 rather than a dropped
//! connection.
//!
//! # Failure shape
//!
//! Details are fixed strings. The underlying error (a path, a parser
//! message) is logged and never sent to the client.

use std::path::Path;
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::aux::{AuxCompleter, production_completer};
use super::describe::{SkillSample, build_request, parse_description, sample_skill_names};
use super::estimate::CompleterFactory;
use super::{KResult, detail, json_body, path_params};
use crate::dashboard_api::{
    DashboardState, profile_home, profile_model_provider, read_config_file, root_of, skill_roots,
};

/// Full path of the roster read.
const LIST_PATH: &str = "/api/plugins/kanban/profiles";
/// Full path of the description update.
const PROFILE_PATH: &str = "/api/plugins/kanban/profiles/{profile_name}";

/// Full path of the automatic description.
const DESCRIBE_PATH: &str = "/api/plugins/kanban/profiles/{profile_name}/describe-auto";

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
/// Detail for an unexpected failure of the automatic describer.
const DESCRIBER_CRASHED_DETAIL: &str = "describer crashed";

/// Reason: no such profile (or it vanished during the call).
const REASON_NOT_FOUND: &str = "profile not found";
/// Reason: a person's description is in the way.
const REASON_USER_AUTHORED: &str =
    "profile already has a user-authored description (use --overwrite to replace)";
/// Reason: `profile.yaml` could not be written safely.
const REASON_WRITE_FAILED: &str = "failed to write profile.yaml";
/// Reason: the description was generated and stored.
const REASON_DESCRIBED: &str = "described";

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

/// Body of `POST /profiles/{profile_name}/describe-auto`.
#[derive(Debug, Default, Deserialize)]
struct DescribeAutoBody {
    #[serde(default)]
    overwrite: bool,
}

/// How a describe request ended, short of a server error.
enum DescribeOutcome {
    /// Refused or failed; the reason is safe to show.
    Refused(String),
    /// The generated text now stored in `profile.yaml`.
    Described(String),
}

/// What the blocking half before the provider call found.
enum Prepared {
    Missing,
    UserAuthored,
    Ready(SkillSample),
}

/// A directory at `home`? Anything else (missing, a file) is "not found".
fn profile_dir_exists(home: &Path) -> KResult<bool> {
    match std::fs::metadata(home) {
        Ok(meta) => Ok(meta.is_dir()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => {
            eprintln!(
                "hermes-agent dashboard: kanban describe: stat profile directory failed: {e}"
            );
            Err(detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                DESCRIBER_CRASHED_DETAIL,
            ))
        }
    }
}

/// Resolve a profile name to its home. `Ok(None)` is "no such profile";
/// any other refusal is logged by status only (its text can carry a
/// path) and becomes the scrubbed 500.
fn resolve_profile_home(state: &DashboardState, name: &str) -> KResult<Option<std::path::PathBuf>> {
    if name == CURRENT_ALIAS {
        return Ok(None);
    }
    match profile_home(state, Some(name)) {
        Ok(home) => Ok(profile_dir_exists(&home)?.then_some(home)),
        Err(refusal) if refusal.status() == StatusCode::NOT_FOUND => Ok(None),
        Err(refusal) => {
            eprintln!(
                "hermes-agent dashboard: kanban describe: profile '{name}' refused ({})",
                refusal.status()
            );
            Err(detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                DESCRIBER_CRASHED_DETAIL,
            ))
        }
    }
}

/// The skill names a profile's roots discover. A failed scan is logged
/// and reads as no skills: the description then says so plainly.
fn skill_names(state: &DashboardState, home: &Path) -> SkillSample {
    let names: Vec<String> = match hermes_skills::discover_skills(&skill_roots(state, home)) {
        Ok(report) => report.entries.into_iter().map(|entry| entry.name).collect(),
        Err(e) => {
            eprintln!("hermes-agent dashboard: kanban describe: skill scan failed: {e}");
            Vec::new()
        }
    };
    sample_skill_names(names)
}

/// Everything that happens for one describe request. No lock is held
/// across the provider await: the config write lock lives only inside
/// [`write_description`].
async fn describe_flow(
    state: &DashboardState,
    factory: &CompleterFactory,
    name: &str,
    overwrite: bool,
) -> KResult<DescribeOutcome> {
    let refused = |reason: &str| Ok(DescribeOutcome::Refused(reason.to_owned()));

    // Before the provider: is there a profile, is a person's text in the
    // way, and what skills does it have?
    let prepare_state = state.clone();
    let prepare_name = name.to_owned();
    let prepared = run_blocking(DESCRIBER_CRASHED_DETAIL, move || {
        let Some(home) = resolve_profile_home(&prepare_state, &prepare_name)? else {
            return Ok(Prepared::Missing);
        };
        if !overwrite {
            let meta = read_profile_meta(&home);
            if !meta.description.trim().is_empty() && !meta.description_auto {
                return Ok(Prepared::UserAuthored);
            }
        }
        Ok(Prepared::Ready(skill_names(&prepare_state, &home)))
    })
    .await?;
    let sample = match prepared {
        Prepared::Missing => return refused(REASON_NOT_FOUND),
        Prepared::UserAuthored => return refused(REASON_USER_AUTHORED),
        Prepared::Ready(sample) => sample,
    };

    // The provider call, on its own task so a panic is a JoinError.
    let completer: AuxCompleter = factory(profile_home(state, None).map_err(|refusal| {
        eprintln!(
            "hermes-agent dashboard: kanban describe: serving profile refused ({})",
            refusal.status()
        );
        detail(StatusCode::INTERNAL_SERVER_ERROR, DESCRIBER_CRASHED_DETAIL)
    })?);
    let request = build_request(name, &sample);
    let reply = match tokio::spawn(async move { completer(request).await }).await {
        Ok(Ok(reply)) => reply,
        Ok(Err(reason)) => return refused(&reason),
        Err(join_error) => {
            eprintln!(
                "hermes-agent dashboard: kanban describe: completion task failed: {join_error}"
            );
            return Err(detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                DESCRIBER_CRASHED_DETAIL,
            ));
        }
    };
    let description = match parse_description(&reply.text) {
        Ok(description) => description,
        Err(reason) => return refused(reason),
    };

    // After the provider: resolve the profile again (it may have been
    // deleted or renamed meanwhile) and let `write_description` recheck
    // the manual text under the lock.
    let write_state = state.clone();
    let write_name = name.to_owned();
    run_blocking(DESCRIBER_CRASHED_DETAIL, move || {
        let Some(home) = resolve_profile_home(&write_state, &write_name)? else {
            return Ok(DescribeOutcome::Refused(REASON_NOT_FOUND.to_owned()));
        };
        Ok(
            match write_description(&home, &description, true, overwrite) {
                Ok(true) => DescribeOutcome::Described(description),
                Ok(false) => DescribeOutcome::Refused(REASON_USER_AUTHORED.to_owned()),
                // `write_description` already logged the cause.
                Err(_) => DescribeOutcome::Refused(REASON_WRITE_FAILED.to_owned()),
            },
        )
    })
    .await
}

/// `POST /profiles/{profile_name}/describe-auto`.
async fn describe_auto(
    state: DashboardState,
    factory: CompleterFactory,
    path: Result<AxPath<String>, PathRejection>,
    body: Result<Json<DescribeAutoBody>, JsonRejection>,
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
    match describe_flow(&state, &factory, &name, body.overwrite).await {
        Ok(DescribeOutcome::Described(description)) => Json(json!({
            "ok": true, "profile": name, "reason": REASON_DESCRIBED, "description": description,
        }))
        .into_response(),
        Ok(DescribeOutcome::Refused(reason)) => Json(json!({
            "ok": false, "profile": name, "reason": reason, "description": null,
        }))
        .into_response(),
        Err(response) => response,
    }
}

/// Every route of this group, by exact full path, backed by the live
/// auxiliary client.
pub fn routes() -> Router<DashboardState> {
    routes_with(Arc::new(production_completer))
}

/// Every route of this group with `factory` choosing the completer the
/// describer uses (tests inject a mock; nothing here reaches a provider
/// otherwise).
pub(crate) fn routes_with(factory: CompleterFactory) -> Router<DashboardState> {
    Router::new()
        .route(LIST_PATH, get(list_profiles))
        .route(PROFILE_PATH, patch(patch_profile))
        .route(
            DESCRIBE_PATH,
            post(
                move |State(state): State<DashboardState>,
                      path: Result<AxPath<String>, PathRejection>,
                      body: Result<Json<DescribeAutoBody>, JsonRejection>| {
                    describe_auto(state, factory.clone(), path, body)
                },
            ),
        )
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

    /// A side effect run while the "provider call" is in flight.
    type Hook = Arc<dyn Fn() + Send + Sync>;

    /// What the injected completion saw, what it answers, and an optional
    /// side effect that runs while the "provider call" is in flight.
    #[derive(Clone)]
    struct DescribeMock {
        calls: Arc<std::sync::Mutex<Vec<crate::dashboard_api_kanban::aux::AuxRequest>>>,
        answer: Arc<std::sync::Mutex<Result<String, String>>>,
        during_call: Arc<std::sync::Mutex<Option<Hook>>>,
    }

    impl DescribeMock {
        fn new() -> Self {
            Self {
                calls: Arc::new(std::sync::Mutex::new(Vec::new())),
                answer: Arc::new(std::sync::Mutex::new(Ok(String::new()))),
                during_call: Arc::new(std::sync::Mutex::new(None)),
            }
        }

        fn answer(&self, answer: Result<&str, &str>) {
            *self.answer.lock().expect("answer lock") =
                answer.map(str::to_owned).map_err(str::to_owned);
        }

        fn during_call(&self, hook: impl Fn() + Send + Sync + 'static) {
            *self.during_call.lock().expect("hook lock") = Some(Arc::new(hook));
        }

        fn calls(&self) -> Vec<crate::dashboard_api_kanban::aux::AuxRequest> {
            self.calls.lock().expect("calls lock").clone()
        }

        fn factory(&self) -> crate::dashboard_api_kanban::estimate::CompleterFactory {
            let mock = self.clone();
            Arc::new(move |_home| {
                let mock = mock.clone();
                Arc::new(
                    move |request: crate::dashboard_api_kanban::aux::AuxRequest| {
                        mock.calls.lock().expect("calls lock").push(request);
                        let hook = mock.during_call.lock().expect("hook lock").clone();
                        if let Some(hook) = hook {
                            hook();
                        }
                        let answer = mock.answer.lock().expect("answer lock").clone();
                        Box::pin(async move {
                            answer.map(|text| crate::dashboard_api_kanban::aux::AuxReply {
                                text,
                                model: Some("describer-model".to_owned()),
                            })
                        })
                    },
                )
            })
        }
    }

    async fn serve_describe(home: &Path, mock: &DescribeMock) -> String {
        let state: crate::dashboard_api::DashboardState =
            Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = super::routes_with(mock.factory()).with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/api/plugins/kanban")
    }

    async fn describe(base: &str, profile: &str, body: Value) -> (u16, Value) {
        let response = reqwest::Client::new()
            .post(format!("{base}/profiles/{profile}/describe-auto"))
            .json(&body)
            .send()
            .await
            .expect("transport");
        let status = response.status().as_u16();
        (
            status,
            response.json::<Value>().await.unwrap_or(Value::Null),
        )
    }

    const MANUAL_REFUSAL: &str =
        "profile already has a user-authored description (use --overwrite to replace)";

    #[tokio::test]
    async fn auto_profile_describe_respects_manual_race() {
        let home = fixture();
        let root = home.path();
        // A skill body and a profile `.env` that must never reach the prompt.
        write(
            &root.join("profiles/alpha/skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: A demo skill\n---\nSKILL-BODY-MARKER\n",
        );
        let mock = DescribeMock::new();
        let base = serve_describe(root, &mock).await;

        // ---- missing profile: inline reason, no call ----------------------
        let (status, body) = describe(&base, "ghost", json!({})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"ok": false, "profile": "ghost", "reason": "profile not found",
                   "description": null})
        );
        assert!(mock.calls().is_empty());

        // ---- (1) manual text preexisting, overwrite=false: skipped --------
        let beta = root.join("profiles/beta");
        write(
            &beta.join("profile.yaml"),
            "description: typed by hand\ndescription_auto: false\n",
        );
        mock.answer(Ok("{\"description\": \"generated\"}"));
        let (status, body) = describe(&base, "beta", json!({})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"ok": false, "profile": "beta", "reason": MANUAL_REFUSAL,
                   "description": null})
        );
        assert!(mock.calls().is_empty(), "transport reached for manual text");
        assert_eq!(
            read_yaml(&beta.join("profile.yaml"))["description"],
            "typed by hand"
        );

        // ---- (2) a manual edit lands while the model call is in flight ----
        let gamma = root.join("profiles/gamma");
        std::fs::create_dir_all(&gamma).expect("gamma dir");
        let racing_path = gamma.join("profile.yaml");
        let racing = racing_path.clone();
        mock.during_call(move || {
            std::fs::write(
                &racing,
                "description: edited mid-flight\ndescription_auto: false\n",
            )
            .expect("simulated concurrent edit");
        });
        mock.answer(Ok("{\"description\": \"generated\"}"));
        let (status, body) = describe(&base, "gamma", json!({})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"ok": false, "profile": "gamma", "reason": MANUAL_REFUSAL,
                   "description": null})
        );
        assert_eq!(mock.calls().len(), 1);
        let on_disk = read_yaml(&racing_path);
        assert_eq!(on_disk["description"], "edited mid-flight");
        assert_eq!(on_disk["description_auto"], false);
        // With overwrite=true the same race is allowed to replace it.
        let (status, body) = describe(&base, "gamma", json!({"overwrite": true})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"ok": true, "profile": "gamma", "reason": "described",
                   "description": "generated"})
        );
        let on_disk = read_yaml(&racing_path);
        assert_eq!(on_disk["description"], "generated");
        assert_eq!(on_disk["description_auto"], true);
        *mock.during_call.lock().expect("hook lock") = None;

        // ---- (3) truncated / malformed JSON: reason, nothing persisted ----
        let delta = root.join("profiles/delta");
        std::fs::create_dir_all(&delta).expect("delta dir");
        mock.answer(Ok("{\"description\": \"A profile for"));
        let (status, body) = describe(&base, "delta", json!({})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"ok": false, "profile": "delta",
                   "reason": "LLM returned malformed/truncated JSON response",
                   "description": null})
        );
        assert!(!delta.join("profile.yaml").exists(), "nothing persisted");
        // Aux refusals surface as their sanitized reason.
        mock.answer(Err("auxiliary client unavailable"));
        let (_, body) = describe(&base, "delta", json!({})).await;
        assert_eq!(body["reason"], "auxiliary client unavailable");
        assert_eq!(body["ok"], false);
        assert!(!delta.join("profile.yaml").exists());

        // ---- (4) valid reply: capped at 280, auto flag persisted ----------
        let long = "w".repeat(400);
        mock.answer(Ok(&format!("{{\"description\": \"  {long}  \"}}")));
        let before = mock.calls().len();
        let (status, body) = describe(&base, "alpha", json!({"overwrite": false})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["ok"], true);
        assert_eq!(body["profile"], "alpha");
        assert_eq!(body["reason"], "described");
        let capped = "w".repeat(280);
        assert_eq!(body["description"], capped);
        let on_disk = read_yaml(&root.join("profiles/alpha/profile.yaml"));
        assert_eq!(on_disk["description"], capped);
        assert_eq!(on_disk["description_auto"], true);
        assert_eq!(on_disk["display_name"], "Alpha", "foreign keys survive");

        // The request: describer slot, fixed sampling, names only.
        let request = mock.calls()[before].clone();
        assert_eq!(
            request.slot,
            crate::dashboard_api_kanban::aux::AuxSlot::Describer
        );
        assert_eq!(request.temperature, 0.3);
        assert_eq!(request.max_tokens, 400);
        assert_eq!(request.timeout, std::time::Duration::from_secs(60));
        assert!(request.user.contains("demo"), "{}", request.user);
        let sent = format!("{}\n{}", request.system, request.user);
        for forbidden in ["SKILL-BODY-MARKER", "A demo skill", FAKE_KEY] {
            assert!(!sent.contains(forbidden), "{forbidden} reached the prompt");
        }
    }

    #[tokio::test]
    async fn auto_profile_describe_crash_is_scrubbed_500() {
        let home = fixture();
        let mock = DescribeMock::new();
        mock.during_call(|| panic!("boom /secret/path sk-LEAK"));
        let base = serve_describe(home.path(), &mock).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/profiles/beta/describe-auto"))
            .json(&json!({}))
            .send()
            .await
            .expect("transport");
        assert_eq!(response.status().as_u16(), 500);
        let text = response.text().await.expect("body");
        assert_eq!(
            serde_json::from_str::<Value>(&text).expect("json"),
            json!({"detail": "describer crashed"})
        );
        assert!(
            !text.contains("boom") && !text.contains("sk-LEAK"),
            "{text}"
        );
        assert!(!home.path().join("profiles/beta/profile.yaml").exists());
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
