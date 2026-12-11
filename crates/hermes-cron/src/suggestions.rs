//! Suggested cron jobs (upstream `cron/suggestions.py`): proposed
//! automations the user accepts (creates the real job) or dismisses
//! (latched by `dedup_key`, never re-offered). Storage is one owned
//! JSON file at `<profile>/cron/suggestions.json`, written atomically
//! with mode `0600` (same-dir temp + fsync + rename).
//!
//! Deliberate deviation from upstream (fail-closed, playbook 1.2): a
//! corrupt/unparseable file is an error ([`CronError::CorruptSuggestions`])
//! and is never overwritten — upstream warns and starts empty, which
//! would silently destroy the file on the next save. A missing file is
//! an empty list. A bare top-level JSON array is tolerated on read
//! (upstream parity); writes always emit the envelope.
//!
//! Accept ordering (deviation documented): Rust `create_job` is a
//! single insert (no second registration step), so on failure the
//! suggestion stays pending for retry; on success it is marked
//! accepted afterwards. If that marking save fails, the caller gets
//! [`CronError::AcceptMarkFailed`] naming the created job — never a
//! silent duplicate risk hidden behind a generic error.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use jiff::ZonedDateTime as Zoned;
use serde::{Deserialize, Serialize};

use crate::blueprint::platform_for_deliver;
use crate::schedule::{parse_schedule_str, resolve_zone};
use crate::store::{CronStore, Job, NewJob};
use crate::suggestion_catalog::CATALOG;
use crate::{CronError, CronResult};

/// File name under `<profile>/cron/` (upstream `suggestions.py:46`).
pub const SUGGESTIONS_FILE_NAME: &str = "suggestions.json";
/// Cap on pending suggestions (upstream `MAX_PENDING`, suggestions.py:37).
pub const MAX_PENDING: usize = 5;
/// Sources a suggestion may come from (upstream `VALID_SOURCES`).
pub const VALID_SOURCES: &[&str] = &["catalog", "blueprint", "usage", "integration"];
/// Record statuses (upstream `_STATUS_*`).
pub const STATUS_PENDING: &str = "pending";
pub const STATUS_ACCEPTED: &str = "accepted";
pub const STATUS_DISMISSED: &str = "dismissed";

fn default_deliver() -> String {
    "local".to_owned()
}

/// A ready-to-run job spec (upstream `job_spec` dict). Unknown keys in
/// the file are ignored on read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub schedule: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_deliver")]
    pub deliver: String,
    #[serde(default)]
    pub skills: Vec<String>,
}

/// One suggestion record (upstream record shape, suggestions.py:117-126).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub job_spec: JobSpec,
    #[serde(default)]
    pub dedup_key: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub resolved_at: Option<String>,
}

/// Outcome of a successful accept: the created job plus whether its
/// `origin` delivery was mapped to `local` (origin chat routing is not
/// wired in this build; the job still runs and its result is saved).
#[derive(Debug, Clone)]
pub struct AcceptOutcome {
    pub job: Job,
    pub origin_mapped_to_local: bool,
}

/// The suggestions JSON store: one owned file, in-process lock around
/// load-modify-save cycles (single-writer profile model; no
/// cross-process flock — documented deviation from upstream's
/// threading lock parity).
#[derive(Debug)]
pub struct SuggestionStore {
    path: PathBuf,
    lock: Mutex<()>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Envelope {
    suggestions: Vec<Suggestion>,
    #[serde(default)]
    updated_at: Option<String>,
}

fn corrupt(path: &Path, detail: String) -> CronError {
    CronError::CorruptSuggestions {
        path: path.to_path_buf(),
        detail,
    }
}

fn iso_now(now: &Zoned) -> String {
    now.strftime("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

fn mint_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

/// Resolve a user reference among `all`: exact id, else 1-based
/// pending index (all-digit refs), else case-insensitive exact title
/// (upstream `get_suggestion`, suggestions.py:132-146).
pub fn resolve_ref(all: &[Suggestion], reference: &str) -> Option<Suggestion> {
    if let Some(found) = all.iter().find(|s| s.id == reference) {
        return Some(found.clone());
    }
    if !reference.is_empty()
        && reference.chars().all(|c| c.is_ascii_digit())
        && let Ok(n) = reference.parse::<usize>()
    {
        let pending: Vec<&Suggestion> = all.iter().filter(|s| s.status == STATUS_PENDING).collect();
        if n >= 1 && n <= pending.len() {
            return Some(pending[n - 1].clone());
        }
    }
    all.iter()
        .find(|s| s.title.eq_ignore_ascii_case(reference))
        .cloned()
}

impl SuggestionStore {
    /// Store backed by the JSON file at `path` (caller derives it,
    /// upstream: `<profile>/cron/suggestions.json`).
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            lock: Mutex::new(()),
        }
    }

    /// `<profile_home>/cron/suggestions.json` (upstream path parity).
    /// Derived from the profile home — never from the flat `cron.db`
    /// parent, which sits at the profile root.
    pub fn path_for_profile(profile_home: &Path) -> PathBuf {
        profile_home.join("cron").join(SUGGESTIONS_FILE_NAME)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn load(&self) -> CronResult<Vec<Suggestion>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let text =
            std::fs::read_to_string(&self.path).map_err(|e| corrupt(&self.path, e.to_string()))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| corrupt(&self.path, e.to_string()))?;
        match value {
            serde_json::Value::Array(_) => {
                let bare: Vec<Suggestion> = serde_json::from_value(value)
                    .map_err(|e| corrupt(&self.path, format!("bare array: {e}")))?;
                Ok(bare)
            }
            serde_json::Value::Object(_) => {
                let envelope: Envelope = serde_json::from_value(value)
                    .map_err(|e| corrupt(&self.path, e.to_string()))?;
                Ok(envelope.suggestions)
            }
            other => Err(corrupt(
                &self.path,
                format!("top level is {}, not an object or array", type_name(&other)),
            )),
        }
    }

    fn save(&self, suggestions: &[Suggestion], now: &Zoned) -> CronResult<()> {
        let payload = Envelope {
            suggestions: suggestions.to_vec(),
            updated_at: Some(iso_now(now)),
        };
        let data = serde_json::to_string_pretty(&payload)
            .map_err(|e| corrupt(&self.path, format!("cannot encode suggestions: {e}")))?;
        atomic_write_0600(&self.path, data.as_bytes())
    }

    /// Every record on disk (any status), creation order.
    pub fn list_all(&self) -> CronResult<Vec<Suggestion>> {
        self.load()
    }

    /// Pending records in creation order (oldest first).
    pub fn list_pending(&self) -> CronResult<Vec<Suggestion>> {
        Ok(self
            .load()?
            .into_iter()
            .filter(|s| s.status == STATUS_PENDING)
            .collect())
    }

    /// Resolve `reference` (id | 1-based pending index | title).
    pub fn get_suggestion(&self, reference: &str) -> CronResult<Option<Suggestion>> {
        Ok(resolve_ref(&self.load()?, reference))
    }

    /// Register a pending suggestion. `Ok(None)` = skipped: the
    /// `dedup_key` is already pending/accepted/dismissed (latched), or
    /// the pending list is at [`MAX_PENDING`].
    pub fn add_suggestion(
        &self,
        title: &str,
        description: &str,
        source: &str,
        job_spec: JobSpec,
        dedup_key: &str,
        now: &Zoned,
    ) -> CronResult<Option<Suggestion>> {
        if !VALID_SOURCES.contains(&source) {
            return Err(CronError::InvalidSuggestion(format!(
                "unknown suggestion source {source:?}"
            )));
        }
        if title.trim().is_empty() || dedup_key.trim().is_empty() {
            return Err(CronError::InvalidSuggestion(
                "title and dedup_key are required".into(),
            ));
        }
        let _guard = self.lock.lock().unwrap();
        let mut all = self.load()?;
        let dedup = dedup_key.trim();
        if all.iter().any(|s| {
            s.dedup_key == dedup
                && matches!(
                    s.status.as_str(),
                    STATUS_PENDING | STATUS_ACCEPTED | STATUS_DISMISSED
                )
        }) {
            return Ok(None);
        }
        if all.iter().filter(|s| s.status == STATUS_PENDING).count() >= MAX_PENDING {
            return Ok(None);
        }
        let record = Suggestion {
            id: mint_id(),
            title: title.trim().to_owned(),
            description: description.trim().to_owned(),
            source: source.to_owned(),
            job_spec,
            dedup_key: dedup.to_owned(),
            status: STATUS_PENDING.to_owned(),
            created_at: Some(iso_now(now)),
            resolved_at: None,
        };
        all.push(record.clone());
        self.save(&all, now)?;
        Ok(Some(record))
    }

    fn set_status(&self, id: &str, status: &str, now: &Zoned) -> CronResult<bool> {
        let mut all = self.load()?;
        for s in &mut all {
            if s.id == id {
                s.status = status.to_owned();
                s.resolved_at = Some(iso_now(now));
                self.save(&all, now)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Dismiss a suggestion (latched by `dedup_key`). `Ok(false)` = no
    /// record matches the reference.
    pub fn dismiss(&self, reference: &str, now: &Zoned) -> CronResult<bool> {
        let _guard = self.lock.lock().unwrap();
        let Some(found) = self.get_suggestion(reference)? else {
            return Ok(false);
        };
        self.set_status(&found.id, STATUS_DISMISSED, now)
    }

    /// Drop ACCEPTED records only (dismissed are retained for their
    /// dedup latch). Returns the count removed.
    pub fn clear_resolved(&self, now: &Zoned) -> CronResult<usize> {
        let _guard = self.lock.lock().unwrap();
        let all = self.load()?;
        let total = all.len();
        let kept: Vec<Suggestion> = all
            .into_iter()
            .filter(|s| s.status != STATUS_ACCEPTED)
            .collect();
        let removed = total - kept.len();
        if removed > 0 {
            self.save(&kept, now)?;
        }
        Ok(removed)
    }

    /// Seed the curated catalog entries (idempotent via the dedup
    /// latch + pending cap). Returns records actually created.
    pub fn seed_catalog(&self, now: &Zoned) -> CronResult<Vec<Suggestion>> {
        let mut created = Vec::new();
        for entry in CATALOG {
            let spec = JobSpec {
                prompt: entry.job_spec.prompt.to_owned(),
                schedule: entry.job_spec.schedule.to_owned(),
                name: Some(entry.job_spec.name.to_owned()),
                deliver: entry.job_spec.deliver.to_owned(),
                skills: Vec::new(),
            };
            if let Some(rec) = self.add_suggestion(
                entry.title,
                entry.description,
                "catalog",
                spec,
                entry.key,
                now,
            )? {
                created.push(rec);
            }
        }
        Ok(created)
    }

    /// Accept a pending suggestion: create the real job in `store`
    /// from its `job_spec`, then mark it accepted. `Ok(None)` = no
    /// pending record matches. On job-create failure the suggestion
    /// stays pending (retry-safe). Specs carrying `skills` are
    /// refused: `NewJob` has no skills field in this build, and
    /// silently dropping them would fake the spec.
    pub fn accept(
        &self,
        reference: &str,
        store: &CronStore,
        tz_name: &str,
        now: &Zoned,
    ) -> CronResult<Option<AcceptOutcome>> {
        let _guard = self.lock.lock().unwrap();
        let all = self.load()?;
        let Some(found) = resolve_ref(&all, reference) else {
            return Ok(None);
        };
        if found.status != STATUS_PENDING {
            return Ok(None);
        }
        if !found.job_spec.skills.is_empty() {
            return Err(CronError::InvalidSuggestion(format!(
                "suggestion {:?} requires skill(s) {}; scheduled jobs cannot load skills in this build yet",
                found.title,
                found.job_spec.skills.join(", ")
            )));
        }
        let tz = resolve_zone(tz_name)?;
        let schedule = parse_schedule_str(&found.job_spec.schedule, &tz, now)?;
        let (platform, origin_mapped) = platform_for_deliver(&found.job_spec.deliver);
        let mut job = NewJob::prompt(schedule, found.job_spec.prompt.clone());
        job.name = found
            .job_spec
            .name
            .clone()
            .filter(|n| !n.trim().is_empty())
            .or_else(|| Some(found.title.clone()));
        job.tz = tz.iana_name().unwrap_or("UTC").to_owned();
        job.platform = platform;
        job.target = String::new();
        let created = store.create_job(&job, now)?;
        let outcome = AcceptOutcome {
            job: created.clone(),
            origin_mapped_to_local: origin_mapped,
        };
        match self.set_status(&found.id, STATUS_ACCEPTED, now) {
            Ok(true) => Ok(Some(outcome)),
            Ok(false) => Err(CronError::AcceptMarkFailed(format!(
                "Scheduled job {} was created, but its suggestion could not be marked accepted (record vanished). Dismiss it manually to avoid a duplicate.",
                created.id
            ))),
            Err(e) => Err(CronError::AcceptMarkFailed(format!(
                "Scheduled job {} was created, but its suggestion could not be marked accepted: {e}. Dismiss it manually to avoid a duplicate.",
                created.id
            ))),
        }
    }
}

fn type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Atomic write with mode `0600`: same-dir temp file, fsync,
/// `set_permissions(0o600)` (unix), rename. Mirrors the TUI's
/// `atomic_write_file` pattern (`tui.rs`).
fn atomic_write_0600(path: &Path, data: &[u8]) -> CronResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| SUGGESTIONS_FILE_NAME.to_owned());
    let mut tmp = path.to_path_buf();
    tmp.set_file_name(format!("{file_name}.tmp-{}", std::process::id()));
    let write = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = write {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::CronStore;

    fn now() -> Zoned {
        "2026-01-01T00:00:00+00:00[UTC]"
            .parse()
            .expect("now parses")
    }

    fn spec(prompt: &str, schedule: &str) -> JobSpec {
        JobSpec {
            prompt: prompt.to_owned(),
            schedule: schedule.to_owned(),
            name: Some("Test job".to_owned()),
            deliver: "local".to_owned(),
            skills: Vec::new(),
        }
    }

    fn store_in(dir: &Path) -> SuggestionStore {
        SuggestionStore::new(dir.join("cron").join(SUGGESTIONS_FILE_NAME))
    }

    #[test]
    fn add_dedup_latch_and_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let now = now();
        let first = store
            .add_suggestion("Alpha", "d", "catalog", spec("p", "0 8 * * *"), "k1", &now)
            .expect("add")
            .expect("created");
        assert_eq!(first.status, STATUS_PENDING);
        // Same dedup key while pending -> latch, no duplicate.
        assert!(
            store
                .add_suggestion(
                    "Alpha again",
                    "d",
                    "catalog",
                    spec("p", "0 9 * * *"),
                    "k1",
                    &now
                )
                .expect("add dup")
                .is_none()
        );
        // Dismiss latches too.
        assert!(store.dismiss(&first.id, &now).expect("dismiss"));
        assert!(
            store
                .add_suggestion(
                    "Alpha third",
                    "d",
                    "catalog",
                    spec("p", "0 9 * * *"),
                    "k1",
                    &now
                )
                .expect("add after dismiss")
                .is_none()
        );
        // Cap: fill to MAX_PENDING, next new key dropped.
        for i in 0..MAX_PENDING {
            store
                .add_suggestion(
                    &format!("T{i}"),
                    "d",
                    "usage",
                    spec("p", "0 8 * * *"),
                    &format!("cap{i}"),
                    &now,
                )
                .expect("fill");
        }
        assert_eq!(store.list_pending().expect("list").len(), MAX_PENDING);
        assert!(
            store
                .add_suggestion(
                    "Overflow",
                    "d",
                    "usage",
                    spec("p", "0 8 * * *"),
                    "overflow",
                    &now
                )
                .expect("overflow")
                .is_none()
        );
        // Invalid source / title refused.
        assert!(
            store
                .add_suggestion("X", "d", "bogus", spec("p", "0 8 * * *"), "kx", &now)
                .is_err()
        );
        assert!(
            store
                .add_suggestion(" ", "d", "usage", spec("p", "0 8 * * *"), "ky", &now)
                .is_err()
        );
    }

    #[test]
    fn resolve_by_id_index_and_title() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let now = now();
        let a = store
            .add_suggestion(
                "First One",
                "d",
                "catalog",
                spec("p", "0 8 * * *"),
                "ka",
                &now,
            )
            .expect("a")
            .expect("a");
        let _b = store
            .add_suggestion("Second", "d", "catalog", spec("p", "0 9 * * *"), "kb", &now)
            .expect("b")
            .expect("b");
        assert_eq!(
            store
                .get_suggestion(&a.id)
                .expect("get")
                .map(|s| s.id.clone()),
            Some(a.id.clone())
        );
        assert_eq!(
            store.get_suggestion("2").expect("get").map(|s| s.title),
            Some("Second".to_owned())
        );
        assert_eq!(
            store
                .get_suggestion("first one")
                .expect("get")
                .map(|s| s.id.clone()),
            Some(a.id.clone())
        );
        assert!(store.get_suggestion("nope").expect("get").is_none());
        assert!(store.get_suggestion("99").expect("get").is_none());
    }

    #[test]
    fn accept_creates_job_marks_accepted_and_never_duplicates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let cron = CronStore::open(&dir.path().join("cron.db")).expect("cron store");
        let now = now();
        store
            .add_suggestion(
                "Daily",
                "d",
                "catalog",
                spec("Say hi", "0 8 * * *"),
                "kd",
                &now,
            )
            .expect("add");
        let outcome = store
            .accept("1", &cron, "UTC", &now)
            .expect("accept")
            .expect("accepted");
        assert_eq!(outcome.job.payload, "Say hi");
        assert_eq!(cron.list_jobs().expect("jobs").len(), 1);
        let all = store.list_all().expect("all");
        assert_eq!(all[0].status, STATUS_ACCEPTED);
        assert!(all[0].resolved_at.is_some());
        // Second accept of the same ref creates no second job.
        assert!(
            store
                .accept("1", &cron, "UTC", &now)
                .expect("again")
                .is_none()
        );
        assert_eq!(cron.list_jobs().expect("jobs").len(), 1);
    }

    #[test]
    fn accept_bad_schedule_and_skills_stay_pending() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let cron = CronStore::open(&dir.path().join("cron.db")).expect("cron store");
        let now = now();
        store
            .add_suggestion(
                "Bad",
                "d",
                "catalog",
                spec("p", "every monday 9am"),
                "kbad",
                &now,
            )
            .expect("add");
        assert!(store.accept("1", &cron, "UTC", &now).is_err());
        assert_eq!(store.list_pending().expect("pending").len(), 1);
        assert_eq!(cron.list_jobs().expect("jobs").len(), 0);

        let mut skill_spec = spec("p", "0 8 * * *");
        skill_spec.skills = vec!["some-skill".to_owned()];
        store
            .add_suggestion("Skillful", "d", "catalog", skill_spec, "kskill", &now)
            .expect("add2");
        let err = store
            .accept("2", &cron, "UTC", &now)
            .expect_err("skills refused");
        assert!(err.to_string().contains("some-skill"), "{err}");
        assert_eq!(store.list_pending().expect("pending").len(), 2);
    }

    #[test]
    fn corrupt_file_is_error_and_bytes_preserved() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let now = now();
        store
            .add_suggestion("Good", "d", "catalog", spec("p", "0 8 * * *"), "kg", &now)
            .expect("add");
        let path = store.path().to_path_buf();
        std::fs::write(&path, "{not json").expect("corrupt write");
        let before = std::fs::read(&path).expect("read corrupt");
        let err = store.list_pending().expect_err("corrupt surfaces");
        assert!(matches!(err, CronError::CorruptSuggestions { .. }), "{err}");
        // No verb overwrites the corrupt file.
        assert!(store.dismiss("1", &now).is_err());
        assert!(store.clear_resolved(&now).is_err());
        assert_eq!(std::fs::read(&path).expect("read after"), before);
    }

    #[test]
    fn catalog_seed_and_clear_semantics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let now = now();
        let created = store.seed_catalog(&now).expect("seed");
        assert_eq!(created.len(), CATALOG.len());
        assert_eq!(created[0].dedup_key, "catalog:daily-briefing");
        // Re-seed is idempotent.
        assert_eq!(store.seed_catalog(&now).expect("reseed").len(), 0);
        // Accept one (job store in same tempdir), dismiss another.
        let cron = CronStore::open(&dir.path().join("cron.db")).expect("cron");
        store
            .accept("1", &cron, "UTC", &now)
            .expect("accept")
            .expect("accepted");
        store.dismiss("2", &now).expect("dismiss");
        // Clear drops only the accepted record; dismissed retained.
        assert_eq!(store.clear_resolved(&now).expect("clear"), 1);
        let all = store.list_all().expect("all");
        assert!(all.iter().all(|s| s.status != STATUS_ACCEPTED));
        assert!(all.iter().any(|s| s.status == STATUS_DISMISSED));
        // Dismissed dedup still latched after clear.
        assert!(
            store
                .add_suggestion(
                    "Mail",
                    "d",
                    "catalog",
                    spec("p", "every 30m"),
                    "catalog:important-mail-monitor",
                    &now
                )
                .expect("re-add")
                .is_none()
        );
    }

    #[test]
    fn origin_deliver_maps_to_local_honestly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let cron = CronStore::open(&dir.path().join("cron.db")).expect("cron");
        let now = now();
        let mut origin_spec = spec("p", "0 8 * * *");
        origin_spec.deliver = "origin".to_owned();
        store
            .add_suggestion("Origin job", "d", "catalog", origin_spec, "kor", &now)
            .expect("add");
        let outcome = store
            .accept("1", &cron, "UTC", &now)
            .expect("accept")
            .expect("accepted");
        assert!(outcome.origin_mapped_to_local);
        assert_eq!(outcome.job.platform, "local");
    }

    #[cfg(unix)]
    #[test]
    fn written_file_mode_is_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = store_in(dir.path());
        let now = now();
        store
            .add_suggestion("Mode", "d", "catalog", spec("p", "0 8 * * *"), "km", &now)
            .expect("add");
        let mode = std::fs::metadata(store.path())
            .expect("meta")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
