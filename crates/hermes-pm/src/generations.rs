//! Environment generations under the pm home:
//!
//! ```text
//! <pm_home>/generations/<id>/venv/            (uv venv destination)
//! <pm_home>/generations/<id>/generation.json  (manifest, written LAST at publish)
//! <pm_home>/generations/<id>/.lease-managed   (GC eligibility marker)
//! <pm_home>/selected.json                     (selection, written after manifest)
//! <pm_home>/leases/<id>.lock                  (lease flock file, never unlinked)
//! <pm_home>/leases/<id>.json                  (lease record: generation, pid, time)
//! ```
//!
//! Port of the Python generation contract (`pm/packages.py` Venv at
//! `generations/<uuid>/venv`, `pm/runtime.py` selected.json-last,
//! `hermes_cli/runtime_state.py` collect_generations): a failed
//! build deletes only its own new generation; the selected
//! generation is never collected; a leased generation is never
//! collected; a generation without the lease-managed marker is
//! never collected (not ours to remove). GC here is keep-N newest
//! (task contract) instead of Python's day-age rule.

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use fd_lock::RwLock;
use serde::{Deserialize, Serialize};

use crate::durable::durable_write_str;
use crate::error::{PmError, PmResult};
use crate::lock::{now_unix_secs, pid_is_live};

/// Generations directory name inside the pm home.
pub const GENERATIONS_DIR: &str = "generations";
/// Leases directory name inside the pm home.
pub const LEASES_DIR: &str = "leases";
/// Manifest file name inside a generation directory.
pub const MANIFEST_FILENAME: &str = "generation.json";
/// Selection file name inside the pm home.
pub const SELECTED_FILENAME: &str = "selected.json";
/// Lease-managed marker file name inside a generation directory.
pub const LEASE_MANAGED_MARKER: &str = ".lease-managed";
/// Venv subdirectory name inside a generation directory.
pub const VENV_DIRNAME: &str = "venv";

static GEN_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Manifest of one built generation. Written last at publish time;
/// `created_at_unix` + resolved tool versions are the GC ordering
/// and audit surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationManifest {
    /// Generation id (directory name).
    pub id: String,
    /// Unix seconds when the generation was begun.
    pub created_at_unix: u64,
    /// Resolved `uv --version` output (prefix stripped), when probed.
    pub uv_version: Option<String>,
    /// Interpreter the environment was built for/with (caller-resolved
    /// rendering; pm does not guess interpreters).
    pub python: String,
    /// Canonical extras the generation was synced with.
    pub extras: Vec<String>,
}

/// Selection record (`selected.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedRecord {
    /// Selected generation id.
    pub generation: String,
    /// Unix seconds of selection.
    pub selected_at_unix: u64,
}

/// One generation as listed from disk. `manifest` is `None` when
/// the directory carries no manifest (unpublished/failed build) or
/// an unparsable one; `corrupt` distinguishes the two.
#[derive(Debug, Clone, PartialEq)]
pub struct ListedGeneration {
    /// Directory name.
    pub id: String,
    /// Parsed manifest, when present and valid.
    pub manifest: Option<GenerationManifest>,
    /// True when a manifest file exists but does not parse.
    pub corrupt: bool,
    /// True when `.lease-managed` marker exists (GC may consider it).
    pub lease_managed: bool,
}

impl ListedGeneration {
    /// GC ordering key: manifest creation time, 0 when unknown.
    pub fn created_at_unix(&self) -> u64 {
        self.manifest
            .as_ref()
            .map(|m| m.created_at_unix)
            .unwrap_or(0)
    }
}

/// Handle to a begun (not yet published) generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    /// Generation id.
    pub id: String,
    /// Generation directory.
    pub dir: PathBuf,
    /// Unix seconds when begun.
    pub created_at_unix: u64,
}

impl Generation {
    /// Venv destination inside this generation.
    pub fn venv_dir(&self) -> PathBuf {
        self.dir.join(VENV_DIRNAME)
    }
}

/// Outcome of a GC pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GcReport {
    /// Generation ids removed.
    pub removed: Vec<String>,
    /// Selected generation id kept (when one was selected).
    pub kept_selected: Option<String>,
    /// Unselected generations kept by the keep-N rule (incl. leased
    /// generations beyond keep-N, which are also in skipped_leased).
    pub kept_recent: Vec<String>,
    /// Generations beyond keep-N skipped because a lease pins them.
    pub skipped_leased: Vec<String>,
    /// Generations without the lease-managed marker (never removed).
    pub skipped_unmanaged: Vec<String>,
}

/// Generations root for a pm home.
pub fn generations_dir(home: &Path) -> PathBuf {
    home.join(GENERATIONS_DIR)
}

/// Leases root for a pm home.
pub fn leases_dir(home: &Path) -> PathBuf {
    home.join(LEASES_DIR)
}

fn generation_dir(home: &Path, id: &str) -> PathBuf {
    generations_dir(home).join(id)
}

/// Validate a generation id: `gen-<alnum/dash>` only, no separators,
/// no `..`. Anything else is refused before touching the disk.
pub fn validate_generation_id(id: &str) -> PmResult<String> {
    let ok = id.len() >= 5
        && id.starts_with("gen-")
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
    if !ok {
        return Err(PmError::InvalidGenerationId {
            id: id.to_owned(),
            reason: "must match gen-<alphanumerics and dashes>".into(),
        });
    }
    Ok(id.to_owned())
}

fn new_generation_id() -> String {
    let counter = GEN_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "gen-{}-{}-{counter:04}",
        now_unix_secs(),
        std::process::id()
    )
}

/// Begin a generation: create `generations/<id>/` exclusively.
/// Nothing is published yet; on build failure call
/// [`discard_generation`] to remove only this directory.
pub fn begin_generation(home: &Path) -> PmResult<Generation> {
    let root = generations_dir(home);
    std::fs::create_dir_all(&root).map_err(|e| PmError::io(root.clone(), e))?;
    for _ in 0..64 {
        let id = new_generation_id();
        let dir = root.join(&id);
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                return Ok(Generation {
                    id,
                    dir,
                    created_at_unix: now_unix_secs(),
                });
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(PmError::io(dir, e)),
        }
    }
    Err(PmError::InvalidGenerationId {
        id: new_generation_id(),
        reason: "could not allocate a unique generation directory".into(),
    })
}

/// Discard a begun/failed generation directory (only that id).
/// Missing directory is Ok (idempotent cleanup).
pub fn discard_generation(home: &Path, id: &str) -> PmResult<()> {
    let id = validate_generation_id(id)?;
    let dir = generation_dir(home, &id);
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(PmError::io(dir, e)),
    }
}

/// Publish a built generation: write `.lease-managed`, then the
/// manifest LAST (durable), mirroring Python's
/// manifest-then-selected-last ordering. The manifest id must
/// match the directory. Caller builds the venv between
/// [`begin_generation`] and this call.
pub fn publish_generation(home: &Path, manifest: &GenerationManifest) -> PmResult<PathBuf> {
    let id = validate_generation_id(&manifest.id)?;
    if manifest.id != id {
        return Err(PmError::InvalidGenerationId {
            id: manifest.id.clone(),
            reason: "manifest id does not match validated id".into(),
        });
    }
    let dir = generation_dir(home, &id);
    if !dir.is_dir() {
        return Err(PmError::GenerationNotFound { id: id.clone() });
    }
    durable_write_str(&dir.join(LEASE_MANAGED_MARKER), "")?;
    let json = serde_json::to_string_pretty(manifest).map_err(|e| PmError::InvalidData {
        detail: format!("manifest serialize: {e}"),
    })?;
    let manifest_path = dir.join(MANIFEST_FILENAME);
    durable_write_str(&manifest_path, &json)?;
    Ok(manifest_path)
}

/// Read one generation's manifest. `Ok(None)` when no manifest file
/// exists; corrupt manifests are [`PmError::CorruptManifest`].
pub fn read_manifest(home: &Path, id: &str) -> PmResult<Option<GenerationManifest>> {
    let id = validate_generation_id(id)?;
    let path = generation_dir(home, &id).join(MANIFEST_FILENAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(PmError::io(path, e)),
    };
    serde_json::from_str::<GenerationManifest>(&text)
        .map(Some)
        .map_err(|e| PmError::CorruptManifest {
            id: id.clone(),
            detail: format!("{e}"),
        })
}

/// List generation directories under the pm home, newest first
/// (manifest creation time, then id). Corrupt manifests list with
/// `manifest: None, corrupt: true` — listing never panics and
/// never errors on one bad generation.
pub fn list_generations(home: &Path) -> PmResult<Vec<ListedGeneration>> {
    let root = generations_dir(home);
    let entries = match std::fs::read_dir(&root) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(PmError::io(root, e)),
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| PmError::io(root.clone(), e))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| PmError::io(path.clone(), e))?;
        if !file_type.is_dir() {
            continue;
        }
        let id = entry.file_name().to_string_lossy().into_owned();
        let (manifest, corrupt) = match read_manifest(home, &id) {
            Ok(m) => (m, false),
            Err(PmError::CorruptManifest { .. }) => (None, true),
            Err(_) => (None, true),
        };
        out.push(ListedGeneration {
            lease_managed: path.join(LEASE_MANAGED_MARKER).is_file(),
            id,
            manifest,
            corrupt,
        });
    }
    out.sort_by(|a, b| {
        b.created_at_unix()
            .cmp(&a.created_at_unix())
            .then_with(|| b.id.cmp(&a.id))
    });
    Ok(out)
}

/// Read the current selection. `Ok(None)` when nothing selected.
/// A malformed selection file is an error (never silently
/// "nothing selected" when bytes exist).
pub fn read_selected(home: &Path) -> PmResult<Option<SelectedRecord>> {
    let path = home.join(SELECTED_FILENAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(PmError::io(path, e)),
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    serde_json::from_str::<SelectedRecord>(&text)
        .map(Some)
        .map_err(|e| PmError::InvalidData {
            detail: format!("selected.json parse: {e}"),
        })
}

/// Select a published generation: requires a valid manifest, then
/// writes `selected.json` durably (last, after the manifest).
pub fn select_generation(home: &Path, id: &str) -> PmResult<SelectedRecord> {
    let id = validate_generation_id(id)?;
    let manifest =
        read_manifest(home, &id)?.ok_or_else(|| PmError::GenerationNotFound { id: id.clone() })?;
    let record = SelectedRecord {
        generation: manifest.id,
        selected_at_unix: now_unix_secs(),
    };
    let json = serde_json::to_string_pretty(&record).map_err(|e| PmError::InvalidData {
        detail: format!("selected serialize: {e}"),
    })?;
    durable_write_str(&home.join(SELECTED_FILENAME), &json)?;
    Ok(record)
}

/// Lease record (`leases/<id>.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseRecord {
    /// Leased generation id.
    pub generation: String,
    /// Holder pid.
    pub pid: u32,
    /// Unix seconds when leased.
    pub acquired_at_unix: u64,
}

/// Owning handle to one generation lease. The flock lives as long
/// as the fd; dropping releases it (crash-safe via OS flock).
/// A generation with any live lease is never GC'd.
pub struct GenerationLease {
    id: String,
    record_path: PathBuf,
    record: LeaseRecord,
    _lock_file: RwLock<File>,
}

impl std::fmt::Debug for GenerationLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerationLease")
            .field("id", &self.id)
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

impl GenerationLease {
    /// Generation id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Lease record written under `leases/`.
    pub fn record(&self) -> &LeaseRecord {
        &self.record
    }
}

impl Drop for GenerationLease {
    fn drop(&mut self) {
        // Remove the record only when it still names this pid; the
        // .lock inode is deliberately kept (splitting the lock).
        if let Ok(text) = std::fs::read_to_string(&self.record_path)
            && let Ok(record) = serde_json::from_str::<LeaseRecord>(&text)
            && record.pid == self.record.pid
        {
            let _ = std::fs::remove_file(&self.record_path);
        }
    }
}

fn lease_lock_path(home: &Path, id: &str) -> PathBuf {
    leases_dir(home).join(format!("{id}.lock"))
}

fn lease_record_path(home: &Path, id: &str) -> PathBuf {
    leases_dir(home).join(format!("{id}.json"))
}

/// Try to lease a generation (non-blocking). Fails with
/// [`PmError::GenerationLeased`] when another holder owns the
/// lease flock. The generation must exist as a directory.
pub fn lease_generation(home: &Path, id: &str) -> PmResult<GenerationLease> {
    let id = validate_generation_id(id)?;
    if !generation_dir(home, &id).is_dir() {
        return Err(PmError::GenerationNotFound { id });
    }
    let dir = leases_dir(home);
    std::fs::create_dir_all(&dir).map_err(|e| PmError::io(dir.clone(), e))?;
    let lock_path = lease_lock_path(home, &id);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| PmError::io(lock_path.clone(), e))?;
    let mut lock = RwLock::new(file);
    match lock.try_write() {
        Ok(guard) => std::mem::forget(guard),
        Err(source) if source.kind() == ErrorKind::WouldBlock => {
            return Err(PmError::GenerationLeased { id });
        }
        Err(source) => return Err(PmError::io(lock_path, source)),
    }
    let record = LeaseRecord {
        generation: id.clone(),
        pid: std::process::id(),
        acquired_at_unix: now_unix_secs(),
    };
    let record_path = lease_record_path(home, &id);
    let json = serde_json::to_string(&record).map_err(|e| PmError::InvalidData {
        detail: format!("lease record serialize: {e}"),
    })?;
    durable_write_str(&record_path, &json)?;
    Ok(GenerationLease {
        id,
        record_path,
        record,
        _lock_file: lock,
    })
}

/// Probe whether a generation currently has a live lease, without
/// taking one (a won probe is released immediately). A stale lease
/// record whose flock is free reads as unleased — the flock is
/// authoritative (Python `_prune_unlocked_leases` parity).
pub fn is_leased(home: &Path, id: &str) -> bool {
    let id = match validate_generation_id(id) {
        Ok(id) => id,
        Err(_) => return false,
    };
    let lock_path = lease_lock_path(home, &id);
    let Ok(file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
    else {
        return false;
    };
    let mut lock = RwLock::new(file);
    match lock.try_write() {
        Ok(_guard) => false,
        Err(source) => source.kind() == ErrorKind::WouldBlock,
    }
}

/// Read a lease record, if present and parsable. Diagnostic only;
/// lease truth is the flock (see [`is_leased`]).
pub fn read_lease_record(home: &Path, id: &str) -> Option<LeaseRecord> {
    let id = validate_generation_id(id).ok()?;
    let text = std::fs::read_to_string(lease_record_path(home, &id)).ok()?;
    serde_json::from_str::<LeaseRecord>(&text).ok()
}

/// Recorded lease pid liveness (diagnostics): true when a lease
/// record exists, parses, and its pid is live.
pub fn lease_record_pid_is_live(home: &Path, id: &str) -> bool {
    match read_lease_record(home, id) {
        Some(record) => pid_is_live(record.pid),
        None => false,
    }
}

/// GC generations: keep the selected generation always; keep the
/// newest `keep_n` unselected generations; remove the rest when
/// unleased AND lease-managed. Leased and unmanaged generations
/// beyond keep-N are reported, never removed. Corrupt-manifest
/// generations sort oldest (created 0) and are removable only with
/// the marker present. Lease records of removed generations are
/// pruned. Caller should hold the pm lock for a race-free pass
/// (recorded contract; this fn does not take it itself).
pub fn collect_generations(home: &Path, keep_n: usize) -> PmResult<GcReport> {
    let listed = list_generations(home)?;
    let selected = read_selected(home)?.map(|s| s.generation);
    let mut report = GcReport {
        kept_selected: selected.clone(),
        ..Default::default()
    };
    let mut kept_slots = 0usize;
    for generation in &listed {
        if selected.as_deref() == Some(generation.id.as_str()) {
            continue; // always kept, never counted against keep-N
        }
        if kept_slots < keep_n {
            kept_slots += 1;
            report.kept_recent.push(generation.id.clone());
            continue;
        }
        if !generation.lease_managed {
            report.skipped_unmanaged.push(generation.id.clone());
            continue;
        }
        if is_leased(home, &generation.id) {
            report.skipped_leased.push(generation.id.clone());
            continue;
        }
        let dir = generation_dir(home, &generation.id);
        std::fs::remove_dir_all(&dir).map_err(|e| PmError::io(dir, e))?;
        let _ = std::fs::remove_file(lease_record_path(home, &generation.id));
        report.removed.push(generation.id.clone());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(id: &str, created: u64) -> GenerationManifest {
        GenerationManifest {
            id: id.to_owned(),
            created_at_unix: created,
            uv_version: Some("0.9.42".into()),
            python: "/opt/python3.14".into(),
            extras: vec!["web".into()],
        }
    }

    fn published(home: &Path, created: u64) -> String {
        let generation = begin_generation(home).expect("begin");
        std::fs::create_dir_all(generation.venv_dir()).expect("venv dir");
        publish_generation(home, &manifest(&generation.id, created)).expect("publish");
        generation.id
    }

    #[test]
    fn publish_then_select_roundtrip_manifest_last() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let id = published(home, 1_700_000_000);
        let read = read_manifest(home, &id)
            .expect("read manifest")
            .expect("present");
        assert_eq!(read.created_at_unix, 1_700_000_000);
        assert_eq!(read.uv_version.as_deref(), Some("0.9.42"));
        assert!(
            generation_dir(home, &id)
                .join(LEASE_MANAGED_MARKER)
                .is_file()
        );
        assert!(read_selected(home).expect("selected").is_none());
        let selected = select_generation(home, &id).expect("select");
        assert_eq!(selected.generation, id);
        assert_eq!(
            read_selected(home)
                .expect("re-read")
                .expect("some")
                .generation,
            id
        );
    }

    #[test]
    fn discard_removes_only_its_own_generation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let keep = published(home, 100);
        let drop_gen = begin_generation(home).expect("begin");
        discard_generation(home, &drop_gen.id).expect("discard");
        assert!(!generation_dir(home, &drop_gen.id).exists());
        assert!(generation_dir(home, &keep).exists());
        // Idempotent: discarding again is Ok.
        discard_generation(home, &drop_gen.id).expect("discard again");
        // Traversal-shaped ids are refused.
        let err = discard_generation(home, "../escape").expect_err("traversal");
        assert!(
            matches!(err, PmError::InvalidGenerationId { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn selecting_unpublished_or_unknown_generation_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let generation = begin_generation(home).expect("begin");
        let err = select_generation(home, &generation.id).expect_err("no manifest yet");
        assert!(matches!(err, PmError::GenerationNotFound { .. }), "{err:?}");
        let err = select_generation(home, "gen-9999-1-0000").expect_err("unknown");
        assert!(matches!(err, PmError::GenerationNotFound { .. }), "{err:?}");
    }

    #[test]
    fn lease_excludes_second_holder_and_drop_releases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let id = published(home, 100);
        assert!(!is_leased(home, &id));
        {
            let lease = lease_generation(home, &id).expect("lease");
            assert_eq!(lease.id(), id.as_str());
            assert!(is_leased(home, &id));
            assert!(lease_record_pid_is_live(home, &id));
            let err = lease_generation(home, &id).expect_err("second lease refused");
            assert!(matches!(err, PmError::GenerationLeased { .. }), "{err:?}");
        }
        assert!(!is_leased(home, &id), "drop releases");
        assert!(read_lease_record(home, &id).is_none(), "record cleaned");
        let err = lease_generation(home, "gen-1-2-0003").expect_err("unknown gen");
        assert!(matches!(err, PmError::GenerationNotFound { .. }), "{err:?}");
    }

    #[test]
    fn gc_keeps_selected_and_newest_n_removes_older_unleased() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let g100 = published(home, 100);
        let g200 = published(home, 200);
        let g300 = published(home, 300);
        let g400 = published(home, 400);
        select_generation(home, &g100).expect("select oldest");
        let report = collect_generations(home, 1).expect("gc");
        assert_eq!(report.kept_selected.as_deref(), Some(g100.as_str()));
        assert_eq!(report.kept_recent, vec![g400.clone()]);
        assert_eq!(report.removed, vec![g300.clone(), g200.clone()]);
        assert!(report.skipped_leased.is_empty());
        assert!(generation_dir(home, &g100).exists(), "selected stays");
        assert!(generation_dir(home, &g400).exists());
        assert!(!generation_dir(home, &g300).exists());
        assert!(!generation_dir(home, &g200).exists());
        let remaining = list_generations(home).expect("list");
        assert_eq!(remaining.len(), 2);
        // Newest first ordering.
        assert_eq!(remaining[0].id, g400);
    }

    #[test]
    fn gc_never_removes_leased_or_unmanaged_beyond_keep_n() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let g100 = published(home, 100);
        let g200 = published(home, 200);
        let g300 = published(home, 300);
        // Unmanaged: begun, never published (no marker).
        let unmanaged = begin_generation(home).expect("begin unmanaged");
        let _lease = lease_generation(home, &g200).expect("lease g200");
        let report = collect_generations(home, 0).expect("gc keep 0");
        assert!(report.removed.contains(&g300), "unleased managed removed");
        assert_eq!(report.skipped_leased, vec![g200.clone()], "leased skipped");
        assert!(
            report.skipped_unmanaged.contains(&unmanaged.id),
            "unmanaged skipped: {:?}",
            report.skipped_unmanaged
        );
        assert!(generation_dir(home, &g200).exists());
        assert!(generation_dir(home, &unmanaged.id).exists());
        // g100 is unleased+managed beyond keep-0: removed like g300.
        assert!(report.removed.contains(&g100), "unleased managed removed");
        assert!(!generation_dir(home, &g100).exists());
    }

    #[test]
    fn corrupt_manifest_lists_without_panic_and_gc_skips_unmanaged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let generation = begin_generation(home).expect("begin");
        std::fs::write(generation.dir.join(MANIFEST_FILENAME), "{not json").expect("seed corrupt");
        let listed = list_generations(home).expect("list corrupt");
        assert_eq!(listed.len(), 1);
        assert!(listed[0].corrupt);
        assert!(listed[0].manifest.is_none());
        let err = read_manifest(home, &generation.id).expect_err("corrupt read errors");
        assert!(matches!(err, PmError::CorruptManifest { .. }), "{err:?}");
        // No marker -> GC must not remove it.
        let report = collect_generations(home, 0).expect("gc");
        assert_eq!(report.skipped_unmanaged, vec![generation.id.clone()]);
        assert!(report.removed.is_empty());
    }

    #[test]
    fn gc_on_empty_home_is_empty_report() {
        let dir = tempfile::tempdir().expect("tempdir");
        let report = collect_generations(dir.path(), 3).expect("gc empty");
        assert_eq!(report, GcReport::default());
    }

    #[test]
    fn malformed_selected_file_errors_not_silent_none() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(SELECTED_FILENAME), "garbage{").expect("seed");
        let err = read_selected(dir.path()).expect_err("malformed selected");
        assert!(matches!(err, PmError::InvalidData { .. }), "{err:?}");
    }
}
