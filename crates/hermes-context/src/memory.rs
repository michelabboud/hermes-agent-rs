//! Bounded curated memory store, ported (subset) from Python
//! `tools/memory_tool_store.py::MemoryStore`.
//!
//! File format mirrors Python exactly: entries joined by
//! [`ENTRY_DELIMITER`] (`"\n§\n"`), parse strips whitespace and drops
//! empties, BOM tolerated. Caps mirror Python (`memory` 2200 chars,
//! `user` 1375 chars, counted over the delimiter-joined text in Unicode
//! scalar values, Python `len(str)` semantics).
//!
//! One deliberate Wave 2 deviation from Python: Python refuses an `add`
//! that would exceed the total cap (the model must consolidate first);
//! this store evicts oldest-first until the new entry fits, per the
//! Wave 2 package spec. A single entry larger than the per-entry cap is
//! still refused.
//!
//! DB ownership: this store owns exactly one plain-text file at the
//! injected path (tests use a `TempDir` file). It never opens any other
//! component's DB and has no default path — no `~/.hermes` access.

use std::fmt;
use std::path::{Path, PathBuf};

/// Entry separator in the memory file (Python `ENTRY_DELIMITER`).
pub const ENTRY_DELIMITER: &str = "\n§\n";

/// Default total char cap for the `memory` target (Python
/// `memory_char_limit` default).
pub const DEFAULT_MEMORY_CHAR_LIMIT: usize = 2200;

/// Default total char cap for the `user` target (Python
/// `user_char_limit` default).
pub const DEFAULT_USER_CHAR_LIMIT: usize = 1375;

/// Block header for the `memory` target (Python `MEMORY_BLOCK_HEADERS`).
pub const MEMORY_BLOCK_HEADER: &str = "MEMORY (your personal notes)";

/// Block header for the `user` target (Python `MEMORY_BLOCK_HEADERS`).
pub const USER_BLOCK_HEADER: &str = "USER PROFILE (who the user is)";

/// Profile memory file name for the `memory` target
/// (`<profile_home>/memories/MEMORY.md` in Python).
pub const MEMORY_FILE_NAME: &str = "MEMORY.md";

/// Profile memory file name for the `user` target
/// (`<profile_home>/memories/USER.md` in Python).
pub const USER_FILE_NAME: &str = "USER.md";

/// Which curated store a [`MemoryStore`] instance backs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTarget {
    /// Personal notes (`MEMORY.md` in Python).
    Memory,
    /// User profile (`USER.md` in Python).
    User,
}

impl MemoryTarget {
    /// Block header line for this target.
    pub fn header(&self) -> &'static str {
        match self {
            MemoryTarget::Memory => MEMORY_BLOCK_HEADER,
            MemoryTarget::User => USER_BLOCK_HEADER,
        }
    }

    /// Python tool target name (`"memory"` / `"user"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryTarget::Memory => "memory",
            MemoryTarget::User => "user",
        }
    }

    /// Profile file name (`MEMORY.md` / `USER.md`) under the profile's
    /// `memories/` directory.
    pub fn file_name(&self) -> &'static str {
        match self {
            MemoryTarget::Memory => MEMORY_FILE_NAME,
            MemoryTarget::User => USER_FILE_NAME,
        }
    }
}

/// Char caps for one store (Python `memory_char_limit` /
/// `user_char_limit` subset, plus the Wave 2 per-entry cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryCaps {
    /// Per-entry char cap; a larger single entry is refused.
    pub per_entry_char_cap: usize,
    /// Total cap over the delimiter-joined entries.
    pub total_char_cap: usize,
}

impl MemoryCaps {
    /// Caps for the `memory` target (per-entry defaults to the total cap,
    /// matching Python where one entry over the whole-store limit is the
    /// drift case).
    pub fn memory() -> Self {
        Self {
            per_entry_char_cap: DEFAULT_MEMORY_CHAR_LIMIT,
            total_char_cap: DEFAULT_MEMORY_CHAR_LIMIT,
        }
    }

    /// Caps for the `user` target.
    pub fn user() -> Self {
        Self {
            per_entry_char_cap: DEFAULT_USER_CHAR_LIMIT,
            total_char_cap: DEFAULT_USER_CHAR_LIMIT,
        }
    }

    /// Explicit caps; per-entry is clamped to at most the total cap and
    /// both clamp to at least the delimiter length so `add` can always
    /// make progress with a minimal entry.
    pub fn new(per_entry_char_cap: usize, total_char_cap: usize) -> Self {
        let total = total_char_cap.max(char_count(ENTRY_DELIMITER));
        Self {
            per_entry_char_cap: per_entry_char_cap.clamp(1, total),
            total_char_cap: total,
        }
    }

    /// Caps for a target with its Python defaults.
    pub fn for_target(target: MemoryTarget) -> Self {
        match target {
            MemoryTarget::Memory => Self::memory(),
            MemoryTarget::User => Self::user(),
        }
    }
}

/// Char count in Unicode scalar values (Python `len(str)`).
pub fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// Delimiter-joined char count of `entries` (Python `_char_count`).
pub fn joined_char_count(entries: &[String]) -> usize {
    if entries.is_empty() {
        return 0;
    }
    entries.iter().map(|e| char_count(e)).sum::<usize>()
        + char_count(ENTRY_DELIMITER) * (entries.len() - 1)
}

/// Bound `entries` to `total_char_cap` over the delimiter-joined text,
/// newest-first: walk from the newest entry backward, skipping any
/// single entry larger than the cap and any entry that would push the
/// joined total over the cap, then restore stored (oldest-first) order
/// among the kept entries.
///
/// This mirrors [`MemoryStore::add`]'s oldest-first eviction so the
/// newest facts survive a hand-oversized file. It is a deliberate
/// deviation from Python's keep-oversized-load behavior (see
/// [`MemoryStore::from_entries`]): the prompt path must never render a
/// block over its stated cap, so the loader bounds here instead.
pub fn bound_entries(entries: &[String], total_char_cap: usize) -> Vec<String> {
    let delimiter_chars = char_count(ENTRY_DELIMITER);
    let mut kept_newest_first: Vec<String> = Vec::new();
    let mut joined_total: usize = 0;
    for entry in entries.iter().rev() {
        let entry_chars = char_count(entry);
        if entry_chars == 0 || entry_chars > total_char_cap {
            continue;
        }
        let extra = if kept_newest_first.is_empty() {
            entry_chars
        } else {
            entry_chars + delimiter_chars
        };
        if joined_total + extra > total_char_cap {
            continue;
        }
        joined_total += extra;
        kept_newest_first.push(entry.clone());
    }
    kept_newest_first.reverse();
    kept_newest_first
}

/// Parse raw memory-file text into entries (Python `_parse_entries`):
/// split on the full delimiter, strip, drop empties.
pub fn parse_entries(raw: &str) -> Vec<String> {
    raw.split(ENTRY_DELIMITER)
        .map(|e| e.trim().to_owned())
        .filter(|e| !e.is_empty())
        .collect()
}

/// Usage indicator for the block header (Python `_usage_pct` subset):
/// `"<pct>% — <current>/<limit> chars"`.
pub fn usage_pct(current: usize, limit: usize) -> String {
    let pct = current
        .checked_mul(100)
        .and_then(|n| n.checked_div(limit))
        .map_or(0, |v| v.min(100));
    format!(
        "{pct}% — {}/{} chars",
        crate::marker::group_thousands(current),
        crate::marker::group_thousands(limit)
    )
}

/// Render the system-prompt block for `entries` under `target` (Python
/// `_render_block`); empty string when there are no entries.
pub fn render_block(target: MemoryTarget, entries: &[String], caps: &MemoryCaps) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let content = entries.join(ENTRY_DELIMITER);
    let sep = "═".repeat(46);
    format!(
        "{sep}\n{} [{}]\n{sep}\n{content}",
        target.header(),
        usage_pct(char_count(&content), caps.total_char_cap)
    )
}

/// Errors from [`MemoryStore`] operations.
#[derive(Debug)]
pub enum MemoryError {
    /// Entry content is empty after trimming.
    EmptyContent,
    /// Entry exceeds the per-entry char cap (or the total cap alone).
    EntryTooLarge {
        /// Char count of the rejected entry.
        entry_chars: usize,
        /// Per-entry cap that bound the check.
        per_entry_char_cap: usize,
    },
    /// No entry contains the removal needle.
    NotFound {
        /// The needle that matched nothing.
        needle: String,
    },
    /// File I/O failed (`load` read error other than missing, or persist).
    Io(std::io::Error),
    /// Memory file bytes are not valid UTF-8 (strict decode, Python
    /// `_read_raw_checked` refuses lossy reads on write paths).
    InvalidUtf8,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryError::EmptyContent => write!(f, "Content cannot be empty."),
            MemoryError::EntryTooLarge {
                entry_chars,
                per_entry_char_cap,
            } => write!(
                f,
                "Entry of {entry_chars} chars exceeds the per-entry limit of {per_entry_char_cap} chars."
            ),
            MemoryError::NotFound { needle } => {
                write!(f, "No entry matched '{needle}'.")
            }
            MemoryError::Io(err) => write!(f, "Memory file I/O error: {err}"),
            MemoryError::InvalidUtf8 => write!(f, "Memory file is not valid UTF-8."),
        }
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MemoryError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for MemoryError {
    fn from(err: std::io::Error) -> Self {
        MemoryError::Io(err)
    }
}

/// Result of a successful [`MemoryStore::add`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddOutcome {
    /// `false` when the entry already existed and nothing changed.
    pub added: bool,
    /// Oldest-first entries evicted to make room, in eviction order.
    pub evicted: Vec<String>,
}

/// Bounded curated memory: in-memory entries plus optional file backing
/// at one injected path. `_system_prompt_snapshot` mirrors Python: the
/// frozen block captured at [`load`](Self::load) (or construction from
/// entries); live writes never touch it, preserving prefix-cache
/// stability. Call [`refresh_snapshot`](Self::refresh_snapshot) (Python:
/// `invalidate_system_prompt` reload) to re-freeze.
#[derive(Debug, Clone)]
pub struct MemoryStore {
    target: MemoryTarget,
    caps: MemoryCaps,
    path: Option<PathBuf>,
    entries: Vec<String>,
    snapshot_block: String,
}

impl MemoryStore {
    /// In-memory store with no file backing.
    pub fn in_memory(target: MemoryTarget, caps: MemoryCaps) -> Self {
        Self {
            target,
            caps,
            path: None,
            entries: Vec::new(),
            snapshot_block: String::new(),
        }
    }

    /// In-memory store pre-seeded with entries (snapshot frozen from
    /// them). Entries are trimmed, empties dropped, duplicates removed
    /// keeping first occurrence (Python load semantics); the total cap
    /// is not enforced on seed — Python warns and keeps oversized loads,
    /// and eviction applies from the next `add`.
    pub fn from_entries(target: MemoryTarget, caps: MemoryCaps, entries: Vec<String>) -> Self {
        let mut store = Self::in_memory(target, caps);
        store.entries = dedupe(
            entries
                .iter()
                .map(|e| e.trim().to_owned())
                .filter(|e| !e.is_empty())
                .collect(),
        );
        store.refresh_snapshot();
        store
    }

    /// File-backed store owning exactly `path` (no file is created until
    /// [`load`](Self::load) finds one or a write persists). The caller
    /// chooses the path; tests pass a `TempDir` file.
    pub fn file_backed(target: MemoryTarget, caps: MemoryCaps, path: impl Into<PathBuf>) -> Self {
        Self {
            target,
            caps,
            path: Some(path.into()),
            entries: Vec::new(),
            snapshot_block: String::new(),
        }
    }

    /// Which target this store backs.
    pub fn target(&self) -> MemoryTarget {
        self.target
    }

    /// Caps in force.
    pub fn caps(&self) -> &MemoryCaps {
        &self.caps
    }

    /// Backing file path, if any.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Live entries in stored order (oldest first).
    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    /// Delimiter-joined char count of live entries (Python
    /// `_char_count`).
    pub fn char_count(&self) -> usize {
        joined_char_count(&self.entries)
    }

    /// Usage indicator for live entries (Python `_usage_pct`).
    pub fn usage(&self) -> String {
        usage_pct(self.char_count(), self.caps.total_char_cap)
    }

    /// Frozen system-prompt block from load/construction time; `None`
    /// when the snapshot is empty (Python `format_for_system_prompt`).
    pub fn format_for_system_prompt(&self) -> Option<String> {
        if self.snapshot_block.is_empty() {
            None
        } else {
            Some(self.snapshot_block.clone())
        }
    }

    /// Render the live entries as a system-prompt block right now
    /// (audit/debug; the prompt path uses the frozen snapshot).
    pub fn format_live(&self) -> Option<String> {
        let block = render_block(self.target, &self.entries, &self.caps);
        if block.is_empty() { None } else { Some(block) }
    }

    /// Re-freeze the snapshot from live entries.
    pub fn refresh_snapshot(&mut self) {
        self.snapshot_block = render_block(self.target, &self.entries, &self.caps);
    }

    /// Load entries from the backing file and freeze the snapshot
    /// (Python `load_from_disk` subset). A missing file loads as empty.
    /// In-memory stores just re-freeze. Returns the entry count.
    pub fn load(&mut self) -> Result<usize, MemoryError> {
        if let Some(path) = &self.path {
            self.entries = read_entries(path)?;
        }
        self.refresh_snapshot();
        Ok(self.entries.len())
    }

    /// Append a trimmed entry, evicting oldest entries until it fits.
    /// A duplicate is a no-op. File-backed stores use the current on-disk entries.
    pub fn add(&mut self, content: &str) -> Result<AddOutcome, MemoryError> {
        self.mutate(|entries, caps| append_entry(entries, caps, content))
    }

    /// Remove the first entry containing `needle`. Returns the removed entry.
    pub fn remove(&mut self, needle: &str) -> Result<String, MemoryError> {
        self.mutate(|entries, _| Ok(entries.remove(find_entry(entries, needle)?)))
    }

    /// Replace the first occurrence of `needle` in the first matching entry.
    /// The edited entry moves to the end, with the same limits and duplicate
    /// handling as an add. Both changes are published together.
    pub fn patch(&mut self, needle: &str, replacement: &str) -> Result<(), MemoryError> {
        self.mutate(|entries, caps| {
            let index = find_entry(entries, needle)?;
            let entry = entries.remove(index);
            let patched = entry.replacen(needle.trim(), replacement, 1);
            append_entry(entries, caps, &patched)?;
            Ok(())
        })
    }

    /// Remove a memory file, serializing with other writes to it. A missing
    /// file is already reset. The sidecar lock remains.
    pub fn reset_file(path: &Path) -> Result<bool, MemoryError> {
        let _lock = crate::profile_file_lock::ProfileFileLock::acquire(path)?;
        match std::fs::metadata(path) {
            Ok(metadata) if metadata.is_file() => {
                std::fs::remove_file(path)?;
                Ok(true)
            }
            Ok(_) => Ok(false),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Publish a staged whole-file restore beside its destination, using
    /// the same lock as entry edits and reset.
    pub fn publish_staged(staged: &Path, destination: &Path) -> Result<(), MemoryError> {
        Ok(crate::profile_file_lock::publish_staged(
            staged,
            destination,
        )?)
    }

    fn mutate<T>(
        &mut self,
        edit: impl FnOnce(&mut Vec<String>, &MemoryCaps) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        let _lock = self
            .path
            .as_deref()
            .map(crate::profile_file_lock::ProfileFileLock::acquire)
            .transpose()?;
        let current = match &self.path {
            Some(path) => read_entries(path)?,
            None => self.entries.clone(),
        };
        let mut next = current.clone();
        let result = edit(&mut next, &self.caps)?;
        if let Some(path) = &self.path
            && next != current
        {
            atomic_write(path, &next.join(ENTRY_DELIMITER))?;
        }
        self.entries = next;
        Ok(result)
    }
}

/// Load one profile memory target's facts for prompt injection:
/// `<profile_home>/memories/<file>` parsed via [`MemoryStore`] (strict
/// UTF-8 with BOM tolerance, within-file dedupe keeping first
/// occurrence) and bounded to the target's default total cap via
/// [`bound_entries`].
///
/// A missing directory or file loads as an empty vec (never an error).
/// Invalid UTF-8 and other I/O errors surface as [`MemoryError`] so the
/// caller can fail open per target (seed without that block) instead of
/// blocking prompt assembly.
pub fn load_profile_memory_facts(
    profile_home: &Path,
    target: MemoryTarget,
) -> Result<Vec<String>, MemoryError> {
    let caps = MemoryCaps::for_target(target);
    let path = profile_home.join("memories").join(target.file_name());
    let mut store = MemoryStore::file_backed(target, caps, path);
    store.load()?;
    Ok(bound_entries(store.entries(), caps.total_char_cap))
}

fn dedupe(entries: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    entries
        .into_iter()
        .filter(|e| seen.insert(e.clone()))
        .collect()
}

/// Strict UTF-8 decode with BOM tolerance (Python `utf-8-sig` read in
/// `_read_raw_checked`).
fn decode_memory_bytes(bytes: &[u8]) -> Result<String, MemoryError> {
    let text = std::str::from_utf8(bytes).map_err(|_| MemoryError::InvalidUtf8)?;
    Ok(text.strip_prefix('\u{feff}').unwrap_or(text).to_owned())
}

fn read_entries(path: &Path) -> Result<Vec<String>, MemoryError> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(dedupe(parse_entries(&decode_memory_bytes(&bytes)?))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.into()),
    }
}

fn find_entry(entries: &[String], needle: &str) -> Result<usize, MemoryError> {
    let needle = needle.trim();
    if needle.is_empty() {
        return Err(MemoryError::EmptyContent);
    }
    entries
        .iter()
        .position(|entry| entry.contains(needle))
        .ok_or_else(|| MemoryError::NotFound {
            needle: needle.to_owned(),
        })
}

fn append_entry(
    entries: &mut Vec<String>,
    caps: &MemoryCaps,
    content: &str,
) -> Result<AddOutcome, MemoryError> {
    let content = content.trim();
    if content.is_empty() {
        return Err(MemoryError::EmptyContent);
    }
    let entry_chars = char_count(content);
    if entry_chars > caps.per_entry_char_cap || entry_chars > caps.total_char_cap {
        return Err(MemoryError::EntryTooLarge {
            entry_chars,
            per_entry_char_cap: caps.per_entry_char_cap,
        });
    }
    if entries.iter().any(|entry| entry == content) {
        return Ok(AddOutcome {
            added: false,
            evicted: Vec::new(),
        });
    }
    entries.push(content.to_owned());
    let mut evicted = Vec::new();
    while joined_char_count(entries) > caps.total_char_cap && entries.len() > 1 {
        evicted.push(entries.remove(0));
    }
    Ok(AddOutcome {
        added: true,
        evicted,
    })
}

fn atomic_write(path: &Path, text: &str) -> Result<(), MemoryError> {
    use std::fs::OpenOptions;
    use std::io::{Error, ErrorKind, Write as _};
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGED_ID: AtomicU64 = AtomicU64::new(0);
    let base = path
        .file_name()
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "memory path has no filename"))?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let (staged, mut file) = loop {
        let id = STAGED_ID.fetch_add(1, Ordering::Relaxed);
        let mut name = std::ffi::OsString::from(".");
        name.push(base);
        name.push(format!(".tmp.{}-{id}", std::process::id()));
        let staged = path.with_file_name(name);
        match options.open(&staged) {
            Ok(file) => break (staged, file),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = written.and_then(|()| std::fs::rename(&staged, path)) {
        if let Err(cleanup) = std::fs::remove_file(&staged) {
            return Err(Error::new(
                error.kind(),
                format!(
                    "{error}; could not remove staged memory file {}: {cleanup}",
                    staged.display()
                ),
            )
            .into());
        }
        return Err(error.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_with(entries: &[&str], caps: MemoryCaps) -> MemoryStore {
        MemoryStore::from_entries(
            MemoryTarget::Memory,
            caps,
            entries.iter().map(|e| (*e).to_owned()).collect(),
        )
    }

    use crate::profile_file_lock::tests::{TEST_ACTION, TEST_PATH, Worker, wait_for_start};

    #[test]
    fn memory_writer_process() {
        let Some(path) = std::env::var_os(TEST_PATH) else {
            return;
        };
        let mut store = MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::memory(), path);
        store.load().unwrap();
        let action = std::env::var(TEST_ACTION).unwrap();
        wait_for_start();
        if action == "patch in unwritable directory" {
            let error = store.patch("original", "edited").unwrap_err();
            assert!(
                matches!(error, MemoryError::Io(error) if error.kind() == std::io::ErrorKind::PermissionDenied)
            );
            assert_eq!(store.entries(), ["original", "keep"]);
        } else {
            store.add(&action).unwrap();
        }
    }

    #[test]
    fn simultaneous_memory_additions_survive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        std::fs::write(&path, "original").unwrap();
        let test = "memory::tests::memory_writer_process";
        let mut first = Worker::spawn(test, &path, "first addition");
        let mut second = Worker::spawn(test, &path, "second addition");
        first.wait_ready();
        second.wait_ready();
        first.start();
        second.start();
        assert!(first.finish().success());
        assert!(second.finish().success());
        let mut entries = read_entries(&path).unwrap();
        entries.sort();
        assert_eq!(entries, ["first addition", "original", "second addition"]);
    }

    #[test]
    fn stale_memory_writer_does_not_restore_reset_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("USER.md");
        std::fs::write(&path, "reset this").unwrap();
        let mut writer =
            Worker::spawn("memory::tests::memory_writer_process", &path, "after reset");
        writer.wait_ready();
        assert!(MemoryStore::reset_file(&path).unwrap());
        writer.start();
        assert!(writer.finish().success());
        assert_eq!(read_entries(&path).unwrap(), ["after reset"]);
    }

    #[test]
    fn rejected_patch_leaves_the_original_entry() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        let mut store =
            MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::new(10, 20), &path);
        store.add("old fact").unwrap();
        store.add("keep").unwrap();
        assert!(matches!(
            store.patch("old", "way too many characters"),
            Err(MemoryError::EntryTooLarge { .. })
        ));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "old fact\n§\nkeep");
        assert_eq!(store.entries(), ["old fact", "keep"]);
    }

    #[cfg(unix)]
    #[test]
    fn memory_publish_failure_preserves_previous_bytes() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        let original = "original\n§\nkeep";
        std::fs::write(&path, original).unwrap();
        drop(crate::profile_file_lock::ProfileFileLock::acquire(&path).unwrap());
        let mut writer = Worker::spawn(
            "memory::tests::memory_writer_process",
            &path,
            "patch in unwritable directory",
        );
        writer.wait_ready();
        let permissions = dir.path().metadata().unwrap().permissions();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        // An elevated runner can write despite mode bits.
        let can_write = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.path().join("permission-check"))
            .is_ok();
        let status = if can_write {
            writer.stop();
            None
        } else {
            writer.start();
            Some(writer.finish())
        };
        std::fs::set_permissions(dir.path(), permissions).unwrap();
        if let Some(status) = status {
            assert!(status.success());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        }
    }

    #[test]
    fn default_caps_match_python() {
        assert_eq!(MemoryCaps::memory().total_char_cap, 2200);
        assert_eq!(MemoryCaps::user().total_char_cap, 1375);
        assert_eq!(
            MemoryTarget::Memory.header(),
            "MEMORY (your personal notes)"
        );
        assert_eq!(
            MemoryTarget::User.header(),
            "USER PROFILE (who the user is)"
        );
    }

    #[test]
    fn joined_count_uses_delimiter() {
        // "\n§\n" is 3 chars between entries.
        assert_eq!(joined_char_count(&[]), 0);
        assert_eq!(joined_char_count(&["ab".into()]), 2);
        assert_eq!(joined_char_count(&["ab".into(), "cd".into()]), 2 + 3 + 2);
        assert_eq!(
            parse_entries("ab\n§\ncd"),
            vec!["ab".to_owned(), "cd".to_owned()]
        );
        assert_eq!(
            parse_entries("  ab  \n§\n\n§\n cd "),
            vec!["ab".to_owned(), "cd".to_owned()]
        );
    }

    #[test]
    fn add_rejects_empty_and_oversized() {
        let mut store = MemoryStore::in_memory(MemoryTarget::Memory, MemoryCaps::new(10, 20));
        assert!(matches!(store.add("  "), Err(MemoryError::EmptyContent)));
        assert!(matches!(
            store.add(&"x".repeat(11)),
            Err(MemoryError::EntryTooLarge {
                entry_chars: 11,
                per_entry_char_cap: 10
            })
        ));
        assert!(store.entries().is_empty());
    }

    #[test]
    fn add_duplicate_is_noop() {
        let mut store = MemoryStore::in_memory(MemoryTarget::Memory, MemoryCaps::memory());
        assert!(store.add("fact one").unwrap().added);
        let again = store.add("fact one").unwrap();
        assert!(!again.added);
        assert_eq!(store.entries().len(), 1);
    }

    #[test]
    fn add_evicts_oldest_first_until_cap_holds() {
        // Total cap 20: three 8-char entries joined = 8+3+8+3+8 = 30 > 20,
        // so adding the third evicts exactly the oldest.
        let mut store = MemoryStore::in_memory(MemoryTarget::Memory, MemoryCaps::new(20, 20));
        store.add("aaaaaaaa").unwrap();
        store.add("bbbbbbbb").unwrap();
        assert_eq!(store.char_count(), 19);
        let outcome = store.add("cccccccc").unwrap();
        assert_eq!(outcome.evicted, vec!["aaaaaaaa".to_owned()]);
        assert_eq!(
            store.entries(),
            &["bbbbbbbb".to_owned(), "cccccccc".to_owned()]
        );
        assert!(store.char_count() <= 20);
    }

    #[test]
    fn remove_by_substring_and_not_found() {
        let mut store = store_with(&["likes tea", "likes coffee"], MemoryCaps::memory());
        assert_eq!(store.remove("coffee").unwrap(), "likes coffee");
        assert_eq!(store.entries(), &["likes tea".to_owned()]);
        assert!(matches!(
            store.remove("missing"),
            Err(MemoryError::NotFound { .. })
        ));
    }

    #[test]
    fn snapshot_frozen_at_load_writes_do_not_touch_it() {
        let mut store = store_with(&["seed fact"], MemoryCaps::memory());
        let frozen = store.format_for_system_prompt().unwrap();
        assert!(frozen.contains("MEMORY (your personal notes)"));
        assert!(frozen.contains("seed fact"));
        store.add("new fact").unwrap();
        // Frozen snapshot unchanged; live render shows both.
        assert_eq!(store.format_for_system_prompt().unwrap(), frozen);
        assert!(!frozen.contains("new fact"));
        assert!(store.format_live().unwrap().contains("new fact"));
        store.refresh_snapshot();
        assert!(
            store
                .format_for_system_prompt()
                .unwrap()
                .contains("new fact")
        );
    }

    #[test]
    fn file_backed_roundtrip_in_tempdir() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories").join("MEMORY.md");
        let mut store = MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::memory(), &path);
        assert_eq!(store.load().unwrap(), 0);
        store.add("first fact").unwrap();
        store.add("second fact").unwrap();
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert_eq!(on_disk, "first fact\n§\nsecond fact");

        let mut reloaded =
            MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::memory(), &path);
        assert_eq!(reloaded.load().unwrap(), 2);
        assert_eq!(reloaded.entries(), store.entries());
        let frozen = reloaded.format_for_system_prompt().unwrap();
        assert!(frozen.contains("first fact"));
        // Eviction persists too.
        let mut small = MemoryStore::file_backed(
            MemoryTarget::Memory,
            MemoryCaps::new(20, 20),
            dir.path().join("SMALL.md"),
        );
        small.add("aaaaaaaa").unwrap();
        small.add("bbbbbbbb").unwrap();
        small.add("cccccccc").unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("SMALL.md")).unwrap(),
            "bbbbbbbb\n§\ncccccccc"
        );
    }

    #[test]
    fn load_missing_file_is_empty_and_bom_tolerated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        let mut store = MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::memory(), &path);
        assert_eq!(store.load().unwrap(), 0);
        assert!(store.format_for_system_prompt().is_none());
        std::fs::write(&path, "\u{feff}bom fact").unwrap();
        assert_eq!(store.load().unwrap(), 1);
        assert_eq!(store.entries(), &["bom fact".to_owned()]);
    }

    #[test]
    fn load_dedupes_preserving_order() {
        let store = store_with(&["b", "a", "b", "a"], MemoryCaps::memory());
        assert_eq!(store.entries(), &["b".to_owned(), "a".to_owned()]);
    }

    #[test]
    fn bound_entries_skips_oversized_and_keeps_newest_within_cap() {
        let cap = DEFAULT_MEMORY_CHAR_LIMIT;
        let entries = vec![
            "old fitting fact".to_owned(),
            "new fitting fact".to_owned(),
            "x".repeat(cap + 1),
        ];
        let bounded = bound_entries(&entries, cap);
        // Oversized newest entry skipped; fitting entries kept in
        // stored order and the joined total stays within the cap.
        assert_eq!(
            bounded,
            vec!["old fitting fact".to_owned(), "new fitting fact".to_owned()]
        );
        assert!(joined_char_count(&bounded) <= cap);

        // Newest-first retention: with room for only the newest entry,
        // the oldest is the one dropped.
        let tight = bound_entries(
            &["aaaa".to_owned(), "bbbb".to_owned(), "cccc".to_owned()],
            6,
        );
        assert_eq!(tight, vec!["cccc".to_owned()]);
        assert!(joined_char_count(&tight) <= 6);
        assert!(bound_entries(&[], cap).is_empty());
    }

    #[test]
    fn load_profile_memory_facts_missing_is_empty_not_error() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            load_profile_memory_facts(dir.path(), MemoryTarget::Memory).unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            load_profile_memory_facts(dir.path(), MemoryTarget::User).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn load_profile_memory_facts_parses_delimited_entries() {
        let dir = tempfile::tempdir().unwrap();
        let memories = dir.path().join("memories");
        std::fs::create_dir_all(&memories).unwrap();
        std::fs::write(
            memories.join(MEMORY_FILE_NAME),
            "marker fact\n§\nsecond fact",
        )
        .unwrap();
        std::fs::write(memories.join(USER_FILE_NAME), "marker user fact").unwrap();
        assert_eq!(
            load_profile_memory_facts(dir.path(), MemoryTarget::Memory).unwrap(),
            vec!["marker fact".to_owned(), "second fact".to_owned()]
        );
        assert_eq!(
            load_profile_memory_facts(dir.path(), MemoryTarget::User).unwrap(),
            vec!["marker user fact".to_owned()]
        );
    }

    #[test]
    fn load_profile_memory_facts_invalid_utf8_is_error() {
        let dir = tempfile::tempdir().unwrap();
        let memories = dir.path().join("memories");
        std::fs::create_dir_all(&memories).unwrap();
        std::fs::write(memories.join(MEMORY_FILE_NAME), [0xff_u8, 0xfe]).unwrap();
        assert!(matches!(
            load_profile_memory_facts(dir.path(), MemoryTarget::Memory),
            Err(MemoryError::InvalidUtf8)
        ));
    }
}
