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
    /// The exact entry text is gone: stale id or a concurrent
    /// change landed first. Carries no content (the missing text
    /// must never echo).
    Conflict,
    /// A replacement would breach the total cap. Refused without
    /// eviction (unlike `add`): callers narrow the text instead.
    OverBudget {
        /// Joined char count the replacement would produce.
        total_chars: usize,
        /// Total cap that bound the check.
        total_char_cap: usize,
    },
    /// Another writer holds the memory file lock (see
    /// [`lock_memory_file`]); retry.
    WriteBusy,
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
            MemoryError::Conflict => {
                write!(f, "memory node id is stale — refresh the graph")
            }
            MemoryError::OverBudget {
                total_chars,
                total_char_cap,
            } => write!(
                f,
                "Replacement would put memory at {}/{} chars. Shorten the new content.",
                crate::marker::group_thousands(*total_chars),
                crate::marker::group_thousands(*total_char_cap)
            ),
            MemoryError::WriteBusy => {
                write!(f, "Memory file is busy (another writer holds it); retry.")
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
        self.reload_entries()?;
        self.refresh_snapshot();
        Ok(self.entries.len())
    }

    /// Re-read entries from the backing file without touching the
    /// frozen snapshot (for compare-and-swap writers, which must
    /// see concurrent changes but leave the prompt block frozen
    /// until the caller re-freezes).
    fn reload_entries(&mut self) -> Result<(), MemoryError> {
        if let Some(path) = &self.path {
            match std::fs::read(path) {
                Ok(bytes) => {
                    let text = decode_memory_bytes(&bytes)?;
                    self.entries = dedupe(parse_entries(&text));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    self.entries.clear();
                }
                Err(err) => return Err(MemoryError::Io(err)),
            }
        }
        Ok(())
    }

    /// This store's write lock, held across one mutation (no-op
    /// for in-memory stores, which have no shared file).
    fn write_lock(&self) -> Result<Option<MemoryWriteLock>, MemoryError> {
        match &self.path {
            Some(path) => Ok(Some(lock_memory_file(path)?)),
            None => Ok(None),
        }
    }

    /// Append `content` (trimmed), evicting oldest-first until the
    /// total cap holds. Adding an existing entry is a no-op
    /// (`added == false`). File-backed stores persist atomically; a
    /// persist failure returns the error and leaves live entries
    /// unchanged.
    pub fn add(&mut self, content: &str) -> Result<AddOutcome, MemoryError> {
        let content = content.trim();
        if content.is_empty() {
            return Err(MemoryError::EmptyContent);
        }
        let entry_chars = char_count(content);
        if entry_chars > self.caps.per_entry_char_cap || entry_chars > self.caps.total_char_cap {
            return Err(MemoryError::EntryTooLarge {
                entry_chars,
                per_entry_char_cap: self.caps.per_entry_char_cap,
            });
        }
        if self.entries.iter().any(|e| e == content) {
            return Ok(AddOutcome {
                added: false,
                evicted: Vec::new(),
            });
        }
        let _guard = self.write_lock()?;
        let mut next = self.entries.clone();
        let mut evicted = Vec::new();
        next.push(content.to_owned());
        while joined_char_count(&next) > self.caps.total_char_cap && next.len() > 1 {
            evicted.push(next.remove(0));
        }
        self.persist_entries(&next)?;
        self.entries = next;
        Ok(AddOutcome {
            added: true,
            evicted,
        })
    }

    /// Remove the first entry containing `needle` (Python `remove`
    /// subset: substring locate, whole entry goes). Returns the removed
    /// entry. Persists when file-backed.
    pub fn remove(&mut self, needle: &str) -> Result<String, MemoryError> {
        let needle = needle.trim();
        if needle.is_empty() {
            return Err(MemoryError::EmptyContent);
        }
        let _guard = self.write_lock()?;
        let Some(idx) = self.entries.iter().position(|e| e.contains(needle)) else {
            return Err(MemoryError::NotFound {
                needle: needle.to_owned(),
            });
        };
        let mut next = self.entries.clone();
        let removed = next.remove(idx);
        self.persist_entries(&next)?;
        self.entries = next;
        Ok(removed)
    }

    /// Persist live entries to the backing file (no-op for in-memory
    /// stores). Atomic temp-file + rename in the same directory
    /// (Python `_write_file` subset; no `.bak` drift handling in
    /// Wave 2).
    pub fn persist(&self) -> Result<(), MemoryError> {
        let _guard = self.write_lock()?;
        self.persist_entries(&self.entries)
    }

    /// Compare-and-swap one entry by exact text: re-reads the
    /// owner file under the write lock, then deletes (`None`) or
    /// replaces (`Some`) the entry equal to `before`. Anything
    /// else — gone text, an oversize replacement, a total-cap
    /// breach (refused without eviction), a busy file — fails
    /// with the file untouched. Carries and echoes no content.
    pub fn replace_exact(
        &mut self,
        before: &str,
        replacement: Option<&str>,
    ) -> Result<(), MemoryError> {
        let before = before.trim();
        if before.is_empty() {
            return Err(MemoryError::EmptyContent);
        }
        let replacement = match replacement {
            Some(text) => {
                let text = text.trim();
                if text.is_empty() {
                    return Err(MemoryError::EmptyContent);
                }
                Some(text)
            }
            None => None,
        };
        let _guard = self.write_lock()?;
        self.reload_entries()?;
        let Some(idx) = self.entries.iter().position(|e| e == before) else {
            return Err(MemoryError::Conflict);
        };
        let mut next = self.entries.clone();
        match replacement {
            None => {
                next.remove(idx);
            }
            Some(text) => {
                let chars = char_count(text);
                if chars > self.caps.per_entry_char_cap || chars > self.caps.total_char_cap {
                    return Err(MemoryError::EntryTooLarge {
                        entry_chars: chars,
                        per_entry_char_cap: self.caps.per_entry_char_cap,
                    });
                }
                next[idx] = text.to_owned();
                let total = joined_char_count(&next);
                if total > self.caps.total_char_cap {
                    return Err(MemoryError::OverBudget {
                        total_chars: total,
                        total_char_cap: self.caps.total_char_cap,
                    });
                }
            }
        }
        self.persist_entries(&next)?;
        self.entries = next;
        Ok(())
    }

    fn persist_entries(&self, entries: &[String]) -> Result<(), MemoryError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        atomic_write(path, &entries.join(ENTRY_DELIMITER))
    }
}

/// Contention budget for the memory write lock: short
/// bounded retries, then [`MemoryError::WriteBusy`].
const MEMORY_LOCK_ATTEMPTS: u32 = 20;
const MEMORY_LOCK_RETRY_MS: u64 = 50;

/// Guard for one memory file's advisory write lock: every
/// [`MemoryStore`] writer takes it before mutating, so a live
/// agent and a CLI edit serialize instead of interleaving. The
/// lock lives in a side file next to the memory file (which may
/// not exist yet on first write); dropping the guard releases.
pub struct MemoryWriteLock {
    _file: std::fs::File,
}

impl Drop for MemoryWriteLock {
    fn drop(&mut self) {
        unlock_memory_file(&self._file);
    }
}

/// Acquire `path`'s memory write lock (creating the side lock
/// file as needed). Retries briefly, then fails closed with
/// [`MemoryError::WriteBusy`].
pub fn lock_memory_file(path: &Path) -> Result<MemoryWriteLock, MemoryError> {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "memory".to_owned());
    let lock_path = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(format!(".{file_name}.lock")))
        .unwrap_or_else(|| PathBuf::from(format!(".{file_name}.lock")));
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o600));
    }
    for attempt in 0..MEMORY_LOCK_ATTEMPTS {
        match try_lock_memory_file(&file) {
            Ok(()) => return Ok(MemoryWriteLock { _file: file }),
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    && attempt + 1 < MEMORY_LOCK_ATTEMPTS =>
            {
                std::thread::sleep(std::time::Duration::from_millis(MEMORY_LOCK_RETRY_MS));
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                return Err(MemoryError::WriteBusy);
            }
            Err(err) => return Err(MemoryError::Io(err)),
        }
    }
    Err(MemoryError::WriteBusy)
}

#[cfg(unix)]
fn try_lock_memory_file(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let taken = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if taken == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn try_lock_memory_file(file: &std::fs::File) -> std::io::Result<()> {
    file.try_lock().map_err(|e| {
        // std reports contention as AlreadyExists; normalize to
        // WouldBlock so the retry loop reads one kind.
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            std::io::Error::from(std::io::ErrorKind::WouldBlock)
        } else {
            e
        }
    })
}

#[cfg(not(any(unix, windows)))]
fn try_lock_memory_file(_file: &std::fs::File) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "memory write locks are unavailable on this platform",
    ))
}

#[cfg(unix)]
fn unlock_memory_file(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
}

#[cfg(windows)]
fn unlock_memory_file(file: &std::fs::File) {
    let _ = file.unlock();
}

#[cfg(not(any(unix, windows)))]
fn unlock_memory_file(_file: &std::fs::File) {}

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

/// Write `text` to `path` via a same-directory temp file + rename, so
/// readers never see a truncated file.
fn atomic_write(path: &Path, text: &str) -> Result<(), MemoryError> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = parent.unwrap_or_else(|| Path::new("."));
    let base = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "memory".to_owned());
    let tmp = dir.join(format!(".{base}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(MemoryError::Io(err));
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

    fn file_store(dir: &Path, entries: &[&str]) -> (MemoryStore, PathBuf) {
        let path = dir.join("MEMORY.md");
        std::fs::write(&path, entries.join(ENTRY_DELIMITER)).unwrap();
        let mut store =
            MemoryStore::file_backed(MemoryTarget::Memory, MemoryCaps::memory(), path.clone());
        store.load().unwrap();
        (store, path)
    }

    #[test]
    fn replace_exact_replaces_and_deletes_exact_only() {
        let dir = tempfile::tempdir().unwrap();
        // The second entry contains the first as a substring: only
        // exact text matches, in either direction.
        let (mut store, path) = file_store(dir.path(), &["alpha", "alpha beta", "gamma"]);
        store.replace_exact("alpha", None).unwrap();
        assert_eq!(store.entries(), &["alpha beta", "gamma"]);
        store.replace_exact("alpha beta", Some("delta")).unwrap();
        assert_eq!(store.entries(), &["delta", "gamma"]);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            ["delta", "gamma"].join(ENTRY_DELIMITER)
        );
    }

    #[test]
    fn replace_exact_conflict_and_caps() {
        // Per-entry clamps to the 30-char total.
        let mut store = store_with(&["aaa", "bbb"], MemoryCaps::new(100, 30));
        // Gone text conflicts without echoing the missing content.
        let err = store.replace_exact("gone text", None).unwrap_err();
        assert!(matches!(err, MemoryError::Conflict));
        assert!(!err.to_string().contains("gone text"), "{err}");
        // Empty sides are refused, never applied.
        assert!(matches!(
            store.replace_exact("  ", None),
            Err(MemoryError::EmptyContent)
        ));
        assert!(matches!(
            store.replace_exact("aaa", Some("   ")),
            Err(MemoryError::EmptyContent)
        ));
        // Oversize replacement: per-entry cap first.
        assert!(matches!(
            store.replace_exact("aaa", Some(&"x".repeat(101))),
            Err(MemoryError::EntryTooLarge { .. })
        ));
        // Total-cap breach refuses WITHOUT eviction (unlike add).
        let err = store
            .replace_exact("aaa", Some(&"y".repeat(25)))
            .unwrap_err();
        assert!(matches!(err, MemoryError::OverBudget { .. }), "{err:?}");
        assert_eq!(store.entries(), &["aaa", "bbb"]);
        assert!(!err.to_string().contains("yy"), "{err}");
    }

    #[test]
    fn replace_exact_rereads_owner_file_under_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (mut store, path) = file_store(dir.path(), &["stale"]);
        // A concurrent writer (the live agent) replaces the file
        // between our load and our mutation.
        std::fs::write(&path, "fresh").unwrap();
        // Without a re-read we would persist [] and drop "fresh";
        // the compare fails instead and the file is untouched.
        assert!(matches!(
            store.replace_exact("stale", None),
            Err(MemoryError::Conflict)
        ));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "fresh");
        // ...while the same call against current state succeeds.
        store.replace_exact("fresh", Some("fresher")).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "fresher");
    }

    #[test]
    fn replace_exact_lock_busy() {
        let dir = tempfile::tempdir().unwrap();
        let (mut store, path) = file_store(dir.path(), &["held"]);
        let _held = lock_memory_file(&path).unwrap();
        assert!(matches!(
            store.replace_exact("held", None),
            Err(MemoryError::WriteBusy)
        ));
        drop(_held);
        store.replace_exact("held", None).unwrap();
        assert!(store.entries().is_empty());
    }
}
