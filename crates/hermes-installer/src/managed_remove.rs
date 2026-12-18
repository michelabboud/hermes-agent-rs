//! Removal of a managed install: only what we can prove is ours.
//!
//! The owned set is derived, never globbed:
//! - `selection.json` and `launcher.sha256` when they parse strictly;
//! - `bin/hermes-agent[.exe]` only when `launcher.sha256` records it,
//!   and only with exactly that digest;
//! - for each `releases/<version>-<sha256>` whose name parses and whose
//!   `receipt.json` records that digest, whose `share/release.json`
//!   names that version, and whose `share/manifest.json` lists exactly
//!   the native file set: every listed payload file (kind, size and
//!   sha256 checked against the manifest), the manifest and the
//!   receipt.
//!
//! Anything else — an unknown name, a generation without a valid
//! receipt and manifest pair, a launcher nobody recorded, a stray temp
//! file — is preserved and shows up in [`retained_entries`]. A link or
//! reparse point anywhere below the prefix, or an owned file whose
//! bytes changed, refuses the whole removal before anything is deleted.
//! The data root can never overlap the prefix (see `resolve_prefix`),
//! and every path is checked against it again before it is unlinked.
//!
//! Before the first unlink the owned set is written to `remove.json`
//! (schema 1: prefix-relative `/` paths plus sha256) through a
//! same-directory temp file renamed into place. A later run resumes
//! from that journal: every path must have one of the fixed shapes
//! above, already-absent entries are accepted, and every surviving
//! file is re-hashed before anything is deleted and again immediately
//! before its own unlink. Directories are removed only when they are
//! one of the known layout directories and already empty, with
//! `remove_dir` — never recursively. The journal is removed last;
//! `owner.json` and `.install.lock` stay as the empty-install marker
//! so a retry or a reinstall finds an owned prefix.

use super::{
    AGENT_STEM, BIN_DIR, Generation, LAUNCHER_DIGEST_NAME, LOCK_NAME, MAX_DIGEST_FILE_BYTES,
    MAX_MANIFEST_BYTES, MAX_PREFIX_ENTRIES, MAX_RECEIPT_BYTES, MAX_RELEASE_BYTES, ManagedInstall,
    OWNER_MARKER, PAYLOAD_NAME, RECEIPT_NAME, RECEIPT_SCHEMA, RELEASES_DIR, REMOVE_JOURNAL_NAME,
    SELECTION_MAX_BYTES, SELECTION_NAME, Selection, TEMP_SUFFIX, hash_file, host_exe, is_link,
    is_lower_sha256, is_within, launcher_path, read_capped, refuse, refuse_links_below,
    require_owner, resolve_existing_ancestors, resolve_prefix, sync_dir,
};
use crate::error::{InstallerError, InstallerResult};
use crate::install::InstallReceipt;
use crate::manifest::BundleManifest;
use crate::native_bundle::{
    MANIFEST_PATH, NATIVE_BINARIES, NATIVE_SUPPORT_FILES, RELEASE_METADATA_PATH, ReleaseMeta,
    native_file_set,
};
use crate::transport::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Largest `remove.json` accepted. A full journal for many releases is
/// a few kilobytes; anything near this is not ours.
pub const REMOVE_JOURNAL_MAX_BYTES: u64 = 1024 * 1024;
/// The only journal schema this module writes or accepts.
const REMOVE_JOURNAL_SCHEMA: u32 = 1;
/// Journal temp-file prefix (same directory as the journal).
const JOURNAL_TEMP_PREFIX: &str = ".remove.json.";
/// Payload subdirectories a generation may hold (the native layout).
const PAYLOAD_DIRS: [&str; 3] = ["bin", "lib", "share"];

/// `<prefix>/remove.json`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoveJournal {
    schema: u32,
    entries: Vec<JournalEntry>,
}

/// One owned file: its prefix-relative `/` path and its sha256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JournalEntry {
    path: String,
    sha256: String,
}

/// The absolute files a removal of `prefix` would delete, in the order
/// it would delete them. Read-only: takes no lock and writes nothing.
///
/// The prefix must be an owned managed prefix that does not overlap
/// `data_root`, with no link or reparse point below it. When a removal
/// was interrupted, the result is the journal's surviving entries;
/// otherwise it is the owned set derived as the module docs describe.
/// Every listed file is a regular file whose sha256 is the recorded
/// one; a changed owned file is an error, not a silent omission.
/// Without the install lock a concurrent writer may change the prefix
/// after this returns; [`ManagedInstall::remove`] re-derives under it.
pub fn preview_remove(prefix: &Path, data_root: &Path) -> InstallerResult<Vec<PathBuf>> {
    let prefix = resolve_prefix(prefix, data_root)?;
    require_owner(&prefix)?;
    refuse_links_below(&prefix)?;
    let data = resolve_existing_ancestors(data_root)?;
    let entries = match read_journal(&prefix)? {
        Some(entries) => entries,
        None => derive_owned(&prefix)?,
    };
    Ok(check_survivors(&prefix, &data, &entries)?
        .into_iter()
        .map(|(path, _)| path)
        .collect())
}

/// Everything left below `prefix` apart from the empty-install marker
/// (`owner.json`, `.install.lock`): files, links and empty
/// directories, absolute and sorted, without following links. After a
/// removal this is what was retained because it was not provably ours.
pub fn retained_entries(prefix: &Path) -> InstallerResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut pending = vec![prefix.to_path_buf()];
    let mut seen = 0usize;
    while let Some(dir) = pending.pop() {
        let mut empty = true;
        for entry in fs::read_dir(&dir).map_err(InstallerError::Io)? {
            let entry = entry.map_err(InstallerError::Io)?;
            empty = false;
            seen += 1;
            if seen > MAX_PREFIX_ENTRIES {
                return Err(refuse(
                    prefix,
                    &format!("holds more than {MAX_PREFIX_ENTRIES} entries"),
                ));
            }
            let path = entry.path();
            if dir == prefix
                && (entry.file_name() == OWNER_MARKER || entry.file_name() == LOCK_NAME)
            {
                continue;
            }
            let meta = fs::symlink_metadata(&path).map_err(InstallerError::Io)?;
            if meta.is_dir() && !is_link(&meta) {
                pending.push(path);
            } else {
                out.push(path);
            }
        }
        if empty && dir != prefix {
            out.push(dir);
        }
    }
    out.sort();
    Ok(out)
}

impl ManagedInstall {
    /// Remove this install's owned artifacts and return the absolute
    /// paths removed by this call: files first, in journal order, then
    /// the known directories that became empty.
    ///
    /// Under the held lock: the prefix, marker and links are checked
    /// again; an existing `remove.json` is resumed (fixed path shapes
    /// only, absent entries accepted), otherwise the owned set is
    /// derived, fully verified and journaled before the first unlink.
    /// Every surviving file is hash-checked before anything is deleted
    /// and again immediately before its own unlink, so an edited file
    /// stops the removal with nothing (more) deleted. A file that
    /// cannot be unlinked — on Windows, a running binary — is named in
    /// the error and the journal is kept for the retry. The journal is
    /// removed last; `owner.json` and `.install.lock` are kept.
    pub fn remove(&self) -> InstallerResult<Vec<PathBuf>> {
        self.recheck_marker()?;
        let data = resolve_existing_ancestors(&self.data_root)?;
        let entries = match read_journal(&self.prefix)? {
            Some(entries) => entries,
            None => {
                let entries = derive_owned(&self.prefix)?;
                // Prove the derived set is all present and unchanged
                // before the journal commits us to removing it.
                check_survivors(&self.prefix, &data, &entries)?;
                self.recheck_marker()?;
                write_journal(&self.prefix, &entries)?;
                entries
            }
        };
        let survivors = check_survivors(&self.prefix, &data, &entries)?;

        self.recheck_marker()?;
        let mut removed = Vec::new();
        let mut touched: BTreeSet<PathBuf> = BTreeSet::new();
        for (path, sha256) in survivors {
            if unlink_verified(&path, &sha256)? {
                if let Some(parent) = path.parent() {
                    touched.insert(parent.to_path_buf());
                }
                removed.push(path);
            }
        }
        sync_existing(&touched)?;

        let mut touched = BTreeSet::new();
        for rel in known_dirs(&entries) {
            let dir = rel_path(&self.prefix, &rel);
            if remove_dir_if_empty(&dir)? {
                if let Some(parent) = dir.parent() {
                    touched.insert(parent.to_path_buf());
                }
                removed.push(dir);
            }
        }
        sync_existing(&touched)?;

        let journal = self.prefix.join(REMOVE_JOURNAL_NAME);
        fs::remove_file(&journal).map_err(|e| with_path(e, &journal, "remove the journal"))?;
        sync_dir(&self.prefix).map_err(InstallerError::Io)?;
        Ok(removed)
    }
}

/// `prefix` joined with a `/`-separated relative path.
fn rel_path(prefix: &Path, rel: &str) -> PathBuf {
    let mut path = prefix.to_path_buf();
    for part in rel.split('/') {
        path.push(part);
    }
    path
}

/// The owned set of `prefix`, in removal order: the selection first
/// (so the launcher stops resolving a release), then the launcher and
/// its digest, then each valid generation's payload, manifest and
/// receipt. Never writes.
fn derive_owned(prefix: &Path) -> InstallerResult<Vec<JournalEntry>> {
    let mut entries = Vec::new();

    if let Some(bytes) = read_owned_file(&prefix.join(SELECTION_NAME), SELECTION_MAX_BYTES)?
        && serde_json::from_slice::<Selection>(&bytes)
            .ok()
            .is_some_and(|s| s.validate(&prefix.join(SELECTION_NAME)).is_ok())
    {
        entries.push(entry(SELECTION_NAME.to_owned(), sha256_hex(&bytes)));
    }

    let launcher_rel = format!("{BIN_DIR}/{}", host_exe(AGENT_STEM));
    let digest_path = prefix.join(LAUNCHER_DIGEST_NAME);
    if let Some(bytes) = read_owned_file(&digest_path, MAX_DIGEST_FILE_BYTES)? {
        let text = std::str::from_utf8(&bytes).unwrap_or("");
        let recorded = text.strip_suffix('\n').unwrap_or(text);
        if is_lower_sha256(recorded) {
            // The launcher is ours only as the recorded digest; an
            // unrecorded one was not installed here and is preserved.
            let launcher = launcher_path(prefix);
            if regular_len(&launcher)?.is_some() {
                let actual = hash_file(&launcher)?;
                if actual != recorded {
                    return Err(changed(&launcher, &actual, recorded));
                }
                entries.push(entry(launcher_rel, actual));
            }
            entries.push(entry(LAUNCHER_DIGEST_NAME.to_owned(), sha256_hex(&bytes)));
        }
    }

    let releases = prefix.join(RELEASES_DIR);
    if plain_dir(&releases)? {
        let mut names = Vec::new();
        for item in fs::read_dir(&releases).map_err(InstallerError::Io)? {
            let item = item.map_err(InstallerError::Io)?;
            if let Some(name) = item.file_name().to_str()
                && let Some(generation) = Generation::from_dir_name(name)
            {
                names.push((name.to_owned(), generation));
            }
        }
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, generation) in names {
            if let Some(mut owned) = generation_entries(prefix, &name, &generation)? {
                entries.append(&mut owned);
            }
        }
    }

    for item in &entries {
        if !journal_shape_ok(&item.path) {
            return Err(refuse(
                prefix,
                &format!(
                    "derived a removal entry {:?} outside the known layout",
                    item.path
                ),
            ));
        }
    }
    Ok(entries)
}

/// The owned files of one generation, or `None` when it lacks a valid
/// receipt and manifest pair (then it is preserved, not enumerated).
/// A listed payload file that is not a regular file, or whose size or
/// sha256 differs from the manifest, refuses the removal.
fn generation_entries(
    prefix: &Path,
    name: &str,
    generation: &Generation,
) -> InstallerResult<Option<Vec<JournalEntry>>> {
    let dest = prefix.join(RELEASES_DIR).join(name);
    if !plain_dir(&dest)? {
        return Ok(None);
    }
    let Some(receipt_bytes) = read_owned_file(&dest.join(RECEIPT_NAME), MAX_RECEIPT_BYTES)? else {
        return Ok(None);
    };
    match serde_json::from_slice::<InstallReceipt>(&receipt_bytes) {
        Ok(receipt)
            if receipt.schema_version == RECEIPT_SCHEMA && receipt.sha256 == generation.sha256 => {}
        _ => return Ok(None),
    }
    let payload = dest.join(PAYLOAD_NAME);
    if !plain_dir(&payload)? {
        return Ok(None);
    }
    let Some(release_bytes) = read_owned_file(
        &rel_path(&payload, RELEASE_METADATA_PATH),
        MAX_RELEASE_BYTES,
    )?
    else {
        return Ok(None);
    };
    let Ok(release) = serde_json::from_slice::<ReleaseMeta>(&release_bytes) else {
        return Ok(None);
    };
    if release.version != generation.version {
        return Ok(None);
    }
    let Some(manifest_bytes) =
        read_owned_file(&rel_path(&payload, MANIFEST_PATH), MAX_MANIFEST_BYTES)?
    else {
        return Ok(None);
    };
    let Some(manifest) = std::str::from_utf8(&manifest_bytes)
        .ok()
        .and_then(|text| BundleManifest::parse_json(text).ok())
    else {
        return Ok(None);
    };
    let listed: BTreeSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    let expected = native_file_set(&release.target);
    let want: BTreeSet<&str> = expected
        .iter()
        .map(String::as_str)
        .filter(|p| *p != MANIFEST_PATH)
        .collect();
    if listed != want {
        return Ok(None);
    }

    let base = format!("{RELEASES_DIR}/{name}/{PAYLOAD_NAME}");
    let mut entries = Vec::new();
    for file in &manifest.files {
        let path = rel_path(&payload, &file.path);
        let Some(len) = regular_len(&path)? else {
            continue;
        };
        let recorded = file.sha256.to_ascii_lowercase();
        let actual = hash_file(&path)?;
        if len != file.size || actual != recorded {
            return Err(changed(&path, &actual, &recorded));
        }
        entries.push(entry(format!("{base}/{}", file.path), actual));
    }
    entries.push(entry(
        format!("{base}/{MANIFEST_PATH}"),
        sha256_hex(&manifest_bytes),
    ));
    entries.push(entry(
        format!("{RELEASES_DIR}/{name}/{RECEIPT_NAME}"),
        sha256_hex(&receipt_bytes),
    ));
    Ok(Some(entries))
}

fn entry(path: String, sha256: String) -> JournalEntry {
    JournalEntry { path, sha256 }
}

/// True iff `rel` has one of the fixed shapes an owned file can have.
fn journal_shape_ok(rel: &str) -> bool {
    let parts: Vec<&str> = rel.split('/').collect();
    match parts.as_slice() {
        [name] => *name == SELECTION_NAME || *name == LAUNCHER_DIGEST_NAME,
        [bin, exe] => *bin == BIN_DIR && *exe == host_exe(AGENT_STEM),
        [releases, generation, rest @ ..] if *releases == RELEASES_DIR => {
            if Generation::from_dir_name(generation).is_none() {
                return false;
            }
            match rest {
                [receipt] => *receipt == RECEIPT_NAME,
                [payload, file @ ..] if *payload == PAYLOAD_NAME => {
                    payload_file_names().contains(&file.join("/"))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Every payload-relative file a native bundle of any target holds.
fn payload_file_names() -> BTreeSet<String> {
    NATIVE_BINARIES
        .iter()
        .flat_map(|stem| [(*stem).to_owned(), format!("{stem}.exe")])
        .chain(NATIVE_SUPPORT_FILES.iter().map(|p| (*p).to_owned()))
        .collect()
}

/// Parse `<prefix>/remove.json`: `None` when absent. A link, an
/// oversized or malformed file, another schema, an unknown field, a
/// path outside the fixed shapes, a malformed digest or a duplicate
/// entry is an error.
fn read_journal(prefix: &Path) -> InstallerResult<Option<Vec<JournalEntry>>> {
    let path = prefix.join(REMOVE_JOURNAL_NAME);
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() || is_link(&meta) => {
            return Err(bad_journal(prefix, "is not a regular file"));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let bytes = read_capped(&path, REMOVE_JOURNAL_MAX_BYTES)?;
    let journal: RemoveJournal = serde_json::from_slice(&bytes)
        .map_err(|e| bad_journal(prefix, &format!("is malformed: {e}")))?;
    if journal.schema != REMOVE_JOURNAL_SCHEMA {
        return Err(bad_journal(
            prefix,
            &format!(
                "has schema {}, expected {REMOVE_JOURNAL_SCHEMA}",
                journal.schema
            ),
        ));
    }
    let mut seen = BTreeSet::new();
    for item in &journal.entries {
        if !journal_shape_ok(&item.path) {
            return Err(bad_journal(
                prefix,
                &format!("names {:?}, which is outside the known layout", item.path),
            ));
        }
        if !is_lower_sha256(&item.sha256) {
            return Err(bad_journal(
                prefix,
                &format!("has a malformed digest for {:?}", item.path),
            ));
        }
        if !seen.insert(item.path.as_str()) {
            return Err(bad_journal(prefix, &format!("lists {:?} twice", item.path)));
        }
    }
    Ok(Some(journal.entries))
}

/// Write the journal through an exclusive same-directory temp file,
/// `fsync`, a no-clobber rename, and an `fsync` of the prefix.
fn write_journal(prefix: &Path, entries: &[JournalEntry]) -> InstallerResult<()> {
    let journal = RemoveJournal {
        schema: REMOVE_JOURNAL_SCHEMA,
        entries: entries.to_vec(),
    };
    let mut bytes = serde_json::to_vec(&journal)
        .map_err(|e| bad_journal(prefix, &format!("could not be rendered: {e}")))?;
    bytes.push(b'\n');
    if bytes.len() as u64 > REMOVE_JOURNAL_MAX_BYTES {
        return Err(bad_journal(
            prefix,
            &format!("would exceed {REMOVE_JOURNAL_MAX_BYTES} bytes"),
        ));
    }
    let mut tmp = tempfile::Builder::new()
        .prefix(JOURNAL_TEMP_PREFIX)
        .suffix(TEMP_SUFFIX)
        .tempfile_in(prefix)
        .map_err(InstallerError::Io)?;
    tmp.write_all(&bytes).map_err(InstallerError::Io)?;
    tmp.as_file().sync_all().map_err(InstallerError::Io)?;
    tmp.persist_noclobber(prefix.join(REMOVE_JOURNAL_NAME))
        .map_err(|e| InstallerError::Io(e.error))?;
    sync_dir(prefix).map_err(InstallerError::Io)
}

/// The entries still on disk, as `(absolute path, sha256)`, after
/// proving each is outside the data root, a regular file and
/// unchanged. Absent entries are skipped.
fn check_survivors(
    prefix: &Path,
    data: &Path,
    entries: &[JournalEntry],
) -> InstallerResult<Vec<(PathBuf, String)>> {
    let mut out = Vec::new();
    for item in entries {
        let path = rel_path(prefix, &item.path);
        if is_within(&path, data) {
            return Err(refuse(
                prefix,
                &format!("would remove {path:?}, which is under the data root {data:?}"),
            ));
        }
        if regular_len(&path)?.is_none() {
            continue;
        }
        let actual = hash_file(&path)?;
        if actual != item.sha256 {
            return Err(changed(&path, &actual, &item.sha256));
        }
        out.push((path, item.sha256.clone()));
    }
    Ok(out)
}

/// Re-check `path` (still a regular file with `sha256`) and unlink it.
/// `false` when it is already gone. Any other unlink failure names the
/// file and leaves the journal in place for a retry.
fn unlink_verified(path: &Path, sha256: &str) -> InstallerResult<bool> {
    if regular_len(path)?.is_none() {
        return Ok(false);
    }
    let actual = hash_file(path)?;
    if actual != sha256 {
        return Err(changed(path, &actual, sha256));
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(with_path(e, path, "remove it (is it in use?)")),
    }
}

/// The known layout directories the journal's entries live in, deepest
/// first: each generation's payload subdirectories, its payload, the
/// generation, then `releases` and `bin`.
fn known_dirs(entries: &[JournalEntry]) -> Vec<String> {
    let generations: BTreeSet<&str> = entries
        .iter()
        .filter_map(|e| {
            let mut parts = e.path.split('/');
            match parts.next() {
                Some(RELEASES_DIR) => parts.next(),
                _ => None,
            }
        })
        .collect();
    let mut dirs = Vec::new();
    for generation in generations {
        let payload = format!("{RELEASES_DIR}/{generation}/{PAYLOAD_NAME}");
        for sub in PAYLOAD_DIRS {
            dirs.push(format!("{payload}/{sub}"));
        }
        dirs.push(payload);
        dirs.push(format!("{RELEASES_DIR}/{generation}"));
    }
    dirs.push(RELEASES_DIR.to_owned());
    dirs.push(BIN_DIR.to_owned());
    dirs
}

/// `remove_dir` on `dir` only when it is a plain, empty directory.
/// `true` when it was removed; a missing, non-empty or non-directory
/// entry is left alone.
fn remove_dir_if_empty(dir: &Path) -> InstallerResult<bool> {
    if !plain_dir(dir)? {
        return Ok(false);
    }
    if fs::read_dir(dir)
        .map_err(InstallerError::Io)?
        .next()
        .is_some()
    {
        return Ok(false);
    }
    match fs::remove_dir(dir) {
        Ok(()) => Ok(true),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(with_path(e, dir, "remove the empty directory")),
    }
}

/// `fsync` each directory that still exists.
fn sync_existing(dirs: &BTreeSet<PathBuf>) -> InstallerResult<()> {
    for dir in dirs {
        if plain_dir(dir)? {
            sync_dir(dir).map_err(InstallerError::Io)?;
        }
    }
    Ok(())
}

/// `true` for a plain directory, `false` when absent or anything else.
fn plain_dir(path: &Path) -> InstallerResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(meta.is_dir() && !is_link(&meta)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// The length of a regular file at `path`, `None` when absent. A link,
/// reparse point, directory or other kind is refused: an owned name
/// that is no longer a plain file has been tampered with.
fn regular_len(path: &Path) -> InstallerResult<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && !is_link(&meta) => Ok(Some(meta.len())),
        Ok(_) => Err(InstallerError::InvalidPlan(format!(
            "managed file {path:?} is not a regular file (a link or reparse point, or replaced); \
             refusing to remove anything"
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// Read an owned metadata file whole: `None` when it is absent, not a
/// regular file, or over `cap` (then it is not ours and is preserved).
fn read_owned_file(path: &Path, cap: u64) -> InstallerResult<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && !is_link(&meta) => {}
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(InstallerError::Io)?
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(InstallerError::Io)?;
    if bytes.len() as u64 > cap {
        return Ok(None);
    }
    Ok(Some(bytes))
}

fn changed(path: &Path, actual: &str, recorded: &str) -> InstallerError {
    InstallerError::InvalidPlan(format!(
        "managed file {path:?} changed since it was installed (sha256 {actual}, recorded \
         {recorded}); refusing to remove anything"
    ))
}

fn bad_journal(prefix: &Path, why: &str) -> InstallerError {
    refuse(
        prefix,
        &format!("has a removal journal {REMOVE_JOURNAL_NAME} that {why}"),
    )
}

/// Keep the I/O kind, add the path and what was being done.
fn with_path(e: io::Error, path: &Path, doing: &str) -> InstallerError {
    InstallerError::Io(io::Error::new(
        e.kind(),
        format!(
            "could not {doing} at {path:?}: {e}; the removal journal {REMOVE_JOURNAL_NAME} is \
             kept, so run the removal again to finish"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::generation_path;
    use super::super::tests::{
        EXE, HOST_TARGET, V1, V2, agent_of, err_text, fresh_prefix, host_bundle, stage_host,
    };
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    const V3: &str = "0.19.39";

    /// Every entry below `root`, without following links: file bytes,
    /// `None` for directories, the target for links.
    fn snapshot(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
        let mut out = BTreeMap::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in fs::read_dir(&dir).expect("read_dir") {
                let path = entry.expect("entry").path();
                let meta = fs::symlink_metadata(&path).expect("meta");
                if meta.file_type().is_symlink() {
                    let target = fs::read_link(&path).expect("read_link");
                    let text = target.to_string_lossy().into_owned().into_bytes();
                    out.insert(path, Some(text));
                } else if meta.is_dir() {
                    out.insert(path.clone(), None);
                    pending.push(path);
                } else {
                    let bytes = fs::read(&path).expect("read");
                    out.insert(path, Some(bytes));
                }
            }
        }
        out
    }

    /// The exact owned file set for these generations, plus the
    /// selection, the launcher digest and the launcher.
    fn owned_set(prefix: &Path, generations: &[&Generation]) -> BTreeSet<PathBuf> {
        let mut expected = BTreeSet::new();
        expected.insert(prefix.join(SELECTION_NAME));
        expected.insert(prefix.join(LAUNCHER_DIGEST_NAME));
        expected.insert(launcher_path(prefix));
        for generation in generations {
            let dest = generation_path(prefix, generation).expect("generation path");
            expected.insert(dest.join(RECEIPT_NAME));
            let payload = dest.join(PAYLOAD_NAME);
            for rel in [
                format!("bin/hermes-agent{EXE}"),
                format!("bin/hermes-launcher{EXE}"),
                "lib/.keep".to_owned(),
                "share/LICENSE".to_owned(),
                "share/release.json".to_owned(),
                "share/manifest.json".to_owned(),
            ] {
                let mut path = payload.clone();
                for part in rel.split('/') {
                    path.push(part);
                }
                expected.insert(path);
            }
        }
        expected
    }

    fn license_of(prefix: &Path, generation: &Generation) -> PathBuf {
        generation_path(prefix, generation)
            .expect("generation path")
            .join(PAYLOAD_NAME)
            .join("share")
            .join("LICENSE")
    }

    #[test]
    fn managed_remove_preserves_data_and_extra_files() {
        let (root, data, prefix) = fresh_prefix();
        let home = fs::canonicalize(root.path()).expect("home");
        // User data under the data root, and a shell profile in home.
        let profile = data.join("profiles").join("work").join("SOUL.md");
        fs::create_dir_all(profile.parent().expect("parent")).expect("mkdir profile");
        fs::write(&profile, b"sentinel profile\n").expect("write profile");
        let shell = home.join(".profile");
        fs::write(&shell, b"export PATH=\"$HOME/managed/bin:$PATH\"\n").expect("shell");

        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher");
        managed.activate(&gen1).expect("activate gen1");
        managed.activate(&gen2).expect("activate gen2");

        // Files nobody recorded: at the top, under an unknown
        // releases name, and inside an owned payload directory.
        let notes = prefix.join("notes.txt");
        fs::write(&notes, b"mine\n").expect("notes");
        let stray = prefix
            .join(RELEASES_DIR)
            .join("not-a-generation")
            .join("keep.txt");
        fs::create_dir_all(stray.parent().expect("parent")).expect("mkdir stray");
        fs::write(&stray, b"keep\n").expect("stray");
        let plugin = generation_path(&prefix, &gen1)
            .expect("gen1")
            .join(PAYLOAD_NAME)
            .join("lib")
            .join("user-plugin.so");
        fs::write(&plugin, b"user plugin\n").expect("plugin");

        let expected = owned_set(&prefix, &[&gen1, &gen2]);
        let before = snapshot(&home);

        // Preview: exactly the owned files, absolute, and no writes.
        let preview = preview_remove(&prefix, &data).expect("preview");
        assert!(preview.iter().all(|p| p.is_absolute()), "{preview:?}");
        assert_eq!(preview.len(), expected.len(), "{preview:?}");
        assert_eq!(preview.iter().cloned().collect::<BTreeSet<_>>(), expected);
        assert_eq!(snapshot(&home), before, "preview must not write");
        assert!(!prefix.join(REMOVE_JOURNAL_NAME).exists());

        let removed = managed.remove().expect("remove");
        assert!(removed.iter().all(|p| p.is_absolute()), "{removed:?}");
        for path in &expected {
            assert!(!path.exists(), "{path:?} survived");
            assert!(removed.contains(path), "{path:?} not reported");
        }
        // Known directories that became empty are gone; the ones
        // holding someone else's files stay.
        assert!(!prefix.join(BIN_DIR).exists());
        assert!(!generation_path(&prefix, &gen2).expect("gen2").exists());
        assert!(prefix.join(RELEASES_DIR).is_dir());
        assert_eq!(fs::read(&plugin).expect("plugin"), b"user plugin\n");
        assert_eq!(fs::read(&notes).expect("notes"), b"mine\n");
        assert_eq!(fs::read(&stray).expect("stray"), b"keep\n");
        // The empty-install marker stays; the journal is gone.
        assert!(prefix.join(OWNER_MARKER).is_file());
        assert!(prefix.join(LOCK_NAME).is_file());
        assert!(!prefix.join(REMOVE_JOURNAL_NAME).exists());
        // User data and the shell profile are untouched.
        assert_eq!(fs::read(&profile).expect("profile"), b"sentinel profile\n");
        assert_eq!(
            fs::read(&shell).expect("shell"),
            b"export PATH=\"$HOME/managed/bin:$PATH\"\n"
        );
        // The retained prefix is reported, file by file.
        let mut want = vec![plugin.clone(), stray.clone(), notes.clone()];
        want.sort();
        assert_eq!(retained_entries(&prefix).expect("retained"), want);

        // Again: nothing owned is left, so nothing is removed.
        assert_eq!(
            managed.remove().expect("remove again"),
            Vec::<PathBuf>::new()
        );
        assert!(!prefix.join(REMOVE_JOURNAL_NAME).exists());

        // The marker keeps the prefix installable.
        drop(managed);
        let managed = ManagedInstall::lock(&prefix, &data).expect("relock");
        let gen3 = stage_host(&managed, V3, b"\x7fELF agent three", b"\x7fELF launcher");
        managed.activate(&gen3).expect("reinstall activates");
    }

    #[test]
    fn managed_remove_refuses_links_and_changed_bytes() {
        let (root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher");
        managed.activate(&gen1).expect("activate gen1");
        managed.activate(&gen2).expect("activate gen2");
        let journal = prefix.join(REMOVE_JOURNAL_NAME);

        let refused = |needle: &str| {
            let before = snapshot(&prefix);
            let text = err_text(preview_remove(&prefix, &data));
            assert!(
                text.contains(needle),
                "preview: expected {needle:?} in {text:?}"
            );
            let text = err_text(managed.remove());
            assert!(
                text.contains(needle),
                "remove: expected {needle:?} in {text:?}"
            );
            assert_eq!(
                snapshot(&prefix),
                before,
                "a refused removal deleted something"
            );
            assert!(!journal.exists(), "a refused removal left a journal");
        };

        // Edited payload bytes.
        let license = license_of(&prefix, &gen1);
        let original = fs::read(&license).expect("license");
        fs::write(&license, b"edited by hand\n").expect("tamper");
        refused("changed");
        fs::write(&license, &original).expect("restore");

        // Edited payload bytes of the same size.
        let mut same_size = original.clone();
        same_size[0] ^= 0x20;
        fs::write(&license, &same_size).expect("tamper same size");
        refused("changed");
        fs::write(&license, &original).expect("restore");

        // An edited launcher.
        let launcher = launcher_path(&prefix);
        let launcher_bytes = fs::read(&launcher).expect("launcher");
        fs::write(&launcher, b"\x7fELF someone else's launcher").expect("tamper launcher");
        refused("changed");
        fs::write(&launcher, &launcher_bytes).expect("restore launcher");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = fs::canonicalize(root.path()).expect("base").join("outside");
            fs::create_dir_all(&outside).expect("mkdir outside");
            let target = outside.join("LICENSE");
            fs::write(&target, &original).expect("outside file");

            // A file entry replaced by a link.
            fs::remove_file(&license).expect("unlink fixture");
            symlink(&target, &license).expect("symlink file");
            refused("link");
            assert_eq!(fs::read(&target).expect("target"), original);
            fs::remove_file(&license).expect("unlink link fixture");
            fs::write(&license, &original).expect("restore");

            // A generation directory that is a link.
            let fake = Generation {
                version: "0.19.40".into(),
                sha256: "a".repeat(64),
            };
            let fake_dir = generation_path(&prefix, &fake).expect("fake path");
            symlink(&outside, &fake_dir).expect("symlink generation");
            refused("link");
            assert_eq!(fs::read(&target).expect("target"), original);
            fs::remove_file(&fake_dir).expect("unlink generation link fixture");
        }
        #[cfg(not(unix))]
        let _ = root;

        // Restored, the same prefix removes cleanly.
        let removed = managed.remove().expect("remove");
        assert!(!removed.is_empty());
        for path in owned_set(&prefix, &[&gen1, &gen2]) {
            assert!(!path.exists(), "{path:?} survived");
        }
    }

    #[test]
    fn managed_remove_resumes_after_missing_verified_files() {
        let (_root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher");
        managed.activate(&gen1).expect("activate gen1");
        managed.activate(&gen2).expect("activate gen2");
        let journal = prefix.join(REMOVE_JOURNAL_NAME);

        // A removal stopped part-way: journal on disk, some listed
        // files already gone.
        let entries = derive_owned(&prefix).expect("derive");
        write_journal(&prefix, &entries).expect("journal");
        let listed: BTreeSet<PathBuf> =
            entries.iter().map(|e| rel_path(&prefix, &e.path)).collect();
        assert_eq!(listed, owned_set(&prefix, &[&gen1, &gen2]));
        let gone = [
            prefix.join(SELECTION_NAME),
            agent_of(&prefix, &gen1),
            generation_path(&prefix, &gen2)
                .expect("gen2")
                .join(RECEIPT_NAME),
        ];
        for path in &gone {
            fs::remove_file(path).expect("simulate interrupted unlink");
        }

        // While removing, nothing may stage or activate.
        let text = err_text(managed.activate(&gen2));
        assert!(text.contains("removal in progress"), "{text}");
        let bytes = host_bundle(V3, b"\x7fELF agent three", b"\x7fELF launcher");
        let digest = sha256_hex(&bytes);
        let text = err_text(managed.stage(bytes, &digest, Some(V3), HOST_TARGET, 100));
        assert!(text.contains("removal in progress"), "{text}");
        assert!(
            !generation_path(
                &prefix,
                &Generation {
                    version: V3.into(),
                    sha256: digest.clone(),
                }
            )
            .expect("gen3")
            .exists()
        );

        // Preview follows the journal: only the survivors.
        let survivors: BTreeSet<PathBuf> = listed
            .iter()
            .filter(|p| !gone.contains(p))
            .cloned()
            .collect();
        let preview = preview_remove(&prefix, &data).expect("preview");
        assert_eq!(preview.iter().cloned().collect::<BTreeSet<_>>(), survivors);

        // A survivor edited since the journal was written refuses the
        // resume; nothing is deleted and the journal stays.
        let license = license_of(&prefix, &gen2);
        let original = fs::read(&license).expect("license");
        fs::write(&license, b"edited after the journal\n").expect("tamper");
        let before = snapshot(&prefix);
        let text = err_text(managed.remove());
        assert!(text.contains("changed"), "{text}");
        assert_eq!(snapshot(&prefix), before);
        assert!(
            journal.is_file(),
            "journal must be kept until removal finishes"
        );
        fs::write(&license, &original).expect("restore");

        // A file that cannot be unlinked (a running binary on Windows;
        // here a read-only directory) is named, and the journal stays.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let share = license.parent().expect("share").to_path_buf();
            fs::set_permissions(&share, fs::Permissions::from_mode(0o555)).expect("chmod");
            let probe = share.join("probe");
            // Privileged runs ignore directory modes; nothing to prove.
            if fs::write(&probe, b"").is_err() {
                let text = err_text(managed.remove());
                assert!(text.contains("share"), "{text}");
                assert!(text.contains(REMOVE_JOURNAL_NAME), "{text}");
                assert!(journal.is_file(), "journal must survive a failed unlink");
                assert!(license.is_file());
            } else {
                fs::remove_file(&probe).expect("drop probe fixture");
            }
            fs::set_permissions(&share, fs::Permissions::from_mode(0o700)).expect("chmod back");
        }

        // The resume accepts the absent entries and finishes.
        let removed = managed.remove().expect("resume");
        let removed_files: BTreeSet<PathBuf> = removed
            .iter()
            .filter(|p| listed.contains(*p))
            .cloned()
            .collect();
        assert!(!removed_files.is_empty());
        assert!(removed_files.is_subset(&survivors), "{removed_files:?}");
        assert!(removed_files.contains(&license));
        for path in &listed {
            assert!(!path.exists(), "{path:?} survived");
        }
        assert!(!journal.exists());
        assert!(!prefix.join(RELEASES_DIR).exists());
        assert!(!prefix.join(BIN_DIR).exists());
        assert!(prefix.join(OWNER_MARKER).is_file());
        assert!(prefix.join(LOCK_NAME).is_file());
        assert_eq!(
            retained_entries(&prefix).expect("retained"),
            Vec::<PathBuf>::new()
        );

        // A journal naming anything outside the known layout, of
        // another schema, or oversized is refused and deletes nothing.
        let owner_sha = sha256_hex(&fs::read(prefix.join(OWNER_MARKER)).expect("owner"));
        let bad = [
            format!(r#"{{"schema":1,"entries":[{{"path":"owner.json","sha256":"{owner_sha}"}}]}}"#),
            format!(
                r#"{{"schema":1,"entries":[{{"path":"../owner.json","sha256":"{owner_sha}"}}]}}"#
            ),
            format!(
                r#"{{"schema":1,"entries":[{{"path":"releases/not-a-generation/receipt.json","sha256":"{owner_sha}"}}]}}"#
            ),
            r#"{"schema":2,"entries":[]}"#.to_owned(),
            r#"{"schema":1,"entries":[],"extra":true}"#.to_owned(),
        ];
        for text in &bad {
            fs::write(&journal, text).expect("bad journal");
            let err = err_text(managed.remove());
            assert!(err.contains("removal journal"), "{err}");
            assert!(prefix.join(OWNER_MARKER).is_file());
        }
        let oversized = vec![b' '; (REMOVE_JOURNAL_MAX_BYTES + 1) as usize];
        fs::write(&journal, &oversized).expect("oversized journal");
        let err = err_text(managed.remove());
        assert!(err.contains("exceeds"), "{err}");
        fs::remove_file(&journal).expect("drop test journal fixture");

        // Once no removal is in progress, the prefix installs again.
        let gen3 = stage_host(&managed, V3, b"\x7fELF agent three", b"\x7fELF launcher");
        managed.activate(&gen3).expect("activate after removal");
    }
}
