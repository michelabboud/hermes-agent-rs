//! Restorable git worktree snapshots: `refs/hermes/archive/<name>`.
//!
//! Upstream (`worktree_archive.py`): a snapshot is two commits
//! built with a temporary index — `I` (the staged state, parent
//! `HEAD`) and `W` (the whole working state, parents `HEAD` and
//! `I`, the same shape `git stash -u` produces). `W` carries the
//! metadata as JSON in its message, and the ref keeps every
//! object reachable, so the tree and even its branch can be
//! deleted without losing work. Bytes are stored raw
//! (`hash-object --no-filters`) and restored by writing blob
//! bytes directly, so no attribute source or clean/smudge/eol
//! conversion can change them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// Archive ref namespace (upstream `ARCHIVE_PREFIX`).
pub(crate) const ARCHIVE_PREFIX: &str = "refs/hermes/archive/";
/// Archive commit subject prefix (upstream `_SUBJECT`).
const ARCHIVE_SUBJECT_PREFIX: &str = "hermes worktree archive: ";
/// Raw bytes in, raw bytes out: no line-ending conversion on
/// either side of the round trip (upstream `_RAW_CONFIG`),
/// forced via `-c` so no repo config can change them.
const RAW_CONFIG: &[(&str, &str)] = &[
    ("core.autocrlf", "false"),
    ("core.safecrlf", "false"),
    ("core.eol", "lf"),
];

/// One oversized untracked path the snapshot did not capture
/// (upstream `skipped_untracked` items: `{path, bytes}`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SkippedUntracked {
    pub path: String,
    pub bytes: u64,
}

/// A restored tree: where it went, what it carries, and what the
/// snapshot never captured.
#[derive(Debug, Clone)]
pub(crate) struct RestoredWorktree {
    /// The archive ref (kept: restore never deletes it).
    pub ref_name: String,
    /// Where the tree was recreated.
    pub target: PathBuf,
    /// The archived HEAD the tree stands on.
    pub head: String,
    /// The stored branch (`None` when archived detached).
    pub branch: Option<String>,
    /// True when the tree stands detached (stored branch moved
    /// or is checked out elsewhere).
    pub detached: bool,
    /// Oversized paths the snapshot omitted.
    pub omitted: Vec<SkippedUntracked>,
}

/// Validated version-1 archive metadata: all nine upstream keys
/// with their types (`created`, `repo_root`, and `reason` are
/// validated but unused by restore and not stored).
#[derive(Debug, Clone)]
struct ArchiveMeta {
    name: String,
    path: String,
    branch: Option<String>,
    head: String,
    index_commit: String,
    skipped_untracked: Vec<SkippedUntracked>,
}

/// Recreate the archived tree at its original path (or `dest`);
/// the archive ref is always kept. Fails on unknown, malformed,
/// or ambiguous records; refuses existing destinations; reuses
/// the stored branch only when its tip still matches the stored
/// head and it is free, else stands detached. On partial failure
/// the error names what was restored — the worktree and the
/// archive are both kept.
pub(crate) fn restore_archive(
    repo: &Path,
    name: &str,
    dest: Option<&Path>,
) -> Result<RestoredWorktree, String> {
    let wanted = name.strip_prefix(ARCHIVE_PREFIX).unwrap_or(name);
    if wanted.is_empty() {
        return Err("no archive name given".to_owned());
    }
    let (ref_name, sha) = find_archive(repo, name, wanted)?;
    let message = git_text(repo, &["log", "-1", "--format=%B", &sha], None)
        .map_err(|_| format!("archive {ref_name} is malformed: its commit cannot be read"))?;
    let meta = parse_archive_meta(&ref_name, &message)?;
    validate_object_id(repo, &ref_name, "head", &meta.head)?;
    validate_object_id(repo, &ref_name, "index_commit", &meta.index_commit)?;
    let dest = resolve_dest(repo, dest, &meta)?;
    check_dest_empty(&dest)?;
    let (argv, detached) = add_args(repo, &dest, meta.branch.as_deref(), &meta.head)?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let argv_ref: Vec<&str> = argv.iter().map(String::as_str).collect();
    git_text(repo, &argv_ref, None)
        .map_err(|e| format!("git worktree add refused: {e}; the archive {ref_name} was kept"))?;
    // Narrow the tip race: a branch that moved under us must not
    // keep the archived state under the wrong tip.
    if !detached
        && let Some(branch) = meta.branch.as_deref()
        && branch_tip(repo, branch)? != Some(meta.head.clone())
    {
        return Err(format!(
            "restore created {} but branch {branch} moved during checkout; \
             the worktree and archive {ref_name} were kept",
            dest.display()
        ));
    }
    apply_archived_state(&dest, &sha, &meta).map_err(|e| {
        format!(
            "restore created {} but failed to apply archived state: {e}; \
             the worktree and archive {ref_name} were kept",
            dest.display()
        )
    })?;
    Ok(RestoredWorktree {
        ref_name,
        target: dest,
        head: meta.head,
        branch: meta.branch,
        detached,
        omitted: meta.skipped_untracked,
    })
}

/// The one archive matching `name`: an exact ref-suffix match, or
/// — when no ref matches exactly — the one archive whose metadata
/// names the tree (upstream `find_archive`, minus the newest-wins
/// guess: several matches fail as ambiguous so the operator picks
/// the full archive name). User input never reaches git argv:
/// refs are listed under the fixed prefix and compared here.
fn find_archive(repo: &Path, name: &str, wanted: &str) -> Result<(String, String), String> {
    let out = git_bytes(
        repo,
        &[
            "for-each-ref",
            "--format=%(refname)%00%(objectname)",
            ARCHIVE_PREFIX,
        ],
        None,
    )?;
    let mut refs: Vec<(String, String)> = Vec::new();
    for line in out.split(|b| *b == b'\n') {
        if line.is_empty() {
            continue;
        }
        let Some(tab) = line.iter().position(|b| *b == 0) else {
            continue;
        };
        let (refname, sha) = (&line[..tab], &line[tab + 1..]);
        refs.push((
            String::from_utf8_lossy(refname).into_owned(),
            String::from_utf8_lossy(sha).trim().to_owned(),
        ));
    }
    let mut matches: Vec<(String, String)> = Vec::new();
    for (refname, sha) in &refs {
        if refname.as_str() == format!("{ARCHIVE_PREFIX}{wanted}") {
            matches.push((refname.clone(), sha.clone()));
        }
    }
    if matches.is_empty() {
        // No exact ref: fall back to the metadata tree name (one
        // git read per archive; archives are few).
        for (refname, sha) in &refs {
            let message =
                git_text(repo, &["log", "-1", "--format=%B", sha], None).unwrap_or_default();
            if lenient_meta_name(&message).as_deref() == Some(name) {
                matches.push((refname.clone(), sha.clone()));
            }
        }
    }
    match matches.len() {
        0 => Err(format!("no archive named {name}")),
        1 => Ok(matches.into_iter().next().expect("one match")),
        _ => {
            let refs = matches
                .iter()
                .map(|(r, _)| r.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!(
                "ambiguous archive name {name}: {refs} (use the full archive name)"
            ))
        }
    }
}

/// Best-effort metadata tree name for matching (upstream
/// `_parse_meta` leniency: anything unparseable is simply not a
/// match; strict validation reports malformed records later).
fn lenient_meta_name(message: &str) -> Option<String> {
    let start = message.find('{')?;
    let meta: Value = serde_json::from_str(&message[start..]).ok()?;
    meta.get("name")?.as_str().map(str::to_owned)
}

/// Strict version-1 metadata: the subject prefix, a JSON object
/// body, and all nine upstream keys with their types.
fn parse_archive_meta(ref_name: &str, message: &str) -> Result<ArchiveMeta, String> {
    let malformed = |why: String| format!("archive {ref_name} is malformed: {why}");
    let mut lines = message.lines();
    let subject = lines.next().unwrap_or("").trim_end_matches('\r');
    if !subject.starts_with(ARCHIVE_SUBJECT_PREFIX) {
        return Err(malformed(
            "its subject is not a worktree archive record".to_owned(),
        ));
    }
    let body: String = message
        .split_at(message.find('\n').map(|i| i + 1).unwrap_or(message.len()))
        .1
        .to_owned();
    let start = body
        .find('{')
        .ok_or_else(|| malformed("its message carries no JSON metadata".to_owned()))?;
    let meta: Value = serde_json::from_str(&body[start..])
        .map_err(|e| malformed(format!("its metadata is not valid JSON: {e}")))?;
    let obj = meta
        .as_object()
        .ok_or_else(|| malformed("its metadata is not a JSON object".to_owned()))?;
    if obj.get("version").and_then(Value::as_u64) != Some(1) {
        return Err(malformed("its metadata version is not 1".to_owned()));
    }
    let text = |key: &str| -> Result<String, String> {
        obj.get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| malformed(format!("its metadata lacks {key:?}")))
    };
    let branch = match obj.get("branch") {
        None | Some(Value::Null) => None,
        Some(Value::String(b)) if b.trim().is_empty() => None,
        Some(Value::String(b)) => Some(b.clone()),
        Some(_) => return Err(malformed("its metadata branch is not a string".to_owned())),
    };
    if obj.get("branch").is_none() {
        return Err(malformed("its metadata lacks \"branch\"".to_owned()));
    }
    if !obj.get("repo_root").is_some_and(Value::is_string) {
        return Err(malformed("its metadata lacks \"repo_root\"".to_owned()));
    }
    if !obj.get("created").is_some_and(Value::is_number) {
        return Err(malformed(
            "its metadata lacks a numeric \"created\"".to_owned(),
        ));
    }
    let skipped = obj
        .get("skipped_untracked")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("its metadata lacks \"skipped_untracked\"".to_owned()))?;
    let mut omitted = Vec::with_capacity(skipped.len());
    for item in skipped {
        let path = item
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("a skipped entry lacks its path".to_owned()))?;
        let bytes = item
            .get("bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed("a skipped entry lacks its byte size".to_owned()))?;
        omitted.push(SkippedUntracked {
            path: path.to_owned(),
            bytes,
        });
    }
    let name = text("name")?;
    if name.trim().is_empty() {
        return Err(malformed("its metadata name is empty".to_owned()));
    }
    text("reason")?;
    Ok(ArchiveMeta {
        name,
        path: text("path")?,
        branch,
        head: text("head")?,
        index_commit: text("index_commit")?,
        skipped_untracked: omitted,
    })
}

/// A full SHA-1/256 id that names a live object (snapshots always
/// write full ids; abbreviations are refused, never guessed).
fn validate_object_id(repo: &Path, ref_name: &str, what: &str, id: &str) -> Result<(), String> {
    let full = id.len() == 40 || id.len() == 64;
    if !full || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "archive {ref_name} is malformed: its metadata {what} is not an object id"
        ));
    }
    git_bytes(repo, &["cat-file", "-e", id], None).map_err(|_| {
        format!("archive {ref_name} is malformed: its metadata {what} names a missing object")
    })?;
    Ok(())
}

/// Restore destination: explicit `--path`, else the archived
/// path, else `<repo>/.worktrees/<name>` (upstream
/// `restore_archive`). Relative paths resolve against the
/// current directory, as upstream's `Path.absolute()` does.
fn resolve_dest(repo: &Path, dest: Option<&Path>, meta: &ArchiveMeta) -> Result<PathBuf, String> {
    let raw = match dest {
        Some(d) => d.to_path_buf(),
        None if !meta.path.trim().is_empty() => PathBuf::from(meta.path.clone()),
        None => repo.join(".worktrees").join(&meta.name),
    };
    if raw.is_absolute() {
        return Ok(raw);
    }
    let cwd = std::env::current_dir().map_err(|e| format!("cannot read current directory: {e}"))?;
    Ok(cwd.join(raw))
}

/// Refuse anything but a missing path or an empty directory
/// (upstream: existing files and non-empty directories refuse).
fn check_dest_empty(dest: &Path) -> Result<(), String> {
    if !dest.exists() {
        return Ok(());
    }
    let empty_dir = dest.is_dir()
        && dest
            .read_dir()
            .map(|mut d| d.next().is_none())
            .unwrap_or(false);
    if empty_dir {
        return Ok(());
    }
    Err(format!(
        "{} already exists; pass a different path",
        dest.display()
    ))
}

/// `worktree add` argv restoring the stored branch when that is
/// safe, else detached (upstream `_add_args`): a missing branch
/// is recreated at the archived head (the archive exists so the
/// branch could be deleted); a present branch is reused only when
/// its tip still matches the stored head and it is free.
fn add_args(
    repo: &Path,
    dest: &Path,
    branch: Option<&str>,
    head: &str,
) -> Result<(Vec<String>, bool), String> {
    let dest = dest.to_string_lossy().into_owned();
    let base = || {
        vec![
            "worktree".to_owned(),
            "add".to_owned(),
            "--no-checkout".to_owned(),
        ]
    };
    let mut argv = base();
    let Some(branch) = branch.filter(|b| !b.trim().is_empty()) else {
        argv.extend(["--detach".to_owned(), dest, head.to_owned()]);
        return Ok((argv, true));
    };
    match branch_tip(repo, branch)? {
        None => {
            argv.extend(["-b".to_owned(), branch.to_owned(), dest, head.to_owned()]);
            Ok((argv, false))
        }
        Some(tip) if tip == head && !checked_out_branches(repo)?.contains(branch) => {
            argv.extend([dest, branch.to_owned()]);
            Ok((argv, false))
        }
        _ => {
            argv.extend(["--detach".to_owned(), dest, head.to_owned()]);
            Ok((argv, true))
        }
    }
}

/// Tip commit of `branch`, or `None` when it names nothing
/// (upstream `_branch_tip`). A missing git binary stays fatal.
fn branch_tip(repo: &Path, branch: &str) -> Result<Option<String>, String> {
    let target = format!("refs/heads/{branch}^{{commit}}");
    match git_bytes(repo, &["rev-parse", "--verify", "-q", &target], None) {
        Ok(out) => Ok(Some(String::from_utf8_lossy(&out).trim().to_owned())),
        Err(e) if e.starts_with("cannot run git") => Err(e),
        Err(_) => Ok(None),
    }
}

/// Branches currently checked out in any worktree of the repo
/// (upstream `_checked_out_branches`).
fn checked_out_branches(repo: &Path) -> Result<HashSet<String>, String> {
    const PREFIX: &str = "branch refs/heads/";
    let out = match git_bytes(repo, &["worktree", "list", "--porcelain"], None) {
        Ok(out) => out,
        Err(e) if e.starts_with("cannot run git") => return Err(e),
        Err(_) => return Ok(HashSet::new()),
    };
    Ok(String::from_utf8_lossy(&out)
        .lines()
        .filter_map(|line| line.strip_prefix(PREFIX))
        .map(str::to_owned)
        .collect())
}

/// Apply the archived working tree, then the archived staged
/// index, separately (upstream `restore_archive`): the working
/// tree goes to disk via checkout plus a raw byte replay (the
/// checkout still converts per attributes), and the staged tree
/// becomes the new index.
fn apply_archived_state(dest: &Path, sha: &str, meta: &ArchiveMeta) -> Result<(), String> {
    let empty_tree = git_text(dest, &["mktree"], Some(b""))?;
    let work_tree = format!("{sha}^{{tree}}");
    git_text(dest, &["read-tree", &work_tree], None)?;
    // Attributes from the empty tree (git >= 2.40); older git
    // lacks --attr-source and falls back to the checkout's own
    // attributes (upstream `_raw_attrs`).
    match git_text(
        dest,
        &[
            "--attr-source",
            empty_tree.trim(),
            "checkout-index",
            "-a",
            "-f",
        ],
        None,
    ) {
        Ok(_) => {}
        Err(e) if e.contains("attr-source") => {
            git_text(dest, &["checkout-index", "-a", "-f"], None)?;
        }
        Err(e) => return Err(e),
    }
    write_raw(dest)?;
    let index_tree = format!("{}^{{tree}}", meta.index_commit);
    git_text(dest, &["read-tree", &index_tree], None)?;
    // Best-effort stat refresh, as upstream (failures ignored).
    let _ = git_bytes(dest, &["update-index", "-q", "--refresh"], None);
    Ok(())
}

/// Overwrite every regular file of the index with its blob's
/// exact bytes (upstream `_write_raw`): one `cat-file --batch`
/// round trip, then a direct write per entry. Paths are
/// validated and symlink escapes refused (see [`write_raw_file`]).
fn write_raw(dest: &Path) -> Result<(), String> {
    let out = git_bytes(dest, &["ls-files", "-s", "-z"], None)?;
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for record in out.split(|b| *b == 0) {
        if record.is_empty() {
            continue;
        }
        let Some(tab) = record.iter().position(|b| *b == b'\t') else {
            return Err("cannot parse git ls-files output".to_owned());
        };
        let fields: Vec<&[u8]> = record[..tab]
            .split(|b| *b == b' ')
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() != 3 || (fields[0] != b"100644" && fields[0] != b"100755") {
            continue;
        }
        entries.push((fields[1].to_owned(), record[tab + 1..].to_owned()));
    }
    if entries.is_empty() {
        return Ok(());
    }
    let mut stdin = Vec::new();
    for (sha, _) in &entries {
        stdin.extend_from_slice(sha);
        stdin.push(b'\n');
    }
    let out = git_bytes(dest, &["cat-file", "--batch"], Some(&stdin))?;
    let mut pos = 0;
    for (sha, path) in &entries {
        let name = String::from_utf8_lossy(sha).into_owned();
        let rel = out
            .get(pos..)
            .and_then(|tail| tail.iter().position(|b| *b == b'\n'))
            .ok_or_else(|| format!("short cat-file batch for blob {name}"))?;
        let header_end = pos + rel;
        let header: Vec<&[u8]> = out[pos..header_end].split(|b| *b == b' ').collect();
        if header.len() >= 2 && header[1] == b"missing" {
            return Err(format!("archived blob {name} is missing"));
        }
        let size: usize = header
            .get(2)
            .and_then(|s| std::str::from_utf8(s).ok())
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("cannot parse cat-file header for blob {name}"))?;
        let body = out
            .get(header_end + 1..header_end + 1 + size)
            .ok_or_else(|| format!("short cat-file body for blob {name}"))?;
        pos = header_end + 1 + size + 1;
        write_raw_file(dest, path, body)?;
    }
    Ok(())
}

/// Write one blob's bytes to its archived path. The path must be
/// relative without `..` (a hand-crafted ref must not write
/// outside the destination), and neither the target nor any
/// parent may be a symlink — upstream unlinks a checked-out
/// symlink and writes through; this port refuses instead, so no
/// write can move outside the destination through a link.
fn write_raw_file(dest: &Path, path: &[u8], body: &[u8]) -> Result<(), String> {
    let rel = entry_path(path)?;
    let target = dest.join(&rel);
    let mut cursor = dest.to_path_buf();
    for component in rel.components() {
        cursor.push(component);
        if std::fs::symlink_metadata(&cursor)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(format!(
                "refusing to write through symlink {}",
                cursor.display()
            ));
        }
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    // The checkout just materialized every target with its
    // archived mode, and truncating writes preserve it — no
    // save/restore round trip needed.
    std::fs::write(&target, body).map_err(|e| format!("cannot write {}: {e}", target.display()))?;
    Ok(())
}

/// An archived path as a safe relative path. Non-UTF-8 bytes stay
/// byte-faithful on unix; elsewhere they fail closed (writing a
/// lossy path could hit the wrong file).
fn entry_path(path: &[u8]) -> Result<PathBuf, String> {
    let display = String::from_utf8_lossy(path).into_owned();
    if path.is_empty() {
        return Err("archive holds an empty path; refusing to restore".to_owned());
    }
    let absolute = path.starts_with(b"/")
        || path.starts_with(b"\\")
        || (path.len() > 2 && path[1] == b':' && path[0].is_ascii_alphabetic());
    if absolute {
        return Err(format!(
            "archive holds absolute path {display:?}; refusing to restore"
        ));
    }
    if path
        .split(|b| *b == b'/' || *b == b'\\')
        .any(|s| s == b"..")
    {
        return Err(format!(
            "archive holds escaping path {display:?}; refusing to restore"
        ));
    }
    path_to_buf(path)
        .ok_or_else(|| format!("archive holds non-UTF-8 path {display:?}; refusing to restore"))
}

#[cfg(unix)]
fn path_to_buf(path: &[u8]) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(path)))
}

#[cfg(not(unix))]
fn path_to_buf(path: &[u8]) -> Option<PathBuf> {
    std::str::from_utf8(path).ok().map(PathBuf::from)
}

/// Run git in `cwd` with raw-conversion config forced (see
/// [`RAW_CONFIG`]). `stdin` feeds the process, else it reads
/// null; stdout comes back raw. Failures carry git's capped
/// tail, as upstream (`stderr[-300:]`).
fn git_bytes(cwd: &Path, argv: &[&str], stdin: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use std::process::Stdio;
    let mut cmd = std::process::Command::new("git");
    cmd.arg("-C").arg(cwd);
    for (key, value) in RAW_CONFIG {
        cmd.arg("-c").arg(format!("{key}={value}"));
    }
    cmd.args(argv);
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("cannot run git: {e}"))?;
    if let Some(data) = stdin {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .expect("piped stdin")
            .write_all(data)
            .map_err(|e| format!("cannot feed git: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("git failed: {e}"))?;
    if out.status.success() {
        return Ok(out.stdout);
    }
    let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    if err.is_empty() {
        return Err(format!("git {} failed ({})", argv.join(" "), out.status));
    }
    const CAP: usize = 300;
    let mut start = err.len().saturating_sub(CAP);
    while start < err.len() && !err.is_char_boundary(start) {
        start += 1;
    }
    Err(err[start..].to_owned())
}

/// [`git_bytes`] with lossy text output (for refs, ids, and
/// porcelain — never for file bytes).
fn git_text(cwd: &Path, argv: &[&str], stdin: Option<&[u8]>) -> Result<String, String> {
    git_bytes(cwd, argv, stdin).map(|out| String::from_utf8_lossy(&out).into_owned())
}

/// A published snapshot (upstream `Archive`): the ref that keeps
/// the tree reachable plus what it captured.
#[derive(Debug, Clone)]
#[allow(dead_code)] // Wired by F5 (prune/sweep).
pub(crate) struct ArchiveRecord {
    /// The archive ref (`refs/hermes/archive/<name>…`).
    pub ref_name: String,
    /// The archive name (the ref suffix).
    pub name: String,
    /// The `W` (working-state) commit.
    pub sha: String,
    /// Creation time (unix seconds, as stored in metadata).
    pub created: i64,
    /// Staged-state digest of exactly the captured index.
    pub staged: String,
    /// Oversized untracked paths the snapshot omitted.
    pub skipped: Vec<SkippedUntracked>,
}

/// Per-file untracked cap in MiB (upstream
/// `max_untracked_mb = 50`): bigger untracked files are listed,
/// never captured, and the tree is retained.
const ARCHIVE_MAX_UNTRACKED_MB: f64 = 50.0;

/// Commit identity for archive commits (upstream `_IDENTITY`),
/// so snapshots never depend on the operator's git config.
const ARCHIVE_IDENTITY: [(&str, &str); 4] = [
    ("GIT_AUTHOR_NAME", "Hermes worktree archive"),
    ("GIT_AUTHOR_EMAIL", "hermes-archive@localhost"),
    ("GIT_COMMITTER_NAME", "Hermes worktree archive"),
    ("GIT_COMMITTER_EMAIL", "hermes-archive@localhost"),
];

/// Snapshot preflight: refuse trees archiving would lose
/// (submodule work, embedded repositories, an unmerged index).
/// Read-only; `Ok` means clear to snapshot. The size cap is not
/// a refusal (oversized files are skipped, never captured).
#[allow(dead_code)] // Wired by F5 (prune/sweep).
pub(crate) fn archive_preflight(tree: &Path) -> Result<(), String> {
    let git_dir = PathBuf::from(
        git_text_env(
            tree,
            &["rev-parse", "--absolute-git-dir"],
            None,
            &read_env(),
        )?
        .trim()
        .to_owned(),
    );
    // A submodule keeps the tree: the archive would record a
    // gitlink only, while removing the tree deletes its
    // per-worktree module repositories (upstream `submodule_work`).
    let modules = git_dir.join("modules");
    if modules.is_dir()
        && modules
            .read_dir()
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
    {
        return Err(format!(
            "submodule repository in {} would be deleted with the tree; the tree was kept",
            modules.display()
        ));
    }
    let staged = git_bytes_env(tree, &["ls-files", "--stage", "-z"], None, &read_env())?;
    for record in staged.split(|b| *b == 0) {
        if record.is_empty() {
            continue;
        }
        if record.starts_with(b"160000 ") {
            let path = record
                .iter()
                .position(|b| *b == b'\t')
                .map(|tab| String::from_utf8_lossy(&record[tab + 1..]).into_owned())
                .unwrap_or_else(|| "?".to_owned());
            return Err(format!(
                "submodule {path} cannot be archived (gitlink only); the tree was kept"
            ));
        }
        let fields: Vec<&[u8]> = record
            .split(|b| *b == b'\t')
            .next()
            .unwrap_or(b"")
            .split(|b| *b == b' ')
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() == 3 && fields[2] != b"0" {
            return Err(
                "the index has unmerged entries (resolve conflicts first); nothing was archived"
                    .to_owned(),
            );
        }
    }
    // An untracked embedded repository cannot be captured at all
    // (upstream shows them with a trailing `/`).
    for path in untracked_bytes(tree)? {
        if path.ends_with(b"/") {
            let display = String::from_utf8_lossy(&path);
            return Err(format!(
                "untracked embedded repository {} cannot be archived; the tree was kept",
                display.trim_end_matches('/')
            ));
        }
    }
    Ok(())
}

/// Archive the full working state of `tree` into `repo`
/// (upstream `snapshot_worktree`). Never writes the tree's real
/// index or working files (a temporary `GIT_INDEX_FILE` only);
/// the pre-snapshot state is compared before publishing, and any
/// mismatch fails without adding a ref or touching the tree.
#[allow(dead_code)] // Wired by F5 (prune/sweep).
pub(crate) fn snapshot_worktree(
    repo: &Path,
    tree: &Path,
    reason: &str,
) -> Result<ArchiveRecord, String> {
    archive_preflight(tree)?;
    let tree_name = tree
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| "tree".to_owned());
    let head = git_text(tree, &["rev-parse", "--verify", "HEAD^{commit}"], None)?
        .trim()
        .to_owned();
    let branch = match git_bytes(tree, &["symbolic-ref", "--short", "-q", "HEAD"], None) {
        Ok(out) => {
            let name = String::from_utf8_lossy(&out).trim().to_owned();
            if name.is_empty() { None } else { Some(name) }
        }
        Err(_) => None,
    };
    let git_dir = PathBuf::from(
        git_text(tree, &["rev-parse", "--absolute-git-dir"], None)?
            .trim()
            .to_owned(),
    );
    let untracked = untracked_bytes(tree)?;
    let skipped = split_oversized(tree, &untracked);
    let before = SnapshotState {
        head: head.clone(),
        branch: branch.clone(),
        staged: staged_digest(tree)?,
        untracked: untracked.clone(),
    };

    // Owned temporary index (the guard removes it and its
    // lock file on every path, success or failure).
    let token = format!("hermes-archive-{}-{}", std::process::id(), unique_suffix());
    let tmp_index = git_dir.join(format!("{token}.index"));
    let tmp_lock = git_dir.join(format!("{token}.index.lock"));
    let _guard = TempFiles(vec![tmp_index.clone(), tmp_lock]);
    let tenv = [(index_env_key(), tmp_index.as_os_str())];
    if git_dir.join("index").is_file() {
        std::fs::copy(git_dir.join("index"), &tmp_index)
            .map_err(|e| format!("cannot stage a temporary index: {e}"))?;
    } else {
        git_bytes_env(tree, &["read-tree", &head], None, &tenv)?;
    }
    let staged = staged_digest_env(tree, &tenv)?;
    // Staged state first (write-tree also refuses the unmerged
    // index the preflight already rejected).
    let index_tree = git_text_env(tree, &["write-tree"], None, &tenv)?
        .trim()
        .to_owned();
    let empty_tree = git_text(tree, &["mktree"], Some(b""))?.trim().to_owned();
    // Whole tree minus oversized untracked, via stdin (no path
    // encoding issue for exotic git dirs).
    let mut spec: Vec<u8> = b":(top)\0".to_vec();
    for (path, _) in &skipped {
        spec.extend_from_slice(b":(top,exclude,literal)");
        spec.extend_from_slice(path);
        spec.push(0);
    }
    let add_argv = ["add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul"];
    let mut attr_argv = vec!["--attr-source", empty_tree.as_str()];
    attr_argv.extend(add_argv);
    match git_bytes_env(tree, &attr_argv, Some(&spec), &tenv) {
        Ok(_) => {}
        Err(e) if e.contains("attr-source") => {
            git_bytes_env(tree, &add_argv, Some(&spec), &tenv)?;
        }
        Err(e) => return Err(e),
    }
    // Every blob from the exact bytes on disk (`add` converted
    // them per attributes, which `--attr-source` only partly
    // neutralizes).
    rehash_raw(tree, &tenv)?;
    let work_tree = git_text_env(tree, &["write-tree"], None, &tenv)?
        .trim()
        .to_owned();
    let identity = identity_env();
    let index_commit = git_text_env(
        tree,
        &[
            "commit-tree",
            &index_tree,
            "-p",
            &head,
            "-m",
            &format!("index of {tree_name}"),
        ],
        None,
        &identity,
    )?
    .trim()
    .to_owned();
    let created = unix_now();
    let skipped_json: Vec<Value> = skipped
        .iter()
        .map(|(path, bytes)| {
            serde_json::json!({"path": String::from_utf8_lossy(path), "bytes": bytes})
        })
        .collect();
    let meta = serde_json::json!({
        "version": 1,
        "name": tree_name,
        "path": tree.to_string_lossy(),
        "repo_root": repo.to_string_lossy(),
        "branch": branch,
        "head": head,
        "index_commit": index_commit,
        "created": created,
        "reason": reason,
        "skipped_untracked": skipped_json,
    });
    let message = format!("hermes worktree archive: {tree_name}\n\n{meta}\n");
    let sha = git_text_env(
        tree,
        &["commit-tree", &work_tree, "-p", &head, "-p", &index_commit],
        Some(message.as_bytes()),
        &identity,
    )?
    .trim()
    .to_owned();

    // Compare state before publishing: a tree that changed under
    // us must fail without adding a ref.
    let after = SnapshotState {
        head: git_text(tree, &["rev-parse", "--verify", "HEAD^{commit}"], None)?
            .trim()
            .to_owned(),
        branch: match git_bytes(tree, &["symbolic-ref", "--short", "-q", "HEAD"], None) {
            Ok(out) => {
                let name = String::from_utf8_lossy(&out).trim().to_owned();
                if name.is_empty() { None } else { Some(name) }
            }
            Err(_) => None,
        },
        staged: staged_digest(tree)?,
        untracked: untracked_bytes(tree)?,
    };
    if after != before {
        return Err("the worktree changed during snapshot; nothing was published".to_owned());
    }
    let ref_name = create_ref(repo, &tree_name, &sha)?;
    // Validate re-read: the fresh ref must resolve to our commit.
    let readback = git_text(repo, &["rev-parse", "--verify", &ref_name], None)?
        .trim()
        .to_owned();
    if readback != sha {
        let _ = git_bytes(repo, &["update-ref", "-d", &ref_name, &sha], None);
        return Err(format!(
            "archive ref {ref_name} failed re-read validation; nothing was kept"
        ));
    }
    Ok(ArchiveRecord {
        name: ref_name
            .strip_prefix(ARCHIVE_PREFIX)
            .unwrap_or(&ref_name)
            .to_owned(),
        ref_name,
        sha,
        created,
        staged,
        skipped: skipped
            .into_iter()
            .map(|(path, bytes)| SkippedUntracked {
                path: String::from_utf8_lossy(&path).into_owned(),
                bytes,
            })
            .collect(),
    })
}

/// Pre-snapshot state for the publish-time comparison: HEAD, the
/// checked-out branch, the semantic staged digest, and the
/// untracked set.
#[derive(Debug, Clone, PartialEq)]
struct SnapshotState {
    head: String,
    branch: Option<String>,
    staged: String,
    untracked: Vec<Vec<u8>>,
}

/// Temp files removed on drop (success or failure).
struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            std::fs::remove_file(path).ok();
        }
    }
}

/// Untracked paths as raw bytes (upstream `_untracked`).
fn untracked_bytes(tree: &Path) -> Result<Vec<Vec<u8>>, String> {
    let out = git_bytes(
        tree,
        &["ls-files", "--others", "--exclude-standard", "-z"],
        None,
    )?;
    Ok(out
        .split(|b| *b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| p.to_owned())
        .collect())
}

/// Untracked files over the size cap: listed, never captured
/// (upstream `_split_oversized`). Vanishing files are skipped,
/// never failed.
fn split_oversized(tree: &Path, untracked: &[Vec<u8>]) -> Vec<(Vec<u8>, u64)> {
    let cap = (ARCHIVE_MAX_UNTRACKED_MB * 1024.0 * 1024.0) as u64;
    let mut skipped = Vec::new();
    for rel in untracked {
        let Some(path) = path_to_buf(rel) else {
            continue;
        };
        let Ok(size) = std::fs::symlink_metadata(tree.join(path)).map(|m| m.len()) else {
            continue;
        };
        if size > cap {
            skipped.push((rel.clone(), size));
        }
    }
    skipped
}

/// Digest of the semantic staged entries (upstream
/// `staged_state`): a stat-only refresh leaves it unchanged; any
/// stage/unstage changes it.
fn staged_digest(tree: &Path) -> Result<String, String> {
    staged_digest_env(tree, &[])
}

/// [`staged_digest`] against another index file.
fn staged_digest_env(tree: &Path, env: &[(&str, &std::ffi::OsStr)]) -> Result<String, String> {
    let mut full = Vec::with_capacity(env.len() + 1);
    full.extend_from_slice(env);
    full.push(("GIT_OPTIONAL_LOCKS", std::ffi::OsStr::new("0")));
    let out = git_bytes_env(tree, &["ls-files", "--stage", "-z"], None, &full)?;
    Ok(hermes_cron::delegate::sha256_hex(&out))
}

/// Replace every regular-file blob in the temporary index with
/// the file's exact bytes (upstream `_rehash_raw`). `add` runs
/// content conversion from every attribute source, and
/// `--attr-source` only replaces `.gitattributes`:
/// `info/attributes` and `core.attributesFile` still apply.
/// `hash-object --no-filters` skips all of it.
fn rehash_raw(tree: &Path, tenv: &[(&str, &std::ffi::OsStr)]) -> Result<(), String> {
    let out = git_bytes_env(tree, &["ls-files", "-s", "-z"], None, tenv)?;
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for record in out.split(|b| *b == 0) {
        if record.is_empty() {
            continue;
        }
        let Some(tab) = record.iter().position(|b| *b == b'\t') else {
            continue;
        };
        let fields: Vec<&[u8]> = record[..tab]
            .split(|b| *b == b' ')
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() != 3 || (fields[0] != b"100644" && fields[0] != b"100755") {
            continue;
        }
        let path = &record[tab + 1..];
        let usable = path_to_buf(path).is_some_and(|rel| {
            let full = tree.join(rel);
            full.is_file() && !full.is_symlink()
        });
        if usable {
            entries.push((fields[0].to_owned(), path.to_owned()));
        }
    }
    if entries.is_empty() {
        return Ok(());
    }
    // `--stdin-paths` reads one path per line and C-unquotes a
    // leading `"`: hash those one by one.
    let batch: Vec<&[u8]> = entries
        .iter()
        .map(|(_, path)| path.as_slice())
        .filter(|p| !p.contains(&b'\n') && !p.starts_with(b"\""))
        .collect();
    let mut by_path: std::collections::HashMap<Vec<u8>, Vec<u8>> = std::collections::HashMap::new();
    if !batch.is_empty() {
        let mut stdin = Vec::new();
        for path in &batch {
            stdin.extend_from_slice(path);
            stdin.push(b'\n');
        }
        let hashed = git_bytes_env(
            tree,
            &["hash-object", "-w", "--no-filters", "--stdin-paths"],
            Some(&stdin),
            tenv,
        )?;
        let shas: Vec<&[u8]> = hashed
            .split(|b| b.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if shas.len() != batch.len() {
            return Err("hash-object batch returned the wrong number of ids".to_owned());
        }
        for (path, sha) in batch.into_iter().zip(shas) {
            by_path.insert(path.to_owned(), sha.to_owned());
        }
    }
    for (_, path) in &entries {
        if by_path.contains_key(path) {
            continue;
        }
        let rel = path_to_buf(path).expect("usable entry converts");
        let raw =
            std::fs::read(tree.join(rel)).map_err(|e| format!("cannot read archived file: {e}"))?;
        let sha = git_bytes_env(
            tree,
            &["hash-object", "-w", "--no-filters", "--stdin"],
            Some(&raw),
            tenv,
        )?;
        by_path.insert(
            path.clone(),
            String::from_utf8_lossy(&sha).trim().as_bytes().to_owned(),
        );
    }
    let mut info = Vec::new();
    for (mode, path) in &entries {
        let sha = by_path.get(path).expect("hashed every entry");
        info.extend_from_slice(mode);
        info.push(b' ');
        info.extend_from_slice(sha);
        info.push(b'\t');
        info.extend_from_slice(path);
        info.push(0);
    }
    git_bytes_env(
        tree,
        &["update-index", "-z", "--index-info"],
        Some(&info),
        tenv,
    )?;
    Ok(())
}

/// A tree name as a single valid ref component (upstream
/// `ref_safe`).
fn ref_safe(name: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
            last_dash = false;
        } else if !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches(['-', '.']);
    let safe = if trimmed.is_empty() { "tree" } else { trimmed };
    let safe = safe.replace("..", "-");
    safe.strip_suffix(".lock").unwrap_or(&safe).to_owned()
}

/// A fresh archive ref with create-only semantics: two racing
/// snapshots never overwrite each other's archive; collisions
/// take an unused timestamped suffix (upstream `_create_ref`).
fn create_ref(repo: &Path, name: &str, sha: &str) -> Result<String, String> {
    let base = format!("{ARCHIVE_PREFIX}{}", ref_safe(name));
    let stamp = jiff::ZonedDateTime::now()
        .strftime("%Y%m%dT%H%M%S")
        .to_string();
    let mut candidates = vec![base.clone(), format!("{base}--{stamp}")];
    for i in 2..50 {
        candidates.push(format!("{base}--{stamp}-{i}"));
    }
    for candidate in candidates {
        // Empty old value = create only.
        if git_bytes(
            repo,
            &[
                "update-ref",
                "-m",
                "hermes worktree archive",
                &candidate,
                sha,
                "",
            ],
            None,
        )
        .is_ok()
        {
            return Ok(candidate);
        }
    }
    Err(format!("could not create an archive ref for {name}"))
}

/// Current unix time in seconds (metadata `created`).
fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Process-unique temp-file suffix (timestamp plus a counter, so
/// two racing snapshots never share a temp index).
fn unique_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{nanos}-{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

/// `GIT_INDEX_FILE` key for temp-index env arrays.
fn index_env_key() -> &'static str {
    "GIT_INDEX_FILE"
}

/// Read-only env: never take index locks for pure reads
/// (upstream sets `GIT_OPTIONAL_LOCKS` on the same reads).
fn read_env() -> [(&'static str, &'static std::ffi::OsStr); 1] {
    [("GIT_OPTIONAL_LOCKS", std::ffi::OsStr::new("0"))]
}

/// Archive commit identity env (see [`ARCHIVE_IDENTITY`]).
fn identity_env() -> [(&'static str, &'static std::ffi::OsStr); 4] {
    ARCHIVE_IDENTITY.map(|(key, value)| (key, std::ffi::OsStr::new(value)))
}

/// [`git_bytes`] with extra process env (temp index files,
/// read-only lock mode, commit identity).
fn git_bytes_env(
    cwd: &Path,
    argv: &[&str],
    stdin: Option<&[u8]>,
    env: &[(&str, &std::ffi::OsStr)],
) -> Result<Vec<u8>, String> {
    use std::process::Stdio;
    let mut cmd = std::process::Command::new("git");
    cmd.arg("-C").arg(cwd);
    for (key, value) in RAW_CONFIG {
        cmd.arg("-c").arg(format!("{key}={value}"));
    }
    cmd.args(argv);
    for (key, value) in env {
        cmd.env(key, value);
    }
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("cannot run git: {e}"))?;
    if let Some(data) = stdin {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .expect("piped stdin")
            .write_all(data)
            .map_err(|e| format!("cannot feed git: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("git failed: {e}"))?;
    if out.status.success() {
        return Ok(out.stdout);
    }
    let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    if err.is_empty() {
        return Err(format!("git {} failed ({})", argv.join(" "), out.status));
    }
    const CAP: usize = 300;
    let mut start = err.len().saturating_sub(CAP);
    while start < err.len() && !err.is_char_boundary(start) {
        start += 1;
    }
    Err(err[start..].to_owned())
}

/// [`git_text`] with extra process env.
fn git_text_env(
    cwd: &Path,
    argv: &[&str],
    stdin: Option<&[u8]>,
    env: &[(&str, &std::ffi::OsStr)],
) -> Result<String, String> {
    git_bytes_env(cwd, argv, stdin, env).map(|out| String::from_utf8_lossy(&out).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    fn git(repo: &Path, argv: &[&str]) -> String {
        let out = Command::new("git")
            .args(argv)
            .current_dir(repo)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn git_env(repo: &Path, key: &str, value: &Path, argv: &[&str]) -> String {
        let out = Command::new("git")
            .args(argv)
            .current_dir(repo)
            .env(key, value)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn git_stdin(repo: &Path, argv: &[&str], stdin: &[u8]) -> String {
        use std::io::Write;
        let mut child = Command::new("git")
            .args(argv)
            .current_dir(repo)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn git");
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(stdin)
            .expect("write stdin");
        let out = child.wait_with_output().expect("wait git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    const STAGED_BYTES: &[u8] = b"staged content\n";
    const WORKING_BYTES: &[u8] = b"working content differs\n";
    const UNTRACKED_BYTES: &[u8] = b"untracked capture\n";

    /// A Python-shaped archive: branch `name-br` at HEAD (free, so
    /// restore reuses it), `f.txt` staged as STAGED then modified
    /// to WORKING, plus untracked `g.txt`. Returns
    /// (repo dir guard, repo, branch, head).
    fn archive_fixture(name: &str) -> (tempfile::TempDir, PathBuf, String, String) {
        archive_fixture_with(name, &[])
    }

    fn archive_fixture_with(
        name: &str,
        skipped: &[(&str, u64)],
    ) -> (tempfile::TempDir, PathBuf, String, String) {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path().to_path_buf();
        git(&repo, &["init", "-q"]);
        git(&repo, &["config", "user.email", "t@example.test"]);
        git(&repo, &["config", "user.name", "Tester"]);
        git(&repo, &["config", "commit.gpgsign", "false"]);
        std::fs::write(repo.join("f.txt"), b"base\n").expect("seed");
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-qm", "init"]);
        let head = git(&repo, &["rev-parse", "HEAD"]).trim().to_owned();
        let branch = format!("{name}-br");
        git(&repo, &["branch", &branch, &head]);
        // Staged state S, then working state W over it.
        std::fs::write(repo.join("f.txt"), STAGED_BYTES).expect("staged");
        std::fs::write(repo.join("g.txt"), UNTRACKED_BYTES).expect("untracked");
        git(&repo, &["add", "f.txt"]);
        let index_tree = git(&repo, &["write-tree"]).trim().to_owned();
        let index_commit = git(
            &repo,
            &[
                "commit-tree",
                &index_tree,
                "-p",
                &head,
                "-m",
                &format!("index of {name}"),
            ],
        )
        .trim()
        .to_owned();
        std::fs::write(repo.join("f.txt"), WORKING_BYTES).expect("working");
        // Working tree through a temporary index (the real index
        // keeps S), as the snapshot builder does.
        let tmp_index = repo.join("tmp-fixture.index");
        git_env(&repo, "GIT_INDEX_FILE", &tmp_index, &["read-tree", "HEAD"]);
        git_env(&repo, "GIT_INDEX_FILE", &tmp_index, &["add", "-A"]);
        let work_tree = git_env(&repo, "GIT_INDEX_FILE", &tmp_index, &["write-tree"])
            .trim()
            .to_owned();
        std::fs::remove_file(&tmp_index).ok();
        let skipped: Vec<serde_json::Value> = skipped
            .iter()
            .map(|(path, bytes)| serde_json::json!({"path": path, "bytes": bytes}))
            .collect();
        let meta = serde_json::json!({
            "version": 1,
            "name": name,
            "path": repo.to_string_lossy(),
            "repo_root": repo.to_string_lossy(),
            "branch": branch,
            "head": head,
            "index_commit": index_commit,
            "created": 1700000000,
            "reason": "test fixture",
            "skipped_untracked": skipped,
        });
        let message = format!("hermes worktree archive: {name}\n\n{meta}\n");
        let w = git_stdin(
            &repo,
            &["commit-tree", &work_tree, "-p", &head, "-p", &index_commit],
            message.as_bytes(),
        )
        .trim()
        .to_owned();
        git(
            &repo,
            &["update-ref", &format!("refs/hermes/archive/{name}"), &w],
        );
        (dir, repo, branch, head)
    }

    #[test]
    fn restore_archive_replays_index_and_content() {
        let (_dir, repo, branch, head) = archive_fixture("feat");
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(&repo, "feat", Some(&dest)).expect("restore");
        assert_eq!(restored.ref_name, "refs/hermes/archive/feat");
        assert_eq!(restored.target, dest);
        assert_eq!(restored.head, head);
        assert_eq!(restored.branch.as_deref(), Some(branch.as_str()));
        assert!(!restored.detached);
        assert!(restored.omitted.is_empty());
        // Working bytes on disk, staged bytes in the index: the
        // two states replay separately, as archived.
        assert_eq!(std::fs::read(dest.join("f.txt")).expect("f"), WORKING_BYTES);
        assert_eq!(
            std::fs::read(dest.join("g.txt")).expect("g"),
            UNTRACKED_BYTES
        );
        assert_eq!(git(&dest, &["show", ":f.txt"]).as_bytes(), STAGED_BYTES);
        assert_eq!(
            git(&dest, &["symbolic-ref", "--short", "HEAD"]).trim(),
            branch
        );
        // Archive ref kept; worktree registered on the stored branch.
        assert!(
            !git(
                &repo,
                &["rev-parse", "--verify", "-q", "refs/hermes/archive/feat"]
            )
            .trim()
            .is_empty()
        );
        let listed = git(&repo, &["worktree", "list", "--porcelain"]);
        assert!(listed.contains(dest.to_string_lossy().as_ref()), "{listed}");
    }

    #[test]
    fn restore_archive_refuses_existing_destination() {
        let (_dir, repo, _branch, _head) = archive_fixture("feat");
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        std::fs::create_dir(&dest).expect("mkdir");
        std::fs::write(dest.join("sentinel.txt"), b"untouched\n").expect("sentinel");
        let before = git(&repo, &["worktree", "list", "--porcelain"]);
        let err = restore_archive(&repo, "feat", Some(&dest)).expect_err("must refuse");
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(
            std::fs::read(dest.join("sentinel.txt")).expect("read"),
            b"untouched\n"
        );
        assert_eq!(
            git(&repo, &["worktree", "list", "--porcelain"]),
            before,
            "no registration"
        );
    }

    #[test]
    fn restore_archive_detached_when_branch_busy() {
        let (_dir, repo, branch, head) = archive_fixture("feat");
        // The stored branch is now checked out in the main tree:
        // restore must stand detached rather than steal it.
        git(&repo, &["checkout", "-q", &branch]);
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(&repo, "feat", Some(&dest)).expect("restore");
        assert!(restored.detached);
        assert_eq!(restored.branch.as_deref(), Some(branch.as_str()));
        assert_eq!(restored.head, head);
        assert_eq!(std::fs::read(dest.join("f.txt")).expect("f"), WORKING_BYTES);
        assert_eq!(git(&dest, &["rev-parse", "HEAD"]).trim(), head);
    }

    #[test]
    fn restore_archive_recreates_deleted_branch() {
        let (_dir, repo, branch, head) = archive_fixture("feat");
        git(&repo, &["branch", "-D", &branch]);
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(&repo, "feat", Some(&dest)).expect("restore");
        assert!(!restored.detached);
        assert_eq!(restored.branch.as_deref(), Some(branch.as_str()));
        // The branch is back at the archived head.
        assert_eq!(git(&repo, &["rev-parse", &branch]).trim(), head);
        assert_eq!(
            git(&dest, &["symbolic-ref", "--short", "HEAD"]).trim(),
            branch
        );
    }

    #[test]
    fn restore_archive_reports_omitted_paths() {
        let (_dir, repo, _branch, _head) =
            archive_fixture_with("feat", &[("huge/blob.bin", 150 * 1024 * 1024)]);
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(&repo, "feat", Some(&dest)).expect("restore");
        assert_eq!(
            restored.omitted,
            vec![SkippedUntracked {
                path: "huge/blob.bin".to_owned(),
                bytes: 150 * 1024 * 1024,
            }]
        );
    }

    #[test]
    fn restore_archive_rejects_unknown_malformed_and_ambiguous() {
        let (_dir, repo, _branch, _head) = archive_fixture("feat");
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let err = restore_archive(&repo, "nope", Some(&dest)).expect_err("unknown");
        assert!(err.contains("no archive named nope"), "{err}");

        // A ref whose commit is not an archive record.
        let tree = git_stdin(&repo, &["mktree"], b"");
        let bad = git_stdin(&repo, &["commit-tree", tree.trim()], b"not an archive\n");
        git(
            &repo,
            &["update-ref", "refs/hermes/archive/bad", bad.trim()],
        );
        let err = restore_archive(&repo, "bad", Some(&dest)).expect_err("malformed");
        assert!(err.contains("malformed"), "{err}");

        // Two refs whose metadata names the same tree, with no
        // exact ref left: the request is ambiguous.
        let w = git(&repo, &["rev-parse", "refs/hermes/archive/feat"]);
        git(&repo, &["update-ref", "-d", "refs/hermes/archive/feat"]);
        git(
            &repo,
            &["update-ref", "refs/hermes/archive/feat--2", w.trim()],
        );
        git(
            &repo,
            &["update-ref", "refs/hermes/archive/feat--3", w.trim()],
        );
        let err = restore_archive(&repo, "feat", Some(&dest)).expect_err("ambiguous");
        assert!(err.contains("ambiguous"), "{err}");
    }

    #[test]
    fn restore_raw_write_refuses_symlinks_and_escapes() {
        let dir = tempfile::TempDir::new().expect("dest");
        let dest = dir.path();
        // A plain nested write works.
        write_raw_file(dest, b"sub/f.txt", b"bytes\n").expect("write");
        assert_eq!(
            std::fs::read(dest.join("sub/f.txt")).expect("read"),
            b"bytes\n"
        );
        // Absolute and escaping paths refuse.
        for bad in [
            b"/abs.txt".as_slice(),
            b"../esc.txt".as_slice(),
            b"a/../../esc".as_slice(),
        ] {
            let err = write_raw_file(dest, bad, b"x").expect_err("must refuse");
            assert!(err.contains("refusing to restore"), "{err}");
        }
        // A checked-out symlink is refused, never followed.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("f-target", dest.join("link")).expect("symlink");
            let err = write_raw_file(dest, b"link", b"x").expect_err("must refuse link");
            assert!(err.contains("symlink"), "{err}");
            assert!(!dest.join("f-target").exists(), "nothing written through");
        }
    }

    /// Repo forcing EOL conversion through every attribute source
    /// the snapshot must neutralize (repo config plus
    /// `info/attributes`, which `--attr-source` does not replace).
    fn converting_repo() -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path();
        git(repo, &["init", "-q"]);
        git(repo, &["config", "user.email", "t@example.test"]);
        git(repo, &["config", "user.name", "Tester"]);
        git(repo, &["config", "core.autocrlf", "true"]);
        std::fs::write(repo.join(".git/info/attributes"), "*.txt text eol=crlf\n")
            .expect("attributes");
        std::fs::write(repo.join("f.txt"), b"base\r\n").expect("seed");
        git(repo, &["add", "."]);
        git(repo, &["commit", "-qm", "init"]);
        dir
    }

    #[test]
    fn worktree_snapshot_roundtrip_raw_and_index() {
        let dir = converting_repo();
        let repo = dir.path();
        // Staged one CRLF variant, then wrote another over it: the
        // snapshot must capture both states byte-exact.
        std::fs::write(repo.join("f.txt"), b"staged\r\nedit\r\n").expect("staged");
        git(repo, &["add", "f.txt"]);
        let staged_blob = git_bytes_raw(repo, &["show", ":f.txt"]);
        std::fs::write(repo.join("f.txt"), b"working\r\nedit\r\n").expect("working");
        let working_disk = std::fs::read(repo.join("f.txt")).expect("disk");

        let record = snapshot_worktree(repo, repo, "test roundtrip").expect("snapshot");
        let tree_name = dir.path().file_name().expect("name").to_string_lossy();
        assert_eq!(record.name, ref_safe(&tree_name));
        assert!(record.ref_name.starts_with("refs/hermes/archive/"));
        assert!(!record.sha.is_empty());
        assert!(!record.staged.is_empty());

        // The live tree is untouched: still dirty the same way.
        assert_eq!(
            std::fs::read(repo.join("f.txt")).expect("disk"),
            working_disk
        );
        assert_eq!(git_bytes_raw(repo, &["show", ":f.txt"]), staged_blob);

        // F4 restore replays both states exactly.
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(repo, &record.name, Some(&dest)).expect("restore");
        assert_eq!(restored.ref_name, record.ref_name);
        assert_eq!(std::fs::read(dest.join("f.txt")).expect("f"), working_disk);
        assert_eq!(git_bytes_raw(&dest, &["show", ":f.txt"]), staged_blob);
    }

    #[test]
    fn worktree_snapshot_unmerged_index() {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path();
        git(repo, &["init", "-q"]);
        git(repo, &["config", "user.email", "t@example.test"]);
        git(repo, &["config", "user.name", "Tester"]);
        std::fs::write(repo.join("f.txt"), "base\n").expect("seed");
        git(repo, &["add", "."]);
        git(repo, &["commit", "-qm", "init"]);
        git(repo, &["checkout", "-qb", "side"]);
        std::fs::write(repo.join("f.txt"), "side\n").expect("side");
        git(repo, &["commit", "-qam", "side"]);
        git(repo, &["checkout", "-q", "-"]);
        std::fs::write(repo.join("f.txt"), "main\n").expect("main");
        git(repo, &["commit", "-qam", "main"]);
        let merged = std::process::Command::new("git")
            .args(["merge", "side"])
            .current_dir(repo)
            .output()
            .expect("merge");
        assert!(!merged.status.success(), "fixture must conflict");
        assert!(!git(repo, &["ls-files", "-u"]).trim().is_empty());

        let err = snapshot_worktree(repo, repo, "test").expect_err("must refuse");
        assert!(err.contains("unmerged"), "{err}");

        // All work left alone: conflict markers on disk, index
        // still unmerged, no archive ref, no temp leftovers.
        let disk = std::fs::read_to_string(repo.join("f.txt")).expect("disk");
        assert!(disk.contains("<<<<<<<"), "{disk}");
        assert!(!git(repo, &["ls-files", "-u"]).trim().is_empty());
        assert!(
            git(repo, &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty()
        );
        let git_dir = git(repo, &["rev-parse", "--absolute-git-dir"]);
        let leftovers: Vec<String> = std::fs::read_dir(git_dir.trim())
            .expect("gitdir")
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.starts_with("hermes-archive-"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn worktree_snapshot_skips_oversized_untracked() {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path();
        git(repo, &["init", "-q"]);
        git(repo, &["config", "user.email", "t@example.test"]);
        git(repo, &["config", "user.name", "Tester"]);
        std::fs::write(repo.join("f.txt"), "base\n").expect("seed");
        git(repo, &["add", "."]);
        git(repo, &["commit", "-qm", "init"]);
        // Just over the 50 MiB cap: listed, never captured.
        let big = 50 * 1024 * 1024 + 1;
        std::fs::write(repo.join("huge.bin"), vec![0u8; big]).expect("huge");
        std::fs::write(repo.join("small.txt"), "kept\n").expect("small");

        let record = snapshot_worktree(repo, repo, "cap test").expect("snapshot");
        assert_eq!(
            record.skipped,
            vec![SkippedUntracked {
                path: "huge.bin".to_owned(),
                bytes: big as u64,
            }]
        );
        // The small file is captured; the huge one is absent.
        let target_dir = tempfile::TempDir::new().expect("target");
        let dest = target_dir.path().join("restored");
        let restored = restore_archive(repo, &record.name, Some(&dest)).expect("restore");
        assert_eq!(restored.omitted, record.skipped);
        assert_eq!(
            std::fs::read(dest.join("small.txt")).expect("small"),
            b"kept\n"
        );
        assert!(
            !dest.join("huge.bin").exists(),
            "oversized file not captured"
        );
        // ...and still in the live tree.
        assert_eq!(
            std::fs::metadata(repo.join("huge.bin"))
                .expect("stat")
                .len(),
            big as u64
        );
    }

    #[test]
    fn worktree_snapshot_refuses_embedded_and_gitlinks() {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path();
        git(repo, &["init", "-q"]);
        git(repo, &["config", "user.email", "t@example.test"]);
        git(repo, &["config", "user.name", "Tester"]);
        std::fs::write(repo.join("f.txt"), "base\n").expect("seed");
        git(repo, &["add", "."]);
        git(repo, &["commit", "-qm", "init"]);

        // An untracked embedded repository cannot be captured.
        let nested = repo.join("nested");
        std::fs::create_dir(&nested).expect("mkdir");
        git(&nested, &["init", "-q"]);
        let err = snapshot_worktree(repo, repo, "test").expect_err("embedded");
        assert!(err.contains("embedded repository"), "{err}");
        assert!(
            git(repo, &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty(),
            "no ref on refusal"
        );
        std::fs::remove_dir_all(&nested).expect("remove nested");

        // A bare gitlink entry refuses the same way.
        let head = git(repo, &["rev-parse", "HEAD"]).trim().to_owned();
        git(
            repo,
            &[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("160000,{head},mod"),
            ],
        );
        let err = snapshot_worktree(repo, repo, "test").expect_err("gitlink");
        assert!(err.contains("gitlink"), "{err}");
        assert!(
            git(repo, &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty(),
            "no ref on refusal"
        );
    }

    #[test]
    fn worktree_snapshot_collision_takes_suffixed_ref() {
        let dir = tempfile::TempDir::new().expect("repo");
        let repo = dir.path();
        git(repo, &["init", "-q"]);
        git(repo, &["config", "user.email", "t@example.test"]);
        git(repo, &["config", "user.name", "Tester"]);
        std::fs::write(repo.join("f.txt"), "base\n").expect("seed");
        git(repo, &["add", "."]);
        git(repo, &["commit", "-qm", "init"]);

        let first = snapshot_worktree(repo, repo, "one").expect("first");
        let second = snapshot_worktree(repo, repo, "two").expect("second");
        assert_ne!(first.ref_name, second.ref_name);
        assert!(
            second
                .ref_name
                .starts_with(&format!("{}--", first.ref_name)),
            "{}",
            second.ref_name
        );
        // Both archives restore.
        for record in [&first, &second] {
            let target_dir = tempfile::TempDir::new().expect("target");
            let dest = target_dir.path().join("restored");
            let restored = restore_archive(repo, &record.name, Some(&dest)).expect("restore");
            assert_eq!(restored.ref_name, record.ref_name);
            assert_eq!(std::fs::read(dest.join("f.txt")).expect("f"), b"base\n");
        }
    }

    fn git_bytes_raw(repo: &Path, argv: &[&str]) -> Vec<u8> {
        let out = Command::new("git")
            .args(argv)
            .current_dir(repo)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }
}
