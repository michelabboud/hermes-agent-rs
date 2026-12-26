//! Bounded in-process worker logs (K26l).
//!
//! The production kanban worker runs the claimed task as an in-process
//! agent turn, so there is no subprocess stdout/stderr to capture
//! (upstream's `_default_spawn` log). It records the turn's real outcome
//! in the same place the dashboard's log read (`GET /tasks/{id}/log`,
//! `dashboard_api_kanban::ops`) already looks: `<board dir>/logs/<task
//! id>.log`.
//!
//! # Confinement
//!
//! The log is reached through descriptors pinned from the board
//! directory down (`O_NOFOLLOW` at the board directory, `logs` and the
//! log itself), so a symlink at any of them is refused rather than
//! followed and a directory swapped after the open cannot redirect the
//! next step. Only regular files are written, created `0600` (an
//! existing broader mode is tightened through the handle); `logs` is
//! created `0700`. The task id must be one plain path segment, and every
//! operation touches only that task's `<id>.log` and `<id>.log.1`.
//! Because the path is built from the board's own directory, two boards
//! that share a task id never share a log.
//!
//! # Bound
//!
//! The text is redacted by the in-tree output redactor *before* it is
//! written, every line carries the run id, and one task's log never
//! exceeds [`WORKER_LOG_CAP_BYTES`]: an append that would pass the cap
//! first rotates the current file to the single backup `<id>.log.1`
//! (replacing the previous backup), so at most `2 × cap` bytes exist per
//! task. An entry larger than the cap is cut to it and says so.
//!
//! # Dispatch lock
//!
//! Rotation must not race another writer of the same board. The
//! production worker runs inside the dispatcher tick, which already holds
//! the board's non-blocking dispatch lock (`kanban_driver::
//! dispatch_lock_path`) for the whole tick; taking it again from here
//! would contend with the caller's own flock. So [`append_worker_log`]
//! does not take the lock itself: **the caller must hold the board's
//! dispatch lock**. A task has one live run at a time, so even without it
//! no two writers share a task's files.

use std::io;

use hermes_agent::turn_factory::UnattendedTurnOutcome;

use crate::kanban_boards::BoardRef;
#[cfg(unix)]
use crate::kanban_boards::{PRIVATE_DIR_MODE, PRIVATE_FILE_MODE};

/// Most bytes one task's current log may hold (2 MiB); the backup is
/// bounded by the same figure.
pub(crate) const WORKER_LOG_CAP_BYTES: u64 = 2 * 1024 * 1024;
/// Directory under the board directory that holds worker logs (the
/// layout `dashboard_api_kanban::ops` reads).
const LOGS_DIR: &str = "logs";
/// Current log file suffix (`<task id>.log`).
const LOG_SUFFIX: &str = ".log";
/// The single rotated backup's suffix (`<task id>.log.1`).
const BACKUP_SUFFIX: &str = ".log.1";
/// Longest task id accepted as a file name segment (same bound as the
/// dashboard's log read).
const TASK_ID_SEGMENT_MAX: usize = 128;
/// Line appended where an oversized entry was cut to the cap.
const TRUNCATION_MARKER: &str = "[worker log entry truncated at the log size cap]\n";

/// The refusal error: a path that is not a confined regular file, or an
/// unsafe task id. `InvalidInput` so a caller can tell a refusal from an
/// I/O failure.
fn refusal(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("worker log refused: {what}"),
    )
}

/// Whether `task_id` is safe as one file name segment: plain ASCII
/// letters, digits, `_` and `-`, bounded, never `.`-led.
fn is_safe_segment(task_id: &str) -> bool {
    !task_id.is_empty()
        && task_id.len() <= TASK_ID_SEGMENT_MAX
        && task_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The bytes one append writes: the text redacted, every line prefixed
/// with the run id, newline-terminated, and cut to the cap. Empty text
/// writes nothing.
fn render_entry(run_id: i64, text: &str) -> Vec<u8> {
    let redacted = hermes_cron::redact_script_output(text);
    let prefix = format!("[run {run_id}] ");
    let mut entry = String::with_capacity(redacted.len() + prefix.len() + 1);
    for line in redacted.lines() {
        entry.push_str(&prefix);
        entry.push_str(line);
        entry.push('\n');
    }
    let cap = usize::try_from(WORKER_LOG_CAP_BYTES).unwrap_or(usize::MAX);
    if entry.len() > cap {
        // Room for the marker and the line feed that ends a cut line.
        let mut end = cap.saturating_sub(TRUNCATION_MARKER.len() + 1);
        while !entry.is_char_boundary(end) {
            end -= 1;
        }
        entry.truncate(end);
        // Keep the cut on a line boundary so the marker stands alone.
        if !entry.ends_with('\n') {
            entry.push('\n');
        }
        entry.push_str(TRUNCATION_MARKER);
    }
    entry.into_bytes()
}

/// Append `text` to `<board.dir>/logs/<task_id>.log` for one run.
///
/// Redacts, prefixes every line with `[run <run_id>] `, keeps the file at
/// or under [`WORKER_LOG_CAP_BYTES`] by rotating to `<task_id>.log.1`
/// first, and refuses (`InvalidInput`) a symlink or non-regular entry at
/// the board directory, `logs`, the log or the backup, and an unsafe
/// `task_id`. Empty text writes nothing. Any other I/O failure is
/// returned as it happened.
///
/// The caller must hold the board's dispatch lock (module docs).
pub(crate) fn append_worker_log(
    board: &BoardRef,
    task_id: &str,
    run_id: i64,
    text: &str,
) -> io::Result<()> {
    if !is_safe_segment(task_id) {
        return Err(refusal("task id is not one safe path segment"));
    }
    let entry = render_entry(run_id, text);
    if entry.is_empty() {
        return Ok(());
    }
    confined::append(&board.dir, task_id, &entry)
}

/// The text a worker turn's outcome adds to the log: the typed result
/// class, the turn's exit reason and tool counters, and the turn's real
/// final text — or, for a turn that never produced an outcome, the
/// failure message. Never the prompt, the tool arguments, the
/// environment or the claim lock: none of them reach this function.
pub(crate) fn outcome_log_text(result: &Result<UnattendedTurnOutcome, String>) -> String {
    match result {
        Ok(turn) => {
            let class = if turn.satisfies_completion() {
                "done"
            } else if turn.completed {
                "completed_without_mutating_tool"
            } else if turn.interrupted {
                "interrupted"
            } else {
                "incomplete"
            };
            format!(
                "outcome: {class}\nexit_reason: {}\ntools_attempted: {} tools_blocked: {}\n{}",
                turn.turn_exit_reason,
                turn.tools_attempted,
                turn.tools_blocked,
                if turn.text.is_empty() {
                    "text: (none)".to_owned()
                } else {
                    format!("text:\n{}", turn.text)
                }
            )
        }
        Err(error) => format!("outcome: failed\nerror: {error}"),
    }
}

#[cfg(unix)]
mod confined {
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::io::{self, Write as _};
    use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _};
    use std::path::Path;

    use super::{
        BACKUP_SUFFIX, LOG_SUFFIX, LOGS_DIR, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE,
        WORKER_LOG_CAP_BYTES, refusal,
    };

    const DIR_FLAGS: libc::c_int = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW;
    /// `O_NONBLOCK | O_NOCTTY` keep a FIFO or terminal planted at the log
    /// name from blocking or attaching before the regular-file check.
    const LOG_FLAGS: libc::c_int = libc::O_WRONLY
        | libc::O_APPEND
        | libc::O_CREAT
        | libc::O_NOFOLLOW
        | libc::O_NONBLOCK
        | libc::O_NOCTTY;

    /// Map the errno values a confined open returns for a symlink or a
    /// wrong kind of entry to the refusal; everything else stays as is.
    fn open_error(error: io::Error) -> io::Error {
        match error.raw_os_error() {
            Some(libc::ELOOP | libc::ENOTDIR | libc::EISDIR | libc::ENXIO) => {
                refusal("a symlink or non-regular entry is on the log path")
            }
            _ => error,
        }
    }

    fn cstring(name: &str) -> io::Result<CString> {
        CString::new(name).map_err(|_| refusal("name contains a NUL byte"))
    }

    /// `openat(dir, name, flags, mode)` as an owned [`File`].
    fn openat(
        dir: libc::c_int,
        name: &CStr,
        flags: libc::c_int,
        mode: libc::mode_t,
    ) -> io::Result<File> {
        // SAFETY: `name` is NUL-terminated and outlives the call; `dir`
        // is an open descriptor (or `AT_FDCWD`) for its duration.
        let fd = unsafe {
            libc::openat(
                dir,
                name.as_ptr(),
                flags | libc::O_CLOEXEC,
                libc::c_uint::from(mode),
            )
        };
        if fd < 0 {
            return Err(open_error(io::Error::last_os_error()));
        }
        // SAFETY: `fd` was just returned by `openat` and nothing else
        // owns it; the `File` takes sole ownership and closes it.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    /// The board directory, pinned. An absent one (the default board's
    /// directory is created on first use) is created `0700` and reopened.
    fn open_board_dir(path: &Path) -> io::Result<File> {
        let open = || {
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                .open(path)
                .map_err(open_error)
        };
        match open() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                match std::fs::DirBuilder::new()
                    .mode(PRIVATE_DIR_MODE)
                    .create(path)
                {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
                open()
            }
            other => other,
        }
    }

    /// `logs` under the pinned board directory, created `0700` when
    /// absent, never followed through a symlink.
    fn open_logs_dir(board: &File) -> io::Result<File> {
        let name = cstring(LOGS_DIR)?;
        // SAFETY: `board` is an open directory descriptor and `name` is
        // a NUL-terminated string, both live for the call.
        let made = unsafe {
            libc::mkdirat(
                board.as_raw_fd(),
                name.as_ptr(),
                libc::mode_t::try_from(PRIVATE_DIR_MODE).unwrap_or(0o700),
            )
        };
        if made != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EEXIST) {
                return Err(error);
            }
        }
        openat(board.as_raw_fd(), &name, DIR_FLAGS, 0)
    }

    /// Open the log for append through the pinned `logs` directory: a
    /// symlink is refused by `O_NOFOLLOW`, and the opened handle itself
    /// must be a regular file. A broader mode is tightened on the handle.
    fn open_log(logs: &File, leaf: &CStr) -> io::Result<File> {
        let mode = libc::mode_t::try_from(PRIVATE_FILE_MODE).unwrap_or(0o600);
        let file = openat(logs.as_raw_fd(), leaf, LOG_FLAGS, mode)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(refusal("the log is not a regular file"));
        }
        if meta.permissions().mode() & 0o777 != PRIVATE_FILE_MODE {
            file.set_permissions(std::fs::Permissions::from_mode(PRIVATE_FILE_MODE))?;
        }
        Ok(file)
    }

    /// Move the current log over the single backup. A backup that is a
    /// symlink or not a regular file is refused first, and the current
    /// log is left where it is.
    fn rotate(logs: &File, leaf: &CStr, backup: &CStr) -> io::Result<()> {
        // SAFETY: a zeroed `stat` is a valid out-buffer for `fstatat`.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `logs` is an open descriptor, `backup` NUL-terminated
        // and `stat` a live, writable buffer for the call.
        let status = unsafe {
            libc::fstatat(
                logs.as_raw_fd(),
                backup.as_ptr(),
                &mut stat,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if status == 0 {
            if stat.st_mode & libc::S_IFMT != libc::S_IFREG {
                return Err(refusal("the backup is a symlink or not a regular file"));
            }
        } else {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ENOENT) {
                return Err(error);
            }
        }
        // SAFETY: both names are NUL-terminated and `logs` is an open
        // directory descriptor; `renameat` replaces the backup entry
        // itself and never follows a link at either name.
        let renamed = unsafe {
            libc::renameat(
                logs.as_raw_fd(),
                leaf.as_ptr(),
                logs.as_raw_fd(),
                backup.as_ptr(),
            )
        };
        if renamed != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Append `entry` to `<board_dir>/logs/<task_id>.log`, rotating first
    /// when it would pass the cap.
    pub(super) fn append(board_dir: &Path, task_id: &str, entry: &[u8]) -> io::Result<()> {
        let board = open_board_dir(board_dir)?;
        let logs = open_logs_dir(&board)?;
        let leaf = cstring(&format!("{task_id}{LOG_SUFFIX}"))?;
        let backup = cstring(&format!("{task_id}{BACKUP_SUFFIX}"))?;
        let mut file = open_log(&logs, &leaf)?;
        let size = file.metadata()?.len();
        let incoming = u64::try_from(entry.len()).unwrap_or(u64::MAX);
        if size > 0 && size.saturating_add(incoming) > WORKER_LOG_CAP_BYTES {
            drop(file);
            rotate(&logs, &leaf, &backup)?;
            file = open_log(&logs, &leaf)?;
        }
        file.write_all(entry)
    }
}

/// Without descriptor-relative opens, each step is checked with
/// `symlink_metadata` (a symlink or reparse point is refused) before it
/// is used; the check is the confinement on this platform.
#[cfg(not(unix))]
mod confined {
    use std::fs;
    use std::io::{self, Write as _};
    use std::path::Path;

    use super::{BACKUP_SUFFIX, LOG_SUFFIX, LOGS_DIR, WORKER_LOG_CAP_BYTES, refusal};

    /// `Ok(None)` when absent, `Ok(Some(meta))` for a real entry, and the
    /// refusal for a symlink.
    fn inspect(path: &Path) -> io::Result<Option<fs::Metadata>> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                Err(refusal("a symlink is on the log path"))
            }
            Ok(meta) => Ok(Some(meta)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn ensure_dir(path: &Path) -> io::Result<()> {
        match inspect(path)? {
            Some(meta) if meta.is_dir() => Ok(()),
            Some(_) => Err(refusal("a non-directory is on the log path")),
            None => match fs::create_dir(path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
                Err(error) => Err(error),
            },
        }
    }

    fn open_log(path: &Path) -> io::Result<fs::File> {
        if let Some(meta) = inspect(path)?
            && !meta.is_file()
        {
            return Err(refusal("the log is not a regular file"));
        }
        fs::OpenOptions::new().create(true).append(true).open(path)
    }

    pub(super) fn append(board_dir: &Path, task_id: &str, entry: &[u8]) -> io::Result<()> {
        ensure_dir(board_dir)?;
        let logs = board_dir.join(LOGS_DIR);
        ensure_dir(&logs)?;
        let log = logs.join(format!("{task_id}{LOG_SUFFIX}"));
        let backup = logs.join(format!("{task_id}{BACKUP_SUFFIX}"));
        let mut file = open_log(&log)?;
        let size = file.metadata()?.len();
        let incoming = u64::try_from(entry.len()).unwrap_or(u64::MAX);
        if size > 0 && size.saturating_add(incoming) > WORKER_LOG_CAP_BYTES {
            drop(file);
            if let Some(meta) = inspect(&backup)?
                && !meta.is_file()
            {
                return Err(refusal("the backup is not a regular file"));
            }
            fs::rename(&log, &backup)?;
            file = open_log(&log)?;
        }
        file.write_all(entry)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _, symlink};
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::kanban_boards::BoardRef;

    const TASK: &str = "t_0a1b2c3d";

    fn board_in(root: &Path, slug: &str) -> BoardRef {
        let dir = root.join(slug);
        fs::create_dir_all(&dir).expect("board dir");
        BoardRef {
            home: root.to_path_buf(),
            slug: slug.to_owned(),
            db: dir.join("kanban.db"),
            dir,
        }
    }

    fn log_path(board: &BoardRef, leaf: &str) -> PathBuf {
        board.dir.join("logs").join(leaf)
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    fn turn(completed: bool, interrupted: bool, text: &str) -> UnattendedTurnOutcome {
        UnattendedTurnOutcome {
            text: text.to_owned(),
            completed,
            interrupted,
            turn_exit_reason: "budget_exhausted".to_owned(),
            evidence: Vec::new(),
            tools_attempted: 3,
            tools_blocked: 1,
        }
    }

    #[test]
    fn outcome_log_text_carries_class_reason_and_text_only() {
        let done_without_work = outcome_log_text(&Ok(turn(true, false, "all done")));
        assert!(done_without_work.starts_with("outcome: completed_without_mutating_tool\n"));
        assert!(done_without_work.contains("exit_reason: budget_exhausted\n"));
        assert!(done_without_work.contains("tools_attempted: 3 tools_blocked: 1\n"));
        assert!(done_without_work.ends_with("text:\nall done"));

        assert!(outcome_log_text(&Ok(turn(false, true, ""))).starts_with("outcome: interrupted\n"));
        let incomplete = outcome_log_text(&Ok(turn(false, false, "")));
        assert!(incomplete.starts_with("outcome: incomplete\n"));
        assert!(incomplete.ends_with("text: (none)"));
        assert_eq!(
            outcome_log_text(&Err("transport exploded".to_owned())),
            "outcome: failed\nerror: transport exploded"
        );
    }

    #[test]
    fn worker_log_has_bound_and_no_cross_board_append() {
        // (1) Appends under the cap stay in `<board>/logs/<task>.log`,
        // run-id prefixed, private.
        let tmp = tempfile::tempdir().expect("tempdir");
        let alpha = board_in(tmp.path(), "alpha");
        append_worker_log(&alpha, TASK, 7, "first line\nsecond line").expect("append 1");
        append_worker_log(&alpha, TASK, 8, "next run").expect("append 2");
        let log = log_path(&alpha, &format!("{TASK}.log"));
        assert_eq!(
            fs::read_to_string(&log).expect("read log"),
            "[run 7] first line\n[run 7] second line\n[run 8] next run\n"
        );
        let meta = fs::symlink_metadata(&log).expect("log metadata");
        assert!(meta.is_file());
        #[cfg(unix)]
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(names(&alpha.dir), vec!["logs".to_owned()]);
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(alpha.dir.join("logs"))
                .expect("logs dir")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );

        // (2) Rotation: past 2 MiB exactly one `.log.1` backup, the
        // current file stays bounded, the oldest content only in the
        // backup.
        let rot = board_in(tmp.path(), "rotating");
        let filler = "x".repeat(99);
        for chunk in 0..25 {
            let mut text = format!("chunk-{chunk:03}\n");
            for _ in 0..1000 {
                text.push_str(&filler);
                text.push('\n');
            }
            append_worker_log(&rot, TASK, 1, &text).expect("append chunk");
        }
        let logs = rot.dir.join("logs");
        assert_eq!(
            names(&logs),
            vec![format!("{TASK}.log"), format!("{TASK}.log.1")],
            "exactly one backup"
        );
        let current = fs::read_to_string(logs.join(format!("{TASK}.log"))).expect("current");
        let backup = fs::read_to_string(logs.join(format!("{TASK}.log.1"))).expect("backup");
        assert!(
            current.len() as u64 <= WORKER_LOG_CAP_BYTES,
            "current bounded"
        );
        assert!(
            backup.len() as u64 <= WORKER_LOG_CAP_BYTES,
            "backup bounded"
        );
        assert!(backup.contains("chunk-000"), "oldest content in the backup");
        assert!(
            !current.contains("chunk-000"),
            "oldest content not in current"
        );
        assert!(current.contains("chunk-024"), "newest content in current");
        assert!(
            !backup.contains("chunk-024"),
            "newest content not in backup"
        );
        #[cfg(unix)]
        for name in [format!("{TASK}.log"), format!("{TASK}.log.1")] {
            assert_eq!(
                fs::metadata(logs.join(name)).expect("meta").mode() & 0o777,
                0o600
            );
        }

        // A single entry larger than the cap is cut to the cap and says so.
        let huge = board_in(tmp.path(), "huge");
        let big = "y".repeat(3 * 1024 * 1024);
        append_worker_log(&huge, TASK, 2, &big).expect("append huge");
        let size = fs::metadata(log_path(&huge, &format!("{TASK}.log")))
            .expect("huge meta")
            .len();
        assert!(size <= WORKER_LOG_CAP_BYTES);
        let huge_text = fs::read_to_string(log_path(&huge, &format!("{TASK}.log"))).expect("read");
        assert!(huge_text.contains("truncated"));

        // (3) Two boards, the SAME task id: each append lands in its own
        // board's log only.
        let one = board_in(tmp.path(), "one");
        let two = board_in(tmp.path(), "two");
        append_worker_log(&one, TASK, 1, "only on one").expect("append one");
        append_worker_log(&two, TASK, 1, "only on two").expect("append two");
        let one_text = fs::read_to_string(log_path(&one, &format!("{TASK}.log"))).expect("one");
        let two_text = fs::read_to_string(log_path(&two, &format!("{TASK}.log"))).expect("two");
        assert_eq!(one_text, "[run 1] only on one\n");
        assert_eq!(two_text, "[run 1] only on two\n");

        // (4) Secret-like text is redacted in the file.
        let red = board_in(tmp.path(), "redacted");
        append_worker_log(
            &red,
            TASK,
            3,
            "API_KEY=hunter2-plain\nAuthorization: Bearer abcdef0123456789abcdef\nkey sk-abcdefghijklmnopqrstuvwxyz0123 end",
        )
        .expect("append secrets");
        let red_text = fs::read_to_string(log_path(&red, &format!("{TASK}.log"))).expect("red");
        assert!(!red_text.contains("hunter2-plain"), "{red_text}");
        assert!(!red_text.contains("abcdef0123456789abcdef"), "{red_text}");
        assert!(
            !red_text.contains("sk-abcdefghijklmnopqrstuvwxyz0123"),
            "{red_text}"
        );
        assert!(red_text.contains("[REDACTED]"), "{red_text}");

        // (5) A symlinked log file, a symlinked logs directory, a
        // symlinked backup at rotation and an unsafe task id are
        // refused and the targets stay untouched.
        #[cfg(unix)]
        {
            let sym = board_in(tmp.path(), "symlinks");
            let victim = tmp.path().join("victim.txt");
            fs::write(&victim, "precious").expect("victim");
            fs::create_dir_all(sym.dir.join("logs")).expect("logs");
            symlink(&victim, log_path(&sym, &format!("{TASK}.log"))).expect("symlink log");
            let error =
                append_worker_log(&sym, TASK, 1, "pwned").expect_err("symlinked log refused");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{error}");
            assert_eq!(fs::read_to_string(&victim).expect("victim"), "precious");

            let sym_dir = board_in(tmp.path(), "symdir");
            let elsewhere = tmp.path().join("elsewhere");
            fs::create_dir_all(&elsewhere).expect("elsewhere");
            symlink(&elsewhere, sym_dir.dir.join("logs")).expect("symlink logs dir");
            let error = append_worker_log(&sym_dir, TASK, 1, "pwned").expect_err("symlinked dir");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{error}");
            assert!(
                names(&elsewhere).is_empty(),
                "nothing written through the link"
            );

            let sym_bak = board_in(tmp.path(), "symbak");
            let logs = sym_bak.dir.join("logs");
            fs::create_dir_all(&logs).expect("logs");
            let full = "z".repeat(usize::try_from(WORKER_LOG_CAP_BYTES).expect("cap fits") - 10);
            fs::write(logs.join(format!("{TASK}.log")), &full).expect("full log");
            symlink(&victim, logs.join(format!("{TASK}.log.1"))).expect("symlink backup");
            let error =
                append_worker_log(&sym_bak, TASK, 1, "rotate me please").expect_err("backup");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{error}");
            assert_eq!(fs::read_to_string(&victim).expect("victim"), "precious");
            assert_eq!(
                fs::read_to_string(logs.join(format!("{TASK}.log"))).expect("log intact"),
                full,
                "the current log is not rotated away when the backup is refused"
            );
        }

        let unsafe_ids = ["", "..", "../escape", "a/b", ".hidden", "t 1", "t\0x"];
        let safe_board = board_in(tmp.path(), "unsafe-ids");
        for id in unsafe_ids {
            let error = append_worker_log(&safe_board, id, 1, "x").expect_err(id);
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::InvalidInput,
                "{id:?}: {error}"
            );
        }
        assert!(
            !tmp.path().join("escape.log").exists(),
            "no write outside the board"
        );
    }
}
