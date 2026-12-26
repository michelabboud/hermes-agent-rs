//! Per-profile-home PID lock (`gateway.lock` + `gateway.pid`).
//!
//! Mirrors the Python gateway daemon's ownership files under the
//! profile home (`gateway/status.py`: `_get_pid_path`,
//! `_get_gateway_lock_path`, `_build_pid_record`,
//! `acquire_gateway_runtime_lock`):
//!
//! - `gateway.lock` is held with an exclusive non-blocking `flock`
//!   (via `fd-lock`). A second instance fails fast with
//!   [`DaemonError::AlreadyRunning`] instead of blocking.
//! - `gateway.pid` holds a JSON record `{pid, kind, start_time,
//!   hermes_home, argv}` used for diagnostics and stale detection.
//! - The lock file inode is NEVER unlinked (another contender may
//!   already have opened it; a fresh inode would split the lock).
//!   The PID file is removed on clean release only when it still
//!   names this process.
//!
//! Stale detection: the flock is authoritative (the OS releases it
//! when the holder dies, whatever the PID file says). The recorded
//! PID additionally gets a live check (`kill(pid, 0)` semantics plus
//! a start-time fingerprint guard against PID reuse, mirroring
//! Python's `_live_pid_from_record`) purely to enrich the refusal
//! error with `stale_suspected`.
//!
//! This module owns identity files inside the profile home only. It
//! never opens any database (hard constraint 1).

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use fd_lock::RwLock;
use serde::{Deserialize, Serialize};

use crate::error::{DaemonError, DaemonResult};

/// Lock file name inside the profile home (Python parity).
pub const LOCK_FILENAME: &str = "gateway.lock";
/// PID record file name inside the profile home (Python parity).
pub const PID_FILENAME: &str = "gateway.pid";
/// `kind` value recorded in the PID file (Python parity).
pub const GATEWAY_KIND: &str = "hermes-agent";

/// JSON record persisted in `gateway.pid` while the lock is held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PidRecord {
    /// PID of the daemon process.
    pub pid: u32,
    /// Always `"hermes-agent"`.
    pub kind: String,
    /// Process start-time fingerprint (Linux `/proc` field 22;
    /// `null` where unavailable). Guards against PID reuse.
    pub start_time: Option<u64>,
    /// Canonical profile home string.
    pub hermes_home: String,
    /// Process argv at startup.
    pub argv: Vec<String>,
}

/// Builds a [`PidRecord`] for the current process.
pub fn current_pid_record(home: &Path) -> PidRecord {
    let pid = std::process::id();
    PidRecord {
        pid,
        kind: GATEWAY_KIND.to_owned(),
        start_time: process_start_time(pid),
        hermes_home: home.to_string_lossy().into_owned(),
        argv: std::env::args().collect(),
    }
}

/// True when `pid` names a live process. Uses `kill(pid, 0)`:
/// success or `EPERM` (exists, owned by someone else) means alive;
/// `ESRCH` means dead. PID 0 and negative-as-u32 wraparounds are dead.
/// Windows probes with `OpenProcess`, the native existence check.
pub fn pid_is_live(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        // SAFETY: kill(2) with signal 0 is a pure existence probe; it
        // sends nothing. pid fits in libc::pid_t for any realistic pid.
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        let exists = rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        if !exists {
            return false;
        }
        // A zombie child still answers kill(pid, 0) but is finished:
        // dashboard-spawned actions would otherwise poll as running
        // forever. Linux: state Z/X in /proc/<pid>/stat means dead.
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && proc_state_is_dead(&stat)
        {
            return false;
        }
        true
    }
    #[cfg(windows)]
    {
        windows_pid_is_live(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

/// Private Windows process probes over `windows-sys`: an owned
/// handle that always closes, plus the liveness, creation-time and
/// image-path reads built on it.
#[cfg(windows)]
mod win {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::path::PathBuf;

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, FILETIME, GetLastError, HANDLE, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        QueryFullProcessImageNameW, WaitForSingleObject,
    };

    /// UTF-16 units reserved for an image path: the extended-length
    /// path ceiling, so no valid path is truncated.
    const IMAGE_PATH_UNITS: usize = 32_768;

    /// Owned process handle, closed on drop.
    struct Handle(HANDLE);

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: the handle came from a successful OpenProcess
            // and is closed exactly once, here.
            unsafe { CloseHandle(self.0) };
        }
    }

    /// Open `pid` with query-limited and synchronize access. `Err`
    /// carries the Win32 error code.
    fn open(pid: u32) -> Result<Handle, u32> {
        // SAFETY: plain OpenProcess call with no inheritance.
        let handle = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                0,
                pid,
            )
        };
        if handle.is_null() {
            // SAFETY: GetLastError has no preconditions.
            Err(unsafe { GetLastError() })
        } else {
            Ok(Handle(handle))
        }
    }

    /// Liveness without signalling anything. A refused open
    /// (protected or another user's process) still proves existence,
    /// as `EPERM` does on Unix, but not identity.
    pub(super) fn pid_is_live(pid: u32) -> bool {
        match open(pid) {
            Err(code) => code == ERROR_ACCESS_DENIED,
            Ok(handle) => {
                // SAFETY: the handle is open and owned by `handle`.
                match unsafe { WaitForSingleObject(handle.0, 0) } {
                    WAIT_TIMEOUT => true,
                    WAIT_OBJECT_0 => false,
                    // A failed wait cannot prove the process exited.
                    _ => true,
                }
            }
        }
    }

    /// Creation time as the unsigned 64-bit FILETIME, or `None` when
    /// the process cannot be opened or queried.
    pub(super) fn creation_time(pid: u32) -> Option<u64> {
        let handle = open(pid).ok()?;
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut creation, mut exit, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: all four out-pointers reference live FILETIMEs.
        let ok =
            unsafe { GetProcessTimes(handle.0, &mut creation, &mut exit, &mut kernel, &mut user) };
        (ok != 0)
            .then(|| (u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime))
    }

    /// Full image path of `pid`, or `None` when it cannot be read.
    pub(super) fn image_path(pid: u32) -> Option<PathBuf> {
        let handle = open(pid).ok()?;
        let mut buffer = vec![0u16; IMAGE_PATH_UNITS];
        let mut length = IMAGE_PATH_UNITS as u32;
        // SAFETY: `buffer` holds `length` writable units; the call
        // updates `length` to the number written.
        let ok =
            unsafe { QueryFullProcessImageNameW(handle.0, 0, buffer.as_mut_ptr(), &mut length) };
        if ok == 0 || length == 0 {
            return None;
        }
        Some(PathBuf::from(OsString::from_wide(
            &buffer[..length as usize],
        )))
    }
}

#[cfg(windows)]
fn windows_pid_is_live(pid: u32) -> bool {
    win::pid_is_live(pid)
}

/// True when a `/proc/<pid>/stat` line's state field (first token
/// after the parenthesised comm) is Zombie or Dead.
/// Only called from the Linux `/proc` paths; unused elsewhere.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_state_is_dead(stat: &str) -> bool {
    let Some(close) = stat.rfind(')') else {
        return false;
    };
    matches!(
        stat[close + 1..].split_whitespace().next(),
        Some("Z" | "X" | "x")
    )
}

/// Start-time fingerprint for `pid` (PID-reuse guard). On Linux this
/// is field 22 of `/proc/<pid>/stat` (clock ticks since boot); on
/// Windows it is the unsigned creation FILETIME. Elsewhere `None`; callers treat unknown as
/// "cannot distinguish", never as proof of reuse.
pub fn process_start_time(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // Field 2 (comm) is parenthesised and may contain spaces or
        // parens; fields after it start at state (field 3). The
        // start time is field 22 overall == index 19 after comm.
        let close = stat.rfind(')')?;
        let rest = stat.get(close + 2..)?;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        // rest[0] is field 3 (state); field 22 is rest[19].
        fields.get(19)?.parse::<u64>().ok()
    }
    #[cfg(windows)]
    {
        win::creation_time(pid)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = pid;
        None
    }
}

/// True when the record's PID is alive AND (when both fingerprints
/// are known) the start times still agree. Mirrors Python's
/// `_live_pid_from_record` / `_start_times_conflict`.
pub fn record_pid_is_live(record: &PidRecord) -> bool {
    if !pid_is_live(record.pid) {
        return false;
    }
    if let (Some(recorded), Some(current)) = (record.start_time, process_start_time(record.pid))
        && recorded != current
    {
        return false;
    }
    true
}

/// Executable basenames that name hermes by themselves: the crate
/// binary (`hermes-agent`), the native-install name (`hermes`), and
/// their Windows `.exe` forms. Matched exactly, ASCII
/// case-insensitively (Windows shells and installers vary the case
/// of `.EXE`); a prefix, suffix, or lookalike never matches. Any
/// other basename can only prove identity through the kernel's
/// executable path (see [`renamed_service_proven`]).
const HERMES_EXECUTABLE_NAMES: [&str; 4] =
    ["hermes-agent", "hermes", "hermes-agent.exe", "hermes.exe"];

/// True when `arg0`'s basename is one of [`HERMES_EXECUTABLE_NAMES`]
/// (the serving argv0 may be a relative or absolute invocation
/// path). Pure: no filesystem access.
fn argv0_is_hermes(arg0: &str) -> bool {
    Path::new(arg0)
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            HERMES_EXECUTABLE_NAMES
                .iter()
                .any(|known| name.eq_ignore_ascii_case(known))
        })
}

/// True when argv slot 1 — and only slot 1 — is one of `services`.
fn argv_names_service_verb(argv: &[String], services: &[&str]) -> bool {
    argv.get(1)
        .is_some_and(|verb| services.contains(&verb.as_str()))
}

/// Exact service-argv predicate: `argv[0]` names a hermes
/// executable (see [`HERMES_EXECUTABLE_NAMES`]) and `argv[1]` is one
/// of `services`. Position-exact on purpose — a `gateway` word
/// anywhere else in argv (a chat prompt, a path component, a flag
/// value) never proves daemon identity. Name-based and pure: a
/// renamed executable is recognised only by
/// [`ProcIdentity::is_service`], which can consult the kernel.
pub fn argv_is_service(argv: &[String], services: &[&str]) -> bool {
    argv.first().is_some_and(|arg0| argv0_is_hermes(arg0))
        && argv_names_service_verb(argv, services)
}

/// Renamed-executable proof for an argv whose basename is not a
/// known hermes name: argv slot 1 is one of `services` AND the
/// kernel-captured executable of that process equals the canonical
/// executable of THIS process. An unknown side (`None`, e.g. the
/// current executable failed to canonicalise) refuses: argv[0] is
/// caller-controlled text and is never proof on its own.
fn renamed_service_proven(
    argv: &[String],
    services: &[&str],
    live_exe: Option<&Path>,
    current_exe: Option<&Path>,
) -> bool {
    argv_names_service_verb(argv, services)
        && matches!((live_exe, current_exe), (Some(live), Some(current)) if live == current)
}

/// The kernel's executable path with Linux's ` (deleted)` marker
/// removed (an upgraded binary replaced on disk keeps running from
/// the unlinked inode and reports `<path> (deleted)`). Lossy for
/// non-UTF-8 paths; a mangled path then fails to canonicalise.
fn without_deleted_marker(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    PathBuf::from(text.strip_suffix(" (deleted)").unwrap_or(&text))
}

/// Canonical path of the executable THIS process runs, normalised
/// the same way [`proc_exe`] normalises another process's, so the
/// two compare directly. `None` when it cannot be resolved or
/// canonicalised — callers then refuse a renamed alias.
fn canonical_current_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    without_deleted_marker(&exe).canonicalize().ok()
}

/// Live `/proc/<pid>/cmdline` split on NUL into argv (the trailing
/// empty field after the final NUL is dropped). `None` when the
/// process is gone or cmdline is unreadable/empty.
pub fn read_proc_argv(pid: u32) -> Option<Vec<String>> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let mut args: Vec<String> = bytes
        .split(|b| *b == 0)
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .collect();
    while args.last().is_some_and(String::is_empty) {
        args.pop();
    }
    if args.is_empty() { None } else { Some(args) }
}

/// Canonical `/proc/<pid>/exe` target (the kernel's authoritative
/// executable path; a replaced binary reports a ` (deleted)` suffix,
/// stripped before canonicalising). `None` when unreadable.
pub fn proc_exe(pid: u32) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let path = win::image_path(pid)?;
        Some(path.canonicalize().unwrap_or(path))
    }
    #[cfg(not(windows))]
    {
        let target = std::fs::read_link(format!("/proc/{pid}/exe")).ok()?;
        let path = without_deleted_marker(&target);
        Some(path.canonicalize().unwrap_or(path))
    }
}

/// Identity tuple for one process: `(pid, canonical exe, argv[1],
/// /proc starttime)`, captured at observation time and re-verified
/// immediately before any signal is sent to that pid. PID reuse
/// after capture changes at least the starttime (and usually the
/// exe/argv), so a stale tuple never authorises a signal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcIdentity {
    pub pid: u32,
    pub exe: PathBuf,
    pub argv1: String,
    pub argv: Vec<String>,
    pub start_time: Option<u64>,
}

impl ProcIdentity {
    /// Capture the identity tuple for `pid` right now; `None` when
    /// any component is unreadable (process gone, no argv[1]).
    pub fn capture(pid: u32) -> Option<Self> {
        let argv = read_proc_argv(pid)?;
        let argv1 = argv.get(1)?.clone();
        let exe = proc_exe(pid)?;
        Some(Self {
            pid,
            exe,
            argv1,
            argv,
            start_time: process_start_time(pid),
        })
    }

    /// True when the live process at `pid` still carries exactly
    /// this tuple (canonical exe, full argv, starttime).
    pub fn still_matches(&self) -> bool {
        let Some(current) = Self::capture(self.pid) else {
            return false;
        };
        current.exe == self.exe
            && current.argv == self.argv
            && current.start_time == self.start_time
    }

    /// True when this identity is a serving daemon: `argv[1]` in
    /// `services`, and either argv0 is a known hermes executable
    /// name ([`argv_is_service`]) or — for any other basename — the
    /// captured kernel executable equals this process's canonical
    /// executable (a renamed copy of ourselves). Canonicalisation
    /// failure refuses the renamed path.
    pub fn is_service(&self, services: &[&str]) -> bool {
        argv_is_service(&self.argv, services)
            || renamed_service_proven(
                &self.argv,
                services,
                Some(&self.exe),
                canonical_current_exe().as_deref(),
            )
    }

    /// Settled capture for SIGNALING paths: [`Self::capture`]
    /// reads argv, exe, and starttime as three separate reads,
    /// so a process caught mid-exec can yield a tuple mixed
    /// across two images. This captures twice ~25 ms apart and
    /// returns the tuple only when both captures are identical
    /// (retrying a few times for a just-forked child still in
    /// its exec transition); `None` when the tuple never
    /// settles — callers must then REFUSE to signal.
    pub fn capture_settled(pid: u32) -> Option<Self> {
        for _ in 0..3 {
            let first = Self::capture(pid)?;
            std::thread::sleep(std::time::Duration::from_millis(25));
            let second = Self::capture(pid)?;
            if first == second {
                return Some(second);
            }
        }
        None
    }
}

/// How a verified signal was delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalDelivery {
    /// Via a pidfd held open across verification
    /// (`pidfd_open` + `pidfd_send_signal`): the fd pins the
    /// process, so PID reuse after verification cannot divert
    /// the signal to a different process.
    Pidfd,
    /// Via numeric `kill(2)` immediately after a settled-tuple
    /// re-verification (pidfd unavailable on this kernel or
    /// platform). Residual: a PID recycled in the tiny window
    /// between verification and `kill` could still receive the
    /// signal; the settled tuple makes that window require an
    /// exec-complete replacement process, not just a recycled
    /// number.
    KillFallback,
}

/// Signal the process named by `identity`, but only when a
/// fresh settled capture still equals `identity` exactly.
/// On Linux the signal goes through a pidfd opened BEFORE
/// verification and held across it, so the verified process
/// and the signalled process are the same by construction;
/// when pidfd is unavailable (old kernel, non-Linux) it falls
/// back to `kill(2)` immediately after verification (see
/// [`SignalDelivery::KillFallback`] for the residual).
/// Windows has no SIGTERM/SIGKILL equivalent and never terminates a
/// PID taken from a record: it always returns `None`.
/// Returns `None` — signalling nothing — when the tuple does
/// not re-verify or delivery fails.
pub fn signal_verified(identity: &ProcIdentity, signal: i32) -> Option<SignalDelivery> {
    #[cfg(target_os = "linux")]
    if let Some(delivery) = signal_via_pidfd(identity, signal) {
        return delivery;
    }
    if ProcIdentity::capture_settled(identity.pid).as_ref() != Some(identity) {
        return None;
    }
    #[cfg(unix)]
    {
        // SAFETY: pid is the re-verified identity's pid; `signal`
        // is the caller's SIGTERM/SIGKILL-class signal number.
        let rc = unsafe { libc::kill(identity.pid as libc::pid_t, signal) };
        (rc == 0).then_some(SignalDelivery::KillFallback)
    }
    #[cfg(not(unix))]
    {
        // Windows has no signal to deliver and a PID taken from a
        // record is never terminated: service management goes
        // through the service manager instead.
        let _ = signal;
        None
    }
}

/// Linux pidfd delivery: `Some(Some(Pidfd))` on delivery,
/// `Some(None)` when this path owns the attempt but refuses
/// or fails (never fall through to a racy numeric kill after
/// a pidfd was held), `None` only when no pidfd could be
/// opened at all (caller falls back to `kill(2)`).
#[cfg(target_os = "linux")]
fn signal_via_pidfd(identity: &ProcIdentity, signal: i32) -> Option<Option<SignalDelivery>> {
    // SAFETY: pidfd_open with a plain pid and flags 0. The fd
    // pins the process identity for as long as it is open.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, identity.pid as libc::pid_t, 0u32) };
    if fd < 0 {
        return None;
    }
    let verified = ProcIdentity::capture_settled(identity.pid).as_ref() == Some(identity);
    let delivered = if verified {
        // SAFETY: fd is a live pidfd for the verified process;
        // NULL siginfo asks for plain signal delivery.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                fd,
                signal as libc::c_int,
                std::ptr::null_mut::<libc::siginfo_t>(),
                0u32,
            )
        };
        rc == 0
    } else {
        false
    };
    // SAFETY: fd is owned by this call and closed exactly once.
    unsafe { libc::close(fd as libc::c_int) };
    Some(delivered.then_some(SignalDelivery::Pidfd))
}

/// Settled identity for `pid` restricted to a serving-daemon
/// argv under `services`, additionally requiring the record's
/// start-time fingerprint to agree when the record carries
/// one (legacy bare records carry none). `None` — refuse to
/// signal — when any check fails.
pub fn settled_service_identity(record: &PidRecord, services: &[&str]) -> Option<ProcIdentity> {
    let identity = ProcIdentity::capture_settled(record.pid)?;
    if !identity.is_service(services) {
        return None;
    }
    if let (Some(recorded), Some(current)) = (record.start_time, identity.start_time)
        && recorded != current
    {
        return None;
    }
    Some(identity)
}

/// One readiness poll for a spawned gateway (mirrors the CLI
/// `wait_gateway_ready` semantics in `hermes-cli`): the
/// post-bind pid record, a live settled service identity under
/// its start-time guard, and — when the concrete listener is
/// known — a successful TCP accept probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatewayReady {
    /// The record names THIS spawned pid and it serves.
    Ready(u32),
    /// A concurrent daemon's verified record published first.
    Winner(u32),
    /// Neither: keep polling until the caller's budget ends.
    NotReady,
}

/// One bounded TCP connect: true when something accepts on
/// `addr` (the CLI readiness helper's 200 ms probe).
fn listener_accepts(addr: std::net::SocketAddr) -> bool {
    std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(200)).is_ok()
}

/// Single readiness poll (see [`GatewayReady`]); sleep-free so
/// callers keep their own poll cadence and budget handling.
pub fn gateway_ready_poll_once(
    home: &Path,
    spawned_pid: u32,
    listener: Option<std::net::SocketAddr>,
) -> GatewayReady {
    let Some(record) = read_pid_record(&home.join(PID_FILENAME)) else {
        return GatewayReady::NotReady;
    };
    if record.pid == spawned_pid {
        let ready = record_pid_is_live(&record)
            && settled_service_identity(&record, &SERVICE_ARGV1).is_some()
            && listener.is_none_or(listener_accepts);
        if ready {
            GatewayReady::Ready(spawned_pid)
        } else {
            GatewayReady::NotReady
        }
    } else if record_pid_is_live(&record)
        && settled_service_identity(&record, &SERVICE_ARGV1).is_some()
    {
        GatewayReady::Winner(record.pid)
    } else {
        GatewayReady::NotReady
    }
}

/// Serving subcommands whose argv proves the shared daemon
/// (`gateway`, `dashboard`, and `serve` all run it).
pub const SERVICE_ARGV1: [&str; 3] = ["gateway", "dashboard", "serve"];

/// True when `existing` is a live winner's record that a new
/// publisher must not overwrite: a different pid than the
/// publisher's, live under the starttime guard, and the live
/// process's argv exactly proves a serving daemon (a known hermes
/// executable name, or an unrecognised name whose kernel
/// executable is this process's canonical executable). A live pid
/// whose argv does not prove service (PID-reuse stranger, legacy
/// bare record) does NOT block: the publisher holds the flock,
/// so no real daemon can be displaced by overwriting it.
fn live_record_wins(existing: &PidRecord, own_pid: u32) -> bool {
    let argv = read_proc_argv(existing.pid);
    let live_exe = proc_exe(existing.pid);
    live_record_wins_with(
        existing,
        own_pid,
        record_pid_is_live(existing),
        argv.as_deref(),
        live_exe.as_deref(),
        canonical_current_exe().as_deref(),
    )
}

/// Pure core of [`live_record_wins`] (live argv, the live
/// process's kernel executable, and this process's canonical
/// executable supplied by the caller so tests script the evidence
/// instead of needing a `hermes-agent gateway` process).
fn live_record_wins_with(
    existing: &PidRecord,
    own_pid: u32,
    live: bool,
    live_argv: Option<&[String]>,
    live_exe: Option<&Path>,
    current_exe: Option<&Path>,
) -> bool {
    if existing.pid == own_pid || !live {
        return false;
    }
    match live_argv {
        Some(argv) => {
            argv_is_service(argv, &SERVICE_ARGV1)
                || renamed_service_proven(argv, &SERVICE_ARGV1, live_exe, current_exe)
        }
        None => existing.start_time.is_some(),
    }
}

/// Reads and parses `gateway.pid` at `pid_path`. Returns `None` for
/// a missing, unreadable, or malformed file (legacy bare-integer
/// content is also accepted, mirroring Python's `bare_pid_ok`).
/// Never panics on garbage bytes.
pub fn read_pid_record(pid_path: &Path) -> Option<PidRecord> {
    let raw = std::fs::read_to_string(pid_path).ok()?;
    let trimmed = raw.trim().trim_start_matches('\u{feff}');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(record) = serde_json::from_str::<PidRecord>(trimmed) {
        return Some(record);
    }
    // Legacy bare-integer PID file.
    let pid: u32 = trimmed.parse().ok()?;
    Some(PidRecord {
        pid,
        kind: GATEWAY_KIND.to_owned(),
        start_time: None,
        hermes_home: String::new(),
        argv: Vec::new(),
    })
}

/// Owning handle to a held PID lock. Dropping it releases the flock
/// (by closing the file) and removes `gateway.pid` when it still
/// names this process. The lock file itself is kept.
pub struct PidLock {
    home: PathBuf,
    lock_path: PathBuf,
    pid_path: PathBuf,
    record: PidRecord,
    // Keeps the lock fd open; the fd-lock write guard is forgotten
    // at acquisition so the flock lives exactly as long as this fd.
    // unix flock locks are per open-file-description: closing the fd
    // (drop) releases the lock. See acquire().
    _lock_file: RwLock<File>,
}

impl std::fmt::Debug for PidLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PidLock")
            .field("home", &self.home)
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

impl PidLock {
    /// Acquire the lock for `home` and publish the PID record in
    /// one step. Prefer [`Self::acquire_locked`] +
    /// [`Self::publish_record`] when the record must only become
    /// visible after the listeners bind (daemon start path), so
    /// `gateway status` can never name a process that is not
    /// actually serving yet.
    pub fn acquire(home: &Path) -> DaemonResult<Self> {
        let lock = Self::acquire_locked(home)?;
        lock.publish_record()?;
        Ok(lock)
    }

    /// Acquire the flock for `home`, creating the directory and
    /// lock file when absent, WITHOUT publishing the PID record.
    /// Fails fast with [`DaemonError::AlreadyRunning`] when
    /// another instance holds the flock. A stale `gateway.pid`
    /// next to a free flock (dead holder) is left untouched
    /// until [`Self::publish_record`] overwrites it.
    pub fn acquire_locked(home: &Path) -> DaemonResult<Self> {
        std::fs::create_dir_all(home).map_err(|source| DaemonError::Io {
            path: home.to_path_buf(),
            source,
        })?;
        let lock_path = home.join(LOCK_FILENAME);
        let pid_path = home.join(PID_FILENAME);

        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|source| DaemonError::Io {
                path: lock_path.clone(),
                source,
            })?;
        let mut lock = RwLock::new(file);
        match lock.try_write() {
            Ok(guard) => {
                // Hold the flock for the fd's lifetime: forgetting
                // the guard keeps the open-file-description locked
                // until PidLock drops and closes the fd. This avoids
                // a self-referential guard/lock pair.
                std::mem::forget(guard);
            }
            Err(source) if source.kind() == ErrorKind::WouldBlock => {
                let recorded = read_pid_record(&pid_path);
                let (pid, stale_suspected) = match &recorded {
                    Some(record) => (Some(record.pid), !record_pid_is_live(record)),
                    None => (None, false),
                };
                return Err(DaemonError::AlreadyRunning {
                    home: home.to_path_buf(),
                    pid,
                    lock_path,
                    stale_suspected,
                });
            }
            Err(source) => {
                return Err(DaemonError::Io {
                    path: lock_path,
                    source,
                });
            }
        }

        let record = current_pid_record(home);
        Ok(Self {
            home: home.to_path_buf(),
            lock_path,
            pid_path,
            record,
            _lock_file: lock,
        })
    }

    /// Publish this process's PID record to `gateway.pid`.
    /// First-wins: when the file already names a different LIVE
    /// process whose argv exactly proves a serving daemon, publish
    /// refuses with [`DaemonError::AlreadyRunning`] instead of
    /// overwriting the winner's record (concurrent starts: the
    /// loser's daemon loses the flock first, and even a raced
    /// publish can never steal the record). The common path
    /// creates the file with `O_EXCL`; a stale (dead/unverified)
    /// record is replaced via the atomic temp-file rename. The
    /// daemon start path calls this only after both listeners
    /// have bound, so the record is always a post-bind readiness
    /// signal.
    pub fn publish_record(&self) -> DaemonResult<()> {
        if let Some(existing) = read_pid_record(&self.pid_path)
            && live_record_wins(&existing, self.record.pid)
        {
            return Err(DaemonError::AlreadyRunning {
                home: self.home.clone(),
                pid: Some(existing.pid),
                lock_path: self.lock_path.clone(),
                stale_suspected: false,
            });
        }
        let json = serde_json::to_string(&self.record).expect("PidRecord always serializes");
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&self.pid_path)
        {
            Ok(mut file) => {
                use std::io::Write as _;
                file.write_all(json.as_bytes())
                    .map_err(|source| DaemonError::Io {
                        path: self.pid_path.clone(),
                        source,
                    })
            }
            Err(source) if source.kind() == ErrorKind::AlreadyExists => {
                // Lost the create race: re-read once. A live
                // verified winner keeps the record; anything else
                // (the winner died in between, a stale record) is
                // replaced atomically.
                match read_pid_record(&self.pid_path) {
                    Some(existing) if live_record_wins(&existing, self.record.pid) => {
                        Err(DaemonError::AlreadyRunning {
                            home: self.home.clone(),
                            pid: Some(existing.pid),
                            lock_path: self.lock_path.clone(),
                            stale_suspected: false,
                        })
                    }
                    _ => write_pid_record_atomic(&self.pid_path, &self.record),
                }
            }
            Err(source) => Err(DaemonError::Io {
                path: self.pid_path.clone(),
                source,
            }),
        }
    }

    /// Profile home this lock belongs to.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// Path of the held lock file.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Path of the PID record file.
    pub fn pid_path(&self) -> &Path {
        &self.pid_path
    }

    /// Record written to `gateway.pid` for this process.
    pub fn record(&self) -> &PidRecord {
        &self.record
    }
}

impl Drop for PidLock {
    fn drop(&mut self) {
        // Remove the PID file only when it still names this process
        // (a newer instance may have overwritten it). The lock file
        // inode is deliberately kept (Python parity).
        if let Some(record) = read_pid_record(&self.pid_path)
            && record.pid == self.record.pid
        {
            let _ = std::fs::remove_file(&self.pid_path);
        }
    }
}

/// Write the PID record via a same-directory temp file + rename so
/// readers never observe a half-written record.
fn write_pid_record_atomic(pid_path: &Path, record: &PidRecord) -> DaemonResult<()> {
    let json = serde_json::to_string(record).expect("PidRecord always serializes");
    let tmp_path = pid_path.with_extension(format!("tmp.{}", record.pid));
    std::fs::write(&tmp_path, json.as_bytes()).map_err(|source| DaemonError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    std::fs::rename(&tmp_path, pid_path).map_err(|source| DaemonError::Io {
        path: pid_path.to_path_buf(),
        source,
    })
}

/// Probe whether some process currently holds the lock for `home`
/// WITHOUT taking it: opens the lock file and tries a non-blocking
/// exclusive flock; a won probe is immediately released. Returns
/// `false` when the lock file does not exist yet. This is the
/// read-only counterpart used by status surfaces.
pub fn is_lock_active(home: &Path) -> bool {
    let lock_path = home.join(LOCK_FILENAME);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[cfg(windows)]
    #[test]
    fn windows_process_probe_reads_current_image_and_creation_time() {
        let pid = std::process::id();
        assert!(pid_is_live(pid), "own process is live");
        assert!(!pid_is_live(0), "PID 0 is never a live gateway");
        let image = proc_exe(pid).expect("own image path");
        let current = std::env::current_exe()
            .expect("current exe")
            .canonicalize()
            .expect("canonical current exe");
        assert_eq!(image, current);
        let created = process_start_time(pid).expect("own creation time");
        assert!(created > 0);
        let record = PidRecord {
            pid,
            kind: GATEWAY_KIND.to_owned(),
            start_time: Some(created),
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        assert!(record_pid_is_live(&record));
        let wrong = PidRecord {
            start_time: Some(created + 1),
            ..record
        };
        assert!(
            !record_pid_is_live(&wrong),
            "a wrong start time is PID reuse"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_signal_does_not_claim_delivery() {
        let pid = std::process::id();
        let identity = ProcIdentity {
            pid,
            exe: proc_exe(pid).expect("own image path"),
            argv1: "gateway".to_owned(),
            argv: vec!["hermes-agent".to_owned(), "gateway".to_owned()],
            start_time: process_start_time(pid),
        };
        assert_eq!(signal_verified(&identity, 0), None);
    }

    #[test]
    fn acquire_writes_pid_record_and_holds_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = PidLock::acquire(dir.path()).expect("first acquire");
        assert!(lock.lock_path().exists());
        let record = read_pid_record(lock.pid_path()).expect("pid record readable");
        assert_eq!(record.pid, std::process::id());
        assert_eq!(record.kind, GATEWAY_KIND);
        assert!(is_lock_active(dir.path()));
    }

    #[test]
    fn acquire_locked_defers_pid_record_until_publish() {
        // The daemon start path holds the flock BEFORE binding
        // but must not publish gateway.pid until both listeners
        // are bound: status must never name a non-serving process.
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = PidLock::acquire_locked(dir.path()).expect("locked acquire");
        assert!(lock.lock_path().exists());
        assert!(
            !lock.pid_path().exists(),
            "no pid record before publish_record"
        );
        assert!(is_lock_active(dir.path()), "flock is held pre-publish");
        lock.publish_record().expect("publish");
        let record = read_pid_record(lock.pid_path()).expect("pid record readable");
        assert_eq!(record.pid, std::process::id());
    }

    #[test]
    fn second_instance_fails_fast_with_clear_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PidLock::acquire(dir.path()).expect("first acquire");
        let err = PidLock::acquire(dir.path()).expect_err("second must refuse");
        match err {
            DaemonError::AlreadyRunning {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(std::process::id()));
                assert!(!stale_suspected, "holder is this live process");
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
    }

    #[test]
    fn release_allows_reacquire_and_removes_pid_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        {
            let _lock = PidLock::acquire(dir.path()).expect("first acquire");
            assert!(pid_path.exists());
        }
        assert!(!pid_path.exists(), "clean release removes pid file");
        // flock() locks live on the open file description: a child
        // process forked by a parallel test transiently inherits this
        // lock fd, so the probe can legitimately see the lock held for
        // a few milliseconds after our fd closes (until the child
        // execs/exits and its inherited dup drops). Poll briefly
        // instead of asserting instant release.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while is_lock_active(dir.path()) {
            assert!(
                std::time::Instant::now() < deadline,
                "flock still held 2s after release"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _second = PidLock::acquire(dir.path()).expect("reacquire after release");
    }

    #[test]
    fn stale_pid_next_to_free_lock_is_reclaimed() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Spawn a short-lived child, reap it, and record its (now
        // dead) pid as if a crashed daemon left it behind.
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        assert!(!pid_is_live(dead_pid), "reaped child must read dead");

        let stale = PidRecord {
            pid: dead_pid,
            kind: GATEWAY_KIND.to_owned(),
            start_time: None,
            hermes_home: dir.path().to_string_lossy().into_owned(),
            argv: Vec::new(),
        };
        write_pid_record_atomic(&dir.path().join(PID_FILENAME), &stale).expect("seed stale");

        let lock = PidLock::acquire(dir.path()).expect("stale lock reclaimed");
        let record = read_pid_record(lock.pid_path()).expect("record rewritten");
        assert_eq!(record.pid, std::process::id());
    }

    #[test]
    fn contended_lock_with_dead_recorded_pid_flags_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PidLock::acquire(dir.path()).expect("first acquire");
        // Simulate a wedged state: flock held, pid file names a dead pid.
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        let bogus = PidRecord {
            pid: dead_pid,
            kind: GATEWAY_KIND.to_owned(),
            start_time: None,
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        write_pid_record_atomic(&dir.path().join(PID_FILENAME), &bogus).expect("rewrite");

        let err = PidLock::acquire(dir.path()).expect_err("still refused: flock held");
        match err {
            DaemonError::AlreadyRunning {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(dead_pid));
                assert!(stale_suspected);
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
    }

    #[test]
    fn malformed_pid_file_never_panics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        // Binary garbage, truncated JSON, bare junk: all read as None.
        let mut f = std::fs::File::create(&pid_path).expect("create");
        f.write_all(&[0xff, 0xfe, 0x00, 0x7b])
            .expect("write garbage");
        assert!(read_pid_record(&pid_path).is_none());
        std::fs::write(&pid_path, "{not json").expect("write junk");
        assert!(read_pid_record(&pid_path).is_none());
        // And acquisition still works (flock is authoritative).
        let lock = PidLock::acquire(dir.path()).expect("acquire over garbage pid");
        assert_eq!(
            read_pid_record(lock.pid_path()).expect("rewritten").pid,
            std::process::id()
        );
    }

    #[test]
    fn legacy_bare_pid_file_is_accepted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        std::fs::write(&pid_path, "4242\n").expect("write bare pid");
        let record = read_pid_record(&pid_path).expect("bare pid parses");
        assert_eq!(record.pid, 4242);
    }

    #[test]
    fn pid_zero_is_never_live() {
        assert!(!pid_is_live(0));
    }

    #[test]
    fn proc_state_dead_only_for_zombie_or_dead() {
        assert!(proc_state_is_dead("123 (hermes) Z 1 2 3"));
        assert!(proc_state_is_dead("123 (hermes) X 1 2 3"));
        assert!(!proc_state_is_dead("123 (hermes) S 1 2 3"));
        assert!(!proc_state_is_dead("123 (hermes) R 1 2 3"));
        // comm may contain parens/spaces; state follows the last ')'.
        assert!(proc_state_is_dead("123 (weird (name)) Z 1 2 3"));
        assert!(!proc_state_is_dead("no parens here"));
    }

    fn argv_of(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|p| (*p).to_owned()).collect()
    }

    #[test]
    fn service_argv_predicate_is_position_exact() {
        let svc = &SERVICE_ARGV1;
        assert!(argv_is_service(
            &argv_of(&["/x/hermes-agent", "gateway"]),
            svc
        ));
        assert!(argv_is_service(
            &argv_of(&["hermes-agent", "dashboard"]),
            svc
        ));
        assert!(argv_is_service(
            &argv_of(&["/x/hermes-agent", "serve", "--x"]),
            svc
        ));
        // The word elsewhere in argv proves nothing (prompt text,
        // later args): argv[1] must be the service itself.
        assert!(!argv_is_service(
            &argv_of(&["/x/hermes-agent", "chat", "gateway"]),
            svc
        ));
        assert!(!argv_is_service(
            &argv_of(&["/x/hermes-agent", "gateway-notes"]),
            svc
        ));
        assert!(!argv_is_service(
            &argv_of(&["/x/not-hermes", "gateway"]),
            svc
        ));
        assert!(!argv_is_service(&argv_of(&["/x/hermes-agent"]), svc));
        assert!(!argv_is_service(
            &argv_of(&["/x/hermes-agent", "tui-gateway"]),
            svc
        ));
        assert!(argv_is_service(
            &argv_of(&["/x/hermes-agent", "tui-gateway"]),
            &["tui-gateway"]
        ));
    }

    #[test]
    fn argv_service_accepts_native_aliases() {
        let svc = &SERVICE_ARGV1;
        // Native installs name the executable `hermes`; Windows
        // installs carry `.exe`, in whatever case the shell used.
        for name in [
            "/tmp/hermes",
            "hermes",
            "hermes-agent",
            "/opt/bin/hermes-agent",
            "hermes-agent.exe",
            "hermes.exe",
            "HERMES.EXE",
            "Hermes-Agent.Exe",
        ] {
            assert!(
                argv_is_service(&argv_of(&[name, "gateway"]), svc),
                "{name} gateway must identify the service"
            );
        }
        // The verb must sit in slot 1: a later mention (chat
        // prompt, flag value) never identifies a service.
        assert!(!argv_is_service(
            &argv_of(&["/tmp/hermes", "chat", "gateway"]),
            svc
        ));
        assert!(!argv_is_service(
            &argv_of(&["hermes-agent.exe", "--profile", "gateway"]),
            svc
        ));
        // Exact basename only: prefixes, suffixes and lookalikes
        // never pass the name-based path.
        for name in [
            "hermeschat",
            "myhermes",
            "/tmp/hermeschat",
            "hermes-agent-old",
            "hermes.exe.bak",
            "hermes.com",
            "hermes-agent.exe2",
            "",
        ] {
            assert!(
                !argv_is_service(&argv_of(&[name, "gateway"]), svc),
                "{name:?} gateway must not identify the service"
            );
        }
    }

    /// The canonical path of the running test binary: the
    /// "current executable" a renamed daemon would share.
    fn canonical_test_exe() -> PathBuf {
        std::env::current_exe()
            .expect("test binary path")
            .canonicalize()
            .expect("test binary canonicalizes")
    }

    fn identity_with(exe: PathBuf, argv: &[&str]) -> ProcIdentity {
        let argv = argv_of(argv);
        ProcIdentity {
            pid: 424_242,
            exe,
            argv1: argv.get(1).cloned().unwrap_or_default(),
            argv,
            start_time: Some(1),
        }
    }

    #[test]
    fn service_identity_accepts_only_own_renamed_executable() {
        let svc = &SERVICE_ARGV1;
        // A basename the name-based path does not know: only the
        // kernel's executable path can prove it is ours.
        let argv = ["/srv/bin/hermes-gw-renamed", "gateway"];
        let own = identity_with(canonical_test_exe(), &argv);
        assert!(
            own.is_service(svc),
            "renamed copy of the current executable serving `gateway`"
        );

        // Identical argv, but the kernel says a different binary:
        // argv[0] alone is never proof.
        let dir = tempfile::tempdir().expect("tempdir");
        let stranger_path = dir.path().join("hermes-gw-renamed");
        std::fs::write(&stranger_path, b"not hermes").expect("write stranger");
        let stranger = identity_with(
            stranger_path.canonicalize().expect("stranger canonical"),
            &argv,
        );
        assert!(
            !stranger.is_service(svc),
            "unrelated executable with the same argv must be refused"
        );

        // Own executable still needs the verb in slot 1.
        let chatty = identity_with(
            canonical_test_exe(),
            &["/srv/bin/hermes-gw-renamed", "chat", "gateway"],
        );
        assert!(!chatty.is_service(svc));
        let wrong_verb = identity_with(canonical_test_exe(), &argv);
        assert!(!wrong_verb.is_service(&["dashboard"]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_identity_captures_tuple_and_detects_exit() {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        // A just-spawned child sits between fork and exec briefly:
        // its cmdline/exe can read empty or still-parent momentarily
        // (widens under load). Poll until the exec'd sleeper's
        // identity is observable instead of capturing blind.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let identity = loop {
            if let Some(identity) = ProcIdentity::capture(pid)
                && identity.argv1 == "30"
            {
                break identity;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "sleeper identity never appeared"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert_eq!(identity.pid, pid);
        assert_eq!(identity.argv1, "30");
        assert!(identity.start_time.is_some());
        assert!(identity.still_matches(), "tuple matches while alive");
        child.kill().expect("kill sleeper");
        let _ = child.wait();
        assert!(
            !identity.still_matches(),
            "dead pid must not match the captured tuple"
        );
    }

    #[test]
    fn live_record_winner_decision_is_exact() {
        let winner = PidRecord {
            pid: 424242,
            kind: GATEWAY_KIND.to_owned(),
            start_time: Some(123),
            hermes_home: "/h".to_owned(),
            argv: argv_of(&["/x/hermes-agent", "gateway"]),
        };
        let svc = argv_of(&["/x/hermes-agent", "gateway"]);
        // Different live pid + exact service argv: winner blocks.
        assert!(live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&svc),
            None,
            None
        ));
        // Prompt-shaped argv (service word at argv[2]) never blocks.
        let chatty = argv_of(&["/x/hermes-agent", "chat", "gateway"]);
        assert!(!live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&chatty),
            None,
            None
        ));
        // Dead record never blocks; own pid never blocks.
        assert!(!live_record_wins_with(
            &winner,
            1111,
            false,
            Some(&svc),
            None,
            None
        ));
        assert!(!live_record_wins_with(
            &winner,
            424242,
            true,
            Some(&svc),
            None,
            None
        ));
        // Unreadable argv: only a starttime-fingerprinted record
        // counts as a winner (legacy bare records do not).
        assert!(live_record_wins_with(&winner, 1111, true, None, None, None));
        let legacy = PidRecord {
            pid: 424242,
            kind: GATEWAY_KIND.to_owned(),
            start_time: None,
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        assert!(!live_record_wins_with(
            &legacy, 1111, true, None, None, None
        ));
    }

    #[test]
    fn live_record_winner_accepts_only_own_renamed_executable() {
        let winner = PidRecord {
            pid: 424242,
            kind: GATEWAY_KIND.to_owned(),
            start_time: Some(123),
            hermes_home: "/h".to_owned(),
            argv: argv_of(&["/srv/hermes-gw-renamed", "gateway"]),
        };
        let renamed = argv_of(&["/srv/hermes-gw-renamed", "gateway"]);
        let own = Path::new("/srv/hermes-gw-renamed");
        let other = Path::new("/srv/other-binary");
        // Native alias needs no executable evidence.
        assert!(live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&argv_of(&["/usr/local/bin/hermes", "gateway"])),
            None,
            None
        ));
        // Renamed: the live process's kernel exe must equal ours.
        assert!(live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&renamed),
            Some(own),
            Some(own)
        ));
        assert!(!live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&renamed),
            Some(other),
            Some(own)
        ));
        // Either side unknown (our exe failed to canonicalise, or
        // the live exe is unreadable) refuses the renamed alias.
        assert!(!live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&renamed),
            Some(own),
            None
        ));
        assert!(!live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&renamed),
            None,
            Some(own)
        ));
        // Own executable, verb not in slot 1: never a winner.
        assert!(!live_record_wins_with(
            &winner,
            1111,
            true,
            Some(&argv_of(&["/srv/hermes-gw-renamed", "chat", "gateway"])),
            Some(own),
            Some(own)
        ));
    }

    #[test]
    fn renamed_alias_refused_when_current_exe_unknown() {
        let argv = argv_of(&["/srv/hermes-gw-renamed", "gateway"]);
        let exe = canonical_test_exe();
        assert!(renamed_service_proven(
            &argv,
            &SERVICE_ARGV1,
            Some(&exe),
            Some(&exe)
        ));
        assert!(!renamed_service_proven(
            &argv,
            &SERVICE_ARGV1,
            Some(&exe),
            None
        ));
        assert!(!renamed_service_proven(&argv, &SERVICE_ARGV1, None, None));
        // The process's own executable resolves and canonicalises
        // to the same path the identity comparison uses.
        assert_eq!(canonical_current_exe(), Some(exe));
    }

    #[test]
    fn deleted_marker_is_stripped_only_as_suffix() {
        assert_eq!(
            without_deleted_marker(Path::new("/opt/hermes (deleted)")),
            PathBuf::from("/opt/hermes")
        );
        assert_eq!(
            without_deleted_marker(Path::new("/opt/hermes")),
            PathBuf::from("/opt/hermes")
        );
        assert_eq!(
            without_deleted_marker(Path::new("/opt (deleted)/hermes")),
            PathBuf::from("/opt (deleted)/hermes")
        );
    }

    #[test]
    fn publish_overwrites_dead_or_own_record_via_ocxl_path() {
        // O_EXCL happy path + stale replacement: a dead pid's
        // record is replaced, and a second publish by the same
        // owner (it cannot win the flock twice in-process, so
        // republish on the same lock) still succeeds.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        write_pid_record_atomic(
            &dir.path().join(PID_FILENAME),
            &PidRecord {
                pid: dead_pid,
                kind: GATEWAY_KIND.to_owned(),
                start_time: None,
                hermes_home: dir.path().to_string_lossy().into_owned(),
                argv: argv_of(&["/x/hermes-agent", "gateway"]),
            },
        )
        .expect("seed dead record");
        let lock = PidLock::acquire(dir.path()).expect("stale record replaced");
        assert_eq!(
            read_pid_record(lock.pid_path()).expect("record").pid,
            std::process::id()
        );
        lock.publish_record().expect("own republish allowed");
    }

    /// Polls until `pid`'s capture shows `argv1` (a just-spawned
    /// child transits fork→exec with parent-shaped readings).
    #[cfg(target_os = "linux")]
    fn wait_sleeper_identity(pid: u32, argv1: &str) -> ProcIdentity {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(identity) = ProcIdentity::capture(pid)
                && identity.argv1 == argv1
            {
                return identity;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "sleeper identity never appeared"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn settled_capture_agrees_and_signal_verified_terminates_sleeper() {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        let _ = wait_sleeper_identity(pid, "30");
        let settled = ProcIdentity::capture_settled(pid).expect("stable sleeper tuple settles");
        assert_eq!(settled.argv1, "30");
        let delivery = signal_verified(&settled, libc::SIGTERM).expect("verified signal delivered");
        assert_eq!(delivery, SignalDelivery::Pidfd, "pidfd path on Linux");
        let status = child.wait().expect("wait sleeper");
        assert!(!status.success(), "sleeper terminated by signal: {status}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn signal_verified_refuses_mismatched_identity() {
        let mut a = std::process::Command::new("sleep")
            .arg("31")
            .spawn()
            .expect("spawn sleep a");
        let mut b = std::process::Command::new("sleep")
            .arg("32")
            .spawn()
            .expect("spawn sleep b");
        let identity_a = wait_sleeper_identity(a.id(), "31");
        let _ = wait_sleeper_identity(b.id(), "32");
        // A's tuple transplanted onto B's pid must refuse: the
        // settled capture of B never equals A's tuple.
        let transplanted = ProcIdentity {
            pid: b.id(),
            ..identity_a.clone()
        };
        assert_eq!(signal_verified(&transplanted, libc::SIGTERM), None);
        assert!(pid_is_live(b.id()), "bystander b was not signalled");
        let _ = signal_verified(
            &ProcIdentity::capture_settled(b.id()).expect("b settles"),
            libc::SIGTERM,
        );
        let _ = signal_verified(&identity_a, libc::SIGTERM);
        let _ = a.wait();
        let _ = b.wait();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn settled_capture_none_for_dead_pid() {
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let pid = child.id();
        let _ = child.wait();
        assert!(ProcIdentity::capture_settled(pid).is_none());
    }

    #[test]
    fn listener_accepts_probes_live_and_closed_ports() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind probe listener");
        let addr = listener.local_addr().expect("probe addr");
        assert!(listener_accepts(addr), "listening socket accepts");
        // A just-released ephemeral port refuses (nothing bound).
        let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let dead_addr = probe.local_addr().expect("dead addr");
        drop(probe);
        assert!(!listener_accepts(dead_addr), "closed port refuses");
    }

    #[test]
    fn current_process_reads_live_with_start_time() {
        let pid = std::process::id();
        assert!(pid_is_live(pid));
        // On Linux the fingerprint exists and the record checks live.
        let record = current_pid_record(Path::new("/tmp"));
        assert!(record_pid_is_live(&record));
        #[cfg(target_os = "linux")]
        assert!(record.start_time.is_some());
    }
}
