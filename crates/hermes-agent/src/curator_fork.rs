//! Curator consolidation fork: the `auxiliary.curator` judge
//! builder plus the restricted agent turn that stages umbrella
//! drafts on disk (extracted from the CLI binary so the daemon
//! driver and the CLI `/curator run` stage share one runner).
//!
//! Bounds divergence from upstream Python is deliberate and kept:
//! upstream forks with `max_iterations=9999`
//! (`agent/curator.py::_run_llm_review`) and the auxiliary
//! plumbing's larger default timeout; this build keeps the Rust
//! bounds — [`CURATOR_FORK_MAX_ITERATIONS`] (25) iterations and
//! the [`DEFAULT_CURATOR_TIMEOUT_SECS`] (300 s)
//! `auxiliary.curator.timeout` default — rather than widening to
//! the Python values. The pre-run snapshot stays fail-closed in
//! the callers' compositions (the CLI and daemon abort before any
//! transition when it fails); this module itself never writes
//! outside its staging dir.
//!
//! Persistence: [`Agent::run_conversation`](crate::Agent::run_conversation)
//! always `ensure_session`s and appends the user row before the
//! first model call, so a fork over the profile store would seed
//! `curator-fork-<run-id>` session rows. Production callers pass
//! [`ephemeral_session_port`] instead: the transcript lives only
//! in memory for the turn, no database is opened, and no user
//! session row is written. (Verified against `agent.rs`
//! persist-before-execute: the ephemeral port answers
//! ensure/append/load from memory, which is all the loop needs.)

use std::collections::HashMap;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionPort,
    SessionRecord, ToolRegistry,
};
use hermes_llm::Transport;

use crate::agent::{Agent, AgentConfig};
use crate::turn_factory::{
    ProfileSecrets, VALID_REASONING_EFFORTS, judge_wire_for, make_judge_transport,
    resolve_judge_base, resolve_judge_key,
};

/// Iteration cap for one consolidation-fork turn (staging a
/// handful of umbrellas needs a few read/write rounds; the cap
/// bounds a fork that loops on tool errors). Rust bound kept —
/// upstream Python allows 9999.
pub const CURATOR_FORK_MAX_ITERATIONS: usize = 25;

/// Default `auxiliary.curator.timeout` in seconds (consolidation
/// replies carry full umbrella bodies, so the budget is generous;
/// overridable per profile via [`config_aux_timeout_at`]). Rust
/// bound kept — the Python auxiliary default is larger.
pub const DEFAULT_CURATOR_TIMEOUT_SECS: f64 = 300.0;

/// In-memory [`SessionPort`] for fork turns: sessions and
/// messages live in a mutex map for the turn's duration and are
/// dropped with the port. Opens no database and writes no
/// durable session row.
#[derive(Debug, Default)]
pub struct EphemeralSessionPort {
    sessions: Mutex<HashMap<String, SessionRecord>>,
    messages: Mutex<HashMap<String, Vec<MessageRecord>>>,
}

impl EphemeralSessionPort {
    /// An empty ephemeral port.
    pub fn new() -> Self {
        Self::default()
    }
}

/// A fresh ephemeral session port for one fork turn.
pub fn ephemeral_session_port() -> Arc<dyn SessionPort> {
    Arc::new(EphemeralSessionPort::new())
}

#[async_trait::async_trait]
impl SessionPort for EphemeralSessionPort {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> hermes_contracts::ContractsResult<SessionRecord> {
        let key = request.session_id.to_string();
        let mut sessions = self.sessions.lock().expect("ephemeral sessions lock");
        if let Some(existing) = sessions.get(&key) {
            return Ok(SessionRecord {
                created: false,
                ..existing.clone()
            });
        }
        let record = SessionRecord {
            session_id: request.session_id.clone(),
            source: request.source.clone(),
            parent_session_id: request.parent_session_id.clone(),
            created: true,
        };
        sessions.insert(key.clone(), record.clone());
        self.messages
            .lock()
            .expect("ephemeral messages lock")
            .entry(key)
            .or_default();
        Ok(record)
    }

    async fn append_messages(
        &self,
        request: AppendMessagesRequest,
    ) -> hermes_contracts::ContractsResult<usize> {
        let count = request.messages.len();
        self.messages
            .lock()
            .expect("ephemeral messages lock")
            .entry(request.session_id.to_string())
            .or_default()
            .extend(request.messages);
        Ok(count)
    }

    async fn load_messages(
        &self,
        session_id: &SessionId,
    ) -> hermes_contracts::ContractsResult<Vec<MessageRecord>> {
        Ok(self
            .messages
            .lock()
            .expect("ephemeral messages lock")
            .get(session_id.as_str())
            .cloned()
            .unwrap_or_default())
    }
}

/// `auxiliary.<task>.timeout` when a positive finite number;
/// `None` keeps the caller's named default (upstream
/// `_goal_judge_setting` falls back on non-positive/garbage).
pub fn config_aux_timeout_at(home: &Path, task: &str) -> Option<f64> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let timeout = value
        .get("auxiliary")?
        .get(task)?
        .get("timeout")?
        .as_f64()?;
    (timeout.is_finite() && timeout > 0.0).then_some(timeout)
}

/// `auxiliary.curator` resolution for the consolidation judge
/// (upstream `agent/curator.py::_resolve_review_runtime`:
/// `auxiliary.curator` first, legacy `curator.auxiliary` second,
/// then the main chat model/provider at factory time).
#[derive(Debug, Clone, Default)]
pub struct AuxCuratorConfig {
    pub provider: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub reasoning_effort: String,
}

/// Read the `auxiliary.curator` block (legacy `curator.auxiliary`
/// fallback) at `home`: trimmed strings, empty when unset.
pub fn config_aux_curator_at(home: &Path) -> AuxCuratorConfig {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    let field = |path: &[&str], key: &str| {
        let mut cur = value.as_ref();
        for seg in path {
            cur = cur.and_then(|v| v.get(*seg));
        }
        cur.and_then(|v| v.get(key))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    let primary = |key: &str| field(&["auxiliary", "curator"], key);
    let legacy = |key: &str| field(&["curator", "auxiliary"], key);
    let pick = |key: &str| {
        let v = primary(key);
        if v.is_empty() { legacy(key) } else { v }
    };
    AuxCuratorConfig {
        provider: pick("provider"),
        model: pick("model"),
        base_url: primary("base_url"),
        api_key: primary("api_key"),
        reasoning_effort: primary("reasoning_effort"),
    }
}

/// Curator consolidation wire: the `auxiliary.curator` transport
/// plus its resolved model/effort/timeout. The consolidation fork
/// turn runs the agent loop over this wire (see
/// [`run_curator_fork_turn`]); transport errors/timeouts
/// surface as `Err` strings the stage records as a prune-only
/// consolidation failure.
pub struct CuratorTransport {
    transport: Arc<dyn Transport>,
    model: String,
    timeout_secs: f64,
    reasoning_effort: Option<String>,
}

impl CuratorTransport {
    /// Constructor from an already-built wire transport (tests
    /// inject a fake transport; production construction goes
    /// through [`make_curator_consolidator`]).
    pub fn new(transport: Arc<dyn Transport>, model: String, timeout_secs: f64) -> Self {
        Self {
            transport,
            model,
            timeout_secs,
            reasoning_effort: None,
        }
    }

    /// Resolved judge model name.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Configured reasoning effort, when the aux block set one.
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Inner wire transport (consolidation-fork turns run the
    /// agent loop over it directly).
    pub fn transport_arc(&self) -> Arc<dyn Transport> {
        self.transport.clone()
    }

    /// Overall budget for one consolidation-fork turn (the
    /// configured `auxiliary.curator` timeout).
    pub fn timeout_duration(&self) -> Duration {
        Duration::from_secs_f64(self.timeout_secs.max(0.0))
    }
}

/// Return the variable name in a whole-value environment reference.
pub fn aux_api_key_env_var(raw: &str) -> Option<String> {
    aux_api_key_reference(raw)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
}

fn aux_api_key_reference(raw: &str) -> Option<&str> {
    let value = raw.trim();
    if let Some(name) = value.strip_prefix("env:") {
        return Some(name.trim());
    }
    let name = value.strip_prefix("${")?.strip_suffix('}')?;
    Some(name.strip_prefix("env:").unwrap_or(name).trim())
}

/// Resolve a whole-value reference against the profile snapshot.
/// An error names the missing variable, with a marker for an empty reference.
pub(crate) fn expand_aux_api_key(raw: &str, secrets: &ProfileSecrets) -> Result<String, String> {
    match aux_api_key_reference(raw) {
        Some("") => Err("<empty>".to_owned()),
        Some(name) => secrets
            .get(name)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| name.to_owned()),
        None => Ok(raw.trim().to_owned()),
    }
}

/// Report the unresolved environment reference in the curator configuration.
pub fn unresolved_aux_api_key_env_ref(home: &Path, secrets: &ProfileSecrets) -> Option<String> {
    let cfg = config_aux_curator_at(home);
    aux_api_key_reference(&cfg.api_key)?;
    expand_aux_api_key(&cfg.api_key, secrets).err()
}

/// Build the consolidation judge from `auxiliary.curator`
/// (legacy `curator.auxiliary` fallback), mirroring the goal
/// judge resolution (same provider routing, key, and base rules
/// via the shared judge helpers). Returns `None` — never a fake
/// transport — for an unknown provider (one-time warning naming
/// it) or when no API key resolves.
pub fn make_curator_consolidator(
    profile_home: &Path,
    chat_model: &str,
    secrets: &ProfileSecrets,
) -> Option<Arc<CuratorTransport>> {
    let cfg = config_aux_curator_at(profile_home);
    let model = if cfg.model.is_empty() {
        chat_model.to_owned()
    } else {
        cfg.model.clone()
    };
    let Some(wire) = judge_wire_for(&cfg.provider, &model) else {
        let provider = cfg.provider.trim();
        eprintln!(
            "warning: auxiliary.curator provider '{provider}' is not available in \
             this build (supported: openai, anthropic, openai-codex, auto); \
             curator consolidation is unavailable."
        );
        return None;
    };
    let key = if cfg.api_key.trim().is_empty() {
        resolve_judge_key(wire, "", profile_home, secrets)?
    } else {
        match expand_aux_api_key(&cfg.api_key, secrets) {
            Ok(key) => key,
            Err(var) => {
                eprintln!(
                    "warning: auxiliary.curator api_key references env:{var}, which is not set                      for this profile; curator consolidation is unavailable."
                );
                return None;
            }
        }
    };
    let base_url = resolve_judge_base(wire, &cfg.base_url, profile_home, secrets);
    let effort_word = cfg.reasoning_effort.trim().to_lowercase();
    let reasoning_effort = VALID_REASONING_EFFORTS
        .contains(&effort_word.as_str())
        .then(|| effort_word.clone());
    let transport = make_judge_transport(wire, base_url, key, &model, profile_home);
    Some(Arc::new(CuratorTransport {
        transport,
        model,
        timeout_secs: config_aux_timeout_at(profile_home, "curator")
            .unwrap_or(DEFAULT_CURATOR_TIMEOUT_SECS),
        reasoning_effort,
    }))
}

/// Build the fork's restricted registry: `read_file` confined to
/// the skills roots + staging dir, `write_file`/`patch` confined
/// to the staging dir only, and no terminal (or any other tool)
/// registered at all. Confinement is by construction and rooted:
/// roots are canonicalized once here and pinned, and the handlers
/// perform their own IO against the pinned roots (component-walk
/// symlink refusal, opened-file identity verification before any
/// bytes move) instead of resolving a path and reopening it by
/// name. An escape attempt is an error result, never a write.
pub fn curator_staging_registry(
    staging_dir: &Path,
    read_roots: &[PathBuf],
) -> Result<hermes_tools::HermesToolRegistry, String> {
    let registry = hermes_tools::HermesToolRegistry::with_base_dir(staging_dir.to_path_buf());
    let staging = PinnedRoot::open(staging_dir).map_err(|e| {
        format!(
            "cannot open curator staging directory {}: {e}",
            staging_dir.display()
        )
    })?;
    let mut read_pins = pin_read_roots(read_roots).map_err(|e| e.to_string())?;
    if !read_pins
        .iter()
        .any(|root| root.declared == staging.declared)
    {
        read_pins.push(staging.clone());
    }
    let base = staging.declared.clone();
    registry
        .register_with_handler(
            hermes_tools::read_file_spec(),
            rooted_read_handler(read_pins, base.clone()),
        )
        .map_err(|e| e.to_string())?;
    let staging_only = vec![staging];
    registry
        .register_with_handler(
            hermes_tools::file_write_spec(),
            rooted_write_handler(staging_only.clone(), base.clone()),
        )
        .map_err(|e| e.to_string())?;
    registry
        .register_with_handler(
            hermes_tools::file_patch_spec(),
            rooted_patch_handler(staging_only, base),
        )
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

#[derive(Clone)]
struct PinnedRoot {
    declared: PathBuf,
    canonical: PathBuf,
    directory: Arc<File>,
}

impl PinnedRoot {
    fn open(path: &Path) -> io::Result<Self> {
        let declared = normalize_tool_path(&std::path::absolute(path)?);
        let canonical = fs::canonicalize(&declared)?;
        let directory = Arc::new(open_directory(&canonical)?);
        Ok(Self {
            declared,
            canonical,
            directory,
        })
    }
}

fn pin_read_roots(roots: &[PathBuf]) -> io::Result<Vec<PinnedRoot>> {
    let mut pinned = Vec::new();
    for path in roots {
        match PinnedRoot::open(path) {
            Ok(root) => pinned.push(root),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(io::Error::new(
                    error.kind(),
                    format!("cannot open {}: {error}", path.display()),
                ));
            }
        }
    }
    Ok(pinned)
}

fn normalize_tool_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn resolve_rooted<'a>(
    roots: &'a [PinnedRoot],
    base: &Path,
    candidate: &Path,
) -> io::Result<(&'a PinnedRoot, PathBuf)> {
    let joined = normalize_tool_path(&base.join(candidate));
    roots
        .iter()
        .filter_map(|root| {
            let relative = joined
                .strip_prefix(&root.declared)
                .or_else(|_| joined.strip_prefix(&root.canonical))
                .ok()?;
            Some((root, relative))
        })
        .min_by_key(|(_, relative)| relative.components().count())
        .map(|(root, relative)| (root, relative.to_path_buf()))
        .ok_or_else(|| refused("path resolves outside the allowed roots"))
}

fn refused(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}

fn is_link(metadata: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn checked_metadata(path: &Path) -> io::Result<Metadata> {
    let metadata = fs::symlink_metadata(path)?;
    if is_link(&metadata) {
        return Err(refused("symbolic links and reparse points are refused"));
    }
    Ok(metadata)
}

fn safe_open_options() -> OpenOptions {
    let mut opts = OpenOptions::new();
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // Linux UAPI values for O_NOFOLLOW and O_NONBLOCK. Nonblocking
        // open also protects against a regular file swapped for a FIFO.
        let no_follow = if cfg!(any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )) {
            0x8000
        } else {
            0x20000
        };
        let nonblock = if cfg!(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "mips32r6",
            target_arch = "mips64r6"
        )) {
            0x80
        } else if cfg!(any(target_arch = "sparc", target_arch = "sparc64")) {
            0x4000
        } else {
            0x800
        };
        opts.custom_flags(no_follow | nonblock);
    }
    #[cfg(target_vendor = "apple")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        const O_NOFOLLOW: i32 = 0x100;
        const O_NONBLOCK: i32 = 0x4;
        opts.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x00200000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    opts.read(true);
    opts
}

fn open_directory(path: &Path) -> io::Result<File> {
    if !checked_metadata(path)?.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    let mut opts = safe_open_options();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x02000000;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x00200000;
        opts.share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.read(true).open(path)?;
    if !file.metadata()?.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    verify_opened_file(path, &file)?;
    Ok(file)
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandleEx(
        file: *mut std::ffi::c_void,
        class: i32,
        data: *mut std::ffi::c_void,
        bytes: u32,
    ) -> i32;
}

#[cfg(windows)]
fn windows_file_id(file: &File) -> io::Result<(u64, [u8; 16])> {
    use std::os::windows::io::AsRawHandle as _;

    #[repr(C)]
    struct FileIdInfo {
        volume_serial_number: u64,
        file_id: [u8; 16],
    }

    const FILE_ID_INFO_CLASS: i32 = 18;
    let mut info = FileIdInfo {
        volume_serial_number: 0,
        file_id: [0; 16],
    };
    // The live handle is borrowed for the call and the output
    // buffer has the layout and size of Windows FILE_ID_INFO.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ID_INFO_CLASS,
            std::ptr::from_mut(&mut info).cast(),
            std::mem::size_of::<FileIdInfo>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((info.volume_serial_number, info.file_id))
}

#[cfg(windows)]
fn windows_file_link_count(file: &File) -> io::Result<u32> {
    use std::os::windows::io::AsRawHandle as _;

    #[derive(Default)]
    #[repr(C)]
    struct FileStandardInfo {
        allocation_size: i64,
        end_of_file: i64,
        number_of_links: u32,
        delete_pending: u8,
        directory: u8,
    }

    const FILE_STANDARD_INFO_CLASS: i32 = 1;
    let mut info = FileStandardInfo::default();
    // SAFETY: Borrow the live handle and pass a buffer with the layout and
    // size required for FILE_STANDARD_INFO.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_STANDARD_INFO_CLASS,
            std::ptr::from_mut(&mut info).cast(),
            std::mem::size_of::<FileStandardInfo>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info.number_of_links)
}

fn verify_opened_file(path: &Path, file: &File) -> io::Result<Metadata> {
    let opened = file.metadata()?;
    if is_link(&opened) {
        return Err(refused("opened a symbolic link or reparse point"));
    }
    let current = checked_metadata(path)?;
    #[cfg(unix)]
    let same = {
        use std::os::unix::fs::MetadataExt as _;
        (opened.dev(), opened.ino()) == (current.dev(), current.ino())
    };
    #[cfg(windows)]
    let same = {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_READ_ATTRIBUTES: u32 = 0x80;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x02000000;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x00200000;
        let by_name = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        !is_link(&by_name.metadata()?) && windows_file_id(&by_name)? == windows_file_id(file)?
    };
    #[cfg(not(any(unix, windows)))]
    let same = false;

    if !same || opened.is_dir() != current.is_dir() || opened.is_file() != current.is_file() {
        return Err(refused("path changed while it was being opened"));
    }
    Ok(opened)
}

fn child_path(directory: &File, named_parent: &Path, name: &std::ffi::OsStr) -> PathBuf {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd as _;
        let _ = named_parent;
        PathBuf::from("/proc/self/fd")
            .join(directory.as_raw_fd().to_string())
            .join(name)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = directory;
        named_parent.join(name)
    }
}

#[cfg(target_vendor = "apple")]
mod darwin_at {
    use std::ffi::{CString, OsStr, c_char, c_int};
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;

    unsafe extern "C" {
        fn openat(dir: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
        fn mkdirat(dir: c_int, name: *const c_char, mode: u16) -> c_int;
    }

    const O_RDWR: c_int = 0x2;
    const O_NONBLOCK: c_int = 0x4;
    const O_NOFOLLOW: c_int = 0x100;
    const O_CREAT: c_int = 0x200;
    const O_EXCL: c_int = 0x800;
    const O_DIRECTORY: c_int = 0x0010_0000;
    const O_CLOEXEC: c_int = 0x0100_0000;

    fn name_to_c(name: &OsStr) -> io::Result<CString> {
        CString::new(name.as_bytes()).map_err(|_| io::ErrorKind::InvalidInput.into())
    }

    fn open(parent: &File, name: &OsStr, flags: c_int) -> io::Result<File> {
        let name = name_to_c(name)?;
        // The parent descriptor and child name are live. The Darwin
        // mode_t (u16) is passed as a C int in the variadic argument.
        let fd = unsafe {
            openat(
                parent.as_raw_fd(),
                name.as_ptr(),
                flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
                0o666_i32,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: openat just returned this owned descriptor.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    pub(super) fn open_dir(parent: &File, name: &OsStr) -> io::Result<File> {
        open(parent, name, O_DIRECTORY)
    }

    pub(super) fn mkdir(parent: &File, name: &OsStr) -> io::Result<()> {
        let name = name_to_c(name)?;
        // SAFETY: parent and the C string are valid for the call.
        let status = unsafe { mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o777) };
        if status != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub(super) fn open_file(
        parent: &File,
        name: &OsStr,
        write: bool,
        create_new: bool,
    ) -> io::Result<File> {
        let access = if write { O_RDWR } else { 0 };
        let creation = if create_new { O_CREAT | O_EXCL } else { 0 };
        open(parent, name, access | creation)
    }
}

fn open_rooted_file(
    root: &PinnedRoot,
    relative: &Path,
    write: bool,
    create: bool,
) -> io::Result<(File, bool)> {
    let parent = relative
        .parent()
        .ok_or_else(|| refused("expected a path to a file"))?;
    let name = relative
        .file_name()
        .ok_or_else(|| refused("expected a path to a file"))?;
    #[cfg(windows)]
    if relative
        .components()
        .any(|part| part.as_os_str().to_string_lossy().contains(':'))
    {
        return Err(refused("alternate data streams are refused"));
    }

    verify_opened_file(&root.canonical, &root.directory)?;
    // Hold each ancestor open through leaf lookup. On Linux each
    // lookup is relative to the already opened parent descriptor.
    // Windows directory handles deny concurrent rename and write sharing.
    let mut directories = Vec::new();
    let mut dir = root.directory.as_ref();
    let mut named_dir = root.canonical.clone();
    let mut created_parent = false;
    for component in parent.components() {
        let name = component.as_os_str();
        let child = child_path(dir, &named_dir, name);
        #[cfg(target_vendor = "apple")]
        let open_child = || darwin_at::open_dir(dir, name);
        #[cfg(not(target_vendor = "apple"))]
        let open_child = || open_directory(&child);
        let next = match open_child() {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound && create => {
                #[cfg(target_vendor = "apple")]
                let created = darwin_at::mkdir(dir, name);
                #[cfg(not(target_vendor = "apple"))]
                let created = fs::create_dir(&child);
                match created {
                    Ok(()) => created_parent = true,
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
                open_child()?
            }
            Err(error) => return Err(error),
        };
        #[cfg(target_vendor = "apple")]
        verify_opened_file(&child, &next)?;
        named_dir.push(name);
        directories.push(next);
        dir = directories.last().expect("directory just opened");
    }

    let path = child_path(dir, &named_dir, name);
    let create_new = match checked_metadata(&path) {
        Ok(metadata) if metadata.is_file() => false,
        Ok(_) => return Err(refused("expected a regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound && create => true,
        Err(error) => return Err(error),
    };
    #[cfg(target_vendor = "apple")]
    let file = darwin_at::open_file(dir, name, write, create_new)?;
    #[cfg(not(target_vendor = "apple"))]
    let file = safe_open_options()
        .write(write)
        .create_new(create_new)
        .open(&path)?;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        windows,
        target_vendor = "apple"
    )))]
    if !fs::canonicalize(&path)?.starts_with(&root.canonical) {
        return Err(refused("opened file resolves outside the pinned root"));
    }
    let opened = verify_opened_file(&path, &file)?;
    if !opened.is_file() {
        return Err(refused("opened target is not a regular file"));
    }
    #[cfg(unix)]
    if write {
        use std::os::unix::fs::MetadataExt as _;
        if opened.nlink() != 1 {
            return Err(refused("writing through a hard link is refused"));
        }
    }
    #[cfg(windows)]
    if write && windows_file_link_count(&file)? != 1 {
        return Err(refused("writing through a hard link is refused"));
    }
    Ok((file, created_parent))
}

fn overwrite_verified_file(file: &mut File, bytes: &[u8]) -> io::Result<()> {
    file.rewind()?;
    file.set_len(0)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    file.rewind()?;
    let mut actual = Vec::new();
    file.read_to_end(&mut actual)?;
    if actual != bytes {
        return Err(io::Error::other(
            "written file content differs from the requested content",
        ));
    }
    Ok(())
}

fn rooted_read_handler(roots: Vec<PinnedRoot>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(serde_json::json!({
                    "error": "read_file: missing required field 'path'"
                }));
            };
            let path_text = path_text.to_owned();
            let (root, relative) = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok(pair) => pair,
                Err(error) => {
                    return Ok(serde_json::json!({"error": format!("read_file: {error}")}));
                }
            };
            let mut file = match open_rooted_file(root, &relative, false, false) {
                Ok((file, _)) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    return Ok(serde_json::json!({
                        "error": format!("File not found: {path_text}"),
                        "not_found": true,
                    }));
                }
                Err(error) => {
                    return Ok(
                        serde_json::json!({"error": format!("Failed to open file: {error}")}),
                    );
                }
            };
            let mut bytes = Vec::new();
            if let Err(error) = file.read_to_end(&mut bytes) {
                return Ok(serde_json::json!({"error": format!("Failed to read file: {error}")}));
            }
            let sample = &bytes[..bytes.len().min(8192)];
            let invalid_sample = std::str::from_utf8(sample)
                .is_err_and(|error| error.error_len().is_some() || sample.len() == bytes.len());
            if sample.contains(&0) || invalid_sample {
                return Ok(serde_json::json!({
                    "error": format!("Cannot read binary file '{path_text}'"),
                    "file_size": bytes.len(),
                    "is_binary": true,
                    "not_found": false,
                }));
            }
            let text = String::from_utf8_lossy(&bytes);
            let offset = args
                .get("offset")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(1);
            let limit = args
                .get("limit")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(hermes_tools::DEFAULT_READ_LIMIT)
                .clamp(1, hermes_tools::MAX_READ_LINES) as usize;
            let body = text.strip_prefix('\u{feff}').unwrap_or(&text);
            let total_lines = body.lines().count();
            let (from, count) = if offset < 0 {
                let tail = usize::try_from(offset.unsigned_abs()).unwrap_or(usize::MAX);
                (total_lines.saturating_sub(tail), limit.min(tail))
            } else {
                let from = usize::try_from(offset.saturating_sub(1).max(0))
                    .unwrap_or(usize::MAX)
                    .min(total_lines);
                (from, limit)
            };
            let mut formatted = String::new();
            let mut used_chars = 0;
            let mut next = from;
            let mut truncated_lines = false;
            for (index, line) in body.lines().enumerate().skip(from).take(count) {
                let mut page_line = format!("{}|", index + 1);
                let mut chars = line.chars();
                page_line.extend(chars.by_ref().take(hermes_tools::MAX_LINE_LENGTH));
                let clipped = chars.next().is_some();
                if clipped {
                    page_line.push_str("... [truncated]");
                }
                let needed = page_line.chars().count() + usize::from(next > from);
                if used_chars + needed > hermes_tools::MAX_READ_CHARS {
                    break;
                }
                if next > from {
                    formatted.push('\n');
                }
                formatted.push_str(&page_line);
                used_chars += needed;
                truncated_lines |= clipped;
                next = index + 1;
            }
            let truncated = next < total_lines;
            let mut payload = serde_json::json!({
                "content": formatted,
                "total_lines": total_lines,
                "file_size": bytes.len(),
                "truncated": truncated,
                "truncated_lines": truncated_lines,
                "is_binary": false,
                "is_image": false,
                "not_found": false,
            });
            if truncated {
                payload["next_offset"] = serde_json::json!(next + 1);
            }
            Ok(payload)
        }
    })
}

fn rooted_write_handler(roots: Vec<PinnedRoot>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let err_payload = |message: String| {
                serde_json::json!({
                    "bytes_written": 0,
                    "dirs_created": false,
                    "error": message,
                })
            };
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload(
                    "write_file: missing required field 'path'".to_owned(),
                ));
            };
            let Some(content) = args.get("content").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload(
                    "write_file: missing required field 'content'".to_owned(),
                ));
            };
            let path_text = path_text.to_owned();
            let content = content.to_owned();
            let (root, relative) = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok(pair) => pair,
                Err(error) => return Ok(err_payload(format!("write_file: {error}"))),
            };
            let (mut file, dirs_created) = match open_rooted_file(root, &relative, true, true) {
                Ok(opened) => opened,
                Err(error) => {
                    return Ok(err_payload(format!(
                        "Failed to open file for writing: {error}"
                    )));
                }
            };
            // Preserve the encoding conventions of the very file being written.
            let mut existing = Vec::new();
            if let Err(error) = file.read_to_end(&mut existing) {
                return Ok(err_payload(format!(
                    "Failed to read existing file: {error}"
                )));
            }
            let has_bom = existing.starts_with(&[0xEF, 0xBB, 0xBF]);
            let crlf = existing.windows(2).any(|pair| pair == b"\r\n");
            let mut body = content;
            if crlf {
                body = body
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .replace('\n', "\r\n");
            }
            if has_bom && !body.starts_with('\u{feff}') {
                body.insert(0, '\u{feff}');
            }
            let bytes = body.as_bytes();
            if let Err(error) = overwrite_verified_file(&mut file, bytes) {
                return Ok(err_payload(format!("Failed to write file: {error}")));
            }
            let resolved = root.canonical.join(relative);
            Ok(serde_json::json!({
                "bytes_written": bytes.len(),
                "dirs_created": dirs_created,
                "verified": true,
                "resolved_path": resolved.display().to_string(),
                "files_modified": [resolved.display().to_string()],
            }))
        }
    })
}

fn rooted_patch_handler(roots: Vec<PinnedRoot>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let err_payload =
                |message: String| serde_json::json!({"success": false, "error": message});
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload("path required".to_owned()));
            };
            let (Some(old_string), Some(new_string)) = (
                args.get("old_string").and_then(serde_json::Value::as_str),
                args.get("new_string").and_then(serde_json::Value::as_str),
            ) else {
                return Ok(err_payload("old_string and new_string required".to_owned()));
            };
            if old_string.is_empty() || old_string == new_string {
                return Ok(err_payload(
                    "old_string must not be empty and must differ from new_string".to_owned(),
                ));
            }
            let replace_all = args
                .get("replace_all")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let path_text = path_text.to_owned();
            let old_string = old_string.to_owned();
            let new_string = new_string.to_owned();
            let (root, relative) = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok(pair) => pair,
                Err(error) => return Ok(err_payload(format!("patch: {error}"))),
            };
            let (mut file, _) = match open_rooted_file(root, &relative, true, false) {
                Ok(opened) => opened,
                Err(error) => {
                    return Ok(err_payload(format!(
                        "Failed to open file for patching: {error}"
                    )));
                }
            };
            let mut data = Vec::new();
            if let Err(error) = file.read_to_end(&mut data) {
                return Ok(err_payload(format!("Failed to read file: {error}")));
            }
            let has_bom = data.starts_with(&[0xEF, 0xBB, 0xBF]);
            let raw = String::from_utf8_lossy(&data).into_owned();
            let bomless = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
            let match_count = bomless.matches(&old_string).count();
            if match_count == 0 {
                return Ok(err_payload(format!(
                    "Could not find match for old_string in {path_text}"
                )));
            }
            if match_count > 1 && !replace_all {
                return Ok(err_payload(format!(
                    "old_string occurs {match_count} times in {path_text}; it must be unique unless replace_all=true"
                )));
            }
            let replaced = if replace_all {
                bomless.replace(&old_string, &new_string)
            } else {
                bomless.replacen(&old_string, &new_string, 1)
            };
            let body = if has_bom {
                format!("\u{feff}{replaced}")
            } else {
                replaced
            };
            if let Err(error) = overwrite_verified_file(&mut file, body.as_bytes()) {
                return Ok(err_payload(format!("Failed to write changes: {error}")));
            }
            let resolved = root.canonical.join(relative);
            Ok(serde_json::json!({
                "success": true,
                "files_modified": [resolved.display().to_string()],
            }))
        }
    })
}

/// Wrap a file-tool handler so its `path` argument must resolve
/// inside `allowed_roots` (relative paths join `relative_base`)
/// with no symlinked component below the matched pinned root.
/// Refusals are Python-style error payloads (`{"error": ...}`),
/// which the dispatcher envelopes as tool errors the model can
/// react to — the write/read never reaches the inner handler.
/// The fork registry itself uses the rooted handlers above,
/// which perform their own verified IO instead of delegating to
/// a handler that reopens by name; this wrapper remains for
/// callers that supply their own inner handler.
pub fn confined_tool_handler(
    label: &'static str,
    inner: hermes_tools::ToolHandler,
    allowed_roots: Vec<PathBuf>,
    relative_base: PathBuf,
) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |mut args: serde_json::Value| {
        let inner = inner.clone();
        let allowed_roots = allowed_roots.clone();
        let relative_base = relative_base.clone();
        async move {
            let Some(path_text) = args
                .get("path")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
            else {
                return Ok(serde_json::json!({
                    "error": format!("{label}: missing required field 'path'")
                }));
            };
            let checked = (|| {
                let roots = pin_read_roots(&allowed_roots)?;
                let base = std::path::absolute(relative_base)?;
                let (root, relative) = resolve_rooted(&roots, &base, Path::new(&path_text))?;
                let mut path = root.canonical.clone();
                for component in relative.components() {
                    path.push(component.as_os_str());
                    match checked_metadata(&path) {
                        Ok(_) => {}
                        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error),
                    }
                }
                Ok::<_, io::Error>(path)
            })();
            match checked {
                Ok(resolved) => {
                    args["path"] = serde_json::Value::String(resolved.display().to_string());
                    inner(args).await
                }
                Err(error) => Ok(serde_json::json!({"error": format!("{label}: {error}")})),
            }
        }
    })
}

/// Run one consolidation-fork turn: build the restricted
/// registry, construct [`Agent`] directly over the judge's wire
/// transport (`max_iterations` = [`CURATOR_FORK_MAX_ITERATIONS`],
/// complete-only, the judge's reasoning effort), and execute one
/// conversation in the dedicated `curator-fork-<run-id>` session.
/// The reply text is discarded — the staged files are the
/// deliverable, and a turn that staged nothing fails at the
/// manifest read. `session` is the caller's persistence choice
/// (production passes [`ephemeral_session_port`], so no database
/// is opened and no user transcript row is written);
/// `profile_home` is consulted only for the emergency-stop
/// check. Async by design: this crate has no tokio dependency,
/// so callers apply their own runtime + `judge.timeout_duration()`
/// bound around the turn (the CLI thread adapter and the daemon
/// blocking adapter both do exactly that).
pub async fn run_curator_fork_turn(
    judge: &CuratorTransport,
    req: &hermes_skills::ConsolidationForkRequest,
    read_roots: &[PathBuf],
    session: Arc<dyn SessionPort>,
    profile_home: &Path,
) -> Result<(), String> {
    if crate::policy::estop_is_engaged(profile_home) {
        return Err(crate::policy::estop_paused_notice(profile_home));
    }
    let run_id = req
        .staging_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let session_id = SessionId::new(format!("curator-fork-{run_id}"));
    let registry: Arc<dyn ToolRegistry> =
        Arc::new(curator_staging_registry(&req.staging_dir, read_roots)?);
    let mut agent_cfg = AgentConfig::new(judge.model.clone());
    agent_cfg.max_iterations = CURATOR_FORK_MAX_ITERATIONS;
    agent_cfg.stream = false;
    agent_cfg.reasoning_effort = judge.reasoning_effort.clone();
    agent_cfg.source = "curator-fork".to_owned();
    let agent = Agent::new(judge.transport_arc(), session, registry, agent_cfg);
    let text = format!("{}\n\n{}", req.system, req.user);
    match agent.run_conversation(&session_id, &text).await {
        Ok(result) if result.completed && !result.failed => Ok(()),
        Ok(result) => Err(format!(
            "curator fork turn failed ({})",
            result.turn_exit_reason
        )),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};

    #[tokio::test]
    async fn curator_fork_rejects_provider_error_and_truncated_text() {
        use hermes_llm::{FakeTransport, NormalizedResponse, TransportError};

        let dir = tempfile::tempdir().expect("tempdir");
        let req = hermes_skills::ConsolidationForkRequest {
            system: "Curate".to_owned(),
            user: "Review skills".to_owned(),
            staging_dir: dir.path().join("staging"),
            skills_root: dir.path().join("skills"),
        };
        std::fs::create_dir(&req.staging_dir).expect("staging directory");
        let wire = Arc::new(FakeTransport::new());
        let judge = CuratorTransport::new(wire.clone(), "test-model".to_owned(), 1.0);
        wire.push_error(TransportError::Provider(
            "HTTP 400: invalid model".to_owned(),
        ));
        let error = run_curator_fork_turn(&judge, &req, &[], ephemeral_session_port(), dir.path())
            .await
            .expect_err("provider error must refuse the staged files");
        assert!(error.contains(crate::REASON_NON_RETRYABLE), "{error}");

        let mut partial = NormalizedResponse::text("partial");
        partial.finish_reason = Some("length".to_owned());
        for _ in 0..=AgentConfig::new("test-model").max_length_continuations {
            wire.push_response(partial.clone());
        }
        let error = run_curator_fork_turn(&judge, &req, &[], ephemeral_session_port(), dir.path())
            .await
            .expect_err("truncated text must refuse the staged files");
        assert!(error.contains(crate::REASON_TRUNCATED), "{error}");

        wire.push_response(NormalizedResponse::text("done"));
        run_curator_fork_turn(&judge, &req, &[], ephemeral_session_port(), dir.path())
            .await
            .expect("completed fork can proceed to manifest validation");
    }

    fn no_secrets(home: &Path) -> ProfileSecrets {
        ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(Vec::<(&str, &str)>::new()),
            home,
            None,
        )
    }

    #[test]
    fn ephemeral_port_round_trips_without_a_database() {
        let dir = tempfile::tempdir().expect("tempdir");
        let port = ephemeral_session_port();
        let sid = SessionId::new("curator-fork-test");
        // Poll the futures on a current-thread runtime (dev-dep).
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let first = runtime.block_on(port.ensure_session(EnsureSessionRequest {
            session_id: sid.clone(),
            source: "curator-fork".into(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        }));
        let created = first.expect("ensure");
        assert!(created.created);
        let again = runtime
            .block_on(port.ensure_session(EnsureSessionRequest {
                session_id: sid.clone(),
                source: "curator-fork".into(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            }))
            .expect("ensure again");
        assert!(!again.created, "second ensure reports the existing row");
        let inserted = runtime
            .block_on(port.append_messages(AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![MessageRecord {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 1.0,
                    message_uid: None,
                }],
            }))
            .expect("append");
        assert_eq!(inserted, 1);
        let loaded = runtime.block_on(port.load_messages(&sid)).expect("load");
        assert_eq!(loaded.len(), 1);
        assert!(!dir.path().join("state.db").exists());
    }

    #[test]
    fn aux_curator_config_prefers_primary_then_legacy_and_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "curator:\n  auxiliary:\n    provider: anthropic\n    model: legacy-model\nauxiliary:\n  curator:\n    timeout: 42.5\n",
        )
        .expect("config");
        let cfg = config_aux_curator_at(home);
        assert_eq!(cfg.provider, "anthropic");
        assert_eq!(cfg.model, "legacy-model");
        assert_eq!(config_aux_timeout_at(home, "curator"), Some(42.5));
        assert_eq!(config_aux_timeout_at(home, "goal_judge"), None);
    }

    #[test]
    fn make_consolidator_none_without_key_some_with_env_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n",
        )
        .expect("config");
        assert!(
            make_curator_consolidator(home, "chat-model", &no_secrets(home)).is_none(),
            "no key anywhere resolves no judge (never a fake transport)"
        );
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "test-key")]);
        let secrets = ProfileSecrets::load(&env, home, None);
        let judge = make_curator_consolidator(home, "chat-model", &secrets)
            .expect("env key resolves a judge");
        assert_eq!(judge.model(), "fake-judge");
        assert_eq!(judge.timeout_duration(), Duration::from_secs(300));
    }

    #[test]
    fn env_ref_unresolved_yields_no_judge_literal_still_works() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: env:CURATOR_TEST_KEY_UNSET\n",
        )
        .expect("config");
        // Even with a fallback wire key present, an unresolved
        // env reference never substitutes another credential and
        // never sends the literal reference string.
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "fallback-key")]);
        let secrets = ProfileSecrets::load(&env, home, None);
        assert!(
            unresolved_aux_api_key_env_ref(home, &secrets).as_deref()
                == Some("CURATOR_TEST_KEY_UNSET")
        );
        assert!(
            make_curator_consolidator(home, "chat-model", &secrets).is_none(),
            "unresolved env: reference resolves no judge"
        );
        // A literal api_key is unaffected.
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: literal-test-key\n",
        )
        .expect("config");
        assert!(unresolved_aux_api_key_env_ref(home, &secrets).is_none());
        assert!(
            make_curator_consolidator(home, "chat-model", &secrets).is_some(),
            "literal key still resolves a judge"
        );
    }

    #[test]
    fn env_ref_resolved_key_reaches_transport_authorization() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // One-shot fake provider on loopback only: captures the
        // request head, answers a minimal chat completion.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read request head + body (Content-Length framed).
            loop {
                let n = stream.read(&mut chunk).expect("read request");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(head_end) = text.find("\r\n\r\n") {
                    let content_length: usize = text[..head_end]
                        .lines()
                        .filter_map(|line| {
                            line.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .next()
                        .unwrap_or(0);
                    if buf.len() >= head_end + 4 + content_length {
                        break;
                    }
                }
            }
            let head = String::from_utf8_lossy(&buf).into_owned();
            let _ = tx.send(head);
            let body = "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
        });
        std::fs::write(
            home.join("config.yaml"),
            format!(
                "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    base_url: http://127.0.0.1:{port}/v1\n    api_key: ${{env:CURATOR_TEST_KEY}}\n"
            ),
        )
        .expect("config");
        // Environment values are credentials even when they happen to
        // have the spelling of another reference.
        let credential = "env:REFERENCE_SHAPED_VALUE";
        let env = ProcessEnvSnapshot::from_vars([("CURATOR_TEST_KEY", credential)]);
        let secrets = ProfileSecrets::load(&env, home, None);
        let judge = make_curator_consolidator(home, "chat-model", &secrets)
            .expect("resolved env: reference builds a judge");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let result = runtime.block_on(judge.transport_arc().complete(
            &hermes_llm::NormalizedRequest::new(
                "fake-judge",
                vec![serde_json::json!({"role": "user", "content": "hi"})],
            ),
        ));
        assert!(result.is_ok(), "fake provider completion parses");
        let head = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("captured request head");
        server.join().expect("provider thread");
        // Assert by variable name only: the expected header value
        // is compared privately and never appears in the message.
        let expected_header = format!("Authorization: Bearer {credential}");
        let authorization_ok = head
            .lines()
            .any(|line| line.eq_ignore_ascii_case(&expected_header));
        let literal_ref_sent = head.contains("env:CURATOR_TEST_KEY");
        assert!(
            authorization_ok && !literal_ref_sent,
            "env:CURATOR_TEST_KEY resolved value reached Authorization; the literal reference did not"
        );
    }

    #[test]
    fn curator_judge_resolves_each_env_syntax_and_rejects_empty_refs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars([
            ("CURATOR_TEST_KEY", "private-synthetic-value"),
            ("OPENAI_API_KEY", "irrelevant-fallback"),
        ]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        for (key, expected) in [
            ("env:CURATOR_TEST_KEY", None),
            ("${env:CURATOR_TEST_KEY}", None),
            ("${CURATOR_TEST_KEY}", None),
            ("env:   ", Some("<empty>")),
            ("${}", Some("<empty>")),
            ("${env:}", Some("<empty>")),
            ("${MISSING_CURATOR_KEY}", Some("MISSING_CURATOR_KEY")),
        ] {
            std::fs::write(
                dir.path().join("config.yaml"),
                format!("auxiliary:\n  curator:\n    provider: openai\n    model: test-model\n    api_key: '{key}'\n"),
            ).expect("config");
            assert_eq!(
                unresolved_aux_api_key_env_ref(dir.path(), &secrets).as_deref(),
                expected
            );
            assert_eq!(
                make_curator_consolidator(dir.path(), "chat-model", &secrets).is_some(),
                expected.is_none()
            );
        }
    }

    async fn call_staging_tool(
        registry: &hermes_tools::HermesToolRegistry,
        name: &str,
        arguments: serde_json::Value,
    ) -> serde_json::Value {
        registry
            .dispatch(hermes_contracts::ToolCall {
                name: name.into(),
                arguments,
            })
            .await
            .expect("dispatch")
    }

    #[tokio::test]
    async fn curator_read_distinguishes_missing_binary_and_nonregular_paths() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("binary.txt"), [b'x', 0, b'y']).unwrap();
        std::fs::write(dir.path().join("text.md"), "plain text").unwrap();
        std::fs::create_dir(dir.path().join("directory")).unwrap();
        let registry = curator_staging_registry(dir.path(), &[]).unwrap();
        let read = |path: &str| {
            call_staging_tool(&registry, "read_file", serde_json::json!({"path": path}))
        };
        let payload = read("binary.txt").await;
        assert_eq!(payload["is_error"], true);
        assert_eq!(payload["is_binary"], true);
        assert_eq!(payload["not_found"], false);
        let payload = read("absent/notes.md").await;
        assert_eq!(payload["is_error"], true);
        assert_eq!(payload["not_found"], true);
        for path in ["text.md/notes.md", "directory"] {
            let payload = read(path).await;
            assert_eq!(payload["is_error"], true);
            assert_ne!(payload["not_found"], true);
        }
        let payload = read("text.md").await;
        assert_eq!(payload["content"], "1|plain text");
    }

    #[tokio::test]
    async fn curator_read_paginates_with_the_file_tool_output_budget() {
        let dir = tempfile::tempdir().expect("tempdir");
        let line = "é".repeat(hermes_tools::MAX_LINE_LENGTH + 1);
        let text = format!("{line}\n").repeat(100);
        std::fs::write(dir.path().join("draft.md"), text).unwrap();
        let registry = curator_staging_registry(dir.path(), &[]).unwrap();
        let first = call_staging_tool(
            &registry,
            "read_file",
            serde_json::json!({"path": "draft.md"}),
        )
        .await;
        let content = first["content"].as_str().expect("page");
        assert!(content.chars().count() <= hermes_tools::MAX_READ_CHARS);
        assert_eq!(first["truncated_lines"], true);
        let next = first["next_offset"].as_u64().expect("pagination offset");
        assert_eq!(next, 1 + content.lines().count() as u64);
        let last = call_staging_tool(
            &registry,
            "read_file",
            serde_json::json!({"path": "draft.md", "offset": -1}),
        )
        .await;
        assert!(last["content"].as_str().unwrap().starts_with("100|"));
        assert_eq!(last["truncated"], false);
    }

    #[test]
    fn curator_rejects_handle_for_a_different_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let a = dir.path().join("a.md");
        let b = dir.path().join("b.md");
        std::fs::write(&a, "same size").unwrap();
        std::fs::write(&b, "same size").unwrap();
        let opened = File::open(a).unwrap();
        assert_eq!(
            verify_opened_file(&b, &opened).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn curator_refuses_dangling_internal_symlink_and_hard_link_targets() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().expect("tempdir");
        let staging = dir.path().join("staging");
        std::fs::create_dir(&staging).unwrap();
        let external_file = dir.path().join("preserve.md");
        std::fs::write(&external_file, "preserve").unwrap();
        std::fs::hard_link(&external_file, staging.join("hard.md")).unwrap();
        let missing = dir.path().join("must-not-be-created.md");
        symlink(&missing, staging.join("dangling.md")).unwrap();
        std::fs::write(staging.join("draft.md"), "draft").unwrap();
        symlink("draft.md", staging.join("internal.md")).unwrap();
        let registry = curator_staging_registry(&staging, &[]).unwrap();
        for path in ["dangling.md", "internal.md", "hard.md"] {
            let result = call_staging_tool(
                &registry,
                "write_file",
                serde_json::json!({"path": path, "content": "replacement"}),
            )
            .await;
            assert_eq!(result["is_error"], true, "unexpected write through {path}");
        }
        assert!(!missing.exists());
        assert_eq!(std::fs::read_to_string(&external_file).unwrap(), "preserve");
        assert_eq!(
            std::fs::read_to_string(staging.join("draft.md")).unwrap(),
            "draft"
        );
    }

    #[cfg(windows)]
    #[test]
    fn curator_refuses_windows_hard_link_write_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let staging = dir.path().join("staging");
        fs::create_dir(&staging).expect("staging directory");
        let outside = dir.path().join("outside.md");
        fs::write(&outside, "preserve").expect("outside file");
        let relative = Path::new("hard.md");
        fs::hard_link(&outside, staging.join(relative)).expect("hard link");
        let root = PinnedRoot::open(&staging).expect("pin staging");
        open_rooted_file(&root, relative, false, false).expect("read handle");

        let error = open_rooted_file(&root, relative, true, false)
            .expect_err("refuse the in-place write handle");
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(error.to_string().contains("hard link"));
        assert_eq!(fs::read_to_string(&outside).unwrap(), "preserve");
    }

    #[cfg(unix)]
    #[test]
    fn confined_symlinked_staging_subdir_refused_for_read_write_patch() {
        use hermes_contracts::ToolRegistry as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let skills = home.join("skills");
        std::fs::create_dir_all(&skills).expect("skills");
        let staging =
            hermes_skills::CuratorStaging::create(&skills, 1_800_000_000).expect("staging");
        let outside = home.join("outside");
        std::fs::create_dir_all(&outside).expect("outside dir");
        std::fs::write(outside.join("secret.md"), "outside secret").expect("outside file");
        // Symlink planted inside staging before any op, pointing out.
        std::os::unix::fs::symlink(&outside, staging.dir().join("link")).expect("plant link");
        let registry = curator_staging_registry(staging.dir(), std::slice::from_ref(&skills))
            .expect("registry");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let call = |name: &str, arguments: serde_json::Value| {
            runtime.block_on(registry.dispatch(hermes_contracts::ToolCall {
                name: name.to_owned(),
                arguments,
            }))
        };
        let is_error = |envelope: &serde_json::Value| {
            envelope
                .get("is_error")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true)
        };
        // Write through the symlinked subdir: refused, nothing
        // lands outside.
        let write_escape = call(
            "write_file",
            serde_json::json!({
                "path": staging.dir().join("link/evil.md").to_string_lossy(),
                "content": "pwned",
            }),
        )
        .expect("dispatch write");
        assert!(
            is_error(&write_escape),
            "symlink write refused: {write_escape}"
        );
        assert!(!outside.join("evil.md").exists(), "nothing written outside");
        // Write to a symlinked final component: refused.
        std::os::unix::fs::symlink(outside.join("secret.md"), staging.dir().join("direct.md"))
            .expect("plant file link");
        let direct_write = call(
            "write_file",
            serde_json::json!({
                "path": staging.dir().join("direct.md").to_string_lossy(),
                "content": "pwned",
            }),
        )
        .expect("dispatch direct write");
        assert!(
            is_error(&direct_write),
            "symlink file write refused: {direct_write}"
        );
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.md")).expect("outside intact"),
            "outside secret"
        );
        // Read through the symlinked subdir: refused.
        let read_escape = call(
            "read_file",
            serde_json::json!({
                "path": staging.dir().join("link/secret.md").to_string_lossy(),
            }),
        )
        .expect("dispatch read");
        assert!(
            is_error(&read_escape),
            "symlink read refused: {read_escape}"
        );
        // Patch through the symlinked subdir: refused.
        let patch_escape = call(
            "patch",
            serde_json::json!({
                "path": staging.dir().join("link/secret.md").to_string_lossy(),
                "old_string": "outside",
                "new_string": "pwned",
            }),
        )
        .expect("dispatch patch");
        assert!(
            is_error(&patch_escape),
            "symlink patch refused: {patch_escape}"
        );
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.md")).expect("outside intact"),
            "outside secret"
        );
        // Legitimate staging write/read/patch still work.
        let inside = staging.dir().join("umb/SKILL.md");
        let ok = call(
            "write_file",
            serde_json::json!({"path": inside.to_string_lossy(), "content": "draft"}),
        )
        .expect("dispatch inside write");
        assert!(!is_error(&ok), "inside write ok: {ok}");
        let patched = call(
            "patch",
            serde_json::json!({
                "path": inside.to_string_lossy(),
                "old_string": "draft",
                "new_string": "patched",
            }),
        )
        .expect("dispatch inside patch");
        assert!(!is_error(&patched), "inside patch ok: {patched}");
        assert_eq!(std::fs::read_to_string(&inside).expect("staged"), "patched");
    }
}
