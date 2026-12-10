//! Tracing setup helper: per-profile file routing, env filter from a
//! string, and a redaction hook in the formatting layer.
//!
//! The redaction hook is a trait seam ([`RedactFn`]) so `hermes-security`
//! can plug its multi-pass redactor at integration time. The default is
//! [`IdentityRedactor`] (no-op). Every formatted log line passes through
//! the hook before it reaches the writer.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tracing::Subscriber;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::fmt::format::{Format, Full, Writer as FmtWriter};
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Registry};

use crate::error::{ObserveError, ObserveResult, validate_profile_segment};

/// Redaction hook applied to every formatted log line.
///
/// Implementations must be total (never panic): the formatting layer
/// calls this on the hot logging path.
pub trait RedactFn: Send + Sync {
    fn redact(&self, input: &str) -> String;
}

/// No-op redactor: the default until `hermes-security` wiring lands.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityRedactor;

impl<R> RedactFn for Arc<R>
where
    R: RedactFn + ?Sized,
{
    fn redact(&self, input: &str) -> String {
        (**self).redact(input)
    }
}

impl RedactFn for IdentityRedactor {
    fn redact(&self, input: &str) -> String {
        input.to_owned()
    }
}

/// Adapter for a plain closure.
pub struct ClosureRedactor<F> {
    f: F,
}

impl<F> ClosureRedactor<F> {
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F> RedactFn for ClosureRedactor<F>
where
    F: Fn(&str) -> String + Send + Sync,
{
    fn redact(&self, input: &str) -> String {
        (self.f)(input)
    }
}

/// Shared, type-erased redaction hook.
pub type SharedRedactor = Arc<dyn RedactFn>;

/// Build a shared redactor from any [`RedactFn`] value.
pub fn shared_redactor<R: RedactFn + 'static>(r: R) -> SharedRedactor {
    Arc::new(r)
}

/// Default shared redactor (identity).
pub fn default_redactor() -> SharedRedactor {
    Arc::new(IdentityRedactor)
}

/// Format one log record as `LEVEL target: message` and run it through
/// the redaction hook. Pure helper: tests and non-tracing callers use
/// this to exercise the exact hook the tracing layer applies.
pub fn format_log_record(
    level: &str,
    target: &str,
    message: &str,
    redactor: &dyn RedactFn,
) -> String {
    let line = format!("{level} {target}: {message}");
    redactor.redact(&line)
}

/// `FormatEvent` wrapper: formats with the standard full formatter into
/// a buffer, redacts the whole line, then writes it out.
pub struct RedactingFormat<R> {
    inner: Format<Full>,
    redactor: R,
}

impl<R> RedactingFormat<R> {
    pub fn new(redactor: R) -> Self {
        Self {
            inner: Format::default(),
            redactor,
        }
    }
}

impl Default for RedactingFormat<SharedRedactor> {
    fn default() -> Self {
        Self::new(default_redactor())
    }
}

struct StringWriter<'a>(&'a mut String);

impl std::fmt::Write for StringWriter<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.push_str(s);
        Ok(())
    }
}

impl<S, N, R> FormatEvent<S, N> for RedactingFormat<R>
where
    S: Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    R: RedactFn,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: FmtWriter<'_>,
        event: &tracing::Event<'_>,
    ) -> std::fmt::Result {
        let mut buf = String::new();
        let mut sw = StringWriter(&mut buf);
        self.inner
            .format_event(ctx, FmtWriter::new(&mut sw), event)?;
        let redacted = self.redactor.redact(&buf);
        writer.write_str(&redacted)
    }
}

/// Resolve the per-profile logs subdirectory: `<logs_dir>/<profile>/`.
///
/// The logs directory itself is injected by the caller (the profile
/// home's `logs/`), so this crate never resolves `~/.hermes` itself.
pub fn resolve_profile_log_dir(logs_dir: &Path, profile: &str) -> ObserveResult<PathBuf> {
    validate_profile_segment(profile)?;
    Ok(logs_dir.join(profile))
}

/// Shared file writer behind the profile-routing appender. Each write
/// locks briefly; the tracing layer's non-blocking needs are met by
/// keeping writes single-line appends (no rotation in Wave 2).
#[derive(Clone)]
pub struct SharedFileWriter {
    file: Arc<Mutex<std::fs::File>>,
    file_path: PathBuf,
}

impl SharedFileWriter {
    pub fn path(&self) -> &Path {
        &self.file_path
    }
}

impl io::Write for SharedFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .file
            .lock()
            .map_err(|_| io::Error::other("log file lock poisoned"))?;
        guard.write_all(buf)?;
        guard.flush()?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .file
            .lock()
            .map_err(|_| io::Error::other("log file lock poisoned"))?;
        guard.flush()
    }
}

impl<'a> tracing_subscriber::fmt::writer::MakeWriter<'a> for SharedFileWriter {
    type Writer = SharedFileWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Open (creating if needed) `<logs_dir>/<profile>/<file_name>` for
/// append. Parent directories are created. This is the crate's own
/// logs directory only; callers inject it.
pub fn open_profile_log_file(
    logs_dir: &Path,
    profile: &str,
    file_name: &str,
) -> ObserveResult<SharedFileWriter> {
    let dir = resolve_profile_log_dir(logs_dir, profile)?;
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(file_name);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    Ok(SharedFileWriter {
        file: Arc::new(Mutex::new(file)),
        file_path: path,
    })
}

/// Build an [`EnvFilter`] from a directive string such as
/// `"info,hermes_agent=debug"`. An empty/blank string means `info`.
pub fn build_env_filter(filter: &str) -> ObserveResult<EnvFilter> {
    let trimmed = filter.trim();
    let directive = if trimmed.is_empty() { "info" } else { trimmed };
    EnvFilter::try_new(directive).map_err(|e| ObserveError::InvalidFilter {
        filter: directive.to_owned(),
        reason: e.to_string(),
    })
}

/// Configuration for [`init_tracing`].
#[derive(Clone)]
pub struct TracingConfig {
    /// Injected logs root; the profile subdirectory is appended.
    pub logs_dir: PathBuf,
    /// Profile segment (validated like `hermes-home` profile names).
    pub profile: String,
    /// Env-filter directive string; empty means `info`.
    pub env_filter: String,
    /// Redaction hook for every formatted line.
    pub redact: SharedRedactor,
}

impl TracingConfig {
    pub fn new(logs_dir: PathBuf, profile: impl Into<String>) -> Self {
        Self {
            logs_dir,
            profile: profile.into(),
            env_filter: String::new(),
            redact: default_redactor(),
        }
    }

    pub fn with_env_filter(mut self, filter: impl Into<String>) -> Self {
        self.env_filter = filter.into();
        self
    }

    pub fn with_redactor(mut self, redact: SharedRedactor) -> Self {
        self.redact = redact;
        self
    }
}

/// Install the global tracing subscriber: env filter + redacting
/// fmt layer over the per-profile log file.
///
/// Returns `Ok(true)` when this call installed the subscriber,
/// `Ok(false)` when one was already installed (the global slot is
/// set-once; later calls are no-ops rather than errors, mirroring
/// Python's idempotent `setup_logging`). Errors from opening the
/// log file or parsing the filter are returned as `Err`.
pub fn init_tracing(cfg: &TracingConfig) -> ObserveResult<bool> {
    let filter = build_env_filter(&cfg.env_filter)?;
    let writer = open_profile_log_file(&cfg.logs_dir, &cfg.profile, "agent.log")?;
    let file_layer = tracing_subscriber::fmt::layer()
        .with_writer(writer)
        .with_ansi(false)
        .with_target(true)
        .with_span_events(FmtSpan::CLOSE)
        .event_format(RedactingFormat::new(cfg.redact.clone()));
    let subscriber = Registry::default().with(filter).with(file_layer);
    match subscriber.try_init() {
        Ok(()) => Ok(true),
        Err(_) => Ok(false),
    }
}
