//! Real [`SecretSource`] implementations (Wave 2-E).
//!
//! - [`EnvSecretSource`]: an injected dotenv/profile map first, then the
//!   process environment. The map-first order mirrors Python's scope
//!   overlay (the profile's own `.env` wins; the launch env is the
//!   single-profile fallback). Consulted only inside a scope or while
//!   building one — see [`crate::scoped_fetch`].
//! - [`CommandSecretSource`]: a user-configured helper run in argv form
//!   via `std::process`. The secret name is never interpolated into a
//!   shell string: each configured arg has a literal `{}` placeholder
//!   replaced by the name as data, and when no arg carries the
//!   placeholder the name is appended as one extra argv element. The
//!   name also travels in `HERMES_SECRET_KEY` (Python parity). Output
//!   is trimmed; a `KEY=VALUE` blob line for the requested key wins,
//!   otherwise the whole trimmed stdout is the value. Timeout (default
//!   3s, Python parity), 1 MiB output cap, stderr discarded, stdin
//!   null. Failures (spawn/timeout/non-zero exit/oversize) are
//!   structured `SecretError::Source` values — the helper's stderr and
//!   output never appear in errors. Deviation from Python's bulk
//!   `/bin/sh -c` command source: argv form is the task's security
//!   contract here; shell metacharacters in the configured program/args
//!   are inert data, not syntax.
//! - [`FileSecretSource`]: a JSON `string → string` file at an injected
//!   path (this crate's own credentials-adjacent file; `[0600]` on
//!   create via [`FileSecretSource::write_file`]).

use std::collections::HashMap;
use std::future::Future;
use std::io::Read;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::time::Duration;

use secrecy::SecretString;
use zeroize::Zeroize;

use crate::{SecretError, SecretSource};

type FetchFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Option<SecretString>, SecretError>> + Send + 'a>>;

fn to_secret(value: String) -> SecretString {
    SecretString::new(value.into_boxed_str())
}

// ---- EnvSecretSource -----------------------------------------------------

/// Environment overlay source: injected map (profile dotenv) first,
/// process environment as fallback.
#[derive(Debug, Default)]
pub struct EnvSecretSource {
    id: String,
    dotenv: HashMap<String, SecretString>,
}

impl EnvSecretSource {
    /// Process-environment only.
    pub fn new(id: impl Into<String>) -> Self {
        EnvSecretSource {
            id: id.into(),
            dotenv: HashMap::new(),
        }
    }

    /// Injected map first, process environment fallback. Input strings
    /// are zeroized after copying into [`SecretString`]s.
    pub fn with_dotenv(
        id: impl Into<String>,
        pairs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        let mut dotenv = HashMap::new();
        for (k, v) in pairs {
            let mut value = v.into();
            dotenv.insert(k.into(), SecretString::new(value.clone().into_boxed_str()));
            value.zeroize();
        }
        EnvSecretSource {
            id: id.into(),
            dotenv,
        }
    }
}

impl SecretSource for EnvSecretSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn fetch<'a>(&'a self, name: &'a str) -> FetchFuture<'a> {
        let found = match self.dotenv.get(name) {
            Some(v) => Some(v.clone()),
            None => std::env::var(name).ok().map(to_secret),
        };
        Box::pin(async move { Ok(found) })
    }
}

// ---- CommandSecretSource -------------------------------------------------

/// Python-parity output cap for the helper command.
const MAX_OUTPUT_BYTES: usize = 1024 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(3);

/// Run a configured helper in argv form (see module docs).
#[derive(Debug, Clone)]
pub struct CommandSecretSource {
    id: String,
    program: String,
    args: Vec<String>,
    timeout: Duration,
}

impl CommandSecretSource {
    /// `program` + `args`; each arg may contain `{}` (replaced by the
    /// requested secret name as a single argv token). When no arg
    /// contains `{}`, the name is appended as the final argument.
    pub fn new(
        id: impl Into<String>,
        program: impl Into<String>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        CommandSecretSource {
            id: id.into(),
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }
}

/// Strip one layer of matching surrounding quotes (Python
/// `unquote_dotenv_value` parity).
pub fn unquote_dotenv_value(raw: &str) -> String {
    let t = raw.trim();
    let bytes = t.as_bytes();
    if bytes.len() >= 2
        && bytes[0] == bytes[bytes.len() - 1]
        && (bytes[0] == b'"' || bytes[0] == b'\'')
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn is_env_name(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn resolve_command_output(stdout: &str, name: &str) -> Option<String> {
    let mut saw_env_line = false;
    for line in stdout.replace("\r\n", "\n").split('\n') {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && is_env_name(k.trim())
        {
            saw_env_line = true;
            if k.trim() == name {
                return Some(unquote_dotenv_value(v));
            }
        }
    }
    if saw_env_line {
        return None; // blob form and our key is absent
    }
    let trimmed = stdout.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn run_helper(
    source_id: &str,
    program: &str,
    args: &[String],
    name: &str,
    timeout: Duration,
) -> Result<Option<SecretString>, SecretError> {
    let fail = |message: String| SecretError::Source {
        source_id: source_id.to_string(),
        message,
    };
    let mut saw_placeholder = false;
    let mut argv: Vec<String> = args
        .iter()
        .map(|a| {
            if a.contains("{}") {
                saw_placeholder = true;
            }
            a.replace("{}", name)
        })
        .collect();
    if !saw_placeholder {
        argv.push(name.to_string());
    }

    let mut child = Command::new(program)
        .args(&argv)
        .env("HERMES_SECRET_KEY", name)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| fail(format!("helper failed to spawn (os error {:?})", e.kind())))?;

    // Drain stdout on a thread so a chatty helper cannot deadlock the pipe.
    let mut stdout = child.stdout.take().expect("stdout piped");
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout
            .by_ref()
            .take((MAX_OUTPUT_BYTES + 1) as u64)
            .read_to_end(&mut buf);
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => break,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return Err(fail(format!(
                        "helper timed out after {}s",
                        timeout.as_secs_f64()
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = reader.join();
                return Err(fail(format!(
                    "helper wait failed (os error {:?})",
                    e.kind()
                )));
            }
        }
    }
    let status = child
        .wait()
        .map_err(|e| fail(format!("helper wait failed (os error {:?})", e.kind())))?;
    let bytes = reader.join().unwrap_or_default();
    if !status.success() {
        let code = status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal".to_string());
        return Err(fail(format!("helper exited non-zero (code {code})")));
    }
    if bytes.len() > MAX_OUTPUT_BYTES {
        return Err(fail(format!(
            "helper output exceeded the {MAX_OUTPUT_BYTES}-byte cap"
        )));
    }
    let text = String::from_utf8_lossy(&bytes);
    Ok(resolve_command_output(&text, name).map(to_secret))
}

impl SecretSource for CommandSecretSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn fetch<'a>(&'a self, name: &'a str) -> FetchFuture<'a> {
        let source_id = self.id.clone();
        let program = self.program.clone();
        let args = self.args.clone();
        let timeout = self.timeout;
        let name = name.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                run_helper(&source_id, &program, &args, &name, timeout)
            })
            .await
            .map_err(|e| SecretError::Source {
                source_id: "command".to_string(),
                message: format!("helper task failed: {e}"),
            })?
        })
    }
}

// ---- FileSecretSource ----------------------------------------------------

/// JSON file source at an injected path: `{ "NAME": "value", ... }`.
#[derive(Debug, Clone)]
pub struct FileSecretSource {
    id: String,
    path: PathBuf,
}

impl FileSecretSource {
    pub fn new(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        FileSecretSource {
            id: id.into(),
            path: path.into(),
        }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Write `pairs` as the credentials file, creating it `0600` (unix)
    /// and tightening an existing file to `0600`. Parent dirs are created.
    pub fn write_file(
        path: &std::path::Path,
        pairs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Result<(), SecretError> {
        let err = |message: String| SecretError::SecretFile {
            path: path.display().to_string(),
            message,
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| err(format!("create parent dir: {e}")))?;
        }
        let mut map = serde_json::Map::new();
        for (k, v) in pairs {
            map.insert(k.into(), serde_json::Value::String(v.into()));
        }
        let text = serde_json::to_string(&serde_json::Value::Object(map))
            .map_err(|e| err(format!("serialize: {e}")))?;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(path).map_err(|e| err(format!("create: {e}")))?;
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|e| err(format!("chmod 0600: {e}")))?;
            file.write_all(text.as_bytes())
                .and_then(|_| file.sync_all())
                .map_err(|e| err(format!("write: {e}")))?;
        }
        #[cfg(not(unix))]
        {
            use std::io::Write;
            file.write_all(text.as_bytes())
                .and_then(|_| file.sync_all())
                .map_err(|e| err(format!("write: {e}")))?;
        }
        Ok(())
    }
}

impl SecretSource for FileSecretSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn fetch<'a>(&'a self, name: &'a str) -> FetchFuture<'a> {
        let path = self.path.clone();
        Box::pin(async move {
            let err = |message: String| SecretError::SecretFile {
                path: path.display().to_string(),
                message,
            };
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(err(format!("read: {e}"))),
            };
            let doc: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| err(format!("parse JSON: {e}")))?;
            let Some(map) = doc.as_object() else {
                return Err(err("top level must be a JSON object".to_string()));
            };
            let found = match map.get(name) {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(to_secret(s.clone())),
                Some(_) => {
                    return Err(err(format!("value for '{name}' must be a string")));
                }
            };
            Ok(found)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExposeSecret as _, ProfileScope, scoped_fetch, with_profile_scope};
    use std::sync::Arc;

    #[tokio::test]
    async fn env_source_dotenv_map_wins_then_process_fallback() {
        let source =
            EnvSecretSource::with_dotenv("env-test", [("HERMES_ENV_TEST_KEY", "from-dotenv")]);
        // Injected map hit (name is unset in the process env).
        let hit = source.fetch("HERMES_ENV_TEST_KEY").await.unwrap().unwrap();
        assert_eq!(hit.expose_secret(), "from-dotenv");
        // Process fallback: PATH always exists in a test environment.
        let path = source.fetch("PATH").await.unwrap().expect("PATH present");
        assert!(!path.expose_secret().is_empty());
        assert!(
            source
                .fetch("HERMES_ENV_TEST_MISSING_XYZ")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn command_source_echo_placeholder_and_key_value() {
        let echo = CommandSecretSource::new("cmd-test", "echo", ["val-{}"]);
        let hit = echo.fetch("MY_KEY").await.unwrap().expect("hit");
        assert_eq!(hit.expose_secret(), "val-MY_KEY");

        let kv = CommandSecretSource::new("cmd-test", "echo", ["{}=from-echo"]);
        let hit = kv.fetch("MY_KEY").await.unwrap().expect("hit");
        assert_eq!(hit.expose_secret(), "from-echo");

        // Name with shell metacharacters stays inert argv data.
        let evil = echo
            .fetch("$(touch /tmp/pwned)")
            .await
            .unwrap()
            .expect("hit");
        assert_eq!(evil.expose_secret(), "val-$(touch /tmp/pwned)");
    }

    #[tokio::test]
    async fn command_source_failures_are_structured_errors() {
        let missing = CommandSecretSource::new(
            "cmd-test",
            "/nonexistent/hermes-nope-bin",
            Vec::<&str>::new(),
        );
        let err = missing.fetch("K").await.unwrap_err();
        assert!(matches!(err, SecretError::Source { .. }), "got {err:?}");

        let slow = CommandSecretSource::new("cmd-test", "sleep", ["5"])
            .with_timeout(Duration::from_millis(100));
        let started = std::time::Instant::now();
        let err = slow.fetch("K").await.unwrap_err();
        assert!(matches!(err, SecretError::Source { .. }), "got {err:?}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout not enforced"
        );
    }

    #[tokio::test]
    async fn file_source_roundtrip_and_missing() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("secrets.json");
        let source = FileSecretSource::new("file-test", &path);
        // Missing file is a miss, not an error.
        assert!(source.fetch("K").await.unwrap().is_none());

        FileSecretSource::write_file(&path, [("TOKEN", "tok-1")]).unwrap();
        let hit = source.fetch("TOKEN").await.unwrap().expect("hit");
        assert_eq!(hit.expose_secret(), "tok-1");
        assert!(source.fetch("MISSING").await.unwrap().is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        std::fs::write(&path, "{not json").unwrap();
        assert!(matches!(
            source.fetch("TOKEN").await.unwrap_err(),
            SecretError::SecretFile { .. }
        ));
    }

    #[tokio::test]
    async fn scoped_fetch_is_gated_and_collect_builds_scope() {
        let source: Arc<dyn SecretSource> = Arc::new(EnvSecretSource::with_dotenv(
            "env-test",
            [("API_KEY", "scoped-value")],
        ));
        // Outside any scope: fail-closed before consulting the source.
        assert!(matches!(
            scoped_fetch(source.as_ref(), "API_KEY").await,
            Err(crate::ScopedFetchError::Unscoped(_))
        ));

        let scope = ProfileScope::from_str_map("alpha", [("OTHER", "x")]);
        with_profile_scope(scope, async {
            let hit = scoped_fetch(source.as_ref(), "API_KEY")
                .await
                .unwrap()
                .expect("hit inside scope");
            assert_eq!(hit.expose_secret(), "scoped-value");
        })
        .await;

        let built = crate::collect_profile_scope(
            "alpha",
            &[Arc::clone(&source)],
            &["API_KEY".to_string(), "MISSING".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(
            built.get("API_KEY").unwrap().expose_secret(),
            "scoped-value"
        );
        assert!(built.get("MISSING").is_none());
    }

    #[test]
    fn unquote_matches_python() {
        assert_eq!(unquote_dotenv_value("\"quoted\""), "quoted");
        assert_eq!(unquote_dotenv_value("'single'"), "single");
        assert_eq!(unquote_dotenv_value("bare"), "bare");
        assert_eq!(unquote_dotenv_value("\""), "\"");
        assert_eq!(unquote_dotenv_value("\"\""), "");
    }
}
