//! Python-plugin sidecar seam (interim during migration).
//!
//! Python plugins cannot run inside the Rust host, so they keep working
//! through a child process speaking newline-delimited JSON (JSONL) over
//! stdio, behind the [`PluginProcess`] trait. The child is spawned from a
//! fixed argv ([`SidecarSpec`]: program + args, never a shell string).
//!
//! Wire protocol (one JSON object per line, both directions):
//!
//! - request: `{"id": <n>, "method": "<name>", "params": <any>}`
//! - success: `{"id": <n>, "result": <any>}`
//! - failure: `{"id": <n>, "error": "<message>"}`
//!
//! Malformed lines, id mismatches, EOF and timeouts are typed
//! [`ExtensionError::Sidecar`]s — never panics, never silent hangs. The
//! Python-side host program is caller-supplied (interim seam); this crate
//! ships the Rust client half plus a scripted fake for tests.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

use crate::error::{ExtensionError, Result};

/// Default per-invoke timeout for sidecar calls.
pub const DEFAULT_INVOKE_TIMEOUT: Duration = Duration::from_secs(30);

/// Fixed-argv description of one sidecar program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarSpec {
    /// Program to spawn (no shell tokenization ever happens).
    pub program: String,
    /// Fixed arguments.
    pub args: Vec<String>,
    /// Working directory for the child.
    pub cwd: Option<PathBuf>,
}

impl SidecarSpec {
    /// Minimal spec from a program name.
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            cwd: None,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.program.trim().is_empty() {
            return Err(ExtensionError::Sidecar(
                "sidecar program must not be empty".to_string(),
            ));
        }
        Ok(())
    }
}

/// One Python plugin process, spoken to over JSONL stdio.
#[async_trait::async_trait]
pub trait PluginProcess: Send {
    /// Invoke `method` with `params`; returns the `result` value.
    async fn invoke(&mut self, method: &str, params: Value) -> Result<Value>;

    /// Shut the process down (idempotent from the caller's perspective).
    async fn shutdown(&mut self) -> Result<()>;
}

/// Real sidecar over a spawned child process.
pub struct StdioSidecar {
    child: Child,
    stdin: tokio::process::ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
    next_id: u64,
    timeout: Duration,
}

impl StdioSidecar {
    /// Spawn the child described by `spec` (fixed argv, piped stdio).
    pub async fn spawn(spec: &SidecarSpec) -> Result<Self> {
        Self::spawn_with_timeout(spec, DEFAULT_INVOKE_TIMEOUT).await
    }

    /// Spawn with a custom per-invoke timeout.
    pub async fn spawn_with_timeout(spec: &SidecarSpec, timeout: Duration) -> Result<Self> {
        spec.validate()?;
        let mut command = Command::new(&spec.program);
        command
            .args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        let mut child = command.spawn().map_err(|e| {
            ExtensionError::Sidecar(format!("spawn {:?} failed: {e}", spec.program))
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ExtensionError::Sidecar("child stdin missing".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ExtensionError::Sidecar("child stdout missing".to_string()))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
            timeout,
        })
    }
}

#[async_trait::async_trait]
impl PluginProcess for StdioSidecar {
    async fn invoke(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let request = json!({"id": id, "method": method, "params": params});
        let mut line = serde_json::to_string(&request)
            .map_err(|e| ExtensionError::Sidecar(format!("encode request: {e}")))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| ExtensionError::Sidecar(format!("write request: {e}")))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| ExtensionError::Sidecar(format!("flush request: {e}")))?;
        let read_line = async {
            let mut buf = String::new();
            let n = self
                .stdout
                .read_line(&mut buf)
                .await
                .map_err(|e| ExtensionError::Sidecar(format!("read response: {e}")))?;
            if n == 0 {
                return Err(ExtensionError::Sidecar(
                    "sidecar closed stdout (process died?)".to_string(),
                ));
            }
            Ok::<String, ExtensionError>(buf)
        };
        let raw = tokio::time::timeout(self.timeout, read_line)
            .await
            .map_err(|_| {
                ExtensionError::Sidecar(format!(
                    "sidecar invoke {method} timed out after {:?}",
                    self.timeout
                ))
            })??;
        let value: Value = serde_json::from_str(raw.trim())
            .map_err(|e| ExtensionError::Sidecar(format!("malformed sidecar response: {e}")))?;
        let response_id = value.get("id").and_then(Value::as_u64);
        if response_id != Some(id) {
            return Err(ExtensionError::Sidecar(format!(
                "sidecar response id mismatch: expected {id}, got {response_id:?}"
            )));
        }
        if let Some(error) = value.get("error") {
            let message = error.as_str().unwrap_or("unknown sidecar error");
            return Err(ExtensionError::Sidecar(format!(
                "sidecar method {method} failed: {message}"
            )));
        }
        Ok(value.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn shutdown(&mut self) -> Result<()> {
        let _ = self.stdin.shutdown().await;
        let _ = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await;
        let _ = self.child.kill().await;
        Ok(())
    }
}

/// Scripted in-memory [`PluginProcess`] for tests and for offline wiring
/// checks. Replies are queued raw lines (success, error, or deliberate
/// garbage) so protocol-failure paths are exercisable without a process.
pub struct FakeSidecar {
    replies: std::collections::VecDeque<String>,
    requests: Vec<Value>,
    shutdown: bool,
}

impl FakeSidecar {
    /// Fake with queued raw reply lines (one per invoke, FIFO).
    pub fn new(replies: Vec<String>) -> Self {
        Self {
            replies: replies.into(),
            requests: Vec::new(),
            shutdown: false,
        }
    }

    /// Every request object sent so far, in order.
    pub fn requests(&self) -> &[Value] {
        &self.requests
    }

    /// True after `shutdown()` was called.
    pub fn is_shutdown(&self) -> bool {
        self.shutdown
    }
}

#[async_trait::async_trait]
impl PluginProcess for FakeSidecar {
    async fn invoke(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = (self.requests.len() + 1) as u64;
        self.requests
            .push(json!({"id": id, "method": method, "params": params}));
        let raw = self.replies.pop_front().ok_or_else(|| {
            ExtensionError::Sidecar("fake sidecar has no scripted reply".to_string())
        })?;
        let value: Value = serde_json::from_str(raw.trim())
            .map_err(|e| ExtensionError::Sidecar(format!("malformed sidecar response: {e}")))?;
        if value.get("id").and_then(Value::as_u64) != Some(id) {
            return Err(ExtensionError::Sidecar(format!(
                "sidecar response id mismatch: expected {id}"
            )));
        }
        if let Some(error) = value.get("error") {
            let message = error.as_str().unwrap_or("unknown sidecar error");
            return Err(ExtensionError::Sidecar(format!(
                "sidecar method {method} failed: {message}"
            )));
        }
        Ok(value.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn shutdown(&mut self) -> Result<()> {
        self.shutdown = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fake_sidecar_roundtrip_records_requests() {
        let mut fake = FakeSidecar::new(vec![
            r#"{"id":1,"result":{"answer":42}}"#.to_string(),
            r#"{"id":2,"error":"plugin exploded"}"#.to_string(),
        ]);
        let value = fake
            .invoke("compute", json!({"x": 1}))
            .await
            .expect("first invoke");
        assert_eq!(value, json!({"answer": 42}));

        let err = fake
            .invoke("compute", json!({"x": 2}))
            .await
            .expect_err("error reply must surface");
        assert!(err.to_string().contains("plugin exploded"), "{err}");

        assert_eq!(fake.requests().len(), 2);
        assert_eq!(
            fake.requests()[0].get("method").and_then(Value::as_str),
            Some("compute")
        );
        fake.shutdown().await.expect("shutdown");
        assert!(fake.is_shutdown());
    }

    #[tokio::test]
    async fn fake_sidecar_malformed_and_mismatched_replies_are_typed() {
        let mut garbage = FakeSidecar::new(vec!["not json at all".to_string()]);
        let err = garbage.invoke("m", json!(null)).await.expect_err("garbage");
        assert!(err.to_string().contains("malformed"), "{err}");

        let mut mismatched = FakeSidecar::new(vec![r#"{"id":99,"result":1}"#.to_string()]);
        let err = mismatched
            .invoke("m", json!(null))
            .await
            .expect_err("mismatch");
        assert!(err.to_string().contains("id mismatch"), "{err}");

        let mut empty = FakeSidecar::new(vec![]);
        let err = empty
            .invoke("m", json!(null))
            .await
            .expect_err("no reply scripted");
        assert!(err.to_string().contains("no scripted reply"), "{err}");
    }

    /// Real child process (python3) speaking our JSONL protocol: proves
    /// StdioSidecar end to end without any Python plugin code shipped.
    const ECHO_SCRIPT: &str = r#"
import sys, json
line = sys.stdin.readline()
req = json.loads(line)
sys.stdout.write(json.dumps({"id": req["id"], "result": {"method": req["method"], "params": req["params"]}}) + "\n")
sys.stdout.flush()
"#;

    #[tokio::test]
    async fn stdio_sidecar_talks_to_real_child() {
        let spec = SidecarSpec {
            program: "python3".to_string(),
            args: vec!["-c".to_string(), ECHO_SCRIPT.to_string()],
            cwd: None,
        };
        let mut sidecar = StdioSidecar::spawn(&spec).await.expect("spawn");
        let value = sidecar
            .invoke("hook.pre_tool_call", json!({"tool_name": "echo"}))
            .await
            .expect("invoke");
        assert_eq!(
            value.get("method").and_then(Value::as_str),
            Some("hook.pre_tool_call")
        );
        assert_eq!(
            value
                .get("params")
                .and_then(|p| p.get("tool_name"))
                .and_then(Value::as_str),
            Some("echo")
        );
        sidecar.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn stdio_sidecar_timeout_is_typed_not_a_hang() {
        let spec = SidecarSpec {
            program: "python3".to_string(),
            args: vec!["-c".to_string(), "import time; time.sleep(30)".to_string()],
            cwd: None,
        };
        let mut sidecar = StdioSidecar::spawn_with_timeout(&spec, Duration::from_millis(200))
            .await
            .expect("spawn");
        let err = sidecar
            .invoke("slow", json!(null))
            .await
            .expect_err("must time out");
        assert!(err.to_string().contains("timed out"), "{err}");
        sidecar.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn stdio_sidecar_spawn_failure_is_typed() {
        let spec = SidecarSpec::new("definitely-not-a-real-program-hermes-test");
        let err = StdioSidecar::spawn(&spec)
            .await
            .map(|_| ())
            .expect_err("spawn must fail");
        assert!(matches!(err, ExtensionError::Sidecar(_)));
        let empty = SidecarSpec::new("");
        assert!(StdioSidecar::spawn(&empty).await.is_err());
    }
}
