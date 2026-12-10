//! Monitoring emitter seam, ported from Python
//! `agent/monitoring/emitter.py` + `events.py`.
//!
//! Python's hot-path invariant is that `emit()` returns in
//! microseconds, never blocks on disk/network, and never raises into
//! the caller. Wave 2 keeps the seam ([`Emitter`] trait) but ships a
//! synchronous [`JsonlEmitter`] that appends one JSON line per event
//! to its own file: the queue cap (10k, drop-oldest) and background
//! dispatcher are deferred until an async consumer needs them, and
//! failures surface as `Err` for the caller to log-and-drop at its
//! own boundary instead of being silently swallowed here.

use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{ObserveError, ObserveResult};

/// One content-free monitoring event: a kind tag plus a JSON body.
/// Mirrors Python's `{event: KIND, ...fields, ts_ns}` dict shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationEvent {
    /// Event kind, e.g. `gateway_health`, `gateway_diagnostic`,
    /// `cron_execution`. Serialized as the `event` field.
    #[serde(rename = "event")]
    pub kind: String,
    /// Unix nanoseconds when the event was emitted.
    pub ts_ns: i64,
    /// Kind-specific fields (content-free by construction).
    #[serde(flatten)]
    pub fields: Value,
}

impl ObservationEvent {
    pub fn new(kind: impl Into<String>, fields: Value) -> Self {
        Self {
            kind: kind.into(),
            ts_ns: now_ts_ns(),
            fields,
        }
    }

    pub fn with_ts_ns(kind: impl Into<String>, fields: Value, ts_ns: i64) -> Self {
        Self {
            kind: kind.into(),
            ts_ns,
            fields,
        }
    }

    /// Gateway health snapshot event (`gateway_health` in Python).
    pub fn gateway_health(name: impl Into<String>, fields: Value) -> Self {
        let mut map = match fields {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("value".to_owned(), other);
                m
            }
        };
        map.insert("name".to_owned(), json!(name.into()));
        Self::new("gateway_health", Value::Object(map))
    }

    /// Gateway diagnostic event (`gateway_diagnostic` in Python).
    pub fn gateway_diagnostic(
        name: impl Into<String>,
        subsystem: impl Into<String>,
        fields: Value,
    ) -> Self {
        let mut map = match fields {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("value".to_owned(), other);
                m
            }
        };
        map.insert("name".to_owned(), json!(name.into()));
        map.insert("subsystem".to_owned(), json!(subsystem.into()));
        Self::new("gateway_diagnostic", Value::Object(map))
    }

    /// Cron execution projection (`cron_execution` in Python).
    pub fn cron_execution(
        status: impl Into<String>,
        job_key: impl Into<String>,
        fields: Value,
    ) -> Self {
        let mut map = match fields {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("value".to_owned(), other);
                m
            }
        };
        map.insert("status".to_owned(), json!(status.into()));
        map.insert("job_key".to_owned(), json!(job_key.into()));
        Self::new("cron_execution", Value::Object(map))
    }

    /// Serialize to the one-line JSONL wire shape.
    pub fn to_json_line(&self) -> ObserveResult<String> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Current Unix time in nanoseconds.
pub fn now_ts_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// Sink for [`ObservationEvent`]s. Implementations own their output
/// (file, queue, network); callers never share sinks across crates.
pub trait Emitter: Send + Sync {
    fn emit(&self, event: &ObservationEvent) -> ObserveResult<()>;
}

/// Emitter that drops everything (monitoring disabled).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopEmitter;

impl Emitter for NoopEmitter {
    fn emit(&self, _event: &ObservationEvent) -> ObserveResult<()> {
        Ok(())
    }
}

/// Emitter that appends one JSON line per event to its own file.
/// The file's parent directory is created on construction; the file
/// itself is opened in append mode on every emit so external
/// rotation (rename) is picked up on the next event.
pub struct JsonlEmitter {
    path: PathBuf,
    lock: Mutex<()>,
}

impl JsonlEmitter {
    /// Create an emitter writing to `path` (parent dirs created).
    pub fn new(path: impl AsRef<Path>) -> ObserveResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            path,
            lock: Mutex::new(()),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Emitter for JsonlEmitter {
    fn emit(&self, event: &ObservationEvent) -> ObserveResult<()> {
        let _guard = self.lock.lock().map_err(|_| ObserveError::LockPoisoned {
            what: "jsonl emitter".into(),
        })?;
        let line = event.to_json_line()?;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(())
    }
}
