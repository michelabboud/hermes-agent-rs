//! Diagnostics pipeline: debounced publish + version gating.
//!
//! Backend `publishDiagnostics` notifications land here first. Two
//! guards, sampled from Python `agent/lsp/client.py`:
//!
//! - **Version gating**: a publish carrying version `v` is dropped
//!   when a newer publish for the same URI was already accepted
//!   (stale-version drop; the "ghost diagnostics" fix). A versionless
//!   publish is tagged with the currently tracked version so pushes
//!   arriving mid-send still count as fresh (Python `_DocState` with
//!   version bumped before the awaited send).
//! - **Debounce**: bursts coalesce — only the latest publish per URI
//!   is held, and it becomes ready `debounce` after the last ingest
//!   (Python push-wait debounce is 150 ms; that is the default here).
//!
//! Diagnostics are deduplicated by the Python `_diagnostic_key`:
//! severity + code + source + message + range.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde_json::Value;

/// Default publish debounce (Python push-wait debounce parity).
pub const DEFAULT_DEBOUNCE: Duration = Duration::from_millis(150);

/// Outcome of ingesting one backend publish.
#[derive(Debug, Clone, PartialEq)]
pub enum Ingest {
    /// Accepted and pending (replaces any earlier pending publish).
    Accepted,
    /// Dropped: an equal-or-newer version was already accepted.
    StaleDropped,
}

/// One buffered publish ready (or flushed) for the front client.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingPublish {
    /// Document URI.
    pub uri: String,
    /// Diagnostics (deduped, backend shape preserved).
    pub diagnostics: Vec<Value>,
    /// Version tag applied (tracked version for versionless pushes).
    pub version: Option<i32>,
}

#[derive(Debug)]
struct Pending {
    diagnostics: Vec<Value>,
    version: Option<i32>,
    last_ingest: Instant,
}

/// Debounce + version-gate state for backend diagnostics.
#[derive(Debug)]
pub struct DiagnosticsPipeline {
    debounce: Duration,
    pending: HashMap<String, Pending>,
    /// Highest accepted version per URI (versionless publishes tag
    /// themselves with this value and never lower it).
    accepted: HashMap<String, i32>,
}

impl Default for DiagnosticsPipeline {
    fn default() -> Self {
        Self::new(DEFAULT_DEBOUNCE)
    }
}

impl DiagnosticsPipeline {
    /// Pipeline with an explicit debounce window.
    pub fn new(debounce: Duration) -> Self {
        Self {
            debounce,
            pending: HashMap::new(),
            accepted: HashMap::new(),
        }
    }

    /// Debounce window.
    pub fn debounce(&self) -> Duration {
        self.debounce
    }

    /// Ingest one backend `publishDiagnostics` payload. `now` is
    /// injected so tests are deterministic. Diagnostics entries that
    /// are not objects are kept verbatim but still deduped by their
    /// serialized form.
    pub fn ingest(
        &mut self,
        uri: &str,
        version: Option<i32>,
        diagnostics: Vec<Value>,
        now: Instant,
    ) -> Ingest {
        let effective = match version {
            Some(v) => {
                if let Some(&cur) = self.accepted.get(uri)
                    && v < cur
                {
                    return Ingest::StaleDropped;
                }
                self.accepted.insert(uri.to_string(), v);
                Some(v)
            }
            None => self.accepted.get(uri).copied(),
        };
        let deduped = dedupe(diagnostics);
        self.pending.insert(
            uri.to_string(),
            Pending {
                diagnostics: deduped,
                version: effective,
                last_ingest: now,
            },
        );
        Ingest::Accepted
    }

    /// When the next pending publish becomes ready, if any.
    pub fn next_deadline(&self) -> Option<Instant> {
        self.pending
            .values()
            .map(|p| p.last_ingest + self.debounce)
            .min()
    }

    /// Take publishes whose debounce window has elapsed at `now`.
    pub fn take_ready(&mut self, now: Instant) -> Vec<PendingPublish> {
        let ready: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, p)| now.duration_since(p.last_ingest) >= self.debounce)
            .map(|(uri, _)| uri.clone())
            .collect();
        let mut out = Vec::new();
        for uri in ready {
            if let Some(p) = self.pending.remove(&uri) {
                out.push(PendingPublish {
                    uri,
                    diagnostics: p.diagnostics,
                    version: p.version,
                });
            }
        }
        out.sort_by(|a, b| a.uri.cmp(&b.uri));
        out
    }

    /// Take every pending publish regardless of debounce (shutdown).
    pub fn flush_all(&mut self) -> Vec<PendingPublish> {
        let mut out: Vec<PendingPublish> = self
            .pending
            .drain()
            .map(|(uri, p)| PendingPublish {
                uri,
                diagnostics: p.diagnostics,
                version: p.version,
            })
            .collect();
        out.sort_by(|a, b| a.uri.cmp(&b.uri));
        out
    }

    /// Drop pending state for a closed document. Returns `true` when
    /// the caller should publish an empty diagnostic set to clear the
    /// client (a publish had been ingested or sent for this URI).
    pub fn clear(&mut self, uri: &str) -> bool {
        let had_pending = self.pending.remove(uri).is_some();
        let had_accepted = self.accepted.remove(uri).is_some();
        had_pending || had_accepted
    }

    /// Currently held (accepted, deduped) diagnostics for a URI, if a
    /// publish is pending.
    pub fn pending_diagnostics(&self, uri: &str) -> Option<&[Value]> {
        self.pending.get(uri).map(|p| p.diagnostics.as_slice())
    }

    /// Highest accepted version for a URI.
    pub fn accepted_version(&self, uri: &str) -> Option<i32> {
        self.accepted.get(uri).copied()
    }
}

/// Dedupe by Python `_diagnostic_key` semantics.
pub fn dedupe(diagnostics: Vec<Value>) -> Vec<Value> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for d in diagnostics {
        let key = diagnostic_key(&d);
        if !seen.contains(&key) {
            seen.push(key);
            out.push(d);
        }
    }
    out
}

/// Stable dedupe key: severity, code, source, message, range.
pub fn diagnostic_key(d: &Value) -> String {
    let field = |name: &str| -> String {
        match d.get(name) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            Some(other) => other.to_string(),
            None => String::new(),
        }
    };
    let range = d
        .get("range")
        .and_then(|r| serde_json::to_string(r).ok())
        .unwrap_or_default();
    [
        field("severity"),
        field("code"),
        field("source"),
        field("message"),
        range,
    ]
    .join("\u{0}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn diag(msg: &str) -> Value {
        json!({"severity": 1, "message": msg, "source": "fake",
               "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}})
    }

    #[test]
    fn debounce_coalesces_burst_to_latest() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(100));
        let t0 = Instant::now();
        pipe.ingest("file:///a.rs", Some(0), vec![diag("one")], t0);
        pipe.ingest(
            "file:///a.rs",
            Some(1),
            vec![diag("two")],
            t0 + Duration::from_millis(50),
        );
        pipe.ingest(
            "file:///a.rs",
            Some(2),
            vec![diag("three")],
            t0 + Duration::from_millis(80),
        );
        // Not ready yet 50ms after last ingest.
        assert!(pipe.take_ready(t0 + Duration::from_millis(130)).is_empty());
        let ready = pipe.take_ready(t0 + Duration::from_millis(180));
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].version, Some(2));
        assert_eq!(ready[0].diagnostics.len(), 1);
        assert_eq!(ready[0].diagnostics[0]["message"], "three");
        // Drained: nothing left.
        assert!(pipe.take_ready(t0 + Duration::from_secs(5)).is_empty());
    }

    #[test]
    fn stale_version_is_dropped_equal_version_accepted() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(10));
        let t0 = Instant::now();
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(3), vec![diag("v3")], t0),
            Ingest::Accepted
        );
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(2), vec![diag("stale")], t0),
            Ingest::StaleDropped
        );
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(3), vec![diag("v3-again")], t0),
            Ingest::Accepted
        );
        let ready = pipe.flush_all();
        assert_eq!(ready[0].diagnostics[0]["message"], "v3-again");
    }

    #[test]
    fn versionless_push_tags_with_tracked_version() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(10));
        let t0 = Instant::now();
        pipe.ingest("file:///a.rs", Some(4), vec![diag("v4")], t0);
        // Versionless mid-send push: accepted, tagged 4.
        assert_eq!(
            pipe.ingest("file:///a.rs", None, vec![diag("versionless")], t0),
            Ingest::Accepted
        );
        let ready = pipe.flush_all();
        assert_eq!(ready[0].version, Some(4));
        // A later explicit stale version still drops.
        let t1 = t0 + Duration::from_secs(1);
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(2), vec![diag("old")], t1),
            Ingest::StaleDropped
        );
    }

    #[test]
    fn versionless_first_push_has_no_version() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(10));
        let t0 = Instant::now();
        pipe.ingest("file:///a.rs", None, vec![diag("x")], t0);
        let ready = pipe.flush_all();
        assert_eq!(ready[0].version, None);
    }

    #[test]
    fn duplicates_are_deduped() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(10));
        let t0 = Instant::now();
        pipe.ingest(
            "file:///a.rs",
            Some(0),
            vec![diag("same"), diag("same"), diag("other")],
            t0,
        );
        let ready = pipe.flush_all();
        assert_eq!(ready[0].diagnostics.len(), 2);
    }

    #[test]
    fn per_uri_independence_and_clear() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(10));
        let t0 = Instant::now();
        pipe.ingest("file:///a.rs", Some(9), vec![diag("a")], t0);
        pipe.ingest("file:///b.rs", Some(0), vec![diag("b")], t0);
        // Stale for a does not affect b.
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(1), vec![diag("stale")], t0),
            Ingest::StaleDropped
        );
        assert_eq!(
            pipe.ingest("file:///b.rs", Some(1), vec![diag("b1")], t0),
            Ingest::Accepted
        );
        assert!(pipe.clear("file:///a.rs"));
        assert!(!pipe.clear("file:///a.rs"));
        let ready = pipe.flush_all();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].uri, "file:///b.rs");
        // After clear, an old version is acceptable again (fresh doc).
        assert_eq!(
            pipe.ingest("file:///a.rs", Some(0), vec![diag("reopened")], t0),
            Ingest::Accepted
        );
    }

    #[test]
    fn next_deadline_tracks_earliest_pending() {
        let mut pipe = DiagnosticsPipeline::new(Duration::from_millis(100));
        assert_eq!(pipe.next_deadline(), None);
        let t0 = Instant::now();
        pipe.ingest("file:///a.rs", Some(0), vec![diag("a")], t0);
        pipe.ingest(
            "file:///b.rs",
            Some(0),
            vec![diag("b")],
            t0 + Duration::from_millis(40),
        );
        assert_eq!(pipe.next_deadline(), Some(t0 + Duration::from_millis(100)));
    }
}
