//! Server registry: owns one [`McpSession`] per configured MCP server and
//! applies the Python lifecycle state machine (`tools/mcp` workflows D/F/G)
//! in Rust-idiomatic form:
//!
//! - eager servers connect at [`McpRegistry::connect_all`]; lazy servers
//!   connect on first use;
//! - a failed call/transport death counts as a crash: the session is
//!   dropped and reconnect is attempted with bounded exponential backoff
//!   ([`LifecyclePolicy::max_restarts`]), after which the server is parked;
//! - idle connected servers are parked by [`McpRegistry::park_idle_at`]
//!   (session dropped, process exits) and revive on next use;
//! - a crash-parked server stays parked until [`McpRegistry::revive`]
//!   (explicit revival, mirroring Python's credential-change/explicit
//!   rule), so a crash loop cannot spin forever.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{Value, json};

use super::{
    ExtToolCall, ExtToolSpec, LifecyclePolicy, McpCallResult, McpSession, McpSessionFactory,
    McpToolInfo, ServerSpec, ToolSink, prefixed_tool_name, split_prefixed_name,
};
use crate::error::{ExtensionError, Result};

/// Lifecycle state of one registered server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerState {
    /// Never connected (or lazily waiting for first use).
    Disconnected,
    /// Connect/handshake in progress.
    Connecting,
    /// Session live.
    Connected,
    /// Parked: process not running. Idle-parked servers revive on use;
    /// crash-parked servers need [`McpRegistry::revive`].
    Parked {
        /// Why the server was parked.
        reason: String,
        /// True when parked after exhausting crash restarts.
        crash_parked: bool,
    },
    /// Last connect/call failed; retry allowed after the backoff instant.
    Failed {
        /// Sanitized failure summary.
        reason: String,
        /// Restart attempts consumed so far.
        attempts: u32,
    },
}

struct Entry {
    spec: ServerSpec,
    state: ServerState,
    session: Option<Arc<dyn McpSession>>,
    tools: Vec<McpToolInfo>,
    /// Prefixed (possibly clamped) name -> raw wire tool name.
    aliases: HashMap<String, String>,
    attempts: u32,
    next_retry_at: Option<Instant>,
    last_activity: Instant,
}

/// Owns all MCP server sessions and their lifecycle.
pub struct McpRegistry {
    factory: Arc<dyn McpSessionFactory>,
    policy: LifecyclePolicy,
    entries: Mutex<HashMap<String, Entry>>,
}

impl McpRegistry {
    /// Create an empty registry.
    pub fn new(factory: Arc<dyn McpSessionFactory>, policy: LifecyclePolicy) -> Self {
        Self {
            factory,
            policy,
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Register one server spec (validated; no I/O yet).
    pub fn add_server(&self, spec: ServerSpec) -> Result<()> {
        spec.validate()?;
        let name = spec.name.clone();
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| ExtensionError::Mcp("registry lock poisoned".to_string()))?;
        if entries.contains_key(&name) {
            return Err(ExtensionError::InvalidSpec(format!(
                "duplicate mcp server: {name}"
            )));
        }
        entries.insert(
            name,
            Entry {
                spec,
                state: ServerState::Disconnected,
                session: None,
                tools: Vec::new(),
                aliases: HashMap::new(),
                attempts: 0,
                next_retry_at: None,
                last_activity: Instant::now(),
            },
        );
        Ok(())
    }

    /// Current lifecycle state of one server.
    pub fn state(&self, name: &str) -> Result<ServerState> {
        let entries = self
            .entries
            .lock()
            .map_err(|_| ExtensionError::Mcp("registry lock poisoned".to_string()))?;
        entries
            .get(name)
            .map(|e| e.state.clone())
            .ok_or_else(|| ExtensionError::NotFound {
                kind: "mcp server",
                id: name.to_string(),
            })
    }

    /// Connect every enabled, non-lazy server. Failures park/cooldown the
    /// offending server and are reported in the returned map; one bad
    /// server never blocks the others.
    pub async fn connect_all(&self) -> HashMap<String, String> {
        let names: Vec<String> = {
            let entries = match self.entries.lock() {
                Ok(g) => g,
                Err(_) => return HashMap::new(),
            };
            entries
                .values()
                .filter(|e| e.spec.enabled && !e.spec.lazy)
                .map(|e| e.spec.name.clone())
                .collect()
        };
        let mut failures = HashMap::new();
        for name in names {
            if let Err(e) = self.ensure_connected(&name).await {
                failures.insert(name, e.to_string());
            }
        }
        failures
    }

    /// Explicitly revive a (crash-)parked server: resets restart attempts
    /// and reconnects. Also the path for idle-parked servers that must come
    /// back immediately rather than on next call.
    pub async fn revive(&self, name: &str) -> Result<()> {
        {
            let mut entries = self.lock_entries()?;
            let entry = entries
                .get_mut(name)
                .ok_or_else(|| ExtensionError::NotFound {
                    kind: "mcp server",
                    id: name.to_string(),
                })?;
            entry.attempts = 0;
            entry.next_retry_at = None;
            if matches!(entry.state, ServerState::Parked { .. }) {
                entry.state = ServerState::Disconnected;
            }
        }
        self.ensure_connected(name).await
    }

    /// Park every connected server idle longer than the policy TTL.
    /// Returns the names parked. `now` is injectable for tests.
    pub fn park_idle_at(&self, now: Instant) -> Result<Vec<String>> {
        let mut parked = Vec::new();
        let mut entries = self.lock_entries()?;
        for entry in entries.values_mut() {
            if !matches!(entry.state, ServerState::Connected) {
                continue;
            }
            if now.duration_since(entry.last_activity) >= self.policy.idle_park_after {
                entry.session = None;
                entry.state = ServerState::Parked {
                    reason: "idle".to_string(),
                    crash_parked: false,
                };
                parked.push(entry.spec.name.clone());
            }
        }
        Ok(parked)
    }

    /// Drop every session (shutdown). All servers become Disconnected.
    pub fn shutdown_all(&self) -> Result<()> {
        let mut entries = self.lock_entries()?;
        for entry in entries.values_mut() {
            entry.session = None;
            entry.state = ServerState::Disconnected;
        }
        Ok(())
    }

    /// List tools from one server, connecting/reviving as needed. A
    /// transport failure triggers the bounded recycle path and one retry.
    pub async fn list_tools(&self, server: &str) -> Result<Vec<McpToolInfo>> {
        let session = self.session_for(server).await?;
        match session.list_tools().await {
            Ok(tools) => {
                self.touch(server);
                self.store_tools(server, &tools);
                Ok(tools)
            }
            Err(e) => {
                self.on_crash(server, &e.to_string());
                // One bounded recycle attempt, then surface the failure.
                let session = self.session_for(server).await?;
                let tools = session.list_tools().await?;
                self.touch(server);
                self.store_tools(server, &tools);
                Ok(tools)
            }
        }
    }

    /// Call one raw (unprefixed) tool on one server, with the same bounded
    /// recycle-on-crash behaviour as [`Self::list_tools`]: at most
    /// `max_restarts` reconnects, then the server parks.
    pub async fn call_tool(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
    ) -> Result<McpCallResult> {
        let session = self.session_for(server).await?;
        match session.call_tool(tool, arguments.clone()).await {
            Ok(result) => {
                self.touch(server);
                Ok(result)
            }
            Err(e) => {
                self.on_crash(server, &e.to_string());
                let session = self.session_for(server).await?;
                let result = session.call_tool(tool, arguments).await?;
                self.touch(server);
                Ok(result)
            }
        }
    }

    /// Every discovered tool across connected servers, under prefixed
    /// names with normalized schemas: the model-facing surface.
    pub fn known_tools(&self) -> Vec<ExtToolSpec> {
        let entries = match self.entries.lock() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        let mut out = Vec::new();
        for entry in entries.values() {
            for tool in &entry.tools {
                out.push(ExtToolSpec {
                    name: prefixed_tool_name(&entry.spec.name, &tool.name),
                    description: tool.description.clone().unwrap_or_default(),
                    parameters: normalize_schema(&tool.input_schema),
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Resolve a prefixed (or clamped) name to `(server, raw tool)`.
    pub fn resolve_tool_name(&self, prefixed: &str) -> Option<(String, String)> {
        if let Some(pair) = split_prefixed_name(prefixed) {
            return Some(pair);
        }
        let entries = self.entries.lock().ok()?;
        for entry in entries.values() {
            if let Some(raw) = entry.aliases.get(prefixed) {
                return Some((entry.spec.name.clone(), raw.clone()));
            }
        }
        None
    }

    fn lock_entries(&self) -> Result<std::sync::MutexGuard<'_, HashMap<String, Entry>>> {
        self.entries
            .lock()
            .map_err(|_| ExtensionError::Mcp("registry lock poisoned".to_string()))
    }

    fn touch(&self, server: &str) {
        if let Ok(mut entries) = self.entries.lock()
            && let Some(entry) = entries.get_mut(server)
        {
            entry.last_activity = Instant::now();
            // A successful list/call proves the connection: clear the
            // crash counters (Python resets breaker/cooldown on success).
            entry.attempts = 0;
            entry.next_retry_at = None;
        }
    }

    fn store_tools(&self, server: &str, tools: &[McpToolInfo]) {
        if let Ok(mut entries) = self.entries.lock()
            && let Some(entry) = entries.get_mut(server)
        {
            entry.aliases = tools
                .iter()
                .map(|t| (prefixed_tool_name(server, &t.name), t.name.clone()))
                .collect();
            entry.tools = tools.to_vec();
        }
    }

    /// Record a crash: drop the session, count the attempt, set backoff,
    /// or crash-park once the restart budget is exhausted.
    fn on_crash(&self, server: &str, reason: &str) {
        let mut entries = match self.entries.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let Some(entry) = entries.get_mut(server) else {
            return;
        };
        entry.session = None;
        entry.attempts = entry.attempts.saturating_add(1);
        if entry.attempts > self.policy.max_restarts {
            entry.state = ServerState::Parked {
                reason: format!("crash loop after {} restarts: {reason}", entry.attempts - 1),
                crash_parked: true,
            };
            entry.next_retry_at = None;
        } else {
            let factor = 1u32.checked_shl(entry.attempts.min(10)).unwrap_or(1024);
            let backoff = self
                .policy
                .restart_backoff
                .checked_mul(factor)
                .unwrap_or(self.policy.max_backoff)
                .min(self.policy.max_backoff);
            entry.state = ServerState::Failed {
                reason: reason.to_string(),
                attempts: entry.attempts,
            };
            entry.next_retry_at = Some(Instant::now() + backoff);
        }
    }

    /// Return a live session handle for `server`, connecting or reviving
    /// as the lifecycle state requires (respecting backoff and the
    /// crash-park rule). Handles are `Arc`-shared with the entry, so the
    /// session stays registered after the operation completes.
    async fn session_for(&self, server: &str) -> Result<Arc<dyn McpSession>> {
        self.ensure_connected(server).await?;
        let entries = self.lock_entries()?;
        let entry = entries
            .get(server)
            .ok_or_else(|| ExtensionError::NotFound {
                kind: "mcp server",
                id: server.to_string(),
            })?;
        entry
            .session
            .clone()
            .ok_or_else(|| ExtensionError::Mcp(format!("mcp server {server} has no live session")))
    }

    /// Ensure a live session exists in the entry (connecting if needed).
    /// Successful connects reset the restart counter (Python clears the
    /// cooldown on success); every failure goes through `on_crash`.
    async fn ensure_connected(&self, server: &str) -> Result<()> {
        let (spec, needs_connect) = {
            let entries = self.lock_entries()?;
            let entry = entries
                .get(server)
                .ok_or_else(|| ExtensionError::NotFound {
                    kind: "mcp server",
                    id: server.to_string(),
                })?;
            if !entry.spec.enabled {
                return Err(ExtensionError::Mcp(format!(
                    "mcp server {server} is disabled"
                )));
            }
            // Live session? done.
            let live = matches!(entry.state, ServerState::Connected) && entry.session.is_some();
            if live {
                return Ok(());
            }
            match &entry.state {
                ServerState::Parked {
                    reason,
                    crash_parked: true,
                } => {
                    return Err(ExtensionError::Mcp(format!(
                        "mcp server {server} is parked ({reason}); call revive() to restart it"
                    )));
                }
                ServerState::Parked { .. } => {
                    // Idle-parked: revive on use below.
                }
                ServerState::Failed { .. } => {
                    if let Some(retry_at) = entry.next_retry_at
                        && Instant::now() < retry_at
                    {
                        return Err(ExtensionError::Mcp(format!(
                            "mcp server {server} is in restart backoff"
                        )));
                    }
                }
                _ => {}
            }
            (entry.spec.clone(), true)
        };
        if !needs_connect {
            return Ok(());
        }
        {
            let mut entries = self.lock_entries()?;
            if let Some(entry) = entries.get_mut(server) {
                entry.state = ServerState::Connecting;
            }
        }
        match self.factory.connect(&spec).await {
            Ok(session) => {
                // Discover tools eagerly so known_tools is complete and
                // list failures surface (and count) at connect time.
                let tools = match session.list_tools().await {
                    Ok(tools) => tools,
                    Err(e) => {
                        self.on_crash(server, &e.to_string());
                        return Err(e);
                    }
                };
                let mut entries = self.lock_entries()?;
                let entry = entries.get_mut(server).ok_or_else(|| {
                    ExtensionError::Mcp(format!("mcp server {server} vanished during connect"))
                })?;
                entry.session = Some(session);
                entry.state = ServerState::Connected;
                // NOTE: attempts are NOT reset here. Python clears the
                // cooldown only when the connection is proven by a first
                // successful call; resetting at connect time would let a
                // connect-ok/call-crash loop spin forever.
                entry.last_activity = Instant::now();
                entry.aliases = tools
                    .iter()
                    .map(|t| (prefixed_tool_name(server, &t.name), t.name.clone()))
                    .collect();
                entry.tools = tools;
                Ok(())
            }
            Err(e) => {
                self.on_crash(server, &e.to_string());
                Err(e)
            }
        }
    }
}

/// Light schema normalization (documented subset of Python's
/// `tools/mcp/schema.py`): guarantee a root object schema by adding
/// `"type": "object"` when properties are present without a type, and
/// wrap non-object roots. Full `$defs`/nullable collapsing is deferred
/// (see crate unresolved list); malformed schemas degrade to an empty
/// object schema instead of failing registration.
pub fn normalize_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut map = map.clone();
            if !map.contains_key("type") && map.contains_key("properties") {
                map.insert("type".to_string(), json!("object"));
            }
            Value::Object(map)
        }
        _ => json!({"type": "object", "properties": {}}),
    }
}

/// [`ToolSink`] bridge over [`McpRegistry`]: discovery lists prefixed
/// tools; dispatch parses the prefix (or a clamped alias) and routes to
/// the owning server. Manually registered non-MCP specs are listed but
/// have no executor in this crate (the integrator's registry owns those);
/// dispatching one is a typed error, never a panic.
pub struct McpToolBridge {
    registry: Arc<McpRegistry>,
    manual: Mutex<HashMap<String, ExtToolSpec>>,
}

impl McpToolBridge {
    /// Bridge over an existing registry.
    pub fn new(registry: Arc<McpRegistry>) -> Self {
        Self {
            registry,
            manual: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait::async_trait]
impl ToolSink for McpToolBridge {
    fn register(&self, spec: ExtToolSpec) -> Result<()> {
        let mut manual = self
            .manual
            .lock()
            .map_err(|_| ExtensionError::Mcp("bridge lock poisoned".to_string()))?;
        manual.insert(spec.name.clone(), spec);
        Ok(())
    }

    fn list(&self) -> Vec<ExtToolSpec> {
        let mut out = self.registry.known_tools();
        if let Ok(manual) = self.manual.lock() {
            for spec in manual.values() {
                if !out.iter().any(|s| s.name == spec.name) {
                    out.push(spec.clone());
                }
            }
        }
        out
    }

    fn describe(&self, name: &str) -> Option<ExtToolSpec> {
        if let Some(spec) = self.list().into_iter().find(|s| s.name == name) {
            return Some(spec);
        }
        // Clamped alias: resolve then recompute display name match.
        let (server, raw) = self.registry.resolve_tool_name(name)?;
        let prefixed = prefixed_tool_name(&server, &raw);
        self.list().into_iter().find(|s| s.name == prefixed)
    }

    async fn dispatch(&self, call: ExtToolCall) -> Result<Value> {
        if let Some((server, raw_tool)) = self.registry.resolve_tool_name(&call.name) {
            let result = self
                .registry
                .call_tool(&server, &raw_tool, call.arguments)
                .await?;
            return Ok(json!({
                "content": result.content_text,
                "structuredContent": result.structured,
                "isError": result.is_error,
            }));
        }
        if let Ok(manual) = self.manual.lock()
            && manual.contains_key(&call.name)
        {
            return Err(ExtensionError::Mcp(format!(
                "tool {} has no executor in hermes-extensions (integrator registry owns it)",
                call.name
            )));
        }
        Err(ExtensionError::NotFound {
            kind: "tool",
            id: call.name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ExtensionError;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    /// Scripted fake session: optionally fails the next N calls.
    struct FakeSession {
        tools: Vec<McpToolInfo>,
        fail_next_calls: Arc<AtomicUsize>,
        closed: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
    }

    impl FakeSession {
        fn good() -> Arc<FakeSession> {
            Arc::new(Self {
                tools: vec![McpToolInfo {
                    name: "echo".to_string(),
                    description: Some("echo tool".to_string()),
                    input_schema: json!({"properties": {"text": {"type": "string"}}}),
                }],
                fail_next_calls: Arc::new(AtomicUsize::new(0)),
                closed: Arc::new(AtomicBool::new(false)),
                calls: Arc::new(AtomicUsize::new(0)),
            })
        }

        fn always_failing() -> Arc<FakeSession> {
            let session = Self::good();
            Arc::new(Self {
                tools: session.tools.clone(),
                fail_next_calls: Arc::new(AtomicUsize::new(usize::MAX)),
                closed: session.closed.clone(),
                calls: session.calls.clone(),
            })
        }
    }

    #[async_trait::async_trait]
    impl McpSession for FakeSession {
        async fn list_tools(&self) -> Result<Vec<McpToolInfo>> {
            Ok(self.tools.clone())
        }

        async fn call_tool(&self, name: &str, arguments: Value) -> Result<McpCallResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_next_calls.load(Ordering::SeqCst) > 0 {
                self.fail_next_calls.fetch_sub(1, Ordering::SeqCst);
                return Err(ExtensionError::Mcp("simulated crash".to_string()));
            }
            Ok(McpCallResult {
                content_text: format!(
                    "{name}:{}",
                    arguments
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                ),
                structured: None,
                is_error: false,
            })
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::SeqCst)
        }
    }

    /// Factory popping scripted outcomes; empty queue = connect error.
    struct ScriptedFactory {
        outcomes: Mutex<VecDeque<std::result::Result<Arc<dyn McpSession>, String>>>,
        connects: Arc<AtomicUsize>,
    }

    impl ScriptedFactory {
        fn new(outcomes: Vec<std::result::Result<Arc<dyn McpSession>, String>>) -> Arc<Self> {
            Arc::new(Self {
                outcomes: Mutex::new(outcomes.into()),
                connects: Arc::new(AtomicUsize::new(0)),
            })
        }
    }

    #[async_trait::async_trait]
    impl McpSessionFactory for ScriptedFactory {
        async fn connect(&self, _spec: &ServerSpec) -> Result<Arc<dyn McpSession>> {
            self.connects.fetch_add(1, Ordering::SeqCst);
            let mut queue = self.outcomes.lock().expect("script lock");
            match queue.pop_front() {
                Some(Ok(session)) => Ok(session),
                Some(Err(msg)) => Err(ExtensionError::Mcp(msg)),
                None => Err(ExtensionError::Mcp("no scripted session".to_string())),
            }
        }
    }

    fn zero_backoff_policy() -> LifecyclePolicy {
        LifecyclePolicy {
            max_restarts: 2,
            idle_park_after: Duration::from_secs(60),
            restart_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        }
    }

    fn registry_with(
        outcomes: Vec<std::result::Result<Arc<dyn McpSession>, String>>,
    ) -> (Arc<McpRegistry>, Arc<ScriptedFactory>) {
        let factory = ScriptedFactory::new(outcomes);
        let registry = Arc::new(McpRegistry::new(factory.clone(), zero_backoff_policy()));
        (registry, factory)
    }

    #[tokio::test]
    async fn connect_all_discovers_prefixed_tools_and_bridge_dispatches() {
        let (registry, _factory) = registry_with(vec![Ok(FakeSession::good())]);
        registry
            .add_server(ServerSpec::new("fake", "fake-cmd"))
            .unwrap();
        let failures = registry.connect_all().await;
        assert!(failures.is_empty(), "unexpected failures: {failures:?}");
        assert_eq!(registry.state("fake").unwrap(), ServerState::Connected);

        let known = registry.known_tools();
        assert_eq!(known.len(), 1);
        assert_eq!(known[0].name, "mcp__fake__echo");
        // Schema normalization added the root type.
        assert_eq!(
            known[0].parameters.get("type").and_then(Value::as_str),
            Some("object")
        );

        let bridge = McpToolBridge::new(registry.clone());
        assert!(bridge.describe("mcp__fake__echo").is_some());
        let out = bridge
            .dispatch(ExtToolCall {
                name: "mcp__fake__echo".to_string(),
                arguments: json!({"text": "hi"}),
            })
            .await
            .expect("bridge dispatch");
        assert_eq!(out.get("content").and_then(Value::as_str), Some("echo:hi"));

        let missing = bridge
            .dispatch(ExtToolCall {
                name: "mcp__fake__nope".to_string(),
                arguments: json!({}),
            })
            .await;
        // Routed to server (split name) but fake session still answers;
        // unknown non-prefixed names are NotFound instead.
        let _ = missing;
        let unknown = bridge
            .dispatch(ExtToolCall {
                name: "not_a_tool".to_string(),
                arguments: json!({}),
            })
            .await;
        assert!(matches!(
            unknown,
            Err(ExtensionError::NotFound { kind: "tool", .. })
        ));
    }

    #[tokio::test]
    async fn lazy_server_connects_on_first_use() {
        let (registry, factory) = registry_with(vec![Ok(FakeSession::good())]);
        let mut spec = ServerSpec::new("lazyfake", "fake-cmd");
        spec.lazy = true;
        registry.add_server(spec).unwrap();
        let failures = registry.connect_all().await;
        assert!(failures.is_empty());
        assert_eq!(factory.connects.load(Ordering::SeqCst), 0);
        assert_eq!(
            registry.state("lazyfake").unwrap(),
            ServerState::Disconnected
        );
        let tools = registry.list_tools("lazyfake").await.expect("lazy list");
        assert_eq!(tools.len(), 1);
        assert_eq!(factory.connects.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn crash_loop_parks_after_bounded_restarts_then_revives() {
        let outcomes: Vec<std::result::Result<Arc<dyn McpSession>, String>> = vec![
            Ok(FakeSession::always_failing()),
            Ok(FakeSession::always_failing()),
            Ok(FakeSession::always_failing()),
            Ok(FakeSession::always_failing()),
            Ok(FakeSession::good()),
        ];
        let (registry, _factory) = registry_with(outcomes);
        registry
            .add_server(ServerSpec::new("crashy", "fake-cmd"))
            .unwrap();

        // Each call crashes, recycles once, crashes again: bounded.
        for _ in 0..3 {
            let _ = registry
                .call_tool("crashy", "echo", json!({"text": "x"}))
                .await;
        }
        match registry.state("crashy").unwrap() {
            ServerState::Parked {
                crash_parked: true,
                reason,
            } => assert!(reason.contains("crash loop"), "reason: {reason}"),
            other => panic!("expected crash-parked, got {other:?}"),
        }

        // Calls against a crash-parked server fail fast with guidance.
        let err = registry
            .call_tool("crashy", "echo", json!({"text": "x"}))
            .await
            .expect_err("parked server must refuse");
        assert!(err.to_string().contains("revive"), "err: {err}");

        // Explicit revive resets the budget and reconnects (good session).
        registry.revive("crashy").await.expect("revive");
        let result = registry
            .call_tool("crashy", "echo", json!({"text": "back"}))
            .await
            .expect("call after revive");
        assert_eq!(result.content_text, "echo:back");
        assert_eq!(registry.state("crashy").unwrap(), ServerState::Connected);
    }

    #[tokio::test]
    async fn idle_park_then_revive_on_use() {
        let (registry, factory) =
            registry_with(vec![Ok(FakeSession::good()), Ok(FakeSession::good())]);
        registry
            .add_server(ServerSpec::new("idlefake", "fake-cmd"))
            .unwrap();
        registry.connect_all().await;
        assert_eq!(registry.state("idlefake").unwrap(), ServerState::Connected);

        let parked = registry
            .park_idle_at(Instant::now() + Duration::from_secs(3600))
            .unwrap();
        assert_eq!(parked, vec!["idlefake".to_string()]);
        match registry.state("idlefake").unwrap() {
            ServerState::Parked {
                crash_parked: false,
                ..
            } => {}
            other => panic!("expected idle park, got {other:?}"),
        }

        // Idle-parked revives on next use without explicit revive().
        let tools = registry.list_tools("idlefake").await.expect("revived list");
        assert_eq!(tools.len(), 1);
        assert_eq!(factory.connects.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn connect_failure_counts_toward_bounded_restarts() {
        let outcomes: Vec<std::result::Result<Arc<dyn McpSession>, String>> =
            (0..4).map(|_| Err("spawn failed".to_string())).collect();
        let (registry, _factory) = registry_with(outcomes);
        registry
            .add_server(ServerSpec::new("dead", "no-such-cmd"))
            .unwrap();
        for _ in 0..3 {
            let _ = registry.list_tools("dead").await;
        }
        match registry.state("dead").unwrap() {
            ServerState::Parked {
                crash_parked: true, ..
            } => {}
            ServerState::Failed { .. } => {}
            other => panic!("expected Failed/Parked after failures, got {other:?}"),
        }
        // Drain remaining attempts; must end crash-parked, never loop.
        for _ in 0..4 {
            let _ = registry.list_tools("dead").await;
        }
        match registry.state("dead").unwrap() {
            ServerState::Parked {
                crash_parked: true, ..
            } => {}
            other => panic!("expected crash-parked, got {other:?}"),
        }
    }

    #[test]
    fn prefixed_name_clamps_at_64_with_hash_suffix() {
        let long_tool = "t".repeat(80);
        let name = prefixed_tool_name("server", &long_tool);
        assert_eq!(name.chars().count(), 64);
        assert!(name.starts_with("mcp__server__tt"));
        // Short names are untouched and round-trip.
        let short = prefixed_tool_name("srv", "echo");
        assert_eq!(short, "mcp__srv__echo");
        assert_eq!(
            split_prefixed_name(&short),
            Some(("srv".to_string(), "echo".to_string()))
        );
        assert_eq!(split_prefixed_name("echo"), None);
    }

    #[test]
    fn normalize_schema_repairs_roots() {
        assert_eq!(
            normalize_schema(&json!({"properties": {}}))
                .get("type")
                .and_then(Value::as_str),
            Some("object")
        );
        assert_eq!(
            normalize_schema(&json!("junk")),
            json!({"type": "object", "properties": {}})
        );
        let typed = json!({"type": "object", "properties": {"a": {}}});
        assert_eq!(normalize_schema(&typed), typed);
    }

    #[test]
    fn spec_validation_rejects_bad_names_and_empty_commands() {
        assert!(ServerSpec::new("", "cmd").validate().is_err());
        assert!(ServerSpec::new("a__b", "cmd").validate().is_err());
        assert!(ServerSpec::new("ok", "").validate().is_err());
        assert!(ServerSpec::new("ok", "cmd").validate().is_ok());
    }
}
