//! Tool registry and dispatch pipeline.
//!
//! Implements [`hermes_contracts::ToolRegistry`]. The dispatch order is
//! frozen from Python `tools/calls.py` `handle_function_call` (Wave 1
//! subset): canonicalize legacy alias → coerce args against the registered
//! schema → unknown-tool error result → required/unknown arg checks →
//! execute (handler panics contained) → `{content, is_error}` envelope.
//! Python's hosted-scope refusal, bridge tools, middleware, hooks and
//! approval guards sit in that pipeline upstream of execution in the full
//! port; they are Wave 2 work and deliberately absent here.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use hermes_contracts::{ContractsError, ContractsResult, ToolCall, ToolRegistry, ToolSpec};
use serde_json::{Map, Value};

use crate::coerce::coerce_tool_args;

/// Future returned by a registered tool handler.
pub type HandlerFuture = Pin<Box<dyn Future<Output = Result<Value, Value>> + Send>>;

/// A tool handler: coerced arguments in, handler payload out.
///
/// `Ok(payload)` is the Python-style result dict (an `error` key marks
/// failure); `Err(payload)` is a handler-reported failure the dispatcher
/// envelopes the same way. Handlers should return, not panic — panics are
/// contained and turned into error results, but they are bugs.
pub type ToolHandler = Arc<dyn Fn(Value) -> HandlerFuture + Send + Sync>;

/// Wrap a plain async closure as a [`ToolHandler`].
pub fn handler_fn<F, Fut>(f: F) -> ToolHandler
where
    F: Fn(Value) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value, Value>> + Send + 'static,
{
    Arc::new(move |args: Value| Box::pin(f(args)))
}

pub(crate) struct RegisteredTool {
    spec: ToolSpec,
    handler: Option<ToolHandler>,
    /// Whether calls to this tool may run inside a parallel segment
    /// (Python `_PARALLEL_SAFE_TOOLS` membership). Default `false`: tools
    /// are sequential barriers unless registration says otherwise.
    parallel_safe: bool,
}

/// Registration metadata beyond the contracts [`ToolSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegistrationOptions {
    /// Admit this tool to parallel execution segments (see
    /// [`HermesToolRegistry::is_parallel_safe`]).
    pub parallel_safe: bool,
}

/// In-memory [`ToolRegistry`] with handlers bound at registration.
///
/// The contracts trait's `register` carries no handler (the trait is the
/// cycle-free shape shared with the agent loop); use
/// [`HermesToolRegistry::register_with_handler`] to bind the callable.
/// Binding a handler to an already-registered name is refused with
/// [`ContractsError::InvalidInput`] and never silently replaces the
/// existing tool: a shadowed earlier registration is a wiring bug the
/// caller must see, not absorb. The trait `register` keeps the
/// contracts trait's register-(or-replace) spec semantics (its
/// handler, when one is bound, is preserved); production builders
/// register through the handler path, so duplicate builder tools
/// surface as errors at build time instead of shadowing.
pub struct HermesToolRegistry {
    tools: Arc<RwLock<HashMap<String, RegisteredTool>>>,
    base_dir: PathBuf,
    /// Caller-provided result-spill configuration applied by the batch
    /// executors (`execute_concurrent` / `execute_segmented` /
    /// `execute_sequential`). `None` (the default) keeps every result
    /// inline, matching Wave 1. Direct `dispatch` never spills — in
    /// Python the spill happens at executor commit, not in the registry.
    spill_config: Option<crate::spill::SpillConfig>,
}

impl Default for HermesToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HermesToolRegistry {
    /// An empty registry resolving relative tool paths under the process
    /// current directory.
    pub fn new() -> Self {
        let base_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::with_base_dir(base_dir)
    }

    /// An empty registry resolving relative tool paths under `base_dir`.
    pub fn with_base_dir(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            tools: Arc::new(RwLock::new(HashMap::new())),
            base_dir: base_dir.into(),
            spill_config: None,
        }
    }

    /// Attach a result-spill configuration (caller-provided spill
    /// directory, conventionally `<profile>/tool-spills`). Applied by
    /// the batch executors; `None` disables spilling.
    pub fn with_spill_config(mut self, spill_config: Option<crate::spill::SpillConfig>) -> Self {
        self.spill_config = spill_config;
        self
    }

    /// The registry's spill configuration, if any.
    pub fn spill_config(&self) -> Option<&crate::spill::SpillConfig> {
        self.spill_config.as_ref()
    }

    /// Effective spill config for one batch: the per-call override when
    /// present, otherwise the registry's.
    pub(crate) fn effective_spill(
        &self,
        override_config: Option<crate::spill::SpillConfig>,
    ) -> Option<crate::spill::SpillConfig> {
        override_config.or_else(|| self.spill_config.clone())
    }

    /// Directory that relative paths (currently `read_file`'s) resolve under.
    pub fn base_dir(&self) -> &std::path::Path {
        &self.base_dir
    }

    /// Register a tool together with its handler.
    ///
    /// Registering a name that is already taken returns
    /// [`ContractsError::InvalidInput`] and leaves the existing
    /// registration untouched — duplicate registration is a wiring
    /// bug (for example two sanitized MCP names colliding), and
    /// silently replacing the earlier tool would hide it.
    pub fn register_with_handler(
        &self,
        spec: ToolSpec,
        handler: ToolHandler,
    ) -> ContractsResult<()> {
        self.register_with_handler_opts(spec, handler, RegistrationOptions::default())
    }

    /// Register a tool with explicit [`RegistrationOptions`]
    /// (currently the `parallel_safe` segment-planner flag).
    /// Duplicate names are refused as in
    /// [`Self::register_with_handler`].
    pub fn register_with_handler_opts(
        &self,
        spec: ToolSpec,
        handler: ToolHandler,
        options: RegistrationOptions,
    ) -> ContractsResult<()> {
        let spec = validate_and_normalize_spec(spec)?;
        let mut tools = self.tools.write().map_err(poisoned)?;
        if tools.contains_key(&spec.name) {
            return Err(ContractsError::InvalidInput(format!(
                "tool '{}' is already registered; duplicate registration refused",
                spec.name
            )));
        }
        tools.insert(
            spec.name.clone(),
            RegisteredTool {
                spec,
                handler: Some(handler),
                parallel_safe: options.parallel_safe,
            },
        );
        Ok(())
    }

    /// Shared handle to the live tool map, for handlers that must
    /// register further tools after registration returns (lazy MCP
    /// discovery registers a server's real tools on first use).
    /// Writes through the handle take the same lock and the same
    /// duplicate/collision rules as [`Self::register_with_handler`];
    /// see [`register_many_atomic`]. Weak form of the handle: an
    /// `Arc` clone inside a handler stored in the map itself would cycle
    /// (map → handler → map) and keep the map — and everything it
    /// owns — alive after the registry is dropped. Handlers hold
    /// the weak form and upgrade per use; dispatch only runs while
    /// the registry is alive, so the upgrade succeeds then.
    pub(crate) fn shared_tools_weak(
        &self,
    ) -> std::sync::Weak<RwLock<HashMap<String, RegisteredTool>>> {
        Arc::downgrade(&self.tools)
    }

    /// Whether `name` (legacy aliases canonicalized) registered as
    /// parallel-safe. Unknown tools are not parallel-safe. The executor's
    /// never-parallel set (`clarify`, `manage_connections`, …) overrides
    /// this flag at planning time.
    pub fn is_parallel_safe(&self, name: &str) -> bool {
        let canonical = canonical_name(name);
        let Ok(tools) = self.tools.read() else {
            return false;
        };
        tools.get(canonical).is_some_and(|tool| tool.parallel_safe)
    }

    /// Flip the parallel-safe flag of an existing registration. Returns
    /// `false` when no tool is registered under that (canonical) name.
    pub fn set_parallel_safe(&self, name: &str, parallel_safe: bool) -> bool {
        let canonical = canonical_name(name).to_string();
        let Ok(mut tools) = self.tools.write() else {
            return false;
        };
        match tools.get_mut(&canonical) {
            Some(tool) => {
                tool.parallel_safe = parallel_safe;
                true
            }
            None => false,
        }
    }

    fn snapshot(&self, name: &str) -> Option<(ToolSpec, Option<ToolHandler>)> {
        let tools = self.tools.read().ok()?;
        tools
            .get(name)
            .map(|tool| (tool.spec.clone(), tool.handler.clone()))
    }

    /// OpenAI-format tool definitions for every registered tool, sorted by
    /// name — the shape Python `registry.get_definitions` builds
    /// (`{"type": "function", "function": {name, description, parameters}}`).
    /// No `check_fn` gating exists in Wave 1.
    pub fn definitions(&self) -> Vec<Value> {
        self.list()
            .iter()
            .map(|spec| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                })
            })
            .collect()
    }

    /// Like [`Self::definitions`] restricted to `names`, in name order.
    pub fn definitions_for(&self, names: &[&str]) -> Vec<Value> {
        let wanted: std::collections::HashSet<&str> = names.iter().copied().collect();
        let mut definitions = self.definitions();
        definitions.retain(|definition| {
            definition["function"]["name"]
                .as_str()
                .is_some_and(|name| wanted.contains(name))
        });
        definitions
    }

    /// Execute `calls` strictly in order, one at a time, collecting one
    /// result envelope per call (persist-before-execute is the caller's
    /// job via `SessionPort`). The registry's spill configuration, when
    /// set, applies at the same commit point as the Wave 2 executors.
    pub async fn execute_sequential(&self, calls: Vec<ToolCall>) -> Vec<Value> {
        let options =
            crate::executor::ExecutorOptions::default().with_spill(self.effective_spill(None));
        crate::executor::run_sequential(self, calls, &options).await
    }
}

/// Execute `calls` against any [`ToolRegistry`] strictly in order.
pub async fn execute_sequential(registry: &dyn ToolRegistry, calls: Vec<ToolCall>) -> Vec<Value> {
    let mut results = Vec::with_capacity(calls.len());
    for call in calls {
        // This crate's dispatch never returns `Err` (tool failures are
        // error envelopes, as in Python); a foreign impl that does is
        // enveloped here rather than dropping the rest of the batch.
        let envelope = match registry.dispatch(call).await {
            Ok(value) => value,
            Err(error) => error_envelope(error.to_string()),
        };
        results.push(envelope);
    }
    results
}

fn poisoned<T>(_: T) -> ContractsError {
    ContractsError::Backend("tool registry lock poisoned".to_string())
}

/// Insert a batch of tools into `tools_map` atomically: every spec
/// is validated and every name is checked against both the batch
/// itself and the current map before anything is inserted. Any
/// collision (duplicate within the batch, or a name already
/// registered) refuses the whole batch with
/// [`ContractsError::InvalidInput`] listing the colliding names —
/// a partial registration would leave a toolset half-wired.
pub(crate) fn register_many_atomic(
    tools_map: &Arc<RwLock<HashMap<String, RegisteredTool>>>,
    items: Vec<(ToolSpec, ToolHandler, RegistrationOptions)>,
) -> ContractsResult<()> {
    let mut validated: Vec<(ToolSpec, ToolHandler, RegistrationOptions)> =
        Vec::with_capacity(items.len());
    for (spec, handler, options) in items {
        validated.push((validate_and_normalize_spec(spec)?, handler, options));
    }
    let mut tools = tools_map.write().map_err(poisoned)?;
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut collisions: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (spec, _, _) in &validated {
        if !seen.insert(spec.name.as_str()) || tools.contains_key(&spec.name) {
            collisions.insert(spec.name.clone());
        }
    }
    if !collisions.is_empty() {
        return Err(ContractsError::InvalidInput(format!(
            "tool name collision(s): {}; no tools from this batch were registered",
            collisions.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }
    for (spec, handler, options) in validated {
        tools.insert(
            spec.name.clone(),
            RegisteredTool {
                spec,
                handler: Some(handler),
                parallel_safe: options.parallel_safe,
            },
        );
    }
    Ok(())
}

/// Atomically replace the entries named in `owned` with `items`
/// inside `tools_map`: the owned entries are removed and the new
/// batch inserted under the one write lock, so concurrent readers
/// see the prior catalogue whole or the new one whole, never a
/// mixture. Every spec is validated and duplicate batch names are
/// detected before the lock is taken; a batch name that is already
/// registered under a name outside `owned` (another owner's tool,
/// or a retained placeholder) refuses the whole replacement with
/// [`ContractsError::InvalidInput`] listing the colliding names,
/// leaving the map untouched. Callers build `items` (including
/// any network-bound listing) before calling, so no I/O happens
/// under the lock.
pub(crate) fn replace_owned_atomic(
    tools_map: &Arc<RwLock<HashMap<String, RegisteredTool>>>,
    owned: &HashSet<String>,
    items: Vec<(ToolSpec, ToolHandler, RegistrationOptions)>,
) -> ContractsResult<()> {
    let mut validated: Vec<(ToolSpec, ToolHandler, RegistrationOptions)> =
        Vec::with_capacity(items.len());
    for (spec, handler, options) in items {
        validated.push((validate_and_normalize_spec(spec)?, handler, options));
    }
    let mut collisions: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (spec, _, _) in &validated {
        if !seen.insert(spec.name.as_str()) {
            collisions.insert(spec.name.clone());
        }
    }
    let mut tools = tools_map.write().map_err(poisoned)?;
    for (spec, _, _) in &validated {
        if tools.contains_key(&spec.name) && !owned.contains(&spec.name) {
            collisions.insert(spec.name.clone());
        }
    }
    if !collisions.is_empty() {
        return Err(ContractsError::InvalidInput(format!(
            "tool name collision(s): {}; no tools were replaced",
            collisions.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }
    for name in owned {
        tools.remove(name);
    }
    for (spec, handler, options) in validated {
        tools.insert(
            spec.name.clone(),
            RegisteredTool {
                spec,
                handler: Some(handler),
                parallel_safe: options.parallel_safe,
            },
        );
    }
    Ok(())
}

/// Validate a spec at registration, mirroring Python `register`: the name
/// must be non-empty and `parameters` must be a JSON Schema object.
/// A missing (`null`) parameters value normalizes to an empty object
/// schema, as Python's sanitizer does at serve time.
fn validate_and_normalize_spec(mut spec: ToolSpec) -> ContractsResult<ToolSpec> {
    if spec.name.trim().is_empty() {
        return Err(ContractsError::InvalidInput(
            "tool name must not be empty".to_string(),
        ));
    }
    match &spec.parameters {
        Value::Null => {
            spec.parameters = serde_json::json!({
                "type": "object",
                "properties": {},
                "required": [],
            });
        }
        Value::Object(_) => {}
        other => {
            return Err(ContractsError::InvalidInput(format!(
                "Tool {:?}: schema['parameters'] must be an object (JSON Schema dict), got {}",
                spec.name,
                json_kind(other)
            )));
        }
    }
    Ok(spec)
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Legacy dispatch aliases (Python `_LEGACY_TOOL_ALIASES` in `calls.py`).
/// Only the Wave 1 file tool exists so far; the map grows with Wave 2
/// tools. Dispatch canonicalizes before schema lookup and execution;
/// `describe`/`list` stay exact-name, as in Python's registry.
pub(crate) fn canonical_name(name: &str) -> &str {
    match name {
        "file_read" => "read_file",
        other => other,
    }
}

/// `{"error": msg, "content": msg, "is_error": true}` — the Python
/// `tool_error` shape plus this crate's envelope keys.
pub(crate) fn error_envelope(message: String) -> Value {
    serde_json::json!({"error": message.clone(), "content": message, "is_error": true})
}

/// Wrap a handler outcome in the `{content, is_error}` envelope.
///
/// Subset of Python's `tool_result`/`tool_error` + `ReadResult.to_dict`
/// contract: an object payload is hoisted (its keys become siblings of
/// `is_error`), an `error` key marks failure and doubles as `content`
/// when the payload has none, and a non-object payload becomes `content`.
fn envelope(outcome: Result<Value, Value>) -> Value {
    match outcome {
        Ok(payload) => {
            let is_error = payload_is_error(&payload);
            envelope_payload(payload, is_error)
        }
        Err(payload) => envelope_payload(payload, true),
    }
}

fn payload_is_error(payload: &Value) -> bool {
    payload
        .get("error")
        .is_some_and(|error| !error.is_null() && error != &Value::Bool(false))
}

/// Whether a dispatched tool result value reports failure: either
/// the envelope's `is_error: true` flag or a raw payload-level
/// `error` key (inner registries that do not envelope). Wrapper
/// registries recording per-tool success evidence use this so an
/// unknown-tool or argument-error envelope — an `Ok` value the
/// registry pipeline deliberately returns instead of `Err` —
/// never counts as successful work.
pub fn tool_result_is_error(payload: &Value) -> bool {
    payload.get("is_error").and_then(Value::as_bool) == Some(true) || payload_is_error(payload)
}

fn envelope_payload(payload: Value, is_error: bool) -> Value {
    let Value::Object(mut map) = payload else {
        return serde_json::json!({"content": payload, "is_error": is_error});
    };
    if is_error {
        if !map.contains_key("content") {
            let content = map.get("error").cloned().unwrap_or(Value::Null);
            map.insert("content".to_string(), content);
        }
        map.insert("is_error".to_string(), Value::Bool(true));
        return Value::Object(map);
    }
    if map.contains_key("content") {
        map.insert("is_error".to_string(), Value::Bool(false));
        Value::Object(map)
    } else {
        serde_json::json!({"content": Value::Object(map), "is_error": false})
    }
}

/// Port of the closed-schema subset of Python `arg_validation`: when the
/// registered parameters enumerate the arguments (non-empty `properties`,
/// no open root keywords, `additionalProperties` not truthy), missing
/// required names refuse the call and undeclared names are collected for
/// the `_warning` stamp. Compat/self-checked args and third-party
/// open-schema handling arrive with Wave 2 toolsets.
struct ArgCheck {
    refusal: Option<String>,
    unknown: Vec<String>,
    valid: String,
}

fn check_args(spec: &ToolSpec, args: &Map<String, Value>) -> ArgCheck {
    let empty = || ArgCheck {
        refusal: None,
        unknown: Vec::new(),
        valid: String::new(),
    };
    let params = &spec.parameters;
    let Some(properties) = params.get("properties").and_then(Value::as_object) else {
        return empty();
    };
    if properties.is_empty() {
        return empty();
    }
    if params
        .get("additionalProperties")
        .is_some_and(|v| !(v.is_null() || *v == Value::Bool(false)))
    {
        return empty();
    }
    for keyword in ["anyOf", "oneOf", "allOf", "$ref", "patternProperties"] {
        if params.get(keyword).is_some() {
            return empty();
        }
    }
    let valid = properties.keys().cloned().collect::<Vec<_>>().join(", ");
    let unknown: Vec<String> = args
        .keys()
        .filter(|key| !properties.contains_key(*key))
        .cloned()
        .collect();
    let required: Vec<String> = params
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let missing: Vec<String> = required
        .iter()
        .filter(|name| !args.contains_key(*name))
        .cloned()
        .collect();
    if missing.is_empty() {
        return ArgCheck {
            refusal: None,
            unknown,
            valid,
        };
    }
    let named: Vec<String> = missing
        .iter()
        .map(|key| {
            let choices = properties
                .get(key)
                .and_then(|prop| prop.get("enum"))
                .and_then(Value::as_array);
            match choices {
                Some(choices) if !choices.is_empty() => {
                    let joined = choices
                        .iter()
                        .map(|choice| match choice {
                            Value::String(text) => text.clone(),
                            other => other.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{key} (one of: {joined})")
                }
                _ => key.clone(),
            }
        })
        .collect();
    ArgCheck {
        refusal: Some(format!(
            "{} is missing required argument(s): {}. The tool was NOT invoked. Valid parameters: {}.",
            spec.name,
            named.join(", "),
            valid
        )),
        unknown: Vec::new(),
        valid,
    }
}

/// Stamp the Python `_warning` for undeclared arguments onto an object
/// envelope (appending to a handler's own string warning, once).
fn stamp_unknown_warning(envelope_value: &mut Value, spec_name: &str, check: &ArgCheck) {
    if check.unknown.is_empty() {
        return;
    }
    let Value::Object(map) = envelope_value else {
        return;
    };
    let warning = format!(
        "{}: not a parameter of {} and was probably ignored. Valid parameters: {}.",
        check.unknown.join(", "),
        spec_name,
        check.valid
    );
    match map.get("_warning").cloned() {
        Some(Value::String(previous)) => {
            if !previous.contains(&warning) {
                map.insert(
                    "_warning".to_string(),
                    Value::String(format!("{previous}\n{warning}")),
                );
            }
        }
        Some(_) => {}
        None => {
            map.insert("_warning".to_string(), Value::String(warning));
        }
    }
}

#[async_trait::async_trait]
impl ToolRegistry for HermesToolRegistry {
    /// Register (or replace) a spec, preserving any handler already bound
    /// under that name — the contracts trait's register-(or-replace)
    /// semantics. Use `register_with_handler` to bind a callable;
    /// that path refuses duplicates (see `register_with_handler_opts`).
    fn register(&self, spec: ToolSpec) -> ContractsResult<()> {
        let spec = validate_and_normalize_spec(spec)?;
        let mut tools = self.tools.write().map_err(poisoned)?;
        let (handler, parallel_safe) = match tools.get(&spec.name) {
            Some(existing) => (existing.handler.clone(), existing.parallel_safe),
            None => (None, false),
        };
        tools.insert(
            spec.name.clone(),
            RegisteredTool {
                spec,
                handler,
                parallel_safe,
            },
        );
        Ok(())
    }

    /// Every registered spec, sorted by name: registration-independent
    /// order, as Python's sorted-name definitions build guarantees.
    fn list(&self) -> Vec<ToolSpec> {
        let Ok(tools) = self.tools.read() else {
            return Vec::new();
        };
        let mut specs: Vec<ToolSpec> = tools.values().map(|tool| tool.spec.clone()).collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    /// Exact-name lookup (legacy aliases resolve at dispatch, not here).
    fn describe(&self, name: &str) -> Option<ToolSpec> {
        self.snapshot(name).map(|(spec, _)| spec)
    }

    /// Dispatch order (frozen): canonicalize alias → reset non-object
    /// args to `{}` → coerce against the registered schema → unknown
    /// tool error result → arg checks → execute (panics contained) →
    /// envelope. Tool failures are `Ok` error envelopes, never `Err` and
    /// never panics, matching Python `registry.dispatch` returning
    /// `tool_error(...)`. This deviates from the contracts doc comment
    /// suggesting `Err(NotFound)` for unknown tools; the Wave 1 package
    /// contract (error JSON value) wins and the agent loop consumes
    /// envelopes uniformly.
    async fn dispatch(&self, call: ToolCall) -> ContractsResult<Value> {
        use futures::FutureExt;
        let name = canonical_name(&call.name).to_string();
        let snapshot = self.snapshot(&name);
        let mut args = if call.arguments.is_object() {
            call.arguments
        } else {
            serde_json::json!({})
        };
        if let Some((spec, _)) = &snapshot {
            args = coerce_tool_args(&spec.parameters, args);
        }
        let Some((spec, handler)) = snapshot else {
            return Ok(error_envelope(format!("Unknown tool: {name}")));
        };
        let Some(object) = args.as_object().cloned() else {
            // Unreachable: non-object args were reset to `{}` above and
            // coercion preserves object-ness.
            return Ok(error_envelope(
                "tool arguments must be an object".to_string(),
            ));
        };
        let check = check_args(&spec, &object);
        if let Some(refusal) = check.refusal {
            return Ok(error_envelope(refusal));
        }
        let Some(handler) = handler else {
            return Ok(error_envelope(format!(
                "Tool '{name}' has no handler registered"
            )));
        };
        let outcome = std::panic::AssertUnwindSafe(handler(args))
            .catch_unwind()
            .await;
        let mut result = match outcome {
            Ok(handler_result) => envelope(handler_result),
            Err(panic) => {
                let message = panic_message(&panic);
                error_envelope(format!("Tool execution failed: {message}"))
            }
        };
        stamp_unknown_warning(&mut result, &spec.name, &check);
        Ok(result)
    }
}

pub(crate) fn panic_message(panic: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = panic.downcast_ref::<&str>() {
        (*text).to_string()
    } else if let Some(text) = panic.downcast_ref::<String>() {
        text.clone()
    } else {
        "unknown panic".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            description: format!("tool {name}"),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            }),
        }
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        use std::task::{Context, Poll, Waker};
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut future = Box::pin(future);
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("test future must not pend"),
        }
    }

    #[test]
    fn list_is_sorted_regardless_of_registration_order() {
        let registry = HermesToolRegistry::new();
        for name in ["zeta", "alpha", "mid"] {
            registry.register(spec(name)).unwrap();
        }
        let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
        assert_eq!(names, ["alpha", "mid", "zeta"]);
    }

    #[test]
    fn register_validation() {
        let registry = HermesToolRegistry::new();
        let mut empty = spec("x");
        empty.name = "  ".to_string();
        assert!(matches!(
            registry.register(empty),
            Err(ContractsError::InvalidInput(_))
        ));
        let mut bad_params = spec("x");
        bad_params.parameters = json!(["not", "an", "object"]);
        let err = registry.register(bad_params).unwrap_err();
        assert!(err.to_string().contains("must be an object"), "{err}");
    }

    #[test]
    fn duplicate_registration_is_refused_and_original_preserved() {
        let registry = HermesToolRegistry::new();
        let handler = || handler_fn(|_args: Value| async move { Ok(json!({"content": "ran"})) });
        registry
            .register_with_handler(spec("dup"), handler())
            .expect("first registration");
        let err = registry
            .register_with_handler(spec("dup"), handler())
            .expect_err("duplicate registration must be refused");
        assert!(
            matches!(err, ContractsError::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains("dup"),
            "error names the tool: {err}"
        );
        // The original registration is untouched, not replaced.
        assert_eq!(
            registry.describe("dup").expect("spec").description,
            "tool dup"
        );
        registry
            .register(spec("fresh"))
            .expect("new name registers");
    }

    #[test]
    fn envelope_shapes() {
        // Object with content hoists; non-object wraps; error marks failure.
        assert_eq!(
            envelope(Ok(json!({"content": "hi", "extra": 1}))),
            json!({"content": "hi", "extra": 1, "is_error": false})
        );
        assert_eq!(
            envelope(Ok(json!("plain"))),
            json!({"content": "plain", "is_error": false})
        );
        assert_eq!(
            envelope(Ok(json!({"error": "boom", "code": 3}))),
            json!({"error": "boom", "code": 3, "content": "boom", "is_error": true})
        );
        assert_eq!(
            envelope(Err(json!("bad"))),
            json!({"content": "bad", "is_error": true})
        );
    }

    #[test]
    fn unknown_tool_is_error_result_not_err() {
        let registry = HermesToolRegistry::new();
        let out = block_on(registry.dispatch(ToolCall {
            name: "nope".to_string(),
            arguments: json!({}),
        }))
        .unwrap();
        assert_eq!(out["is_error"], json!(true));
        assert_eq!(out["error"], json!("Unknown tool: nope"));
    }

    #[test]
    fn missing_required_refuses_without_invoking() {
        let registry = HermesToolRegistry::new();
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = called.clone();
        registry
            .register_with_handler(
                spec("probe"),
                handler_fn(move |_args| {
                    let flag = flag.clone();
                    async move {
                        flag.store(true, std::sync::atomic::Ordering::SeqCst);
                        Ok(json!({"content": "ran"}))
                    }
                }),
            )
            .unwrap();
        let out = block_on(registry.dispatch(ToolCall {
            name: "probe".to_string(),
            arguments: json!({}),
        }))
        .unwrap();
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(out["is_error"], json!(true));
        assert!(out["error"].as_str().unwrap().contains("NOT invoked"));
    }
}
