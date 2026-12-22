//! Local MCP connections backend (plan 08 C5): the profile-bound
//! [`LocalMcpConnections`] implementation behind
//! `manage_connections` `enable`/`authorize`, ported from
//! upstream `tools/connectors/mcp.py` (`validate_mcp_names`,
//! `_McpBackend.enable`, `_do_enable`, `_no_card_result`).
//!
//! Enable checks every name against this profile's merged
//! `mcp_servers` config, then — under the shared config write
//! lock, on a blocking worker so the async handler never stalls
//! an executor thread — re-reads the writable YAML, flips each
//! stanza to `enabled: true` (the legacy `disabled` key removed;
//! an inherited stanza is copied in alone), validates the emitted
//! document, and atomically writes it. The lock is released
//! before any discovery: enabled servers register idempotently
//! in the scoped registry and are discovered through their
//! admitted proxy, whose extracted tool names and budgeted
//! listing ride on each settled target. A discovery failure
//! after the flip preserves the committed config and puts the
//! reason on that target (`discovery_error`), so a later proxy
//! call retries it. Command, URL and environment always come
//! from the profile config — never from the tool call.
//!
//! The backend holds its registry weakly: the handler it
//! registers lives in that registry's tool map, so a strong
//! reference would cycle and keep the registry alive. Dispatch
//! only runs while the registry lives, so the per-call upgrade
//! succeeds on every tool path.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Weak};

use hermes_contracts::{ToolCall, ToolRegistry as _};
use hermes_tools::{HermesToolRegistry, LocalMcpConnections};
use serde_json::{Map, Value, json};

use super::{
    ProfileConfigValues, ProfileSecrets, mcp_notice_text, mcp_server_configs,
    profile_config_values_at, profile_config_values_with_secrets_at,
};

/// Optional host approval before an interactive enable launches
/// anything (upstream `_do_enable` behind the connection card):
/// asked with the validated server names, `true` proceeds. The
/// core builder binds none (detached surfaces run at once, as
/// upstream's no-card path); interactive surfaces bind their
/// card host here.
pub(crate) type McpApprovalHook =
    Arc<dyn Fn(Vec<String>) -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

/// Exact upstream no-card note (`mcp.NO_CARD_NOTE`).
const NO_CARD_NOTE: &str = "No connection card is drawn for this turn. Show any connect_url to the user so they open it in a browser, then ask them to say when they are done. Connected targets' tools are available now through tool_describe/tool_call and are named under tools_listing. A target with discovery_error is authorized but its tools are unavailable; retry discovery with manage_connections using that target's authorize or enable action without asking for consent again. Do not re-ask on your own for skipped or timed-out targets, but a later request from the USER for that same app is not a re-ask — run it.";

/// Token budget for a discovered server's `tools_listing`
/// (upstream `operation.result` builds it at 1500).
const TOOLS_LISTING_TOKENS: usize = 1500;

/// The lazy proxy placeholder's raw tool name, as registered by
/// `HermesToolRegistry::register_mcp_tools`.
const LAZY_PROXY_RAW_NAME: &str = "call";

/// One profile's local MCP backend: its config home, the secret
/// view its merged config resolves through (when given), the
/// scoped registry its enabled servers join, and the optional
/// interactive approval hook.
pub(crate) struct ProfileMcpBackend {
    profile_home: PathBuf,
    secrets: Option<ProfileSecrets>,
    registry: Weak<HermesToolRegistry>,
    approval: Option<McpApprovalHook>,
}

impl ProfileMcpBackend {
    pub(crate) fn new(
        profile_home: PathBuf,
        secrets: Option<ProfileSecrets>,
        registry: Weak<HermesToolRegistry>,
        approval: Option<McpApprovalHook>,
    ) -> Self {
        Self {
            profile_home,
            secrets,
            registry,
            approval,
        }
    }

    /// This profile's config values through the snapshot-aware
    /// reader when a secret view was captured, else the plain
    /// profile reader.
    fn profile_values(&self) -> Option<ProfileConfigValues> {
        match &self.secrets {
            Some(secrets) => profile_config_values_with_secrets_at(&self.profile_home, secrets),
            None => profile_config_values_at(&self.profile_home),
        }
    }

    /// Port of `validate_mcp_names`: every requested name must
    /// already exist in the merged `mcp_servers` config. Returns
    /// that merged server map for stanza sourcing. An unreadable
    /// config reads as no servers configured.
    fn validate_names(
        action: &str,
        names: &[String],
        values: Option<&ProfileConfigValues>,
    ) -> Result<Map<String, Value>, String> {
        let servers: Map<String, Value> = values
            .and_then(|values| values.merged.get("mcp_servers"))
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let unknown: Vec<&String> = names
            .iter()
            .filter(|name| !servers.contains_key(name.as_str()))
            .collect();
        if unknown.is_empty() {
            return Ok(servers);
        }
        let mut configured: Vec<&str> = servers.keys().map(String::as_str).collect();
        configured.sort_unstable();
        Err(format!(
            "unknown MCP server(s) for {action}: {}. {action} works for servers \
             already in mcp_servers: {}. A new server is added by the user \
             with `hermes mcp add`.",
            unknown
                .iter()
                .map(|name| name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            if configured.is_empty() {
                "(none configured)".to_string()
            } else {
                configured.join(", ")
            }
        ))
    }

    /// The settled result payload (upstream `_no_card_result`
    /// for the detached surface): one row per target plus the
    /// no-card note.
    fn settled(targets: Vec<Value>) -> Value {
        json!({
            "status": "settled",
            "targets": targets,
            "note": NO_CARD_NOTE,
        })
    }
}

#[async_trait::async_trait]
impl LocalMcpConnections for ProfileMcpBackend {
    async fn enable(&self, names: &[String]) -> Result<Value, String> {
        let values = self.profile_values();
        let servers = Self::validate_names("enable", names, values.as_ref())?;
        if names.is_empty() {
            return Ok(Self::settled(Vec::new()));
        }

        // Optional host approval before anything launches or
        // flips (upstream `_do_enable` behind the card). A
        // refusal skips every target without writing config.
        if let Some(hook) = &self.approval
            && !hook(names.to_vec()).await
        {
            let targets = names
                .iter()
                .map(|name| {
                    json!({
                        "name": name,
                        "kind": "mcp",
                        "action": "enable",
                        "state": "skipped",
                        "detail": "",
                        "tools": [],
                    })
                })
                .collect();
            return Ok(Self::settled(targets));
        }

        // Stanza sources for the writable copy, in priority
        // order: the file's own entry (re-read under the lock),
        // then the managed overlay's stanza, then the merged
        // stanza. Only the one stanza is ever copied in.
        let stanzas: Vec<(Option<Value>, Value)> = names
            .iter()
            .map(|name| {
                let managed = values
                    .as_ref()
                    .and_then(|values| values.managed.get("mcp_servers"))
                    .and_then(|servers| servers.get(name.as_str()))
                    .cloned();
                (managed, servers[name.as_str()].clone())
            })
            .collect();
        let home = self.profile_home.clone();
        let wanted: Vec<String> = names.to_vec();
        // The lock + re-read + write run on a blocking worker:
        // the write lock can wait on a live holder, and the async
        // handler must neither stall an executor thread nor hold
        // the lock across discovery. Cancelling the enable
        // future drops this await; a write already started still
        // commits whole (it is one atomic publish).
        tokio::task::spawn_blocking(move || write_enabled_under_lock(&home, &wanted, &stanzas))
            .await
            .map_err(|error| format!("MCP enable worker failed: {error}"))??;

        let registry = self
            .registry
            .upgrade()
            .ok_or_else(|| "MCP registry is gone; cannot register enabled servers".to_string())?;
        let values_after = self.profile_values();
        let mut configs = mcp_server_configs(values_after.as_ref().map(|values| &values.merged));

        let mut targets = Vec::with_capacity(names.len());
        for name in names {
            targets.push(discover_target(&registry, &mut configs, name).await);
        }
        Ok(Self::settled(targets))
    }

    async fn authorize(&self, names: &[String]) -> Result<Value, String> {
        let values = self.profile_values();
        Self::validate_names("authorize", names, values.as_ref())?;
        // Until D5 installs MCP OAuth, authorize answers the
        // named unavailable result — the same shape C3's
        // temporary backend error used on this path.
        Err(format!(
            "MCP server(s) {}: 'authorize' is not available in this session: \
             MCP OAuth authorization is not installed yet.",
            names.join(", ")
        ))
    }
}

/// Flip every wanted server to `enabled: true` in the writable
/// profile config under the shared write lock: re-read the YAML,
/// take each stanza from the file when present (else the staged
/// inherited copy), drop the legacy `disabled` key, validate the
/// emitted document by re-parsing it, then atomically publish.
/// Nothing is written unless every stanza resolves and the
/// emitted document validates. The lock guard drops on return,
/// before the caller registers or discovers anything.
fn write_enabled_under_lock(
    profile_home: &std::path::Path,
    names: &[String],
    stanzas: &[(Option<Value>, Value)],
) -> Result<(), String> {
    let _lock = hermes_config::ConfigWriteLock::acquire(profile_home)
        .map_err(|error| format!("config write lock: {error}"))?;
    let path = profile_home.join("config.yaml");
    let mut doc: Value = match std::fs::read_to_string(&path) {
        Ok(text) if text.trim().is_empty() => json!({}),
        Ok(text) => hermes_yaml::parse_yaml_to_value(&text).map_err(|error| error.to_string())?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(error) => return Err(error.to_string()),
    };
    if doc.is_null() {
        doc = json!({});
    }
    if !doc.is_object() {
        return Err("config.yaml is not a mapping; refusing to enable MCP servers".to_string());
    }

    // Resolve every stanza before mutating anything, so one
    // vanished server refuses the whole write untouched.
    let mut resolved: Vec<(String, Map<String, Value>)> = Vec::with_capacity(names.len());
    for (name, (managed, merged)) in names.iter().zip(stanzas.iter()) {
        let stanza_value = doc
            .get("mcp_servers")
            .and_then(|servers| servers.get(name.as_str()))
            .cloned()
            .or_else(|| managed.clone())
            .unwrap_or_else(|| merged.clone());
        let Some(mut stanza) = stanza_value.as_object().cloned() else {
            return Err(format!("'{name}' is not a configured MCP server"));
        };
        stanza.insert("enabled".to_string(), json!(true));
        stanza.remove("disabled");
        resolved.push((name.clone(), stanza));
    }
    for (name, stanza) in resolved {
        let root = doc.as_object_mut().expect("document object checked above");
        let servers = root
            .entry("mcp_servers".to_string())
            .or_insert_with(|| json!({}));
        if servers.is_null() {
            *servers = json!({});
        }
        let Some(servers) = servers.as_object_mut() else {
            return Err("mcp_servers in config.yaml is not a mapping".to_string());
        };
        servers.insert(name, Value::Object(stanza));
    }

    // Validate before publishing: the emitted YAML must parse
    // back to a mapping whose flipped stanzas read enabled with
    // no legacy disabled key left.
    let yaml = hermes_yaml::emit_yaml(&doc).map_err(|error| error.to_string())?;
    let reparsed = hermes_yaml::parse_yaml_to_value(&yaml).map_err(|error| error.to_string())?;
    for name in names {
        let stanza = reparsed
            .get("mcp_servers")
            .and_then(|servers| servers.get(name.as_str()));
        let valid = matches!(stanza, Some(stanza)
            if stanza.get("enabled").and_then(Value::as_bool) == Some(true)
                && stanza.get("disabled").is_none());
        if !valid {
            return Err(format!(
                "config validation failed for MCP server '{name}'; nothing was written"
            ));
        }
    }
    hermes_config::atomic_write_config_file(&path, yaml.as_bytes())
        .map_err(|error| error.to_string())
}

/// Register one newly enabled server (idempotently) and discover
/// it through its admitted proxy, as one settled target row. A
/// registration or discovery failure keeps the committed config
/// and reports `connected` with the reason as `discovery_error`
/// and no tools, so a later proxy call retries discovery.
async fn discover_target(
    registry: &Arc<HermesToolRegistry>,
    configs: &mut [hermes_tools::McpServerConfig],
    name: &str,
) -> Value {
    let mut target = json!({
        "name": name,
        "kind": "mcp",
        "action": "enable",
        "state": "connected",
        "detail": "",
        "tools": [],
    });
    let flattened = mcp_notice_text(name);
    let Some(config) = configs
        .iter()
        .find(|config| config.name == name || config.name == flattened)
        .cloned()
    else {
        target["discovery_error"] = json!(format!("no committed MCP configuration for '{name}'"));
        return target;
    };
    let placeholder = hermes_tools::mcp_prefixed_tool_name(&config.name, LAZY_PROXY_RAW_NAME);
    if registry.describe(&placeholder).is_none()
        && let Err(error) = registry.register_mcp_tools(vec![config.clone()])
    {
        target["discovery_error"] = json!(error.to_string());
        return target;
    }
    let envelope = match registry
        .dispatch(ToolCall {
            name: placeholder.clone(),
            arguments: json!({}),
        })
        .await
    {
        Ok(envelope) => envelope,
        Err(error) => {
            target["discovery_error"] = json!(error.to_string());
            return target;
        }
    };
    if hermes_tools::tool_result_is_error(&envelope) {
        let reason = envelope
            .get("error")
            .and_then(Value::as_str)
            .or_else(|| envelope.get("content").and_then(Value::as_str))
            .unwrap_or("MCP discovery failed");
        target["discovery_error"] = json!(reason);
        return target;
    }
    let prefix = hermes_tools::mcp_prefixed_tool_name(&config.name, "");
    let tools: Vec<String> = registry
        .list()
        .into_iter()
        .map(|spec| spec.name)
        .filter(|tool| tool.starts_with(&prefix) && tool != &placeholder)
        .collect();
    target["tools"] = json!(tools);
    if !tools.is_empty() {
        let refs: Vec<&str> = tools.iter().map(String::as_str).collect();
        let definitions = registry.definitions_for(&refs);
        let entries = hermes_tools::build_catalog(&definitions);
        if let (Some(listing), _) =
            hermes_tools::build_catalog_listing(&entries, TOOLS_LISTING_TOKENS)
            && !listing.is_empty()
        {
            target["tools_listing"] = json!(listing);
        }
    }
    target
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hermes_contracts::{ToolCall, ToolRegistry as _};
    use hermes_tools::{HermesToolRegistry, LocalMcpConnections};
    use serde_json::{Value, json};

    use super::ProfileMcpBackend;

    /// Minimal fake MCP stdio server (NDJSON framing): initialize,
    /// tools/list with one `echo` tool, and tools/call echoing the
    /// `text` argument back.
    const FAKE_SERVER_SRC: &str = r#"
import json, sys
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
TOOLS = [
    {"name": "echo", "description": "Echo the text argument",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
]
while True:
    raw = sys.stdin.readline()
    if not raw:
        break
    line = raw.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except Exception:
        continue
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake", "version": "0.1"}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        params = msg.get("params") or {}
        text = ((params.get("arguments") or {}).get("text") or "")
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "content": [{"type": "text", "text": text}], "isError": False}})
"#;

    fn write_fake_script(dir: &std::path::Path) -> std::path::PathBuf {
        let script = dir.join("fake_mcp_server.py");
        std::fs::write(&script, FAKE_SERVER_SRC).expect("write fake server");
        script
    }

    /// Seed one profile whose `fake` stdio server carries only
    /// the legacy `disabled: true` flag.
    fn seed_profile(dir: &std::path::Path, script: &std::path::Path) {
        let yaml = format!(
            "mcp_servers:\n  fake:\n    command: python3\n    args:\n      - {}\n    disabled: true\n",
            script.display()
        );
        std::fs::write(dir.join("config.yaml"), yaml).expect("write profile config");
    }

    fn backend_for(
        profile_home: &std::path::Path,
        registry: &Arc<HermesToolRegistry>,
    ) -> ProfileMcpBackend {
        ProfileMcpBackend::new(
            profile_home.to_path_buf(),
            None,
            Arc::downgrade(registry),
            None,
        )
    }

    async fn dispatch(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: name.to_string(),
                arguments: args,
            })
            .await
            .expect("dispatch returns an envelope")
    }

    #[tokio::test]
    async fn enable_existing_mcp_updates_only_profile_and_lazily_discovers() {
        let script_dir = tempfile::tempdir().expect("script tempdir");
        let script = write_fake_script(script_dir.path());
        let selected = tempfile::tempdir().expect("selected profile tempdir");
        let other = tempfile::tempdir().expect("other profile tempdir");
        seed_profile(selected.path(), &script);
        seed_profile(other.path(), &script);
        let other_before =
            std::fs::read(other.path().join("config.yaml")).expect("read other profile config");

        let registry = Arc::new(HermesToolRegistry::new());
        let backend = backend_for(selected.path(), &registry);
        let result = backend
            .enable(&["fake".to_string()])
            .await
            .expect("enable of a configured server succeeds");
        assert_eq!(result["status"], json!("settled"), "{result}");
        let target = &result["targets"][0];
        assert_eq!(target["name"], json!("fake"), "{result}");
        assert_eq!(target["kind"], json!("mcp"), "{result}");
        assert_eq!(target["action"], json!("enable"), "{result}");
        assert_eq!(target["state"], json!("connected"), "{result}");
        let tools: Vec<&str> = target["tools"]
            .as_array()
            .expect("tools is an array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            tools.contains(&"mcp__fake__echo"),
            "discovered tool names in target: {tools:?}"
        );
        let listing = target["tools_listing"]
            .as_str()
            .expect("tools_listing present after discovery");
        assert!(
            listing.contains("mcp__fake__echo"),
            "tools_listing names the discovered tool: {listing}"
        );

        // Only the selected profile flipped: enabled true, the
        // legacy disabled flag gone, command/args untouched.
        let selected_yaml =
            std::fs::read_to_string(selected.path().join("config.yaml")).expect("read selected");
        let parsed = hermes_yaml::parse_yaml_to_value(&selected_yaml).expect("selected parses");
        let stanza = &parsed["mcp_servers"]["fake"];
        assert_eq!(stanza["enabled"], json!(true), "{parsed}");
        assert!(
            stanza.get("disabled").is_none(),
            "legacy disabled removed: {parsed}"
        );
        assert_eq!(stanza["command"], json!("python3"), "{parsed}");

        // The other profile's bytes are exactly as seeded.
        let other_after =
            std::fs::read(other.path().join("config.yaml")).expect("read other profile config");
        assert_eq!(other_after, other_before);

        // The proxy is live in the same registry: discovery
        // registered the real tool, and it is callable at once.
        assert!(
            registry.describe("mcp__fake__echo").is_some(),
            "echo tool discovered into the same registry"
        );
        let envelope = dispatch(&registry, "mcp__fake__echo", json!({"text": "hello"})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(false)),
            "{envelope}"
        );
        assert!(
            envelope.to_string().contains("hello"),
            "echo roundtrip through the discovered tool: {envelope}"
        );
    }

    #[tokio::test]
    async fn enable_unknown_mcp_never_writes() {
        let script_dir = tempfile::tempdir().expect("script tempdir");
        let script = write_fake_script(script_dir.path());
        let profile = tempfile::tempdir().expect("profile tempdir");
        seed_profile(profile.path(), &script);
        let before =
            std::fs::read(profile.path().join("config.yaml")).expect("read profile config");

        let registry = Arc::new(HermesToolRegistry::new());
        let backend = backend_for(profile.path(), &registry);
        let error = backend
            .enable(&["nope".to_string()])
            .await
            .expect_err("unknown server must refuse");
        assert!(
            error.contains("unknown MCP server(s) for enable: nope"),
            "{error}"
        );
        let after = std::fs::read(profile.path().join("config.yaml")).expect("read profile config");
        assert_eq!(after, before, "unknown enable must not write config bytes");
    }

    #[tokio::test]
    async fn authorize_mcp_returns_named_unavailable_until_d5() {
        let script_dir = tempfile::tempdir().expect("script tempdir");
        let script = write_fake_script(script_dir.path());
        let profile = tempfile::tempdir().expect("profile tempdir");
        seed_profile(profile.path(), &script);
        let before =
            std::fs::read(profile.path().join("config.yaml")).expect("read profile config");

        let registry = Arc::new(HermesToolRegistry::new());
        let backend = backend_for(profile.path(), &registry);
        let error = backend
            .authorize(&["fake".to_string()])
            .await
            .expect_err("authorize is unavailable until D5");
        assert!(
            error.contains("'authorize' is not available in this session"),
            "{error}"
        );
        let after = std::fs::read(profile.path().join("config.yaml")).expect("read profile config");
        assert_eq!(after, before, "authorize must not write config bytes");
    }

    #[tokio::test]
    async fn manage_connections_without_grant_refuses_hosted_but_registers_for_mcp() {
        // No gateway token and no secrets: the MCP backend is
        // allowed independently of a hosted profile grant, so the
        // tool registers; hosted actions still refuse with the
        // session-unavailable error.
        let profile = tempfile::tempdir().expect("profile tempdir");
        std::fs::write(
            profile.path().join("config.yaml"),
            "tools:\n  connectors:\n    enabled: true\n",
        )
        .expect("write config");
        let registry = super::super::build_core_tool_registry(&[], profile.path(), None)
            .expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            names.contains(&"manage_connections".to_owned()),
            "MCP backend registers the tool without a hosted grant: {names:?}"
        );
        let envelope = dispatch(&registry, "manage_connections", json!({"action": "status"})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "{envelope}"
        );
        assert_eq!(
            envelope["error"],
            json!("Connectors are not available in this session."),
            "{envelope}"
        );
    }
}
