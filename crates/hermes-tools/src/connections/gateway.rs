//! Hosted connector gateway and portal wire client (plan 08 C2).
//!
//! [`ConnectorGateway`] speaks the two hosted origins directly: the
//! connector gateway (`/v1/connectors/...`) for toolkit listing and
//! connection mints, and the Nous portal
//! (`/api/v1/connectors/...`) for account inventory and renames.
//! Origins are validated and pinned at construction, every call
//! carries the bearer token, and the transport must not follow
//! redirects: any 3xx is an error. Responses are size-capped (2 MiB)
//! and each request has its own timeout; failures carry
//! status-only diagnostics — never request or response bodies or
//! headers. Mutations are never retried, including on timeout.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport};
use serde_json::{Value, json};

/// Response body cap per request: 2 MiB, enforced by the transport's
/// streaming read where supported.
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
/// Per-request timeout (upstream `DEFAULT_TIMEOUT_SECONDS`); the
/// connector list applies it per page.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Page size for the connector list (upstream `list_connectors`).
const LIST_PAGE_LIMIT: usize = 50;
/// Maximum list pages per call; a still-open cursor after this fails
/// the call (upstream raises the same message).
const MAX_LIST_PAGES: usize = 20;
/// The six gateway account statuses (upstream `ConnectionStatus` in
/// `gateway/wire.py`); anything else is a contract break.
const CONNECTION_STATUSES: [&str; 6] = [
    "pending", "active", "failed", "expired", "revoked", "inactive",
];
/// Mint result states (upstream `ConnectorConnectionResult.status`).
const MINT_STATUSES: [&str; 3] = ["active", "initiated", "failed"];
/// Search timeout (upstream `SEARCH_TIMEOUT_SECONDS`): search sits
/// on every enabled tool-search path and must degrade promptly.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Schemas timeout (upstream `SCHEMAS_TIMEOUT_SECONDS`).
const SCHEMAS_TIMEOUT: Duration = Duration::from_secs(10);
/// Execute timeout (upstream `EXECUTE_TIMEOUT_SECONDS`).
const EXECUTE_TIMEOUT: Duration = Duration::from_secs(60);
/// File-stage timeout: the upload-request POST rides the default
/// request timeout upstream.
const FILE_STAGE_TIMEOUT: Duration = Duration::from_secs(30);
/// Storage traffic timeout (upstream `STORAGE_TIMEOUT_SECONDS`).
const STORAGE_TIMEOUT: Duration = Duration::from_secs(60);
/// Single-call execute failure codes and their families (upstream
/// `EXECUTE_ERROR_CODES` in `gateway/wire.py`): `(code, family)`.
const EXECUTE_ERROR_CODES: [(&str, &str); 12] = [
    ("TOOL_NOT_ALLOWED", "product"),
    ("CONNECTION_REQUIRED", "product"),
    ("CONNECTION_EXPIRED", "product"),
    ("ALIAS_REQUIRED", "product"),
    ("ALIAS_UNKNOWN", "product"),
    ("INVALID_ARGUMENTS", "product"),
    ("TOOL_NOT_FOUND", "product"),
    ("PROVIDER_ERROR", "backend"),
    ("PROVIDER_RATE_LIMITED", "backend"),
    ("PROVIDER_TIMEOUT", "backend"),
    ("POLICY_UNAVAILABLE", "backend"),
    ("GATEWAY_ERROR", "backend"),
];

/// One failed connector execute call, as the model-facing error
/// object the bridge renders (upstream's per-entry `error` dict):
/// `{"code", "message", "family", ...}` with the gateway's
/// connector, connect URL, connection id, hint and account-choice
/// details preserved when sent. Route-level failures (transport,
/// redirect, unparseable or unrecognized bodies) collapse to a
/// status-only `PROVIDER_ERROR` payload — never body bytes.
#[derive(Debug)]
pub(crate) struct ConnectorExecuteError {
    pub(crate) payload: Value,
}

impl ConnectorExecuteError {
    fn route(message: String) -> Self {
        Self {
            payload: json!({"code": "PROVIDER_ERROR", "message": message}),
        }
    }
}

/// File-staging roots for hosted connector file inputs and
/// outputs (plan 08 C4b; upstream `gateway/files.py`): local
/// file inputs resolve confined under `workspace`, and returned
/// files download into `downloads_dir`. `resolver` is the SSRF
/// guard's DNS seam for storage URLs (`None` in production:
/// system resolution, exactly like `web_extract`).
pub(crate) struct FileStagingConfig {
    pub(crate) workspace: PathBuf,
    pub(crate) downloads_dir: PathBuf,
    pub(crate) resolver: Option<Arc<crate::url_guard::DnsResolver>>,
}

/// One staged upload minted by the gateway (upstream
/// `ConnectorFileUploadResponse`): the presigned `upload_url`,
/// the exact `headers` the PUT must send, and the `descriptor`
/// that replaces the typed argument once the PUT lands. The URL
/// and headers are storage credentials: they travel only on the
/// PUT this client builds and never into results or errors.
pub(crate) struct StagedUpload {
    pub(crate) upload_url: String,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) descriptor: Value,
}

/// Vendor slug spellings to try for one executed tool: the slug
/// as executed first, then its twin (conventional
/// `{CONNECTOR}_` prefix added or stripped).
fn slug_candidates(connector: &str, tool: &str) -> Vec<String> {
    let prefix = format!("{}_", connector.to_uppercase());
    let twin = match tool.strip_prefix(&prefix) {
        Some(stripped) => stripped.to_string(),
        None => format!("{prefix}{tool}"),
    };
    if twin == tool {
        vec![tool.to_string()]
    } else {
        vec![tool.to_string(), twin]
    }
}

/// Wire client for the hosted connector gateway and portal.
///
/// Built only through [`ConnectorGateway::new`], which validates and
/// pins both origins; every URL below is joined onto one of them, so
/// requests cannot leave the two configured destinations. The bearer
/// token travels only on calls this client builds. There is
/// deliberately no `Debug` impl: a derived one would print the
/// bearer.
pub struct ConnectorGateway {
    http: Arc<dyn HttpTransport>,
    gateway_origin: String,
    portal_origin: String,
    bearer: String,
    /// File-staging roots (C4b); unset until the turn builder
    /// calls [`ConnectorGateway::set_file_staging`]. While unset,
    /// execute passes file inputs and output files through
    /// verbatim, exactly as C4 landed.
    file_staging: Mutex<Option<FileStagingConfig>>,
    /// File-input argument paths per vendor slug, recorded from
    /// search/schema envelopes (upstream `_FILE_INPUTS`).
    file_inputs: Mutex<HashMap<String, Vec<Vec<String>>>>,
    #[cfg(test)]
    request_timeout: Duration,
}

impl ConnectorGateway {
    /// Build a client pinned to `gateway_origin` and `portal_origin`.
    ///
    /// Both origins must be HTTPS URLs with a host and no userinfo,
    /// query or fragment; plain HTTP is accepted for loopback test
    /// hosts only. A path prefix on either origin is kept once by
    /// the join rule below. The bearer token must be non-empty.
    pub fn new(
        http: Arc<dyn HttpTransport>,
        gateway_origin: String,
        portal_origin: String,
        bearer: String,
    ) -> Result<Self, String> {
        let gateway_origin = parse_origin(&gateway_origin, "gateway")?;
        let portal_origin = parse_origin(&portal_origin, "portal")?;
        if bearer.trim().is_empty() {
            return Err("connector gateway bearer token is missing".to_string());
        }
        Ok(Self {
            http,
            gateway_origin,
            portal_origin,
            bearer,
            file_staging: Mutex::new(None),
            file_inputs: Mutex::new(HashMap::new()),
            #[cfg(test)]
            request_timeout: REQUEST_TIMEOUT,
        })
    }

    /// Bind the turn's file-staging roots (plan 08 C4b): file
    /// inputs resolve confined under `workspace` and returned
    /// files download into `downloads_dir`. `resolver` is the
    /// storage-URL guard's DNS seam (`None` for system
    /// resolution). Until called, execute performs no staging
    /// and no output downloads.
    pub fn set_file_staging(
        &self,
        workspace: PathBuf,
        downloads_dir: PathBuf,
        resolver: Option<Arc<crate::url_guard::DnsResolver>>,
    ) {
        *self.file_staging.lock().expect("file staging lock") = Some(FileStagingConfig {
            workspace,
            downloads_dir,
            resolver,
        });
    }

    fn file_staging_config(&self) -> Option<FileStagingConfig> {
        let guard = self.file_staging.lock().expect("file staging lock");
        guard.as_ref().map(|config| FileStagingConfig {
            workspace: config.workspace.clone(),
            downloads_dir: config.downloads_dir.clone(),
            resolver: config.resolver.clone(),
        })
    }

    /// Record each schema's file-input paths by vendor slug
    /// (upstream `model_parameters` recording into
    /// `_FILE_INPUTS`). Accepts both the wire `inputSchema` and
    /// upstream's dumped `input_schema` spelling.
    fn record_file_inputs(&self, envelope: &Value) {
        let Some(schemas) = envelope.get("schemas").and_then(Value::as_object) else {
            return;
        };
        let mut recorded = self.file_inputs.lock().expect("file inputs lock");
        for (slug, schema) in schemas {
            let input = schema
                .get("inputSchema")
                .or_else(|| schema.get("input_schema"))
                .cloned()
                .unwrap_or(Value::Null);
            recorded.insert(slug.clone(), super::files::file_input_paths(&input));
        }
    }

    /// The known file-input paths for one executed tool slug:
    /// recorded by search or schemas, else fetched once through
    /// the schemas leg (upstream `_known_file_inputs`). A failed
    /// fetch executes without staging, never blocks the call.
    async fn file_inputs_for(&self, connector: &str, tool: &str) -> Vec<Vec<String>> {
        {
            let recorded = self.file_inputs.lock().expect("file inputs lock");
            if let Some(paths) = recorded.get(tool) {
                return paths.clone();
            }
        }
        let candidates = slug_candidates(connector, tool);
        if self.schemas(&candidates).await.is_ok() {
            let recorded = self.file_inputs.lock().expect("file inputs lock");
            for candidate in &candidates {
                if let Some(paths) = recorded.get(candidate) {
                    return paths.clone();
                }
            }
        }
        Vec::new()
    }

    /// Every toolkit of the session, aggregated across list pages.
    ///
    /// Ports upstream `list_connectors`: GETs
    /// `v1/connectors?limit=50`, following `nextCursor` for at most
    /// 20 pages, and returns the concatenated items as an array.
    pub async fn list(&self) -> Result<Value, String> {
        let mut items: Vec<Value> = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let mut path = format!("v1/connectors?limit={LIST_PAGE_LIMIT}");
            if let Some(cursor) = &cursor {
                path.push_str("&cursor=");
                path.push_str(&percent_encode(cursor));
            }
            let response = self
                .send_raw(
                    "GET",
                    &self.gateway_origin,
                    &path,
                    None,
                    self.timeout(),
                    "connector list",
                )
                .await?;
            let raw = Self::check_ok(&response, "connector list")?;
            let page = Self::parse_object(raw, "connector list")?;
            let page_items = page.get("items").and_then(Value::as_array).ok_or_else(|| {
                "invalid connector list response: items is not an array".to_string()
            })?;
            for item in page_items {
                validate_list_item(item)?;
                items.push(item.clone());
            }
            match page.get("nextCursor") {
                None | Some(Value::Null) => return Ok(Value::Array(items)),
                Some(Value::String(next)) if next.is_empty() => {
                    return Ok(Value::Array(items));
                }
                Some(Value::String(next)) => cursor = Some(next.clone()),
                Some(_) => {
                    return Err(
                        "invalid connector list response: nextCursor is not a string".to_string(),
                    );
                }
            }
        }
        Err("connector list pagination incomplete".to_string())
    }

    /// Every portal account of the session as an array.
    ///
    /// Ports upstream `PortalConnectorClient.list_accounts`: GETs
    /// `api/v1/connectors/accounts` and returns the validated
    /// `accounts` array.
    pub async fn accounts(&self) -> Result<Value, String> {
        let response = self
            .send_raw(
                "GET",
                &self.portal_origin,
                "api/v1/connectors/accounts",
                None,
                self.timeout(),
                "portal accounts",
            )
            .await?;
        let raw = Self::check_ok(&response, "portal accounts")?;
        let inventory = Self::parse_object(raw, "portal accounts")?;
        let accounts = inventory
            .get("accounts")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                "invalid portal accounts response: accounts is not an array".to_string()
            })?;
        for account in accounts {
            validate_account(account, "portal accounts")?;
        }
        Ok(Value::Array(accounts.clone()))
    }

    /// Mint (or repair, with `reinitiate`) connector authorizations.
    ///
    /// Ports upstream `ConnectorClient.connections`: POSTs
    /// `v1/connectors/connections` with `connectors`, `reinitiate`,
    /// an optional `alias` or `connectionId`, and
    /// `initiator: "agent_tool"`, and returns the validated
    /// `results`/`summary` envelope. Never retried, including on
    /// timeout: the gateway cannot deduplicate authorization
    /// starts.
    pub async fn mint(&self, body: Value) -> Result<Value, String> {
        let mut body = body;
        let obj = body
            .as_object_mut()
            .ok_or_else(|| "connector connections body must be an object".to_string())?;
        match obj.get("connectors") {
            Some(Value::Array(connectors)) if connectors.iter().all(Value::is_string) => {}
            _ => {
                return Err(
                    "connector connections body needs 'connectors': [<slug>, ...]".to_string(),
                );
            }
        }
        if let Some(reinitiate) = obj.get("reinitiate")
            && !reinitiate.is_boolean()
        {
            return Err(
                "connector connections body field 'reinitiate' must be a boolean".to_string(),
            );
        }
        // This client is the agent tool, so its initiator attribution
        // is fixed: a caller-supplied value never reaches the wire.
        obj.insert(
            "initiator".to_string(),
            Value::String("agent_tool".to_string()),
        );
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/connections",
                Some(body),
                self.timeout(),
                "connector connections",
            )
            .await?;
        let raw = Self::check_ok(&response, "connector connections")?;
        let envelope = Self::parse_object(raw, "connector connections")?;
        validate_connections_envelope(&envelope)?;
        Ok(envelope)
    }

    /// Rename one portal account, returning the updated account.
    ///
    /// Ports upstream `PortalConnectorClient.rename_account`:
    /// PATCHes `api/v1/connectors/accounts/{connectionId}` with
    /// `{"alias": ...}`. A missing account and an alias conflict
    /// keep distinct machine-readable messages for C3. Never
    /// retried, including on timeout.
    pub async fn rename(&self, id: &str, alias: &str) -> Result<Value, String> {
        if id.is_empty() {
            return Err("portal rename needs a non-empty connection id".to_string());
        }
        if alias.is_empty() {
            return Err("portal rename needs a non-empty alias".to_string());
        }
        let path = format!("api/v1/connectors/accounts/{}", percent_encode(id));
        let response = self
            .send_raw(
                "PATCH",
                &self.portal_origin,
                &path,
                Some(json!({"alias": alias})),
                self.timeout(),
                "portal rename",
            )
            .await?;
        // Distinct machine-readable outcomes for C3: a missing
        // account versus an alias another account already holds.
        let status = response.status;
        match status {
            404 => {
                return Err(format!(
                    "portal rename: connector account not found (HTTP {status})"
                ));
            }
            409 => {
                return Err(format!(
                    "portal rename: connector account alias conflict (HTTP {status})"
                ));
            }
            _ => {}
        }
        let raw = Self::check_ok(&response, "portal rename")?;
        let account = Self::parse_object(raw, "portal rename")?;
        validate_account(&account, "portal rename")?;
        Ok(account)
    }

    /// Search hosted connector tools for `queries`, one use case
    /// each (upstream `ConnectorClient.search`): POSTs
    /// `v1/connectors/search` with `{"queries":[{"useCase": ...}]}`.
    /// Result groups correlate by array position, never by the
    /// wire `index`. Never retried: search sits on the tool-search
    /// path and degrades to local-only results.
    pub async fn search(&self, queries: &[String]) -> Result<Value, String> {
        let body = json!({
            "queries": queries
                .iter()
                .map(|query| json!({"useCase": query}))
                .collect::<Vec<_>>(),
        });
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/search",
                Some(body),
                self.timeout_for(SEARCH_TIMEOUT),
                "connector search",
            )
            .await?;
        let raw = Self::check_ok(&response, "connector search")?;
        let envelope = Self::parse_object(raw, "connector search")?;
        validate_search_envelope(&envelope)?;
        self.record_file_inputs(&envelope);
        Ok(envelope)
    }

    /// Fetch schemas for vendor tool slugs (upstream
    /// `ConnectorClient.schemas`): POSTs `v1/connectors/schemas`
    /// with `{"tools": [...]}` and returns the validated envelope
    /// (`schemas`, `notFound`, `suggestions`).
    pub async fn schemas(&self, tools: &[String]) -> Result<Value, String> {
        let body = json!({"tools": tools});
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/schemas",
                Some(body),
                self.timeout_for(SCHEMAS_TIMEOUT),
                "connector schemas",
            )
            .await?;
        let raw = Self::check_ok(&response, "connector schemas")?;
        let envelope = Self::parse_object(raw, "connector schemas")?;
        validate_schemas_envelope(&envelope)?;
        self.record_file_inputs(&envelope);
        Ok(envelope)
    }

    /// Execute one hosted connector tool call (upstream's
    /// single-call form): POSTs `v1/connectors/execute` with
    /// `{"call":{"connector","tool","arguments"}}` — the envelope
    /// never carries an `account` field (the model picks an
    /// account with the `connector_alias` argument, which the
    /// gateway strips and resolves). A 2xx answer returns the
    /// normalized result (`connector`, `tool`, `data`, optional
    /// `account` and `dataUse.requires`); a recognized per-call
    /// failure keeps its gateway code and fields in
    /// [`ConnectorExecuteError`]. Never retried: the call may
    /// already have run vendor-side.
    pub(crate) async fn execute(
        &self,
        connector: &str,
        tool: &str,
        arguments: Value,
    ) -> Result<Value, ConnectorExecuteError> {
        if connector.is_empty() || tool.is_empty() {
            return Err(ConnectorExecuteError::route(
                "connector execute needs a connector and tool".to_string(),
            ));
        }
        if !arguments.is_object() {
            return Err(ConnectorExecuteError {
                payload: json!({
                    "code": "INVALID_ARGUMENTS",
                    "message": "connector execute arguments must be an object",
                }),
            });
        }
        // File inputs stage through the gateway before execute
        // (plan 08 C4b; upstream `stage_inputs` in the bridge):
        // each local path is replaced by its storage descriptor.
        // A refused file fails the call here; nothing executes.
        let arguments = self.stage_arguments(connector, tool, arguments).await?;
        let body = json!({
            "call": {"connector": connector, "tool": tool, "arguments": arguments},
        });
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/execute",
                Some(body),
                self.timeout_for(EXECUTE_TIMEOUT),
                "connector execute",
            )
            .await
            .map_err(ConnectorExecuteError::route)?;
        let status = response.status;
        if (200..300).contains(&status) {
            let envelope = Self::parse_object(&response.body, "connector execute")
                .map_err(ConnectorExecuteError::route)?;
            let result = envelope.get("result").filter(|value| value.is_object());
            let Some(result) = result else {
                return Err(ConnectorExecuteError::route(
                    "connector execute returned no result object".to_string(),
                ));
            };
            let mut normalized =
                normalize_execute_result(result).map_err(ConnectorExecuteError::route)?;
            // Returned files download into the connector
            // downloads folder before the result reaches the
            // transcript (upstream `save_outputs`); presigned
            // URLs never survive into `data`.
            if let Some(config) = self.file_staging_config() {
                let data = normalized["data"].clone();
                normalized["data"] = super::files::save_outputs(self, data, &config).await;
            }
            return Ok(normalized);
        }
        if (300..400).contains(&status) {
            return Err(ConnectorExecuteError::route(format!(
                "connector execute refused redirect with HTTP {status}"
            )));
        }
        Err(execute_failure(status, &response.body))
    }

    /// Mint one presigned upload for a file input (upstream
    /// `ConnectorClient.stage_file`): POSTs
    /// `v1/connectors/files/upload` with `toolkit`, `tool`,
    /// `filename`, `mimetype` and `size`, and returns the
    /// validated upload (`uploadUrl`, `headers`, `descriptor`,
    /// `expiresAt` all required). A gateway `TOOL_NOT_ALLOWED`
    /// keeps its code for the caller; every other failure is
    /// status-only. Never retried: each stage mints a new
    /// storage key.
    pub(crate) async fn stage_file(
        &self,
        toolkit: &str,
        tool: &str,
        filename: &str,
        mimetype: &str,
        size: u64,
    ) -> Result<StagedUpload, super::files::FileInputError> {
        use super::files::FileInputError;
        let failed = |detail: String| FileInputError::new("FILE_UPLOAD_FAILED", detail);
        let body = json!({
            "toolkit": toolkit,
            "tool": tool,
            "filename": filename,
            "mimetype": mimetype,
            "size": size,
        });
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/files/upload",
                Some(body),
                self.timeout_for(FILE_STAGE_TIMEOUT),
                "connector file upload",
            )
            .await
            .map_err(failed)?;
        let status = response.status;
        if (200..300).contains(&status) {
            let envelope =
                Self::parse_object(&response.body, "connector file upload").map_err(failed)?;
            return validate_stage_response(&envelope).map_err(failed);
        }
        if (300..400).contains(&status) {
            return Err(failed(format!(
                "connector file upload refused redirect with HTTP {status}"
            )));
        }
        let failure = execute_failure(status, &response.body);
        if failure.payload.get("code").and_then(Value::as_str) == Some("TOOL_NOT_ALLOWED") {
            let message = failure
                .payload
                .get("message")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .unwrap_or("The connector gateway refused this tool for file upload.")
                .to_string();
            return Err(FileInputError::new("TOOL_NOT_ALLOWED", message));
        }
        Err(failed(format!(
            "connector file upload failed with HTTP {status}"
        )))
    }

    /// PUT `data` to one presigned storage URL with exactly the
    /// headers the gateway returned (upstream
    /// `ConnectorClient.put_file`): the destination is validated
    /// and pinned through the outbound URL guard first, the
    /// connector bearer is never attached, redirects are
    /// refused, and the PUT is never retried. Failures are
    /// status-only — never the URL or headers.
    pub(crate) async fn put_file(
        &self,
        url: &str,
        headers: &[(String, String)],
        data: &[u8],
        content_type: &str,
        resolver: &Option<Arc<crate::url_guard::DnsResolver>>,
    ) -> Result<(), String> {
        let host = guarded_storage_host(url, resolver).await?;
        let resolutions =
            crate::web_extract::pinned_resolutions_for(url, &host, resolver.as_ref()).await?;
        let request = HttpRequest {
            method: "PUT".to_string(),
            url: url.to_string(),
            headers: headers.to_vec(),
            body: HttpBody::Bytes {
                data: data.to_vec(),
                content_type: content_type.to_string(),
            },
        };
        let response = match tokio::time::timeout(
            self.timeout_for(STORAGE_TIMEOUT),
            self.http
                .execute_pinned_limited(&request, resolutions, MAX_BODY_BYTES),
        )
        .await
        {
            Err(_) => return Err("storage upload timed out".to_string()),
            Ok(Err(_)) => return Err("storage upload failed: transport error".to_string()),
            Ok(Ok(response)) => response,
        };
        match response.status {
            200..=299 => Ok(()),
            300..=399 => Err(format!(
                "storage upload refused redirect with HTTP {}",
                response.status
            )),
            status => Err(format!("storage upload answered {status}")),
        }
    }

    /// GET one presigned storage URL under a byte cap (upstream
    /// `ConnectorClient.get_file`): validated and pinned like
    /// the PUT, no bearer, no redirects, never retried. The
    /// returned bytes are the response body; failures are
    /// status-only.
    pub(crate) async fn get_file(
        &self,
        url: &str,
        max_bytes: usize,
        resolver: &Option<Arc<crate::url_guard::DnsResolver>>,
    ) -> Result<Vec<u8>, String> {
        let host = guarded_storage_host(url, resolver).await?;
        let resolutions =
            crate::web_extract::pinned_resolutions_for(url, &host, resolver.as_ref()).await?;
        let request = HttpRequest {
            method: "GET".to_string(),
            url: url.to_string(),
            headers: Vec::new(),
            body: HttpBody::Empty,
        };
        let response = match tokio::time::timeout(
            self.timeout_for(STORAGE_TIMEOUT),
            self.http
                .execute_pinned_limited(&request, resolutions, max_bytes),
        )
        .await
        {
            Err(_) => return Err("download timed out".to_string()),
            Ok(Err(_)) => return Err("download failed: transport error".to_string()),
            Ok(Ok(response)) => response,
        };
        match response.status {
            200..=299 => Ok(response.body),
            300..=399 => Err(format!(
                "download refused redirect with HTTP {}",
                response.status
            )),
            status => Err(format!("download answered {status}")),
        }
    }

    /// Stage every file-input path in `arguments` through
    /// `files::stage_inputs` when staging is configured and the
    /// call carries text; otherwise the arguments pass verbatim.
    async fn stage_arguments(
        &self,
        connector: &str,
        tool: &str,
        arguments: Value,
    ) -> Result<Value, ConnectorExecuteError> {
        let Some(config) = self.file_staging_config() else {
            return Ok(arguments);
        };
        if !super::files::has_text(&arguments) {
            return Ok(arguments);
        }
        let paths = self.file_inputs_for(connector, tool).await;
        if paths.is_empty() {
            return Ok(arguments);
        }
        super::files::stage_inputs(self, connector, tool, arguments, &config, &paths)
            .await
            .map_err(|error| ConnectorExecuteError {
                payload: error.payload(),
            })
    }

    #[cfg(test)]
    fn timeout_for(&self, _default: Duration) -> Duration {
        self.request_timeout
    }

    #[cfg(not(test))]
    fn timeout_for(&self, default: Duration) -> Duration {
        default
    }

    #[cfg(test)]
    fn set_request_timeout(&mut self, timeout: Duration) {
        self.request_timeout = timeout;
    }

    #[cfg(test)]
    fn timeout(&self) -> Duration {
        self.request_timeout
    }

    #[cfg(not(test))]
    fn timeout(&self) -> Duration {
        REQUEST_TIMEOUT
    }
}

impl ConnectorGateway {
    /// One HTTP round trip with no retry: per-request timeout,
    /// capped body, and static failure classes. The URL is joined
    /// onto a pinned origin below, so the bearer never leaves the
    /// two configured destinations.
    async fn send_raw(
        &self,
        method: &str,
        origin: &str,
        path: &str,
        body: Option<Value>,
        timeout: Duration,
        what: &str,
    ) -> Result<HttpResponse, String> {
        let url = join_origin(origin, path);
        if !url.starts_with(origin) {
            return Err(format!(
                "{what} refused: destination left the pinned origin"
            ));
        }
        let request = HttpRequest {
            method: method.to_string(),
            url,
            headers: self.auth_headers(body.is_some()),
            body: body.map_or(HttpBody::Empty, HttpBody::Json),
        };
        match tokio::time::timeout(timeout, self.http.execute_limited(&request, MAX_BODY_BYTES))
            .await
        {
            Err(_) => Err(format!("{what} timed out")),
            Ok(Err(_)) => Err(format!("{what} failed: transport error")),
            Ok(Ok(response)) => Ok(response),
        }
    }

    /// Headers for one client-built call: the bearer plus JSON
    /// framing, never anything caller-supplied.
    fn auth_headers(&self, with_json_body: bool) -> Vec<(String, String)> {
        let bearer = &self.bearer;
        let mut headers = vec![
            ("accept".to_string(), "application/json".to_string()),
            ("authorization".to_string(), format!("Bearer {bearer}")),
        ];
        if with_json_body {
            headers.push(("content-type".to_string(), "application/json".to_string()));
        }
        headers
    }

    /// Accept a 2xx body; every other status is a status-only error.
    /// Redirects are refused, never followed: the caller revalidates
    /// nothing and the bearer stays on the pinned origin.
    fn check_ok<'a>(response: &'a HttpResponse, what: &str) -> Result<&'a [u8], String> {
        let status = response.status;
        match status {
            200..=299 => Ok(&response.body),
            300..=399 => Err(format!("{what} refused redirect with HTTP {status}")),
            _ => Err(format!("{what} failed with HTTP {status}")),
        }
    }

    /// Parse a 2xx body as a JSON object without echoing any bytes.
    fn parse_object(raw: &[u8], what: &str) -> Result<Value, String> {
        let value: Value = serde_json::from_slice(raw)
            .map_err(|_| format!("invalid {what} response: body is not JSON"))?;
        if !value.is_object() {
            return Err(format!("invalid {what} response: body is not an object"));
        }
        Ok(value)
    }
}

/// Validate one configured origin, returning its normalized
/// `scheme://authority[/prefix]` form with no trailing slash.
/// HTTPS is required; plain HTTP is accepted for loopback test
/// hosts only. The host is required; userinfo, queries and
/// fragments are refused.
fn parse_origin(origin: &str, which: &str) -> Result<String, String> {
    let origin = origin.trim();
    let (scheme, rest) = origin
        .split_once("://")
        .ok_or_else(|| format!("connector {which} origin must be an https URL"))?;
    if scheme != "https" && scheme != "http" {
        return Err(format!(
            "connector {which} origin must use https (got {scheme:?}://)"
        ));
    }
    if origin.chars().any(|c| c.is_whitespace()) {
        return Err(format!(
            "connector {which} origin must not contain whitespace"
        ));
    }
    if rest.contains(['?', '#']) {
        return Err(format!(
            "connector {which} origin must not carry a query or fragment"
        ));
    }
    let authority_len = rest.find('/').unwrap_or(rest.len());
    let (authority, prefix) = rest.split_at(authority_len);
    if authority.is_empty() {
        return Err(format!("connector {which} origin has no host"));
    }
    if authority.contains('@') {
        return Err(format!(
            "connector {which} origin must not contain userinfo"
        ));
    }
    let host =
        host_of(authority).ok_or_else(|| format!("connector {which} origin host is malformed"))?;
    if host.is_empty() {
        return Err(format!("connector {which} origin has no host"));
    }
    if scheme == "http" && !is_loopback_host(&host) {
        return Err(format!(
            "connector {which} origin must use https \
             (http is accepted for loopback test hosts only)"
        ));
    }
    Ok(format!(
        "{scheme}://{authority}{}",
        prefix.trim_end_matches('/')
    ))
}

/// Split an authority into its lowercased host, validating an
/// optional `:port` suffix and bracketed IPv6.
fn host_of(authority: &str) -> Option<String> {
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (inside, rest) = bracketed.split_once(']')?;
        if inside.is_empty() || inside.chars().any(|c| c.is_whitespace()) {
            return None;
        }
        match rest.strip_prefix(':') {
            None if rest.is_empty() => {}
            Some(port) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => return None,
        }
        return Some(inside.to_lowercase());
    }
    let host = match authority.rsplit_once(':') {
        Some((host, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            host
        }
        None => authority,
    };
    if host.is_empty() || host.contains(':') || host.chars().any(|c| c.is_whitespace()) {
        return None;
    }
    Some(host.to_lowercase())
}

/// Whether a lowercased host is loopback: `localhost`, a
/// `*.localhost` name, or a loopback IP literal.
fn is_loopback_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Join a normalized origin with a route path, keeping one origin
/// path prefix exactly once (upstream `ConnectorClient._request`).
fn join_origin(origin: &str, path: &str) -> String {
    format!(
        "{}/{}",
        origin.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// Percent-encode one path segment or query value: RFC 3986
/// unreserved bytes pass through, every other byte becomes
/// uppercase `%XX` (matching Python's `urllib.parse.quote`, so a
/// cursor `+` or space can never be misread as a separator).
fn percent_encode(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(*byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0xF) as usize] as char);
        }
    }
    out
}

/// Whether `value` is an array of strings (absent is handled by
/// the caller).
fn is_string_array(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
}

/// Validate the search envelope shapes the bridge consumes:
/// result groups with string tool lists, the schema map, the
/// connections array and next steps. Added gateway fields are
/// tolerated; the wire `index` is never read (correlation is by
/// array position).
fn validate_search_envelope(envelope: &Value) -> Result<(), String> {
    let invalid = |detail: &str| format!("invalid connector search response: {detail}");
    if let Some(results) = envelope.get("results") {
        let groups = results
            .as_array()
            .ok_or_else(|| invalid("results is not an array"))?;
        for group in groups {
            let group = group
                .as_object()
                .ok_or_else(|| invalid("a result is not an object"))?;
            for key in [
                "tools",
                "relatedTools",
                "connectors",
                "planSteps",
                "pitfalls",
            ] {
                if let Some(list) = group.get(key)
                    && !is_string_array(list)
                {
                    return Err(invalid(&format!(
                        "result field {key:?} is not a string array"
                    )));
                }
            }
            if let Some(use_case) = group.get("useCase")
                && !use_case.is_string()
            {
                return Err(invalid("result useCase is not a string"));
            }
        }
    }
    if let Some(schemas) = envelope.get("schemas") {
        validate_schema_map(schemas, &invalid)?;
    }
    if let Some(connections) = envelope.get("connections")
        && !connections.is_array()
    {
        return Err(invalid("connections is not an array"));
    }
    if let Some(steps) = envelope.get("nextSteps")
        && !is_string_array(steps)
    {
        return Err(invalid("nextSteps is not a string array"));
    }
    Ok(())
}

/// Validate the schemas envelope: the schema map, the not-found
/// list and the suggestion lists, when present.
fn validate_schemas_envelope(envelope: &Value) -> Result<(), String> {
    let invalid = |detail: &str| format!("invalid connector schemas response: {detail}");
    if let Some(schemas) = envelope.get("schemas") {
        validate_schema_map(schemas, &invalid)?;
    }
    if let Some(not_found) = envelope.get("notFound")
        && !is_string_array(not_found)
    {
        return Err(invalid("notFound is not a string array"));
    }
    if let Some(suggestions) = envelope.get("suggestions")
        && !suggestions.is_object()
    {
        return Err(invalid("suggestions is not an object"));
    }
    Ok(())
}

/// Validate a `slug -> schema` map: every value is an object and
/// its `connector`/`tool` fields, when present, are strings. The
/// bridge admits entries by its own exact validation on top.
fn validate_schema_map(schemas: &Value, invalid: &dyn Fn(&str) -> String) -> Result<(), String> {
    let map = schemas
        .as_object()
        .ok_or_else(|| invalid("schemas is not an object"))?;
    for schema in map.values() {
        let Some(schema) = schema.as_object() else {
            return Err(invalid("a schema is not an object"));
        };
        for key in ["connector", "tool"] {
            if let Some(field) = schema.get(key)
                && !field.is_string()
            {
                return Err(invalid(&format!("schema field {key:?} is not a string")));
            }
        }
        if let Some(input) = schema.get("inputSchema")
            && !input.is_object()
        {
            return Err(invalid("schema inputSchema is not an object"));
        }
    }
    Ok(())
}

/// Validate one storage destination through the outbound URL
/// guard and return its host for pinning. The guard's own
/// message is dropped: errors leaving this module never carry
/// the presigned URL.
async fn guarded_storage_host(
    url: &str,
    resolver: &Option<Arc<crate::url_guard::DnsResolver>>,
) -> Result<String, String> {
    let guarded = match resolver {
        Some(resolver) => {
            crate::url_guard::validate_public_https_url_with(url, resolver.as_ref()).await
        }
        None => crate::url_guard::validate_public_https_url(url).await,
    };
    guarded.map_err(|_| "storage destination refused".to_string())
}

/// Validate the file-upload response (upstream
/// `ConnectorFileUploadResponse`): every wire field is required
/// — `uploadUrl`, `headers`, the descriptor's `name`, `mimetype`
/// and `s3key`, and `expiresAt`. Header names must be HTTP
/// tokens and values must carry no control characters (header
/// injection); credential headers are refused outright so no
/// bearer-shaped value can ride storage traffic. Added gateway
/// fields are tolerated; the descriptor keeps exactly its
/// three wire fields.
fn validate_stage_response(envelope: &Value) -> Result<StagedUpload, String> {
    let invalid = |detail: &str| format!("invalid connector file upload response: {detail}");
    let upload_url = envelope
        .get("uploadUrl")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| invalid("uploadUrl is missing"))?
        .to_string();
    let headers_obj = envelope
        .get("headers")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("headers is not an object"))?;
    let headers = validate_storage_headers(headers_obj).map_err(|detail| invalid(&detail))?;
    let descriptor = envelope
        .get("descriptor")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("descriptor is not an object"))?;
    let mut normalized = serde_json::Map::new();
    for key in ["name", "mimetype", "s3key"] {
        let text = descriptor
            .get(key)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| invalid(&format!("descriptor {key:?} is missing")))?;
        normalized.insert(key.to_string(), json!(text));
    }
    if !nonempty_str(envelope, "expiresAt") {
        return Err(invalid("expiresAt is missing"));
    }
    Ok(StagedUpload {
        upload_url,
        headers,
        descriptor: Value::Object(normalized),
    })
}

/// Validate the gateway-minted storage headers: token names,
/// control-free values, no credential headers. Names are
/// lowercased for the wire request.
fn validate_storage_headers(
    headers: &serde_json::Map<String, Value>,
) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::with_capacity(headers.len());
    for (name, value) in headers {
        if name.is_empty()
            || !name.bytes().all(|byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(
                        byte,
                        b'!' | b'#'
                            | b'$'
                            | b'%'
                            | b'&'
                            | b'\''
                            | b'*'
                            | b'+'
                            | b'-'
                            | b'.'
                            | b'^'
                            | b'_'
                            | b'`'
                            | b'|'
                            | b'~'
                    )
            })
        {
            return Err("a storage header name is not a token".to_string());
        }
        let lowered = name.to_lowercase();
        if lowered == "authorization" || lowered == "cookie" {
            return Err("storage headers carry credentials".to_string());
        }
        let value = value
            .as_str()
            .ok_or_else(|| "a storage header value is not a string".to_string())?;
        if value
            .bytes()
            .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
        {
            return Err("a storage header value carries control characters".to_string());
        }
        out.push((lowered, value.to_string()));
    }
    Ok(out)
}

/// Normalize one execute result (upstream
/// `ConnectorExecuteSingleResult`): connector/tool strings, the
/// data payload verbatim, the optional account alias, and the
/// optional data-use requirements as plain strings — unknown
/// requirement names pass through for the bridge's policy check
/// to refuse.
fn normalize_execute_result(result: &Value) -> Result<Value, String> {
    let invalid = |detail: &str| format!("invalid connector execute response: {detail}");
    let text_field = |key: &str| -> Result<String, String> {
        match result.get(key) {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(text)) => Ok(text.clone()),
            Some(_) => Err(invalid(&format!("result {key:?} is not a string"))),
        }
    };
    let connector = text_field("connector")?;
    let tool = text_field("tool")?;
    let mut normalized = json!({
        "connector": connector,
        "tool": tool,
        "data": result.get("data").cloned().unwrap_or(Value::Null),
    });
    match result.get("account") {
        None | Some(Value::Null) => {}
        Some(Value::String(account)) if !account.is_empty() => {
            normalized["account"] = json!(account);
        }
        Some(Value::String(_)) => {}
        Some(_) => return Err(invalid("result account is not a string")),
    }
    if let Some(data_use) = result.get("dataUse")
        && !data_use.is_null()
    {
        let requires = data_use
            .get("requires")
            .filter(|value| is_string_array(value))
            .ok_or_else(|| invalid("result dataUse.requires is not a string array"))?;
        normalized["dataUse"] = json!({"requires": requires});
    }
    Ok(normalized)
}

/// Build the per-call failure for a non-2xx execute answer
/// (upstream `_call_failure` plus `_error_dict`): a flat body
/// whose `code` the gateway classified (by `family` or by the
/// wire table) is that call's error entry; anything else is a
/// route failure and stays status-only.
fn execute_failure(status: u16, body: &[u8]) -> ConnectorExecuteError {
    let route = |detail: String| ConnectorExecuteError::route(detail);
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_) => {
            return route(format!("connector execute failed with HTTP {status}"));
        }
    };
    let Some(obj) = parsed.as_object() else {
        return route(format!("connector execute failed with HTTP {status}"));
    };
    let Some(code) = obj
        .get("code")
        .and_then(Value::as_str)
        .filter(|code| !code.is_empty())
    else {
        return route(format!("connector execute failed with HTTP {status}"));
    };
    let sent_family = obj.get("family").and_then(Value::as_str);
    let table_family = EXECUTE_ERROR_CODES
        .iter()
        .find(|(known, _)| *known == code)
        .map(|(_, family)| *family);
    let family = match sent_family {
        Some(family @ ("product" | "backend")) => family,
        _ => match table_family {
            Some(family) => family,
            None => {
                return route(format!("connector execute failed with HTTP {status}"));
            }
        },
    };
    let message = obj
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty())
        .unwrap_or("The connector gateway reported an error.");
    let mut payload = json!({
        "code": code,
        "message": message,
        "family": family,
    });
    for (wire_key, out_key) in [
        ("connector", "connector"),
        ("connectUrl", "connectUrl"),
        ("connectionId", "connectionId"),
        ("hint", "hint"),
    ] {
        if let Some(text) = obj
            .get(wire_key)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        {
            payload[out_key] = json!(text);
        }
    }
    // Account-choice details ride only for the two alias codes
    // they are defined for (upstream wire pairing rule).
    if matches!(code, "ALIAS_REQUIRED" | "ALIAS_UNKNOWN")
        && let Some(details) = obj.get("details").filter(|value| value.is_object())
        && details.get("kind").and_then(Value::as_str) == Some("account_choice")
        && let Some(accounts) = details
            .get("accounts")
            .filter(|value| is_string_array(value))
        && accounts.as_array().is_some_and(|items| {
            !items.is_empty()
                && items
                    .iter()
                    .all(|item| item.as_str().is_some_and(|text| !text.is_empty()))
        })
    {
        payload["details"] = json!({"kind": "account_choice", "accounts": accounts});
    }
    ConnectorExecuteError { payload }
}

/// Validate one list item: a connector slug is required, and a
/// present `connectionStatus` must be one of the six gateway
/// states. Added gateway fields are tolerated.
fn validate_list_item(item: &Value) -> Result<(), String> {
    if !nonempty_str(item, "connector") {
        return Err("invalid connector list response: an item has no connector slug".to_string());
    }
    if let Some(status) = item.get("connectionStatus")
        && !status.is_null()
        && !status
            .as_str()
            .is_some_and(|name| CONNECTION_STATUSES.contains(&name))
    {
        return Err(
            "invalid connector list response: an item has an unknown connectionStatus".to_string(),
        );
    }
    Ok(())
}

/// Validate the mint envelope: every result names a connector slug
/// and one of the three mint states, and the summary is an object
/// whose counters stay counts.
fn validate_connections_envelope(envelope: &Value) -> Result<(), String> {
    let results = envelope
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            "invalid connector connections response: results is not an array".to_string()
        })?;
    for result in results {
        if !nonempty_str(result, "connector") {
            return Err(
                "invalid connector connections response: a result has no connector slug"
                    .to_string(),
            );
        }
        if !result
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|name| MINT_STATUSES.contains(&name))
        {
            return Err(
                "invalid connector connections response: a result has an unknown status"
                    .to_string(),
            );
        }
    }
    let summary = envelope
        .get("summary")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            "invalid connector connections response: summary is not an object".to_string()
        })?;
    for key in ["total", "active", "initiated", "failed"] {
        if let Some(count) = summary.get(key)
            && !count.is_u64()
        {
            return Err(format!(
                "invalid connector connections response: summary field {key:?} is not a count"
            ));
        }
    }
    Ok(())
}

/// Validate one account against the upstream `ConnectorAccount` wire
/// shape: identity, slug, one of the six statuses, label, active
/// flag and timestamps. Added gateway fields are tolerated.
fn validate_account(account: &Value, what: &str) -> Result<(), String> {
    let invalid = |detail: &str| format!("invalid {what} response: {detail}");
    for key in ["connectionId", "connector", "label"] {
        if !nonempty_str(account, key) {
            return Err(invalid(&format!("an account has no {key}")));
        }
    }
    if !account
        .get("status")
        .and_then(Value::as_str)
        .is_some_and(|name| CONNECTION_STATUSES.contains(&name))
    {
        return Err(invalid("an account has an unknown status"));
    }
    if !account.get("active").is_some_and(Value::is_boolean) {
        return Err(invalid("an account has no active flag"));
    }
    for key in ["createdAt", "updatedAt"] {
        if !account.get(key).is_some_and(Value::is_string) {
            return Err(invalid(&format!("an account has no {key}")));
        }
    }
    Ok(())
}

/// Whether `key` holds a non-empty string on a JSON object.
fn nonempty_str(value: &Value, key: &str) -> bool {
    value
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_media::{MediaError, Result as MediaResult};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Recording fake transport with queued answers. Like a
    /// policy-`none` transport it never follows redirects: a 3xx is
    /// returned to the caller as the response it is.
    struct FakeHttp {
        requests: Mutex<Vec<HttpRequest>>,
        queued: Mutex<VecDeque<Result<HttpResponse, MediaError>>>,
    }

    impl FakeHttp {
        fn new(queued: Vec<Result<HttpResponse, MediaError>>) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                queued: Mutex::new(queued.into()),
            })
        }

        fn ok(status: u16, body: Value) -> Result<HttpResponse, MediaError> {
            Ok(HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&body).unwrap(),
            })
        }

        fn requests(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }
    }

    /// A transport that answers only after `delay`, to prove the
    /// client times out (and does not retry) without waiting 30 s.
    struct SlowFake {
        requests: Mutex<Vec<HttpRequest>>,
        delay: Duration,
    }

    #[async_trait::async_trait]
    impl HttpTransport for SlowFake {
        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            tokio::time::sleep(self.delay).await;
            Ok(HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: br#"{"results":[],"summary":{}}"#.to_vec(),
            })
        }
    }

    fn gateway_with(fake: Arc<dyn HttpTransport>) -> ConnectorGateway {
        ConnectorGateway::new(
            fake,
            "https://gateway.example.test".to_string(),
            "https://portal.example.test".to_string(),
            "test-bearer".to_string(),
        )
        .expect("test origins parse")
    }

    fn auth_of(req: &HttpRequest) -> Option<&str> {
        req.headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str())
    }

    fn json_body_of(req: &HttpRequest) -> &Value {
        match &req.body {
            HttpBody::Json(body) => body,
            other => panic!("expected a JSON body, got {other:?}"),
        }
    }

    fn list_item(connector: &str) -> Value {
        json!({"connector": connector, "enabled": true, "connected": false})
    }

    fn account(connection_id: &str) -> Value {
        json!({
            "connectionId": connection_id,
            "connector": "gmail",
            "status": "active",
            "label": "Work Gmail",
            "alias": null,
            "active": true,
            "createdAt": "2026-01-01T00:00:00Z",
            "updatedAt": "2026-01-02T00:00:00Z",
        })
    }

    #[tokio::test]
    async fn connector_list_uses_cursors_and_twenty_page_limit() {
        // Two pages aggregate, and the cursor travels as one
        // query-encoded value.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                json!({"items": [list_item("gmail")], "nextCursor": "a/b?c=d&e=f f"}),
            ),
            FakeHttp::ok(
                200,
                json!({"items": [list_item("notion")], "nextCursor": null}),
            ),
        ]);
        let gateway = gateway_with(fake.clone());
        let listed = gateway.list().await.expect("two pages aggregate");
        assert_eq!(
            listed,
            Value::Array(vec![list_item("gmail"), list_item("notion")])
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors?limit=50"
        );
        assert_eq!(requests[0].method, "GET");
        assert_eq!(
            requests[1].url,
            "https://gateway.example.test/v1/connectors?limit=50&cursor=a%2Fb%3Fc%3Dd%26e%3Df%20f"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        assert_eq!(auth_of(&requests[1]), Some("Bearer test-bearer"));

        // A redirect to another host is an error with no follow-up
        // request, and the Location header never reaches the error.
        let redirect = HttpResponse {
            status: 307,
            headers: vec![(
                "location".into(),
                "https://evil.example.test/v1/connectors".into(),
            )],
            body: Vec::new(),
        };
        let fake = FakeHttp::new(vec![Ok(redirect)]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("307 must fail");
        assert!(err.contains("307"), "{err}");
        assert!(err.contains("redirect"), "{err}");
        assert!(
            !err.contains("evil.example.test"),
            "Location header leaked: {err}"
        );
        assert_eq!(fake.requests().len(), 1);

        // Twenty open pages exhaust the walk: the call fails rather
        // than paging forever.
        let pages: Vec<Result<HttpResponse, MediaError>> = (0..MAX_LIST_PAGES)
            .map(|_| FakeHttp::ok(200, json!({"items": [], "nextCursor": "more"})))
            .collect();
        let fake = FakeHttp::new(pages);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("open cursor must fail");
        assert_eq!(err, "connector list pagination incomplete");
        assert_eq!(fake.requests().len(), 20);
    }

    #[tokio::test]
    async fn connector_mint_never_retries() {
        // A 503 mint is one request and one error; the call already
        // carried initiator agent_tool.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            503,
            json!({"error": {"code": "GATEWAY_ERROR", "message": "down"}}),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .mint(json!({"connectors": ["gmail"], "reinitiate": false}))
            .await
            .expect_err("503 mint must fail");
        assert!(err.contains("503"), "{err}");
        assert!(!err.contains("down"), "response body leaked: {err}");
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "POST");
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors/connections"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        let sent = json_body_of(&requests[0]);
        assert_eq!(sent["connectors"], json!(["gmail"]));
        assert_eq!(sent["reinitiate"], json!(false));
        assert_eq!(sent["initiator"], json!("agent_tool"));

        // A transport failure is not retried either.
        let fake = FakeHttp::new(vec![Err(MediaError::Transport {
            provider: "fake-http".into(),
            detail: "connection reset".into(),
        })]);
        let gateway = gateway_with(fake.clone());
        gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("transport failure must fail");
        assert_eq!(fake.requests().len(), 1);

        // A timeout is not retried either: one slow attempt, one error.
        let slow = Arc::new(SlowFake {
            requests: Mutex::new(Vec::new()),
            delay: Duration::from_millis(200),
        });
        let mut gateway = gateway_with(slow.clone());
        gateway.set_request_timeout(Duration::from_millis(5));
        let err = gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("timeout must fail");
        assert!(err.contains("timed out"), "{err}");
        assert_eq!(slow.requests.lock().unwrap().len(), 1);

        // A caller-supplied initiator never reaches the wire: this
        // client is the agent tool.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{"connector": "gmail", "status": "initiated"}],
                "summary": {"total": 1, "active": 0, "initiated": 1, "failed": 0},
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        let minted = gateway
            .mint(json!({"connectors": ["gmail"], "initiator": "portal"}))
            .await
            .expect("mint validates and returns the envelope");
        assert_eq!(minted["summary"]["initiated"], json!(1));
        assert_eq!(minted["results"][0]["status"], json!("initiated"));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(json_body_of(&requests[0])["initiator"], json!("agent_tool"));
    }

    #[tokio::test]
    async fn connector_account_path_is_encoded_once() {
        // The account id is one path segment: its slash is encoded
        // exactly once, never double-encoded or left raw.
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, account("conn/abc"))]);
        let gateway = gateway_with(fake.clone());
        let renamed = gateway
            .rename("conn/abc", "work")
            .await
            .expect("rename returns the account");
        assert_eq!(renamed["connectionId"], json!("conn/abc"));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "PATCH");
        assert_eq!(
            requests[0].url,
            "https://portal.example.test/api/v1/connectors/accounts/conn%2Fabc"
        );
        assert!(
            !requests[0].url.contains("%252F"),
            "double-encoded: {}",
            requests[0].url
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        assert_eq!(json_body_of(&requests[0]), &json!({"alias": "work"}));

        // The accounts inventory is a plain GET returning the array.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"accounts": [account("one"), account("two")]}),
        )]);
        let gateway = gateway_with(fake.clone());
        let accounts = gateway
            .accounts()
            .await
            .expect("accounts returns the array");
        assert_eq!(accounts.as_array().unwrap().len(), 2);
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "GET");
        assert_eq!(
            requests[0].url,
            "https://portal.example.test/api/v1/connectors/accounts"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
    }

    #[tokio::test]
    async fn connector_origin_validation() {
        let fake = FakeHttp::new(vec![]);
        let http: Arc<dyn HttpTransport> = fake;
        let portal = "https://portal.example.test".to_string();
        let gateway = "https://gateway.example.test".to_string();
        let bearer = "test-bearer".to_string();

        // Plain HTTP to a non-loopback host is refused, as are
        // missing schemes, userinfo, queries, fragments and hosts.
        for bad in [
            "http://gateway.example.test",
            "gateway.example.test",
            "ftp://gateway.example.test",
            "https://user@gateway.example.test",
            "https://user:pass@gateway.example.test:443/x",
            "https://gateway.example.test/?x=1",
            "https://gateway.example.test/#frag",
            "https://",
            "https:// ",
            "",
        ] {
            assert!(
                ConnectorGateway::new(
                    http.clone(),
                    bad.to_string(),
                    portal.clone(),
                    bearer.clone()
                )
                .is_err(),
                "gateway origin {bad:?} must fail"
            );
        }
        // The portal origin is held to the same rule.
        assert!(
            ConnectorGateway::new(
                http.clone(),
                gateway.clone(),
                "http://portal.example.test".to_string(),
                bearer.clone(),
            )
            .is_err(),
            "portal http must fail"
        );
        // The bearer must be present: an empty token fails fast.
        assert!(
            ConnectorGateway::new(
                http.clone(),
                gateway.clone(),
                portal.clone(),
                "  ".to_string()
            )
            .is_err(),
            "blank bearer must fail"
        );

        // Loopback HTTP exists for tests, brackets included.
        for good in [
            "http://127.0.0.1:9",
            "http://localhost:9",
            "http://[::1]:9",
            "https://gateway.example.test",
            "https://gateway.example.test:8443/deep/prefix/",
        ] {
            assert!(
                ConnectorGateway::new(
                    http.clone(),
                    good.to_string(),
                    portal.clone(),
                    bearer.clone(),
                )
                .is_ok(),
                "gateway origin {good:?} must parse"
            );
        }
    }

    #[tokio::test]
    async fn connector_prefix_join_and_response_cap() {
        // A path prefix on either origin is kept exactly once.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, json!({"items": [], "nextCursor": null})),
            FakeHttp::ok(200, json!({"accounts": []})),
        ]);
        let prefixed = ConnectorGateway::new(
            fake.clone(),
            "https://gateway.example.test/deep/prefix/".to_string(),
            "https://portal.example.test/base".to_string(),
            "test-bearer".to_string(),
        )
        .expect("prefixed origins parse");
        prefixed.list().await.expect("prefixed list works");
        prefixed.accounts().await.expect("prefixed accounts work");
        let requests = fake.requests();
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/deep/prefix/v1/connectors?limit=50"
        );
        assert_eq!(
            requests[1].url,
            "https://portal.example.test/base/api/v1/connectors/accounts"
        );

        // A body over the 2 MiB cap never reaches the caller.
        let big = FakeHttp::new(vec![Ok(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: vec![b'x'; 2 * 1024 * 1024 + 1],
        })]);
        let gateway = gateway_with(big.clone());
        gateway
            .accounts()
            .await
            .expect_err("oversize body must fail");
        assert_eq!(big.requests().len(), 1);
    }

    #[tokio::test]
    async fn connector_rename_conflict_vs_missing() {
        // A missing account keeps its own machine-readable message.
        let fake = FakeHttp::new(vec![FakeHttp::ok(404, json!({"error": "not_found"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("gone", "work")
            .await
            .expect_err("404 rename must fail");
        assert!(err.contains("connector account not found"), "{err}");
        assert!(!err.contains("not_found"), "response body leaked: {err}");

        // An alias conflict keeps its own message, distinct from missing.
        let fake = FakeHttp::new(vec![FakeHttp::ok(409, json!({"error": "conflict"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("conn/abc", "taken")
            .await
            .expect_err("409 rename must fail");
        assert!(err.contains("connector account alias conflict"), "{err}");

        // Other failures stay status-only.
        let fake = FakeHttp::new(vec![FakeHttp::ok(500, json!({"error": "boom"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("conn/abc", "work")
            .await
            .expect_err("500 rename must fail");
        assert!(err.contains("500"), "{err}");
        assert!(!err.contains("boom"), "response body leaked: {err}");
    }

    #[tokio::test]
    async fn connector_responses_validate_shapes() {
        // A list page without an items array is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, json!({"items": {}}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("bad items must fail");
        assert!(err.contains("invalid connector list response"), "{err}");

        // An item without a connector slug is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"items": [{"enabled": true}], "nextCursor": null}),
        )]);
        let gateway = gateway_with(fake.clone());
        gateway
            .list()
            .await
            .expect_err("item without slug must fail");

        // An unknown connectionStatus breaks the page contract.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"items": [{"connector": "gmail", "connectionStatus": "bogus"}]}),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("bogus status must fail");
        assert!(err.contains("unknown connectionStatus"), "{err}");
        assert!(!err.contains("bogus"), "payload value leaked: {err}");

        // An account outside the six gateway statuses is refused.
        let mut bad = account("one");
        bad["status"] = json!("bogus");
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, json!({"accounts": [bad]}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .accounts()
            .await
            .expect_err("bogus status must fail");
        assert!(err.contains("unknown status"), "{err}");

        // A mint result outside its three states is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{"connector": "gmail", "status": "bogus"}],
                "summary": {},
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("bogus mint status must fail");

        // A non-JSON body is refused without echoing bytes.
        let fake = FakeHttp::new(vec![Ok(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: b"<html>nope</html>".to_vec(),
        })]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.accounts().await.expect_err("html must fail");
        assert!(err.contains("not JSON"), "{err}");
        assert!(!err.contains("nope"), "payload bytes leaked: {err}");
    }

    #[tokio::test]
    async fn connector_search_schemas_and_execute_wire() {
        // Search posts useCase queries and returns the envelope.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{"index": 0, "useCase": "gmail send email", "tools": ["GMAIL_SEND_EMAIL"]}],
                "schemas": {"GMAIL_SEND_EMAIL": {"connector": "gmail", "tool": "GMAIL_SEND_EMAIL"}},
                "connections": [{"connector": "gmail", "connected": true}],
                "nextSteps": ["call the tool"],
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        let hits = gateway
            .search(&["gmail send email".to_string()])
            .await
            .expect("search returns the envelope");
        assert_eq!(hits["results"][0]["tools"], json!(["GMAIL_SEND_EMAIL"]));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors/search"
        );
        assert_eq!(
            json_body_of(&requests[0]),
            &json!({"queries": [{"useCase": "gmail send email"}]})
        );
        assert_eq!(
            auth_of(&requests[0]),
            Some(format!("Bearer {}", "test-bearer").as_str())
        );

        // Schemas posts the requested vendor slugs verbatim.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "schemas": {"GMAIL_SEND_EMAIL": {"connector": "gmail", "tool": "GMAIL_SEND_EMAIL"}},
                "notFound": [],
                "suggestions": {},
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        gateway
            .schemas(&["GMAIL_SEND_EMAIL".to_string()])
            .await
            .expect("schemas returns the envelope");
        let requests = fake.requests();
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors/schemas"
        );
        assert_eq!(
            json_body_of(&requests[0]),
            &json!({"tools": ["GMAIL_SEND_EMAIL"]})
        );

        // Execute posts the single-call envelope — never an
        // `account` field — and returns the normalized result,
        // dataUse requirements included.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"result": {
                "connector": "gmail",
                "tool": "GMAIL_SEND_EMAIL",
                "data": {"id": 1},
                "account": "work",
                "dataUse": {"requires": ["no_training"]},
            }}),
        )]);
        let gateway = gateway_with(fake.clone());
        let result = gateway
            .execute("gmail", "GMAIL_SEND_EMAIL", json!({"to": "a@b.c"}))
            .await
            .expect("execute returns the result");
        assert_eq!(result["data"], json!({"id": 1}));
        assert_eq!(result["account"], json!("work"));
        assert_eq!(result["dataUse"]["requires"], json!(["no_training"]));
        let requests = fake.requests();
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors/execute"
        );
        let sent = json_body_of(&requests[0]);
        assert_eq!(sent["call"]["connector"], json!("gmail"));
        assert_eq!(sent["call"]["tool"], json!("GMAIL_SEND_EMAIL"));
        assert_eq!(sent["call"]["arguments"], json!({"to": "a@b.c"}));
        assert!(
            sent["call"].get("account").is_none(),
            "envelope account: {sent}"
        );

        // A per-call failure keeps its gateway code and link.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            409,
            json!({
                "code": "CONNECTION_REQUIRED",
                "message": "Connect Gmail first.",
                "connector": "gmail",
                "connectUrl": "https://example.test/connect",
                "family": "product",
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .execute("gmail", "GMAIL_SEND_EMAIL", json!({}))
            .await
            .expect_err("409 execute must fail per-call");
        assert_eq!(err.payload["code"], json!("CONNECTION_REQUIRED"));
        assert_eq!(
            err.payload["connectUrl"],
            json!("https://example.test/connect")
        );
        assert_eq!(err.payload["family"], json!("product"));

        // The family falls back to the wire table when the
        // gateway sends none.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            404,
            json!({"code": "TOOL_NOT_FOUND", "message": "gone"}),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .execute("gmail", "GMAIL_SEND_EMAIL", json!({}))
            .await
            .expect_err("404 execute must fail per-call");
        assert_eq!(err.payload["code"], json!("TOOL_NOT_FOUND"));
        assert_eq!(err.payload["family"], json!("product"));

        // A route failure stays status-only: no body bytes leak.
        let fake = FakeHttp::new(vec![Ok(HttpResponse {
            status: 500,
            headers: Vec::new(),
            body: b"<html>secret-body</html>".to_vec(),
        })]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .execute("gmail", "GMAIL_SEND_EMAIL", json!({}))
            .await
            .expect_err("500 execute must fail");
        assert_eq!(err.payload["code"], json!("PROVIDER_ERROR"));
        assert!(
            !err.payload.to_string().contains("secret-body"),
            "response body leaked: {}",
            err.payload
        );
        assert_eq!(fake.requests().len(), 1);
    }
}
