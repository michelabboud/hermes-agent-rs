//! Minimal JSON-RPC 2.0 / LSP message shapes and classification.
//!
//! Ported semantics from Python `agent/lsp/protocol.py`: message kinds
//! are request (method + id), notification (method, no id), response
//! (id, no method) and invalid (everything else); error codes include
//! `-32801` ContentModified and `-32601` MethodNotFound.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// JSON-RPC parse error.
pub const PARSE_ERROR: i64 = -32700;
/// JSON-RPC invalid request.
pub const INVALID_REQUEST: i64 = -32600;
/// JSON-RPC method not found.
pub const METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC internal error.
pub const INTERNAL_ERROR: i64 = -32603;
/// LSP server not yet initialized (requests before `initialize`).
pub const SERVER_NOT_INITIALIZED: i64 = -32002;
/// LSP content modified (Python `ERROR_CONTENT_MODIFIED`).
pub const CONTENT_MODIFIED: i64 = -32801;
/// Request cancelled by the client.
pub const REQUEST_CANCELLED: i64 = -32800;

/// A JSON-RPC error object.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RpcError {
    /// Numeric error code.
    pub code: i64,
    /// Human-readable message.
    pub message: String,
    /// Optional structured data.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub data: Option<Value>,
}

impl RpcError {
    /// Build an error without data.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }
}

/// Response to a request. Exactly one of `result` / `error` is set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RpcResponse {
    /// Echoed request id (may be null for parse errors).
    pub id: Value,
    /// Success payload (absent on error).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub result: Option<Value>,
    /// Error payload (absent on success).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    /// Success response with `result` (use `Value::Null` for null).
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Error response.
    pub fn err(id: Value, error: RpcError) -> Self {
        Self {
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Build a request object for the backend language server.
pub fn make_request(id: i64, method: &str, params: Value) -> Value {
    serde_json::json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// Build a notification object.
pub fn make_notification(method: &str, params: Value) -> Value {
    serde_json::json!({"jsonrpc": "2.0", "method": method, "params": params})
}

/// Classification of one decoded JSON value (Python `classify_message`).
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    /// Request: has `method` and `id`.
    Request {
        /// Request id (number, string, or null — echoed verbatim).
        id: Value,
        /// Method name.
        method: String,
        /// Params (defaults to null when absent).
        params: Value,
    },
    /// Notification: has `method`, no `id`.
    Notification {
        /// Method name.
        method: String,
        /// Params (defaults to null when absent).
        params: Value,
    },
    /// Response: has `id`, no `method`.
    Response {
        /// Echoed id.
        id: Value,
        /// Parsed response (result or error).
        response: RpcResponse,
    },
    /// Not a valid JSON-RPC message.
    Invalid(String),
}

/// Classify a decoded JSON value. Never panics.
pub fn classify(msg: &Value) -> Message {
    let Some(obj) = msg.as_object() else {
        return Message::Invalid("message is not a JSON object".to_string());
    };
    let method = obj.get("method").and_then(Value::as_str);
    let id = obj.get("id").cloned();
    match (method, id) {
        (Some(m), Some(id)) => Message::Request {
            id,
            method: m.to_string(),
            params: obj.get("params").cloned().unwrap_or(Value::Null),
        },
        (Some(m), None) => Message::Notification {
            method: m.to_string(),
            params: obj.get("params").cloned().unwrap_or(Value::Null),
        },
        (None, Some(id)) => {
            let response = RpcResponse {
                id: id.clone(),
                result: obj.get("result").cloned(),
                error: serde_json::from_value(obj.get("error").cloned().unwrap_or(Value::Null))
                    .ok(),
            };
            Message::Response { id, response }
        }
        (None, None) => Message::Invalid("message has neither method nor id".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_request_notification_response_invalid() {
        assert!(matches!(
            classify(
                &serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
            ),
            Message::Request { .. }
        ));
        assert!(matches!(
            classify(&serde_json::json!({"jsonrpc":"2.0","method":"exit"})),
            Message::Notification { .. }
        ));
        assert!(matches!(
            classify(&serde_json::json!({"jsonrpc":"2.0","id":1,"result":null})),
            Message::Response { .. }
        ));
        assert!(matches!(
            classify(&serde_json::json!({"jsonrpc":"2.0"})),
            Message::Invalid(_)
        ));
        assert!(matches!(
            classify(&serde_json::json!(42)),
            Message::Invalid(_)
        ));
        assert!(matches!(
            classify(&serde_json::json!([1, 2])),
            Message::Invalid(_)
        ));
    }

    #[test]
    fn response_serializes_result_without_error_key() {
        let v = serde_json::to_value(RpcResponse::ok(
            serde_json::json!(7),
            serde_json::json!(null),
        ))
        .unwrap();
        assert_eq!(v["id"], 7);
        assert!(v.get("result").is_some());
        assert!(v.get("error").is_none());
        let v = serde_json::to_value(RpcResponse::err(
            Value::Null,
            RpcError::new(PARSE_ERROR, "bad frame"),
        ))
        .unwrap();
        assert_eq!(v["error"]["code"], PARSE_ERROR);
        assert!(v.get("result").is_none());
    }

    #[test]
    fn error_round_trips_through_classify() {
        let msg = serde_json::json!({"jsonrpc":"2.0","id":"abc","error":{"code":-32601,"message":"nope"}});
        match classify(&msg) {
            Message::Response { response, .. } => {
                let e = response.error.expect("error present");
                assert_eq!(e.code, METHOD_NOT_FOUND);
                assert_eq!(e.message, "nope");
            }
            other => panic!("expected response, got {other:?}"),
        }
    }
}
