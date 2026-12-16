//! Computer-use (CUA) JSONL channel: line-delimited JSON
//! request/response over any `Read + Write` stream pair.
//!
//! Wire format (one JSON object per line, `\n`-terminated):
//!
//! * Request: `{"id":<u64>,"method":"screenshot"|"click"|"type"|"key","params":{…}}`
//! * Success: `{"id":<u64>,"result":{…}}`
//! * Failure: `{"id":<u64>|null,"error":{"code":<string>,"message":<string>}}`
//!
//! This mirrors the Python cua-driver daemon protocol
//! (`tools/computer_use/cua_backend_daemon.py`: `{id, method, params}`
//! frames over a socket, here generalised to stdio-like streams).
//! Action and result shapes follow `tools/computer_use/schema.py`
//! (capture modes `som|vision|ax`, element-or-coordinate click
//! targeting, modifier names) restricted to the four actions this
//! package owns: screenshot, click, type, key. The full Python tool
//! surface (drag, scroll, set_value, focus_app, …) is future work —
//! see crate docs.
//!
//! Robustness: lines are length-capped, UTF-8-checked, and every
//! malformed frame becomes a typed error or an error response —
//! never a panic, never a silent hang on a desynced stream (id
//! mismatches are reported). The client is synchronous/blocking:
//! callers pick the stream (stdio pipes, unix socket, in-memory).

use std::io::{BufRead, BufReader, Read, Write};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Maximum bytes per JSONL frame (screenshot results carry base64
/// images; 16 MiB is generous headroom over downscaled captures).
pub const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Capture mode for screenshots (Python `mode` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptureMode {
    #[default]
    Som,
    Vision,
    Ax,
}

/// Mouse button for clicks (Python `button` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

/// `screenshot` params.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenshotParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<CaptureMode>,
    /// Limit to one app (name/bundle id; `"screen"`/`"desktop"` pass
    /// through to the driver verbatim).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<i64>,
}

/// `click` params. Exactly one target is required at encode time:
/// a 1-based SOM `element` index or pixel `coordinate` `[x, y]`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClickParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<[i64; 2]>,
    #[serde(default, skip_serializing_if = "is_default_button")]
    pub button: MouseButton,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifiers: Vec<String>,
}

fn is_default_button(b: &MouseButton) -> bool {
    *b == MouseButton::Left
}

/// `type` params: literal text to type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeParams {
    pub text: String,
}

/// `key` params: `'+'`-combined key combo, e.g. `"ctrl+alt+t"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyParams {
    pub keys: String,
}

/// One computer-use action (the four this package implements).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuaAction {
    Screenshot(ScreenshotParams),
    Click(ClickParams),
    Type(TypeParams),
    Key(KeyParams),
}

impl CuaAction {
    pub fn method(&self) -> &'static str {
        match self {
            CuaAction::Screenshot(_) => "screenshot",
            CuaAction::Click(_) => "click",
            CuaAction::Type(_) => "type",
            CuaAction::Key(_) => "key",
        }
    }

    fn params_json(&self) -> Result<Value, CuaError> {
        let value = match self {
            CuaAction::Screenshot(p) => serde_json::to_value(p),
            CuaAction::Click(p) => serde_json::to_value(p),
            CuaAction::Type(p) => serde_json::to_value(p),
            CuaAction::Key(p) => serde_json::to_value(p),
        };
        value.map_err(|e| CuaError::InvalidParams(format!("encode failed: {e}")))
    }
}

/// Modifier names accepted by the Python schema
/// (`tools/computer_use/schema.py`).
pub const ALLOWED_MODIFIERS: &[&str] = &[
    "cmd", "shift", "option", "alt", "ctrl", "fn", "win", "windows", "super", "meta",
];

/// Validate an action before it is written to the wire. The client
/// refuses to emit invalid frames; the server side re-validates
/// nothing (the driver owns platform bounds) but the handler can.
pub fn validate_action(action: &CuaAction) -> Result<(), CuaError> {
    match action {
        CuaAction::Screenshot(p) => {
            if let Some(pid) = p.pid
                && pid <= 0
            {
                return Err(CuaError::InvalidParams("pid must be positive".into()));
            }
            if let Some(window_id) = p.window_id
                && window_id < 0
            {
                return Err(CuaError::InvalidParams(
                    "window_id must not be negative".into(),
                ));
            }
            Ok(())
        }
        CuaAction::Click(p) => {
            if p.element.is_none() && p.coordinate.is_none() {
                return Err(CuaError::InvalidParams(
                    "click needs an element index or a coordinate".into(),
                ));
            }
            if let Some([x, y]) = p.coordinate
                && (x < 0 || y < 0)
            {
                return Err(CuaError::InvalidParams(
                    "coordinate values must not be negative".into(),
                ));
            }
            for modifier in &p.modifiers {
                if !ALLOWED_MODIFIERS.contains(&modifier.to_ascii_lowercase().as_str()) {
                    return Err(CuaError::InvalidParams(format!(
                        "unknown modifier {modifier:?}"
                    )));
                }
            }
            Ok(())
        }
        CuaAction::Type(p) => {
            if p.text.is_empty() {
                return Err(CuaError::InvalidParams(
                    "type text must not be empty".into(),
                ));
            }
            Ok(())
        }
        CuaAction::Key(p) => {
            if p.keys.trim().is_empty() || p.keys.split('+').any(|seg| seg.trim().is_empty()) {
                return Err(CuaError::InvalidParams(format!(
                    "invalid key combo {:?}",
                    p.keys
                )));
            }
            Ok(())
        }
    }
}

/// One element from a `som` screenshot's AX overlay. Driver versions
/// vary in which fields they emit, so every field is optional.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Value>,
}

/// Typed `screenshot` result payload.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elements: Vec<ElementInfo>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deduped: bool,
}

/// Generic acknowledgement payload for click/type/key. Driver verdict
/// fields are all optional (Python `_action_payload` carries
/// verified/effect/escalation/path/degraded/code + a verdict ladder).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded: Option<bool>,
}

/// Typed result of a [`CuaChannel::call`].
#[derive(Debug, Clone, PartialEq)]
pub enum CuaResult {
    Screenshot(ScreenshotResult),
    Action(ActionResult),
}

/// Error body returned by the peer (`{"code":…,"message":…}`).
/// Codes arrive as strings or numbers depending on driver version;
/// both normalise to `String`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuaErrorBody {
    #[serde(
        deserialize_with = "de_code_string",
        serialize_with = "ser_code_string"
    )]
    pub code: String,
    pub message: String,
}

fn de_code_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(match &value {
        Value::String(s) => s.clone(),
        Value::Null => "error".to_owned(),
        other => other.to_string(),
    })
}

fn ser_code_string<S>(code: &str, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(code)
}

impl CuaErrorBody {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CuaErrorBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

/// One decoded request frame handed to a [`serve`] handler.
#[derive(Debug, Clone, PartialEq)]
pub struct CuaRequest {
    pub id: u64,
    pub method: String,
    pub params: Value,
}

/// Typed-params view of a request; `Err` carries the offending method
/// so handlers can answer `unknown_method` vs `invalid_params`.
impl CuaRequest {
    pub fn action(&self) -> Result<CuaAction, CuaErrorBody> {
        let invalid = |m: &str| CuaErrorBody::new("invalid_params", format!("bad params for {m}"));
        match self.method.as_str() {
            "screenshot" => serde_json::from_value(self.params.clone())
                .map(CuaAction::Screenshot)
                .map_err(|_| invalid("screenshot")),
            "click" => serde_json::from_value(self.params.clone())
                .map(CuaAction::Click)
                .map_err(|_| invalid("click")),
            "type" => serde_json::from_value(self.params.clone())
                .map(CuaAction::Type)
                .map_err(|_| invalid("type")),
            "key" => serde_json::from_value(self.params.clone())
                .map(CuaAction::Key)
                .map_err(|_| invalid("key")),
            other => Err(CuaErrorBody::new(
                "unknown_method",
                format!("unknown method {other:?}"),
            )),
        }
    }
}

/// Channel failures. Remote errors keep the peer's body verbatim.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CuaError {
    #[error("invalid params: {0}")]
    InvalidParams(String),
    #[error("peer error: {0}")]
    Remote(CuaErrorBody),
    #[error("response id mismatch: expected {expected}, got {got:?}")]
    IdMismatch { expected: u64, got: Option<u64> },
    #[error("malformed frame: {0}")]
    Malformed(String),
    #[error("frame exceeds {0} bytes")]
    LineTooLong(usize),
    #[error("unexpected end of stream")]
    UnexpectedEof,
    #[error("stream io error: {0}")]
    Io(String),
}

/// Read one `\n`-terminated line with a byte cap. `None` at clean EOF
/// with no partial data. A final line without `\n` is still returned.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, CuaError> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| CuaError::Io(format!("read failed: {e}")))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        match available.iter().position(|&b| b == b'\n') {
            Some(pos) => {
                buf.extend_from_slice(&available[..=pos]);
                reader.consume(pos + 1);
                break;
            }
            None => {
                buf.extend_from_slice(available);
                let consumed = available.len();
                reader.consume(consumed);
            }
        }
        if buf.len() > max_bytes {
            return Err(CuaError::LineTooLong(max_bytes));
        }
    }
    if buf.len() > max_bytes {
        return Err(CuaError::LineTooLong(max_bytes));
    }
    let text = String::from_utf8(buf)
        .map_err(|_| CuaError::Malformed("frame is not valid UTF-8".into()))?;
    Ok(Some(text.trim_end_matches(['\n', '\r']).to_owned()))
}

fn write_frame<W: Write>(writer: &mut W, frame: &Value) -> Result<(), CuaError> {
    let mut line = serde_json::to_string(frame)
        .map_err(|e| CuaError::Malformed(format!("encode failed: {e}")))?;
    line.push('\n');
    writer
        .write_all(line.as_bytes())
        .and_then(|()| writer.flush())
        .map_err(|e| CuaError::Io(format!("write failed: {e}")))
}

fn parse_envelope(line: &str) -> Result<Value, CuaError> {
    serde_json::from_str(line).map_err(|e| CuaError::Malformed(format!("invalid JSON: {e}")))
}

fn envelope_id(frame: &Value) -> Option<u64> {
    frame.get("id").and_then(Value::as_u64)
}

/// Synchronous JSONL client over a generic stream pair.
pub struct CuaChannel<R: Read, W: Write> {
    reader: BufReader<R>,
    writer: W,
    next_id: u64,
}

impl<R: Read, W: Write> CuaChannel<R, W> {
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader: BufReader::new(reader),
            writer,
            next_id: 1,
        }
    }

    /// Validate, write one request frame, read and id-check the
    /// response, and decode it into the typed result for `action`.
    pub fn call(&mut self, action: &CuaAction) -> Result<CuaResult, CuaError> {
        validate_action(action)?;
        let result = self.call_raw(action.method(), action.params_json()?)?;
        match action {
            CuaAction::Screenshot(_) => {
                let parsed: ScreenshotResult = serde_json::from_value(result)
                    .map_err(|e| CuaError::Malformed(format!("bad screenshot result: {e}")))?;
                Ok(CuaResult::Screenshot(parsed))
            }
            _ => {
                let parsed: ActionResult = serde_json::from_value(result)
                    .map_err(|e| CuaError::Malformed(format!("bad action result: {e}")))?;
                Ok(CuaResult::Action(parsed))
            }
        }
    }

    /// Low-level round trip returning the raw `result` value.
    /// Used by tests and by callers driving methods beyond the four
    /// typed actions (their params are not validated here).
    pub fn call_raw(&mut self, method: &str, params: Value) -> Result<Value, CuaError> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let frame = json!({ "id": id, "method": method, "params": params });
        write_frame(&mut self.writer, &frame)?;
        let line =
            read_line_bounded(&mut self.reader, MAX_LINE_BYTES)?.ok_or(CuaError::UnexpectedEof)?;
        let frame = parse_envelope(&line)?;
        let got = envelope_id(&frame);
        if got != Some(id) {
            return Err(CuaError::IdMismatch { expected: id, got });
        }
        if let Some(error) = frame.get("error") {
            let body: CuaErrorBody = serde_json::from_value(error.clone())
                .map_err(|e| CuaError::Malformed(format!("bad error body: {e}")))?;
            return Err(CuaError::Remote(body));
        }
        match frame.get("result") {
            Some(result) => Ok(result.clone()),
            None => Err(CuaError::Malformed(
                "response carries neither result nor error".into(),
            )),
        }
    }

    /// Access the writer (e.g. to flush a manually written frame in
    /// tests / custom protocols).
    pub fn writer_mut(&mut self) -> &mut W {
        &mut self.writer
    }
}

/// Serve requests from `reader` to `writer` until EOF. Each decoded
/// request goes to `handler`, whose `Ok` value becomes `result` and
/// whose `Err` becomes the `error` body. Malformed lines get a
/// `parse_error` response with `id: null` and serving continues;
/// blank lines are skipped. An over-long line ends serving with
/// [`CuaError::LineTooLong`] (the stream is desynced beyond repair).
pub fn serve<R: Read, W: Write>(
    reader: R,
    mut writer: W,
    handler: &mut dyn FnMut(&CuaRequest) -> Result<Value, CuaErrorBody>,
) -> Result<(), CuaError> {
    let mut buffered = BufReader::new(reader);
    loop {
        let Some(line) = read_line_bounded(&mut buffered, MAX_LINE_BYTES)? else {
            return Ok(());
        };
        if line.trim().is_empty() {
            continue;
        }
        let frame = match parse_envelope(&line) {
            Ok(frame) => frame,
            Err(_) => {
                let body = CuaErrorBody::new("parse_error", "frame is not valid JSON");
                write_frame(&mut writer, &json!({ "id": null, "error": body }))?;
                continue;
            }
        };
        let Some(id) = envelope_id(&frame) else {
            let body = CuaErrorBody::new("invalid_request", "missing or non-integer id");
            write_frame(&mut writer, &json!({ "id": null, "error": body }))?;
            continue;
        };
        let Some(method) = frame.get("method").and_then(Value::as_str) else {
            let body = CuaErrorBody::new("invalid_request", "missing method");
            write_frame(&mut writer, &json!({ "id": id, "error": body }))?;
            continue;
        };
        let request = CuaRequest {
            id,
            method: method.to_owned(),
            params: frame.get("params").cloned().unwrap_or(Value::Null),
        };
        match handler(&request) {
            Ok(result) => write_frame(&mut writer, &json!({ "id": id, "result": result }))?,
            Err(body) => write_frame(&mut writer, &json!({ "id": id, "error": body }))?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[cfg(unix)]
    use std::time::Duration;

    fn canned_handler(req: &CuaRequest) -> Result<Value, CuaErrorBody> {
        match req.method.as_str() {
            "screenshot" => Ok(json!({
                "image_base64": "aGVsbG8=",
                "width": 800,
                "height": 600,
                "elements": [{ "index": 1, "role": "button", "title": "OK" }],
                "deduped": false
            })),
            "click" | "type" | "key" => Ok(json!({
                "verified": true,
                "verdict": "done"
            })),
            other => Err(CuaErrorBody::new(
                "unknown_method",
                format!("unknown method {other}"),
            )),
        }
    }

    #[test]
    fn validation_matrix() {
        // screenshot: negative ids refused, defaults fine.
        assert!(validate_action(&CuaAction::Screenshot(ScreenshotParams::default())).is_ok());
        assert!(
            validate_action(&CuaAction::Screenshot(ScreenshotParams {
                pid: Some(0),
                ..Default::default()
            }))
            .is_err()
        );
        assert!(
            validate_action(&CuaAction::Screenshot(ScreenshotParams {
                window_id: Some(-1),
                ..Default::default()
            }))
            .is_err()
        );
        // click: target required, coords non-negative, modifiers known.
        assert!(validate_action(&CuaAction::Click(ClickParams::default())).is_err());
        assert!(
            validate_action(&CuaAction::Click(ClickParams {
                element: Some(3),
                ..Default::default()
            }))
            .is_ok()
        );
        assert!(
            validate_action(&CuaAction::Click(ClickParams {
                coordinate: Some([10, 20]),
                modifiers: vec!["ctrl".into(), "SHIFT".into()],
                ..Default::default()
            }))
            .is_ok()
        );
        assert!(
            validate_action(&CuaAction::Click(ClickParams {
                coordinate: Some([-1, 20]),
                ..Default::default()
            }))
            .is_err()
        );
        assert!(
            validate_action(&CuaAction::Click(ClickParams {
                element: Some(1),
                modifiers: vec!["hyper".into()],
                ..Default::default()
            }))
            .is_err()
        );
        // type / key.
        assert!(
            validate_action(&CuaAction::Type(TypeParams {
                text: String::new()
            }))
            .is_err()
        );
        assert!(validate_action(&CuaAction::Type(TypeParams { text: "hi".into() })).is_ok());
        assert!(
            validate_action(&CuaAction::Key(KeyParams {
                keys: "ctrl+alt+t".into()
            }))
            .is_ok()
        );
        for bad in ["", " ", "ctrl+", "+a", "ctrl++a"] {
            assert!(
                validate_action(&CuaAction::Key(KeyParams {
                    keys: bad.to_owned()
                }))
                .is_err(),
                "must refuse keys {bad:?}"
            );
        }
    }

    #[test]
    fn request_encoding_shape() {
        let action = CuaAction::Click(ClickParams {
            element: Some(2),
            coordinate: None,
            button: MouseButton::Right,
            modifiers: vec!["ctrl".into()],
        });
        let frame = json!({ "id": 7u64, "method": action.method(), "params": action.params_json().unwrap() });
        assert_eq!(frame["method"], "click");
        assert_eq!(frame["params"]["element"], 2);
        assert_eq!(frame["params"]["button"], "right");
        assert_eq!(frame["params"]["modifiers"][0], "ctrl");
        assert!(frame["params"].get("coordinate").is_none());
        let shot = CuaAction::Screenshot(ScreenshotParams {
            mode: Some(CaptureMode::Ax),
            ..Default::default()
        });
        let params = shot.params_json().unwrap();
        assert_eq!(params["mode"], "ax");
    }

    #[test]
    fn invalid_action_writes_nothing() {
        let mut out: Vec<u8> = Vec::new();
        let input: &[u8] = b"";
        let mut ch = CuaChannel::new(Cursor::new(input.to_vec()), &mut out);
        let bad = CuaAction::Click(ClickParams::default());
        assert!(matches!(ch.call(&bad), Err(CuaError::InvalidParams(_))));
        drop(ch);
        assert!(out.is_empty(), "nothing may be written for invalid params");
    }

    #[test]
    fn serve_tolerates_garbage_then_valid_frame() {
        let input = Cursor::new(
            b"this is not json\n\n{\"id\":9,\"method\":\"screenshot\",\"params\":{}}\n".to_vec(),
        );
        let mut output: Vec<u8> = Vec::new();
        let mut handler = |req: &CuaRequest| canned_handler(req);
        serve(input, &mut output, &mut handler).unwrap();
        let text = String::from_utf8(output).unwrap();
        let mut lines = text.lines();
        let first: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(first["id"], Value::Null);
        assert_eq!(first["error"]["code"], "parse_error");
        let second: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(second["id"], 9);
        assert_eq!(second["result"]["width"], 800);
        assert!(lines.next().is_none());
    }

    #[test]
    fn serve_eof_and_bad_envelopes() {
        // Clean EOF: no output, Ok.
        let mut out: Vec<u8> = Vec::new();
        let mut h = |req: &CuaRequest| canned_handler(req);
        serve(Cursor::new(Vec::<u8>::new()), &mut out, &mut h).unwrap();
        assert!(out.is_empty());
        // Missing id / missing method become invalid_request frames.
        let input =
            Cursor::new(b"{\"method\":\"key\",\"params\":{}}\n{\"id\":3,\"params\":{}}\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let mut h = |req: &CuaRequest| canned_handler(req);
        serve(input, &mut out, &mut h).unwrap();
        let text = String::from_utf8(out).unwrap();
        let frames: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0]["error"]["code"], "invalid_request");
        assert_eq!(frames[1]["id"], 3);
        assert_eq!(frames[1]["error"]["code"], "invalid_request");
    }

    #[test]
    fn bounded_line_reader_caps_and_rejects_non_utf8() {
        let mut r = BufReader::new(Cursor::new(vec![b'x'; 64]));
        assert!(matches!(
            read_line_bounded(&mut r, 16),
            Err(CuaError::LineTooLong(16))
        ));
        let mut r = BufReader::new(Cursor::new(vec![0xff, 0xfe, b'\n']));
        assert!(matches!(
            read_line_bounded(&mut r, 16),
            Err(CuaError::Malformed(_))
        ));
        let mut r = BufReader::new(Cursor::new(b"one\ntwo".to_vec()));
        assert_eq!(read_line_bounded(&mut r, 16).unwrap(), Some("one".into()));
        assert_eq!(read_line_bounded(&mut r, 16).unwrap(), Some("two".into()));
        assert_eq!(read_line_bounded(&mut r, 16).unwrap(), None);
    }

    #[test]
    fn error_code_numeric_and_string_both_decode() {
        let a: CuaErrorBody = serde_json::from_str(r#"{"code":-32601,"message":"nope"}"#).unwrap();
        assert_eq!(a.code, "-32601");
        let b: CuaErrorBody =
            serde_json::from_str(r#"{"code":"unknown_method","message":"nope"}"#).unwrap();
        assert_eq!(b.code, "unknown_method");
        let encoded = serde_json::to_string(&b).unwrap();
        assert!(encoded.contains("\"unknown_method\""));
    }

    #[cfg(unix)]
    #[test]
    fn duplex_roundtrip_all_four_actions() {
        use std::os::unix::net::UnixStream;

        let (client_side, server_side) = UnixStream::pair().unwrap();
        let server = std::thread::spawn(move || {
            let writer = server_side.try_clone().unwrap();
            let mut handler = |req: &CuaRequest| canned_handler(req);
            serve(server_side, writer, &mut handler)
        });
        let mut ch = CuaChannel::new(client_side.try_clone().unwrap(), client_side);
        // screenshot
        let r = ch
            .call(&CuaAction::Screenshot(ScreenshotParams {
                mode: Some(CaptureMode::Som),
                ..Default::default()
            }))
            .unwrap();
        match r {
            CuaResult::Screenshot(s) => {
                assert_eq!(s.width, Some(800));
                assert_eq!(s.image_base64.as_deref(), Some("aGVsbG8="));
                assert_eq!(s.elements.len(), 1);
                assert_eq!(s.elements[0].title.as_deref(), Some("OK"));
            }
            other => panic!("expected screenshot result, got {other:?}"),
        }
        // click / type / key acks
        for action in [
            CuaAction::Click(ClickParams {
                element: Some(1),
                ..Default::default()
            }),
            CuaAction::Type(TypeParams {
                text: "hello".into(),
            }),
            CuaAction::Key(KeyParams {
                keys: "return".into(),
            }),
        ] {
            match ch.call(&action).unwrap() {
                CuaResult::Action(a) => assert_eq!(a.verified, Some(true)),
                other => panic!("expected action ack, got {other:?}"),
            }
        }
        // Unknown method surfaces the peer error body.
        let err = ch.call_raw("explode", json!({})).unwrap_err();
        assert!(
            matches!(err, CuaError::Remote(ref b) if b.code == "unknown_method"),
            "{err:?}"
        );
        drop(ch);
        server.join().unwrap().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn id_mismatch_is_reported_not_panicked() {
        use std::io::Write as _;
        use std::os::unix::net::UnixStream;

        let (client_side, mut server_side) = UnixStream::pair().unwrap();
        let server = std::thread::spawn(move || {
            // Read the request, reply with a wildly wrong id.
            let mut reader = BufReader::new(server_side.try_clone().unwrap());
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            let _ = writeln!(server_side, "{{\"id\":999,\"result\":{{}}}}");
            let _ = server_side.flush();
            std::thread::sleep(Duration::from_millis(30));
        });
        let mut ch = CuaChannel::new(client_side.try_clone().unwrap(), client_side);
        let err = ch
            .call(&CuaAction::Key(KeyParams {
                keys: "escape".into(),
            }))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CuaError::IdMismatch {
                    expected: 1,
                    got: Some(999)
                }
            ),
            "{err:?}"
        );
        drop(ch);
        server.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn malformed_response_is_typed_error() {
        use std::io::Write as _;
        use std::os::unix::net::UnixStream;

        let (client_side, mut server_side) = UnixStream::pair().unwrap();
        let server = std::thread::spawn(move || {
            let mut reader = BufReader::new(server_side.try_clone().unwrap());
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            let _ = writeln!(server_side, "definitely not json");
            let _ = server_side.flush();
            std::thread::sleep(Duration::from_millis(30));
        });
        let mut ch = CuaChannel::new(client_side.try_clone().unwrap(), client_side);
        let err = ch
            .call(&CuaAction::Type(TypeParams { text: "x".into() }))
            .unwrap_err();
        assert!(matches!(err, CuaError::Malformed(_)), "{err:?}");
        drop(ch);
        server.join().unwrap();
    }
}
