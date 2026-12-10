//! Typed channel names, per-channel payload validators, handlers, and
//! the channel registry.
//!
//! Channel names mirror the upstream Electron preload surface
//! (`apps/desktop/electron/preload.ts`): colon-namespaced strings such
//! as `hermes:connection`, `hermes:window:openSession`,
//! `hermes:ui-preferences:write`. The registry holds Rust-side
//! contracts only; no Electron IPC is performed here.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

/// Maximum channel-name length in bytes.
pub const MAX_CHANNEL_NAME_LEN: usize = 128;

/// A validated, colon-namespaced channel name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChannelName(String);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid channel name {name:?}: {reason}")]
pub struct ChannelNameError {
    pub name: String,
    pub reason: String,
}

impl ChannelName {
    /// Validate a namespaced channel name: 1..=128 bytes of ASCII
    /// alphanumerics plus `:`, `_`, `-`, `.`; must contain at least one
    /// `:` namespace separator; no leading/trailing `:` and no empty
    /// (`::`) segment.
    pub fn new(raw: &str) -> Result<Self, ChannelNameError> {
        let err = |reason: &str| ChannelNameError {
            name: raw.to_string(),
            reason: reason.to_string(),
        };
        if raw.is_empty() {
            return Err(err("name is empty"));
        }
        if raw.len() > MAX_CHANNEL_NAME_LEN {
            return Err(err("name exceeds 128 bytes"));
        }
        if !raw.is_ascii() {
            return Err(err("name must be ASCII"));
        }
        if !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-' | b'.'))
        {
            return Err(err("name contains a forbidden character"));
        }
        if raw.starts_with(':') || raw.ends_with(':') {
            return Err(err("name must not start or end with ':'"));
        }
        if raw.starts_with('.') || raw.ends_with('.') {
            return Err(err("name must not start or end with '.'"));
        }
        if raw.contains("::") {
            return Err(err("name contains an empty segment"));
        }
        if !raw.contains(':') {
            return Err(err("name must be namespaced (contain ':')"));
        }
        Ok(Self(raw.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ChannelName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ChannelName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Whether a channel may carry mutations. Read-only channels must
/// never invoke mutation handlers (enforced by the mutation guard in
/// the router).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelKind {
    ReadOnly,
    Mutating,
}

/// A payload validation failure for one channel.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ValidationError {
    pub message: String,
}

impl ValidationError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Per-channel payload validator. Validators see the decoded JSON
/// payload and return a typed error; they never panic on malformed
/// payloads.
pub trait PayloadValidator: Send + Sync {
    fn validate(&self, payload: &Value) -> Result<(), ValidationError>;
}

/// Accepts every payload.
#[derive(Debug, Clone, Copy, Default)]
pub struct AcceptAny;

impl PayloadValidator for AcceptAny {
    fn validate(&self, _payload: &Value) -> Result<(), ValidationError> {
        Ok(())
    }
}

/// Requires a JSON object payload.
#[derive(Debug, Clone, Copy, Default)]
pub struct RequireObject;

impl PayloadValidator for RequireObject {
    fn validate(&self, payload: &Value) -> Result<(), ValidationError> {
        if payload.is_object() {
            Ok(())
        } else {
            Err(ValidationError::new("payload must be a JSON object"))
        }
    }
}

/// Requires no payload: JSON `null` or an empty object.
#[derive(Debug, Clone, Copy, Default)]
pub struct RequireNoPayload;

impl PayloadValidator for RequireNoPayload {
    fn validate(&self, payload: &Value) -> Result<(), ValidationError> {
        let ok = payload.is_null() || payload.as_object().is_some_and(|o| o.is_empty());
        if ok {
            Ok(())
        } else {
            Err(ValidationError::new("payload must be empty (null or {})"))
        }
    }
}

/// Requires a JSON object containing every listed field (presence
/// only; value shapes are the handler's business).
#[derive(Debug, Clone)]
pub struct RequireFields {
    fields: Vec<String>,
}

impl RequireFields {
    pub fn try_new(fields: &[&str]) -> Result<Self, ValidationError> {
        if fields.iter().any(|f| f.trim().is_empty()) {
            return Err(ValidationError::new(
                "required field names must be non-empty",
            ));
        }
        Ok(Self {
            fields: fields.iter().map(|f| (*f).to_string()).collect(),
        })
    }
}

impl PayloadValidator for RequireFields {
    fn validate(&self, payload: &Value) -> Result<(), ValidationError> {
        let Some(obj) = payload.as_object() else {
            return Err(ValidationError::new("payload must be a JSON object"));
        };
        for field in &self.fields {
            if !obj.contains_key(field) {
                return Err(ValidationError::new(format!(
                    "payload missing required field: {field}"
                )));
            }
        }
        Ok(())
    }
}

/// Adapts a closure into a validator.
pub struct ValidatorFn<F>
where
    F: Fn(&Value) -> Result<(), ValidationError> + Send + Sync,
{
    f: F,
}

pub fn validator_fn<F>(f: F) -> Box<dyn PayloadValidator>
where
    F: Fn(&Value) -> Result<(), ValidationError> + Send + Sync + 'static,
{
    Box::new(ValidatorFn { f })
}

impl<F> PayloadValidator for ValidatorFn<F>
where
    F: Fn(&Value) -> Result<(), ValidationError> + Send + Sync,
{
    fn validate(&self, payload: &Value) -> Result<(), ValidationError> {
        (self.f)(payload)
    }
}

/// A handler failure, surfaced as a typed bridge error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct HandlerError {
    pub message: String,
}

impl HandlerError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Channel handler. [`ChannelHandler::is_mutation`] marks handlers
/// that mutate state; the mutation guard rejects them on read-only
/// channels before invocation.
pub trait ChannelHandler: Send + Sync {
    fn is_mutation(&self) -> bool {
        false
    }
    fn handle(&self, payload: &Value) -> Result<Value, HandlerError>;
}

/// Handler that does nothing and replies `null`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopHandler;

impl ChannelHandler for NoopHandler {
    fn handle(&self, _payload: &Value) -> Result<Value, HandlerError> {
        Ok(Value::Null)
    }
}

/// Adapts a closure into a handler with an explicit mutation flag.
pub struct HandlerFn<F>
where
    F: Fn(&Value) -> Result<Value, HandlerError> + Send + Sync,
{
    mutating: bool,
    f: F,
}

pub fn handler_fn<F>(mutating: bool, f: F) -> Box<dyn ChannelHandler>
where
    F: Fn(&Value) -> Result<Value, HandlerError> + Send + Sync + 'static,
{
    Box::new(HandlerFn { mutating, f })
}

impl<F> ChannelHandler for HandlerFn<F>
where
    F: Fn(&Value) -> Result<Value, HandlerError> + Send + Sync,
{
    fn is_mutation(&self) -> bool {
        self.mutating
    }
    fn handle(&self, payload: &Value) -> Result<Value, HandlerError> {
        (self.f)(payload)
    }
}

/// One registered channel: kind, validator, and handler.
pub struct ChannelRegistration {
    pub kind: ChannelKind,
    pub validator: Box<dyn PayloadValidator>,
    pub handler: Box<dyn ChannelHandler>,
}

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("channel already registered: {0}")]
    DuplicateChannel(String),
    #[error("invalid channel name: {0}")]
    InvalidChannelName(#[from] ChannelNameError),
}

/// Registry of typed channels. Duplicate registration is rejected so
/// a bridge surface cannot silently shadow a channel at startup.
#[derive(Default)]
pub struct ChannelRegistry {
    channels: BTreeMap<ChannelName, ChannelRegistration>,
}

impl ChannelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        name: ChannelName,
        registration: ChannelRegistration,
    ) -> Result<(), RegistryError> {
        if self.channels.contains_key(&name) {
            return Err(RegistryError::DuplicateChannel(name.to_string()));
        }
        self.channels.insert(name, registration);
        Ok(())
    }

    /// Convenience: parse `name` and register in one call.
    pub fn register_named(
        &mut self,
        name: &str,
        kind: ChannelKind,
        validator: Box<dyn PayloadValidator>,
        handler: Box<dyn ChannelHandler>,
    ) -> Result<(), RegistryError> {
        let name = ChannelName::new(name)?;
        self.register(
            name,
            ChannelRegistration {
                kind,
                validator,
                handler,
            },
        )
    }

    pub fn get(&self, name: &ChannelName) -> Option<&ChannelRegistration> {
        self.channels.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        match ChannelName::new(name) {
            Ok(parsed) => self.channels.contains_key(&parsed),
            Err(_) => false,
        }
    }

    pub fn len(&self) -> usize {
        self.channels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Registered channel names in sorted order.
    pub fn names(&self) -> Vec<String> {
        self.channels.keys().map(|n| n.to_string()).collect()
    }
}
