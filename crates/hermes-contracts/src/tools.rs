//! Tool registry contract: register, list, describe, dispatch.
//!
//! Placing this trait in the storage-free contracts crate dissolves the
//! agent-core <-> tools cycle in the Wave 0 freeze: the agent loop depends on
//! [`ToolRegistry`] here, and the tools crate implements it without either
//! side naming the other's concrete types.

use serde::{Deserialize, Serialize};

use crate::ContractsResult;

/// Static description of one tool, as exposed to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Tool name dispatched by [`ToolRegistry::dispatch`].
    pub name: String,
    /// Human/model-facing purpose description.
    pub description: String,
    /// JSON Schema object describing the call arguments.
    pub parameters: serde_json::Value,
}

/// One tool invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Name of the tool to run.
    pub name: String,
    /// Arguments object (validated against [`ToolSpec::parameters`]).
    pub arguments: serde_json::Value,
}

/// Registry of callable tools.
///
/// Registration and lookup are synchronous in-memory operations; only
/// [`dispatch`](ToolRegistry::dispatch) performs work and is async.
/// Implementations must return [`ContractsError::NotFound`] (kind `"tool"`)
/// for unknown names in `describe`-as-error contexts and `dispatch`; the
/// `Option`-returning `describe` here is the non-failing lookup form.
#[async_trait::async_trait]
pub trait ToolRegistry: Send + Sync {
    /// Register (or replace) one tool definition.
    fn register(&self, spec: ToolSpec) -> ContractsResult<()>;

    /// List every registered tool spec, in registration-independent order.
    fn list(&self) -> Vec<ToolSpec>;

    /// Look up one tool definition by name.
    fn describe(&self, name: &str) -> Option<ToolSpec>;

    /// Execute one tool call and return its result value.
    async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractsError;
    use std::collections::HashMap;
    use std::sync::Mutex;

    struct FakeRegistry {
        tools: Mutex<HashMap<String, ToolSpec>>,
    }

    #[async_trait::async_trait]
    impl ToolRegistry for FakeRegistry {
        fn register(&self, spec: ToolSpec) -> ContractsResult<()> {
            self.tools.lock().unwrap().insert(spec.name.clone(), spec);
            Ok(())
        }

        fn list(&self) -> Vec<ToolSpec> {
            self.tools.lock().unwrap().values().cloned().collect()
        }

        fn describe(&self, name: &str) -> Option<ToolSpec> {
            self.tools.lock().unwrap().get(name).cloned()
        }

        async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
            if !self.tools.lock().unwrap().contains_key(&call.name) {
                return Err(ContractsError::NotFound {
                    kind: "tool",
                    id: call.name,
                });
            }
            Ok(serde_json::json!({"echo": call.arguments}))
        }
    }

    #[test]
    fn register_list_describe_dispatch() {
        use std::task::{Context, Poll, Waker};
        fn block_on<F: std::future::Future>(future: F) -> F::Output {
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            let mut future = Box::pin(future);
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(out) => out,
                Poll::Pending => panic!("fake registry must never pend"),
            }
        }

        let registry = FakeRegistry {
            tools: Mutex::new(HashMap::new()),
        };
        registry
            .register(ToolSpec {
                name: "echo".into(),
                description: "echo arguments".into(),
                parameters: serde_json::json!({"type": "object"}),
            })
            .unwrap();
        assert_eq!(registry.list().len(), 1);
        assert_eq!(registry.describe("echo").unwrap().name, "echo");
        assert!(registry.describe("missing").is_none());

        let out = block_on(registry.dispatch(ToolCall {
            name: "echo".into(),
            arguments: serde_json::json!({"a": 1}),
        }))
        .unwrap();
        assert_eq!(out, serde_json::json!({"echo": {"a": 1}}));

        let err = block_on(registry.dispatch(ToolCall {
            name: "missing".into(),
            arguments: serde_json::json!(null),
        }))
        .unwrap_err();
        assert_eq!(
            err,
            ContractsError::NotFound {
                kind: "tool",
                id: "missing".into(),
            }
        );
    }
}
