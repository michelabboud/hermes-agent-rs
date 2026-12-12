//! Fan-out runner: one outbound message to many platform adapters.
//!
//! Ports the semantics of Python `bots/dm_coordination.py` (`fan_out` /
//! `run_fan_out`) onto the frozen F3a [`PlatformAdapter`] trait:
//!
//! - At most [`FAN_OUT_MAX`] adapters are in `send` at once (Python caps the
//!   same way: `FAN_OUT_MAX = 8`). Every adapter is still attempted:
//!   surplus adapters queue behind the concurrency bound instead of being
//!   dropped or refused.
//! - Each adapter runs under its own timeout ([`FanoutPolicy`]). A slow
//!   adapter costs only that adapter its slot; fast adapters complete and
//!   are collected without waiting for it past its timeout.
//! - Partial failure is data, not control flow: the [`FanoutReport`]
//!   carries one typed [`FanoutOutcome`] per adapter in input order, so a
//!   panicking or erroring adapter never loses the others' receipts.
//!
//! Python bounded each sub-runner at `FAN_OUT_WAIT_SECONDS = 32 * 60` and
//! reported an overrun as `pending`. Rust adapters are in-process futures,
//! so the outcome is [`FanoutOutcome::TimedOut`] and the message may or
//! may not have reached the provider — presentation
//! ([`crate::presentation`]) treats it as do-not-resend, matching Python.

use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use hermes_gateway::{AdapterError, OutboundMessage, PlatformAdapter, ReceiptId};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

/// Maximum number of adapters inside `send` at the same instant.
///
/// Mirrors Python `FAN_OUT_MAX = 8` (`tools/message_agent_tool.py`,
/// `bots/dm_coordination.py`).
pub const FAN_OUT_MAX: usize = 8;

/// Default per-adapter bound, mirroring Python `FAN_OUT_WAIT_SECONDS`.
pub const DEFAULT_PER_ADAPTER_TIMEOUT: Duration = Duration::from_secs(32 * 60);

/// Concurrency and timeout settings for one fan-out dispatch.
#[derive(Debug, Clone)]
pub struct FanoutPolicy {
    /// Upper bound on simultaneous `send` calls. Values are clamped to
    /// `1..=FAN_OUT_MAX` at dispatch, so a caller can never widen the
    /// bound past the Python-compatible cap.
    pub max_concurrent: usize,
    /// How long one adapter may take before it is reported
    /// [`FanoutOutcome::TimedOut`] and its slot is released.
    pub per_adapter_timeout: Duration,
}

impl Default for FanoutPolicy {
    fn default() -> Self {
        Self {
            max_concurrent: FAN_OUT_MAX,
            per_adapter_timeout: DEFAULT_PER_ADAPTER_TIMEOUT,
        }
    }
}

impl FanoutPolicy {
    /// Policy with an explicit concurrency bound and per-adapter timeout.
    pub fn new(max_concurrent: usize, per_adapter_timeout: Duration) -> Self {
        Self {
            max_concurrent,
            per_adapter_timeout,
        }
    }

    /// The bound actually applied: never zero, never above [`FAN_OUT_MAX`].
    pub fn effective_concurrent(&self) -> usize {
        self.max_concurrent.clamp(1, FAN_OUT_MAX)
    }
}

/// One adapter's delivery failure, classified from [`AdapterError`].
///
/// `AdapterError` is not `Clone`, so the report stores the discriminant
/// and the already-redacted message text instead of the error value.
#[derive(Debug, Clone, PartialEq)]
pub enum AdapterFailure {
    /// The platform rejected the request.
    Platform {
        /// Human-readable provider detail (secret-redacted by the adapter).
        message: String,
    },
    /// The adapter is shutting down or was never started.
    Unavailable(String),
    /// The provider payload could not be normalised.
    Malformed {
        /// What was malformed.
        detail: String,
    },
    /// The adapter does not support this operation (wave 11.3
    /// rich-verb trait extension; nothing was attempted).
    Unsupported {
        /// Adapter platform id.
        platform: String,
        /// The operation the adapter refused.
        operation: String,
    },
}

impl AdapterFailure {
    fn from_adapter(error: &AdapterError) -> Self {
        match error {
            AdapterError::Platform { message, .. } => Self::Platform {
                message: message.clone(),
            },
            AdapterError::Unavailable(message) => Self::Unavailable(message.clone()),
            AdapterError::Malformed { detail, .. } => Self::Malformed {
                detail: detail.clone(),
            },
            AdapterError::Unsupported {
                platform,
                operation,
            } => Self::Unsupported {
                platform: platform.clone(),
                operation: operation.clone(),
            },
        }
    }
}

impl std::fmt::Display for AdapterFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Platform { message } => write!(f, "{message}"),
            Self::Unavailable(message) => write!(f, "adapter unavailable: {message}"),
            Self::Malformed { detail } => write!(f, "malformed payload: {detail}"),
            Self::Unsupported {
                platform,
                operation,
            } => write!(
                f,
                "unsupported operation {operation} on platform {platform}"
            ),
        }
    }
}

impl std::error::Error for AdapterFailure {}

/// Typed result of dispatching to one adapter.
#[derive(Debug, Clone, PartialEq)]
pub enum FanoutOutcome {
    /// The adapter delivered the message and returned its receipt id.
    Delivered {
        /// Adapter platform id.
        platform: String,
        /// Provider acknowledgement returned by `send`.
        receipt: ReceiptId,
    },
    /// The adapter ran and returned an error.
    Failed {
        /// Adapter platform id.
        platform: String,
        /// Classified delivery failure.
        error: AdapterFailure,
    },
    /// The adapter did not answer within the per-adapter timeout. The
    /// message may still have been sent; treat as do-not-resend.
    TimedOut {
        /// Adapter platform id.
        platform: String,
        /// The timeout that elapsed.
        timeout: Duration,
    },
    /// The adapter panicked inside `send`. Captured per adapter so one
    /// bad adapter cannot abort the whole dispatch.
    Panicked {
        /// Adapter platform id.
        platform: String,
        /// Panic payload rendered as text.
        message: String,
    },
}

impl FanoutOutcome {
    /// Adapter platform id this outcome belongs to.
    pub fn platform(&self) -> &str {
        match self {
            Self::Delivered { platform, .. }
            | Self::Failed { platform, .. }
            | Self::TimedOut { platform, .. }
            | Self::Panicked { platform, .. } => platform,
        }
    }

    /// Whether the adapter delivered the message.
    pub fn is_delivered(&self) -> bool {
        matches!(self, Self::Delivered { .. })
    }

    /// Short machine tag: `delivered`, `failed`, `timed_out`, `panicked`.
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Delivered { .. } => "delivered",
            Self::Failed { .. } => "failed",
            Self::TimedOut { .. } => "timed_out",
            Self::Panicked { .. } => "panicked",
        }
    }
}

/// Aggregated result of one fan-out dispatch: exactly one outcome per
/// adapter attempted, in the order the adapters were handed in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FanoutReport {
    outcomes: Vec<FanoutOutcome>,
}

impl FanoutReport {
    #[cfg(test)]
    pub(crate) fn from_outcomes_for_test(outcomes: Vec<FanoutOutcome>) -> Self {
        Self { outcomes }
    }
}

impl FanoutReport {
    /// Outcomes in input-adapter order.
    pub fn outcomes(&self) -> &[FanoutOutcome] {
        &self.outcomes
    }

    /// Number of adapters attempted.
    pub fn len(&self) -> usize {
        self.outcomes.len()
    }

    /// Whether no adapter was attempted.
    pub fn is_empty(&self) -> bool {
        self.outcomes.is_empty()
    }

    /// How many adapters delivered.
    pub fn delivered_count(&self) -> usize {
        self.outcomes.iter().filter(|o| o.is_delivered()).count()
    }

    /// How many adapters did not deliver (failed, timed out, or panicked).
    pub fn failed_count(&self) -> usize {
        self.len() - self.delivered_count()
    }

    /// Whether at least one adapter was attempted and every one delivered.
    pub fn all_delivered(&self) -> bool {
        !self.is_empty() && self.failed_count() == 0
    }

    /// Whether at least one adapter delivered.
    pub fn any_delivered(&self) -> bool {
        self.delivered_count() > 0
    }

    /// `(platform, receipt)` for every delivered adapter, in input order.
    pub fn receipts(&self) -> Vec<(&str, &ReceiptId)> {
        self.outcomes
            .iter()
            .filter_map(|o| match o {
                FanoutOutcome::Delivered { platform, receipt } => {
                    Some((platform.as_str(), receipt))
                }
                _ => None,
            })
            .collect()
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "adapter panicked".to_owned()
    }
}

/// Dispatch `msg` through every adapter, at most
/// [`FanoutPolicy::effective_concurrent`] of them inside `send` at once.
///
/// Every adapter is attempted exactly once. Results are collected in a
/// [`JoinSet`] as adapters finish and reassembled in input order. A
/// panicking adapter is contained twice over: its `send` future is
/// unwind-caught (so the outcome stays attributed to its input slot), and
/// any still-unattributed task loss is filled in as
/// [`FanoutOutcome::Panicked`] afterwards, keeping the report complete.
pub async fn fan_out(
    adapters: Vec<Arc<dyn PlatformAdapter>>,
    msg: &OutboundMessage,
    policy: &FanoutPolicy,
) -> FanoutReport {
    let platforms: Vec<String> = adapters.iter().map(|a| a.platform().to_owned()).collect();
    let semaphore = Arc::new(Semaphore::new(policy.effective_concurrent()));
    let timeout = policy.per_adapter_timeout;

    let mut set: JoinSet<(usize, FanoutOutcome)> = JoinSet::new();
    for (index, adapter) in adapters.into_iter().enumerate() {
        let semaphore = Arc::clone(&semaphore);
        let msg = msg.clone();
        set.spawn(async move {
            let platform = adapter.platform().to_owned();
            // The permit is held only around the actual send, so the
            // in-flight count a peer can observe inside `send` is the
            // concurrency bound itself.
            let permit = semaphore.acquire_owned().await;
            let outcome = match permit {
                Ok(_permit) => {
                    let send = std::panic::AssertUnwindSafe(adapter.send(&msg)).catch_unwind();
                    match tokio::time::timeout(timeout, send).await {
                        Ok(Ok(Ok(receipt))) => FanoutOutcome::Delivered { platform, receipt },
                        Ok(Ok(Err(error))) => FanoutOutcome::Failed {
                            platform,
                            error: AdapterFailure::from_adapter(&error),
                        },
                        Ok(Err(payload)) => FanoutOutcome::Panicked {
                            platform,
                            message: panic_message(&*payload),
                        },
                        Err(_) => FanoutOutcome::TimedOut { platform, timeout },
                    }
                }
                Err(_) => FanoutOutcome::Panicked {
                    platform,
                    message: "fan-out semaphore closed".to_owned(),
                },
            };
            (index, outcome)
        });
    }

    let mut slots: Vec<Option<FanoutOutcome>> = platforms.iter().map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        if let Ok((index, outcome)) = joined
            && let Some(slot) = slots.get_mut(index)
        {
            *slot = Some(outcome);
        }
        // JoinError (the wrapper itself panicked, which send panics cannot
        // cause thanks to catch_unwind) leaves its slot empty; the fill
        // below reports it as panicked instead of dropping the adapter.
    }

    let outcomes = slots
        .into_iter()
        .zip(platforms)
        .map(|(slot, platform)| match slot {
            Some(outcome) => outcome,
            None => FanoutOutcome::Panicked {
                platform,
                message: "adapter task panicked".to_owned(),
            },
        })
        .collect();

    FanoutReport { outcomes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_concurrent_clamps_to_fan_out_max() {
        assert_eq!(FanoutPolicy::default().effective_concurrent(), FAN_OUT_MAX);
        assert_eq!(
            FanoutPolicy::new(0, Duration::from_secs(1)).effective_concurrent(),
            1
        );
        assert_eq!(
            FanoutPolicy::new(3, Duration::from_secs(1)).effective_concurrent(),
            3
        );
        assert_eq!(
            FanoutPolicy::new(100, Duration::from_secs(1)).effective_concurrent(),
            FAN_OUT_MAX
        );
    }

    #[test]
    fn default_timeout_matches_python_fan_out_wait() {
        assert_eq!(DEFAULT_PER_ADAPTER_TIMEOUT, Duration::from_secs(32 * 60));
    }
}
