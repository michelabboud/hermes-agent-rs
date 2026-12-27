//! Provider registry, fallback pool, and usage accounting for the
//! Hermes Rust port (Wave 2).
//!
//! - [`ProviderProfile`] / [`ProviderRegistry`]: declarative provider
//!   profiles mirroring Python `providers/base.py` `ProviderProfile`
//!   and the `providers/__init__.py` registry semantics (alias ->
//!   canonical resolution, later registration wins, hidden profiles
//!   stay resolvable, `custom:` selectors fall back to a generic
//!   custom profile).
//! - [`PoolTransport`]: a [`Transport`](hermes_llm::Transport) that
//!   walks an ordered fallback ladder over per-rung transports,
//!   advancing on classified errors (see [`classify`]) and recording
//!   every attempt.
//! - [`pricing`]: the single owner of usage pricing — canonical usage
//!   buckets, the official-docs price snapshot, cost computation, and
//!   provider usage normalization. Cache read/write tokens are always
//!   separate buckets, never merged into the input total.
//! - [`prompt_cache`]: prompt-cache split metrics and TTL clamping.
//! - [`metadata_cache`]: model-metadata TTL cache in one JSON file in
//!   a caller-provided directory, written atomically via `tempfile`.
//! - `oauth_pkce` (feature `oauth2-pkce`): OAuth2 authorization-code +
//!   PKCE helpers over the `oauth2` crate; the loopback listener binds
//!   `127.0.0.1:0` only.
//!
//! DB ownership: this crate owns no database. The metadata cache owns
//! exactly the one JSON file the caller points it at, and tests use
//! `TempDir` files. Ports: none are reserved; the OAuth loopback
//! listener binds port 0 and reads the assigned port back.

mod bundled;
mod classify;
mod metadata_cache;
mod pool;
mod pricing;
mod pricing_data;
mod profile;
mod prompt_cache;

#[cfg(feature = "oauth2-pkce")]
pub mod oauth_pkce;

pub use bundled::{bundled_profiles, pkce_capable_profiles};
pub use classify::{
    ClassifiedError, FailoverReason, classify_transport_error, pool_advances,
    usage_window_exhausted,
};
pub use metadata_cache::{MetadataCache, MetadataCacheEntry};
pub use pool::{
    AttemptOutcome, AttemptRecord, BenchFields, CREDENTIAL_PERSIST_FAILED_REASON, CooldownKind,
    CredentialStatus, EXHAUSTED_TTL_401_SECONDS, EXHAUSTED_TTL_429_SECONDS,
    EXHAUSTED_TTL_DEFAULT_SECONDS, EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS, FAILURE_REASON_BILLING,
    FAILURE_REASON_BILLING_UNVERIFIED, FAILURE_REASON_MODEL_ENTITLEMENT,
    FAILURE_REASON_USAGE_WINDOW, FailureOutcome, MODEL_ENTITLEMENT_BENCH_SECONDS,
    MODEL_USAGE_WINDOW_CAP_SECONDS, MODEL_WINDOW_COOLDOWN_CAP_SECONDS, PoolEntry, PoolEntryState,
    PoolError, PoolStrategy, PoolTransport, TERMINAL_AUTH_REASONS, TRANSIENT_BACKOFF_SECONDS,
    TRANSIENT_STREAK_RESET_SECONDS, available_indices, bench_fields, bench_kind, exhausted_ttl,
    is_sole_credential, is_terminal_auth_failure, mark_failure, mark_model_cooldown,
    names_quota_exhaustion, next_transient_strike, ordered_indices, record_pick, strategy_pick,
    transient_bench_seconds,
};
pub use pricing::{
    BillingMode, BillingRoute, CanonicalUsage, CostResult, CostSource, CostStatus, PricingEntry,
    ServedTier, UsageShape, cache_write_tiers, estimate_usage_cost, format_cost_label,
    get_pricing_entry, has_known_pricing, normalize_usage, resolve_billing_route,
    strip_codex_context_variant_suffix,
};
pub use profile::{
    ApiMode, AuthType, FallbackEntry, FixedTemperature, PkceProfileConfig, PkceSaveKind,
    ProviderProfile, ProviderRegistry, ResolvedRoute, normalize_fallback_entries,
};
pub use prompt_cache::{CacheSplit, PromptCacheTtl, clamp_cache_ttl};
