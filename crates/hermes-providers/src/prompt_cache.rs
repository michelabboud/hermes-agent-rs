//! Prompt-cache metrics split types and TTL policy.
//!
//! Cache read/write token counts are tracked separately from the
//! (uncached) input total everywhere in this crate: Python
//! `CanonicalUsage.input_tokens` excludes both cache buckets, and
//! `prompt_tokens` is their sum. [`CacheSplit`] carries just the cache
//! side so accounting code can never accidentally fold cache hits
//! into the input bucket (which would bill them at the full input
//! rate).

use serde::{Deserialize, Serialize};

/// Granted cache-write tier for written tokens (Python tier labels
/// `"5m"` / `"1h"` for Anthropic wires; OpenAI Responses reports
/// `"30m"` / `"12h"` in usage detail — see
/// [`crate::pricing::CanonicalUsage`] `cache_write_by_ttl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PromptCacheTtl {
    /// 5-minute tier.
    #[serde(rename = "5m")]
    FiveMinutes,
    /// 1-hour tier.
    #[serde(rename = "1h")]
    OneHour,
}

impl PromptCacheTtl {
    /// Python tier label (`"5m"` / `"1h"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            PromptCacheTtl::FiveMinutes => "5m",
            PromptCacheTtl::OneHour => "1h",
        }
    }

    /// Parse a Python tier label; unknown values fall back to `5m`
    /// (the conservative default the Python clamp starts from).
    pub fn from_python(value: &str) -> Self {
        match value.trim() {
            "1h" | "60m" => PromptCacheTtl::OneHour,
            _ => PromptCacheTtl::FiveMinutes,
        }
    }

    /// The shorter of two tiers (route-ceiling clamp).
    pub fn min(self, other: PromptCacheTtl) -> PromptCacheTtl {
        match (self, other) {
            (PromptCacheTtl::FiveMinutes, _) | (_, PromptCacheTtl::FiveMinutes) => {
                PromptCacheTtl::FiveMinutes
            }
            _ => PromptCacheTtl::OneHour,
        }
    }
}

/// Cache token buckets for one response, split from the input total.
///
/// `cache_write_by_ttl` holds non-zero `(tier, tokens)` pairs the
/// response proved (Anthropic `ephemeral_5m/1h`; OpenAI Responses
/// `ttl_30m/12h`), mirroring Python `cache_write_tiers`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheSplit {
    /// Tokens served from cache (`cache_read_input_tokens` /
    /// `cached_tokens` / hit tokens, per wire shape).
    pub cache_read_tokens: u64,
    /// Tokens written to cache this request.
    pub cache_write_tokens: u64,
    /// Per-tier granted write tokens, when reported.
    #[serde(default)]
    pub cache_write_by_ttl: Vec<(String, u64)>,
}

impl CacheSplit {
    /// Total prompt tokens contributed by the cache buckets.
    pub fn prompt_tokens(&self) -> u64 {
        self.cache_read_tokens + self.cache_write_tokens
    }

    /// Whether no cache traffic was reported.
    pub fn is_empty(&self) -> bool {
        self.cache_read_tokens == 0 && self.cache_write_tokens == 0
    }

    /// Tokens written at the 1-hour tier, clamped to the write total
    /// (Python `_cache_write_buckets` clamps the same way so a
    /// misreported tier breakdown cannot bill more than was written).
    pub fn one_hour_write_tokens(&self) -> u64 {
        let reported = self
            .cache_write_by_ttl
            .iter()
            .find(|(tier, _)| tier == "1h")
            .map(|(_, tokens)| *tokens)
            .unwrap_or(0);
        reported.min(self.cache_write_tokens)
    }
}

impl std::ops::Add for CacheSplit {
    type Output = CacheSplit;

    /// Sum two cache buckets. Per-response tier detail is dropped
    /// (Python `CanonicalUsage.__add__` drops `cache_write_by_ttl`
    /// for the same reason: tiers are single-response facts).
    fn add(self, rhs: CacheSplit) -> CacheSplit {
        CacheSplit {
            cache_read_tokens: self.cache_read_tokens + rhs.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens + rhs.cache_write_tokens,
            cache_write_by_ttl: Vec::new(),
        }
    }
}

/// Clamp a requested cache TTL to a route ceiling (profile
/// `prompt_cache_max_ttl` or config `route_ttl_ceilings`). A `None`
/// ceiling leaves the request unchanged.
pub fn clamp_cache_ttl(
    requested: PromptCacheTtl,
    ceiling: Option<PromptCacheTtl>,
) -> PromptCacheTtl {
    match ceiling {
        Some(ceiling) => requested.min(ceiling),
        None => requested,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttl_labels_and_clamp() {
        assert_eq!(PromptCacheTtl::from_python("1h"), PromptCacheTtl::OneHour);
        assert_eq!(
            PromptCacheTtl::from_python("5m"),
            PromptCacheTtl::FiveMinutes
        );
        assert_eq!(
            PromptCacheTtl::from_python("bogus"),
            PromptCacheTtl::FiveMinutes
        );
        assert_eq!(
            clamp_cache_ttl(PromptCacheTtl::OneHour, Some(PromptCacheTtl::FiveMinutes)),
            PromptCacheTtl::FiveMinutes
        );
        assert_eq!(
            clamp_cache_ttl(PromptCacheTtl::OneHour, None),
            PromptCacheTtl::OneHour
        );
    }

    #[test]
    fn cache_split_never_folds_into_input_and_clamps_1h() {
        let split = CacheSplit {
            cache_read_tokens: 100,
            cache_write_tokens: 50,
            cache_write_by_ttl: vec![("1h".to_owned(), 80)],
        };
        assert_eq!(split.prompt_tokens(), 150);
        assert_eq!(split.one_hour_write_tokens(), 50, "clamped to write total");
        let summed = split + CacheSplit::default();
        assert!(
            summed.cache_write_by_ttl.is_empty(),
            "tier detail dropped on add"
        );
        assert_eq!(summed.cache_read_tokens, 100);
    }
}
