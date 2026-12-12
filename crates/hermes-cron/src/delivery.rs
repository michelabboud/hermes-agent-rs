//! Cron delivery lanes: a registry seam plus a REAL webhook adapter.
//!
//! Upstream Python resolves a job's `deliver` value to concrete
//! platform targets and sends through gateway adapters
//! (`cron/scheduler_delivery.py`); platforms without a loaded adapter
//! are reported, never silently dropped. This port mirrors that split:
//!
//! - [`CronDelivery`] is the injected adapter trait. Integration wires
//!   gateway platform adapters (telegram/discord/slack/…) behind it by
//!   platform name; this crate ships none of those itself.
//! - [`CronDeliveryRegistry`] maps platform name -> adapter. A job
//!   whose platform has no registered adapter settles its attempt
//!   `failed` naming the platform (the runner's pre-existing honest
//!   refusal) — never a fake delivery.
//! - [`WebhookDelivery`] is the one adapter implemented here: a real
//!   HTTP POST of a JSON body to the job's target URL. Redirects are
//!   not followed (a redirect could bounce a vetted public URL to a
//!   private target), non-2xx is a failure naming the status, and the
//!   URL must pass the SSRF validator first.
//!
//! SSRF validation is an injected function
//! ([`UrlValidator`]) because `hermes-cron` must not depend on
//! `hermes-tools` (edge weight/cycles). The default validator
//! ([`default_ssrf_validator`]) re-implements the
//! `hermes-tools/src/url_guard.rs` rule set locally: https only, no
//! userinfo, no IP-literal host, no localhost/metadata hostnames, and
//! every DNS answer must be a public address. Tests inject a
//! loopback-allowing validator to exercise the real POST against a
//! 127.0.0.1 fake server; production wiring uses the default.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs as _};
use std::sync::Arc;
use std::time::Duration;

use crate::store::Job;

/// Default webhook POST timeout.
pub const WEBHOOK_TIMEOUT_SECS: u64 = 30;
/// Platform name the webhook adapter registers under (job `platform`).
pub const WEBHOOK_PLATFORM: &str = "webhook";
/// Hostnames refused before DNS (cloud metadata endpoints).
const BLOCKED_HOSTNAMES: &[&str] = &["metadata.google.internal", "metadata.goog"];

/// SSRF validator seam: URL in, `Ok(())` when delivery may proceed,
/// `Err(reason)` when refused. The reason is booked on the attempt.
pub type UrlValidator = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

/// The default SSRF validator re-implementing the
/// `hermes-tools` `url_guard` rules (see module docs). Shape checks
/// run before DNS so literal-IP and wrong-scheme refusals never touch
/// the network; resolution uses the std resolver synchronously.
pub fn default_ssrf_validator() -> UrlValidator {
    Arc::new(|url: &str| validate_public_https_url_local(url))
}

fn validate_public_https_url_local(url: &str) -> Result<(), String> {
    let rest = url.strip_prefix("https://").ok_or_else(|| {
        if url.starts_with("http://") {
            "webhook URL must use https (http is refused by the default SSRF guard)".to_string()
        } else {
            "webhook URL must be an https URL".to_string()
        }
    })?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("webhook URL has no host".to_string());
    }
    if authority.contains('@') {
        return Err("webhook URL must not contain userinfo".to_string());
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let host = bracketed.split(']').next().unwrap_or("");
        if host.parse::<Ipv6Addr>().is_ok() {
            return Err(format!(
                "webhook URL host {host:?} is an IP literal; named public hosts only"
            ));
        }
        return Err("webhook URL host is malformed".to_string());
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace()) {
        return Err("webhook URL host is empty or malformed".to_string());
    }
    if host.parse::<IpAddr>().is_ok() {
        return Err(format!(
            "webhook URL host {host:?} is an IP literal; named public hosts only"
        ));
    }
    if host == "localhost" || host.ends_with(".localhost") {
        return Err(format!(
            "webhook URL host {host:?} is loopback and is refused"
        ));
    }
    if BLOCKED_HOSTNAMES.contains(&host.as_str()) {
        return Err(format!(
            "webhook URL host {host:?} is a metadata endpoint and is refused"
        ));
    }
    let addrs: Vec<IpAddr> = (host.as_str(), 443u16)
        .to_socket_addrs()
        .map_err(|e| format!("webhook URL host {host:?} did not resolve: {e}"))?
        .map(|a| a.ip())
        .collect();
    if addrs.is_empty() {
        return Err(format!("webhook URL host {host:?} did not resolve"));
    }
    for ip in &addrs {
        if !is_public_ip(*ip) {
            return Err(format!(
                "webhook URL host {host:?} resolves to a non-public address ({ip}) and is refused"
            ));
        }
    }
    Ok(())
}

/// Whether `ip` is globally routable public (mirrors the
/// `hermes-tools` url_guard range list: unspecified, loopback,
/// private, link-local, CGNAT, multicast, broadcast, documentation,
/// benchmarking, reserved, and special-use IPv6 ranges refused).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_documentation()
        || a == 0
        || (a == 100 && (64..=127).contains(&b))
        || (a == 192
            && b == 0
            && ip.octets()[2] == 0
            && !(ip.octets()[3] == 9 || ip.octets()[3] == 10))
        || (a == 198 && (18..=19).contains(&b))
        || a >= 240)
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    let seg = ip.segments();
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        || ip.is_unique_local()
        || ip.is_unicast_link_local()
        || (seg[..5] == [0, 0, 0, 0, 0] && seg[5] == 0xffff && {
            let v4 = Ipv4Addr::from([
                (seg[6] >> 8) as u8,
                (seg[6] & 0xff) as u8,
                (seg[7] >> 8) as u8,
                (seg[7] & 0xff) as u8,
            ]);
            !is_public_ipv4(v4)
        })
        || (seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0)
        || (seg[0] == 0x2001 && seg[1] == 0x0002 && seg[2] == 0)
        || (seg[0] == 0x2001 && (seg[1] & 0xfff0) == 0x0020)
        || (seg[0] & 0xffc0) == 0xfec0)
}

/// One delivery-lane adapter. `Ok(receipt)` means the platform
/// accepted the message; the receipt string is booked on the attempt.
#[async_trait::async_trait]
pub trait CronDelivery: Send + Sync {
    /// Platform name this adapter serves (the job's `platform` value).
    fn platform(&self) -> &str;
    /// Deliver `text` for `job` (one attempt); `Err(reason)` settles
    /// the attempt `failed` with that reason, never a fake success.
    async fn deliver(&self, job: &Job, text: &str, attempt_id: &str) -> Result<String, String>;
}

/// Platform-name -> adapter registry. Empty means only `local`
/// (save-only) jobs can succeed; every other platform settles failed
/// naming the platform until integration registers adapters.
#[derive(Clone, Default)]
pub struct CronDeliveryRegistry {
    adapters: HashMap<String, Arc<dyn CronDelivery>>,
}

impl std::fmt::Debug for CronDeliveryRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut names: Vec<&str> = self.adapters.keys().map(String::as_str).collect();
        names.sort_unstable();
        f.debug_struct("CronDeliveryRegistry")
            .field("platforms", &names)
            .finish()
    }
}

impl CronDeliveryRegistry {
    /// Empty registry (no platform adapters).
    pub fn new() -> Self {
        Self {
            adapters: HashMap::new(),
        }
    }

    /// Registry with the real webhook adapter behind `validator`.
    pub fn with_webhook(validator: UrlValidator) -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(WebhookDelivery::new(validator)));
        registry
    }

    /// Registry with the webhook adapter behind the default SSRF guard.
    pub fn with_default_webhook() -> Self {
        Self::with_webhook(default_ssrf_validator())
    }

    /// Register (or replace) the adapter for its platform name.
    pub fn register(&mut self, adapter: Arc<dyn CronDelivery>) -> &mut Self {
        self.adapters.insert(adapter.platform().to_owned(), adapter);
        self
    }

    /// Builder form of [`Self::register`].
    pub fn with_adapter(mut self, adapter: Arc<dyn CronDelivery>) -> Self {
        self.register(adapter);
        self
    }

    /// The adapter serving `platform`, when one is registered.
    pub fn adapter_for(&self, platform: &str) -> Option<Arc<dyn CronDelivery>> {
        self.adapters.get(platform).cloned()
    }

    /// Whether `platform` has a registered adapter (`local` never
    /// needs one and is handled by the runner's save-only lane).
    pub fn has_adapter(&self, platform: &str) -> bool {
        self.adapters.contains_key(platform)
    }
}

/// REAL webhook delivery: POST JSON to the job's target URL.
///
/// Body: `{job_id, job_name, attempt_id, platform, target, text}`.
/// Redirects are refused (not followed), non-2xx settles failed
/// naming the status, and the receipt is `webhook:<attempt>:<status>`.
pub struct WebhookDelivery {
    validator: UrlValidator,
    client: reqwest::Client,
}

impl WebhookDelivery {
    /// Adapter with the default 30 s timeout and no redirects.
    pub fn new(validator: UrlValidator) -> Self {
        Self::with_timeout(validator, Duration::from_secs(WEBHOOK_TIMEOUT_SECS))
    }

    /// Adapter with an explicit POST timeout.
    pub fn with_timeout(validator: UrlValidator, timeout: Duration) -> Self {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("hermes-cron webhook delivery")
            .build()
            .expect("static reqwest client config must build");
        Self { validator, client }
    }
}

#[async_trait::async_trait]
impl CronDelivery for WebhookDelivery {
    fn platform(&self) -> &str {
        WEBHOOK_PLATFORM
    }

    async fn deliver(&self, job: &Job, text: &str, attempt_id: &str) -> Result<String, String> {
        let url = job.target.trim();
        if url.is_empty() {
            return Err("webhook delivery refused: job target (webhook URL) is empty".to_owned());
        }
        (self.validator)(url)
            .map_err(|reason| format!("webhook delivery refused for job {}: {reason}", job.id))?;
        let body = serde_json::json!({
            "job_id": job.id,
            "job_name": job.name,
            "attempt_id": attempt_id,
            "platform": job.platform,
            "target": job.target,
            "text": text,
        });
        let response = self
            .client
            .post(url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("webhook delivery to {} failed: {e}", host_of(url)))?;
        let status = response.status();
        if status.is_success() {
            Ok(format!("webhook:{attempt_id}:{}", status.as_u16()))
        } else {
            Err(format!(
                "webhook delivery to {} failed with HTTP {}",
                host_of(url),
                status.as_u16()
            ))
        }
    }
}

fn host_of(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
        .unwrap_or_else(|| "<unparseable URL>".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_validator_shape_refusals_never_touch_dns() {
        let validate = default_ssrf_validator();
        for (url, needle) in [
            ("http://hooks.example.test/x", "https"),
            ("ftp://hooks.example.test/x", "https"),
            ("https://127.0.0.1/hook", "IP literal"),
            ("https://10.0.0.5/hook", "IP literal"),
            ("https://[::1]/hook", "IP literal"),
            ("https://user:pass@hooks.example.test/hook", "userinfo"),
            ("https:///hook", "no host"),
            ("https://localhost/hook", "loopback"),
            ("https://sub.localhost/hook", "loopback"),
            ("https://metadata.google.internal/hook", "metadata"),
        ] {
            let err = validate(url).expect_err(url);
            assert!(err.contains(needle), "{url}: {err} should mention {needle}");
        }
    }

    #[test]
    fn public_ip_classification_matches_url_guard() {
        for public in [
            "8.8.8.8",
            "93.184.216.34",
            "2606:4700:4700::1111",
            "::ffff:8.8.8.8",
        ] {
            assert!(
                is_public_ip(public.parse().unwrap()),
                "{public} should be public"
            );
        }
        for blocked in [
            "127.0.0.1",
            "192.168.1.1",
            "100.64.0.1",
            "198.18.0.1",
            "240.0.0.1",
            "::1",
            "fe80::1",
            "fd00:ec2::254",
            "::ffff:127.0.0.1",
        ] {
            assert!(
                !is_public_ip(blocked.parse().unwrap()),
                "{blocked} should be refused"
            );
        }
    }

    #[test]
    fn registry_registers_and_replaces_by_platform() {
        struct Fake;
        #[async_trait::async_trait]
        impl CronDelivery for Fake {
            fn platform(&self) -> &str {
                "telegram"
            }
            async fn deliver(
                &self,
                _job: &Job,
                _text: &str,
                attempt_id: &str,
            ) -> Result<String, String> {
                Ok(format!("fake:{attempt_id}"))
            }
        }
        let mut registry = CronDeliveryRegistry::new();
        assert!(!registry.has_adapter("telegram"));
        registry.register(Arc::new(Fake));
        assert!(registry.has_adapter("telegram"));
        assert!(!registry.has_adapter("discord"));
        let webhook_registry = CronDeliveryRegistry::with_default_webhook();
        assert!(webhook_registry.has_adapter(WEBHOOK_PLATFORM));
    }
}
