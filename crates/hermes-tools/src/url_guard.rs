//! SSRF guard for model-supplied URLs (vision image downloads).
//!
//! Stricter subset of upstream `utils/url_safety.py` for this tool:
//! https only, no userinfo, no IP-literal host (v4 or bracketed v6),
//! no `localhost`/metadata hostnames, and every DNS answer must be a
//! public address — loopback, private, link-local, CGNAT, multicast,
//! unspecified, documentation/benchmark/reserved ranges are refused.
//! Pure shape checks run before any DNS work so literal-IP and
//! wrong-scheme refusals never touch the network.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// Hostnames refused before DNS (cloud metadata endpoints that resolve
/// publicly in some environments; their IPs are literals and refused
/// by the IP-literal rule regardless).
const BLOCKED_HOSTNAMES: &[&str] = &["metadata.google.internal", "metadata.goog"];

/// DNS resolution seam: host name in, resolved addresses out (error
/// text on failure). Production uses [`validate_public_https_url`]'s
/// system resolver; tests inject fixed answers so the guard is fully
/// exercised offline (custom resolvers are also the honest seam for
/// fake-ip proxy environments, upstream `security.fake_ip_ranges`).
pub type DnsResolver = dyn Fn(
        String,
    )
        -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<IpAddr>, String>> + Send>>
    + Send
    + Sync;

/// Validate `url` as a public https URL with the system resolver and
/// return its host. See [`validate_public_https_url_with`].
pub async fn validate_public_https_url(url: &str) -> Result<String, String> {
    validate_public_https_url_with(url, &|host: String| {
        Box::pin(async move {
            match tokio::net::lookup_host((host.as_str(), 443u16)).await {
                Ok(addrs) => Ok(addrs.map(|a| a.ip()).collect()),
                Err(e) => Err(e.to_string()),
            }
        })
    })
    .await
}

/// Validate `url` as a public https URL and return its host.
///
/// Checks, in order: `https://` scheme, non-empty host, no userinfo,
/// host is not an IP literal, host is not localhost/metadata, DNS
/// resolves, and every resolved address is public.
pub async fn validate_public_https_url_with(
    url: &str,
    resolver: &DnsResolver,
) -> Result<String, String> {
    let rest = url.strip_prefix("https://").ok_or_else(|| {
        if url.starts_with("http://") {
            "image URL must use https (http is refused)".to_string()
        } else {
            "image URL must be an https URL".to_string()
        }
    })?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("image URL has no host".to_string());
    }
    if authority.contains('@') {
        return Err("image URL must not contain userinfo".to_string());
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let host = bracketed.split(']').next().unwrap_or("");
        if host.parse::<Ipv6Addr>().is_ok() {
            return Err(format!(
                "image URL host {host:?} is an IP literal; named public hosts only"
            ));
        }
        return Err("image URL host is malformed".to_string());
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace()) {
        return Err("image URL host is empty or malformed".to_string());
    }
    if host.parse::<IpAddr>().is_ok() {
        return Err(format!(
            "image URL host {host:?} is an IP literal; named public hosts only"
        ));
    }
    if host == "localhost" || host.ends_with(".localhost") {
        return Err(format!(
            "image URL host {host:?} is loopback and is refused"
        ));
    }
    if BLOCKED_HOSTNAMES.contains(&host.as_str()) {
        return Err(format!(
            "image URL host {host:?} is a metadata endpoint and is refused"
        ));
    }
    let addrs = resolver(host.clone())
        .await
        .map_err(|e| format!("image URL host {host:?} did not resolve: {e}"))?;
    if addrs.is_empty() {
        return Err(format!("image URL host {host:?} did not resolve"));
    }
    for ip in &addrs {
        if !is_public_ip(*ip) {
            return Err(format!(
                "image URL host {host:?} resolves to a non-public address ({ip}) and is refused"
            ));
        }
    }
    Ok(host)
}

/// Whether `ip` is a globally routable public address under the
/// guard's range list (mirrors the upstream blocked classes:
/// unspecified, loopback, private, link-local, CGNAT, multicast,
/// broadcast, documentation, benchmarking, reserved, and the
/// special-use IPv6 ranges).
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
        // 0.0.0.0/8 "this network"
        || a == 0
        // 100.64.0.0/10 CGNAT (neither is_private nor is_global)
        || (a == 100 && (64..=127).contains(&b))
        // 192.0.0.0/24 (except 192.0.0.9/10 PCP anycast) protocol assignments
        || (a == 192 && b == 0 && ip.octets()[2] == 0 && !(ip.octets()[3] == 9 || ip.octets()[3] == 10))
        // 198.18.0.0/15 benchmarking
        || (a == 198 && (18..=19).contains(&b))
        // 240.0.0.0/4 reserved (broadcast handled above is inside it)
        || a >= 240)
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    let seg = ip.segments();
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        || ip.is_unique_local()
        || ip.is_unicast_link_local()
        // ::ffff:0:0/96 IPv4-translated — embedded v4 decides
        || (seg[..5] == [0, 0, 0, 0, 0] && seg[5] == 0xffff && {
            let v4 = Ipv4Addr::from([(seg[6] >> 8) as u8, (seg[6] & 0xff) as u8, (seg[7] >> 8) as u8, (seg[7] & 0xff) as u8]);
            !is_public_ipv4(v4)
        })
        // 100::/64 discard-only
        || (seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0)
        // 2001:2::/48 benchmarking
        || (seg[0] == 0x2001 && seg[1] == 0x0002 && seg[2] == 0)
        // 2001:20::/28 ORCHIDv2
        || (seg[0] == 0x2001 && (seg[1] & 0xfff0) == 0x0020)
        // fec0::/10 site-local (deprecated)
        || (seg[0] & 0xffc0) == 0xfec0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_ip_classification() {
        for public in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2606:4700:4700::1111",
        ] {
            assert!(
                is_public_ip(public.parse().unwrap()),
                "{public} should be public"
            );
        }
        for blocked in [
            "127.0.0.1",
            "10.0.0.5",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.0.1",
            "0.0.0.0",
            "0.1.2.3",
            "198.18.0.1",
            "192.0.2.1",
            "224.0.0.1",
            "255.255.255.255",
            "240.0.0.1",
            "::1",
            "::",
            "fe80::1",
            "fd00:ec2::254",
            "ff02::1",
            "100::1",
            "2001:2::1",
            "2001:20::1",
            "fec0::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
        ] {
            assert!(
                !is_public_ip(blocked.parse().unwrap()),
                "{blocked} should be refused"
            );
        }
        // IPv4-mapped public stays public.
        assert!(is_public_ip("::ffff:8.8.8.8".parse().unwrap()));
        // Just outside CGNAT / RFC1918 edges stay public.
        assert!(is_public_ip("100.63.0.1".parse().unwrap()));
        assert!(is_public_ip("100.128.0.1".parse().unwrap()));
        assert!(is_public_ip("172.32.0.1".parse().unwrap()));
    }

    #[tokio::test]
    async fn shape_refusals_never_reach_dns() {
        for (url, needle) in [
            ("http://example.com/cat.png", "https"),
            ("ftp://example.com/cat.png", "https"),
            ("https://127.0.0.1/cat.png", "IP literal"),
            ("https://10.0.0.5/cat.png", "IP literal"),
            ("https://[::1]/cat.png", "IP literal"),
            ("https://[2606:4700:4700::1111]/cat.png", "IP literal"),
            ("https://user:pass@example.com/cat.png", "userinfo"),
            ("https:///cat.png", "no host"),
            ("https://localhost/cat.png", "loopback"),
            ("https://sub.localhost/cat.png", "loopback"),
            ("https://metadata.google.internal/cat.png", "metadata"),
        ] {
            let err = validate_public_https_url(url).await.unwrap_err();
            assert!(err.contains(needle), "{url}: {err} should mention {needle}");
        }
    }

    #[tokio::test]
    async fn dns_answers_decide_public_vs_private() {
        let public: &DnsResolver =
            &|_host: String| Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) });
        assert_eq!(
            validate_public_https_url_with("https://images.example.test/cat.png", public)
                .await
                .unwrap(),
            "images.example.test"
        );
        // One private answer among public ones refuses the whole URL.
        let mixed: &DnsResolver = &|_host: String| {
            Box::pin(async move {
                Ok(vec![
                    "93.184.216.34".parse().unwrap(),
                    "127.0.0.1".parse().unwrap(),
                ])
            })
        };
        let err = validate_public_https_url_with("https://sneaky.example.test/cat.png", mixed)
            .await
            .unwrap_err();
        assert!(err.contains("non-public"), "{err}");
        // Resolution failure is a refusal, never a pass.
        let failing: &DnsResolver =
            &|_host: String| Box::pin(async move { Err("nxdomain".into()) });
        let err = validate_public_https_url_with("https://nope.example.test/cat.png", failing)
            .await
            .unwrap_err();
        assert!(err.contains("did not resolve"), "{err}");
    }
}
