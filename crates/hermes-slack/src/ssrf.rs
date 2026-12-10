//! SSRF guard for fetch-shaped media operations.
//!
//! Every URL handed to a fetch (outbound image download, inbound Slack
//! file download) passes [`assert_safe_media_url`] first. The guard rejects:
//!
//! * non-`http(s)` schemes (empty, `ftp`, `file`, `javascript`, …),
//! * credential-bearing authorities (any userinfo — `user:pass@host` and
//!   the ambiguous `expected-host@real-host` form alike),
//! * missing hosts and cloud-metadata hostnames,
//! * literal private / loopback / link-local / multicast / CGNAT /
//!   metadata IP addresses, including IPv4-mapped IPv6 spellings.
//!
//! Honest seam: this is a pure, DNS-free check. It does not resolve
//! hostnames, so a public name that resolves to a private address (DNS
//! rebinding) is not caught here. The Python upstream re-validates at
//! connect time and pins the validated IP; the Rust production transport
//! does not pin IPs yet — see the crate-level unresolved list. Literal-IP
//! and authority attacks (the deterministic part) are fully covered.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use url::Url;

/// Why a media URL was rejected. Carries no URL text beyond the host so
/// credentials embedded in a rejected URL never reach logs or errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SsrfError {
    #[error("unsupported URL scheme: {0}")]
    UnsupportedScheme(String),
    #[error("URL has no host")]
    MissingHost,
    #[error("URL carries userinfo credentials")]
    CredentialBearing,
    #[error("blocked host: {0}")]
    BlockedHost(String),
    #[error("blocked IP address: {0}")]
    BlockedIp(String),
    #[error("not a Slack file URL")]
    NotSlackFileUrl,
    #[error("invalid URL")]
    InvalidUrl,
}

const BLOCKED_HOSTNAMES: &[&str] = &["metadata.google.internal", "metadata.goog"];

const METADATA_IPS: &[[u8; 4]] = &[
    [169, 254, 169, 254], // AWS/GCP/Azure/DO/Oracle metadata
    [169, 254, 170, 2],   // AWS ECS task metadata
    [169, 254, 169, 253], // Azure IMDS wire server
    [100, 100, 100, 200], // Alibaba Cloud metadata
];

fn ipv4_blocked(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    if METADATA_IPS.contains(&o) {
        return true;
    }
    // CGNAT 100.64.0.0/10 is neither is_private nor is_global in std.
    if o[0] == 100 && (64..=127).contains(&o[1]) {
        return true;
    }
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_unspecified()
        || ip.is_broadcast()
}

fn ipv6_blocked(ip: Ipv6Addr) -> bool {
    // IPv4-mapped / translated spellings of blocked IPv4 addresses.
    if let Some(v4) = ip.to_ipv4_mapped() {
        return ipv4_blocked(v4);
    }
    let seg = ip.segments();
    if seg == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254] {
        return true; // AWS IPv6 metadata fd00:ec2::254
    }
    if ip.is_loopback() || ip.is_multicast() || ip.is_unspecified() || ip.is_unique_local() {
        return true;
    }
    // Link-local fe80::/10.
    if (seg[0] & 0xffc0) == 0xfe80 {
        return true;
    }
    // Discard 100::/64, benchmarking 2001:2::/48, deprecated site-local fec0::/10.
    if seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 {
        return true;
    }
    if seg[0] == 0x2001 && seg[1] == 0x0002 {
        return true;
    }
    if (seg[0] & 0xffc0) == 0xfec0 {
        return true;
    }
    false
}

fn ip_blocked(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => ipv4_blocked(v4),
        IpAddr::V6(v6) => ipv6_blocked(v6),
    }
}

/// Validate a generic media URL. Returns the parsed URL on success.
pub fn assert_safe_media_url(raw: &str) -> Result<Url, SsrfError> {
    let parsed = Url::parse(raw.trim()).map_err(|_| SsrfError::InvalidUrl)?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(SsrfError::UnsupportedScheme(scheme));
    }
    // Any userinfo is credential-bearing (or authority-ambiguous): reject.
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SsrfError::CredentialBearing);
    }
    let host = parsed.host_str().ok_or(SsrfError::MissingHost)?;
    if host.is_empty() {
        return Err(SsrfError::MissingHost);
    }
    let host_lc = host.to_ascii_lowercase().trim_end_matches('.').to_owned();
    if BLOCKED_HOSTNAMES.contains(&host_lc.as_str()) {
        return Err(SsrfError::BlockedHost(host_lc));
    }
    // url's host_str keeps IPv6 brackets; strip them for IP parsing.
    let bare_host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare_host.parse::<IpAddr>()
        && ip_blocked(ip)
    {
        return Err(SsrfError::BlockedIp(ip.to_string()));
    }
    Ok(parsed)
}

/// Percent-decode one path segment (invalid sequences pass through literally).
fn percent_decode(segment: &str) -> String {
    let bytes = segment.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Slack CDN file-URL check (port of Python `file_urls.is_slack_file_url`):
/// https on `slack.com` / `*.slack.com` / `*.slack-files.com`, path rooted
/// at `/files-pri/<id>` or `/files-tmb/<id>`, no `.`/`..` segments when read
/// the way Slack's router reads them (`\` as `/`, `;params` dropped).
pub fn is_slack_file_url(raw: &str) -> bool {
    let Ok(parsed) = Url::parse(raw.trim()) else {
        return false;
    };
    if parsed.scheme() != "https" {
        return false;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    let host = host.trim_end_matches('.');
    let host_ok = host == "slack.com"
        || host == "slack-files.com"
        || host.ends_with(".slack.com")
        || host.ends_with(".slack-files.com");
    if !host_ok {
        return false;
    }
    // Normalize runs of / and \ to a single /, percent-decode first.
    let decoded = percent_decode(parsed.path());
    let mut normalized = String::with_capacity(decoded.len());
    let mut prev_slash = false;
    for ch in decoded.chars() {
        if ch == '/' || ch == '\\' {
            if !prev_slash {
                normalized.push('/');
            }
            prev_slash = true;
        } else {
            normalized.push(ch);
            prev_slash = false;
        }
    }
    let trimmed = normalized.trim_start_matches('/');
    let Some((root, rest)) = trimmed.split_once('/') else {
        return false;
    };
    if root != "files-pri" && root != "files-tmb" {
        return false;
    }
    let segments: Vec<&str> = rest
        .split('/')
        .map(|s| s.split(';').next().unwrap_or(s))
        .collect();
    segments.iter().any(|s| !s.is_empty()) && !segments.iter().any(|s| *s == "." || *s == "..")
}

/// Validate a token-bearing Slack file URL (generic guard + CDN allowlist).
/// The bot token is only ever sent to URLs passing this check.
pub fn assert_safe_slack_file_url(raw: &str) -> Result<Url, SsrfError> {
    let parsed = assert_safe_media_url(raw)?;
    if !is_slack_file_url(raw) {
        return Err(SsrfError::NotSlackFileUrl);
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_public_http_and_https() {
        assert!(assert_safe_media_url("https://example.com/img.png").is_ok());
        assert!(assert_safe_media_url("http://cdn.example.org/a/b.jpg?q=1").is_ok());
        assert!(assert_safe_media_url("https://8.8.8.8/x.png").is_ok());
        assert!(assert_safe_media_url("https://[2606:4700:4700::1111]/x.png").is_ok());
    }

    #[test]
    fn rejects_non_http_schemes() {
        for u in [
            "ftp://example.com/x",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/plain,hi",
            "//example.com/no-scheme",
            "",
            "not a url",
        ] {
            assert!(assert_safe_media_url(u).is_err(), "should reject: {u:?}");
        }
        assert_eq!(
            assert_safe_media_url("ftp://example.com/x"),
            Err(SsrfError::UnsupportedScheme("ftp".into()))
        );
    }

    #[test]
    fn rejects_credential_bearing_authorities() {
        for u in [
            "https://user:pass@example.com/x.png",
            "https://user@example.com/x.png",
            // Ambiguous authority: real host is evil.example, userinfo is decoy.
            "https://example.com@evil.example/x.png",
            "https://example.com:secret@evil.example/x.png",
        ] {
            assert_eq!(
                assert_safe_media_url(u),
                Err(SsrfError::CredentialBearing),
                "should reject credentials: {u}"
            );
        }
    }

    #[test]
    fn rejects_metadata_and_private_literal_ips() {
        for u in [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.170.2/v2/credentials",
            "http://100.100.100.200/latest",
            "http://[fd00:ec2::254]/latest",
            "http://[::ffff:169.254.169.254]/latest",
            "http://10.0.0.5/x",
            "http://172.16.3.4/x",
            "http://192.168.1.1/x",
            "http://127.0.0.1/x",
            "http://[::1]/x",
            "http://[fe80::1]/x",
            "http://[fd00::1]/x",
            "http://100.64.0.1/x",  // CGNAT
            "http://100.127.9.9/x", // CGNAT edge
            "http://0.0.0.0/x",
            "https://metadata.google.internal/x",
            "https://metadata.goog/x",
        ] {
            assert!(assert_safe_media_url(u).is_err(), "should block: {u}");
        }
        // Just outside CGNAT is a normal public address.
        assert!(assert_safe_media_url("http://100.128.0.1/x").is_ok());
    }

    #[test]
    fn slack_file_url_allowlist() {
        assert!(is_slack_file_url(
            "https://files.slack.com/files-pri/T123-F456/img.png"
        ));
        assert!(is_slack_file_url(
            "https://team.slack.com/files-tmb/T123-F456/thumb.jpg"
        ));
        assert!(is_slack_file_url("https://slack.com/files-pri/T1-F2/x"));
        // Wrong scheme, wrong host, wrong path, traversal tricks.
        assert!(!is_slack_file_url("http://files.slack.com/files-pri/T-F/x"));
        assert!(!is_slack_file_url("https://example.com/files-pri/T-F/x"));
        assert!(!is_slack_file_url(
            "https://files.slack.com.evil.com/files-pri/T-F/x"
        ));
        assert!(!is_slack_file_url("https://files.slack.com/api/x"));
        assert!(!is_slack_file_url("https://files.slack.com/files-pri/"));
        assert!(!is_slack_file_url(
            "https://files.slack.com/files-pri/../secret"
        ));
        assert!(!is_slack_file_url(
            "https://files.slack.com/files-pri/%2e%2e/secret"
        ));
        assert!(!is_slack_file_url(
            "https://user:pass@files.slack.com/files-pri/T-F/x"
        ));
        assert!(
            assert_safe_slack_file_url("https://files.slack.com/files-pri/T123-F456/img.png")
                .is_ok()
        );
        assert_eq!(
            assert_safe_slack_file_url("https://example.com/files-pri/T-F/x"),
            Err(SsrfError::NotSlackFileUrl)
        );
    }
}
