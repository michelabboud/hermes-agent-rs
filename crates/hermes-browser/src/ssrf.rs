//! IMDS / SSRF guard for browser navigation targets.
//!
//! Pure, DNS-free predicate ported from the Python floors
//! (`utils/url_safety.py`, `tools/browser_url_policy.py`):
//!
//! * Cloud metadata targets are blocked **unconditionally** — every
//!   allowlist toggle still refuses `169.254.169.254`, the ECS/Azure/
//!   Alibaba metadata IPs, `fd00:ec2::254`, `metadata.google.internal`
//!   / `metadata.goog`, including IPv4-mapped (`::ffff:a.b.c.d`) and
//!   IPv4-translated (`::ffff:0:a.b.c.d`) spellings and numeric-host
//!   spellings browsers accept (decimal / hex / octal / short forms).
//!   A local Chromium on a cloud VM still reaches the host IMDS, so
//!   there is no "local backend" exemption for this floor.
//! * Private / loopback / link-local / CGNAT / unique-local targets
//!   (host literals and `localhost` / `*.local` / `*.lan` /
//!   `*.internal` names) are blocked unless the caller policy sets
//!   `allow_private` (Python: local backend / `allow_private_urls`).
//! * Non-`http(s)` schemes, userinfo-bearing authorities, and missing
//!   hosts are refused.
//!
//! Honest seam: hostnames that merely *resolve* to private addresses
//! (DNS rebinding) are not caught here — this check never resolves.
//! The Python upstream re-validates at connect time and pins the
//! validated IP; the Rust CDP navigator does not pin yet (see crate
//! docs). Literal-IP and authority attacks are fully covered.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use url::Url;

/// Navigation policy for [`check_url`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SsrfPolicy {
    /// Allow private/loopback/link-local targets (local backend or an
    /// explicit operator opt-in). Never lifts the metadata floor.
    pub allow_private: bool,
}

/// Why a navigation target was refused. Carries at most the host so
/// credentials embedded in a rejected URL never reach logs or errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SsrfError {
    #[error("unsupported URL scheme: {0}")]
    UnsupportedScheme(String),
    #[error("URL has no host")]
    MissingHost,
    #[error("URL carries userinfo credentials")]
    CredentialBearing,
    #[error("URL targets a cloud metadata endpoint: {0}")]
    BlockedMetadata(String),
    #[error("URL targets a private or internal address: {0}")]
    BlockedPrivate(String),
    #[error("invalid URL")]
    InvalidUrl,
}

const BLOCKED_HOSTNAMES: &[&str] = &["metadata.google.internal", "metadata.goog"];

const PRIVATE_HOST_SUFFIXES: &[&str] = &[".localhost", ".local", ".lan", ".internal"];

const METADATA_IPV4: &[Ipv4Addr] = &[
    Ipv4Addr::new(169, 254, 169, 254), // AWS/GCP/Azure/DO/Oracle IMDS
    Ipv4Addr::new(169, 254, 170, 2),   // AWS ECS task metadata
    Ipv4Addr::new(169, 254, 169, 253), // Azure IMDS wire server
    Ipv4Addr::new(100, 100, 100, 200), // Alibaba Cloud metadata
];

const METADATA_IPV6: Ipv6Addr = Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);

/// Embedded IPv4 of a v4-mapped (`::ffff:a.b.c.d`) or v4-translated
/// (`::ffff:0:a.b.c.d`, RFC 2765) IPv6 address, if any.
fn embedded_ipv4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return Some(v4);
    }
    let s = ip.segments();
    if s[..5] == [0, 0, 0, 0, 0xffff] && s[5] == 0 {
        return Some(Ipv4Addr::new(
            (s[6] >> 8) as u8,
            s[6] as u8,
            (s[7] >> 8) as u8,
            s[7] as u8,
        ));
    }
    None
}

fn is_metadata_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => METADATA_IPV4.contains(&v4),
        IpAddr::V6(v6) => {
            v6 == METADATA_IPV6 || embedded_ipv4(v6).is_some_and(|v4| METADATA_IPV4.contains(&v4))
        }
    }
}

fn ipv4_is_private(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 0 // 0.0.0.0/8 "this host"
        || o[0] == 10
        || (o[0] == 100 && (64..=127).contains(&o[1])) // CGNAT 100.64.0.0/10
        || o[0] == 127
        || (o[0] == 169 && o[1] == 254) // link-local
        || (o[0] == 172 && (16..=31).contains(&o[1]))
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24 IETF special
        || (o[0] == 192 && o[1] == 0 && o[2] == 2) // TEST-NET-1
        || (o[0] == 192 && o[1] == 88 && o[2] == 99) // deprecated 6to4 relay
        || (o[0] == 192 && o[1] == 168)
        || (o[0] == 198 && (18..=19).contains(&o[1])) // benchmarking 198.18.0.0/15
        || (o[0] == 198 && o[1] == 51 && o[2] == 100) // TEST-NET-2
        || (o[0] == 203 && o[1] == 0 && o[2] == 113) // TEST-NET-3
        || o[0] >= 240 // reserved incl. directed broadcast
        || ip.is_multicast()
}

fn ipv6_is_private(ip: Ipv6Addr) -> bool {
    if let Some(v4) = embedded_ipv4(ip) {
        return ipv4_is_private(v4);
    }
    let s = ip.segments();
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_unique_local() // fc00::/7
        || (s[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
        || (s[0] & 0xffc0) == 0xfec0 // deprecated site-local fec0::/10
        || (s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0) // discard 100::/64
        || (s[0] == 0x2001 && s[1] == 0x0002) // benchmarking 2001:2::/48
        || (s[0] == 0x2001 && (s[1] & 0xfff0) == 0x0020) // ORCHIDv2 2001:20::/28
}

fn ip_is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => ipv4_is_private(v4),
        IpAddr::V6(v6) => ipv6_is_private(v6),
    }
}

/// Parse a WHATWG-style numeric IPv4 host (`2852039166`, `0xa9fea9fe`,
/// `0251.0.0.1`, `127.1`) the way browsers read it. Returns `None` for
/// anything that is not purely numeric parts.
fn parse_numeric_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut values: Vec<u64> = Vec::with_capacity(parts.len());
    for part in &parts {
        if part.is_empty() {
            return None;
        }
        let value = if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            u64::from_str_radix(hex, 16).ok()?
        } else if part.len() > 1 && part.starts_with('0') {
            if !part.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
                return None;
            }
            u64::from_str_radix(part, 8).ok()?
        } else {
            if !part.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            part.parse::<u64>().ok()?
        };
        values.push(value);
    }
    // All but the last part are single bytes; the last fills the rest.
    let last_max: u64 = match values.len() {
        1 => u32::MAX as u64,
        2 => 0x00ff_ffff,
        3 => 0x0000_ffff,
        _ => 0xff,
    };
    if *values.last().unwrap() > last_max {
        return None;
    }
    for v in &values[..values.len() - 1] {
        if *v > 0xff {
            return None;
        }
    }
    let mut octets = [0u8; 4];
    for (i, v) in values[..values.len() - 1].iter().enumerate() {
        octets[i] = *v as u8;
    }
    let last = *values.last().unwrap();
    let tail = 4 - (values.len() - 1);
    for i in 0..tail {
        let shift = (tail - 1 - i) * 8;
        octets[values.len() - 1 + i] = (last >> shift) as u8;
    }
    Some(Ipv4Addr::from(octets))
}

fn host_is_private_name(host_lc: &str) -> bool {
    host_lc == "localhost"
        || PRIVATE_HOST_SUFFIXES
            .iter()
            .any(|suffix| host_lc.ends_with(suffix))
}

/// Validate a navigation target under `policy`. Returns the parsed URL.
pub fn check_url(raw: &str, policy: SsrfPolicy) -> Result<Url, SsrfError> {
    let parsed = Url::parse(raw.trim()).map_err(|_| SsrfError::InvalidUrl)?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(SsrfError::UnsupportedScheme(scheme));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SsrfError::CredentialBearing);
    }
    let host = parsed.host_str().ok_or(SsrfError::MissingHost)?;
    if host.is_empty() {
        return Err(SsrfError::MissingHost);
    }
    let host_lc = host.to_ascii_lowercase();
    let host_name = host_lc.trim_end_matches('.');
    // Metadata floor: unconditional, before any allow_private check.
    if BLOCKED_HOSTNAMES.contains(&host_name) {
        return Err(SsrfError::BlockedMetadata(host_name.to_owned()));
    }
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let literal_ip: Option<IpAddr> = bare
        .parse::<IpAddr>()
        .ok()
        .or_else(|| parse_numeric_ipv4(&bare.to_ascii_lowercase()).map(IpAddr::V4));
    if let Some(ip) = literal_ip {
        if is_metadata_ip(ip) {
            return Err(SsrfError::BlockedMetadata(ip.to_string()));
        }
        if !policy.allow_private && ip_is_private(ip) {
            return Err(SsrfError::BlockedPrivate(ip.to_string()));
        }
        return Ok(parsed);
    }
    if !policy.allow_private && host_is_private_name(host_name) {
        return Err(SsrfError::BlockedPrivate(host_name.to_owned()));
    }
    Ok(parsed)
}

/// Boolean form of [`check_url`].
pub fn is_allowed(raw: &str, policy: SsrfPolicy) -> bool {
    check_url(raw, policy).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRICT: SsrfPolicy = SsrfPolicy {
        allow_private: false,
    };
    const ALLOW_PRIVATE: SsrfPolicy = SsrfPolicy {
        allow_private: true,
    };

    #[test]
    fn public_targets_allowed_under_both_policies() {
        for u in [
            "https://example.com/page",
            "http://8.8.8.8/x",
            "https://[2606:4700:4700::1111]/x",
            "http://100.128.0.1/x", // just outside CGNAT
            "http://172.32.0.1/x",  // just outside 172.16/12
            "http://192.169.0.1/x", // just outside 192.168/16
            "http://198.20.0.1/x",  // just outside 198.18/15
            "https://sub.example.co.uk/a?q=1",
        ] {
            assert!(is_allowed(u, STRICT), "strict should allow {u}");
            assert!(is_allowed(u, ALLOW_PRIVATE), "allow should pass {u}");
        }
    }

    #[test]
    fn metadata_floor_is_unconditional() {
        for u in [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.170.2/v2/credentials",
            "http://169.254.169.253/metadata/instance",
            "http://100.100.100.200/latest/meta-data/",
            "http://[fd00:ec2::254]/latest",
            "http://[::ffff:169.254.169.254]/latest",
            "http://[::ffff:0:169.254.169.254]/latest", // v4-translated spelling
            "https://metadata.google.internal/computeMetadata/v1/",
            "https://metadata.goog/computeMetadata/v1/",
            "https://METADATA.GOOGLE.INTERNAL./x", // case + trailing dot
            "http://2852039166/latest",            // decimal spelling of 169.254.169.254
            "http://0xa9fea9fe/latest",            // hex spelling
        ] {
            assert!(
                matches!(check_url(u, STRICT), Err(SsrfError::BlockedMetadata(_))),
                "metadata must be blocked (strict): {u}"
            );
            assert!(
                matches!(
                    check_url(u, ALLOW_PRIVATE),
                    Err(SsrfError::BlockedMetadata(_))
                ),
                "metadata must stay blocked even with allow_private: {u}"
            );
        }
        assert_eq!(
            check_url("http://169.254.169.254/latest", STRICT),
            Err(SsrfError::BlockedMetadata("169.254.169.254".into()))
        );
        assert_eq!(
            check_url("https://metadata.google.internal/x", STRICT),
            Err(SsrfError::BlockedMetadata(
                "metadata.google.internal".into()
            ))
        );
    }

    #[test]
    fn private_targets_blocked_unless_allowed() {
        for u in [
            "http://10.0.0.5/x",
            "http://172.16.3.4/x",
            "http://172.31.255.255/x",
            "http://192.168.1.1/x",
            "http://127.0.0.1:8080/x",
            "http://[::1]/x",
            "http://[fe80::1]/x",
            "http://169.254.1.1/x", // link-local, not a metadata IP
            "http://[fd00::1]/x",   // unique-local, not the metadata address
            "http://100.64.0.1/x",
            "http://100.127.9.9/x",
            "http://0.0.0.0/x",
            "http://[::ffff:192.168.0.1]/x",
            "http://2130706433/x", // decimal spelling of 127.0.0.1
            "http://127.1/x",      // short spelling of 127.0.0.1
            "https://localhost/x",
            "https://app.localhost/x",
            "https://printer.local/x",
            "https://nas.lan/x",
            "https://svc.internal/x",
        ] {
            assert!(
                matches!(check_url(u, STRICT), Err(SsrfError::BlockedPrivate(_))),
                "strict must block private {u}, got {:?}",
                check_url(u, STRICT)
            );
            assert!(is_allowed(u, ALLOW_PRIVATE), "allow_private must pass {u}");
        }
    }

    #[test]
    fn schemes_credentials_and_garbage_are_refused() {
        for u in [
            "ftp://example.com/x",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/plain,hi",
            "//example.com/no-scheme",
            "",
            "not a url",
            "https://user:pass@example.com/x",
            "https://user@example.com/x",
            "https://example.com@evil.example/x",
        ] {
            assert!(!is_allowed(u, STRICT), "must refuse {u:?}");
            assert!(!is_allowed(u, ALLOW_PRIVATE), "must refuse {u:?} (allow)");
        }
        assert_eq!(
            check_url("ftp://example.com/x", STRICT),
            Err(SsrfError::UnsupportedScheme("ftp".into()))
        );
        assert_eq!(
            check_url("https://user:pass@example.com/x", STRICT),
            Err(SsrfError::CredentialBearing)
        );
    }

    #[test]
    fn numeric_ipv4_parser_matches_browser_readings() {
        assert_eq!(
            parse_numeric_ipv4("2852039166"),
            Some(Ipv4Addr::new(169, 254, 169, 254))
        );
        assert_eq!(
            parse_numeric_ipv4("0xa9fea9fe"),
            Some(Ipv4Addr::new(169, 254, 169, 254))
        );
        assert_eq!(
            parse_numeric_ipv4("127.1"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(
            parse_numeric_ipv4("0300.0250.0.1"),
            Some(Ipv4Addr::new(192, 168, 0, 1))
        );
        assert_eq!(parse_numeric_ipv4("999.1.1.1"), None);
        assert_eq!(parse_numeric_ipv4("example.com"), None);
        assert_eq!(parse_numeric_ipv4("deadbeef"), None);
        assert_eq!(parse_numeric_ipv4("1.2.3.4.5"), None);
    }
}
