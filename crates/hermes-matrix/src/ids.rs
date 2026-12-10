//! Matrix identifier parsing: user ids (`@local:server`), room ids
//! (`!opaque:server`) and event ids (`$opaque`).
//!
//! Parsing is validation for gating (admission, mention extraction, send
//! targets), not a full Matrix spec implementation. Malformed input is an
//! [`IdError`] value, never a panic.

use std::fmt;

/// Why an identifier string was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdError {
    /// Wrong or missing sigil (`@` for users, `!` for rooms, `$` for events).
    #[error("identifier {input:?} does not start with {expected:?}")]
    BadSigil {
        /// The offending input.
        input: String,
        /// Expected leading character.
        expected: char,
    },
    /// No valid `:server` suffix could be found.
    #[error("identifier {input:?} has no valid server-name suffix")]
    MissingServer {
        /// The offending input.
        input: String,
    },
    /// Local part (or opaque part) is empty.
    #[error("identifier {input:?} has an empty local part")]
    EmptyLocalPart {
        /// The offending input.
        input: String,
    },
    /// Contains whitespace, control characters, or ID delimiters.
    #[error("identifier {input:?} contains invalid character {ch:?}")]
    InvalidChar {
        /// The offending input.
        input: String,
        /// The first invalid character found.
        ch: char,
    },
    /// Server-name portion failed validation.
    #[error("identifier {input:?} has invalid server name {server:?}")]
    InvalidServerName {
        /// The offending input.
        input: String,
        /// The rejected server-name portion.
        server: String,
    },
}

/// A validated Matrix user id, e.g. `@alice:example.org`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UserId(String);

/// A validated Matrix room id, e.g. `!abc123:example.org`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RoomId(String);

/// A validated Matrix event id, e.g. `$somename` (v2+) or `$ev:example.org` (v1).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EventId(String);

macro_rules! id_type {
    ($name:ident, $parse:ident, $sigil:expr) => {
        impl $name {
            /// Parse and validate an identifier string.
            pub fn $parse(input: &str) -> Result<Self, IdError> {
                parse_sigiled(input, $sigil, true).map(Self)
            }

            /// Borrow the validated identifier text.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }
    };
}

id_type!(UserId, parse_user_id, '@');
id_type!(RoomId, parse_room_id, '!');

impl EventId {
    /// Parse an event id. Event ids are opaque after the `$` sigil
    /// (modern ids carry no server suffix), so only the sigil, non-emptiness
    /// and bad characters are checked.
    pub fn parse(input: &str) -> Result<Self, IdError> {
        parse_sigiled(input, '$', false).map(Self)
    }

    /// Borrow the validated identifier text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for EventId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

fn parse_sigiled(input: &str, sigil: char, needs_server: bool) -> Result<String, IdError> {
    let rest = input.strip_prefix(sigil).ok_or_else(|| IdError::BadSigil {
        input: input.to_owned(),
        expected: sigil,
    })?;
    if rest.is_empty() {
        return Err(IdError::EmptyLocalPart {
            input: input.to_owned(),
        });
    }
    for ch in rest.chars() {
        if ch.is_whitespace() || ch.is_control() || matches!(ch, '@' | '"' | '<' | '>') {
            return Err(IdError::InvalidChar {
                input: input.to_owned(),
                ch,
            });
        }
    }
    if needs_server {
        let (local, _server) = split_server(input, rest)?;
        if local.is_empty() {
            return Err(IdError::EmptyLocalPart {
                input: input.to_owned(),
            });
        }
    }
    Ok(input.to_owned())
}

/// Split `<local>:<server>` at the first colon. The separator is the
/// first colon (as in ruma's parser): everything after it must be one
/// valid server name, port included, so `@a:example.org:8448` keeps the
/// port attached to the server and `@a:example.org:99999` is rejected
/// instead of reinterpreting `99999` as the server.
fn split_server<'a>(input: &str, rest: &'a str) -> Result<(&'a str, &'a str), IdError> {
    let Some(idx) = rest.find(':') else {
        return Err(IdError::MissingServer {
            input: input.to_owned(),
        });
    };
    let (local, server_with_colon) = rest.split_at(idx);
    let server = &server_with_colon[1..];
    if !valid_server_name(server) {
        return Err(IdError::InvalidServerName {
            input: input.to_owned(),
            server: server.to_owned(),
        });
    }
    Ok((local, server))
}

/// Validate a Matrix server name: DNS host or IP literal, optional `:port`.
pub fn valid_server_name(server: &str) -> bool {
    if server.is_empty() || server.len() > 255 {
        return false;
    }
    if let Some(rest) = server.strip_prefix('[') {
        // Bracketed IPv6 literal with optional :port.
        let Some(close) = rest.find(']') else {
            return false;
        };
        let addr = &rest[..close];
        let tail = &rest[close + 1..];
        if addr.parse::<std::net::Ipv6Addr>().is_err() {
            return false;
        }
        return tail.is_empty() || valid_port_tail(tail);
    }
    let host = match server.rsplit_once(':') {
        Some((host, port)) if is_port(port) => host,
        _ => server,
    };
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    if host.parse::<std::net::IpAddr>().is_ok() {
        return true;
    }
    // A host made only of digits and dots must be a real IPv4 address;
    // otherwise `99999` would pass as a one-label numeric hostname.
    if host.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && host.bytes().any(|b| b.is_ascii_digit())
    {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    })
}

fn valid_port_tail(tail: &str) -> bool {
    tail.strip_prefix(':').is_some_and(is_port)
}

fn is_port(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 5
        && s.bytes().all(|b| b.is_ascii_digit())
        && s.parse::<u32>().is_ok_and(|p| p <= 65535)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_user_ids() {
        for ok in [
            "@alice:example.org",
            "@bob:example.org:8448",
            "@carol:[::1]:8448",
            "@dave:localhost",
            "@erin:127.0.0.1",
            "@frank_smith-1:chat.example.co.uk",
        ] {
            let id = UserId::parse_user_id(ok).unwrap_or_else(|e| panic!("{ok} should parse: {e}"));
            assert_eq!(id.as_str(), ok);
            assert_eq!(id.to_string(), ok);
        }
    }

    #[test]
    fn parses_valid_room_and_event_ids() {
        assert_eq!(
            RoomId::parse_room_id("!abc123:example.org")
                .unwrap()
                .as_str(),
            "!abc123:example.org"
        );
        assert_eq!(
            RoomId::parse_room_id("!x_y-z:example.org:8448")
                .unwrap()
                .as_str(),
            "!x_y-z:example.org:8448"
        );
        // Modern v2/v3 event ids have no server suffix.
        assert_eq!(EventId::parse("$abcDEF123").unwrap().as_str(), "$abcDEF123");
        // Legacy v1 event ids carry one.
        assert_eq!(
            EventId::parse("$ev-1:example.org").unwrap().as_str(),
            "$ev-1:example.org"
        );
    }

    #[test]
    fn rejects_bad_sigils() {
        assert!(matches!(
            UserId::parse_user_id("alice:example.org"),
            Err(IdError::BadSigil { expected: '@', .. })
        ));
        assert!(RoomId::parse_room_id("@alice:example.org").is_err());
        assert!(EventId::parse("!room:example.org").is_err());
        assert!(UserId::parse_user_id("").is_err());
    }

    #[test]
    fn rejects_empty_local_and_missing_server() {
        assert!(matches!(
            UserId::parse_user_id("@:example.org"),
            Err(IdError::EmptyLocalPart { .. })
        ));
        assert!(matches!(
            UserId::parse_user_id("@alice"),
            Err(IdError::MissingServer { .. })
        ));
        assert!(RoomId::parse_room_id("!onlyopaque").is_err());
        assert!(EventId::parse("$").is_err());
        assert!(UserId::parse_user_id("@").is_err());
    }

    #[test]
    fn rejects_whitespace_and_controls() {
        for bad in [
            "@al ice:example.org",
            "@alice:exa mple.org",
            "@alice\t:example.org",
            "!a b:example.org",
            "$a b",
        ] {
            assert!(UserId::parse_user_id(bad).is_err(), "user {bad:?}");
            assert!(RoomId::parse_room_id(bad).is_err(), "room {bad:?}");
            assert!(EventId::parse(bad).is_err(), "event {bad:?}");
        }
    }

    #[test]
    fn rejects_invalid_server_names() {
        for bad in [
            "@alice:-bad.example.org",
            "@alice:bad-.example.org",
            "@alice:example..org",
            "@alice:example.org:99999",
            "@alice:example.org:notaport",
            "@alice:[not-an-ip]",
            "@alice:[]",
        ] {
            assert!(UserId::parse_user_id(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn server_name_validation_matrix() {
        assert!(valid_server_name("example.org"));
        assert!(valid_server_name("example.org:8448"));
        assert!(valid_server_name("localhost"));
        assert!(valid_server_name("[2001:db8::1]"));
        assert!(valid_server_name("[2001:db8::1]:443"));
        assert!(!valid_server_name(""));
        assert!(!valid_server_name("example.org:0x10"));
        assert!(!valid_server_name("-lead.example"));
    }

    #[test]
    fn separator_is_first_colon() {
        // Everything after the first colon must be a valid server name
        // (port included); a colon inside the local part therefore makes
        // the server suffix invalid and the id is rejected, rather than
        // silently reinterpreting a later colon as the separator.
        assert!(UserId::parse_user_id("@a:b:notaport.example.org").is_err());
        assert!(UserId::parse_user_id("@a:example.org:99999").is_err());
        assert!(UserId::parse_user_id("@a:99999").is_err());
    }
}
