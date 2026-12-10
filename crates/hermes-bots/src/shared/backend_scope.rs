//! Composite backend scope keys for the multi-connection registry.
//!
//! Pure port of TypeScript `apps/shared/src/backend-scope.ts`, shared
//! between the Electron main process (backend pool keying) and the
//! renderer (secondary socket registry) so both sides derive identical
//! keys.
//!
//! The local/primary connection keeps the *bare* profile key: every
//! legacy pool entry, reaper log line, and touch call stays
//! byte-identical for single-source users. Non-local connections get
//! `conn:<id>::<profile>`, which cannot collide with a plain profile
//! name (colons are invalid in profile names).

/// Connection id of the local/primary connection.
pub const LOCAL_CONNECTION_ID: &str = "local";

fn profile_key(profile: Option<&str>) -> &str {
    match profile.map(str::trim) {
        Some(p) if !p.is_empty() => p,
        _ => "default",
    }
}

fn trimmed(value: Option<&str>) -> &str {
    value.map(str::trim).unwrap_or("")
}

/// Pool key for a connection/profile pair. Null/empty/`local` connection
/// ids keep the bare (legacy) profile key; anything else is scoped as
/// `conn:<id>::<profile>`.
pub fn backend_scope_key(connection_id: Option<&str>, profile: Option<&str>) -> String {
    let profile = profile_key(profile);
    let connection = trimmed(connection_id);
    if connection.is_empty() || connection == LOCAL_CONNECTION_ID {
        return profile.to_owned();
    }
    format!("conn:{connection}::{profile}")
}

/// Registry-route key that does *not* collapse an explicit `local`
/// source id: only a null/empty id identifies the legacy profile-only
/// route. The distinction matters for teardown of the `local` entry.
pub fn registry_backend_scope_key(connection_id: Option<&str>, profile: Option<&str>) -> String {
    let profile = profile_key(profile);
    let connection = trimmed(connection_id);
    if connection.is_empty() {
        return profile.to_owned();
    }
    format!("conn:{connection}::{profile}")
}

/// Prefix shared by every pool key owned by a connection (teardown on
/// remove sweeps keys starting with it).
pub fn backend_scope_prefix(connection_id: &str) -> String {
    format!("conn:{}::", connection_id.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_connection_keeps_bare_profile_key() {
        assert_eq!(backend_scope_key(None, Some("alice")), "alice");
        assert_eq!(backend_scope_key(Some(""), Some("alice")), "alice");
        assert_eq!(backend_scope_key(Some("local"), Some("alice")), "alice");
        assert_eq!(backend_scope_key(Some(" local "), Some(" alice ")), "alice");
    }

    #[test]
    fn remote_connection_is_scoped() {
        assert_eq!(
            backend_scope_key(Some("ssh-box"), Some("alice")),
            "conn:ssh-box::alice"
        );
    }

    #[test]
    fn missing_profile_defaults_to_default() {
        assert_eq!(backend_scope_key(None, None), "default");
        assert_eq!(backend_scope_key(Some("local"), Some("  ")), "default");
        assert_eq!(
            backend_scope_key(Some("ssh-box"), None),
            "conn:ssh-box::default"
        );
    }

    #[test]
    fn registry_key_preserves_explicit_local() {
        assert_eq!(
            registry_backend_scope_key(Some("local"), Some("alice")),
            "conn:local::alice"
        );
        assert_eq!(registry_backend_scope_key(None, Some("alice")), "alice");
        assert_eq!(registry_backend_scope_key(Some(""), Some("alice")), "alice");
    }

    #[test]
    fn prefix_matches_scoped_keys() {
        assert_eq!(backend_scope_prefix(" ssh-box "), "conn:ssh-box::");
        let key = backend_scope_key(Some("ssh-box"), Some("alice"));
        assert!(key.starts_with(&backend_scope_prefix("ssh-box")));
    }
}
