//! Profile-scoped secret resolution (Wave 0 trait surface).
//!
//! Ports the fail-closed core of Python `agent/secret_scope.py`: in a
//! multiplexed process each profile's secrets live in a task-local scope,
//! and reading a scoped secret with no scope installed is an error — it
//! never falls back to the process environment or to a sibling/default
//! profile. A miss inside an installed scope is `Ok(None)`, never another
//! profile's value.
//!
//! Wave 2-E adds the real sources ([`EnvSecretSource`],
//! [`CommandSecretSource`], [`FileSecretSource`]) and the secrets-owned
//! credentials SQLite store ([`CredentialsStore`], its own file only —
//! never shared with any other component's DB). Values in the
//! credentials DB are stored as-is bytes for now; encryption at rest
//! (age) is Wave 3 hardening and is deliberately not half-implemented
//! here. Sources are consulted only through the scope gate
//! ([`scoped_fetch`]) or while building a scope
//! ([`collect_profile_scope`]); [`ProfileScope`] itself stays fail-closed.
//!
//! Callers that run single-profile must still install a scope (possibly
//! the profile's own loaded map) before reading scoped secrets; there is
//! deliberately no unscoped fast path.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use secrecy::SecretString;
use zeroize::Zeroize;

pub mod credentials;
pub mod sources;

pub use credentials::CredentialsStore;
pub use secrecy::ExposeSecret;
pub use sources::{CommandSecretSource, EnvSecretSource, FileSecretSource};

/// A secret name is not visible because no [`ProfileScope`] is installed
/// for the current task. This is the fail-closed error: callers must not
/// retry against the process environment or another profile.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "no profile secret scope is active for this task (fail-closed); refusing to read secret '{name}'"
)]
pub struct UnscopedSecretError {
    pub name: String,
}

/// Errors from a [`SecretSource`] fetch.
#[derive(Debug, thiserror::Error)]
pub enum SecretError {
    #[error("secret source '{source_id}' failed: {message}")]
    Source { source_id: String, message: String },
    #[error(
        "invalid profile name '{profile}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$ (hermes-home ProfileName contract)"
    )]
    InvalidProfile { profile: String },
    #[error("credentials store '{path}' failed: {message}")]
    Credentials { path: String, message: String },
    #[error("secret file '{path}' failed: {message}")]
    SecretFile { path: String, message: String },
}

/// Profile-name grammar shared with `hermes-home`'s `ProfileName`:
/// `^[a-z0-9][a-z0-9_-]{0,63}$`. Hand-rolled (no regex dep in this crate).
pub fn is_valid_profile_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return false,
    }
    name.len() <= 64
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// An immutable set of secrets bound to one profile, installed as the
/// task-local scope via [`with_profile_scope`].
#[derive(Debug, Clone)]
pub struct ProfileScope {
    profile: String,
    secrets: Arc<HashMap<String, SecretString>>,
}

impl ProfileScope {
    pub fn new(profile: impl Into<String>, secrets: HashMap<String, SecretString>) -> Self {
        ProfileScope {
            profile: profile.into(),
            secrets: Arc::new(secrets),
        }
    }

    /// Validated constructor: rejects profile names outside the
    /// `hermes-home` grammar so a scope can never be installed under a
    /// name no other crate will resolve to the same profile home.
    pub fn try_new(
        profile: impl Into<String>,
        secrets: HashMap<String, SecretString>,
    ) -> Result<Self, SecretError> {
        let profile = profile.into();
        if !is_valid_profile_name(&profile) {
            return Err(SecretError::InvalidProfile { profile });
        }
        Ok(ProfileScope::new(profile, secrets))
    }

    /// Convenience constructor from plain strings; values are moved into
    /// [`SecretString`]s (the source strings are zeroized after the copy).
    pub fn from_str_map(
        profile: impl Into<String>,
        pairs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        let mut map = HashMap::new();
        for (k, v) in pairs {
            let mut value = v.into();
            map.insert(k.into(), SecretString::new(value.clone().into_boxed_str()));
            value.zeroize();
        }
        ProfileScope::new(profile, map)
    }

    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Look up `name` in this scope only. A miss is `None`; this scope
    /// never consults any other profile or the process environment.
    pub fn get(&self, name: &str) -> Option<SecretString> {
        self.secrets.get(name).cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.secrets.contains_key(name)
    }

    pub fn len(&self) -> usize {
        self.secrets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.secrets.is_empty()
    }
}

tokio::task_local! {
    static CURRENT_SCOPE: Arc<ProfileScope>;
}

/// Run `fut` with `scope` installed as this task's [`ProfileScope`].
/// Nested calls shadow the outer scope: reads inside the inner scope see
/// only the inner profile's secrets (an inner miss is `None`, never the
/// outer profile's value). The outer scope is restored when `fut` ends.
///
/// Note: tokio task-locals do not propagate into `tokio::spawn`ed tasks.
/// Spawned work must install its own scope (or capture and re-enter it),
/// otherwise reads there fail closed with [`UnscopedSecretError`].
pub async fn with_profile_scope<Fut>(scope: ProfileScope, fut: Fut) -> Fut::Output
where
    Fut: Future,
{
    CURRENT_SCOPE.scope(Arc::new(scope), fut).await
}

/// The currently installed scope, if any.
pub fn current_scope() -> Option<Arc<ProfileScope>> {
    CURRENT_SCOPE.try_with(Arc::clone).ok()
}

/// Read a scoped secret from the current task's scope.
///
/// - No scope installed: `Err(UnscopedSecretError)` (fail-closed).
/// - Scope installed, name present: `Ok(Some(secret))`.
/// - Scope installed, name absent: `Ok(None)` — never another profile's
///   value, never the process environment.
pub fn scoped_secret(name: &str) -> Result<Option<SecretString>, UnscopedSecretError> {
    match CURRENT_SCOPE.try_with(|scope| scope.get(name)) {
        Ok(found) => Ok(found),
        Err(_) => Err(UnscopedSecretError {
            name: name.to_string(),
        }),
    }
}

/// Like [`scoped_secret`], but for a fallback ladder: `Ok(None)` (a scoped
/// miss) may continue to the caller's next rung, while
/// `Err(UnscopedSecretError)` must abort the ladder. Kept as a distinct
/// name so the two cases cannot be confused at call sites.
pub fn scoped_secret_or_unscoped(name: &str) -> Result<Option<SecretString>, UnscopedSecretError> {
    scoped_secret(name)
}

/// Error from [`scoped_fetch`]: the two cases a caller must not confuse —
/// no scope installed (abort; never consult a source) versus a source
/// failure inside an installed scope.
#[derive(Debug, thiserror::Error)]
pub enum ScopedFetchError {
    #[error("{0}")]
    Unscoped(#[from] UnscopedSecretError),
    #[error("{0}")]
    Source(#[from] SecretError),
}

/// Fetch `name` from `source`, but only inside an installed
/// [`ProfileScope`]. With no scope active this returns
/// [`ScopedFetchError::Unscoped`] *before* the source is consulted
/// (fail-closed: a source must never become an unscoped back door to
/// the process environment or another profile's store). Inside a scope
/// the source is asked directly; the scope's own map remains the
/// synchronous fast path via [`scoped_secret`].
pub async fn scoped_fetch(
    source: &dyn SecretSource,
    name: &str,
) -> Result<Option<SecretString>, ScopedFetchError> {
    if current_scope().is_none() {
        return Err(UnscopedSecretError {
            name: name.to_string(),
        }
        .into());
    }
    Ok(source.fetch(name).await?)
}

/// Build a [`ProfileScope`] by consulting `sources` in order for each of
/// `names`; the first hit wins (staged publish: nothing is installed
/// until the caller wraps reads in [`with_profile_scope`]). This is the
/// one place sources are consulted scope-free — it *creates* the scope.
/// A source error aborts the build (no partial scope).
pub async fn collect_profile_scope(
    profile: impl Into<String>,
    sources: &[Arc<dyn SecretSource>],
    names: &[String],
) -> Result<ProfileScope, SecretError> {
    let mut secrets: HashMap<String, SecretString> = HashMap::new();
    for name in names {
        for source in sources {
            if let Some(value) = source.fetch(name).await? {
                secrets.insert(name.clone(), value);
                break;
            }
        }
    }
    ProfileScope::try_new(profile, secrets)
}

/// A pluggable secret provider (environment overlay, 1Password, Bitwarden,
/// command source, ...). Wave 0 defines the trait and an in-memory impl;
/// real sources land in Wave 2-E.
///
/// The boxed-future signature keeps the trait dyn-compatible without an
/// async-trait dependency. Implementations must never raise across
/// profiles: returning `Ok(None)` means "this source does not hold the
/// name", and resolving across profiles is [`ProfileScope`]'s job, not
/// the source's.
pub trait SecretSource: Send + Sync {
    /// Stable identifier for provenance/logging (never a secret value).
    fn source_id(&self) -> &str;

    /// Fetch `name` from this source only.
    fn fetch<'a>(
        &'a self,
        name: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<SecretString>, SecretError>> + Send + 'a>>;
}

/// In-memory [`SecretSource`] over a fixed map. Used by tests and as the
/// Wave 0 stand-in behind [`ProfileScope`]s built from loaded maps.
#[derive(Debug, Clone)]
pub struct InMemorySecretSource {
    id: String,
    secrets: HashMap<String, SecretString>,
}

impl InMemorySecretSource {
    pub fn new(
        id: impl Into<String>,
        pairs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        let mut secrets = HashMap::new();
        for (k, v) in pairs {
            let mut value = v.into();
            secrets.insert(k.into(), SecretString::new(value.clone().into_boxed_str()));
            value.zeroize();
        }
        InMemorySecretSource {
            id: id.into(),
            secrets,
        }
    }
}

impl SecretSource for InMemorySecretSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn fetch<'a>(
        &'a self,
        name: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<SecretString>, SecretError>> + Send + 'a>> {
        let found = self.secrets.get(name).cloned();
        Box::pin(async move { Ok(found) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(profile: &str, pairs: &[(&str, &str)]) -> ProfileScope {
        ProfileScope::from_str_map(
            profile,
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string())),
        )
    }

    #[tokio::test]
    async fn unset_scope_fails_closed() {
        let err = scoped_secret("ANY_KEY").unwrap_err();
        assert_eq!(err.name, "ANY_KEY");
        assert!(matches!(
            scoped_secret_or_unscoped("X"),
            Err(UnscopedSecretError { .. })
        ));
        // Even a name present in the process env must not leak through.
        let err = scoped_secret("PATH").unwrap_err();
        assert_eq!(err.name, "PATH");
    }

    #[tokio::test]
    async fn scoped_hit_and_miss() {
        let s = scope("alpha", &[("API_KEY", "alpha-secret")]);
        with_profile_scope(s, async {
            let hit = scoped_secret("API_KEY").unwrap().expect("hit");
            assert_eq!(hit.expose_secret(), "alpha-secret");
            // Miss inside a scope is None, not an error and not a fallback.
            assert!(scoped_secret("OTHER_KEY").unwrap().is_none());
            assert_eq!(current_scope().unwrap().profile(), "alpha");
        })
        .await;
        // Scope is gone again after the block: fail-closed resumes.
        assert!(scoped_secret("API_KEY").is_err());
    }

    #[tokio::test]
    async fn miss_never_reads_sibling_profile() {
        let alpha = scope(
            "alpha",
            &[("SHARED_NAME", "alpha-value"), ("ONLY_ALPHA", "a")],
        );
        let beta = scope("beta", &[("SHARED_NAME", "beta-value"), ("ONLY_BETA", "b")]);
        with_profile_scope(alpha, async {
            assert_eq!(
                scoped_secret("SHARED_NAME")
                    .unwrap()
                    .unwrap()
                    .expose_secret(),
                "alpha-value"
            );
            // Beta holds ONLY_BETA; alpha's scope must miss, not borrow it.
            assert!(scoped_secret("ONLY_BETA").unwrap().is_none());
        })
        .await;
        with_profile_scope(beta, async {
            assert!(scoped_secret("ONLY_ALPHA").unwrap().is_none());
        })
        .await;
    }

    #[tokio::test]
    async fn nested_scope_shadows_without_falling_back() {
        let outer = scope("outer", &[("K", "outer-value"), ("OUTER_ONLY", "o")]);
        let inner = scope("inner", &[("K", "inner-value")]);
        with_profile_scope(outer, async {
            with_profile_scope(inner, async {
                assert_eq!(
                    scoped_secret("K").unwrap().unwrap().expose_secret(),
                    "inner-value"
                );
                // Inner miss must NOT fall back to the outer profile.
                assert!(scoped_secret("OUTER_ONLY").unwrap().is_none());
                assert_eq!(current_scope().unwrap().profile(), "inner");
            })
            .await;
            // Outer scope restored after inner block.
            assert_eq!(current_scope().unwrap().profile(), "outer");
            assert_eq!(
                scoped_secret("OUTER_ONLY")
                    .unwrap()
                    .unwrap()
                    .expose_secret(),
                "o"
            );
        })
        .await;
    }

    #[tokio::test]
    async fn spawned_task_does_not_inherit_scope() {
        let s = scope("alpha", &[("K", "v")]);
        with_profile_scope(s, async {
            let handle = tokio::spawn(async { scoped_secret("K") });
            // Task-locals do not propagate across spawn: fail-closed.
            assert!(handle.await.unwrap().is_err());
        })
        .await;
    }

    #[tokio::test]
    async fn secret_source_fetch_hit_and_miss() {
        let source = InMemorySecretSource::new("test-env", [("TOKEN", "tok-1")]);
        assert_eq!(source.source_id(), "test-env");
        let hit = source.fetch("TOKEN").await.unwrap().expect("hit");
        assert_eq!(hit.expose_secret(), "tok-1");
        assert!(source.fetch("MISSING").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn secret_string_debug_is_redacted() {
        let s = scope("alpha", &[("K", "super-secret-value")]);
        let fetched = s.get("K").unwrap();
        let rendered = format!("{fetched:?}");
        assert!(
            !rendered.contains("super-secret-value"),
            "Debug leaked: {rendered}"
        );
    }

    #[test]
    fn scope_accessors() {
        let s = scope("alpha", &[("A", "1"), ("B", "2")]);
        assert_eq!(s.len(), 2);
        assert!(!s.is_empty());
        assert!(s.contains("A"));
        assert!(!s.contains("ZZZ"));
        assert!(ProfileScope::from_str_map("empty", [] as [(&str, &str); 0]).is_empty());
    }

    #[test]
    fn profile_name_validation_matches_hermes_home_grammar() {
        assert!(is_valid_profile_name("default"));
        assert!(is_valid_profile_name("a"));
        assert!(is_valid_profile_name("team-1_x"));
        assert!(!is_valid_profile_name(""));
        assert!(!is_valid_profile_name("-lead"));
        assert!(!is_valid_profile_name("UPPER"));
        assert!(!is_valid_profile_name("../escape"));
        assert!(!is_valid_profile_name(&"x".repeat(65)));
        let ok = ProfileScope::try_new("team-1", HashMap::new()).expect("valid name");
        assert_eq!(ok.profile(), "team-1");
        assert!(matches!(
            ProfileScope::try_new("../escape", HashMap::new()),
            Err(SecretError::InvalidProfile { .. })
        ));
    }
}
