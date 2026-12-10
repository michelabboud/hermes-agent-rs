//! Version parsing and ordering for update targets.
//!
//! Accepts dotted-numeric cores with an optional `v` prefix, an
//! optional `-prerelease` suffix, and optional `+build` metadata
//! (ignored for ordering, semver-style). Ordering: numeric segments
//! compare numerically (missing segments are 0), a prerelease sorts
//! before the same release, prerelease identifiers compare
//! numerically when both numeric, numeric before alphanumeric,
//! lexically otherwise; a longer prerelease list wins when it is a
//! prefix of the shorter. This backs the downgrade guard ported
//! from Python `update_downgrade_guard.py` (refuse moving to an
//! ancestor of the current version).

use std::cmp::Ordering;

use crate::error::{UpdateError, UpdateResult};

/// A parsed version: dotted numeric core plus prerelease identifiers.
///
/// Equality follows ordering (`1.2 == 1.2.0`, build metadata ignored),
/// not the raw input spelling.
#[derive(Debug, Clone, Eq)]
pub struct Version {
    core: Vec<u64>,
    prerelease: Vec<PreIdent>,
    raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreIdent {
    Numeric(u64),
    Alpha(String),
}

impl Version {
    /// Parse `input` (`v1.2.3`, `1.2`, `2.0.0-rc.1+build`).
    pub fn parse(input: &str) -> UpdateResult<Self> {
        let invalid = |reason: &str| UpdateError::InvalidVersion {
            input: input.to_owned(),
            reason: reason.to_owned(),
        };
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(invalid("version must not be empty"));
        }
        let body = trimmed
            .strip_prefix(['v', 'V'])
            .filter(|rest| rest.as_bytes().first().is_some_and(|b| b.is_ascii_digit()))
            .unwrap_or(trimmed);
        let (core_str, pre_str) = match body.split_once('-') {
            Some((core, pre)) => (core, Some(pre)),
            None => (body, None),
        };
        let core_str = match core_str.split_once('+') {
            Some((core, _build)) => core,
            None => core_str,
        };
        if core_str.is_empty() {
            return Err(invalid("version core must not be empty"));
        }
        let mut core = Vec::new();
        for segment in core_str.split('.') {
            if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("version core segments must be numeric"));
            }
            core.push(
                segment
                    .parse::<u64>()
                    .map_err(|_| invalid("version core segment overflows u64"))?,
            );
        }
        let mut prerelease = Vec::new();
        if let Some(pre) = pre_str {
            let pre = match pre.split_once('+') {
                Some((p, _build)) => p,
                None => pre,
            };
            if pre.is_empty() {
                return Err(invalid("prerelease must not be empty after '-'"));
            }
            for ident in pre.split('.') {
                if ident.is_empty()
                    || !ident
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                {
                    return Err(invalid(
                        "prerelease identifiers must be alphanumeric or '-'",
                    ));
                }
                if ident.bytes().all(|b| b.is_ascii_digit()) {
                    prerelease.push(PreIdent::Numeric(
                        ident
                            .parse::<u64>()
                            .map_err(|_| invalid("prerelease number overflows u64"))?,
                    ));
                } else {
                    prerelease.push(PreIdent::Alpha(ident.to_owned()));
                }
            }
        }
        Ok(Self {
            core,
            prerelease,
            raw: trimmed.to_owned(),
        })
    }

    /// The original input string.
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Numeric core segments.
    pub fn core(&self) -> &[u64] {
        &self.core
    }

    /// True when this version carries a prerelease suffix.
    pub fn is_prerelease(&self) -> bool {
        !self.prerelease.is_empty()
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        let len = self.core.len().max(other.core.len());
        for i in 0..len {
            let ord = self
                .core
                .get(i)
                .copied()
                .unwrap_or(0)
                .cmp(&other.core.get(i).copied().unwrap_or(0));
            if ord != Ordering::Equal {
                return ord;
            }
        }
        match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater, // release > prerelease
            (false, true) => Ordering::Less,
            (false, false) => {
                let len = self.prerelease.len().max(other.prerelease.len());
                for i in 0..len {
                    match (self.prerelease.get(i), other.prerelease.get(i)) {
                        (None, Some(_)) => return Ordering::Less,
                        (Some(_), None) => return Ordering::Greater,
                        (Some(a), Some(b)) => {
                            let ord = match (a, b) {
                                (PreIdent::Numeric(x), PreIdent::Numeric(y)) => x.cmp(y),
                                (PreIdent::Numeric(_), PreIdent::Alpha(_)) => Ordering::Less,
                                (PreIdent::Alpha(_), PreIdent::Numeric(_)) => Ordering::Greater,
                                (PreIdent::Alpha(x), PreIdent::Alpha(y)) => x.cmp(y),
                            };
                            if ord != Ordering::Equal {
                                return ord;
                            }
                        }
                        (None, None) => {}
                    }
                }
                Ordering::Equal
            }
        }
    }
}

impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compare two version strings (see module docs for the rules).
pub fn cmp_versions(a: &str, b: &str) -> UpdateResult<Ordering> {
    Ok(Version::parse(a)?.cmp(&Version::parse(b)?))
}

/// Downgrade guard: `Ok(())` when `target` is strictly newer than
/// `current`, [`UpdateError::DowngradeRefused`] otherwise (already
/// current counts as refused-for-apply; callers that treat
/// equal-as-noop check equality first via [`cmp_versions`]).
pub fn ensure_upgrade(current: &str, target: &str) -> UpdateResult<()> {
    match cmp_versions(target, current)? {
        Ordering::Greater => Ok(()),
        _ => Err(UpdateError::DowngradeRefused {
            current: current.to_owned(),
            target: target.to_owned(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).expect("parse")
    }

    #[test]
    fn numeric_segments_compare_numerically_not_lexically() {
        assert!(v("1.10.0") > v("1.9.9"));
        assert!(v("2.0") > v("1.999.999"));
        assert_eq!(v("1.2"), v("1.2.0"));
        assert_eq!(v("v1.2.3"), v("1.2.3"));
        assert!(v("1.2.4") > v("1.2.3"));
    }

    #[test]
    fn prerelease_sorts_before_release() {
        assert!(v("1.0.0-alpha") < v("1.0.0"));
        assert!(v("1.0.0-alpha") < v("1.0.0-alpha.1"));
        assert!(v("1.0.0-alpha.1") < v("1.0.0-alpha.beta"));
        assert!(v("1.0.0-alpha.beta") < v("1.0.0-beta"));
        assert!(v("1.0.0-beta") < v("1.0.0-beta.2"));
        assert!(v("1.0.0-beta.2") < v("1.0.0-beta.11"));
        assert!(v("1.0.0-beta.11") < v("1.0.0-rc.1"));
        assert!(v("1.0.0-rc.1") < v("1.0.0"));
    }

    #[test]
    fn build_metadata_ignored_for_ordering() {
        assert_eq!(v("1.0.0+build5"), v("1.0.0"));
        assert_eq!(v("1.0.0-rc.1+build5"), v("1.0.0-rc.1"));
    }

    #[test]
    fn malformed_versions_are_typed_errors_never_panics() {
        for bad in [
            "", " ", "v", "1..2", "1.a.2", "-1.0", "1.0-", "1.0-a..b", "1.0-a_b",
        ] {
            let err = Version::parse(bad).expect_err("malformed must err");
            assert!(
                matches!(err, UpdateError::InvalidVersion { .. }),
                "{bad:?}: {err:?}"
            );
        }
    }

    #[test]
    fn upgrade_guard_refuses_equal_and_older() {
        assert!(ensure_upgrade("1.2.3", "1.2.4").is_ok());
        assert!(ensure_upgrade("1.2.3", "2.0.0-rc.1").is_ok());
        for target in ["1.2.3", "1.2.2", "1.0.0", "v1.2.3"] {
            let err = ensure_upgrade("1.2.3", target).expect_err("must refuse");
            assert!(
                matches!(err, UpdateError::DowngradeRefused { .. }),
                "{target}: {err:?}"
            );
        }
        // Malformed input surfaces as InvalidVersion, not a refusal.
        let err = ensure_upgrade("1.2.3", "banana").expect_err("malformed");
        assert!(matches!(err, UpdateError::InvalidVersion { .. }));
    }

    #[test]
    fn cmp_versions_helper() {
        assert_eq!(cmp_versions("1.0", "2.0").expect("cmp"), Ordering::Less);
        assert_eq!(cmp_versions("2.0", "2.0.0").expect("cmp"), Ordering::Equal);
    }
}
