//! Dashboard password verification and opaque credential
//! primitives (06-D1): Python-format scrypt verifier, fail-closed
//! nonces, token digests, and the shared [`AuthError`].

// Sessions and routes that use these primitives land in D2+;
// until then the module is exercised by its tests.
#![allow(dead_code)]

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, URL_SAFE_NO_PAD as BASE64_URL};
use ring::{
    digest, hmac,
    rand::{SecureRandom, SystemRandom},
};

/// Dashboard auth failure. Fixed messages only — never values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuthError {
    Invalid,
    Expired,
    Capacity,
    Unavailable,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AuthError::Invalid => "invalid credentials",
            AuthError::Expired => "credentials expired",
            AuthError::Capacity => "server at capacity",
            AuthError::Unavailable => "authentication unavailable",
        })
    }
}

impl std::error::Error for AuthError {}

/// 32 CSPRNG bytes as 43 unpadded base64url characters. Fails
/// closed when the platform RNG fails.
pub(crate) fn nonce() -> Result<String, AuthError> {
    let random = SystemRandom::new();
    let mut bytes = [0u8; 32];
    random
        .fill(&mut bytes)
        .map_err(|_| AuthError::Unavailable)?;
    Ok(BASE64_URL.encode(bytes))
}

/// SHA-256 digest for token indexes. Raw opaque tokens stay out
/// of indexes and logs; only digests are stored or compared.
pub(crate) fn token_digest(value: &str) -> [u8; 32] {
    let digest = digest::digest(&digest::SHA256, value.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Password verifier over the canonical Python scrypt hash. The
/// KDF input is the full `username:password` credential, so every
/// attempt — including a wrong username — runs exactly one KDF
/// with no early exit, and the digest comparison covers both parts.
struct PasswordVerifier {
    salt: [u8; 16],
    digest: [u8; 32],
}

/// Canonical cost profile: log2(N)=14 (N=16384), r=8, p=1.
/// The only profile accepted; anything else refuses at startup.
const SCRYPT_LOG_N: u8 = 14;
const SCRYPT_R: u32 = 8;
const SCRYPT_P: u32 = 1;
const SCRYPT_SALT_LEN: usize = 16;
const SCRYPT_DIGEST_LEN: usize = 32;

impl PasswordVerifier {
    /// Select a configured hash first, else hash a configured
    /// plaintext in memory with a fresh salt and drop it. Both
    /// empty is unavailable; a malformed or noncanonical hash is
    /// invalid.
    fn from_config(hash: &str, plaintext: &str) -> Result<Self, AuthError> {
        if !hash.trim().is_empty() {
            return parse_python_hash(hash.trim());
        }
        if plaintext.is_empty() {
            return Err(AuthError::Unavailable);
        }
        let mut salt = [0u8; SCRYPT_SALT_LEN];
        SystemRandom::new()
            .fill(&mut salt)
            .map_err(|_| AuthError::Unavailable)?;
        Ok(PasswordVerifier {
            salt,
            digest: scrypt_digest(plaintext.as_bytes(), &salt),
        })
    }

    /// Verify one supplied `username:password` credential. Always
    /// runs exactly one KDF, then a constant-time comparison.
    fn verify(&self, supplied: &str) -> bool {
        let candidate = scrypt_digest(supplied.as_bytes(), &self.salt);
        ct_equal(&candidate, &self.digest)
    }
}

/// Parse canonical Python
/// `scrypt$16384$8$1$<standard-base64 16-byte salt>$<standard-base64
/// 32-byte digest>`. Cost, shape, alphabet, and lengths are all
/// exact; anything else refuses.
fn parse_python_hash(hash: &str) -> Result<PasswordVerifier, AuthError> {
    let parts: Vec<&str> = hash.split('$').collect();
    let ["scrypt", cost_n, cost_r, cost_p, salt_b64, digest_b64] = parts.as_slice() else {
        return Err(AuthError::Invalid);
    };
    if *cost_n != "16384" || *cost_r != "8" || *cost_p != "1" {
        return Err(AuthError::Invalid);
    }
    let salt = BASE64_STANDARD
        .decode(salt_b64)
        .map_err(|_| AuthError::Invalid)?;
    let digest = BASE64_STANDARD
        .decode(digest_b64)
        .map_err(|_| AuthError::Invalid)?;
    if salt.len() != SCRYPT_SALT_LEN || digest.len() != SCRYPT_DIGEST_LEN {
        return Err(AuthError::Invalid);
    }
    let mut salt_fixed = [0u8; SCRYPT_SALT_LEN];
    let mut digest_fixed = [0u8; SCRYPT_DIGEST_LEN];
    salt_fixed.copy_from_slice(&salt);
    digest_fixed.copy_from_slice(&digest);
    Ok(PasswordVerifier {
        salt: salt_fixed,
        digest: digest_fixed,
    })
}

/// Canonical scrypt over password and salt. The parameters and
/// output length are fixed, so construction cannot fail.
fn scrypt_digest(password: &[u8], salt: &[u8]) -> [u8; SCRYPT_DIGEST_LEN] {
    let params =
        scrypt::Params::new(SCRYPT_LOG_N, SCRYPT_R, SCRYPT_P).expect("canonical scrypt params");
    let mut out = [0u8; SCRYPT_DIGEST_LEN];
    scrypt::scrypt(password, salt, &params, &mut out).expect("32-byte scrypt output");
    out
}

/// Constant-time equality through ring HMAC verification: the tag
/// of a fixed context under one side verifies only under the
/// identical other side.
fn ct_equal(first: &[u8], second: &[u8]) -> bool {
    const CONTEXT: &[u8] = b"hermes-dashboard-compare-v1";
    let tag = hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, first), CONTEXT);
    hmac::verify(
        &hmac::Key::new(hmac::HMAC_SHA256, second),
        CONTEXT,
        tag.as_ref(),
    )
    .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python `hashlib.scrypt` vector for `alice:correct-horse`,
    /// salt `0123456789abcdef`, N=16384 r=8 p=1, 32-byte digest.
    const PYTHON_HASH: &str =
        "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=";

    #[test]
    fn basic_password_accepts_python_scrypt() {
        let verifier =
            PasswordVerifier::from_config(PYTHON_HASH, "").expect("canonical hash parses");
        assert!(verifier.verify("alice:correct-horse"));
        assert!(!verifier.verify("alice:wrong-password"));
        assert!(!verifier.verify("mallory:correct-horse"));
        assert!(!verifier.verify(""));

        // Noncanonical cost profiles refuse at startup, high or low.
        for hash in [
            "scrypt$32768$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$8192$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$16$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
        ] {
            assert!(
                matches!(
                    PasswordVerifier::from_config(hash, ""),
                    Err(AuthError::Invalid)
                ),
                "cost {hash}"
            );
        }

        // Malformed digests refuse.
        for hash in [
            "scrypt$16384$8$1",
            "scrypt$abc$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$!!!not-base64!!!$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$MDEyMw==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$Zg==",
            "md5$anything",
            "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=$extra",
        ] {
            assert!(
                matches!(
                    PasswordVerifier::from_config(hash, ""),
                    Err(AuthError::Invalid)
                ),
                "malformed {hash:?}"
            );
        }

        // Plaintext selection salts and hashes in memory.
        let verifier =
            PasswordVerifier::from_config("", "bob:hunter2").expect("plaintext selected");
        assert!(verifier.verify("bob:hunter2"));
        assert!(!verifier.verify("bob:hunter3"));
        assert!(!verifier.verify("alice:hunter2"));

        // Nothing configured is unavailable, not a blank login.
        assert!(matches!(
            PasswordVerifier::from_config("", ""),
            Err(AuthError::Unavailable)
        ));
    }

    #[test]
    fn dashboard_nonce_is_urlsafe() {
        for _ in 0..8 {
            let nonce = nonce().expect("nonce");
            assert_eq!(nonce.len(), 43);
            assert!(
                nonce
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'),
                "urlsafe {nonce}"
            );
        }
        assert_ne!(nonce().expect("a"), nonce().expect("b"));
    }

    #[test]
    fn dashboard_token_digest_is_sha256() {
        assert_eq!(
            token_digest("abc")
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_ne!(token_digest("a"), token_digest("b"));
    }
}
