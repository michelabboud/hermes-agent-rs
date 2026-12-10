//! Injected seams for the install flow: the HTTP transport and
//! the bundle signature verifier, plus sha256 helpers.
//!
//! This crate ships no HTTP client and (in default features) no
//! verifier implementation — callers inject both. Tests inject
//! fakes. The real Ed25519 verifier sits behind the
//! `ed25519-verify` Cargo feature (`ed25519-dalek` 3.0.0,
//! strict verification).

use crate::error::{InstallerError, InstallerResult};
use sha2::{Digest, Sha256};
use std::io::{self, Read};

/// Fetch bundle bytes for `url`. Implementations must return the
/// complete body; partial-body handling is the caller's sha256
/// check failing. Production adapters wrap reqwest/curl/etc. —
/// this crate stays transport-agnostic and offline-testable.
pub trait HttpTransport {
    /// GET `url` and return the response body bytes.
    fn get(&self, url: &str) -> InstallerResult<Vec<u8>>;
}

/// Verify `signature` over `message` (the exact bundle bytes).
/// Used by the installer when a plan carries a signature.
pub trait SignatureVerifier: Send + Sync {
    /// Ok(()) iff `signature` is valid for `message`.
    fn verify(&self, message: &[u8], signature: &[u8]) -> InstallerResult<()>;
}

/// Lowercase hex sha256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

/// Streaming sha256 of everything readable from `reader`.
pub fn sha256_hex_reader<R: Read>(reader: &mut R) -> InstallerResult<String> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(InstallerError::Io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Read a file's sha256 via the streaming helper (io errors map to
/// [`InstallerError::Io`]).
pub fn sha256_hex_io<R: Read>(reader: &mut R) -> io::Result<String> {
    sha256_hex_reader(reader).map_err(|e| match e {
        InstallerError::Io(inner) => inner,
        other => io::Error::other(other.to_string()),
    })
}

/// Real Ed25519 verifier (feature `ed25519-verify`): strict
/// verification via `ed25519-dalek` 3.0.0 (`verify_strict`, which
/// rejects small-order/malleable signatures).
#[cfg(feature = "ed25519-verify")]
#[derive(Debug, Clone)]
pub struct Ed25519Verifier {
    key: ed25519_dalek::VerifyingKey,
}

#[cfg(feature = "ed25519-verify")]
impl Ed25519Verifier {
    /// Construct from a raw 32-byte public key. Rejects keys that
    /// do not decompress to a valid curve point.
    pub fn new(public_key: [u8; 32]) -> InstallerResult<Self> {
        let key = ed25519_dalek::VerifyingKey::from_bytes(&public_key)
            .map_err(|e| InstallerError::SignatureInvalid(format!("bad public key: {e}")))?;
        Ok(Self { key })
    }
}

#[cfg(feature = "ed25519-verify")]
impl SignatureVerifier for Ed25519Verifier {
    fn verify(&self, message: &[u8], signature: &[u8]) -> InstallerResult<()> {
        let sig = ed25519_dalek::Signature::from_slice(signature)
            .map_err(|e| InstallerError::SignatureInvalid(format!("malformed signature: {e}")))?;
        self.key
            .verify_strict(message, &sig)
            .map_err(|e| InstallerError::SignatureInvalid(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut slice: &[u8] = b"abc";
        assert_eq!(
            sha256_hex_reader(&mut slice).expect("reader"),
            sha256_hex(b"abc")
        );
    }

    #[cfg(feature = "ed25519-verify")]
    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    /// RFC 8032 test vector 1: empty message.
    #[cfg(feature = "ed25519-verify")]
    #[test]
    fn ed25519_rfc8032_vector() {
        let pk: [u8; 32] =
            hex_bytes("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .try_into()
                .expect("32 bytes");
        let sig = hex_bytes(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        );
        let verifier = Ed25519Verifier::new(pk).expect("valid key");
        verifier.verify(b"", &sig).expect("valid signature");
        assert!(verifier.verify(b"tampered", &sig).is_err());
        let mut bad_sig = sig.clone();
        bad_sig[0] ^= 0xff;
        assert!(verifier.verify(b"", &bad_sig).is_err());
        assert!(verifier.verify(b"", &[0u8; 10]).is_err());
    }
}
