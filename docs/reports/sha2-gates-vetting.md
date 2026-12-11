# sha2 direct-dependency vetting (hermes-goals, goal freeze digests)

Rule 1.5 record for promoting `sha2` to a direct dependency of
`crates/hermes-goals` (gate freeze hashing needs streaming
SHA-256; the one-shot helper in hermes-session-rules would read
whole frozen files into RAM).

## Version pinned

- `sha2 = "0.11.3"` — latest stable on crates.io at vetting time
  (2026-12; trendoday/crates.io listings show 0.11.3 as latest,
  ~1.4B total downloads). No new crate enters the tree: 0.11.3 is
  already locked and shipped by hermes-daemon, hermes-gateway,
  hermes-bots, hermes-platforms, hermes-installer, and
  hermes-desktop-bridge (`=0.11.3`). `Cargo.lock` already carries
  0.11.3 (also 0.10.9 via older transitive users; the goals crate
  uses 0.11.3 to match the majority).

## Security & health

- Publisher: RustCrypto (`github.com/RustCrypto/hashes`), the
  standard pure-Rust cryptography collection; actively maintained
  (0.11.x line current).
- Known advisory GHSA-xpww-g9jx-hp8r (2022, AVX2 backend
  authentication bypass) affects `>=0.9.7, <0.9.8` only and is
  fixed/yanked long before 0.11.3. No advisories known against
  the latest version (Vigia crates.io mirror, 2026-11-28).
- Alternatives weighed: hand-rolling SHA-256 (rejected — crypto
  hand-rolls are a production-grade violation), `md-5` already
  direct elsewhere (rejected — wrong algorithm; upstream freeze
  digests are SHA-256 and Python-written rows must verify),
  OpenSSL bindings (rejected — native dependency surface).

## Decision

Promote to direct dependency of hermes-goals at the already-
shipped pin. No other crate added or major-bumped.
