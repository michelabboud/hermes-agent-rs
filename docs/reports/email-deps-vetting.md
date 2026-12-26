# Email & WebSocket direct-dependency vetting (`hermes-platforms`, Plan 03)

Rule 1.5 record for promoting/adding direct dependencies in
`crates/hermes-platforms/Cargo.toml` for Plan 03 WebSocket/IRC TLS
(`P03-09a`) and Email IMAP/MIME (`P03-07a`, `P03-07b`).

## Versions pinned

### Existing lockfile promotions (`P03-09a`, `P03-07a`)
- `tokio-tungstenite = { version = "0.30.0", features = ["rustls-tls-webpki-roots"] }` — already in `Cargo.lock` and cached offline.
- `futures-util = "0.3.34"` — already in `Cargo.lock` and cached offline.
- `tokio-rustls = "0.26.6"` — already in `Cargo.lock` and cached offline.
- `webpki-roots = "1.0.12"` — already in `Cargo.lock` and cached offline.
- `irc = { version = "1.1.0", default-features = false, features = ["tls-rust"] }` — existing direct dependency; adds `rustls-pemfile 2.2.0` (already cached offline) instead of native TLS.

### New crates (`P03-07a`, `P03-07b`)
- `async-imap = { version = "0.12.0", default-features = false, features = ["runtime-tokio"] }` — latest `0.12.x` release line on crates.io (Rust 2024 edition / MSRV 1.88+).
- `mailparse = "0.18.0"` — latest stable release on crates.io as of 2026-12 (fallback to `0.16.1` only if breaking API changes block compilation).

## Security & health (checked 2026-12-26 via web search)

- **`async-imap`**: No active RUSTSEC security advisories recorded in the RustSec Advisory Database. Actively maintained async IMAP client supporting `runtime-tokio` and `rustls`.
- **`mailparse`**: No active RUSTSEC security advisories recorded in the RustSec Advisory Database. Standard pure-Rust RFC 5322 / MIME / RFC 2047 parser.
- **`tokio-tungstenite` / `tokio-rustls` / `webpki-roots` / `futures-util`**: Already vetted and locked in the workspace dependency tree.

## Alternatives weighed

- Hand-rolling an IMAP parser/client was explicitly rejected (Plan 03 forbids substituting a partial handwritten IMAP parser; protocol quoting/literals are a security boundary).
- Hand-rolling MIME / RFC 2047 / RFC 5322 address parsing was rejected for the same reason (`mailparse` handles folded headers, charsets, nested multipart boundaries, and address groups cleanly).
- Enabling `irc` `tls-native` was rejected in favor of `tls-rust` so TLS root verification uses the workspace rustls stack with hostname validation.
