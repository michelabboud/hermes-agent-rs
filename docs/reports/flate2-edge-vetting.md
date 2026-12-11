# Vetting record: flate2 edge for hermes-skills (rule 1.5)

- Addition (wave 8): `flate2 = "1.1.11"` dependency edge on
  `hermes-skills` (crates/hermes-skills/Cargo.toml) for gzip-wrapping
  curator skill snapshots (`skills.tar.gz`, upstream
  `agent/curator_backup.py` parity: `tarfile.open(..., 'w:gz',
  compresslevel=6)`).
- Lock evidence: flate2 1.1.11 is already pinned in Cargo.lock
  (checksum
  `626d4928326b646e70f65ed36fc7cf9f206bdb68a0019ee7c6b4709da4e084c4`,
  deps `crc32fast`, `miniz_oxide 0.9.1`, `zlib-rs`) before this edge,
  pulled in transitively by `png`, `ureq`, and `zip`. The edge adds
  **no new external crate or version** — Cargo.lock changes are
  limited to the new `hermes-skills` dependency edge (plus its
  existing transitive deps already being locked). This is the same
  already-locked, record-only shape as
  [regex-edge-vetting.md](regex-edge-vetting.md) and
  [serde-json-vetting.md](serde-json-vetting.md).
- Why default features: only `GzEncoder`/`GzDecoder` are used
  (rust_backend / miniz_oxide). No new feature unification risk:
  flate2's default backend is the one the existing transitive
  dependents already lock.
- Alternatives considered: hand-rolled stored-block (uncompressed)
  DEFLATE gzip was rejected — it would interop with Python
  `tarfile r:gz` for reading, but produces uncompressed snapshots
  forever and still needs gzip framing/CRC32 hand code; flate2 is
  already locked, vetted-by-use across three dependents, and gives
  real compression at Python's level 6.
- Behavior: snapshots are written gzip with MTIME=0 (deterministic
  for identical tar bytes; `tar.rs::gzip_bytes`); the reader sniffs
  the gzip magic and accepts both gzip (new + Python-written) and
  legacy plain `.tar`. Corrupt gzip refuses the rollback — never a
  fallback to plain parsing.
