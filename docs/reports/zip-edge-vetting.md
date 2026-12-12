# Vetting record: zip edge for whole-home backup (rule 1.5)

- Addition: `zip = { version = "9.9.0", default-features = false, features = ["deflate"] }`
  dependency edge on `hermes-cli` (crates/hermes-cli/Cargo.toml)
  for the whole-home backup writer (`hermes backup`, streaming
  deflated `ZipWriter` over an owner-only partial file) and for
  deflated-member import in the TUI/CLI backup importer
  (`ZipArchive` reads). Streaming write with zip64 large-file
  support replaces any artificial 4 GiB refusal; members stream
  file-by-file (`io::copy`), never whole-home in memory.
- Why a dependency at all: the TUI's hand-rolled stored-format
  zip (method 0, no zip64) cannot write Python-parity deflated
  archives or read the deflated archives upstream Python
  produces on import. The `zip` crate is the workspace-standard
  reader already used for bundle extraction in `hermes-daemon`
  and `hermes-installer` shapes.
- Lock evidence: zip 9.9.0 (checksum
  `07db37dec4a7c468df4723fba4cadb4822d1d0f10dbea367100b6a6881b2a9c9`)
  is already pinned in Cargo.lock before this edge, as a direct
  dependency of `hermes-daemon` at the same version and
  features (`crates/hermes-daemon/Cargo.toml`:
  `zip = { version = "9.9.0", default-features = false, features = ["deflate"] }`).
  The edge adds **no new external crate or version** — this is
  the same already-locked, record-only shape as
  [libc-edge-vetting.md](libc-edge-vetting.md) and
  [flate2-edge-vetting.md](flate2-edge-vetting.md).
- Features: `default-features = false` with only `deflate`
  enabled. The AES, bzip2, lzma, zstd, and deflate64 backends
  stay off this edge's feature set, so backup archives are
  written/read as stored-or-deflated only; the importer refuses
  any other compression method by name instead of silently
  mis-reading it.
- Transitive delta: none new. The deflate backend (`flate2`
  1.1.11 / `miniz_oxide`) is already locked workspace-wide via
  the existing `hermes-daemon` zip edge and other consumers;
  Cargo.lock gains only the new dependency edge on
  `hermes-cli`, no new packages.
