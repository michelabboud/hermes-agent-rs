# Dependency vetting — wake listener + live prices (wave 9, misc-final)

Date: 2026-12-10. Scope: crates that became direct/transitively
load-bearing for `hermes-cli` through the `/wake` feature and the
models.dev price refresh. No new crate *versions* were introduced:
every version below was already present in the workspace
`Cargo.lock` before this change; the change adds first-party path
dependencies (`hermes-voice`, `hermes-media` — exempt per rule 1.5)
and direct edges to already-locked crates. This record closes the
rule 1.5 gap the research flagged (no prior `docs/reports/` entry
for these crates).

## reqwest 0.13.5 (direct dep of hermes-cli, for models.dev refresh)

- Pinned: `0.13.5`, `default-features = false`, features `rustls`,
  `json` — identical spec to the existing `hermes-llm` edge, so the
  lockfile gains no new packages.
- Latest stable: web check 2026-12-10 confirms 0.13.5 is the latest
  stable on crates.io (published 2026-09-08).
- Health: the standard Rust HTTP client (seanmonstar/reqwest),
  rustls transport (no OpenSSL), actively maintained, already the
  HTTP stack for `hermes-llm` and `hermes-media` in this workspace.
- Alternatives: hand-rolled HTTPS is not possible on std alone;
  `ureq` was rejected to avoid a second HTTP stack/TLS config.
- Use is bounded: one GET to a fixed URL at TUI boot, 15 s timeout,
  TTL/backoff-gated, body sanity-checked before the cache is
  replaced. Never on the turn path.

## cpal 0.18.2 (via hermes-voice `audio-capture`, `/wake` feature)

- Already locked workspace-wide as `hermes-voice`'s optional dep;
  this change adds no new version. RustAudio's cross-platform audio
  I/O library (the standard choice; no maintained alternative with
  matching platform coverage was found).
- Off by default behind `hermes-cli`'s `wake` feature; needs system
  ALSA/CoreAudio/WASAPI. On hosts without ALSA dev files the feature
  does not build (verified 2026-12-10 on this machine) and `/wake`
  remains an honest notice in feature-off builds.

## sherpa-onnx 2.0.4 (via hermes-voice `wake-sherpa`, `/wake` feature)

- Already locked; web check shows 2.0.3 published 2026-11-22
  (k2-fsa official bindings, Apache-2.0, actively maintained), so
  the locked 2.0.4 is current-line. The third-party `sherpa-rs`
  bindings were archived upstream in favour of this official crate.
- Only real wake engine available to the port (upstream parity);
  `FakeWakeWord` stays test-only and never gates a real wake.
- Model files are operator-placed under
  `<profile>/cache/wakewords/`; auto-download is an explicit TODO,
  not a silent fetch.

## whisper-rs 0.16.0 (via hermes-media `local-stt`, `/wake` feature)

- Already pinned by `hermes-media`; web check confirms 0.16.0
  (2026-03-12) is the current release line, widely adopted.
- Local speech-to-text for captured utterances; missing GGML model
  surfaces as an honest per-utterance notice, never a fabricated
  transcript.

## models.dev (data source, not a dependency)

- `https://models.dev/api.json` fetched at most once per 4 h TTL
  (300 s failure backoff), ETag-conditional, disk-cached in the
  profile root. Cost fields verified per-1M against the live
  catalog 2026-12-10. Vendored official-docs snapshot remains the
  first source; live prices only fill unknown models for
  direct providers.
