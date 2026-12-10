# Crate selection: crates-providers

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: crate-selection workflow slice. Versions were verified against crates.io on 2026-12-10; entries marked UNVERIFIED-429 hit crates.io rate limits and must be re-checked before pinning. Hard constraints applied: never use a database that is not yours; troll for all port mapping and leasing.

SELECTION REPORT crates-providers (all versions/licenses/dates verified live via crates.io API 2026-12-10; license from /versions endpoint, max_stable from /crates; crates.io rate-limited later description fetches, does not affect captured version/license/date facts).

Verified facts table (name | max_stable_version | license | maintenance):
- reqwest | 0.13.5 | MIT OR Apache-2.0 | 2026-09-08, active (>1B downloads); Cargo.toml confirms features rustls (default via default-tls, aws-lc-rs), stream, socks
- ureq | 3.6.0 | MIT OR Apache-2.0 | 2026-12-05, active
- hyper | 1.13.1 | MIT | 2026-12-07 (low-level alternative, not pursued)
- eventsource-stream | 0.2.3 | MIT OR Apache-2.0 | 2022-02-17 UNMAINTAINED flag
- reqwest-eventsource | 0.6.0 | MIT OR Apache-2.0 | 2024-03-29 stale
- sse-stream | 0.3.0 | MIT OR Apache-2.0 | 2026-09-18 recent
- futures | 0.3.34 | MIT OR Apache-2.0 | 2026-11-02 active
- async-openai | 0.43.0 | MIT | 2026-11-01 active, rust 1.75
- openai | 1.1.1 | MIT | 2025-06-02
- anthropic | 0.0.9 | MIT | 2026-12-03 recent but 0.0.x PRE-1.0 flag
- aws-sdk-bedrockruntime | 1.160.0 | Apache-2.0 | 2026-12-09 active, rust_version 1.94.1
- aws-config | 1.14.0 | Apache-2.0 (AWS SDK family; version/date verified, license line not separately fetched before rate-limit) | 2026-12-08 active
- oauth2 | 5.0.0 | MIT OR Apache-2.0 | 2025-01-21 (slow cadence watch)
- openidconnect | 4.1.0 | MIT | 2026-10-31 active
- secrecy | 0.10.3 | Apache-2.0 OR MIT | 2024-10-09 slow but stable tiny API
- zeroize | 1.9.2 | Apache-2.0 OR MIT | 2026-11-17 active
- backoff | 0.4.0 | MIT/Apache-2.0 | 2021-12-14 UNMAINTAINED flag
- tower | 0.5.3 | MIT | 2026-01-12 active
- tokio-retry | 0.3.2 | MIT | 2026-06-09
- tiktoken-rs | 0.12.1 | MIT | 2026-09-24 active, rust 1.85
- tiktoken (unrelated crate) 5.9.1 seen in listing, UNINSPECTED, do not use

Per-need primaries (see evidence for runner-up rejection reasons): HTTP=reqwest; SSE=hand-rolled on futures/bytes; OpenAI-compat=hand-rolled reqwest; Anthropic=hand-rolled reqwest; Bedrock=aws-sdk-bedrockruntime; OAuth=oauth2; secrets=secrecy+zeroize; retry=hand-rolled ladder; tokens=hand-rolled rough primary, tiktoken-rs optional feature-gated.

HARD CONSTRAINT (1) DB ownership for this slice: hermes-llm owns NO database and opens no SQLite file. Credential-pool persistence lives only in hermes-secrets own auth store file inside the profile home (0600, fs2 lock, save-before-release on single-use refresh); disk caches (router catalog JSON, model-metadata cache) are own JSON files in profile home via hermes-home/hermes-config with atomic writes; in-process caches are memory-only. NEVER open/share/write Python live DB (~/.hermes/state.db) or any other component DB; migration = import into own store; tests use throwaway own files in temp profile dirs; concurrent access via single owning persistence path only. No shared-DB design in this slice, no violation.

HARD CONSTRAINT (2) troll/ports for this slice: hermes-llm reserves NO permanent port and owns NO troll app (no hermes app observed in troll app list head; reservation belongs to owning CLI/gateway slice if ever needed). Only listener is OAuth loopback redirect: bind port 0, register nothing (tests and default flow). If a dev/interactive stack must know the loopback port before start, use lease pattern troll with --group <stack> -- <cmd> (PORT/TROLL_PORT env) or troll lease kept with leased_at for renew/release; permanent claim only via owning app (troll app reserve <app> --components oauth-loopback, consumed as PORT_OAUTH_LOOPBACK) decided in that owning slice, never hardcoded port, never hand-written registry, edit-with-tag not release-and-reclaim.

Feature pins to set at implementation: reqwest features=[rustls, stream, socks, json] (socks only if proxy parity tests require; default-tls already rustls); secrecy features=[zeroize]; aws-sdk-bedrockruntime default features + aws-config; oauth2 default.

Risks carried: reqwest/anthropic/aws-sdk pre-1.0-or-fast churn; aws-sdk rust 1.94.1 toolchain floor; hand-rolled wires need per-provider golden snapshots (docs slices 04/27); pinned-socket shutdown absent in reqwest pools.

## Structured evidence

- reqwest@0.13.5 - PRIMARY single HTTP/SSE base (features rustls+stream+socks, confirmed in upstream Cargo.toml) | why: tokio-native async streaming/pool/proxy, rustls default, 2026-09-08 release, >1B downloads | runner-up ureq@3.6.0 rejected: sync-first client, no natural tokio SSE stream fit for turn loop; hyper-direct rejected: hand-rolling pool/proxy/TLS is waste | risk: pre-1.0 breaking churn; no pinned-socket shutdown primitive (needs per-request Client/abort handles)
- futures@0.3.34 (with bytes) - PRIMARY hand-rolled SSE parser substrate over reqwest bytes_stream | why: Hermes needs substantive-vs-keepalive ticks, [DONE], in-band errors, partial-stub semantics a generic parser cannot express; owning ~100-line parser avoids stale dep | runner-up eventsource-stream@0.2.3 rejected: unmaintained, last release 2022-02-17; sse-stream@0.3.0 (2026-09-18) viable but adds abstraction needing same wrapping | risk: parser edge cases (split frames, CRLF) must be golden-tested
- hand-rolled reqwest OpenAI-compat wire transport (serde_json Value bodies) on reqwest@0.13.5 - PRIMARY for chat_completions + codex_responses | why: max_retries=0 with Hermes-owned ladder, verbatim extra_body/top_level passthrough, per-provider wire quirks, store=False/encrypted replay byte fidelity | runner-up async-openai@0.43.0 rejected as primary: typed structs fight unknown-field passthrough and SDK transforms/retries diverge (subset use only if golden tests pass); openai@1.1.1 rejected: older 2025-06, smaller | risk: maintenance burden, mitigated by golden wire snapshots per provider
- hand-rolled reqwest Anthropic Messages client on reqwest@0.13.5 - PRIMARY for anthropic_messages | why: token-shape auth (Bearer vs x-api-key), betas, cache_control placement, header merge, max_retries=0 all Hermes-controlled | runner-up anthropic@0.0.9 rejected: 0.0.x pre-1.0 immature API, no parity guarantee for beta/cache_control semantics | risk: hand-roll burden; signature/replay fidelity must be snapshot-tested
- aws-sdk-bedrockruntime@1.160.0 (+ aws-config@1.14.0) - PRIMARY Bedrock Converse/ConverseStream | why: official credential chain (env/profile/SSO/IMDS), SigV4, region resolution, streaming event types solved; released 2026-12-09 | runner-up hand-rolled SigV4+boto parity rejected: reimplements chain/streaming for no gain (hand-roll retained only for Mantle Responses and Anthropic-Bedrock bearer variants) | risk: rust_version 1.94.1 floor is aggressive, sets workspace toolchain minimum
- oauth2@5.0.0 - PRIMARY PKCE/device authorization flows (+ tokio loopback listener, port 0) | why: purpose-built AuthUrl/TokenResponse/device-code surface matching Hermes OAuth arms | runner-up openidconnect@4.1.0 rejected: OIDC discovery/ID-token layer Hermes flows do not need, heavier surface | risk: last release 2025-01-21, watch maintenance; external-process arm stays hand-rolled
- secrecy@0.10.3 with zeroize feature (zeroize@1.9.2) - PRIMARY credential secrecy types (SecretString/SecretBox, redacted Debug) | why: redacted formatting + wipe on drop at every pool/config callsite | runner-up zeroize-only rejected: no redacted-Debug protection, hand-wrapping everywhere | risk: secrecy releases slow (2024-10-09) but API tiny/stable; zeroize@1.9.2 (2026-11-17) actively maintained underneath
- hand-rolled ladder policy (TurnRetryState state machine + tokio sleep/jitter) - PRIMARY retry/backoff | why: Hermes retries strip params, rotate pool entries, or switch route per rung with remembered repairs; SDK layer must stay max_retries=0 | runner-up tower@0.5.3 RetryLayer rejected: whole-request service retry cannot express strip-then-resend-on-other-route rungs; backoff@0.4.0 rejected: unmaintained since 2021-12-14 and same wrong abstraction; tokio-retry@0.3.2 same | risk: ladder must be ported as explicit enum state machine with contract tests, highest regression surface
- tiktoken-rs@0.12.1 - RUNNER-UP/optional exact-BPE behind estimator trait; PRIMARY preflight estimator is hand-rolled rough counter (ASCII bytes/4 ceil, CJK 1/codepoint, memoized) | why rough wins primary: Python compaction/overflow triggers are tuned to deliberate rough estimates, exact BPE would silently shift thresholds | runner-up tiktoken-rs rejected as primary for that reason; crate tiktoken@5.9.1 not used (uninspected, suspicious provenance) | risk: estimator parity (+/-30% local misrouting) needs fixture tests; enable tiktoken-rs only feature-gated where exact local count is required
- docs/02-building-blocks-and-rust-map.md:13 - Providers requirement: 4 wires (chat/anthropic/codex/bedrock), pool heal/select/refresh/save-before-release, PKCE hooks
- docs/02-building-blocks-and-rust-map.md:29 - Rust map already directs: hermes-llm uses reqwest SSE, Bedrock aws-sdk, oauth2 loopback, handroll OpenAI/Anthropic (async-openai subset only)
- docs/slices/04-providers-models-streaming.md:27 - Anthropic token-shape auth, betas, Bedrock SigV4/region chain, max_retries=0 requirements
- docs/slices/04-providers-models-streaming.md:31 - Token counting split: rough preflight estimate vs authoritative CanonicalUsage
- docs/slices/04-providers-models-streaming.md:45 - Migration direction: reqwest+eventsource-or-futures, optional tiktoken-rs only if exact BPE ever required
- docs/slices/04-providers-models-streaming.md:46 - No first-party Rust SDK parity for OpenAI/Anthropic; hand-rolled reqwest clients from transport specs
- docs/slices/27-deep-providers-aux.md:45 - async-openai has no equivalent for max_retries=0/custom keepalive/SDK bypass/peeking; manual Anthropic client; aws-sdk-bedrockruntime+aws-config for Converse
- docs/slices/27-deep-providers-aux.md:26 - Recovery ladder rungs (parameter strips, Nous heal, credential refresh/rotation, provider fallback) that generic retry crates cannot express
- docs/slices/26-deep-agent-recovery.md:35 - Transport contract: conversion/normalization only; retries/caching/interrupts stay in agent core


## Slice unresolved items

- aws-config@1.14.0 license not separately fetched from versions endpoint before crates.io rate-limit (version/date verified; Apache-2.0 assumed from AWS SDK family, confirm at lock time)
- sse-stream@0.3.0 and async-openai@0.43.0 API fit verified by metadata only (version/license/date), not by body/docs inspection; hand-rolled primaries do not depend on them
- anthropic@0.0.9 crate API/coverage not inspected beyond crates.io metadata; rejection rests on 0.0.x maturity plus docs-slice parity analysis
- Jitter RNG crate for hand-rolled backoff not version-verified in this slice; pick and verify at implementation lock time
- oauth2@5.0.0 maintenance cadence slow (Jan 2025); recheck before implementation phase
- Rust toolchain floor conflict to resolve in workspace planning: aws-sdk-bedrockruntime@1.160.0 declares rust_version 1.94.1 vs reqwest/tiktoken-rs 1.85

