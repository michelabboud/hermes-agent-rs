# Crate selection: crates-foundation

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: crate-selection workflow slice. Versions were verified against crates.io on 2026-12-10; entries marked UNVERIFIED-429 hit crates.io rate limits and must be re-checked before pinning. Hard constraints applied: never use a database that is not yours; troll for all port mapping and leasing.

FULL SELECTION REPORT — crates-foundation (all versions/licenses verified live via https://crates.io/api/v1/crates/<name> + /versions on 2026-12-10 unless marked UNVERIFIED-429).

Per-need primary picks (name | max_stable | license | maintenance):
- Errors (libs): thiserror@2.0.21 | MIT OR Apache-2.0 | 2026-09-23 ACTIVE. Errors (bins): anyhow@1.0.105 | MIT OR Apache-2.0 | 2026-11-23 ACTIVE. Runner-up eyre@0.6.14 (2026-08-11) rejected for primary due ecosystem size/complexity; snafu@0.9.2 (2026-07-21) rejected for boilerplate.
- Logging: tracing@0.1.44 (MIT, 2025-12-18) + tracing-subscriber@0.3.23 (MIT, 2026-03-13) + tracing-appender@0.2.5 (MIT, 2026-04-17), all ACTIVE.
- Serde core: serde@1.0.230 + serde_json@1.0.157 (both MIT OR Apache-2.0, Dec 2026) ACTIVE.
- YAML for config.yaml: PRIMARY yaml-rust2@0.13.2 (MIT OR Apache-2.0, 2026-11-21) as engine behind in-workspace hermes-yaml serde adapter; RUNNER-UP serde_yml@0.0.13 (2026-05-27, 0.0.x unstable). REJECTED: serde_yaml@0.9.34+deprecated (2024-03-25, deprecated/unmaintained), serde_yaml_ng@0.10.0 (2024-05-26, stale fork). Open gate: YAML1.1 y/n booleans + comment round-trip (Python ruamel preserves comments; no serde emitter does) — needs round-trip editor decision or accept-loss+backup.
- Config layering: PRIMARY hand-rolled ConfigStore merge (no crate); runner-up config@0.15.27 (2026-09-30) rejected on expressiveness; figment@0.10.19 (2024-05-17) rejected stale+mismatch. Per slice 07:42 'only if custom merge insufficient'.
- HERMES_HOME dirs: PRIMARY dirs@7.0.0 (2026-09-05); runner-up directories@6.0.0 (2025-01-12) rejected (older, over-abstracted). Both MIT OR Apache-2.0.
- dotenv: PRIMARY dotenvy@0.15.7 (MIT, 2023-03-22 DORMANT — vendor risk flagged) primitives only under custom ordered parser; dotenv@0.15.0 (2019) rejected.
- Time: PRIMARY jiff@1.1.1 (Unlicense OR MIT, 2026-12-09); runner-up chrono@0.4.45 (2026-06-04); time@0.3.55 (2026-08-01) rejected for tz story.
- IDs: PRIMARY uuid@1.29.3 (2026-11-17); runner-up ulid@3.0.0 (2026-07-16) rejected (no sortability requirement).
- Semver: semver@1.0.28 (2026-04-04) primary, no runner-up.
- Supporting: secrecy@0.10.3/zeroize@1.9.2; fs2@0.4.3 (2018 STALE, license UNVERIFIED-429); tempfile@3.27.0 (license UNVERIFIED-429); rust_decimal@1.43.0 (license UNVERIFIED-429).

HARD CONSTRAINT application:
(1) DB ownership: foundation crates own NO database and must never open Python's ~/.hermes/state.db. The Rust hermes-store crate solely owns <RustProfileHome>/state.db (single-writer BEGIN IMMEDIATE, per slice 06); migration = export/import into that own file; tests/dev use throwaway own DBs under temp profile dirs; concurrent access only via the owning hermes-store process/crate, never independent writers. Any shared-DB design would be a violation — none proposed.
(2) Troll/ports: foundation slice touches NO servers/ports (no hardcoded ports). Future permanent servers must reserve via `troll app reserve hermes-agent-rs --components gateway,dashboard,serve` consumed as PORT_GATEWAY/PORT_DASHBOARD/PORT_SERVE; temporary stacks via `troll with --group ...`; tests bind port 0, register nothing. Guide read via `troll --llm-guide`.

Residual risks: yaml-rust2 adapter work + comment preservation; dotenvy dormancy (2023); fs2 dormancy (2018); jiff ecosystem youth; five supporting-crate licenses unverified due to crates.io HTTP 429 (versions verified).

## Structured evidence

- thiserror@2.0.21 - per-crate typed library errors (MIT OR Apache-2.0, upd 2026-09-23) | derive-based enums match Python typed taxonomy (RetiredError/CompressionClosed); zero runtime cost | snafu@0.9.2 rejected: more boilerplate for same result | risk: 2.x API stable, low
- anyhow@1.0.105 - binary/CLI boundary errors (MIT OR Apache-2.0, upd 2026-11-23) | anyhow::Result + context at main/clap boundary only, never in library crates | eyre@0.6.14 rejected as primary: active (2026-08-11) but smaller ecosystem, handler config complexity; keep as plain-error alternative | risk: context chains can leak internals if misused at boundaries — redact before egress
- tracing@0.1.44 - structured logging/spans facade (MIT, upd 2025-12-18) | tokio-native, field capture at emit preserves session/home context Python stamps via record factory | log-facade-only rejected: no structured fields/spans for OTLP W2/W4/W5 | risk: subscriber thread loses context unless fields captured at emit site
- tracing-subscriber@0.3.23 - EnvFilter + fmt/rolling layers (MIT, upd 2026-03-13) | EnvFilter mirrors Python level/component filters (COMPONENT_PREFIXES); nonblocking writer matches QueueListener | tracing-appender-only rejected as sole subscriber: appender without EnvFilter/rolling policy cannot express per-component levels | risk: Windows cross-process rollover lock absent — needs fs2/file-lock or loud no-rollover fallback
- tracing-appender@0.2.5 - rolling file writer (MIT, upd 2026-04-17) | rolling appender replaces RotatingFileHandler 5MBx3/2MBx2 policies | hand-rolled writer rejected: inode-reopen/root-rollover cases already solved upstream | risk: see subscriber note on lockd rollover
- serde@1.0.230 - serialization core (MIT OR Apache-2.0, upd 2026-12-08) | foundation for config/store/wire records | no credible runner-up; serde is the ecosystem standard | risk: very low
- serde_json@1.0.157 - JSON for model_config/tool_calls/wire (MIT OR Apache-2.0, upd 2026-12-07) | preserves Python json semantics incl. allow_nan mirror needs | no credible runner-up | risk: float formatting parity vs Python must be fixture-tested
- yaml-rust2@0.13.2 - YAML parse/emit engine behind thin hermes-yaml serde adapter (MIT OR Apache-2.0, upd 2026-11-21) | freshest maintenance signal; permissive license | serde_yaml@0.9.34+deprecated rejected: deprecated, untouched since 2024-03-25; serde_yaml_ng@0.10.0 rejected: stale since 2024-05-26; runner-up serde_yml@0.0.13 (upd 2026-05-27, true serde API) lost: 0.0.x API instability | risk: HIGH — YAML 1.2 vs Python ruamel 1.1 booleans (y/n), no comment preservation (ruamel RoundTripEmitter does); adapter + round-trip editor or accept loss with backup is an open design gate
- dirs@7.0.0 - platform default home fallback only (MIT OR Apache-2.0, upd 2026-09-05) | HermeHome resolution is explicit override>HERMES_HOME>platform default; dirs supplies only the last rung | directories@6.0.0 rejected: older (2025-01-12), richer ProjectDirs abstraction conflicts with explicit HomeResolver | risk: low
- dotenvy@0.15.7 - .env parsing primitives under custom ordered parser (MIT, upd 2023-03-22) | fork of dotenv with maintained-ish lineage; Python semantics differ so custom resolver wraps it anyway | dotenv@0.15.0 rejected: untouched since 2019-10-21 | risk: dormant since 2023 — plan vendor/fork if it blocks; do not depend on its env-mutating loader (process-global)
- jiff@1.1.1 - tz-aware time, DST, civil dates (Unlicense OR MIT, upd 2026-12-09) | IANA tzdb + DST correctness for hermes_time zoneinfo parity and cron due tables | chrono@0.4.45 runner-up (upd 2026-06-04): larger interop ecosystem but weaker DST history; time@0.3.55 rejected: tokio-friendly but thin tz database story | risk: youngest ecosystem of the three; interop shims may be needed
- uuid@1.29.3 - session/request/message IDs (Apache-2.0 OR MIT, upd 2026-11-17) | Python mints uuid4 for session/request/prompt ids throughout | ulid@3.0.0 runner-up (MIT, upd 2026-07-16): sortable, but Python ids are random v4 and DB order uses AUTOINCREMENT — sortability not required | risk: low; revisit ULID only if message_uid ordering requirement emerges
- semver@1.0.28 - config/update version parsing (MIT OR Apache-2.0, upd 2026-04-04) | config _config_version ladder + update checks need strict SemVer | no credible runner-up fetched | risk: low
- config@0.15.27 - RUNNER-UP ONLY, not primary (MIT OR Apache-2.0, upd 2026-09-30) | active, but Hermes merge (deep-merge defaults, managed overlay last, ${} expansion, sig cache, strip-defaults) is bespoke | figment@0.10.19 rejected: stale since 2024-05-17 and same expressiveness mismatch | risk: adopting either would fight the ConfigStore design — primary is hand-rolled merge pipeline
- secrecy@0.10.3 + zeroize@1.9.2 - secret wrapping/zeroization (Apache-2.0 OR MIT; upd 2024-10-09 / 2026-11-17) | secret values must never reach config/logs; zeroize on drop | no runner-up selected | risk: misuse (Debug/logging) negates benefit — lint in CI
- fs2@0.4.3 - file locking support (version verified upd 2018-01-06; LICENSE UNVERIFIED — crates.io HTTP 429 on retry) | OFD/file-lock seam for store holder + .env.lock 15s parity | no runner-up verified | risk: HIGH maintenance — untouched since 2018; pin, vendor-plan, or evaluate fs4-equivalent before production
- tempfile@3.27.0 - atomic persist for config writes (version verified upd 2026-03-11; LICENSE UNVERIFIED — HTTP 429) | persist() rename matches Python atomic 0600 writes | no runner-up verified | risk: low; verify license when rate limit clears
- rust_decimal@1.43.0 - Decimal pricing/money (version verified upd 2026-09-02; LICENSE UNVERIFIED — HTTP 429) | Python Decimal per-million pricing + micros discipline must never become f64 | no runner-up verified | risk: serde interop fixtures needed
- docs/02-building-blocks-and-rust-map.md:29 - Rust map already prescribes serde_yaml_ng+secrecy+tempfile+fs2, tracing, jiff DST, explicit HomeResolver/ConfigStore — foundation picks conform except YAML engine (see risk)
- docs/slices/07-config-env-secrets-setup.md:40-43 - custom merge pipeline, dotenvy primitives only, config/figment only if custom insufficient; YAML1.1/comment risks stated
- docs/slices/16-observability-logging-docs.md:53-54 - tracing+subscriber nonblocking appender, Windows rollover and emit-time context risks
- docs/slices/06-sessions-state-persistence.md:76 - single-writer store, rusqlite spawn_blocking seams (foundation crates are pure; DB ownership via hermes-store only)
- /home/michel/projects/hermes-agent/hermes_constants.py:210 - get_hermes_home: override > HERMES_HOME > platform default (dirs supplies last rung only)
- /home/michel/projects/hermes-agent/hermes_yaml.py:11 - ruamel RoundTripEmitter comment preservation requirement YAML engine must confront
- /home/michel/projects/hermes-agent/hermes_time.py:1 - tz-aware now() via zoneinfo/IANA + HERMES_TIMEZONE/config timezone (jiff requirement)
- /home/michel/projects/hermes-agent/hermes_logging.py:381 - setup_logging/component filters/rotation policies (tracing-subscriber requirement)
- /home/michel/projects/hermes-agent/persistence_assembly.py:207 - store file is <profile>/state.db (Rust port must own its own profile state.db, never Python's live DB)


## Slice unresolved items

- LICENSE UNVERIFIED (crates.io HTTP 429 on all routes incl. web_fetch) for fs2@0.4.3, tempfile@3.27.0, color-eyre@0.6.5, snafu@0.9.2, rust_decimal@1.43.0 — versions/max_stable verified earlier, licenses must be re-checked when rate limit clears; none is a per-need primary except supporting roles
- YAML comment-preserving round-trip for config.yaml unresolved: Python ruamel RoundTripEmitter preserves comments/quotes; chosen yaml-rust2 engine + serde adapter will lose them unless a round-trip editor is built or accept-loss-with-backup is accepted (design gate, slice 07:43)
- dotenvy@0.15.7 dormant since 2023-03-22 and fs2@0.4.3 untouched since 2018-01-06 — vendor/fork/replace decisions needed before production reliance
- log/env_logger runner-up for logging not fetched (429) — comparison rests on tracing-subscriber vs appender-only within verified stack
- Config-store 'neither figment nor config-rs' primary is a no-crate custom pipeline per slice 07:42; if custom merge proves insufficient, config@0.15.27 is the fallback — needs prototype validation

