# Crate selection: crates-gateway-heavy-adapters

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: crate-selection workflow slice. Versions were verified against crates.io on 2026-12-10; entries marked UNVERIFIED-429 hit crates.io rate limits and must be re-checked before pinning. Hard constraints applied: never use a database that is not yours; troll for all port mapping and leasing.

FULL SELECTION REPORT — crates-gateway-heavy-adapters (crates.io API verified 2026-12-10 snapshot; max_stable_version/updated/license observed, never invented).

TABLE-READY ROWS (need | primary@version | license | maintenance | runner-up@version | verdict):
1. Discord | twilight@0.18.0 (twilight-gateway/http/model aligned) | ISC | updated 2026-11-01, recent 322k/1.7M subcrate downloads | serenity@0.12.5 ISC updated 2025-12-20 | twilight PRIMARY. Modular crates map to layered mixin port (docs/slices/33-deep-discord-adapter.md:64); twilight-http directly serves standalone send with paced 429 retry; gateway resume/shard control supports multiplex dedup. Serenity lost: monolith + shared cache fights per-profile scoped env + claim-before-await; older cadence. Both pre-1.0.
2. Slack | slack-morphism@2.34.0 | Apache-2.0 | updated 2026-11-16, 1.85M recent downloads | hand-roll reqwest@0.13.5 (MIT OR Apache-2.0, 2026-09-08) + tokio-tungstenite@0.30.0 (MIT, 2026-07-11); slack@0.25.0 updated 2020-08-29 UNMAINTAINED | slack-morphism PRIMARY. Hermes is Socket-Mode-only (docs/slices/34-deep-slack-adapter.md:81); typed Web API + Socket Mode client beats reimplementing envelope acks/Block Kit/upload. Cancel-before-close + 15s watchdog (34:86) and per-workspace supervision remain our code around it.
3. Telegram | reqwest@0.13.5 hand-rolled Bot API client behind adapter trait | MIT OR Apache-2.0 | updated 2026-09-08 | teloxide@0.17.0 MIT updated 2025-07-11 | reqwest HAND-ROLL PRIMARY, teloxide runner-up. PTB-equivalent semantics dominate: PerChat FIFO, generation-fenced polling progress, admission claims/receipts 24h/4096 (35:21), dual pools, per-chat 1s flood budget + persisted windows, rich-messages opt-in with no legacy fallback (35:55). Teloxide dispatcher conflicts and is stale. Cost: we own Bot API serde types/multipart/offset handling — gate with PTB conformance suites.
4. Matrix | matrix-sdk@0.20.0 + vodozemac@0.12.0 (+ matrix-sdk-crypto@0.20.0) | Apache-2.0 | updated 2026-11-25 / 2026-12-02 | ruma@0.18.0 MIT updated 2026-11-16 | matrix-sdk+vodozemac PRIMARY (ruma is its type layer, not an alternative client). HIGHEST RISK in slice: Python mautrix OlmMachine/PgCryptoStore + pickle migration + PersistentSyncStore checkpoint (28:21) are format-incompatible with vodozemac store; cross-signing bootstrap file 0600, HTML allowlist sanitizer + TeX parity, <=2-member DM rule (28:21 correction) must be re-proved. Pre-1.0 churn throughout.
5. IRC | irc@1.1.0 | MPL-2.0 | updated 2025-03-24, stable 1.x | irc-proto@1.1.0 MPL-2.0 same date | irc PRIMARY. CAP LS 302 echo-message/SASL PLAIN, 001-welcome join, reconnect growth (28:29) included in client crate. Proto-only lost: lifecycle reimplementation. Our wrapper owns charset fallback chain + mention gate + 0.05s pacing.
6. Nostr/Buzz | nostr-sdk@0.45.7 | MIT | updated 2026-11-28, 680k recent | nostr@0.45.10 MIT updated 2026-12-04 (core only) | nostr-sdk PRIMARY. Replaces dependency-free hand-rolled secp256k1/BIP-340 schnorr_sign + nsec/bech32 decode (28:30 correction) with audited crate; relay pool covers NIP-01 REQ kinds 9/4550/24242. Cursor files, mention gate, MEDIA base64 blobs stay ours. Pre-1.0 (0.45.x) — pin exact version.
7. Email | lettre@0.11.26 (SMTP) + async-imap@0.12.0 (IMAP) | MIT / MIT OR Apache-2.0 | updated 2026-12-09 / 2026-09-30 | mail-send@0.7.0 Apache-2.0 OR MIT updated 2026-11-01 + imap@2.4.1 Apache-2.0 OR MIT max_stable updated 2025-02-08 (max_version 3.0.0-alpha.15 prerelease, excluded) | lettre+async-imap PRIMARY. IMAP poll 30s + IDLE (non-Gmail), SSL-wrap-then-STARTTLS, LOGIN ID command, UIDVALIDITY+UID dedup, In-Reply-To/References threading (28:23). Sync imap lost: spawn_blocking friction in tokio gateway + alpha instability. native-smtp: crates.io API returned no crate (404) — UNVERIFIED, not relied upon.

DB OWNERSHIP (hard constraint 1 — every store own file in Rust profile home; NEVER open/share/write Python ~/.hermes/state.db or another component DB; migration = import into own DB; concurrency only via owning crate/process):
- Shared session/delivery state: owned solely by hermes-store (rusqlite) behind trait/handle; adapters call trait, never open state.db files directly. Any adapter opening state.db = VIOLATION.
- Discord: own recovery ledger DB (discord_messages/scans/cursors, WAL, 0600, 30d prune per 33:22) at <profile>/discord/recovery.db + own nonconversational-tracker JSON. Separate file, single-writer owner = discord adapter process.
- Slack: in-memory thread watermarks/caches only; if persisted later, own file under <profile>/slack/. No shared DB access.
- Telegram: own per-bot receipt file telegram_update_receipts_<bot>.json (24h TTL, cap 4096, per-home isolation per 35:21) + own flood-window persistence under <profile>/telegram/. Never in shared state.db.
- Matrix: own crypto+sync store DB under <profile>/matrix/ (matrix-sdk store over vodozemac) + own 0600 cross-signing/recovery file. Python mautrix pickle MUST NOT be opened live; import-or-rebootstrap into own DB only — live-open = VIOLATION. Device-change reset semantics preserved.
- IRC: stateless, no DB. Any future history cache: own file only.
- Buzz: own per-channel cursor files (atomic generation-guarded writes, seen-cap 500 per 28:30) under <profile>/buzz/cursors/. Never shared.
- Email: Python seen-set is in-memory (28:23, restart rescan bounded); Rust MUST persist own seen DB (UIDVALIDITY+UID) under <profile>/email/ — own file, single owner. Tests use throwaway own DBs in temp profile dirs.

PORTS / TROLL (hard constraint 2 — troll --llm-guide read; never hardcode, never hand-write registry, edit-with-tag only):
- Outbound-only adapters need NO reservation: Discord gateway WS, Slack Socket Mode (no webhook server, 34:81), Telegram polling, Matrix sync, IRC TCP, Buzz WSS, Email IMAP/SMTP client ports are remote/server-side.
- Port-touching: Telegram webhook mode listener only. Permanent: troll app reserve hermes-gateway-rs --components telegram-webhook,gateway-webhook consumed as PORT_TELEGRAM_WEBHOOK / PORT_GATEWAY_WEBHOOK env vars (gateway-webhook named for shared ingress the adapters ride; api_server/webhook infra owned by gateway-core slice). Slack/Discord/etc register no components.
- Temporary dev/test: troll with --group telegram-webhook,gateway-webhook -- <stack> leases, or troll lease per stand-in; tests bind port 0 and register nothing (webhook bootstrap + socket stand-ins read back OS port).
- Flag: Python WhatsApp bridge fixed 3001-3999 range (28:11, out of this slice) must become per-instance troll leases in Rust — fixed ranges are a violation pattern to not repeat.

## Structured evidence

- twilight@0.18.0 - Discord gateway+HTTP primary | ISC, updated 2026-11-01, modular gateway/http/model fits layered-mixin port, twilight-http gives standalone-REST parity, latest stable cadence | runner-up serenity@0.12.5 rejected: monolithic cache-centric framework fights per-profile multiplex + claim-before-await dedup, older Dec-2025 cadence | risk: pre-1.0 churn; voice DAVE/opus + slash-sync/components hand-rolled either way
- slack-morphism@2.34.0 - Slack Web API + Socket Mode primary | Apache-2.0, updated 2026-11-16, typed API incl Socket Mode, actively maintained | runner-up hand-roll reqwest@0.13.5 + tokio-tungstenite@0.30.0 rejected: reimplementing envelope-ack, Block Kit types, pagination, file-upload v2 is high parity risk; slack@0.25.0 (2020-08-29) unmaintained rejected outright | risk: watchdog cancel-before-close ordering + multi-workspace supervision stays ours
- reqwest@0.13.5 - Telegram Bot API hand-roll primary (behind PlatformAdapter trait) | MIT OR Apache-2.0, updated 2026-09-08, full control for dual request pools, generation-fenced polling progress, admission receipts, flood classifier, rich-message opt-in | runner-up teloxide@0.17.0 rejected: stale Jul-2025-07-11 cadence, dispatcher/pool semantics conflict with PTB-equivalent admission/flood/topic requirements | risk: Bot API types, multipart, offset-ack semantics implemented + conformance-tested by us
- matrix-sdk@0.20.0 + vodozemac@0.12.0 - Matrix sync+E2EE primary | Apache-2.0, updated 2026-11-25 / 2026-12-02, only maintained Rust stack with sync loop + Olm/Megolm crypto store | runner-up ruma@0.18.0 rejected: spec types only (MIT, 2026-11-16 verified), no sync/crypto/media store — hand-rolling those is the matrix-sdk itself | risk: HIGH — mautrix pickle/PgCryptoStore incompatible with vodozemac store, sync checkpoint + HTML sanitizer parity, pre-1.0 churn
- irc@1.1.0 - IRC client primary | MPL-2.0, updated 2025-03-24, stable 1.x, CAP/SASL/reconnect lifecycle included | runner-up irc-proto@1.1.0 alone rejected: proto-only forces reimplementing client lifecycle (nick, ping/pong, reconnect) | risk: Mar-2025 cadence acceptable for frozen protocol; charset fallback chain (utf16le/gb18030/windows-1252) wrapped by us; MPL-2.0 note
- nostr-sdk@0.45.7 - Buzz/Nostr client primary | MIT, updated 2026-11-28, relay pool + BIP-340 signing replaces hand-rolled pure-Python secp256k1 | runner-up nostr@0.45.10 core-only rejected: needs manual relay WS/subscription/reconnect that sdk already pools (MIT, 2026-12-04 verified) | risk: pre-1.0 rapid churn; NIP-OA kind-22242 attestation parsing must match Python nostr_auth exactly
- lettre@0.11.26 + async-imap@0.12.0 - Email SMTP+IMAP primary | lettre MIT updated 2026-12-09; async-imap MIT OR Apache-2.0 updated 2026-09-30, async fits tokio gateway, IDLE/poll + UIDVALIDITY | runner-up mail-send@0.7.0 + imap@2.4.1 rejected: mail-send is SMTP-only (Apache-2.0 OR MIT, 2026-11-01 verified), imap sync blocking + 3.0.0-alpha.15 prerelease excluded | risk: IDLE variance per provider, UIDVALIDITY resets, charset/MIME threading fidelity
- docs/02-building-blocks-and-rust-map.md:29 - hermes-gateway crate map names teloxide|raw, serenity|twilight, slack-morph|raw, matrix-sdk for this slice
- docs/slices/28-deep-gateway-platforms.md:15 - Rust themes: irc crate, nostr-sdk, matrix-rust-sdk+vodozemac (largest risk: Olm pickle migration)
- docs/slices/28-deep-gateway-platforms.md:21 - Matrix inbound/connect/E2EE pickle migration + sync checkpoint requirements
- docs/slices/28-deep-gateway-platforms.md:23 - Email IMAP poll/IDLE + SMTP, UIDVALIDITY seen-set, MIME threading requirements
- docs/slices/28-deep-gateway-platforms.md:29 - IRC CAP LS 302/SASL, charset fallback, reconnect requirements
- docs/slices/28-deep-gateway-platforms.md:30 - Buzz NIP-01 kinds 9/4550/24242, hand-rolled BIP-340, durable cursors requirements
- docs/slices/33-deep-discord-adapter.md:64 - Discord layered-mixin port requirements incl dedup claim-before-await, 100-cap slash sync, recovery ledger
- docs/slices/34-deep-slack-adapter.md:81 - Slack Socket Mode only, no webhook server; slack-bolt + slack-sdk deps
- docs/slices/34-deep-slack-adapter.md:86 - Slack socket cancel-before-close + watchdog lifecycle requirements
- docs/slices/35-deep-telegram-adapter.md:55 - Telegram PTB semantics: admission receipts, dual pools, flood classifier, rich opt-in no-fallback


## Slice unresolved items

- native-smtp: crates.io API returned no crate — UNVERIFIED, not relied upon (not a pick).
- Discord voice: no verified Rust DAVE/NaCl/opus equivalent confirmed in this pass — twilight/serenity both need hand-rolled voice receive (RTP/DAVE passthrough windows per 33:51); spike required.
- Slack: slack-morphism Socket Mode completeness vs slack-bolt watchdog/cancel-before-close + Agent Sessions surface not body-verified against crate docs — prototype against 34:86 lifecycle required.
- Telegram hand-roll: Bot API type completeness (rich messages, DM topics, copyMessage etc.) + PTB conformance parity not yet prototyped; teloxide fallback stays documented if hand-roll scope explodes.
- Matrix: no verified mautrix-pickle-to-vodozemac importer confirmed — plan assumes re-bootstrap/import into own DB; HTML sanitizer/TeX parity and sync-checkpoint semantics need conformance tests (28:21).
- Email: async-imap IDLE coverage varies by provider (Gmail excluded in Python, 28:23) — per-provider IDLE/poll fallback matrix unverified.
- Buzz: nostr-sdk NIP-OA owner-attestation (kind 22242) tag parsing vs Python nostr_auth.py:126 unverified — interop test required before cutover.
- All picks pre-1.0 except irc@1.1.0 and slack-morphism@2.34.0: pin exact versions, expect breaking churn; crates.io 'updated' dates observed via API (2025-2026) — re-verify at lockfile time.

