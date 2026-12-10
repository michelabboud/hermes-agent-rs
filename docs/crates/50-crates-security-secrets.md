# Crate selection: crates-security-secrets

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: crate-selection workflow slice. Versions were verified against crates.io on 2026-12-10; entries marked UNVERIFIED-429 hit crates.io rate limits and must be re-checked before pinning. Hard constraints applied: never use a database that is not yours; troll for all port mapping and leasing.

FULL SELECTION REPORT — crates-security-secrets (Hermes Python -> Rust). All versions/licenses/dates observed live from https://crates.io/api/v1/crates/<name> (max_stable_version + versions[0].license + updated_at) during this slice; nothing invented. Maintenance signal = updated_at recency.

TABLE-READY ROWS (name @ max_stable | license | updated | role):
secrecy@0.10.3 | Apache-2.0 OR MIT | 2024-10-09 | PRIMARY secret wrapper
zeroize@1.9.2 | Apache-2.0 OR MIT | 2026-11-17 | PRIMARY wipe primitive
regex@1.13.2 | MIT OR Apache-2.0 | 2026-11-19 | PRIMARY redaction/detection matcher
aho-corasick@1.1.5 | Unlicense OR MIT | 2026-08-03 | PRIMARY exact-set prestcreen
fancy-regex@0.21.0 | MIT | 2026-12-03 | CONSTRAINED fallback only
keyring@4.2.0 | MIT OR Apache-2.0 | 2026-08-29 | PRIMARY OS keychain
age@0.13.0 | MIT OR Apache-2.0 | 2026-12-01 | PRIMARY vault-at-rest format
std::os::unix + tempfile@3.27.0 | MIT OR Apache-2.0 (tempfile) | 2026-03-11 | PRIMARY 0700/0600 + atomic persist
shlex@2.0.1 | MIT OR Apache-2.0 | 2026-05-17 | PRIMARY simple argv split/quote
tracing@0.1.44 | MIT | 2025-12-18 | PRIMARY audit bus (+ tracing-subscriber@0.3.23 MIT 2026-03-13)
dotenvy@0.15.7 | MIT | 2023-03-22 STALE | SUPPORTING .env tokenizer

RUNNER-UPS VERIFIED: oo7@0.7.3 MIT 2026-11-21; secret-service@6.0.0 MIT OR Apache-2.0 2026-11-22; chacha20poly1305@0.11.0 Apache-2.0 OR MIT 2026-08-05; ring@0.17.14 Apache-2.0 AND ISC 2025-03-11; cap-std@4.0.3 Apache-2.0/MIT 2026-08-20; fs2@0.4.3 MIT/Apache-2.0 2018-01-06 UNMAINTAINED (locking only); shell-words@1.1.1 MIT/Apache-2.0 2025-12-10; shellwords@1.1.0 MIT 2020-06-27 UNMAINTAINED; log@0.4.35 MIT OR Apache-2.0 2026-10-30; slog@2.8.2 MPL-2.0 OR MIT OR Apache-2.0 2025-10-11; fs-err@3.3.2 MIT OR Apache-2.0 2026-10-04 (error-context only, not permissions). sensitive-str / secrecy-extra: crates.io 404 UNVERIFIED, do not use.

PER-NEED DECISIONS:
N1 Secrets: secrecy over bare zeroize (Debug redaction is the point; bare zeroize leaks via {:?}). Expose only at subprocess-env / wire boundary; never Debug-log SecretString.
N2 Redaction: regex primary + aho-corasick prestcreen + exact-stream holdback; fancy-regex quarantined behind size budget. Port order from slice 14 §9 / slice 30 §8 verbatim (exact scrub -> prefix -> stores -> assignments -> flags/connstr -> headers -> JWT/URL/KV -> mask floors). Chunking 200k overlap + JSON walker depth cap 320 hand-ported.
N3 Keychain: keyring cross-platform primary; file vault remains default + fallback (Python parity: fail/null/plaintext backends = unavailable, degrade loudly, never silently downgrade to plaintext file without operator signal).
N4 Vault at rest: age format primary; wrap age recipient key itself in secrecy/zeroize; vault.key (file) or keyring entry holds recipient secret, vault.json.enc analogue holds age ciphertext in OWN profile vault dir. One-time Fernet->age import tool; no format compatibility claimed.
N5 FS permissions: std unix mode APIs primary (OpenOptionsExt mode(0o600), DirBuilderExt mode(0o700)), tempfile NamedTempFile+persist for atomic writes (config 0600, .env lockfile, vault key). Honor HERMES_HOME_MODE + container/chmod-skip + managed-home exceptions from Python constants; Windows ACL is redesign work, not chmod.
N6 Shell parsing: shlex primary for argv/quoting only. Detection needs hand-rolled single-pass _scan_shell (quote/subst/comment/heredoc segmentation, parser_budget 128k chars / 4k separator-free / 25k segments / depth 32, Recursion=hard block, exceeded=linear fallback else scan-incomplete). Rationale in Python: shlex cannot distinguish heredoc bodies, grep operands, or <<-EOF forms.
N7 Audit: tracing + tracing-subscriber JSON primary; hand-rolled rotate-before-append (5MiB x3, .1/.2/.3), field-length bound 256, token-field allowlist-drop, never-raise wrapper. Approval/gateway traces carry ids+choices only, never command text or secret values (redact before emit).

MUST STAY HAND-ROLLED (no crate decides these): approval floor ordering (isolated-deny-only else hardline>self-delete>sudo-stdin>approvals.deny, before yolo/off/cron), hardline pattern SEMANTICS + _CMDPOS anchoring + variant generation (wrappers/heredoc/ANSI-C/NFKC/$IFS/home-fold), parser-budget fail-closed contract, presence/unattended matrix + any-deny, human engine (smart guardian APPROVE-once/DENY-breaker-escalate, grant {once,session,always} one-shot rules, silence!=consent), gateway wait SHA-identity coalesce + leader-only + poll/failclosed, YOLO snapshot/persist-before-flip, execute_code sandbox-skip matrix, write-approval staging, threat scan (NFKC/chunk overlap), secret-scope fail-closed (UnscopedSecretError parity), source precedence (mapped>bulk, first-claim, preserve_existing, protected bootstrap names, staged D32 publish), credential pool CAS/cooldown/refresh-outside-lock ordering, env denylist + passthrough seal/GHSA recheck, credential-file mount containment, vault origin classifier + TOTP-after-origin, dashboard audit drop-list + OSV --fail-on policy. Crates provide primitives only; policy engine is ours and needs corpus-parity tests vs Python fixtures.

HARD CONSTRAINTS APPLIED:
DB ownership: hermes-security/hermes-secrets own ONLY their profile-home files: vault/ (own ciphertext + key/keyref, never state.db), .cache/secrets/ (own 0600 JSON TTL cache), auth credential-pool file via vision single owning persistence crate per profile. Audit log is own logs/dashboard-auth.log JSONL append-only file. NO component opens, shares, or writes ~/.hermes/state.db or any Python/other-crate SQLite as working DB; migration = import into own files; tests use temp profile dirs with throwaway own files; concurrent writers go through the single owning crate/process only. Any future shared-DB need is a violation to flag, not implement.
Troll/ports: hermes-security binds NO permanent ports and claims NO leases (troll app: none for this crate; components: none; PORT_* env vars: none). MCP OAuth loopback (belongs to hermes-extensions) and dashboard/gateway listeners (owning bin crates) must use troll app reserve for permanent ports or ephemeral 127.0.0.1:0 in tests; security code must never hardcode ports or hand-write troll registry files.

RISKS HONESTLY FLAGGED: secrecy/age/fancy-regex/tracing pre-1.0; keyring v4 API churn + MSRV 1.88 floor vs zeroize 1.85; dotenvy stale 2023; aho-corasick Unlicense SPDX needs legal check; Windows permission/ACL gap for 0o600 model; Linux headless Secret-Service absence.
