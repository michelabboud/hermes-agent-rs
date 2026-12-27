# 0007. Resolve persistent reasoning at the Responses endpoint

Accepted 2026-12-27.

## Context

An agent can retry a turn on a different provider. The effort name alone cannot tell
us which fields belong on that request. The pinned Python transport uses different
protocols for direct Codex and public OpenAI. A resumed chat also needs the exact
developer messages sent on earlier requests, even after a change of reasoning effort.

## Decision

Resolve the model and endpoint after routing each request. Only GPT-6.3 Astra and
its 900k picker alias qualify. Direct Codex uses wire effort `disabled`. Public
OpenAI Responses uses `experimental.persistent` with a 24-hour deadline and a
hosted clock. Rename a local clock tool on that wire and reverse the alias when
dispatching its calls. Never forward a literal `persistent` effort to a relay.

Keep Codex updates in the owning profile's existing `state_meta` store, keyed
by session. Save only generated updates, their insertion positions, prefix
fingerprints and mode state. Do not copy transcript text into the
ledger. Use compare-and-swap to prevent an older writer from replacing a newer
record. Preserve an unreadable record and report the error.

Replay updates at their original positions. Invalidate them when a transcript
edit or compaction changes the prefix they describe. Put a fresh update before
the latest user message or after tool results on continuation. Append a removal
notice when leaving the mode. Keep generated items out of user history and
other providers' input.

## Consequences

Rust has no account catalog reader. Use the pinned upstream fallback, which
supplies instructions without a deadline. The public API deadline belongs only
to the public route. Account-specific Codex budget renewal remains unavailable. Only an eligible
Codex request needs to look up prior mode state. Public timing items belong to
the unfinished turn and retain their original IDs and order. The two protocols
must be tested separately, including tool continuations, resume, retries,
model changes, and calls through other endpoints.
