# 0008. Keep billing choices with the profile and voice credential

Accepted 2026-12-28.

## Context

A configured alternative provider can charge for a request that would otherwise wait
for included usage to reset. The error body can contain a long explanation before
the machine-readable code. Voice credentials also select different models and protocols.

## Decision

Read the structured code on HTTP 402 before limiting diagnostic text. Recognize
`usage_window_and_credits_exhausted` at the root or under `error`. Keep this
decision through provider selection and agent recovery. A profile must explicitly
enable `fallback.on_usage_window` to advance the ladder. A stream which has already
delivered output retains its existing stop rule.

The voice host chooses a credential kind. Bind that choice to the session and use
the same resolver for status and requests. Existing API-key callers keep their
entry points. Require the Nous gateway explicitly. Refuse a subscription on the JSON
sessions interface before sending anything because it requires the Calls protocol.

## Consequences

A user can wait for reset or deliberately switch providers. Long responses cannot
silently turn this refusal into a generic billing error. The Rust voice library can
resolve subscription metadata without implementing subscription media exchange.
The host remains responsible for obtaining credentials and selecting a trusted gateway.
