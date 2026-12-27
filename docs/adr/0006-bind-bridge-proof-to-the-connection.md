# Bind the WhatsApp bridge proof to the connection

## Context

A host and port can serve a different process between two requests. The bridge protocol
provides a challenge response but does not validate the client proof header itself.

## Decision

Keep the proof and authenticated operation on one pinned HTTP/1.1 stream. Verify the
challenge response before building the credential-bearing request. Match its origin and
address, reject redirects, and close after the operation. A transport without an explicit
paired implementation refuses the operation before calling the builder.

## Alternatives rejected

Pinning DNS alone permits another connection. A pooled client may reconnect after an
idle socket closes. Neither contract guarantees the original listener receives the request.

## Consequences

A bridge must support persistent connections through the proof exchange. Transport
implementations must enforce response limits and timeouts. A failed follow-up cannot
be replayed automatically because the bridge may already have processed it.

## Status

Accepted for Plan 12A-2 on 2026-12-27.
