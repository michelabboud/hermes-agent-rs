# 0009. Bind provider health to the served profile

Accepted 2026-12-28.

## Context

A gateway may serve multiple connected peers. A client needs to know when a
profile login changes while a turn is in progress. The login can also change
between the start of an inference request and the arrival of its response.

## Decision

Construct a monitor with the resolved profile home and profile name. The gateway
validates the requested profile before calling it. Subscribe a peer only after
a successful health request. Never include access tokens, filesystem paths,
raw provider messages or raw backend errors in status responses or events.
Run store and renewal work off the WebSocket message loop. Compare status
semantically so polling time alone cannot trigger a notification.

Tie 401 observations to a digest of the credential used by the request.
For a forced xAI renewal, verify that the rejected access still matches
under the profile lock and check again before publishing a rotation. Snapshot
the transport and credential together for each request. A later response
cannot authorize renewal for a different login.

## Consequences

A login change can require the user to retry a turn. An explicit refresh
can renew supported logins. A local status is not proof that a provider
will accept the next request. The gateway owns no credential storage.
