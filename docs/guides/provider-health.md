# Provider login health in the TUI gateway

Use a local native WebSocket client or an authenticated Desktop connection.
The profile belongs to the gateway. Supplying another profile is an error.
Browser-origin requests without a Desktop ticket and legacy connections to a
non-loopback listener cannot use these methods.

## Check status

```json
{"jsonrpc":"2.0","id":1,"method":"provider.auth.status","params":{}}
```

Read `result.providers` for Codex, Anthropic and Nous profile logins.
An empty list means the monitor found no configured login. A healthy local
snapshot does not guarantee the next provider request will succeed.
If a login is stale, check its reason and sign in again when required.
Do not send credentials in these calls.

## Request a refresh

```json
{"jsonrpc":"2.0","id":2,"method":"provider.auth.refresh","params":{"provider":"nous"}}
```

Use `openai-codex`, `anthropic` or `nous`. The response contains
`result.health`. Refresh can contact the provider. A successful RPC can
still report a stale or absent login. It never returns credential material.

## Watch for changes

A successful request subscribes that connection to `provider.auth.changed`
events. Look for `params.type` on an `event` notification and read
`params.payload`. The session ID is empty. A missing login generates
an `absent` event so clients can clear an earlier warning. Changes to
`checked_at` alone do not produce events.

The gateway shares one two-second poll across subscribers. Disconnect to
unsubscribe. Fetch a fresh status after reconnecting. There is no replay
of these profile events. At most eight health requests can be outstanding
per gateway. If error 5410 reports a full queue, wait for outstanding calls
to finish before retrying.

## Renewal limits

Only explicit refresh performs an active provider probe. The monitor checks
local state and can renew due Codex and Nous logins in the background.
It spaces proactive renewal attempts at least 120 seconds apart per profile
and provider. This Rust build has no Anthropic OAuth renewal adapter. Sign
in again on the dashboard Keys page when the Anthropic login expires.

A failed request is associated with the credential that sent it. If an xAI
login changes during a request, check the active account before retrying.
Once the provider transport returns a login refusal, the agent ends the
attempt. It will not switch from streaming to a second complete request.
The monitor does not display xAI as a watched login.

The suggested Rust command starts the dashboard for Codex or Anthropic.
Open its local address and choose Keys to sign in. For Nous it starts the
interactive portal flow. Run a command only after checking the selected
profile.
