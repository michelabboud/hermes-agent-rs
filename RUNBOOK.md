# Runbook

## Install
1. `cargo build --release --locked -p hermes-cli`
2. Stop the services (below), then copy `target/release/hermes-agent` to the install folder. Keep the file name
   `hermes-agent`: process checks depend on it.

## Start and stop
Ports are reserved as 10001 (gateway), 10002 (dashboard) and 10003 (terminal gateway). They are read from `PORT_*`
variables, or from `troll env hermes-agent-rs` when the variables are unset.

```sh
export PORT_GATEWAY=10001 PORT_DASHBOARD=10002 PORT_TUI_WS=10003
hermes-agent gateway start
setsid hermes-agent tui-gateway >> ~/.hermes-rs/logs/tui-gateway.out 2>&1 < /dev/null &
```

Check with `hermes-agent gateway status` and `hermes-agent doctor --live`. Stop with `hermes-agent gateway stop` and
`pkill -f 'hermes-agent tui-gateway'`.

## Chat
`hermes-agent` opens the full-screen chat with a new session. `hermes-agent -c` continues the latest conversation. Set
`display.interface: cli` in `config.yaml` for the line-based chat.

## After a reboot
Nothing starts by itself. Run the start commands again.

## Known failures
- A chat waits about 20 seconds and then reports that the session store is in use: another Hermes chat is open on the same
  profile. Close it, or use another profile.
- The dashboard is on an unexpected port: the variables are unset and the troll registry could not be read. Run
  `troll env hermes-agent-rs` to see why, or set the variables.
- `gateway start` reports a failure but the process runs: the executable is not named `hermes-agent`.

## Dashboard (gated HTTPS deployment)

Loopback-only is the default. Direct remote binds refuse and `--insecure`
refuses. Serve remote dashboards at the root of a dedicated HTTPS virtual
host; remote clients use that origin even with an SSH tunnel.

```sh
hermes serve --host 127.0.0.1 --port 8080
```

```yaml
# config.yaml (placeholder values only)
dashboard:
  public_url: https://dashboard.example.test
  basic_auth:
    username: operator-PLACEHOLDER
    password_hash: scrypt$16384$8$1$PLACEHOLDER_SALT$PLACEHOLDER_DIGEST
  oauth: # Nous dashboard client (optional, one interactive owner)
    client_id: agent:INSTANCE-ID-PLACEHOLDER
  # oauth.self_hosted: issuer, client_id, scopes, client_secret, subject (optional)
```

```sh
# Optional provisioned token (env only, 32+ bytes, literal or file:PATH).
export HERMES_DASHBOARD_SESSION_TOKEN='TOKEN-PLACEHOLDER'
```

The proxy (same host) forwards ONLY to 127.0.0.1:8080, preserves the
public Host and the `Upgrade`/`Connection` headers, disables buffering
for SSE, redirects HTTP to HTTPS, and keeps query strings, cookies and
bearer tokens out of access logs:

```nginx
server {
    listen 80;
    server_name dashboard.example.test;
    return 301 https://$host$request_uri;
}
server {
    listen 443 ssl;
    server_name dashboard.example.test;
    # ssl_certificate ...; ssl_certificate_key ...;
    access_log /var/log/hermes-dashboard.log no_secrets; # $uri, no Cookie/Authorization
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_buffering off;
        proxy_set_header X-Accel-Buffering no;
    }
}
```

The backend ignores all forwarding headers. Sign in again after every
daemon restart (sessions are per-process). One interactive owner at a
time; provider model tokens never grant dashboard access.

Browser checks: fresh browser, sign in, click `Open in new window`.
Both tabs load the same profile. Log out in one: the other requires
login on its next request and its chat stream closes. Repeat for Basic,
one Nous dashboard client, and one OIDC issuer with its owner subject.
Complete one native callback on a separate loopback port and redeem it
once. Never delete or overwrite the operator's credential files
(`<profile>/.anthropic_oauth.json`, `<profile>/auth.json`,
`~/.qwen/oauth_creds.json`); test refresh against fixtures.

Live provider checks: connect Anthropic on the dashboard, select it for
chat, and make one real Messages turn on the same profile. For each
renewable provider (Nous, xAI, legacy Qwen), confirm success before and
after natural expiry and confirm disconnect/rotation across profiles.
Qwen legacy login is discontinued: a refused grant reports
`Qwen OAuth login was discontinued on April 15, 2026` and points to
Alibaba Cloud (Token Plan), Alibaba Cloud (Coding Plan), or Qwen Cloud;
only an explicitly selected legacy route attempts a refresh. xAI
without Grok API entitlement fails with
`xAI OAuth account is not authorized for API access`.
