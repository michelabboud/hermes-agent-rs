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
