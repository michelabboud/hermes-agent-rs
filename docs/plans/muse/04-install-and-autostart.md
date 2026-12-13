# Install, start after reboot, update and remove

**Goal** Install a verified native release, manage login or boot services, update or roll back, and remove binaries while
keeping user data. See the live release in `/health` and diagnose startup problems with `hermes-agent doctor`.

**State today** At `2c2ff29`, `BindConfig::from_env` falls back to ephemeral ports when `troll_env_map` drops a failure.
`http::health_body` reports the daemon crate's 0.1.0. `pid_lock::argv0_is_hermes` requires the basename `hermes-agent`.
`pid_lock::pid_is_live` and `signal_verified` call Unix `libc::kill` on Windows builds. `serve_daemon_with` owns both HTTP
listeners and one PID lock. `install::install` stages native bundles. The CLI manifest has no installer dependency.
`GatewayCommand` and `gateway_refusal_reason` expose service verbs that refuse. `run_update` uses checkout tags and a build.

**Upstream reference** `hermes_cli/gateway.py` `gateway_command`, `systemd_install`, `systemd_status` and
`get_systemd_linger_status`. `hermes_cli/gateway_launchd.py` `launchd_install` and `launchd_status`.
`hermes_cli/gateway_windows.py` `status` and `query_task_status`. `scripts/install.sh` `check_platform`, `fetch_release`
and `stage_products`, plus `scripts/install.ps1` `Get-WindowsArch`. `hermes_cli/update_cmd.py` `_cmd_update_check`
and `_roll_back_broken_update`. `hermes_cli/uninstall.py` `run_uninstall`. `hermes_cli/doctor.py` `run_doctor`.

**Threat sketch**
- Dev mode: not set by the owner yet; written for mvp. Protect the executable selected at boot, local profiles, and release provenance.
- Treat downloaded archives, service definitions, shell arguments, and persisted install metadata as untrusted inputs.
- Verify digests and restrict paths before activation. Write user services without invoking a shell.
- Keep user data outside the install prefix and confine removal to owned artifacts.
- Keep health on the existing loopback surface and report configuration faults without exposing secrets.

**Decisions**
- Use user services and the existing installer crate. Root service installation would introduce elevation and a
  new ownership boundary. Use Rust-specific names so Python Hermes can remain installed in the same account.
- Systemd owns the dashboard socket. A second dashboard process would lose the daemon's shared runtime state
  and collide on its PID lock. The gateway owns both listeners directly on macOS and foreground runs.
- Windows reports its existing scheduled-task and Startup registration plus verified process state. The native
  CLI has no SCM dispatcher. Creating an SCM service pointing to it would give a false installation success.
- Keep native release updates separate from source-checkout updates so existing developers retain their workflow.
- Select immutable releases with a stable launcher. Overwriting the running image fails on Windows and complicates
  interruption recovery. Installed updates use the CLI so the updater can safely restart the gateway's service group.
- Fail on a broken active troll lookup. An absent optional tool keeps foreground ephemeral binds, and user services
  store concrete addresses at installation. Silent random ports would leave installed clients with stale URLs.
- Publish native ZIPs with checksum verification through HTTPS GitHub Releases. Source builds would require a
  compiler and Git on each installed host. Publisher signatures and system package managers are outside this plan.

**Interfaces**

- `GET /health` on gateway and dashboard returns 200 with `{"status":"ok","platform":"<component>","version":"<VERSION>"}`.
  Components are `hermes-agent` and `hermes-dashboard`. No new HTTP routes, config.yaml keys or SQL.
- `hermes-agent gateway install [--force] [--no-start]`, `gateway uninstall`, `gateway service-status [--deep]`.
  The operation covers the root daemon and TUI companion. `gateway status` reports supervisor state and process state.
- `hermes-agent install --bundle PATH --sha256 HEX [--prefix PATH]`; this operation installs binaries only.
- `hermes-agent update --check`, `update`, `update --rollback`, `uninstall [--prefix PATH] [--yes]`.
  Managed releases use GitHub Release assets. Source updates keep their existing options. See I13 for flags and exit codes.
- Home stays under the existing `HERMES_HOME` resolution. Default install prefix is `$HOME/.local/share/hermes-agent-rs`
  on Unix and `%LOCALAPPDATA%\HermesAgentRs` on Windows. Prefix must be outside and disjoint from resolved Hermes data.
- Existing port env overrides win. Services persist only resolved `PORT_GATEWAY`, `PORT_DASHBOARD`, `PORT_TUI_WS`
  and `HERMES_HOME`. Service defaults when troll is absent are loopback 10001, 10002 and 10003 respectively.
  Plain foreground startup can still use loopback port 0. A failed or incomplete active registry is a diagnostic error.
- Service command output contains `installed`, `enabled`, `running` independently. Observable manager failures exit 1.
  Unsupported Windows mutating service operations exit 1. Windows status is read-only and runs without elevation.

**Tasks**

| ID | Title | Size | Depends on | HOT files |
|---|---|---|---|---|
| I01 | Report repository version in health | S | — | daemon http.rs |
| I02 | Compile daemon process checks on Windows | M | — | daemon pid_lock.rs |
| I02a | Gate Linux-only systemd support | S | — | daemon serve.rs |
| I03 | Recognize native gateway executable names | S | I02 | daemon pid_lock.rs |
| I04 | Diagnose and resolve troll port lookup | M | — | daemon config.rs |
| I05 | Wire port doctor checks | S | I04 | CLI main.rs |
| I06 | Define service identity and renderers | M | I03, I04 | installer units.rs |
| I06a | Adopt the dashboard socket from systemd | M | I02a, I06 | daemon serve.rs |
| I06b | Guard ownership of installed service definitions | M | I06 | installer lib.rs |
| I06c | Run bounded service manager commands | S | — | installer lib.rs, Cargo.lock |
| I07 | Manage Linux user units and linger | M | I06a, I06b, I06c | installer lib.rs |
| I08 | Manage macOS LaunchAgents | M | I06b, I06c | installer lib.rs |
| I09 | Report Windows service and foreground status | M | I02, I06c | installer lib.rs |
| I10 | Wire service verbs into the CLI | M | I07, I08, I09 | CLI main.rs, Cargo.lock |
| I10a | Verify service state in doctor | S | I10 | CLI main.rs |
| I11 | Validate native bundle entries | M | — | installer extract.rs |
| I11a | Stage an owned immutable release | M | I11, I06c | installer lib.rs |
| I11b | Select and launch an installed release | M | I11a | installer managed.rs |
| I12 | Fetch verified release bundles | M | I11a | installer lib.rs, Cargo.lock |
| I13 | Wire release install and update flags | M | I10, I11b, I12 | CLI main.rs |
| I13a | Verify restarts and roll back failed updates | M | I13 | CLI native_service.rs, installer managed.rs |
| I13b | Report native release availability in dashboard | M | I12, I13 | daemon dashboard APIs, Cargo.lock |
| I14 | Remove only managed artifacts | M | I13a | installer managed.rs |
| I14a | Wire uninstall into the CLI | S | I14 | CLI main.rs |
| I14b | Check active installation in doctor | S | I14a, I10a | CLI main.rs |
| I15 | Add cross-platform CI | S | I02, I02a | — |
| I16 | Pack native release archives | M | I11b, I12 | — |
| I17 | Add Unix bootstrap script | M | I13, I16 | — |
| I17a | Add Windows bootstrap and uninstall script | M | I14a, I16 | — |
| I16a | Publish release artifacts and checksums | M | I15, I16, I17, I17a | — |

### I01 · Report repository version in health · S

- Files `crates/hermes-daemon/src/http.rs` existing. Edit `HealthBody`, `health_body` and its router tests.
- Read first `gateway_health`, `dashboard_health`, `gateway_health_endpoints_and_status_noise`, CLI `REPO_VERSION`,
  and upstream `gateway/platforms/api_server.py` `APIServerAdapter._handle_health` and `_hermes_version`.
- Tests first. Extend `gateway_health_endpoints_and_status_noise` with the exact version assertion. Add
  `dashboard_health_reports_repository_version` next to it with `serve_on_ephemeral(dashboard_router(test_state()))`.
  On each route expect HTTP 200 and `version == include_str!("../../../VERSION").trim()`. Both return 0.1.0 today.
- Do
  1. Set `version: include_str!("../../../VERSION").trim().to_owned()` in `health_body`.
  2. Call the version a repository release in the field doc. Keep each listener's current platform string.
- Accept `cargo test -p hermes-daemon health` passes with exact repository version on both listeners.
- If the numeric version has advanced, use the trimmed file in the assertion, never a hard-coded version.

### I02 · Compile daemon process checks on Windows · M · **STRONG**

- Files `crates/hermes-daemon/src/pid_lock.rs`,
  `crates/hermes-daemon/Cargo.toml`, and `Cargo.lock` existing. Edit the PID probes, platform module gate and dependencies.
- Read first `pid_is_live`, `process_start_time`, `proc_exe`, `record_pid_is_live`, `live_record_wins_with`,
  `signal_verified`, `signal_via_pidfd`, and upstream `gateway/status.py` `_pid_exists`.
- Tests first. In `pid_lock.rs` add `windows_process_probe_reads_current_image_and_creation_time` for self, PID 0,
  and a wrong start time. Add `windows_signal_does_not_claim_delivery` with an identity for self and signal 0.
  Current Windows compilation fails on `kill`; current non-Linux lookup returns no creation time or executable.
- Do
  1. Add target-only `windows-sys = 0.61.2` with `Win32_Foundation`, `Win32_System_Threading`. It is already locked.
  2. Keep Unix `kill(pid, 0)` with a positive signed PID guard and Linux zombie handling.
     Gate the zombie parser to Linux/tests.
  3. Implement Windows liveness with `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`, `GetProcessTimes` and
     `WaitForSingleObject` with 0 ms and `PROCESS_SYNCHRONIZE` for liveness. Access denied is alive but unverified.
     Treat `WAIT_TIMEOUT` as alive, `WAIT_OBJECT_0` as dead. Use a private RAII handle with `CloseHandle`.
  4. Return the unsigned creation FILETIME from `process_start_time`. Implement `proc_exe` with
     `QueryFullProcessImageNameW` and a 32768-unit UTF-16 buffer, using the returned length.
  5. Keep Linux pidfd and Unix fallback. `signal_verified` returns `None` on Windows and never sends a console event.
     Windows service management uses manager status and never terminates a PID taken from a record.
- Accept Windows `cargo check -p hermes-daemon --all-targets` and `cargo test -p hermes-daemon pid_lock` succeed.
  Linux PID reuse, zombie and pidfd tests still pass.
- If access is denied, omit image and timestamp. Windows status must mark ownership unverified.

### I02a · Gate Linux-only systemd support · S

- Files `crates/hermes-daemon/src/lib.rs` and `crates/hermes-daemon/src/serve.rs` existing.
- Read first `serve_daemon_with` and `systemd::notify_ready`, `systemd::notify_stopping`; upstream
  `hermes_cli/gateway.py` `supports_systemd_services`.
- Tests first. Use Windows `cargo check -p hermes-daemon --features systemd` as the regression; the ungated module imports
  `std::os::unix::net::UnixDatagram`. Use `cargo test -p hermes-daemon --features systemd systemd` on Linux.
- Do
  1. Use `#[cfg(all(target_os = "linux", feature = "systemd"))]` on the module and both notify blocks.
  2. Keep both shutdown and readiness ordering. The feature remains declared for portable Cargo commands.
- Accept the Windows check and Linux test pass after I02.
- If a target has no systemd service manager, no notify operation is needed on that target.

### I03 · Recognize native gateway executable names · S · **STRONG**

- Files `crates/hermes-daemon/src/pid_lock.rs` existing. Edit `argv0_is_hermes`, `ProcIdentity::is_service` and tests.
- Read first `argv_is_service`, `settled_service_identity`, `live_record_wins_with`, CLI `start_gateway_detached`
  and `spawn_detached`, and upstream `hermes_cli/gateway.py` `find_gateway_pids`.
- Tests first. Add `argv_service_accepts_native_aliases` with `/tmp/hermes gateway` and Windows `hermes-agent.exe gateway`.
  Add `service_identity_accepts_only_own_renamed_executable` with identical service argv for the current executable and
  for an unrelated executable. Current basename filter refuses the aliases and the renamed executable.
- Do
  1. Accept exact basenames `hermes-agent`, `hermes`, and their `.exe` names on Windows with ASCII-insensitive matching.
     Keep the immediate service verb check, so a mention in an argument or chat prompt never identifies a service.
  2. For other basenames, allow `ProcIdentity::is_service` only when the kernel's captured executable equals the
     canonical current executable and argv slot 1 is in the supplied list. Keep pure `argv_is_service` name-based.
  3. Use the same canonical comparison for an unrecognized argv name in `live_record_wins`. Preserve post-bind
     publication and the settled tuple required by readiness and signalling.
- Accept `cargo test -p hermes-daemon pid_lock` passes with aliases, rejection cases and race tests.
- If canonicalization fails, refuse the renamed alias. Never accept arbitrary argv[0] as proof.

### I04 · Diagnose and resolve troll port lookup · M

- Files `crates/hermes-daemon/src/config.rs`, `crates/hermes-daemon/src/error.rs`,
  `crates/hermes-daemon/src/serve.rs` existing. Edit `BindConfig::from_env`, `env_or_troll` and `troll_env_map`.
- Read first `parse_bind`, `parse_troll_env_text`, `troll_env_output`, `serve_daemon_with`, and
  `dashboard_api_chat::PORT_TUI_WS_ENV`. Upstream API server binds from its own configuration; troll is Rust-specific.
- Tests first. In config tests add `ports_explicit_skip_registry`, `ports_missing_registry_is_ephemeral`,
  `ports_failed_registry_is_error`, `ports_partial_registry_names_missing_key`, `ports_quoted_registry_values`.
  Inject lookup/command outcomes. Use explicit 0, nonexistent tool, exit 17, missing dashboard key, and
  `export PORT_GATEWAY='10001'` respectively. Today the failure is discarded and exported values do not parse.
- Do
  1. Add `pub enum PortSource { Environment, Troll, Ephemeral }` with Clone, Copy, Debug, PartialEq and Eq.
     Add `pub fn resolve_port(key: &str) -> DaemonResult<(Option<String>, PortSource)>` to `config.rs`.
     Each required caller validates its value through `parse_bind`. Reject non-Unicode explicit values by key only.
  2. Cache `Missing`, `Lease(HashMap<String, String>)` or `Failed(String)` per process. Command is
     `troll env hermes-agent-rs`. Try PATH first, then `$HOME/.cargo/bin/troll` only for NotFound. An absent executable in
     both locations is Missing. Nonzero exit, spawn denial, invalid UTF-8 or malformed/duplicate known keys is Failed.
  3. Parse blank lines, comments, optional literal `export `, and matching outer single or double quotes. Parse only names
     `PORT_GATEWAY`, `PORT_DASHBOARD`, `PORT_TUI_WS`, `PORT_A2A`. Never execute shell syntax. A requested required key
     absent from a successful lease is an error. Only callers requiring `PORT_A2A` may opt to treat it as optional.
  4. Add `DaemonError::PortRegistry { key: String, reason: String }`, display
     `{key}: troll port lookup failed ({reason}); run troll env hermes-agent-rs or set {key}`.
     Reasons contain only category, known key and exit status. Exclude raw stdout and stderr. Preserve explicit port 0.
  5. Make `BindConfig::from_env` resolve both keys with `?`. Make startup report actual socket addresses as it does now.
     Keep `env_or_troll` for optional callers, logging a lookup error with the same scrubbed text.
     Keep `from_lookup` pure and `ephemeral` unchanged.
- Accept `cargo test -p hermes-daemon config::tests` passes. An injected failed registry never yields an ephemeral bind.
- If troll is absent, ordinary foreground startup still prints the chosen bound addresses. Explicit per-key values win.

### I05 · Wire port doctor checks · S

- Files `crates/hermes-cli/src/main.rs` existing. Edit `doctor_checks` and add private `doctor_port_check`.
- Read first `DoctorCheck`, `DoctorVerdict`, `doctor_print_checks`, `dashboard_bind_env`,
  daemon `config::resolve_port`, and upstream `hermes_cli/doctor.py` `run_doctor`.
- Tests first. Add `doctor_port_reports_invalid_and_registry_failure` with loopback 10001, `0.0.0.0:10001`,
  missing tool and a failed registry. Expect PASS, FAIL, SKIP and FAIL. No port check exists before this change.
- Do
  1. Add `fn doctor_port_check(key: &'static str, result: hermes_daemon::DaemonResult<
     (Option<String>, hermes_daemon::config::PortSource)>) -> DoctorCheck`.
  2. Append checks named `PORT_GATEWAY`, `PORT_DASHBOARD` and `PORT_TUI_WS` to `doctor_checks`. PASS for concrete
     validated loopback, with its resolved address and source. SKIP for port 0 with `ephemeral port`. FAIL for typed errors.
  3. Use `invalid or non-loopback bind; set a loopback address or port` for invalid values. Use the scrubbed registry
     error as-is. Perform no bind and no network probe. `doctor --fix` never rewrites port configuration.
- Accept `cargo test -p hermes-cli doctor_port`. A fresh local profile remains successful when the only new rows are SKIP.
- If the machine has a broken troll lease, unit fixtures call the helper with inputs and never depend on the host registry.

### I06 · Define service identity and renderers · M · **STRONG**

- Files `crates/hermes-installer/src/units.rs` existing. Add native renderers beside `render_systemd_user_unit` and
  `render_launchd_plist`. Preserve public renderer behavior and golden fixtures.
- Read first `ServiceSpec::validate`, `systemd_token`, `xml_escape`, upstream `gateway.py` `generate_systemd_unit`
  and `user_systemd_unit_dir`, and `gateway_launchd.py` `generate_launchd_plist`.
- Tests first. Add `native_units_use_one_gateway_and_one_tui_exec` and `native_units_treat_paths_as_data`.
  Use `/tmp/Hermes %h $X & tools` and a newline path. Assert literal systemd escapes, escaped XML and newline refusal.
  Existing methods expand systemd specifiers and launchd sources a shell file.
- Do
  1. Add `pub struct NativeServices { pub exec: PathBuf, pub home: PathBuf, pub gateway: SocketAddr,
     pub dashboard: SocketAddr, pub tui: SocketAddr }` with Clone, Debug, PartialEq, Eq, Serialize, Deserialize.
     Add `pub fn native_service_files(spec: &NativeServices, platform: ServicePlatform)
     -> InstallerResult<BTreeMap<String, String>>`, `pub enum ServicePlatform { Systemd, Launchd }`.
     Derive Clone and Copy on the enum.
  2. Require absolute UTF-8 paths without controls and three distinct, nonzero loopback sockets. Use working directory
     `home`, direct exec of `exec`, args `gateway run` or `tui-gateway`. Set `HERMES_HOME`,
     `HERMES_SUPERVISED_CHILD=1`, `PORT_GATEWAY`, `PORT_DASHBOARD`, `PORT_TUI_WS`.
  3. Systemd files are `hermes-rs-gateway.service`, `hermes-rs-dashboard.socket`, `hermes-rs-tui-gateway.service`.
     Use `Type=simple`, `Restart=always`, `RestartSec=5`, `KillMode=mixed`, `KillSignal=SIGTERM`,
     `TimeoutStopSec=90`, journal output and `WantedBy=default.target`. Gateway `Requires=` and `After=` the socket.
     Socket has `ListenStream=<dashboard SocketAddr>`, `FileDescriptorName=dashboard`,
     `Service=hermes-rs-gateway.service`, `Accept=no`, `WantedBy=sockets.target`.
  4. Quote whole systemd tokens with the existing backslash/quote escape pattern. Escape `%` as `%%` where systemd expands
     specifiers and use the `:` ExecStart prefix to disable environment substitution. Quote entire `NAME=value` tokens.
  5. Launchd files are `ai.hermes-rs.gateway.plist` and `ai.hermes-rs.tui-gateway.plist`. Use XML-escaped direct
     `ProgramArguments`, `EnvironmentVariables`, `RunAtLoad=true`, `KeepAlive/SuccessfulExit=false`,
     `ThrottleInterval=5`, `ExitTimeOut=90`, stdout/stderr under `<home>/logs/<label>.{log,error.log}`.
     The gateway job owns both listeners on macOS. Generate no shell wrapper or `EnvironmentFile`.
- Accept `cargo test -p hermes-installer units::tests` passes with existing golden fixtures.
- If a path cannot be represented without loss, return `InvalidSpec`.

### I06a · Adopt the dashboard socket from systemd · M · **STRONG**

- Files `crates/hermes-daemon/src/serve.rs` existing. Edit `serve_daemon_with` and add private listener helpers.
- Read first `serve_daemon_with`, `PidLock::publish_record`, `dashboard_router`, and upstream
  `gateway.py` `generate_systemd_unit`. Python has no equivalent shared dashboard listener.
- Tests first. Add `dashboard_listener_inherits_listening_loopback_fd` with an owned local listener descriptor and
  `dashboard_listener_refuses_wrong_address_or_socket_type` with a different local address and a UDP socket. Today
  the daemon always binds again and fails with address already in use for the first case.
- Do
  1. Add `async fn dashboard_listener(expected: SocketAddr) -> DaemonResult<tokio::net::TcpListener>`.
     No activation env means ordinary bind. Linux accepts one descriptor only when `LISTEN_PID` is this process,
     `LISTEN_FDS=1`, `LISTEN_FDNAMES=dashboard`. If the PID is this process and metadata is invalid, refuse startup.
  2. Validate fd 3 with `getsockopt(SO_TYPE, SO_ACCEPTCONN)` and local address against `expected`. Require a listening
     loopback TCP socket at that exact address. Wrap once in `OwnedFd`, set close-on-exec and nonblocking, convert
     through std TCP listener to Tokio. Test a private helper via owned descriptors and injected metadata.
  3. Call the helper in place of the dashboard bind. Preserve shared state, post-bind PID publication, shutdown watcher,
     and `DaemonError::Bind` listener label `dashboard`.
- Accept `cargo test -p hermes-daemon dashboard_listener` passes on Linux. Other platforms keep the ordinary bind.
- If the inherited socket differs from configuration, report both addresses and refuse startup.

### I06b · Guard ownership of installed service definitions · M · **STRONG**

- Files `crates/hermes-installer/src/service_files.rs` new, `crates/hermes-installer/src/lib.rs` existing.
- Read first `units::native_service_files`, `transport::sha256_hex`, `install::write_receipt`,
  upstream `gateway.py` `_systemd_unit_belongs_to_current_home` and `gateway_launchd.py` `launchd_uninstall`.
- Tests first. Add `service_files_refuse_unowned_or_modified_unit_even_with_force`, `service_files_refuse_foreign_home`,
  and `service_files_recover_matching_partial_install`. Foreign, modified, or symlinked files survive. A matching
  pending publication can resume. Existing renderers cannot track ownership.
- Do
  1. Add `pub struct ServiceFiles` with `pub fn lock(dir: &Path, platform: ServicePlatform)
     -> InstallerResult<Self>`. Lock `.hermes-rs-services.lock` exclusively with std File locks. Report contention.
     Do not unlink lock files. Add read-only `inspect_service_files(dir: &Path, platform: ServicePlatform)
     -> InstallerResult<Option<NativeServices>>`. Both parse `.hermes-rs-services.json`.
  2. Receipt JSON is `{"schema":1,"spec":<NativeServices>,"files":{"<fixed name>":"<sha256>"}}` with optional
     `pending` of the same spec/files shape. Accept exact platform filenames and ordinary files in the canonical user
     unit directory. Check hashes of all present managed files. A fixed-name file without a receipt is a conflict,
     including in status. No receipt and no fixed-name files means absent. Reject foreign files even with force.
  3. Expose `ServiceFiles::install(&self, spec: &NativeServices, force: bool) -> InstallerResult<()>` and
     `ServiceFiles::remove(&self, spec: &NativeServices) -> InstallerResult<()>`. Require matching canonical home
     and stable exec identity on repair/remove. A receipt with missing files is visible as incomplete and repairable.
  4. Preflight all paths. Record pending hashes with an exclusive same-directory temp and rename. Publish each unit
     the same way, then finalize the receipt. Identical retry accepts old/new hashes or missing files.
     Other requests error with `finish the interrupted gateway install`. Remove verified definitions then the receipt.
     Removal of absent owned files is idempotent. Remove no directories.
  5. Backend calls install before reload and removes files only after successful stop/unregister.
- Accept `cargo test -p hermes-installer service_files` passes for interrupted install, tampering and repeat removal.
- If a manager fails after publication, keep the receipt so the next invocation can retry.

### I06c · Run bounded service manager commands · S

- Files `crates/hermes-installer/src/service_manager.rs` new, `crates/hermes-installer/src/lib.rs`,
  `crates/hermes-installer/Cargo.toml` and `Cargo.lock` existing.
- Read first CLI `cli_tails_b::wait_child_bounded`, installer `InstallerError` and upstream `gateway.py`
  `get_systemd_linger_status`.
- Tests first. Add `manager_missing_tool_reports_command_only`, `manager_capture_rejects_oversized_stdout` with
  a nonexistent tempfile path and a 65537-byte capture fixture. No bounded command seam exists today.
- Do
  1. Define `pub trait Manager { fn run(&self, program: &str, args: &[&str], timeout: Duration)
     -> InstallerResult<ManagerOutput>; }`, `pub struct ManagerOutput { pub code: i32, pub stdout: String }`, and
     `pub struct ProcessManager`. Add direct `tempfile = 3.27.0`, already a dev dependency. Export the module.
  2. Run a direct command with closed stdin, null stderr and anonymous temporary stdout file. Poll try_wait. At
     timeout kill and reap only this child. Seek to start and read at most 65537 bytes. Refuse above 64 KiB.
     Report spawn, timeout and reaping failures with the command name only. Decode status display lossily.
  3. Define `pub enum ServiceAction { Install { force: bool, start_now: bool }, Start, Stop, Restart, Status, Uninstall }`
     and `pub struct ServiceStatus { pub name: String, pub installed: bool, pub enabled: Option<bool>,
     pub running: bool, pub pid: Option<u32>, pub detail: String }`.
- Accept `cargo test -p hermes-installer service_manager` passes. Backend tests inject this trait.
- If a subprocess exits with no status code, report a manager error.

### I07 · Manage Linux user units and linger · M

- Files `crates/hermes-installer/src/service_systemd.rs` new and `crates/hermes-installer/src/lib.rs` existing.
- Read first `ServiceFiles::install`, `ServiceFiles::remove`; upstream `hermes_cli/gateway.py` `user_systemd_unit_dir`,
  `systemd_install`, `systemd_uninstall`, `systemd_status`, `get_systemd_linger_status`, `_ensure_linger_enabled`.
- Tests first. In the backend add `systemd_install_enables_linger_before_autostart`,
  `systemd_missing_bus_and_denied_linger_are_actionable`, `systemd_uninstall_disables_before_remove`.
  A scripted runner records argv, returns fake Linger=no/yes and exposes foreign FragmentPath. No manager exists today.
- Do
  1. Implement and export `pub fn systemd(manager: &dyn Manager, dir: &Path, uid: u32, spec: &NativeServices,
     action: ServiceAction) -> InstallerResult<Vec<ServiceStatus>>`. Use `systemctl --user --no-pager show UNIT` with
     `--property=LoadState,UnitFileState,ActiveState,SubState,MainPID,FragmentPath`. Parse known keys, never overall prose.
     Require valid manager responses and expected FragmentPath before controlling any installed unit. File absence plus
     `LoadState=not-found` means uninstalled. Masked or foreign units refuse mutation.
  2. Install runs `loginctl show-user UID --property=Linger --value` (10 s). Parse yes/true/1 and no/false/0.
     For off, run `loginctl enable-linger UID` and recheck. Permission denial reports
     `Linger is disabled. Run loginctl enable-linger <uid> and retry gateway install.` Use no sudo.
     Publish owned files under the lock, `daemon-reload`, then `enable` all three definitions. Start when requested.
  3. Start the dashboard socket before the gateway and TUI. Stop all three in one systemctl transaction to prevent
     socket reactivation of the exiting gateway. Restart both
     processes with the existing socket left open. Uninstall stops, disables, verifies inactive, removes owned files
     and reloads. Retain lingering because other user units may rely on it. Use 10 s for queries, 100 s for actions.
  4. Report socket `ActiveState=active` with no PID and service `ActiveState=active` with positive MainPID.
     Include `Linger=yes|no|unknown` in the gateway detail and `SubState` in status detail.
- Accept `cargo test -p hermes-installer service_systemd` passes without a real user bus.
- If the bus is unavailable, report `systemd user manager unavailable; run gateway run in the foreground`.
  On force reinstall with changed socket settings, stop the old group before reload and restore it if publication fails.

### I08 · Manage macOS LaunchAgents · M

- Files `crates/hermes-installer/src/service_launchd.rs` new, `crates/hermes-installer/src/lib.rs` existing.
- Read first `native_service_files`, `ServiceFiles`, `ServiceStatus`, and upstream `gateway_launchd.py`
  `_probe_launchd_domain_for_label`, `launchd_install`, `launchd_uninstall`, `launchd_status`.
- Tests first. Add `launchd_loaded_without_pid_is_stopped`, `launchd_probe_falls_back_to_user_domain` and
  `launchd_bootout_failure_keeps_plist` in the backend with synthetic print output, exit 113, and command failure.
  No launchctl adapter exists today.
- Do
  1. Implement and export `pub fn launchd(manager: &dyn Manager, dir: &Path, uid: u32, spec: &NativeServices,
     action: ServiceAction) -> InstallerResult<Vec<ServiceStatus>>`. Probe `launchctl print gui/UID/LABEL` then
     `user/UID/LABEL`, 5 s each. Treat exit 113 as missing. On another failure, check the domain itself. Propagate
     failed commands when neither domain can be queried. Prefer GUI for new registrations when available.
  2. On successful print, require a matching plist `path =` before mutation. Parse a positive `pid =` and the
     top-level `state =` fields. Read `print-disabled DOMAIN` for explicit disable flags and avoid guessing enabled state.
  3. Install validates existing jobs before file changes. Create `<home>/logs`, publish both plists under the receipt
     lock, enable on first install, and `bootstrap DOMAIN PLIST` for start-now. With no-start leave valid plists
     for next login. Leave active unchanged definitions alone. On force replacement boot out before writing.
  4. Start bootstraps missing labels or kickstarts registered but stopped jobs in their domain. Stop bootouts
     gateway then TUI with 90 s timeout. Restart bootouts then bootstraps. Start TUI before gateway. Uninstall removes
     plists only when bootout succeeds or a follow-up print confirms absence. Report `✓ Service uninstalled`.
  5. Status distinguishes no files, files without registration, registered but stopped, and a positive running PID.
     Show `✗ Gateway service is not loaded` for an existing plist lacking a job, plus the next `gateway start` command.
- Accept `cargo test -p hermes-installer service_launchd` passes with scripted commands.
- If a domain refuses registration, keep both definitions and surface the error. Avoid falling back to an untracked daemon.

### I09 · Report Windows service and foreground status · M

- Files `crates/hermes-installer/src/service_windows.rs` new and `crates/hermes-installer/src/lib.rs` existing.
- Read first `service_manager::Manager`, `units::WindowsServiceDefinition` and upstream `gateway_windows.py`
  `get_task_name`, `_startup_dir`, `query_task_status`, `is_installed`, `status`.
- Tests first. Add `windows_status_prefers_scheduled_task_to_login_item`, `windows_status_reports_no_gateway_process`,
  `windows_status_query_failure_is_unknown`. Use fake query output, temporary VBS/CMD paths, PID 42 and unavailable query.
  No Windows status handler exists today. Keep parsing tests runnable on Unix.
- Do
  1. Export `pub struct WindowsStatus { pub lines: Vec<String>, pub registration_known: bool }` and
     `pub fn windows_status(manager: &dyn Manager, startup_dir: &Path, home: &Path, pid: Option<u32>,
     deep: bool) -> WindowsStatus`. Scope to the root gateway. Python uses `Hermes_Gateway`, with
     suffixes only for separate profile services. Recognize the upstream root registration.
  2. Run `schtasks.exe /Query /FO CSV /NH` (10 s). An exact first CSV column `"\Hermes_Gateway"`
     or `"Hermes_Gateway"` identifies the registered task. On query error print
     `✗ Windows service registration unavailable` and return `registration_known=false` with the PID observation.
     If present, run `/Query /TN Hermes_Gateway /V /FO LIST`; case-fold the keys `Status`, `Last Run Time`,
     `Last Run Result`, `Last Result`. Display those fields only. Use the latter as alias. Unknown locales can omit details.
  3. If task absent, check only ordinary files `Hermes_Gateway.vbs` or legacy `.cmd` in Startup.
     Print upstream `✓ Scheduled Task registered: Hermes_Gateway`, `✓ Windows login item installed: <path>`
     or `✗ Gateway service not installed`. A detected registration is reported separately from runtime ownership.
     If a registered task's expected plain native-install launcher path is absent, report
     `✗ Auto-start at sign-in cannot start the gateway: launcher missing` when its command identifies that path.
  4. Print `✓ Gateway process running (PID: <pid>)` for a supplied verified PID and
     `✗ No gateway process detected` otherwise. For deep status print task name, task script
     `<home>/gateway-service/Hermes_Gateway.cmd` and Startup path. Read no launcher contents.
  5. Do not call the existing SCM creation seam. The foreground CLI cannot run as a native SCM service entry point.
- Accept `cargo test -p hermes-installer service_windows` passes on all matrix systems.
- If no task tooling is available, call out unavailable registration status and retain the separate process observation.

### I10 · Wire service verbs into the CLI · M

- Files `crates/hermes-cli/src/main.rs`, `crates/hermes-cli/Cargo.toml`, `Cargo.lock` existing,
  `crates/hermes-cli/src/native_service.rs` new. Add the path dependency `hermes-installer` at its existing 0.1.0.
- Read first `GatewayCommand`, `gateway_refusal_reason`, `run_gateway_cmd`, `gateway_start`, `gateway_stop`,
  `cli_command_paths`, manager `ServiceAction`, and upstream `gateway.py` `gateway_command` and `_service_call`.
- Tests first. Extend `gateway_refusal_covers_unbacked_verbs_only`. Add `gateway_service_verbs_parse` for install with
  `--force --no-start` and status with `--deep`. Add `native_service_action_uses_no_fallback_on_manager_failure` in
  the new module with failed installed status. Today these flags and dispatch paths are absent.
- Do
  1. Add `Install { force: bool, no_start: bool }`, `ServiceStatus { deep: bool }` and `Status { deep: bool }`
     with clap long fields. Use `--no-start-now` as an alias for `--no-start`. Keep `Uninstall`. Remove only the three
     corresponding refusal arms and refresh help. Bare gateway or `run` still run foreground.
  2. New module exposes `pub(crate) fn service_command(paths: &EffectivePaths, exe: &Path, action: ServiceAction,
     deep: bool) -> Result<bool, String>`. Return true when handled. False permits existing Linux foreground-PID
     status or detached lifecycle only after proving absence of an owned definition. Install/uninstall/service-status
     never require a fallback.
  3. Resolve Linux units under `$XDG_CONFIG_HOME/systemd/user` if absolute and nonempty, else `$HOME/.config/systemd/user`.
     macOS units under `$HOME/Library/LaunchAgents`. Obtain numeric UID with `id -u` (5 s) parsed as u32.
     Use the existing effective root with Python-live guard. If the receipt exists, use its saved specs and require
     matching canonical home. On install resolve and validate ports via I04, falling back to managed defaults only
     for absent troll. Use `current_exe()` initially. I13 will pass the stable launcher for an installed release.
  4. Route status to the manager with `service-status` showing an explicit absent row. Format each row as
     `<name>: installed=<yes|no> enabled=<yes|no|unknown> running=<yes|no> [pid=<pid>]` with optional detail.
     On Windows use Startup under `APPDATA` or `USERPROFILE/AppData/Roaming`. For the verified PID require the
     root record, a matching readable creation time, matching recorded root and argv, and a matching native image
     from `proc_exe`. Print Windows status lines even if enumeration failed. Return 1 when registration is unknown.
     Observe only. Keep manager-status lifecycle mutation on Unix.
  5. Linux without a service keeps existing PID lifecycle. macOS and Windows without a managed start path report
     `Run hermes-agent gateway run in the foreground`. On Windows installs and uninstalls of services return
     `Windows service management is unavailable; use gateway service-status to inspect registration`.
     Manager errors print one line and return 1. Never launch detached after a manager refused to act.
- Accept `cargo test -p hermes-cli gateway_service` and `cargo test -p hermes-cli gateway_refusal` pass.
- If a Unix user owns a different Hermes root in these service names, refuse change and report the owning root.

### I10a · Verify service state in doctor · S

- Files `crates/hermes-cli/src/main.rs` and `crates/hermes-cli/src/native_service.rs` existing.
- Read first `doctor_checks`, `doctor_print_checks`, `service_command`; upstream `doctor.py` `run_doctor`
  and `gateway.py` `get_systemd_linger_status`.
- Tests first. Add `doctor_service_reports_disabled_linger_and_stopped_service` with fake owned service rows,
  one uninstalled, one disabled linger, one stopped, and one unknown backend error. Today doctor has no service row.
- Do
  1. Refactor read-only manager calls into `pub(crate) fn service_checks(paths: &EffectivePaths)
     -> Vec<DoctorCheck>` in the new module. Append these to `doctor_checks`.
  2. Add rows `autostart` and, on Linux with an installed service, `systemd_linger`. SKIP on a fresh uninstalled
     system, PASS for installed enabled running, FAIL for stale or unreadable definitions, manager error, disabled
     linger, or enabled and stopped service. Windows status is observational. Explicit unknown is SKIP.
  3. Include the appropriate `gateway service-status --deep`, `gateway start`, or `loginctl enable-linger <uid>`
     action in the failing detail. Neither doctor mode changes service files, registrations or user sessions.
- Accept `cargo test -p hermes-cli doctor_service` passes with all check verdicts.
- If provider configuration prevents TUI startup, name the stopped component and retain the existing model doctor check.

### I11 · Validate native bundle entries · M · **STRONG**

- Files `crates/hermes-installer/src/extract.rs`, `crates/hermes-installer/src/lib.rs` existing and
  `crates/hermes-installer/src/native_bundle.rs` new.
- Read first `validate_entry_name`, `check_entry_size`, `extract_zip_safely`, `write_bundle_zip`, `InstallPlan`,
  `BundleManifest::parse_json`, and upstream `scripts/install.sh` `stage_products`.
- Tests first. Add `archive_rejects_windows_aliases_and_duplicate_entries` in extract tests with `bin/tool:ads`,
  `bin/CON.txt`, `bin/main`, `bin/Main` and `bin/tool.`. Add `native_bundle_rejects_extra_or_foreign_payload`
  and `native_bundle_verifies_release_metadata` in the new module. Existing extraction and layout checks do not
  enforce the native allowlist or version/target.
- Do
  1. Before any join, split on literal `/`. Refuse empty, dot, dot-dot, components with colon, trailing space/dot,
     Windows device stems `CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9` including extensions.
     Reject case-insensitive duplicates and file-directory collisions before extraction. Preserve existing size caps.
     Enforce actual streamed limits with `take(advertised_size + 1)` and reject short and long reads.
  2. Expose `pub struct ReleaseMeta { pub schema: u32, pub version: String, pub target: String }` and
     `pub fn verify_native_bundle(root: &Path, expected_version: Option<&str>, target: &str)
     -> InstallerResult<ReleaseMeta>`. Schema is 1. Version is three decimal components of u64, no leading zeros
     except 0 and no whitespace. Add `pub fn valid_release_version(version: &str) -> bool`.
  3. Native files are exactly `bin/hermes-agent[.exe]`, `bin/hermes-launcher[.exe]`, `lib/.keep`,
     `share/LICENSE`, `share/release.json`, `share/manifest.json`. Windows uses .exe on both. Metadata JSON is
     `{"schema":1,"version":"0.19.37","target":"x86_64-unknown-linux-gnu"}`. Manifest lists all files except itself.
     Validate the file set, ordinary directories/files, sizes and hashes. Require executable mode on Unix binaries.
  4. Reject unexpected target or requested version before any activation. Never run a staged binary to identify it.
- Accept `cargo test -p hermes-installer` passes including existing zip-slip, manifest and staged install tests.
- If manifest verification treats its own file as extra, compare the explicit expected set and verify each named entry.

### I11a · Stage an owned immutable release · M · **STRONG**

- Files `crates/hermes-installer/src/managed.rs` new and `crates/hermes-installer/src/lib.rs` existing.
- Read first `install::install`, `install::write_receipt`, `transport::HttpTransport`, `verify_native_bundle`,
  upstream `pm/install.py` `_publish_entry` and `_install`.
- Tests first. Add `managed_stage_refuses_foreign_or_overlapping_prefix`, `managed_stage_does_not_publish_bad_bundle`,
  `managed_stage_reuses_verified_generation`, and `managed_stage_lock_excludes_second_writer`. Use temp roots,
  a bad checksum, an existing user file, same digest twice and a held lock. There is no owned prefix today.
- Do
  1. Expose `pub struct ManagedInstall`, `pub struct Generation { pub version: String, pub sha256: String }`
     (Clone, Debug, PartialEq, Eq, Serialize, Deserialize), and `ManagedInstall::lock(prefix: &Path, data_root: &Path)
     -> InstallerResult<Self>`. Canonicalize existing ancestors. Refuse overlap in either direction, links or Windows
     reparse points below the canonical prefix. Refuse non-absolute prefixes and filesystem roots.
  2. Only initialize a newly created or empty prefix. Store `owner.json` as `{"schema":1,"owner":"hermes-agent-rs"}`,
     installed through same-directory exclusive temp and rename. Use persistent `.install.lock` with std
     `File::try_lock`. Under lock recheck paths and marker. Keep prefix private on creation (Unix 0700).
  3. Add `ManagedInstall::stage(&self, bytes: Vec<u8>, sha256: &str, version: Option<&str>, target: &str,
     now: i64) -> InstallerResult<Generation>`. Reuse the installer's `tempfile` dependency from I06c.
     Create an exclusive temporary directory inside prefix. Call `install::install` with target `payload`,
     backup `backup`, receipt `receipt.json` inside that private staging directory. Inject an owned byte transport.
     Move bytes into the injected transport without cloning the bundle, using a RefCell holding the one response.
  4. Validate payload with `verify_native_bundle`. Write stable generation name `<version>-<lowercase sha256>`.
     Publish the private directory by rename to `<prefix>/releases/<generation>` with `payload` and `receipt.json`.
     For an existing generation verify marker, receipt, and exact file hashes and reuse. Never overwrite it.
  5. Expose `pub fn launcher_path(prefix: &Path) -> PathBuf` for `<prefix>/bin/hermes-agent[.exe]` and
     `pub fn generation_path(prefix: &Path, generation: &Generation) -> InstallerResult<PathBuf>`.
     Validate both version and lowercase digest before deriving any path.
- Accept `cargo test -p hermes-installer managed_stage` passes. Original `tests/flow.rs` expectations stay valid.
- If publication fails, only the new temporary directory is discarded. Leave any existing payload untouched.

### I11b · Select and launch an installed release · M · **STRONG**

- Files `crates/hermes-installer/src/managed.rs` existing and
  `crates/hermes-installer/src/bin/hermes-launcher.rs` new.
- Read first `ManagedInstall::stage`, `generation_path`, `launcher_path`, `install::write_receipt`, and upstream
  `pm/install.py` `_commit_selection` and `_settle`.
- Tests first. Add `managed_selection_activates_and_swaps_back`, `managed_selection_survives_invalid_candidate`,
  `managed_selection_rejects_traversal_and_wrong_launcher`. Use two fake valid payloads, one modified candidate,
  and forged selection metadata. Today no selector or stable launcher exists.
- Do
  1. Add `pub struct Selection { pub schema: u32, pub current: Generation, pub previous: Option<Generation> }`.
     File is `<prefix>/selection.json`, max 4096 bytes, schema 1. Expose
     `pub fn read_selection(prefix: &Path) -> InstallerResult<Option<Selection>>` and
     `pub fn managed_prefix(exe: &Path) -> InstallerResult<Option<PathBuf>>`. Recognize exact
     `releases/<generation>/payload/bin/hermes-agent[.exe]` with matching owner and validated generation receipt.
     A malformed managed tree is an error. An executable outside that layout is a source build.
  2. Implement `ManagedInstall::activate(&self, candidate: &Generation) -> InstallerResult<Selection>` and
     `ManagedInstall::rollback(&self) -> InstallerResult<Selection>`. Revalidate candidate and launcher ownership.
     First install copies verified launcher bytes once. Preserve its digest in `launcher.sha256`; validate on retry.
     For later activations leave the stable launcher in place. Publish selection last with
     same-directory exclusive temp, sync and atomic rename. On Unix also sync the parent directory.
  3. Repeat activation of the current generation keeps the previous pointer. New activation stores old current as
     previous. Rollback swaps current and previous. Missing previous errors with `no previous managed release`.
     Selection and payloads contain no user data. Retain old generations until uninstall.
  4. Launcher derives prefix from its own path. Validate owner, selection, exact generation directory and ordinary
     binary path. Spawn that executable with unchanged `args_os`, environment and standard handles.
     Unix uses `CommandExt::exec` so systemd's PID and socket descriptor survive. Windows waits and propagates exit code.
     Report `Hermes installed release is unavailable: <reason>` and exit 1 for invalid metadata or missing image.
- Accept `cargo test -p hermes-installer managed_selection` and `cargo check -p hermes-installer --bins` pass.
- If interrupted after staging, the previous selection still boots. Recovery only activates a fully validated generation.

### I12 · Fetch verified release bundles · M · **STRONG**

- Files `crates/hermes-installer/src/release.rs` new, `crates/hermes-installer/src/lib.rs`,
  `crates/hermes-installer/Cargo.toml`, and `Cargo.lock` existing.
- Read first `transport::{HttpTransport, sha256_hex}`, `manifest::is_sha256_hex`, `native_bundle::valid_release_version`,
  CLI `run_update_check`, upstream `scripts/install.sh` `fetch_release`, `hermes_cli/update_cmd.py` `_cmd_update_check`.
- Tests first. Add `release_selects_exact_target_and_checksum`, `release_rejects_duplicate_asset_and_untrusted_url`,
  `release_rejects_oversized_and_partial_body`. Use fake release JSON and status/chunk outcomes and no real HTTP.
  Today the crate has only an injected synchronous getter and a SHA-256 helper.
- Do
  1. Add direct `reqwest = 0.13.5` with default features off and `rustls`, already used by the CLI. Export
     `pub struct ReleaseOffer { pub version: String, pub asset_name: String, pub bundle_url: reqwest::Url,
     pub sums_url: reqwest::Url }`, `pub fn native_target() -> InstallerResult<&'static str>`.
     Define `pub const SUPPORTED_TARGETS: [&str; 4]` with `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`,
     `x86_64-apple-darwin`,
     `x86_64-pc-windows-msvc`. Classify using target OS, arch and environment. Unsupported targets give the list.
  2. Implement `pub async fn latest_release(target: &str) -> InstallerResult<ReleaseOffer>` and
     `pub async fn fetch_bundle(offer: &ReleaseOffer) -> InstallerResult<(Vec<u8>, String)>`.
     GET `https://api.github.com/repos/michelabboud/hermes-agent-rs/releases/latest` with User-Agent `hermes-agent-rs`.
     Parse `{"tag_name":"checkpoint/<version>","draft":false,"prerelease":false,
     "assets":[{"name":"<name>","browser_download_url":"<https URL>"}]}`. Reject a draft/prerelease/tag mismatch,
     missing or duplicate asset. Match `hermes-agent-rs-<version>-<target>.zip` and `SHA256SUMS` exactly.
  3. Start objects at the fixed HTTPS GitHub repository release route with expected final filename. Redirect at most
     five times to HTTPS on `github.com`, `api.github.com`, `release-assets.githubusercontent.com` or
     `objects.githubusercontent.com`. Reject userinfo, explicit ports and fragments. Do not pass tokens or cookies.
  4. Cap metadata at 1 MiB, SHA256SUMS at 64 KiB, archive at 512 MiB. Gate advertised length and actual streamed chunks.
     Set 10 s connect and 180 s total. Reject any unsuccessful HTTP status. Sanitize failures to source host, status
     and category; omit response body, URL query and redirect target.
  5. Require exactly one matching line `<64 hex>  <asset_name>` in SHA256SUMS. Compute archive SHA-256 before
     returning bytes and digest. Use checksum over archive bytes as I11a's expected hash. Recheck local bundle size
     while reading in I13. The trust root is the authenticated GitHub Release and its published checksums.
- Accept `cargo test -p hermes-installer release::tests` passes without external services.
- If GitHub reports no published stable release, report `no published native release`, never query source tags.

### I13 · Wire release install and update flags · M

- Files `crates/hermes-cli/src/main.rs`, `crates/hermes-cli/src/native_service.rs` existing and
  `crates/hermes-cli/src/native_install.rs` new. Implement command routing and install/update selection.
- Read first `Command::Update` dispatch in `main`, `UpdateArgs`, `run_update`, `update_exit_code`,
  `ManagedInstall::activate`, `ManagedInstall::rollback`, and upstream `_cmd_update_check`, `_roll_back_broken_update`.
- Tests first. In the new module add `managed_update_decision_refuses_implicit_downgrade` for current/equal/later/older
  releases. Add `install_and_rollback_parse` beside `update_subcommand_parses_check_background_and_restart` for
  missing paired args, check plus rollback conflict, and successful explicit rollback. Existing CLI refuses both changes.
- Do
  1. Add `Install(InstallArgs)` with `bundle: PathBuf`, `sha256: String`, `prefix: Option<PathBuf>` as long args,
     and a bool `rollback` to `UpdateArgs` conflicting with `check`, `force`, `background`, `branch`, `channel`, `yes`.
     Read the local ZIP once with a 512 MiB cap and pass immutable bytes to managed stage. Resolve `EffectivePaths.root`
     using the normal Rust home diversion. Explicit install prefix is absolute. Print `Installed Hermes Agent <version>`
     and the exact `<prefix>/bin` PATH directory on success. Existing same generation is a successful retry.
  2. Add `pub(crate) async fn run_managed_update(prefix: &Path, paths: &EffectivePaths, args: &UpdateArgs)
     -> Result<(), String>`. Before entering checkout `run_update`, call `managed_prefix(current_exe)`.
     Continue the existing checkout dispatch when outside the managed layout. A source `--rollback` errors
     `rollback requires a managed native installation`. A managed prefix error never falls back to Git.
  3. Keep `--branch`, `--channel`, `--yes` unsupported for the native channel and name the flag on error.
     Managed `--background` reports `Run hermes-agent update from a terminal for a managed release`.
     Check output uses `current version: <V>`, `latest version: <V>` and existing update-available/up-to-date wording.
  4. Compare versions with `hermes_update::version::cmp_versions`. Apply only newer or equal with `--force`.
     A regular update never downgrades. Check mode never locks, fetches archive or writes. Under mutation lock re-read
     selection and re-check comparison, then stage with offered version and target. Activate and print
     `Updated Hermes Agent <old> -> <new>`. `--rollback` has no HTTP path and prints the same versions with
     `Rolled back Hermes Agent`. Use 0 success/current and 1 for refusal or operational error.
  5. Resolve stable `launcher_path` for `gateway install` from a managed executable. Existing checkout services
     keep the executable path they installed with. Use the same effective paths for service restarts and install.
- Accept `cargo test -p hermes-cli install_and_rollback_parse` and `cargo test -p hermes-cli managed_update_decision`.
- If the currently invoked executable predates selection, compare the selected version and use the stable launcher.

### I13a · Verify restarts and roll back failed updates · M · **STRONG**

- Files `crates/hermes-cli/src/native_install.rs`, `crates/hermes-cli/src/native_service.rs` and
  `crates/hermes-installer/src/managed.rs` existing.
- Read first `run_managed_update`, `service_command`, `ManagedInstall::activate`, `ManagedInstall::rollback`,
  `wait_gateway_ready`, upstream `update_cmd.py` `_pause_gateways_for_update` and `_roll_back_broken_update`.
- Tests first. Add `managed_update_restarts_running_owned_units_and_checks_version` and
  `managed_restart_failure_reselects_original_without_touching_unmanaged_service`. Fake manager and health seams
  report a stale version, wrong owner, a stopped job and HTTP OK for the old release after recovery.
  I13 changes the selection alone, so current managed services stay on their old binaries.
- Do
  1. Add `pub(crate) fn owned_service_snapshot(prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String>`.
     Snapshot contains receipt spec and running service names. Require exact stable launcher identity. Inspect the
     recorded home even if the update command was launched under a different profile. Never restart an unrelated unit.
  2. Add `pub(crate) async fn restart_owned_services(snapshot: &OwnedServiceSnapshot, expected: &str)
     -> Result<(), String>`. Restart only the components active in the snapshot, leaving the dashboard socket open on
     Linux. Read each manager's current definition before actions. When gateway was active, poll loopback
     `GET /health` for up to 30 s, 250 ms interval, with 1 s request timeout, no proxy, no redirects and bounded body.
     Require 200, `status=ok`, platform `hermes-agent` and exact version. For active TUI require active manager PID and
     a successful connect to the captured TUI socket. Keep stopped services stopped.
  3. From I13, capture snapshot before activation or explicit rollback while holding the install lock. After selecting,
     restart and verify before printing success. On failure, reselect the exact prior selection and restart the original
     running set. Expose `ManagedInstall::restore_selection(&self, original: &Selection) -> InstallerResult<()>`
     using the same locked verification and atomic write. Preserve both failure reasons if recovery also fails.
  4. With no running managed units, report `Restart any foreground Hermes processes to use <version>`.
     Windows uses this path. A health failure prints `Update failed; restored Hermes Agent <version>` only after recovery.
- Accept `cargo test -p hermes-cli managed_update_restarts` and `cargo test -p hermes-cli managed_restart_failure`.
- If update is interrupted after selection changes, next boot uses the complete selected release. Explicit rollback
  remains usable. No state/config migration is part of this transaction.

### I13b · Report native release availability in dashboard · M

- Files `crates/hermes-daemon/src/dashboard_api_ops2.rs`, `crates/hermes-daemon/src/dashboard_api.rs`,
  `crates/hermes-daemon/Cargo.toml` and `Cargo.lock` existing. Add path dependency `hermes-installer` 0.1.0.
- Read first `check_update_value`, `check_hermes_update`, `update_hermes`, `status_json`, I12 `latest_release`,
  upstream `update_cmd.py` `_cmd_update_check`.
- Tests first. Add `native_update_check_value_keeps_dashboard_schema` to ops2 tests with fake offers and connection error.
  Expect native install method, actual versions, no commits and CLI command. The current helper always reports git.
- Do
  1. Test `managed_prefix(current_exe)` before Git work. On valid managed install use selected `current.version` and
     I12's metadata. Keep existing response keys. Set `install_method="release"`, `can_apply=false`,
     `update_command="hermes-agent update"`, `latest_version` and `source_version` to offered version,
     `behind=null`, `commits=[]`. Set availability and ahead flags by version comparison. Failed offer gives null
     versions and `Couldn't reach the update source.`. Invalid managed metadata avoids Git and reports repair.
  2. For managed release `POST /api/hermes/update` return existing 409 conflict shape with
     `reason="update_not_available"` and detail `Run hermes-agent update from a terminal for a managed release`.
     Update `status_json.can_update_hermes` to false for managed or invalid managed custody.
  3. Keep request authentication, action status and source checkout behavior. Do not spawn an updater in the
     service group it needs to stop. Use no new routes.
- Accept `cargo test -p hermes-daemon native_update_check_value` and existing dashboard update tests pass.
- If executable detection fails, report availability as unknown and avoid replacement.

### I14 · Remove only managed artifacts · M · **STRONG**

- Files `crates/hermes-installer/src/managed.rs` existing and `crates/hermes-installer/src/managed_remove.rs` new.
  Declare it as a private path submodule of `managed.rs` to use the locked install state.
- Read first `ManagedInstall::lock`, `verify_native_bundle`, `InstallReceipt`, `BundleManifest::parse_json`,
  and upstream `hermes_cli/uninstall.py` `run_uninstall`, `_perform_uninstall`.
- Tests first. Add `managed_remove_preserves_data_and_extra_files`, `managed_remove_refuses_links_and_changed_bytes`
  and `managed_remove_resumes_after_missing_verified_files`. Use temp homes, a sentinel profile, an unrelated prefix
  file, tampered payload and partially deleted owned files. Expect no wholesale directory removal.
- Do
  1. Add `pub fn preview_remove(prefix: &Path, data_root: &Path) -> InstallerResult<Vec<PathBuf>>` and
     `ManagedInstall::remove(&self) -> InstallerResult<Vec<PathBuf>>`. Preview is read-only. Derive files from known
     paths, verified generation manifests and receipt. Validate kind and SHA-256. Paths returned are absolute.
  2. Require owned prefix, verify discovered generation names and receipts, refuse link/reparse crossings, preserve
     unknown names. Enumerate only `releases` entries with valid receipt and manifest pairs. Do not delete edited
     files or anything under `HERMES_HOME`. Include owned receipts, manifests, selection, launcher digest and launcher.
  3. Before removal write `remove.json` atomically with schema 1 and exact relative filenames plus SHA-256. Bound
     parsing to 1 MiB. Validate fixed path shapes on resume, accept absent entries, and recheck surviving files before
     unlink. Keep the journal until removals finish. Disallow activation and staging while removing.
  4. Remove only known empty directories with `remove_dir`. Keep `owner.json` and the persistent lock as a small
     empty-install marker for retries and reinstall. If a file is in use, report the file and keep the journal.
- Accept `cargo test -p hermes-installer managed_remove` passes including tampering and interruption cases.
- If the prefix contains extra files, keep them and report the retained prefix. Preserve shell profiles and PATH.

### I14a · Wire uninstall into the CLI · S

- Files `crates/hermes-cli/src/main.rs`, `crates/hermes-cli/src/native_install.rs`,
  `crates/hermes-cli/src/native_service.rs` existing.
- Read first `main` command dispatch, `preview_remove`, `ManagedInstall::remove`, `owned_service_snapshot`,
  `pid_lock::is_lock_active`, and upstream `uninstall.py` `run_uninstall` and `uninstall_gateway_service`.
- Tests first. Add `uninstall_requires_yes_to_mutate` with fixtures for default, `--prefix` and `--yes`.
  Use fake manager hooks to ensure unsuccessful manager removal prevents payload removal.
- Do
  1. Add top-level `Uninstall { prefix: Option<PathBuf>, yes: bool }`. Pick explicit prefix, executable's managed
     prefix, then default. With no `--yes` print the paths and `Run hermes-agent uninstall --yes to remove these files`.
     Preview never creates a lock or changes registration.
  2. With `--yes` require an existing owned prefix before taking its lock. Verify the service owns the exact
     stable launcher and uninstall that group using the recorded root. A manager failure aborts removal.
     Refuse if the relevant home still has an
     active gateway lock and tell the operator to stop it. Leave foreign services alone.
  3. On Windows refuse removal when the current executable is inside the target prefix. Describe running
     `install.ps1 -Uninstall -Prefix <prefix>` from outside it (I17a). The external helper uses this same command.
     Print `Removed Hermes Agent binaries. User data remains at <root>.` only on success.
- Accept `cargo test -p hermes-cli uninstall_requires_yes_to_mutate` passes.
- If no managed install exists, report it and preserve any source checkout.

### I14b · Check active installation in doctor · S

- Files `crates/hermes-cli/src/main.rs`, `crates/hermes-cli/src/native_install.rs` existing.
- Read first `doctor_checks`, `doctor_print_checks`, `managed_prefix`, `read_selection`, `verify_native_bundle`,
  upstream `hermes_cli/doctor.py` `run_doctor`.
- Tests first. Add `doctor_native_install_detects_missing_payload_and_rollback` with a valid selection, an absent
  executable, a bad receipt and a source-style path. Expect PASS with rollback version, FAIL, FAIL, SKIP.
- Do
  1. Expose `pub(crate) fn doctor_native_install(exe: &Path) -> DoctorCheck` from `native_install`.
     Check prefix ownership, selected generation's receipt/files, launcher digest and executable, and previous entry
     when present. Compare selection version with running `REPO_VERSION` and report a restart prompt on mismatch.
  2. Append one `native_install` row in `doctor_checks`. Report source as SKIP, invalid owned metadata or payload
     as FAIL and usable install as PASS with current and previous versions. Run read-only without HTTP.
- Accept `cargo test -p hermes-cli doctor_native_install` passes.
- If an interrupted uninstall journal exists, report `uninstall incomplete; rerun hermes-agent uninstall --yes`.

### I15 · Add cross-platform CI · S

- Files `.github/workflows/ci.yml` new. Read workspace `Cargo.toml` members and `rust-toolchain.toml` channel.
- Read first `pid_lock::pid_is_live`, `serve_daemon_with`, `install::install` and
  `gateway_health_endpoints_and_status_noise`.
- Tests first. From a clean checkout, verify the workflow path and expected three job names exist after the change.
  The path is absent before the change. Each hosted job is the platform test. Keep any existing platform skips explicit.
- Do
  1. Run on `push` and `pull_request`. Use matrix `ubuntu-24.04`, `macos-15`, `windows-2025`, fail-fast false,
     60 minute timeout and read-only `contents`. Use `actions/checkout@v4` with `persist-credentials: false`.
  2. Use the repo pin via rustup. Print `rustc -Vv` and `cargo -V`. Set `CARGO_PROFILE_DEV_DEBUG=0`,
     `CARGO_INCREMENTAL=0`, `CARGO_BUILD_JOBS=4`. Run `cargo fmt --all -- --check`,
     `cargo clippy --workspace --locked --all-targets -- -D warnings`,
     `cargo test --workspace --locked --no-fail-fast`.
  3. Run `cargo check --locked -p hermes-daemon --features systemd --all-targets` in each job, including Windows.
     Run systemd feature tests on Linux. Hosted CI can fetch locked dependencies. Produce no release in this workflow.
- Accept GitHub reports all three jobs green for one commit. Local review verifies platform selection and command syntax.
- If a baseline target fails outside these tasks, capture target, crate, symbol and first diagnostic and report the
  blocker to the coordinator. Keep the failing platform required.

### I16 · Pack native release archives · M

- Files `crates/hermes-installer/src/bin/hermes-pack-release.rs` new.
- Read first `dist::render_dist_workspace`, `write_bundle_zip`, `BundleManifest::render_json`,
  `verify_native_bundle`, upstream `scripts/install.sh` `fetch_release` and `stage_products`.
- Tests first. Add `pack_native_zip_has_expected_manifest_and_is_deterministic` in the packer with two fake
  executable files and fixed metadata. Extract and verify twice. Neither a release packer nor a native layout exists today.
- Do
  1. CLI takes exactly `VERSION TARGET AGENT_EXE LAUNCHER_EXE LICENSE OUTPUT_DIR` positional arguments.
     Validate version via I11 and exact supported target via I12's list. Output name is
     `hermes-agent-rs-<version>-<target>.zip`. Read input files with the installer single-file cap.
  2. Build the bundle entries with executable bits for the agent and launcher. Add `lib/.keep`, `share/LICENSE`,
     `share/release.json` and `share/manifest.json`. Generate sorted manifest using named entries and
     `sha256_hex`, excluding the manifest itself. Set the executable flags false for a Windows target.
  3. Use `write_bundle_zip`. Also write a same-name `.zip.sha256` file with
     `<lowercase sha256><two spaces><ZIP basename><newline>`. Use output paths opened exclusively. Report paths to stdout.
     Publish no archive when packing fails.
- Accept `cargo test -p hermes-installer --bin hermes-pack-release` passes. Output verifies via the native bundle test.
- If the workflow would use a cross-built binary, run the packer on its host and use target metadata for suffix and mode.

### I17 · Add Unix bootstrap script · M · **STRONG**

- Files `scripts/install.sh`, `scripts/tests/install-sh.sh` new.
- Read first `native_install` I13's local bundle path, `write_bundle_zip`, and upstream `scripts/install.sh`
  `check_platform`, `fetch_release`, `wire_shell_path`, `stage_gateway`.
- Tests first. `scripts/tests/install-sh.sh` runs shell syntax and fixtures for missing/duplicate sum, wrong digest,
  unsupported arch, and paths with spaces. Mock curl and use a disposable ZIP with a sentinel executable.
  Expected execution only after digest equality. No bootstrap exists today.
- Do
  1. POSIX `sh`, `set -eu`, `umask 077`. Flags are `--prefix PATH`, paired `--bundle PATH --sha256 HEX`, and
     `--help`. Default prefix is the I13 default. Use `uname -s` and `uname -m` for Linux x86_64 or macOS arm64/x86_64.
     Require curl and unzip, with `sha256sum` on Linux or `shasum -a 256` on macOS.
  2. Own a `mktemp -d` directory beneath the system temp root with exit/interrupt cleanup for that directory only.
     Download `https://github.com/michelabboud/hermes-agent-rs/releases/latest/download/SHA256SUMS` over HTTPS with
     HTTPS redirects only, connect timeout 10 s, total 180 s and max size 65536. Find one matching target archive,
     validate embedded stable version and 64 hex. Download that basename from the same latest download route with
     512 MiB cap, check actual byte count and require digest equality before extracting. Local mode uses same checks.
  3. Extract only the verified `bin/hermes-agent` to the private directory with `unzip -p`. Require exactly one
     matching entry, no other extraction, successful command and nonempty file. Chmod 0700. Run it with
     `install --bundle "$zip" --sha256 "$sha" --prefix "$prefix"`. Preserve its exit status.
  4. Print exact PATH directory plus `hermes-agent gateway install` as opt-in after `hermes-agent setup`.
     Do not edit shell startup files, register services, run as root or require Git, Python or Rust.
- Accept `sh -n scripts/install.sh` and `sh scripts/tests/install-sh.sh` succeed. The wrong hash never runs the fixture.
- If latest changes during fetch, the old exact asset is absent or the hash fails. Advise rerunning; install stays untouched.

### I17a · Add Windows bootstrap and uninstall script · M · **STRONG**

- Files `scripts/install.ps1`, `scripts/tests/install-ps1.ps1` new.
- Read first `launcher_path`, `read_selection`, `native_install` I13 and I14a, upstream `scripts/install.ps1`
  `Get-WindowsArch`, `Get-RemoteContentLength`, and `hermes_cli/uninstall.py` `run_uninstall`.
- Tests first. In the test script run syntax parse and offline fixtures covering valid digest, wrong digest,
  escape attempt in selection, and uninstall of a version under a prefix with spaces. Only the verified fixture
  may execute. No script exists before this task.
- Do
  1. PowerShell 7 with strict mode and terminating errors. Parameters `-Prefix`, paired `-Bundle -Sha256`,
     `-Uninstall`. Require x64 Windows from runtime OS and architecture. Default to `$env:LOCALAPPDATA\HermesAgentRs`.
  2. Same GitHub SHA256SUMS protocol, exact asset matching, time limits and byte caps as Unix. Use
     `HttpClient` with headers-read plus bounded copying and HTTPS-only redirects. Hash with `Get-FileHash`.
     Local files pass the same hash and length checks. Create an exclusive private random temp directory.
  3. Open ZIP with .NET ZipFile, require one literal `bin/hermes-agent.exe` entry and length 1..256 MiB. Stream that
     entry only, never extract the tree. Run with `& $exe install --bundle $archive --sha256 $hash --prefix $Prefix`.
  4. For `-Uninstall`, read and validate the managed owner and selection files, version and lowercase digest.
     Build the literal selected generation path under the canonical prefix. Reject all reparse points in that chain
     and verify the exact payload exe against its manifest entry before copying it to temp. Invoke the temp agent
     with `uninstall --yes --prefix $Prefix` so Windows can release the original executable paths.
  5. Print PATH instructions after successful install. No registry or Startup changes. Always clean the script's
     temp directory after its child exits. Preserve the exit code on both operations.
- Accept `pwsh -NoProfile -File scripts/tests/install-ps1.ps1` succeeds on Windows with no elevated account.
- If Windows reports a running image is in use, leave the retry journal and tell the user to close the process and rerun.

### I16a · Publish release artifacts and checksums · M

- Files `.github/workflows/release.yml` new.
- Read first `hermes-pack-release` arguments, `Version::parse`, `selfupdate::CHECKPOINT_PREFIX`,
  `scripts/install.sh` and `scripts/install.ps1`; upstream `scripts/install.sh` `fetch_release`.
- Tests first. Exercise the asset-set and tag checks with a missing target and a VERSION mismatch in dry mode.
  Both must fail before upload to a release. This workflow does not exist today.
- Do
  1. Add `workflow_dispatch` inputs `tag` (required string) and `publish` (boolean, default false). Validate
     `checkpoint/X.Y.Z` before checkout. Pass it as data via env, never interpolate input in shell source.
     Checkout that tag and require trimmed `VERSION` equality. Jobs use read-only contents by default.
  2. Matrix pairs `ubuntu-24.04:x86_64-unknown-linux-gnu`, `macos-15:aarch64-apple-darwin`,
     `macos-15-intel:x86_64-apple-darwin`, `windows-2025:x86_64-pc-windows-msvc`.
     Verify runner host target via `rustc -vV`. Build locked release binaries `hermes-agent`, `hermes-launcher`
     and `hermes-pack-release`. Run packer with explicit output path. Upload each archive and checksum fragment
     with `actions/upload-artifact@v4` and unique artifact name.
  3. Collect all four with `actions/download-artifact@v4`. Require exact asset set, verify fragment hashes
     against the downloaded ZIPs, and assemble sorted `SHA256SUMS` with no duplicates. Include the two bootstrap
     scripts in the assembled artifact. Always retain a downloadable workflow artifact.
  4. Publish job alone has `contents: write`. Only on publish=true create a release with `gh release create`
     and `--verify-tag`; use an existing draft only if all assets match. Upload archives, sum list and scripts.
     Finish the draft after confirming each uploaded digest and required filename. Never replace an existing
     published release or move a tag. Set concurrency by tag with cancel-in-progress false.
- Accept a GitHub dry run produces four ZIPs, one SHA256SUMS and both scripts with no release publication.
- If runner architecture or asset set differs, fail visibly before publishing.

**Out of scope** Root and s6 service management. Installing Windows service registrations or MSIX support. Python
dependency updates. Removing profiles, state, caches, logs, credentials, shell startup files, or unrelated runtimes.

**Order and parallel work** Start the next eligible task after each handoff. The task table governs dependencies.
I01, I02, I04 and I11 can start independently. I02a can run beside those when nobody owns daemon serve.rs.
I07, I08 and I09 share installer lib.rs. I12 shares installer lib.rs and Cargo.lock. Serialize those writes.
Run CI and packer work alongside CLI work once their dependencies land. The coordinator assigns each implementation
and checks evidence before admitting dependents. The executor hands back the patch and acceptance evidence for one task.

**Final check**

Use a disposable logged-in Linux user with systemd or a macOS GUI account, two verified ZIPs of consecutive versions of
the same target, and a persistent empty `HERMES_TEST_ROOT`. Provide `V1`, `V2`, `ZIP1`, `ZIP2`, `SHA1`, `SHA2`.
Use real disposable system accounts for the reboot check because those operations write the account's service directory.
For the TUI job, configure a model and provider in that disposable home. A provider account is needed for a real turn.
The health probes and file checks themselves use only local state. `curl` and `jq` are smoke-test tools.

```sh
set -eu
: "${HERMES_TEST_ROOT:?set a private disposable location}" "${V1:?}" "${V2:?}"
export HERMES_HOME="$HERMES_TEST_ROOT/data"
prefix="$HERMES_TEST_ROOT/install"
agent="$prefix/bin/hermes-agent"
export PORT_GATEWAY=17881 PORT_DASHBOARD=17882 PORT_TUI_WS=17883

health_version() {
    curl -fsS --max-time 2 "http://127.0.0.1:$1/health" |
        jq -er --arg version "$2" 'select(.status == "ok" and .version == $version) | .version'
}
wait_health() {
    tries=0
    until health_version "$1" "$2"; do
        tries=$((tries + 1))
        test "$tries" -lt 30 || return 1
        sleep 1
    done
}

case "${1:-}" in
prepare)
    sh scripts/install.sh --bundle "${ZIP1:?}" --sha256 "${SHA1:?}" --prefix "$prefix"
    test "$("$agent" --version)" = "Hermes Agent v$V1"
    mkdir -p "$HERMES_HOME/profiles"
    (set -C; printf 'keep me\n' > "$HERMES_HOME/profiles/install-smoke-sentinel")
    "$agent" gateway install
    wait_health "$PORT_GATEWAY" "$V1"
    wait_health "$PORT_DASHBOARD" "$V1"
    "$agent" gateway service-status --deep
    ;;
after-reboot)
    wait_health "$PORT_GATEWAY" "$V1"
    wait_health "$PORT_DASHBOARD" "$V1"
    "$agent" gateway service-status --deep
    "$agent" doctor
    "$agent" install --bundle "${ZIP2:?}" --sha256 "${SHA2:?}" --prefix "$prefix"
    "$agent" gateway restart
    wait_health "$PORT_GATEWAY" "$V2"
    "$agent" update --rollback
    wait_health "$PORT_GATEWAY" "$V1"
    "$agent" uninstall --yes
    test ! -e "$agent"
    test "$(cat "$HERMES_HOME/profiles/install-smoke-sentinel")" = "keep me"
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT_DASHBOARD/health"; then exit 1; fi
    printf 'SMOKE OK\n'
    ;;
*) exit 2 ;;
esac
```

Expect prepare to print the first version and running services. Reboot, log in on macOS, and run after-reboot without
starting anything by hand. On Linux additionally verify all three units in the user manager and `Linger=yes`.
The second phase prints V1, V2, V1 in probe order and ends with `SMOKE OK`. Run with no real Hermes profile in the account.
On Windows run `install.ps1 -Bundle <ZIP> -Sha256 <SHA> -Prefix <DIR>`, check `--version`, run `gateway run`
and in another console verify `/health` and `gateway service-status --deep`. Stop the foreground process.
Run `install.ps1 -Uninstall -Prefix <DIR>` and check the stable executable is absent and a disposable data sentinel remains.
Use existing disposable Task Scheduler/Startup fixtures to see status precedence without registering the native binary.

A real GitHub Actions run verifies all three CI hosts. A release dry run needs GitHub Actions but no release publication.
For the public channel, a repository account publishes two checkpoint releases. Install the older ZIP and run
`hermes-agent update --check`, `hermes-agent update` and `hermes-agent update --rollback`. Expect the current version
to advance to the new release, then return to the old release. A wrong checksum or missing asset prevents activation.
