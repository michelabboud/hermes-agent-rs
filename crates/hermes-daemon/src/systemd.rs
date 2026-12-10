//! systemd service notification (`sd_notify` datagram protocol),
//! compiled only under the `systemd` Cargo feature.
//!
//! Deviation note (honest): the port plan names `zbus` for the
//! systemd user bus, but service readiness/watchdog notification is
//! NOT a D-Bus call — systemd's notify protocol is a Unix datagram
//! sent to `$NOTIFY_SOCKET` (`READY=1`, `STOPPING=1`,
//! `WATCHDOG=1`). A zbus dependency would add a bus connection for
//! no protocol benefit, so this module implements the datagram
//! directly with std. When `$NOTIFY_SOCKET` is unset (any non-systemd
//! launch) every call is a silent no-op returning `Ok(false)`.
//!
//! Addresses starting with `@` are abstract-namespace sockets
//! (systemd's `$NOTIFY_SOCKET` spelling for them); on Linux the
//! leading `@` maps to a NUL byte in the sun_path.

use std::io;
use std::os::unix::net::UnixDatagram;
use std::path::Path;

/// Env var systemd sets for the notify socket path.
pub const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

/// `Type=notify` readiness signal.
pub const MSG_READY: &str = "READY=1";
/// Shutdown-in-progress signal.
pub const MSG_STOPPING: &str = "STOPPING=1";
/// Watchdog keepalive (only when `WATCHDOG_USEC` is set).
pub const MSG_WATCHDOG: &str = "WATCHDOG=1";

/// Send one notify message to the socket at `socket_path`.
/// Returns `Ok(true)` when sent, `Ok(false)` for an empty path.
/// Never panics; transport errors surface as `Err`.
pub fn send_notify_at(socket_path: &str, message: &str) -> io::Result<bool> {
    if socket_path.is_empty() {
        return Ok(false);
    }
    let dest = decode_socket_path(socket_path);
    let socket = UnixDatagram::unbound()?;
    socket.send_to(message.as_bytes(), Path::new(&dest))?;
    Ok(true)
}

/// Send `message` to `$NOTIFY_SOCKET` from the environment.
/// Unset/empty env var is a no-op `Ok(false)`.
pub fn send_notify(message: &str) -> io::Result<bool> {
    match std::env::var(NOTIFY_SOCKET_ENV) {
        Ok(path) => send_notify_at(&path, message),
        Err(_) => Ok(false),
    }
}

/// `READY=1` via the environment socket. Best-effort by contract:
/// callers in the daemon ignore the result (notification failure
/// must never block startup).
pub fn notify_ready() -> io::Result<bool> {
    send_notify(MSG_READY)
}

/// `STOPPING=1` via the environment socket.
pub fn notify_stopping() -> io::Result<bool> {
    send_notify(MSG_STOPPING)
}

/// One watchdog tick. Sends `WATCHDOG=1` only when systemd granted
/// a watchdog interval (`WATCHDOG_USEC` set and non-zero); outside
/// a watchdog-configured unit this is a no-op.
pub fn notify_watchdog_tick() -> io::Result<bool> {
    let granted = std::env::var("WATCHDOG_USEC")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .is_some_and(|usec| usec > 0);
    if !granted {
        return Ok(false);
    }
    send_notify(MSG_WATCHDOG)
}

/// Translate systemd's `@name` abstract-socket spelling to the
/// NUL-prefixed path the Linux kernel expects.
fn decode_socket_path(raw: &str) -> String {
    match raw.strip_prefix('@') {
        Some(rest) => {
            let mut decoded = String::with_capacity(rest.len() + 1);
            decoded.push('\0');
            decoded.push_str(rest);
            decoded
        }
        None => raw.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn empty_socket_path_is_noop() {
        assert!(!send_notify_at("", MSG_READY).expect("noop ok"));
    }

    #[test]
    fn abstract_prefix_decodes_to_nul() {
        assert_eq!(decode_socket_path("@hermes-test"), "\0hermes-test");
        assert_eq!(
            decode_socket_path("/run/user/1000/notify"),
            "/run/user/1000/notify"
        );
    }

    #[test]
    fn datagram_reaches_bound_socket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("notify.sock");
        let receiver = UnixDatagram::bind(&path).expect("bind receiver");
        receiver
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let sent = send_notify_at(path.to_str().expect("utf8 path"), MSG_READY).expect("send ok");
        assert!(sent);
        let mut buf = [0u8; 64];
        let (n, _addr) = receiver.recv_from(&mut buf).expect("receive");
        assert_eq!(&buf[..n], MSG_READY.as_bytes());
    }

    #[test]
    fn missing_socket_is_error_not_panic() {
        let result = send_notify_at("/tmp/hermes-no-such-notify.sock", MSG_READY);
        assert!(result.is_err());
    }
}
