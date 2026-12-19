//! Live platform summary for `hermes gateway status`: after the
//! existing pid-record verification, query the gateway's own
//! `GET /api/status` on its configured loopback address and render
//! the platform states. Trust rules: loopback target only, a
//! 2-second timeout, no redirects, no proxy, a 64 KiB response cap
//! enforced while reading, and the payload `pid` must match the
//! verified live pid. Every query, parse, or pid-mismatch failure
//! yields `None` (the caller keeps the plain PID+home line and
//! prints nothing more); no concrete loopback port yields the
//! honest `Platform status unavailable.` line instead of a guess.

use std::net::SocketAddr;
use std::time::Duration;

/// Printed when no concrete loopback gateway port is available
/// (ephemeral bind, unparseable bind, or a non-loopback bind):
/// the CLI keeps its PID line and the dashboard is the live-state
/// surface. Never a guessed port, never a read token.
const UNAVAILABLE_LINE: &str = "Platform status unavailable.";

/// Whole-request timeout for the status query.
const QUERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Response body cap, enforced while reading.
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

/// Platform states accepted from the live payload (task 32's
/// vocabulary). Any other value is dropped, never printed.
const KNOWN_PLATFORM_STATES: [&str; 6] = [
    "running", "starting", "closed", "degraded", "disabled", "draining",
];

/// Live platform summary lines for a verified gateway pid.
///
/// `Some(lines)` when `bind` is a concrete loopback address and the
/// payload at `GET /api/status` proves `expected_pid` (platform
/// lines plus the connected/configured counts line), or the
/// [`UNAVAILABLE_LINE`] when no concrete loopback port is known.
/// `None` on every query, parse, or pid-mismatch failure, so the
/// caller adds nothing to its PID+home output and never claims a
/// connected bot without a pid-matching live payload. Response
/// bodies and request errors are never surfaced.
pub(crate) async fn live_summary(bind: Option<SocketAddr>, expected_pid: u32) -> Option<String> {
    let Some(addr) = bind.filter(|addr| addr.ip().is_loopback()) else {
        return Some(UNAVAILABLE_LINE.to_owned());
    };
    let client = reqwest::Client::builder()
        .timeout(QUERY_TIMEOUT)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    let mut response = client
        .get(format!("http://{addr}/api/status"))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    // Cap enforced while reading: an over-cap body is abandoned
    // unread past the limit, never parsed or printed.
    let mut body: Vec<u8> = Vec::new();
    loop {
        let chunk = response.chunk().await.ok()?;
        match chunk {
            Some(chunk) => {
                if body.len() + chunk.len() > MAX_RESPONSE_BYTES {
                    return None;
                }
                body.extend_from_slice(&chunk);
            }
            None => break,
        }
    }
    let value: serde_json::Value = serde_json::from_slice(&body).ok()?;
    render_summary(&value, expected_pid)
}

/// Render the summary lines from a parsed `/api/status` payload,
/// trusting it only when its `pid` matches `expected_pid`.
/// Platforms print sorted by bare id with known states only;
/// counts come from the payload's platforms component when it
/// carries both, else from the accepted platform rows (disabled
/// is neither configured nor connected; `running` connects).
fn render_summary(value: &serde_json::Value, expected_pid: u32) -> Option<String> {
    if value.get("pid").and_then(serde_json::Value::as_u64) != Some(u64::from(expected_pid)) {
        return None;
    }
    let platforms = value.get("platforms")?.as_object()?;
    let mut accepted: Vec<(&String, &str)> = Vec::new();
    for (name, state) in platforms {
        let Some(state) = state.as_str() else {
            continue;
        };
        if name.is_empty()
            || name.contains('/')
            || name.chars().any(|c| c.is_whitespace() || c.is_control())
            || !KNOWN_PLATFORM_STATES.contains(&state)
        {
            continue;
        }
        accepted.push((name, state));
    }
    accepted.sort_by(|a, b| a.0.cmp(b.0));
    let component_counts = value
        .get("components")
        .and_then(|components| components.get("platforms"))
        .and_then(|platforms| {
            let configured = platforms.get("configured")?.as_u64()?;
            let connected = platforms.get("connected")?.as_u64()?;
            Some((configured, connected))
        });
    let (configured, connected) = component_counts.unwrap_or_else(|| {
        let configured = accepted
            .iter()
            .filter(|(_, state)| *state != "disabled")
            .count() as u64;
        let connected = accepted
            .iter()
            .filter(|(_, state)| *state == "running")
            .count() as u64;
        (configured, connected)
    });
    let mut lines: Vec<String> = accepted
        .iter()
        .map(|(name, state)| format!("{name}: {state}"))
        .collect();
    lines.push(format!(
        "platforms: {connected} connected, {configured} configured"
    ));
    Some(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Serve one HTTP response with `body` on an ephemeral
    /// loopback port; returns the bound address.
    fn serve_once(body: String) -> SocketAddr {
        serve_raw(format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        ))
    }

    /// Serve one verbatim response on an ephemeral loopback port,
    /// then hold the connection open until the client drops it.
    fn serve_raw(response: String) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let addr = listener.local_addr().expect("fixture addr");
        std::thread::spawn(move || {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(_) => return,
            };
            let mut request = [0u8; 4096];
            let _ = stream.read(&mut request);
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            let _ = stream.read(&mut request);
        });
        addr
    }

    fn status_body(pid: u32) -> String {
        format!(
            "{{\"pid\":{pid},\"gateway_state\":\"running\",\"platforms\":{{\"telegram\":\"running\",\"discord\":\"closed\"}},\"components\":{{\"platforms\":{{\"status\":\"degraded\",\"configured\":2,\"connected\":1}}}}}}"
        )
    }

    #[tokio::test]
    async fn status_live_pid() {
        let addr = serve_once(status_body(4242));
        let summary = live_summary(Some(addr), 4242).await.expect("live summary");
        // Sorted platform lines plus connected/configured counts.
        let discord = summary.find("discord: closed").expect("discord line");
        let telegram = summary.find("telegram: running").expect("telegram line");
        assert!(discord < telegram, "platform lines sorted: {summary}");
        assert!(
            summary.contains("1 connected"),
            "connected count: {summary}"
        );
        assert!(
            summary.contains("2 configured"),
            "configured count: {summary}"
        );
    }

    #[tokio::test]
    async fn status_wrong_pid() {
        let addr = serve_once(status_body(9999));
        let summary = live_summary(Some(addr), 4242).await;
        assert!(
            summary.is_none(),
            "stale pid must not be trusted: {summary:?}"
        );
    }

    #[tokio::test]
    async fn status_offline() {
        // Bind then drop so the port is concrete but unreachable.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let addr = listener.local_addr().expect("fixture addr");
        drop(listener);
        let summary = live_summary(Some(addr), 4242).await;
        assert!(
            summary.is_none(),
            "offline gateway adds nothing: {summary:?}"
        );
    }

    #[tokio::test]
    async fn status_no_concrete_port() {
        let summary = live_summary(None, 4242).await;
        assert_eq!(summary.as_deref(), Some("Platform status unavailable."));
    }

    #[tokio::test]
    async fn status_non_loopback_rejected() {
        let addr = SocketAddr::from(([0, 0, 0, 0], 9));
        let summary = live_summary(Some(addr), 4242).await;
        assert_eq!(summary.as_deref(), Some("Platform status unavailable."));
    }

    #[tokio::test]
    async fn status_unknown_state_dropped() {
        let body = "{\"pid\":4242,\"platforms\":{\"telegram\":\"running\",\"irc\":\"mystery\"},\"components\":{\"platforms\":{\"configured\":2,\"connected\":1}}}";
        let addr = serve_once(body.to_owned());
        let summary = live_summary(Some(addr), 4242).await.expect("live summary");
        assert!(summary.contains("telegram: running"), "{summary}");
        assert!(
            !summary.contains("mystery"),
            "unknown state dropped: {summary}"
        );
        assert!(
            !summary.contains("irc"),
            "unknown-state platform dropped: {summary}"
        );
    }

    #[tokio::test]
    async fn status_oversize_response_rejected() {
        let mut body = status_body(4242);
        body.push_str(&"x".repeat(MAX_RESPONSE_BYTES));
        let addr = serve_once(body);
        let summary = live_summary(Some(addr), 4242).await;
        assert!(summary.is_none(), "over-cap body must not be trusted");
    }

    #[tokio::test]
    async fn status_redirect_refused() {
        // Both the target and the redirect's own body carry a
        // pid-matching payload: neither may be trusted.
        let target = serve_once(status_body(4242));
        let body = status_body(4242);
        let addr = serve_raw(format!(
            "HTTP/1.1 302 Found\r\nlocation: http://{target}/api/status\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        ));
        let summary = live_summary(Some(addr), 4242).await;
        assert!(
            summary.is_none(),
            "redirect must not be trusted: {summary:?}"
        );
    }

    #[tokio::test]
    async fn status_stalled_response_times_out() {
        // Headers arrive, the promised body never does: the
        // timeout must cover the body read, not just connecting.
        let addr = serve_raw("HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\n{".to_owned());
        let summary = tokio::time::timeout(QUERY_TIMEOUT * 2, live_summary(Some(addr), 4242))
            .await
            .expect("query must give up on its own timeout");
        assert!(summary.is_none(), "stalled gateway: {summary:?}");
    }
}
