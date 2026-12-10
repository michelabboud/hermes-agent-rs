//! [`TelegramAdapter`]: `sendMessage` delivery plus generation-fenced
//! `getUpdates` long-polling feeding `next_inbound`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify, mpsc};

use crate::config::{PLATFORM, TelegramConfig};
use crate::parse::{
    envelope_error, parse_envelope_value, receipt_from_send_result, update_id, update_to_inbound,
};
use crate::webhook::handle_webhook_payload;

/// Bounded channel between the polling task and `next_inbound`.
const INBOX_CAPACITY: usize = 256;
/// Upper bound of the poll-error backoff ladder.
const MAX_POLL_BACKOFF: Duration = Duration::from_secs(30);
/// Telegram `sendMessage` text limit (UTF-16 code units in the Bot API;
/// approximated with chars here — see crate unresolved notes).
const MAX_TEXT_CHARS: usize = 4096;

/// Decide the 429 wait for one retry.
///
/// Honours the provider `retry_after` only while the cumulative wait
/// stays inside the total budget; returns the wait to sleep, or a
/// platform error once the budget (`waited + retry_after > budget`) or
/// the attempt cap is exhausted.
pub(crate) fn flood_wait(
    waited: Duration,
    retry_after: Duration,
    attempts_done: u32,
    budget: Duration,
    max_retries: u32,
) -> Result<Duration, AdapterError> {
    if attempts_done >= max_retries {
        return Err(AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!(
                "flood control: exhausted {max_retries} retries (retry_after={}s)",
                retry_after.as_secs()
            ),
        });
    }
    if waited.saturating_add(retry_after) > budget {
        return Err(AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!(
                "flood control: retry_after={}s exceeds remaining budget ({}s of {}s used)",
                retry_after.as_secs(),
                waited.as_secs(),
                budget.as_secs()
            ),
        });
    }
    Ok(retry_after)
}

/// Shared state cloned into the polling task.
struct Shared {
    config: TelegramConfig,
    client: reqwest::Client,
    generation: AtomicU64,
    closed: AtomicBool,
    offset: AtomicI64,
    inbox_tx: mpsc::Sender<InboundMessage>,
    seen_updates: Mutex<HashSet<i64>>,
}

impl Shared {
    fn method_url(&self, method: &str) -> String {
        format!(
            "{}/bot{}/{}",
            self.config.base_url, self.config.token, method
        )
    }

    fn is_current(&self, generation: u64) -> bool {
        !self.closed.load(Ordering::SeqCst) && self.generation.load(Ordering::SeqCst) == generation
    }
}

/// Telegram Bot API adapter implementing [`PlatformAdapter`].
pub struct TelegramAdapter {
    shared: Arc<Shared>,
    /// Receiver end of the inbound channel, behind a mutex because
    /// `next_inbound` takes `&self`.
    inbox_rx: Mutex<mpsc::Receiver<InboundMessage>>,
    shutdown_notify: Arc<Notify>,
    /// Per-chat outbound locks: one in-flight send per chat, parallel
    /// across chats (per-chat FIFO).
    chat_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

impl TelegramAdapter {
    /// Build an adapter from explicit config. The HTTP client is built
    /// here; no network I/O happens until `send`/`start_polling`.
    ///
    /// # Errors
    /// [`AdapterError::Unavailable`] when the token is empty or the HTTP
    /// client cannot be constructed.
    pub fn new(config: TelegramConfig) -> Result<Self, AdapterError> {
        if config.token.trim().is_empty() {
            return Err(AdapterError::Unavailable(
                "telegram bot token is empty".to_owned(),
            ));
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| AdapterError::Unavailable(format!("http client build failed: {e}")))?;
        let (tx, rx) = mpsc::channel(INBOX_CAPACITY);
        Ok(Self {
            shared: Arc::new(Shared {
                config,
                client,
                generation: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                offset: AtomicI64::new(0),
                inbox_tx: tx,
                seen_updates: Mutex::new(HashSet::new()),
            }),
            inbox_rx: Mutex::new(rx),
            shutdown_notify: Arc::new(Notify::new()),
            chat_locks: Mutex::new(HashMap::new()),
        })
    }

    /// Convenience constructor: explicit token + injectable base URL.
    ///
    /// # Errors
    /// Same as [`TelegramAdapter::new`].
    pub fn with_token_and_base_url(
        token: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, AdapterError> {
        Self::new(TelegramConfig::new(token).with_base_url(base_url))
    }

    /// Config-driven constructor reading `TELEGRAM_BOT_TOKEN` from the
    /// environment.
    ///
    /// # Errors
    /// Same as [`TelegramConfig::from_env`] and [`TelegramAdapter::new`].
    pub fn from_env() -> Result<Self, AdapterError> {
        Self::new(TelegramConfig::from_env()?)
    }

    /// The config this adapter was built with.
    pub fn config(&self) -> &TelegramConfig {
        &self.shared.config
    }

    /// Start (or restart) the `getUpdates` long-polling task.
    ///
    /// Each start bumps the generation, fencing any previous poller:
    /// the stale task observes the mismatch and exits without
    /// delivering. Calling `start_polling` after `shutdown` reopens
    /// the adapter with a fresh generation.
    pub fn start_polling(&self) {
        self.shared.closed.store(false, Ordering::SeqCst);
        let generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let shared = Arc::clone(&self.shared);
        tokio::spawn(async move {
            poll_loop(shared, generation).await;
        });
    }

    /// Webhook-mode entry point: verify the secret-token header, parse
    /// the update body, and enqueue the inbound message for
    /// `next_inbound`. Intended to be called from the gateway's
    /// `/webhooks/telegram` HTTP handler.
    ///
    /// Returns the parsed message when the update carried one.
    ///
    /// # Errors
    /// [`AdapterError::Platform`] on secret mismatch (including when no
    /// secret is configured — fail closed);
    /// [`AdapterError::Malformed`] on an unparseable body;
    /// [`AdapterError::Unavailable`] when the adapter is shut down.
    pub async fn handle_webhook_update(
        &self,
        presented_secret: Option<&str>,
        body: &[u8],
    ) -> Result<Option<InboundMessage>, AdapterError> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "telegram adapter is shut down".to_owned(),
            ));
        }
        let expected = self.shared.config.webhook_secret.as_deref().unwrap_or("");
        let inbound = handle_webhook_payload(expected, presented_secret, body)?;
        if let Some(msg) = &inbound {
            self.shared
                .inbox_tx
                .send(msg.clone())
                .await
                .map_err(|_| AdapterError::Unavailable("inbound channel closed".to_owned()))?;
        }
        Ok(inbound)
    }

    async fn chat_lock(&self, chat_id: &str) -> Arc<Mutex<()>> {
        let mut map = self.chat_locks.lock().await;
        map.entry(chat_id.to_owned())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    /// One `sendMessage` attempt (no flood retry). Returns the decoded
    /// envelope on HTTP success; transport failures are platform errors.
    async fn post_once(
        &self,
        method: &str,
        payload: Value,
    ) -> Result<crate::parse::Envelope, AdapterError> {
        let url = self.shared.method_url(method);
        let resp = self
            .shared
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                // Never interpolate the reqwest error itself: its
                // Display embeds the full request URL, whose path
                // contains the bot token.
                let kind = if e.is_timeout() {
                    "timeout"
                } else if e.is_connect() {
                    "connect failure"
                } else if e.is_request() {
                    "request failure"
                } else {
                    "transport failure"
                };
                AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: format!("transport error calling {method}: {kind}"),
                }
            })?;
        let body = resp.text().await.map_err(|_| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("reading {method} response failed"),
        })?;
        let value: Value = serde_json::from_str(&body).map_err(|e| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: format!("{method} response is not valid JSON: {e}"),
        })?;
        parse_envelope_value(&value)
    }

    async fn send_inner(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if msg.text.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "cannot send empty text".to_owned(),
            });
        }
        if msg.text.chars().count() > MAX_TEXT_CHARS {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "text exceeds {MAX_TEXT_CHARS} characters; chunking is not implemented in this adapter"
                ),
            });
        }
        let chat_id_json = match msg.chat_id.parse::<i64>() {
            Ok(n) => json!(n),
            Err(_) => json!(msg.chat_id),
        };
        let mut payload = json!({
            "chat_id": chat_id_json,
            "text": msg.text,
        });
        if let Some(reply_to) = &msg.reply_to
            && let Ok(n) = reply_to.parse::<i64>()
        {
            payload["reply_to_message_id"] = json!(n);
        }

        let mut waited = Duration::ZERO;
        let mut flood_retries: u32 = 0;
        loop {
            let envelope = self.post_once("sendMessage", payload.clone()).await?;
            match envelope.result {
                Some(result) => return receipt_from_send_result(&result),
                None => {
                    let retry_after = envelope.retry_after.map(Duration::from_secs);
                    let is_flood = envelope.error_code == Some(429) || retry_after.is_some();
                    if is_flood {
                        let wait = retry_after.unwrap_or(Duration::from_secs(1));
                        let nap = flood_wait(
                            waited,
                            wait,
                            flood_retries,
                            self.shared.config.flood_budget,
                            self.shared.config.max_flood_retries,
                        )?;
                        flood_retries += 1;
                        waited = waited.saturating_add(nap);
                        tokio::time::sleep(nap).await;
                        continue;
                    }
                    return Err(envelope_error(&envelope));
                }
            }
        }
    }
}

#[async_trait]
impl PlatformAdapter for TelegramAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "telegram adapter is shut down".to_owned(),
            ));
        }
        // Per-chat FIFO: the lock is held for the whole send (including
        // flood sleeps), so sends to one chat complete in submission
        // order while different chats proceed in parallel.
        let lock = self.chat_lock(&msg.chat_id).await;
        let _guard = lock.lock().await;
        self.send_inner(msg).await
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        loop {
            if self.shared.closed.load(Ordering::SeqCst) {
                return None;
            }
            let mut rx = self.inbox_rx.lock().await;
            tokio::select! {
                _ = self.shutdown_notify.notified() => {
                    // Re-check the closed flag at the top of the loop;
                    // `notify_one` stores a permit so a shutdown that
                    // raced ahead of this call is not lost.
                }
                item = rx.recv() => return item,
            }
        }
    }

    async fn shutdown(&self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        // Fence any running poller: its generation no longer matches.
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        self.shutdown_notify.notify_one();
        self.shutdown_notify.notify_waiters();
    }
}

/// Long-polling loop. Exits when the generation is fenced or the
/// adapter is closed; transient provider/network failures back off and
/// retry instead of killing the adapter.
async fn poll_loop(shared: Arc<Shared>, generation: u64) {
    let mut backoff = Duration::from_millis(250);
    while shared.is_current(generation) {
        let offset = shared.offset.load(Ordering::SeqCst);
        let payload = json!({
            "offset": offset,
            "timeout": shared.config.poll_timeout_secs,
            "allowed_updates": ["message", "channel_post"],
        });
        let url = shared.method_url("getUpdates");
        let send_fut = shared.client.post(&url).json(&payload).send();
        let resp = match send_fut.await {
            Ok(resp) => resp,
            Err(_) => {
                if !shared.is_current(generation) {
                    return;
                }
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        if !shared.is_current(generation) {
            return;
        }
        let body = match resp.text().await {
            Ok(body) => body,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        if !shared.is_current(generation) {
            return;
        }
        let value: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        let envelope = match parse_envelope_value(&value) {
            Ok(env) => env,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        backoff = Duration::from_millis(250);
        let Some(result) = envelope.result else {
            // Provider error (e.g. 429/409 conflict). Honour
            // retry_after when given, then back off and retry; a
            // competing poller (409) resolves by retrying later.
            let nap = envelope
                .retry_after
                .map(|s| Duration::from_secs(s).min(shared.config.flood_budget))
                .unwrap_or(Duration::from_secs(1));
            tokio::time::sleep(nap).await;
            continue;
        };
        let Some(updates) = result.as_array() else {
            tokio::time::sleep(Duration::from_millis(250)).await;
            continue;
        };
        for update in updates {
            if !shared.is_current(generation) {
                return;
            }
            let Some(uid) = update_id(update) else {
                continue;
            };
            // Advance the offset past every update we looked at, even
            // ones we drop as duplicates/non-messages, so getUpdates
            // does not redeliver them forever.
            shared.offset.fetch_max(uid + 1, Ordering::SeqCst);
            {
                let mut seen = shared.seen_updates.lock().await;
                if !seen.insert(uid) {
                    continue;
                }
                // Bound memory: drop the whole set when it grows past a
                // large cap (offset still prevents redelivery).
                if seen.len() > 65_536 {
                    seen.clear();
                    seen.insert(uid);
                }
            }
            match update_to_inbound(update) {
                Ok(Some(inbound)) => {
                    if shared.inbox_tx.send(inbound).await.is_err() {
                        return;
                    }
                }
                Ok(None) | Err(_) => {
                    // Non-message updates and individually malformed
                    // updates are skipped, not fatal to the poller.
                    continue;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flood_wait_honours_retry_after_within_budget() {
        let wait = flood_wait(
            Duration::ZERO,
            Duration::from_secs(3),
            0,
            Duration::from_secs(60),
            10,
        )
        .expect("within budget");
        assert_eq!(wait, Duration::from_secs(3));
    }

    #[test]
    fn flood_wait_rejects_when_budget_would_overflow() {
        // 4s already waited + 3s retry_after > 5s budget.
        let err = flood_wait(
            Duration::from_secs(4),
            Duration::from_secs(3),
            1,
            Duration::from_secs(5),
            10,
        )
        .expect_err("over budget");
        assert!(matches!(err, AdapterError::Platform { .. }), "{err:?}");
    }

    #[test]
    fn flood_wait_rejects_when_attempt_cap_hit() {
        let err = flood_wait(
            Duration::ZERO,
            Duration::ZERO,
            10,
            Duration::from_secs(60),
            10,
        )
        .expect_err("cap hit");
        assert!(matches!(err, AdapterError::Platform { .. }), "{err:?}");
    }

    #[test]
    fn flood_wait_allows_exact_budget_fit() {
        let wait = flood_wait(
            Duration::from_secs(2),
            Duration::from_secs(3),
            0,
            Duration::from_secs(5),
            10,
        )
        .expect("exact fit allowed");
        assert_eq!(wait, Duration::from_secs(3));
    }

    #[test]
    fn empty_token_rejected_at_construction() {
        let err = TelegramAdapter::new(TelegramConfig::new("  "))
            .err()
            .expect("empty token must fail");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }
}
