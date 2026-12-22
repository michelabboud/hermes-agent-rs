//! The two providers of the end-to-end messaging tests, on loopback, and a
//! daemon that can reach nothing else.
//!
//! [`Rig`] is a temporary Rust home with generated credentials, a [`BotApi`]
//! and a [`Model`]. [`Rig::boot`] serves it through the production
//! [`serve_listening`]: the real Telegram adapter, chats, store, agent turn
//! and scheduler.
//!
//! The address of the Bot API has no production switch. The daemon gets it
//! as [`BOT_API`] in the environment snapshot it is given, and only the
//! factory of this module reads that. The factory lets the production
//! factory read the settings and replaces the one thing that names the
//! provider: the adapter, rebuilt from the same settings on the local
//! address. The process environment is neither read nor changed.
//!
//! Each provider answers only its own host, its own credentials and the
//! methods it knows. Anything else is refused and kept as a fault, and
//! [`Rig::assert_faultless`] fails the test for it. What is recorded names
//! the method and the JSON, never a path, because a Bot API path holds the
//! token; the webhook secret is cut out of the JSON.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::fmt::Debug;
use std::hash::{BuildHasher, Hasher};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode, header, request::Parts};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use futures::stream;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_gateway::AdapterError;
use hermes_telegram::{TelegramAdapter, TelegramConfig, WEBHOOK_SECRET_HEADER};
use serde_json::{Value, json};
use tokio::net::TcpListener;

use super::*;
use crate::platforms::telegram::{self, WEBHOOK_BODY_LIMIT};
use crate::platforms::{Binding, Boot};

pub(super) const PLATFORM: &str = "telegram";
/// The one sender the bot answers.
pub(super) const ACTOR: i64 = 42;
/// What the model says in a chat, in the two pieces it streams.
pub(super) const ANSWER: [&str; 2] = ["hello ", "42"];
/// What a scheduled job asks, and what the model says to that.
pub(super) const REPORT_PROMPT: &str = "write the report";
pub(super) const REPORT: [&str; 2] = ["the daily ", "report"];
/// Longest a test waits for something that must happen.
pub(super) const PATIENCE: Duration = Duration::from_secs(60);

/// Where the Bot API of a test is, for [`telegram_at_fixture`] alone.
const BOT_API: &str = "MESSAGING_FIXTURE_BOT_API";
const MODEL_NAME: &str = "fixture-model";
const WEBHOOK_PATH: &str = "/webhooks/telegram/default";
const REDACTED: &str = "<redacted>";
/// Any valid date of a message.
const SENT_AT: i64 = 1_700_000_000;

// ---------------------------------------------------------------- waiting

/// Shared state that tells who waits for it about every change.
struct Board<T> {
    state: Mutex<T>,
    changes: watch::Sender<u64>,
}

impl<T: Debug> Board<T> {
    fn new(state: T) -> Self {
        Self {
            state: Mutex::new(state),
            changes: watch::channel(0).0,
        }
    }

    fn lock(&self) -> MutexGuard<'_, T> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change<R>(&self, change: impl FnOnce(&mut T) -> R) -> R {
        let result = change(&mut self.lock());
        self.changes.send_modify(|count| *count += 1);
        result
    }

    /// Wait until `find` finds something, `limit` at most.
    async fn find<R>(&self, limit: Duration, find: impl Fn(&T) -> Option<R>) -> Option<R> {
        let mut changes = self.changes.subscribe();
        let found = async {
            loop {
                let found = find(&self.lock());
                if let Some(found) = found {
                    return found;
                }
                // The sender lives as long as `self`.
                let _ = changes.changed().await;
            }
        };
        tokio::time::timeout(limit, found).await.ok()
    }

    async fn until(&self, what: &str, check: impl Fn(&T) -> bool) {
        let met = self.find(PATIENCE, |state| check(state).then_some(()));
        if met.await.is_none() {
            panic!("waited too long for {what}: {:#?}", self.lock());
        }
    }
}

// ----------------------------------------------------------- what is sent

/// A text of a JSON body, empty when there is none.
fn text_of(body: &Value) -> &str {
    body["text"].as_str().unwrap_or_default()
}

/// Why a request is not for the server at `addr`: another host, or not a
/// POST.
fn misdirected(parts: &Parts, addr: SocketAddr) -> Option<String> {
    let host = parts.headers.get(header::HOST);
    if host.and_then(|host| host.to_str().ok()) != Some(addr.to_string().as_str()) {
        return Some("a request for another host".to_owned());
    }
    (parts.method != Method::POST).then(|| format!("a {} request", parts.method))
}

/// Serve `app` on a loopback port of its own.
async fn listen() -> (TcpListener, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    (listener, addr)
}

/// A value nobody has used before, of 32 hexadecimal digits.
fn generated() -> String {
    let random = || {
        let state = std::collections::hash_map::RandomState::new();
        state.build_hasher().finish()
    };
    format!("{:016x}{:016x}", random(), random())
}

// ---------------------------------------------------------------- Bot API

/// One Bot API call, without its path and without a credential.
#[derive(Debug, Clone)]
pub(super) struct Call {
    pub(super) method: String,
    pub(super) body: Value,
}

/// One message of the bot as its chat shows it now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Message {
    pub(super) id: i64,
    pub(super) chat: i64,
    pub(super) topic: Option<i64>,
    pub(super) text: String,
}

/// What the Bot API knows.
#[derive(Debug, Default)]
pub(super) struct Chats {
    pub(super) calls: Vec<Call>,
    pub(super) messages: Vec<Message>,
    /// Updates no later `getUpdates` has confirmed by its offset.
    pub(super) pending: Vec<Value>,
    /// A text that is held back, and whether a message with it waits.
    hold: Option<String>,
    pub(super) holding: bool,
    faults: Vec<String>,
}

impl Chats {
    /// The texts shown in `topic` of `chat`, oldest first.
    pub(super) fn texts(&self, chat: i64, topic: Option<i64>) -> Vec<&str> {
        self.messages
            .iter()
            .filter(|message| (message.chat, message.topic) == (chat, topic))
            .map(|message| message.text.as_str())
            .collect()
    }

    pub(super) fn count(&self, method: &str) -> usize {
        let of = |call: &&Call| call.method == method;
        self.calls.iter().filter(of).count()
    }

    pub(super) fn methods(&self) -> BTreeSet<&str> {
        self.calls.iter().map(|call| call.method.as_str()).collect()
    }
}

/// The Bot API of one generated bot.
pub(super) struct BotApi {
    addr: SocketAddr,
    /// Numeric id of the bot, the part of the token that is no secret.
    pub(super) account: String,
    token: String,
    webhook_secret: String,
    board: Board<Chats>,
}

impl BotApi {
    async fn serve() -> Arc<Self> {
        let (listener, addr) = listen().await;
        let account = "424242".to_owned();
        let api = Arc::new(Self {
            addr,
            token: format!("{account}:{}", generated()),
            account,
            webhook_secret: generated(),
            board: Board::new(Chats::default()),
        });
        let app = axum::Router::new()
            .fallback(Self::answer)
            .with_state(Arc::clone(&api));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        api
    }

    /// Let the bot's next polls find `updates`.
    pub(super) fn deliver(&self, updates: impl IntoIterator<Item = Value>) {
        self.board.change(|chats| chats.pending.extend(updates));
    }

    /// Accept a message reading `text`, but do not answer before
    /// [`Self::release`].
    pub(super) fn hold(&self, text: &str) {
        self.board
            .change(|chats| chats.hold = Some(text.to_owned()));
    }

    pub(super) fn release(&self) {
        self.board.change(|chats| chats.hold = None);
    }

    pub(super) fn look<R>(&self, look: impl FnOnce(&Chats) -> R) -> R {
        look(&self.board.lock())
    }

    pub(super) async fn until(&self, what: &str, check: impl Fn(&Chats) -> bool) {
        self.board.until(what, check).await;
    }

    fn fault(&self, status: StatusCode, why: String) -> Response {
        self.board.change(|chats| chats.faults.push(why));
        let refusal = json!({"ok": false, "error_code": status.as_u16(), "description": "refused"});
        (status, axum::Json(refusal)).into_response()
    }

    async fn answer(State(api): State<Arc<Self>>, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        if let Some(why) = misdirected(&parts, api.addr) {
            return api.fault(StatusCode::MISDIRECTED_REQUEST, why);
        }
        let root = format!("/bot{}/", api.token);
        let Some(method) = parts.uri.path().strip_prefix(&root) else {
            let why = "a request for another bot or route".to_owned();
            return api.fault(StatusCode::NOT_FOUND, why);
        };
        let body = axum::body::to_bytes(body, WEBHOOK_BODY_LIMIT).await;
        let body = body
            .ok()
            .and_then(|body| serde_json::from_slice(&body).ok());
        let Some(mut body): Option<Value> = body else {
            return api.fault(StatusCode::BAD_REQUEST, format!("{method} without JSON"));
        };
        if let Some(secret) = body.get_mut("secret_token") {
            if *secret != json!(api.webhook_secret) {
                let why = format!("{method} with another webhook secret");
                return api.fault(StatusCode::BAD_REQUEST, why);
            }
            *secret = json!(REDACTED);
        }
        let call = Call {
            method: method.to_owned(),
            body: body.clone(),
        };
        api.board.change(|chats| chats.calls.push(call));
        let result = match method {
            "getMe" => {
                let id: i64 = api.account.parse().unwrap();
                json!({"id": id, "is_bot": true, "first_name": "Fixture", "username": "fixture_bot"})
            }
            "deleteWebhook" | "setWebhook" | "sendChatAction" | "answerCallbackQuery" => {
                json!(true)
            }
            "getUpdates" => api.updates(&body).await,
            "sendMessage" | "editMessageText" => match api.publish(method, &body).await {
                Ok(message) => message,
                Err(why) => return api.fault(StatusCode::BAD_REQUEST, why),
            },
            _ => {
                let why = format!("an unexpected method: {method}");
                return api.fault(StatusCode::NOT_FOUND, why);
            }
        };
        axum::Json(json!({"ok": true, "result": result})).into_response()
    }

    /// A long poll as Telegram answers it: what is older than the offset is
    /// confirmed and gone, and the rest comes again until it is.
    async fn updates(&self, body: &Value) -> Value {
        let offset = body["offset"].as_i64().unwrap_or(0);
        let due = |update: &Value| update["update_id"].as_i64() >= Some(offset);
        self.board.change(|chats| chats.pending.retain(due));
        let patience = Duration::from_secs(body["timeout"].as_u64().unwrap_or(0));
        let found = self.board.find(patience, |chats| {
            let due: Vec<Value> = chats.pending.iter().filter(|u| due(u)).cloned().collect();
            (!due.is_empty()).then_some(due)
        });
        json!(found.await.unwrap_or_default())
    }

    /// Show the message of a `sendMessage` or an `editMessageText`.
    async fn publish(&self, method: &str, body: &Value) -> Result<Value, String> {
        let text = text_of(body).to_owned();
        let chat = body["chat_id"].as_i64();
        let chat = chat.ok_or_else(|| format!("{method} without a numeric chat"))?;
        if self.look(|chats| chats.hold.as_ref() == Some(&text)) {
            self.board.change(|chats| chats.holding = true);
            let released = |chats: &Chats| chats.hold.is_none().then_some(());
            let released = self.board.find(PATIENCE, released).await;
            released.ok_or_else(|| format!("a held {method} was never released"))?;
        }
        let shown = self.board.change(|chats| {
            if method == "sendMessage" {
                chats.messages.push(Message {
                    id: 1_000 + i64::try_from(chats.messages.len()).unwrap(),
                    chat,
                    topic: body["message_thread_id"].as_i64(),
                    text,
                });
                return chats.messages.last().cloned();
            }
            let id = body["message_id"].as_i64();
            let mut messages = chats.messages.iter_mut();
            let message = messages.find(|one| (one.chat, Some(one.id)) == (chat, id))?;
            message.text = text;
            Some(message.clone())
        });
        let shown = shown.ok_or_else(|| format!("{method} of an unknown message"))?;
        Ok(json!({
            "message_id": shown.id, "date": SENT_AT, "chat": {"id": chat}, "text": shown.text,
        }))
    }
}

/// A private message of `sender` as an update.
pub(super) fn dm(update: i64, sender: i64, text: &str) -> Value {
    let chat = json!({"id": sender, "type": "private"});
    update_of(update, sender, &chat, None, text)
}

/// A message of [`ACTOR`] in `topic` of the forum `chat` as an update.
pub(super) fn in_topic(update: i64, chat: i64, topic: i64, text: &str) -> Value {
    let chat = json!({"id": chat, "type": "supergroup", "is_forum": true, "title": "Fixture"});
    update_of(update, ACTOR, &chat, Some(topic), text)
}

fn update_of(update: i64, sender: i64, chat: &Value, topic: Option<i64>, text: &str) -> Value {
    let mut message = json!({
        "message_id": update,
        "date": SENT_AT,
        "from": {"id": sender, "is_bot": false, "first_name": "Someone"},
        "chat": chat,
        "text": text,
    });
    if let Some(topic) = topic {
        message["message_thread_id"] = json!(topic);
        message["is_topic_message"] = json!(true);
    }
    json!({"update_id": update, "message": message})
}

// ------------------------------------------------------------------ model

/// One request to the model.
#[derive(Debug, Clone)]
pub(super) struct Asked {
    /// Role and text of every message but the system prompt.
    pub(super) history: Vec<(String, String)>,
    pub(super) streamed: bool,
}

impl Asked {
    /// The history in a form that can be compared with literals.
    pub(super) fn turns(&self) -> Vec<(&str, &str)> {
        self.history
            .iter()
            .map(|(role, text)| (role.as_str(), text.as_str()))
            .collect()
    }
}

#[derive(Debug, Default)]
pub(super) struct Talks {
    pub(super) asked: Vec<Asked>,
    /// Answers stop after their first piece.
    paused: bool,
    faults: Vec<String>,
}

/// A chat-completions endpoint with one generated key.
pub(super) struct Model {
    addr: SocketAddr,
    key: String,
    board: Board<Talks>,
}

/// The text of a message, which may come in parts.
fn said(message: &Value) -> String {
    match &message["content"] {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts.iter().map(text_of).collect(),
        _ => String::new(),
    }
}

impl Model {
    async fn serve() -> Arc<Self> {
        let (listener, addr) = listen().await;
        let model = Arc::new(Self {
            addr,
            key: generated(),
            board: Board::new(Talks::default()),
        });
        let app = axum::Router::new()
            .fallback(Self::answer)
            .with_state(Arc::clone(&model));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        model
    }

    /// Stop every answer after its first piece, until [`Self::resume`].
    pub(super) fn pause(&self) {
        self.board.change(|talks| talks.paused = true);
    }

    pub(super) fn resume(&self) {
        self.board.change(|talks| talks.paused = false);
    }

    pub(super) fn asked(&self) -> Vec<Asked> {
        self.board.lock().asked.clone()
    }

    fn fault(&self, status: StatusCode, why: &str) -> Response {
        self.board.change(|talks| talks.faults.push(why.to_owned()));
        status.into_response()
    }

    async fn answer(State(model): State<Arc<Self>>, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        if let Some(why) = misdirected(&parts, model.addr) {
            return model.fault(StatusCode::MISDIRECTED_REQUEST, &why);
        }
        let route = parts.uri.path();
        if route != "/v1/chat/completions" {
            return model.fault(StatusCode::NOT_FOUND, &format!("unexpected route {route}"));
        }
        let given = parts.headers.get(header::AUTHORIZATION);
        if given.and_then(|given| given.to_str().ok()) != Some(&format!("Bearer {}", model.key)) {
            return model.fault(StatusCode::UNAUTHORIZED, "a request without the key");
        }
        let body = axum::body::to_bytes(body, usize::MAX).await;
        let body = body
            .ok()
            .and_then(|body| serde_json::from_slice(&body).ok());
        let Some(body): Option<Value> = body else {
            return model.fault(StatusCode::BAD_REQUEST, "a request without JSON");
        };
        let Some(messages) = body["messages"].as_array() else {
            return model.fault(StatusCode::BAD_REQUEST, "a request without messages");
        };
        let role = |message: &Value| message["role"].as_str().unwrap_or_default().to_owned();
        let history: Vec<(String, String)> = messages
            .iter()
            .filter(|message| message["role"] != "system")
            .map(|message| (role(message), said(message)))
            .collect();
        let streamed = body["stream"] == true;
        let scheduled = history
            .last()
            .is_some_and(|(_, text)| text.contains(REPORT_PROMPT));
        let [first, second] = if scheduled { REPORT } else { ANSWER };
        let asked = Asked { history, streamed };
        model.board.change(|talks| talks.asked.push(asked));
        if !streamed {
            let message = json!({"role": "assistant", "content": format!("{first}{second}")});
            let body = json!({"choices": [{"message": message, "finish_reason": "stop"}]});
            return axum::Json(body).into_response();
        }
        let event = |data: Value| Bytes::from(format!("data: {data}\n\n"));
        let delta = |text: &str| event(json!({"choices": [{"delta": {"content": text}}]}));
        let finish = event(json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}));
        let (first, second) = (delta(first), delta(second));
        let resumed = async move {
            let resumed = |talks: &Talks| (!talks.paused).then_some(());
            if model.board.find(PATIENCE, resumed).await.is_none() {
                let why = "a paused answer was never resumed".to_owned();
                model.board.change(|talks| talks.faults.push(why));
            }
            second
        };
        let pieces = stream::iter([first])
            .chain(stream::once(resumed))
            .chain(stream::iter([
                finish,
                Bytes::from_static(b"data: [DONE]\n\n"),
            ]))
            .map(Ok::<_, Infallible>);
        let kind = [(header::CONTENT_TYPE, "text/event-stream")];
        (kind, Body::from_stream(pieces)).into_response()
    }
}

// -------------------------------------------------------- the adapter seam

const FACTORIES: &[(&str, Factory)] = &[(PLATFORM, telegram_at_fixture)];

/// No local Bot API was named. The live one is never a fallback.
const ERR_NO_FIXTURE: &str = "telegram: the test names no loopback Bot API";

/// The production Telegram binding of a profile, with its adapter on the
/// Bot API of the test.
fn telegram_at_fixture(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    let Some(binding) = telegram::build(boot)? else {
        return Ok(None);
    };
    let base = boot.secrets.get(BOT_API).ok_or(ERR_NO_FIXTURE)?;
    let addr = base.strip_prefix("http://").ok_or(ERR_NO_FIXTURE)?;
    let addr: SocketAddr = addr.parse().map_err(|_| ERR_NO_FIXTURE)?;
    if !addr.ip().is_loopback() {
        return Err(ERR_NO_FIXTURE);
    }
    let setting = |key: &str| boot.secrets.get(key).map(str::to_owned);
    let token = setting("TELEGRAM_BOT_TOKEN").ok_or(telegram::ERR_NO_TOKEN)?;
    let mut config = TelegramConfig::new(token).with_base_url(base).with_intake(
        setting("TELEGRAM_WEBHOOK_URL"),
        binding.require_mention,
        Vec::new(),
    );
    if let Some(secret) = setting("TELEGRAM_WEBHOOK_SECRET") {
        config = config.with_webhook_secret(secret);
    }
    let adapter = TelegramAdapter::new(config).map_err(|_| telegram::ERR_ADAPTER)?;
    let adapter = Arc::new(adapter);
    let webhook = binding.webhook.map(|route| {
        let local = middleware::from_fn_with_state(Arc::clone(&adapter), settle_at_fixture);
        route.layer(local)
    });
    Ok(Some(Binding {
        adapter,
        webhook,
        ..binding
    }))
}

/// Run the production webhook route, and settle with the adapter that runs
/// what the route hands to the one it was built with.
///
/// That one was replaced and is never started, so it answers 503 to an
/// update, and only to one that passed every check of the route: the secret,
/// the size and the shape. Every other answer is the route's own.
async fn settle_at_fixture(
    State(adapter): State<Arc<TelegramAdapter>>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let Ok(body) = axum::body::to_bytes(body, WEBHOOK_BODY_LIMIT).await else {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    let again = Request::from_parts(parts, Body::from(body.clone()));
    let checked = next.run(again).await;
    if checked.status() != StatusCode::SERVICE_UNAVAILABLE {
        return checked;
    }
    let Ok(update) = serde_json::from_slice(&body) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    match adapter.submit_update(update).await {
        Ok(true) => StatusCode::OK,
        Err(AdapterError::Malformed { .. }) => StatusCode::BAD_REQUEST,
        Ok(false) | Err(_) => StatusCode::SERVICE_UNAVAILABLE,
    }
    .into_response()
}

// --------------------------------------------------------------- the rig

/// How the bot gets its updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Intake {
    Polling,
    Webhook,
}

/// A home with credentials for the two providers beside it.
pub(super) struct Rig {
    _dir: tempfile::TempDir,
    pub(super) home: PathBuf,
    pub(super) bot: Arc<BotApi>,
    pub(super) model: Arc<Model>,
    client: reqwest::Client,
}

impl Rig {
    /// `config` becomes the `config.yaml` of the home.
    pub(super) async fn new(intake: Intake, config: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("root");
        std::fs::create_dir(&home).unwrap();
        // As the daemon names it, so that both mean the same profile.
        let home = home.canonicalize().unwrap();
        let (bot, model) = (BotApi::serve().await, Model::serve().await);
        let mut settings = format!(
            "TELEGRAM_BOT_TOKEN={}\nTELEGRAM_ALLOWED_USERS={ACTOR}\nOPENAI_API_KEY={}\n",
            bot.token, model.key
        );
        if intake == Intake::Webhook {
            settings.push_str(&format!(
                "TELEGRAM_WEBHOOK_URL=https://hooks.invalid{WEBHOOK_PATH}\n\
                 TELEGRAM_WEBHOOK_SECRET={}\n",
                bot.webhook_secret
            ));
        }
        std::fs::write(home.join(".env"), settings).unwrap();
        std::fs::write(home.join("config.yaml"), config).unwrap();
        Self {
            _dir: dir,
            home,
            bot,
            model,
            client: reqwest::Client::new(),
        }
    }

    /// Serve the home and wait until the bot is connected.
    pub(super) async fn boot(&self) -> Daemon {
        let env = ProcessEnvSnapshot::from_vars([
            (BOT_API, format!("http://{}", self.bot.addr)),
            (
                "HERMES_LLM_BASE_URL",
                format!("http://{}/v1", self.model.addr),
            ),
            ("HERMES_LLM_MODEL", MODEL_NAME.to_owned()),
        ]);
        let (gateway, gateway_addr) = listen().await;
        let (dashboard, dashboard_addr) = listen().await;
        let (stop, _) = crate::shutdown_pair();
        let (ready, is_ready) = oneshot::channel();
        let host = Host {
            env: Arc::new(env),
            factories: FACTORIES,
            shutdown: stop.clone(),
            signalled: watch::channel(false).1,
            executable: Err(std::io::Error::other("no executable in a test")),
            tui_warning: None,
            ready: Box::new(move |now| {
                let _ = ready.send(now);
            }),
        };
        let listen = Listen::Bound { gateway, dashboard };
        let served = tokio::spawn(serve_listening(self.home.clone(), listen, host));
        let ready = tokio::time::timeout(PATIENCE, is_ready).await;
        let ready = ready.expect("ready in time").expect("the daemon is ready");
        assert_eq!(
            (ready.gateway, ready.dashboard),
            (gateway_addr, dashboard_addr),
            "it serves the listeners it was given"
        );
        let daemon = Daemon {
            stop,
            state: ready.state,
            gateway: gateway_addr,
            dashboard: dashboard_addr,
            served,
        };
        let connected = |status: &Value| status["gateway_state"] == "running";
        self.until_status(&daemon, "the bot to connect", connected)
            .await;
        daemon
    }

    /// Wait until the daemon has nothing under way. An answer is shown a
    /// moment before its turn is over, and a command sent in between belongs
    /// to that turn.
    pub(super) async fn idle(&self, daemon: &Daemon) {
        let idle = |status: &Value| status["inflight"] == 0;
        self.until_status(daemon, "the turns to end", idle).await;
    }

    /// Ask the daemon for its status until it passes `check`.
    async fn until_status(&self, daemon: &Daemon, what: &str, check: impl Fn(&Value) -> bool) {
        let met = async { while !check(&self.status(daemon.gateway).await) {} };
        let met = tokio::time::timeout(PATIENCE, met).await;
        met.unwrap_or_else(|_| panic!("waited too long for {what}"));
    }

    /// `/api/status` of a listener of the daemon.
    pub(super) async fn status(&self, listener: SocketAddr) -> Value {
        let status = self.client.get(format!("http://{listener}/api/status"));
        status.send().await.unwrap().json().await.unwrap()
    }

    /// Post `update` to the webhook as Telegram does.
    pub(super) async fn hook(&self, daemon: &Daemon, update: &Value) -> reqwest::Result<u16> {
        self.hook_with(daemon, update, &self.bot.webhook_secret)
            .await
    }

    /// [`Self::hook`] with `secret` in the header.
    pub(super) async fn hook_with(
        &self,
        daemon: &Daemon,
        update: &Value,
        secret: &str,
    ) -> reqwest::Result<u16> {
        let url = format!("http://{}{WEBHOOK_PATH}", daemon.gateway);
        let post = self
            .client
            .post(url)
            .header(WEBHOOK_SECRET_HEADER, secret)
            .json(update);
        Ok(post.send().await?.status().as_u16())
    }

    /// Nobody asked the providers for anything they do not have, and nothing
    /// recorded holds a credential.
    pub(super) fn assert_faultless(&self) {
        let chats = self.bot.board.lock();
        assert_eq!(chats.faults, [""; 0], "Bot API");
        let talks = self.model.board.lock();
        assert_eq!(talks.faults, [""; 0], "model");
        let recorded = format!("{chats:?}{talks:?}");
        let secret = self.bot.token.split_once(':').unwrap().1;
        for credential in [secret, &self.bot.webhook_secret, &self.model.key] {
            assert!(!recorded.contains(credential), "a credential was recorded");
        }
    }
}

/// A daemon that serves a [`Rig`].
pub(super) struct Daemon {
    pub(super) stop: ShutdownSender,
    pub(super) state: Arc<RuntimeState>,
    pub(super) gateway: SocketAddr,
    pub(super) dashboard: SocketAddr,
    served: tokio::task::JoinHandle<Result<DrainReport, DaemonError>>,
}

impl Daemon {
    /// Wait for the end and check that it was a clean one: what was taken in
    /// is done, every bot is closed and the home is free again. Returns how
    /// many events were taken in.
    ///
    /// An event the daemon refused does not count. The provider keeps it and
    /// delivers it again, which happens to a message that arrives while its
    /// chat still changes to a new session.
    pub(super) async fn ended(self, home: &Path) -> usize {
        let ended = tokio::time::timeout(PATIENCE, self.served).await;
        let ended = ended.expect("the daemon stops").expect("it does not panic");
        let report = ended.expect("a clean stop");
        assert!(report.drained_clean, "{report:?}");
        let refused = self.state.rejected();
        let taken_in = report.received - refused;
        assert_eq!(report.completed, taken_in, "{refused} refused: {report:?}");
        assert_eq!((report.abandoned, report.handler_failures), (0, 0));
        assert_eq!(report.drained_platforms, [PLATFORM]);
        assert_eq!(self.state.gateway_state(), crate::state::STATE_STOPPED);
        assert_eq!(self.state.platforms()[PLATFORM], "closed");
        assert_eq!(self.state.inflight(), 0);
        assert_eq!(self.state.inflight_session_ids_for(home), BTreeSet::new());
        drop(PidLock::acquire_locked(home).expect("the home is free"));
        taken_in
    }

    /// Whether the daemon has ended.
    pub(super) fn served(&self) -> bool {
        self.served.is_finished()
    }

    pub(super) async fn stop(self, home: &Path) -> usize {
        self.stop.send_replace(true);
        self.ended(home).await
    }
}
