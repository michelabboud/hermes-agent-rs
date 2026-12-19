//! `/new` (and its alias `/reset`), `/model`, and the answers to a slash
//! command's confirmation.
//!
//! `/new` throws the current conversation away, so it asks first. The
//! question is bound to the sender, the session and the generation it was
//! asked in ([`Requests::ask_slash`](crate::messaging::approvals::Requests::ask_slash)).
//! `/approve`, `/always`, `/cancel` and `/deny` answer it, and an answer
//! that arrives after any of the three has moved on changes nothing. Tool
//! approvals are another kind: when the sender has one of each waiting, a
//! plain `/approve` is refused instead of guessed.
//!
//! A reset cancels the running turn, waits until it is over, and only then
//! moves the route, in one transaction that still requires the session the
//! sender saw. The old session stays in the route's history. A store that
//! cannot be written is an error, never a reported success.
//!
//! `/model` keeps its choice on the route alone and never writes
//! `config.yaml`. It accepts only a model the provider lists and the
//! profile can sign in to. It takes no endpoint and no key, and a refusal
//! never repeats what was typed, because that may have been a key.

use std::time::Duration;

use hermes_agent::turn_factory::{
    JUDGE_ANTHROPIC_BASE_URL, JUDGE_CODEX_BASE_URL, JudgeWire, ProfileSecrets, chat_wire_for_at,
    config_base_url_at, config_model_provider_at, make_transport_with_provider, model_listing_at,
    model_listing_for_provider_at, resolve_chat_model, resolve_judge_base,
    resolved_route_provider_at,
};
use hermes_llm::{
    ListedModel, ModelListing, is_native_model_endpoint, native_provider_slug,
    normalize_model_for_provider,
};
use hermes_store::StoreResult;
use hermes_store::messaging::Mailbox;

use super::{Command, Context, Effect, truthy};
use crate::cron_ticker::ProfileInfo;
use crate::messaging::approvals::{
    Slash, SlashConfirmation, Snapshot, remember_slash, slash_remembered,
};

const LOG: &str = "hermes-daemon commands";

/// What `/new` destroys, for its confirmation prompt.
const NEW_DETAIL: &str =
    "This starts a fresh session and discards the current conversation history.";
const EXPIRED: &str =
    "This confirmation has expired. Nothing was changed. Send the command again to get a new one.";
const STILL_STOPPING: &str = "The running turn has not stopped yet, so no new session was \
     started. Conversation unchanged. Send /new again in a moment.";

/// How long a reset waits for the cancelled turn to end.
const JOIN_TIMEOUT: Duration = Duration::from_secs(10);
/// How often it looks.
const JOIN_INTERVAL: Duration = Duration::from_millis(20);

/// Longest session title, in characters.
const TITLE_MAX_CHARS: usize = 100;

const MODEL_RUNNING: &str = "Agent is running — wait or /stop first, then switch models.";
const MODEL_USAGE: &str = "Usage:\n\
     `/model <name>` — switch model\n\
     `/model <name> --provider <slug>` — switch provider (openai, anthropic, openai-codex)\n\
     `/model reset` — clear this session's override";
const MODEL_BAD_ARGS: &str = "Model unchanged. /model takes one model name and, optionally, \
     `--provider <slug>`. Endpoints and API keys belong in the profile's configuration and are \
     not accepted in chat.";
const MODEL_BAD_PROVIDER: &str = "Model unchanged. That provider is not available in this build. \
     Available: openai, anthropic, openai-codex.";
const MODEL_NOT_LISTED: &str = "Model unchanged. That provider does not list this model. \
     Send /model to see the choices, or add `--provider <slug>` for another provider.";
const MODEL_UNROUTABLE: &str = "Model unchanged. With this profile's endpoint that name would be \
     sent to a different provider.";
const MODEL_MOVED: &str = "Model unchanged. This chat moved to another session in the meantime.";
/// Longest model or provider name looked at, in bytes.
const MODEL_ARG_MAX_BYTES: usize = 256;
/// Most models one listing shows.
const MODEL_LIST_MAX: usize = 20;

/// Handle `cmd` when it belongs to this module.
///
/// `None` for every other command, and for an answer (`/approve`,
/// `/deny`, `/always`, `/cancel`) when no `/new` of this sender is
/// waiting: it is then for a tool approval or for another module's
/// confirmation. An `Err` means the store or a lookup failed and nothing
/// was acknowledged.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    match cmd.name.as_str() {
        "new" => new(cx, cmd).await.map(Some),
        "model" => model(cx, &cmd.args)
            .await
            .map(|reply| Some(Effect::Reply(reply))),
        "approve" | "deny" | "always" | "cancel" => answer(cx, &cmd.name).await,
        _ => Ok(None),
    }
}

/// Whether `cmd` must be confirmed before it destroys something.
///
/// Not when the sender just confirmed it, when the profile turned
/// `approvals.destructive_slash_confirm` off, or when this sender chose
/// `/always` for this command in this chat. A preference that cannot be
/// read is logged and asked about.
pub async fn must_confirm(cx: &Context<'_>, cmd: &Command) -> bool {
    let switch = &cx.config["approvals"]["destructive_slash_confirm"];
    if cx.confirmed || (!switch.is_null() && !truthy(switch)) {
        return false;
    }
    let actor = cx.event.msg.user_id.clone();
    let name = cmd.name.clone();
    let remembered = store(cx, move |mailbox, k| {
        slash_remembered(mailbox, k, &actor, &name)
    })
    .await;
    match remembered {
        Ok(remembered) => !remembered,
        Err(err) => {
            eprintln!(
                "{LOG}: could not read the saved confirmation for /{}: {err}",
                cmd.name
            );
            true
        }
    }
}

/// Ask the sender to confirm `cmd`, and remember the question for exactly
/// this sender, session and generation. `detail` says what is lost.
pub fn confirm(cx: &Context<'_>, cmd: &Command, detail: &str) -> Effect {
    cx.requests.ask_slash(SlashConfirmation {
        at: snapshot(cx),
        command: cmd.clone(),
        asked: cx.now,
    });
    Effect::Confirm(format!(
        "⚠️ **Confirm /{}**\n\n{detail}\n\nChoose:\n• **Approve Once** — proceed this time \
         only\n• **Always Approve** — proceed and silence this prompt permanently\n• \
         **Cancel** — keep current conversation\n\n_Text fallback: reply `/approve`, \
         `/always`, or `/cancel`._",
        cmd.name
    ))
}

/// The sender and the moment a command or an answer belongs to.
fn snapshot(cx: &Context<'_>) -> Snapshot {
    Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    }
}

async fn new(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    if must_confirm(cx, cmd).await {
        return Ok(confirm(cx, cmd, NEW_DETAIL));
    }
    Ok(Effect::Reply(
        match reset(cx, &cmd.args, JOIN_TIMEOUT).await? {
            Reset::Done(reply) => reply,
            Reset::Stale => EXPIRED.to_owned(),
            Reset::Stopping => STILL_STOPPING.to_owned(),
        },
    ))
}

/// Answer this sender's waiting `/new` with the command `name`.
async fn answer(cx: &Context<'_>, name: &str) -> Result<Option<Effect>, String> {
    let at = snapshot(cx);
    let shared = matches!(name, "approve" | "deny");
    let refused = matches!(name, "deny" | "cancel");
    let found = cx
        .requests
        .take_slash(&at, cx.now, shared, |command| command.name == "new");
    let reply = match found {
        Slash::Absent => return Ok(None),
        Slash::Ambiguous => format!(
            "Both /new and a tool approval are waiting for you, so `/{name}` could mean either. \
             Nothing was changed. `/cancel` drops /new and keeps the tool approval; `/stop` \
             ends the running turn."
        ),
        // Cancelling is safe whatever has happened since.
        Slash::Taken(_) | Slash::Stale(_) if refused => {
            "🟡 /new cancelled. Conversation unchanged.".to_owned()
        }
        Slash::Stale(_) => EXPIRED.to_owned(),
        Slash::Taken(confirmation) => {
            match reset(cx, &confirmation.command.args, JOIN_TIMEOUT).await {
                Ok(Reset::Done(mut reply)) => {
                    if name == "always" {
                        reply.push_str(&remember(cx, &at.actor).await);
                    }
                    reply
                }
                Ok(Reset::Stale) => EXPIRED.to_owned(),
                Ok(Reset::Stopping) => {
                    cx.requests.retry_slash(confirmation);
                    STILL_STOPPING.to_owned()
                }
                Err(err) => {
                    cx.requests.retry_slash(confirmation);
                    return Err(err);
                }
            }
        }
    };
    Ok(Some(Effect::Reply(reply)))
}

/// Save `/always` for `/new`, and say whether that worked. The reset
/// itself is already done.
async fn remember(cx: &Context<'_>, actor: &str) -> String {
    let actor = actor.to_owned();
    let saved = store(cx, move |mailbox, k| {
        remember_slash(mailbox, k, &actor, "new")
    })
    .await;
    match saved {
        Ok(()) => "\n/new will not ask you again in this chat.".to_owned(),
        Err(err) => {
            eprintln!("{LOG}: could not save the confirmation preference for /new: {err}");
            "\n⚠️ Your choice could not be saved, so /new will ask again next time.".to_owned()
        }
    }
}

/// How an attempted reset ended.
#[derive(Debug, PartialEq, Eq)]
enum Reset {
    /// The chat has a new session; this is the reply.
    Done(String),
    /// The chat is no longer where the sender saw it. Nothing changed.
    Stale,
    /// The cancelled turn did not end in time. The route is unchanged.
    Stopping,
}

/// Give the chat a new session, titled `title` if that is usable.
async fn reset(cx: &Context<'_>, title: &str, patience: Duration) -> Result<Reset, String> {
    if current_sid(cx).await? != cx.sid {
        return Ok(Reset::Stale);
    }
    if let Some(view) = cx.live.view(cx.key).await {
        if view.generation != cx.generation {
            return Ok(Reset::Stale);
        }
        // Unique to the event that asked for the reset: a redelivered one
        // finds its stop already carried out and goes on waiting.
        let id = serde_json::json!([
            cx.event.msg.platform,
            cx.account,
            cx.event.msg.chat_id,
            format!("reset:{}:{}:{}", cx.sid, cx.generation, cx.event.event_id),
        ])
        .to_string();
        cx.live.stop(cx.mailbox, cx.key, &id, cx.now as f64).await?;
        // A tool call waiting for an approval would keep the turn alive.
        cx.requests.stop(cx.key);
        if !ended(cx, patience).await {
            return Ok(Reset::Stopping);
        }
    }
    let (title, note) = clean_title(title);
    let (from, queued) = (cx.sid.to_owned(), title.clone());
    let rotated = store(cx, move |mailbox, k| {
        mailbox.rotate(k, &from, queued.as_deref())
    })
    .await?;
    if rotated.is_none() {
        return Ok(Reset::Stale);
    }
    cx.requests.reset(cx.key);
    let mut reply = match title {
        Some(title) => format!("✨ New session started: {title}"),
        None => "✨ New session started!".to_owned(),
    };
    reply.push_str(&note);
    Ok(Reset::Done(reply))
}

/// Wait until the generation of `cx` is over. `false` when it outlives
/// `patience`.
async fn ended(cx: &Context<'_>, patience: Duration) -> bool {
    let over = async {
        while cx
            .live
            .view(cx.key)
            .await
            .is_some_and(|view| view.generation == cx.generation)
        {
            tokio::time::sleep(JOIN_INTERVAL).await;
        }
    };
    tokio::time::timeout(patience, over).await.is_ok()
}

/// The session title to use for what the sender typed, and a note for the
/// reply when there was something but it cannot be used.
///
/// Control and invisible characters (direction marks, zero-width
/// characters) are removed and whitespace is collapsed.
fn clean_title(raw: &str) -> (Option<String>, String) {
    let visible: String = raw
        .chars()
        .filter(|c| {
            !matches!(c,
                '\0'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{7f}'
                | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{2069}'
                | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
        })
        .collect();
    let title = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars = title.chars().count();
    if raw.trim().is_empty() {
        (None, String::new())
    } else if title.is_empty() {
        (
            None,
            "\n⚠️ Title is empty after cleanup — session started untitled.".to_owned(),
        )
    } else if chars > TITLE_MAX_CHARS {
        (
            None,
            format!("\n⚠️ Title rejected: Title too long ({chars} chars, max {TITLE_MAX_CHARS})"),
        )
    } else {
        (Some(title), String::new())
    }
}

/// What `/model` was asked to do.
#[derive(Debug, PartialEq, Eq)]
enum ModelRequest {
    /// Show the choices, of this provider if one is named.
    List(Option<&'static str>),
    /// Drop the override.
    Reset,
    /// Use this model, of this provider if one is named.
    Select(String, Option<&'static str>),
}

/// Read the arguments of `/model`. The error is the reply; it never
/// contains what was typed.
fn parse_model(args: &str) -> Result<ModelRequest, &'static str> {
    let mut name: Option<&str> = None;
    let mut provider: Option<&'static str> = None;
    let mut words = args.split_whitespace();
    while let Some(word) = words.next() {
        if word.len() > MODEL_ARG_MAX_BYTES || word.contains("://") {
            return Err(MODEL_BAD_ARGS);
        }
        // Phones turn a typed "--" into a dash.
        let option = word
            .strip_prefix("--")
            .or_else(|| word.strip_prefix(['—', '–']));
        let Some(option) = option else {
            if word.starts_with('-') || name.replace(word).is_some() {
                return Err(MODEL_BAD_ARGS);
            }
            continue;
        };
        let slug = match option.split_once('=') {
            Some(("provider", slug)) => Some(slug),
            None if option == "provider" => words.next(),
            _ => None,
        };
        let slug = slug.filter(|slug| !slug.is_empty()).ok_or(MODEL_BAD_ARGS)?;
        let slug = native_provider_slug(slug).ok_or(MODEL_BAD_PROVIDER)?;
        if provider.replace(slug).is_some() {
            return Err(MODEL_BAD_ARGS);
        }
    }
    match (name, provider) {
        (None, provider) => Ok(ModelRequest::List(provider)),
        (Some(name), None) if name.eq_ignore_ascii_case("reset") => Ok(ModelRequest::Reset),
        (Some(name), Some(_)) if name.eq_ignore_ascii_case("reset") => Err(MODEL_BAD_ARGS),
        (Some(name), provider) => Ok(ModelRequest::Select(name.to_owned(), provider)),
    }
}

async fn model(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if running(cx).await {
        return Ok(MODEL_RUNNING.to_owned());
    }
    let request = match parse_model(args) {
        Ok(request) => request,
        Err(refusal) => return Ok(refusal.to_owned()),
    };
    let chosen = store(cx, |mailbox, k| mailbox.model(k)).await?;
    let (profile, secrets) = (cx.profile.clone(), cx.secrets.clone());
    match request {
        ModelRequest::List(provider) => {
            blocking(move || list_models(&profile, &secrets, chosen, provider)).await
        }
        ModelRequest::Reset => {
            let default = blocking(move || default_model(&profile, &secrets)).await?;
            if chosen.is_none() {
                return Ok(format!(
                    "No session model override is active — already using `{default}` (the \
                     channel/global default)."
                ));
            }
            if let Some(refusal) = keep_model(cx, None).await? {
                return Ok(refusal.to_owned());
            }
            Ok(format!(
                "Session model override cleared — now using `{default}` (the channel/global \
                 default). Conversation history kept."
            ))
        }
        ModelRequest::Select(name, provider) => {
            let choice =
                blocking(move || choose_model(&profile, &secrets, chosen, &name, provider)).await?;
            let choice = match choice {
                Ok(choice) => choice,
                Err(refusal) => return Ok(refusal),
            };
            if let Some(refusal) = keep_model(cx, Some(choice.stored)).await? {
                return Ok(refusal.to_owned());
            }
            Ok(choice.reply)
        }
    }
}

/// Whether a turn is running here, whatever the caller saw earlier.
async fn running(cx: &Context<'_>) -> bool {
    cx.busy || cx.live.view(cx.key).await.is_some()
}

/// Set the chat's model override, unless a turn or another session started
/// while the choice was being checked. Then the refusal is returned and
/// nothing changes.
async fn keep_model(
    cx: &Context<'_>,
    model: Option<String>,
) -> Result<Option<&'static str>, String> {
    if running(cx).await {
        return Ok(Some(MODEL_RUNNING));
    }
    if current_sid(cx).await? != cx.sid {
        return Ok(Some(MODEL_MOVED));
    }
    store(cx, move |mailbox, k| mailbox.set_model(k, model.as_deref())).await?;
    Ok(None)
}

/// The model this profile uses without an override.
fn default_model(profile: &ProfileInfo, secrets: &ProfileSecrets) -> String {
    resolve_chat_model(&profile.home, profile.python_root.as_deref(), secrets)
}

/// The current selection and the models of its provider, or of
/// `provider`. Blocking.
fn list_models(
    profile: &ProfileInfo,
    secrets: &ProfileSecrets,
    chosen: Option<String>,
    provider: Option<&'static str>,
) -> String {
    let home = profile.home.as_path();
    let current = chosen.unwrap_or_else(|| default_model(profile, secrets));
    let current_provider = resolved_route_provider_at(home, &current);
    let listing = match provider {
        Some(slug) => model_listing_for_provider_at(home, secrets, slug, &current),
        None => model_listing_at(home, secrets, &current),
    };
    let bare = normalize_model_for_provider(&current, &current_provider);
    let here = listing.provider == current_provider;
    let is_current = |id: &str| here && (id == current || id == bare);
    let shown = if here && listing.models.iter().any(|model| model.id == current) {
        current.as_str()
    } else {
        &bare
    };
    let mut lines = vec![
        format!("Current: `{shown}` on {current_provider}"),
        String::new(),
        format!(
            "Models on {} ({}):",
            listing.provider,
            listing.source.label()
        ),
    ];
    for model in listing.models.iter().take(MODEL_LIST_MAX) {
        let mark = if is_current(&model.id) {
            " (current)"
        } else {
            ""
        };
        lines.push(format!("• `{}`{mark}", model.id));
    }
    if listing.models.is_empty() {
        lines.push("none".to_owned());
    }
    let hidden = listing.models.len().saturating_sub(MODEL_LIST_MAX);
    if hidden > 0 {
        lines.push(format!(" (+{hidden} more)"));
    }
    if let Some(notice) = usable_notice(&listing) {
        lines.push(notice.to_owned());
    }
    lines.push(String::new());
    lines.push(MODEL_USAGE.to_owned());
    lines.join("\n")
}

/// The listing's notice, unless it invites names that are not listed:
/// this command refuses those.
fn usable_notice(listing: &ModelListing) -> Option<&str> {
    listing
        .notice
        .as_deref()
        .filter(|notice| !notice.contains("Type /model"))
}

/// A checked model choice.
struct Choice {
    /// What the route keeps.
    stored: String,
    /// What the sender is told once it is kept.
    reply: String,
}

/// Check model `name` against its provider: the provider is supported, the
/// profile can sign in to it, and it lists the model. The inner error is
/// the refusal. Blocking; changes nothing.
fn choose_model(
    profile: &ProfileInfo,
    secrets: &ProfileSecrets,
    chosen: Option<String>,
    name: &str,
    provider: Option<&'static str>,
) -> Result<Choice, String> {
    let home = profile.home.as_path();
    let configured = config_model_provider_at(home);
    // A bare name stays with the provider the chat uses now.
    let usual = match &chosen {
        Some(model) => Some(resolved_route_provider_at(home, model)),
        None => configured.clone(),
    };
    let Ok(wire) = chat_wire_for_at(provider, usual.as_deref(), name) else {
        return Err(MODEL_BAD_PROVIDER.to_owned());
    };
    let slug = wire.label();
    // The reason names files on the host, so the chat gets its own text.
    // No network is used, and an unusable provider is never contacted.
    if make_transport_with_provider(name, home, secrets, Some(slug)).is_err() {
        return Err(format!(
            "Model unchanged. This profile has no credentials for {slug}; its operator can add \
             them."
        ));
    }
    let current = chosen.unwrap_or_else(|| default_model(profile, secrets));
    let listing = model_listing_for_provider_at(home, secrets, slug, &current);
    let Some(model) = listed(&listing, name, slug) else {
        let mut refusal = MODEL_NOT_LISTED.to_owned();
        if let Some(notice) = usable_notice(&listing) {
            refusal.push('\n');
            refusal.push_str(notice);
        }
        return Err(refusal);
    };
    // A provider's own endpoint takes the qualified name, which survives a
    // later change of the configured provider. Any other endpoint gets the
    // name exactly as it is stored.
    let stored = if is_native_model_endpoint(&endpoint(wire, home, secrets), slug) {
        format!("{slug}/{}", model.id)
    } else {
        model.id.clone()
    };
    if chat_wire_for_at(None, configured.as_deref(), &stored) != Ok(wire) {
        return Err(MODEL_UNROUTABLE.to_owned());
    }
    let mut reply = format!("Model switched to `{}`\nProvider: {slug}", model.id);
    if let Some(tokens) = model.context_length {
        reply.push_str(&format!("\nContext: {} tokens", grouped(tokens)));
    }
    if let Some(notice) = usable_notice(&listing) {
        reply.push('\n');
        reply.push_str(notice);
    }
    reply.push_str("\n_(this chat only — `/model reset` returns to the default)_");
    Ok(Choice { stored, reply })
}

/// The listed model `name` stands for: its exact id first, then the id
/// without the provider's prefix, then either in another case.
fn listed<'a>(listing: &'a ModelListing, name: &str, slug: &str) -> Option<&'a ListedModel> {
    let bare = normalize_model_for_provider(name, slug);
    let find = |same: &dyn Fn(&str) -> bool| listing.models.iter().find(|model| same(&model.id));
    find(&|id| id == name)
        .or_else(|| find(&|id| id == bare))
        .or_else(|| find(&|id| id.eq_ignore_ascii_case(name) || id.eq_ignore_ascii_case(&bare)))
}

/// The endpoint a chat turn on `wire` uses, as the turn factory resolves
/// it. A Codex base URL counts only when Codex is the configured provider.
fn endpoint(wire: JudgeWire, home: &std::path::Path, secrets: &ProfileSecrets) -> String {
    match wire {
        JudgeWire::OpenAi => resolve_judge_base(wire, "", home, secrets),
        JudgeWire::Anthropic => {
            config_base_url_at(home).unwrap_or_else(|| JUDGE_ANTHROPIC_BASE_URL.to_owned())
        }
        JudgeWire::Codex => config_model_provider_at(home)
            .filter(|slug| native_provider_slug(slug) == Some(wire.label()))
            .and_then(|_| config_base_url_at(home))
            .unwrap_or_else(|| JUDGE_CODEX_BASE_URL.to_owned()),
    }
}

/// `1234567` as `1,234,567`.
fn grouped(number: usize) -> String {
    let digits = number.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// The session the route has right now, which may be newer than `cx`.
async fn current_sid(cx: &Context<'_>) -> Result<String, String> {
    let sid = store(cx, |mailbox, k| mailbox.route(k, false)).await?;
    Ok(sid.as_str().to_owned())
}

/// Run one mailbox operation on this route off the reactor.
async fn store<T: Send + 'static>(
    cx: &Context<'_>,
    operation: impl FnOnce(&Mailbox, &str) -> StoreResult<T> + Send + 'static,
) -> Result<T, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || operation(&mailbox, &k))
        .await?
        .map_err(|err| format!("messaging store: {err}"))
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{Read as _, Write as _};
    use std::sync::Arc;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::{ChatGate, ProcessEnvSnapshot, make_transport};
    use hermes_contracts::{EnsureSessionRequest, MessageRecord, SessionId, ToolCall};
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, Event, InboundMessage, Kind,
        OutboundMessage, PlatformAdapter, ReceiptId, Route,
    };
    use hermes_store::{MessageRepo as _, SessionRepo as _, StoreHolder};
    use serde_json::{Value, json};

    use crate::commands::parse;
    use crate::delivery::Outbox;
    use crate::messaging::approvals::{PromptGate, Requests, SLASH_CONFIRM_SECONDS};
    use crate::messaging::busy::{Action, Arrival, Lease, Live, Mode, Outcome, Queued, Turn};
    use crate::state::RuntimeState;

    const NOW: i64 = 1_000;
    const PROMPT: &str = "⚠️ **Confirm /new**\n\nThis starts a fresh session and discards the \
         current conversation history.\n\nChoose:\n• **Approve Once** — proceed this time only\n• \
         **Always Approve** — proceed and silence this prompt permanently\n• **Cancel** — keep \
         current conversation\n\n_Text fallback: reply `/approve`, `/always`, or `/cancel`._";

    /// One profile with its chats. Commands run as `actor` in `chat`, with
    /// the session id and generation the chat has at that moment.
    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Arc<Live>,
        requests: Arc<Requests>,
    }

    /// A profile whose credentials are exactly `vars`.
    fn rig(vars: &[(&str, &str)]) -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(vars.iter().copied());
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config: json!({}),
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: AdapterRegistry::new(),
            live: Arc::new(Live::new(0.0)),
            requests: Arc::new(Requests::new()),
            home,
        }
    }

    fn key(chat: &str) -> String {
        json!(["telegram", "main", chat, "dm", null, null]).to_string()
    }

    fn event(chat: &str, actor: &str, text: &str) -> Event {
        Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: chat.to_owned(),
            user_id: actor.to_owned(),
            text: text.to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: NOW as f64,
        })
    }

    /// What a test changes about the moment a command is handled.
    #[derive(Default)]
    struct Moment {
        sid: Option<String>,
        generation: Option<u64>,
        later: i64,
        confirmed: bool,
    }

    impl Rig {
        fn sid(&self, chat: &str) -> String {
            self.mailbox
                .route(&key(chat), false)
                .unwrap()
                .as_str()
                .to_owned()
        }

        async fn send(
            &self,
            chat: &str,
            actor: &str,
            text: &str,
        ) -> Result<Option<Effect>, String> {
            self.send_at(chat, actor, text, Moment::default()).await
        }

        async fn send_at(
            &self,
            chat: &str,
            actor: &str,
            text: &str,
            moment: Moment,
        ) -> Result<Option<Effect>, String> {
            let event = event(chat, actor, text);
            let k = key(chat);
            let sid = moment.sid.unwrap_or_else(|| self.sid(chat));
            let view = self.live.view(&k).await;
            let generation = moment
                .generation
                .unwrap_or_else(|| view.as_ref().map_or(0, |v| v.generation));
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &k,
                sid: &sid,
                generation,
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW + moment.later,
                busy: view.is_some(),
                operator: false,
                confirmed: moment.confirmed,
            };
            dispatch(&cx, &parse(text).expect("a command")).await
        }

        async fn reply(&self, chat: &str, actor: &str, text: &str) -> String {
            match self.send(chat, actor, text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn asks(&self, chat: &str, actor: &str, text: &str) {
            assert_eq!(
                self.send(chat, actor, text).await,
                Ok(Some(Effect::Confirm(PROMPT.to_owned()))),
                "{text}"
            );
        }

        fn model(&self, chat: &str) -> Option<String> {
            Mailbox::open(self.home.path())
                .unwrap()
                .model(&key(chat))
                .unwrap()
        }

        fn config_file(&self, text: &str) {
            std::fs::write(self.home.path().join("config.yaml"), text).unwrap();
        }

        /// Run a turn in `chat`, up to the point where the agent works.
        async fn running(&self, chat: &str) -> (Lease, Turn) {
            let k = key(chat);
            let arrival = arrival(chat, "first", Mode::Queue);
            let admitted = self.live.accept(&self.mailbox, arrival).await.unwrap();
            let lease = admitted.lease.expect("an idle chat");
            let turn = self.live.begin(&self.mailbox, &lease).await.unwrap();
            let turn = turn.expect("a waiting row");
            let sid = self.mailbox.route(&k, false).unwrap();
            assert!(self.live.running(&turn, sid.as_str()).await);
            (lease, turn)
        }
    }

    fn arrival(chat: &str, text: &str, mode: Mode) -> Arrival {
        Arrival {
            k: key(chat),
            id: json!(["telegram", "main", chat, text]).to_string(),
            mode,
            queued: Queued {
                event: event(chat, "u1", text),
                model: None,
                parent: None,
                fork: false,
            },
            now: NOW as f64,
        }
    }

    /// A models endpoint on loopback that lists `ids` to every request.
    /// Returns its base URL.
    fn models_endpoint(ids: &[&str]) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let rows: Vec<Value> = ids.iter().map(|id| json!({ "id": id })).collect();
        let body = json!({ "data": rows }).to_string();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut head = [0u8; 4096];
                let _ = stream.read(&mut head);
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        base
    }

    const TWO_MODELS: [&str; 2] = ["alpha-1", "beta-2"];

    /// A profile signed in to an OpenAI-compatible endpoint that serves
    /// [`TWO_MODELS`] and is configured for the first.
    fn model_rig() -> Rig {
        let base = models_endpoint(&TWO_MODELS);
        let rig = rig(&[
            ("OPENAI_API_KEY", "sk-test"),
            ("HERMES_LLM_BASE_URL", &base),
        ]);
        rig.config_file("model:\n  provider: openai\n  default: alpha-1\n");
        rig
    }

    #[tokio::test]
    async fn new_cancel_and_confirm() {
        let rig = rig(&[]);
        let old = rig.sid("A");
        let session = SessionId::new(old.as_str());
        let store = StoreHolder::open_own_db(&rig.home.path().join("state.db")).unwrap();
        store
            .ensure_session(&EnsureSessionRequest {
                session_id: session.clone(),
                source: "telegram".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .unwrap();
        store
            .append_messages(&hermes_contracts::AppendMessagesRequest {
                session_id: session.clone(),
                messages: vec![MessageRecord {
                    role: "user".to_owned(),
                    content: Some("remember me".to_owned()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 1.0,
                    message_uid: None,
                }],
            })
            .unwrap();
        let before = store.load_messages(&session).unwrap();
        assert_eq!(before.len(), 1);

        rig.asks("A", "u1", "/new name").await;
        assert_eq!(rig.sid("A"), old, "asking changes nothing");
        assert_eq!(
            rig.reply("A", "u1", "/cancel").await,
            "🟡 /new cancelled. Conversation unchanged."
        );
        assert_eq!(rig.sid("A"), old);
        // Nothing is pending any more: the answer is not ours.
        assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));
        assert_eq!(rig.sid("A"), old);

        rig.asks("A", "u1", "/reset").await;
        assert_eq!(rig.sid("A"), old, "the original session until confirmed");
        assert_eq!(
            rig.reply("A", "u1", "/approve").await,
            "✨ New session started!"
        );
        let new = rig.sid("A");
        assert_ne!(new, old);
        // One approval, one reset.
        assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));
        assert_eq!(rig.sid("A"), new);
        assert_eq!(store.load_messages(&session).unwrap(), before);
    }

    #[tokio::test]
    async fn model_scoped() {
        let rig = model_rig();
        let (a, b) = (rig.sid("A"), rig.sid("B"));
        let reply = rig.reply("A", "u1", "/model beta-2").await;
        assert!(
            reply.starts_with("Model switched to `beta-2`\nProvider: openai"),
            "{reply}"
        );

        // A fresh mailbox, as after a restart, sees it for A alone.
        assert_eq!(rig.model("A").as_deref(), Some("beta-2"));
        assert_eq!(rig.model("B"), None);
        assert_eq!((rig.sid("A"), rig.sid("B")), (a, b), "sessions are kept");
        let listing = rig.reply("A", "u1", "/model").await;
        assert!(listing.contains("Current: `beta-2` on openai"), "{listing}");
        let listing = rig.reply("B", "u1", "/model").await;
        assert!(
            listing.contains("Current: `alpha-1` on openai"),
            "{listing}"
        );
    }

    #[tokio::test]
    async fn model_running() {
        const BUSY: &str = "Agent is running — wait or /stop first, then switch models.";
        let rig = model_rig();
        let k = key("A");
        rig.sid("A");
        rig.mailbox.set_model(&k, Some("alpha-1")).unwrap();
        let (lease, turn) = rig.running("A").await;
        for text in ["/model beta-2", "/model reset", "/model"] {
            assert_eq!(rig.reply("A", "u1", text).await, BUSY, "{text}");
            assert_eq!(rig.model("A").as_deref(), Some("alpha-1"), "{text}");
        }
        assert!(!turn.cancel.is_cancelled(), "the turn is left alone");

        // Another chat is not affected, and A may switch once it is idle.
        rig.reply("B", "u1", "/model beta-2").await;
        rig.live
            .complete(&rig.mailbox, &lease, &turn, Outcome::Done, NOW as f64)
            .await
            .unwrap();
        rig.reply("A", "u1", "/model beta-2").await;
        assert_eq!(rig.model("A").as_deref(), Some("beta-2"));
    }

    /// Adapter that accepts every send and receives nothing.
    struct Silent;

    #[async_trait]
    impl PlatformAdapter for Silent {
        fn platform(&self) -> &str {
            "telegram"
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Ok("r".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities::text_only()
        }
        async fn send_to(
            &self,
            _route: &Route,
            _msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            Ok("r".to_owned())
        }
    }

    impl Rig {
        /// A tool call of `turn` that waits for u1's approval.
        async fn tool_call(&self, chat: &str, turn: &Turn) -> tokio::task::JoinHandle<bool> {
            let mut registry = AdapterRegistry::new();
            registry.register_shared(Arc::new(Silent)).unwrap();
            let gate = PromptGate::new(
                Arc::clone(&self.requests),
                Outbox::new(Arc::new(registry), self.mailbox.clone()),
                "telegram",
                Route {
                    chat: chat.to_owned(),
                    kind: Kind::Dm,
                    thread: None,
                    scope: None,
                },
                Snapshot {
                    k: key(chat),
                    sid: self.sid(chat),
                    generation: turn.generation,
                    actor: "u1".to_owned(),
                },
            );
            let waiting = self.requests.pending() + 1;
            let asked = tokio::spawn(async move {
                let call = ToolCall {
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "rm -rf build" }),
                };
                gate.ask(&call, "dangerous").await
            });
            tokio::time::timeout(JOIN_TIMEOUT, async {
                while self.requests.pending() < waiting {
                    tokio::time::sleep(JOIN_INTERVAL).await;
                }
            })
            .await
            .expect("the tool call asks");
            asked
        }

        /// End `turn` as soon as it is cancelled, as its worker would.
        fn worker(&self, lease: Lease, turn: Turn) -> tokio::task::JoinHandle<()> {
            let (live, mailbox) = (Arc::clone(&self.live), self.mailbox.clone());
            tokio::spawn(async move {
                turn.cancel.cancelled().await;
                live.complete(&mailbox, &lease, &turn, Outcome::Cancelled, NOW as f64)
                    .await
                    .unwrap();
            })
        }
    }

    #[tokio::test]
    async fn new_title_is_queued_for_the_new_session() {
        let rig = rig(&[]);
        let long = "x".repeat(TITLE_MAX_CHARS + 1);
        for (typed, reply, title) in [
            (
                "/new  Trip\u{200b} to\n \u{202e}Rome",
                "✨ New session started: Trip to Rome".to_owned(),
                Some("Trip to Rome"),
            ),
            (
                "/new \u{200b}",
                "✨ New session started!\n⚠️ Title is empty after cleanup — session started \
                 untitled."
                    .to_owned(),
                None,
            ),
            (
                &format!("/new {long}"),
                "✨ New session started!\n⚠️ Title rejected: Title too long (101 chars, max 100)"
                    .to_owned(),
                None,
            ),
        ] {
            let old = rig.sid("A");
            rig.asks("A", "u1", typed).await;
            assert_eq!(rig.reply("A", "u1", "/approve").await, reply);
            let new = rig.sid("A");
            assert_ne!(new, old);
            let queued = rig.mailbox.pending_title(&key("A"), &new).unwrap();
            assert_eq!(queued.as_deref(), title);
        }
    }

    #[tokio::test]
    async fn new_confirmation_is_bound() {
        let rig = rig(&[]);
        let old = rig.sid("A");
        rig.sid("B");

        // Another user and another chat have nothing to answer.
        rig.asks("A", "u1", "/new").await;
        for answer in ["/approve", "/always", "/cancel", "/deny"] {
            assert_eq!(rig.send("A", "u2", answer).await, Ok(None), "{answer}");
            assert_eq!(rig.send("B", "u1", answer).await, Ok(None), "{answer}");
        }
        assert_eq!(
            rig.reply("A", "u1", "/deny").await,
            "🟡 /new cancelled. Conversation unchanged."
        );

        // Another generation, another session, or too late: it is void.
        for answer in ["/approve", "/always"] {
            for moment in [
                Moment {
                    generation: Some(1),
                    ..Moment::default()
                },
                Moment {
                    sid: Some("another".to_owned()),
                    ..Moment::default()
                },
                Moment {
                    later: SLASH_CONFIRM_SECONDS + 1,
                    ..Moment::default()
                },
            ] {
                rig.asks("A", "u1", "/new").await;
                assert_eq!(
                    rig.send_at("A", "u1", answer, moment).await,
                    Ok(Some(Effect::Reply(EXPIRED.to_owned())))
                );
                assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));
                assert_eq!(rig.sid("A"), old);
            }
        }

        // The route moved although the answer still names the old session.
        rig.asks("A", "u1", "/new").await;
        rig.mailbox.route(&key("A"), true).unwrap();
        let moved = rig.sid("A");
        let late = Moment {
            sid: Some(old),
            ..Moment::default()
        };
        assert_eq!(
            rig.send_at("A", "u1", "/approve", late).await,
            Ok(Some(Effect::Reply(EXPIRED.to_owned())))
        );
        assert_eq!(rig.sid("A"), moved);
        // None of the refused /always answers was remembered.
        rig.asks("A", "u1", "/new").await;
    }

    #[tokio::test]
    async fn new_always_is_remembered_for_one_actor_and_chat() {
        let rig = rig(&[]);
        rig.asks("A", "u1", "/new").await;
        assert_eq!(
            rig.reply("A", "u1", "/always").await,
            "✨ New session started!\n/new will not ask you again in this chat."
        );
        let sid = rig.sid("A");
        assert_eq!(
            rig.reply("A", "u1", "/reset again").await,
            "✨ New session started: again"
        );
        assert_ne!(rig.sid("A"), sid, "it outlives the reset");
        rig.asks("A", "u2", "/new").await;
        rig.asks("B", "u1", "/new").await;
    }

    #[tokio::test]
    async fn new_asks_unless_it_is_switched_off() {
        let mut rig = rig(&[]);
        for (switch, asks) in [
            (json!(null), true),
            (json!(true), true),
            (json!("on"), true),
            (json!(false), false),
            (json!("false"), false),
        ] {
            rig.config = json!({ "approvals": { "destructive_slash_confirm": switch } });
            if asks {
                rig.asks("A", "u1", "/new").await;
            } else {
                assert_eq!(
                    rig.reply("A", "u1", "/new").await,
                    "✨ New session started!"
                );
            }
        }
        rig.config = json!({});
        let confirmed = Moment {
            confirmed: true,
            ..Moment::default()
        };
        assert_eq!(
            rig.send_at("A", "u1", "/new", confirmed).await,
            Ok(Some(Effect::Reply("✨ New session started!".to_owned())))
        );
    }

    #[tokio::test]
    async fn new_ends_the_running_turn_first() {
        let rig = rig(&[]);
        let k = key("A");
        let old = rig.sid("A");
        let fingerprint = "a".repeat(64);
        rig.mailbox.set_model(&k, Some("openai/x")).unwrap();
        rig.mailbox.grant(&k, "u1", &fingerprint, &old).unwrap();
        let (lease, turn) = rig.running("A").await;
        let steer = arrival("A", "steered", Mode::Steer);
        let steered = rig.live.accept(&rig.mailbox, steer).await.unwrap();
        assert_eq!(steered.action, Action::Steered);
        let steered = turn.seq + 1;
        let tool = rig.tool_call("A", &turn).await;
        let cancel = turn.cancel.clone();

        // A plain answer could mean the tool call as well.
        rig.asks("A", "u1", "/new").await;
        let unclear = rig.reply("A", "u1", "/approve").await;
        assert!(unclear.contains("Nothing was changed"), "{unclear}");
        assert!(!cancel.is_cancelled());
        assert_eq!((rig.requests.pending(), rig.sid("A")), (1, old.clone()));

        // /always can only mean /new. The worker notices the cancel, and
        // the route moves when it is done.
        let worker = rig.worker(lease, turn);
        let reply = rig.reply("A", "u1", "/always").await;
        assert!(reply.starts_with("✨ New session started!"), "{reply}");
        assert!(worker.is_finished() || rig.live.view(&k).await.is_none());
        worker.await.unwrap();
        assert!(cancel.is_cancelled());
        assert!(!tool.await.unwrap(), "the tool call is denied");
        assert_ne!(rig.sid("A"), old);
        assert_eq!(
            rig.mailbox.state(steered).unwrap().as_deref(),
            Some("cancelled")
        );
        assert_eq!(rig.model("A"), None);
        let granted = rig.mailbox.granted(&k, "u1", &fingerprint, &old);
        assert!(!granted.unwrap());
    }

    #[tokio::test]
    async fn new_waits_for_the_turn_to_end() {
        let rig = rig(&[]);
        let k = key("A");
        let old = rig.sid("A");
        let (lease, turn) = rig.running("A").await;
        let event = event("A", "u1", "/new");
        let cx = Context {
            profile: &rig.profile,
            secrets: &rig.secrets,
            config: &rig.config,
            event: &event,
            key: &k,
            sid: &old,
            generation: turn.generation,
            mailbox: &rig.mailbox,
            state: &rig.state,
            registry: &rig.registry,
            live: &rig.live,
            requests: &rig.requests,
            account: "main",
            now: NOW,
            busy: true,
            operator: false,
            confirmed: true,
        };
        let briefly = Duration::from_millis(50);
        assert_eq!(reset(&cx, "", briefly).await, Ok(Reset::Stopping));
        assert!(turn.cancel.is_cancelled());
        assert_eq!(rig.sid("A"), old, "the old turn still owns the session");

        rig.live
            .complete(&rig.mailbox, &lease, &turn, Outcome::Cancelled, NOW as f64)
            .await
            .unwrap();
        let done = reset(&cx, "", briefly).await.unwrap();
        assert_eq!(done, Reset::Done("✨ New session started!".to_owned()));
        assert_ne!(rig.sid("A"), old);
    }

    #[tokio::test]
    async fn new_is_not_acknowledged_when_the_store_fails() {
        let rig = rig(&[]);
        let old = rig.sid("A");
        rig.asks("A", "u1", "/new").await;
        let here = || Moment {
            sid: Some(old.clone()),
            ..Moment::default()
        };
        let (path, aside) = (rig.mailbox.path(), rig.home.path().join("aside"));
        std::fs::rename(path, &aside).unwrap();
        std::fs::create_dir(path).unwrap();
        let failed = rig.send_at("A", "u1", "/approve", here()).await;
        assert!(failed.is_err(), "{failed:?}");
        std::fs::remove_dir(path).unwrap();
        std::fs::rename(&aside, path).unwrap();

        // Nothing moved, and the sender can simply answer again.
        assert_eq!(rig.sid("A"), old);
        assert_eq!(
            rig.reply("A", "u1", "/approve").await,
            "✨ New session started!"
        );
        assert_ne!(rig.sid("A"), old);
    }

    #[tokio::test]
    async fn model_refusals_change_nothing() {
        let rig = model_rig();
        rig.reply("A", "u1", "/model beta-2").await;
        for (typed, reply) in [
            ("/model https://evil.example/v1", MODEL_BAD_ARGS),
            ("/model x --base-url http://evil.example", MODEL_BAD_ARGS),
            ("/model x --api-key sk-typed", MODEL_BAD_ARGS),
            ("/model --api-key=sk-typed", MODEL_BAD_ARGS),
            ("/model alpha-1 sk-typed", MODEL_BAD_ARGS),
            ("/model alpha-1 --provider", MODEL_BAD_ARGS),
            ("/model reset --provider openai", MODEL_BAD_ARGS),
            ("/model x --provider openrouter", MODEL_BAD_PROVIDER),
            ("/model --provider sk-typed", MODEL_BAD_PROVIDER),
            ("/model sk-typed", MODEL_NOT_LISTED),
        ] {
            let got = rig.reply("A", "u1", typed).await;
            assert_eq!(got, reply, "{typed}");
            assert!(!got.contains("sk-typed") && !got.contains("evil"), "{got}");
            assert_eq!(rig.model("A").as_deref(), Some("beta-2"), "{typed}");
        }
        for slug in ["anthropic", "openai-codex"] {
            let got = rig
                .reply("A", "u1", &format!("/model x --provider {slug}"))
                .await;
            assert!(got.contains(&format!("no credentials for {slug}")), "{got}");
            assert!(!got.contains(rig.home.path().to_str().unwrap()), "{got}");
            assert_eq!(rig.model("A").as_deref(), Some("beta-2"));
        }
    }

    #[tokio::test]
    async fn model_of_another_provider_is_kept_qualified() {
        let rig = model_rig();
        std::fs::write(
            rig.home.path().join("auth.json"),
            json!({ "providers": { "openai-codex": { "tokens": { "access_token": "fake" } } } })
                .to_string(),
        )
        .unwrap();
        let reply = rig
            .reply("A", "u1", "/model gpt-6-sol —provider codex")
            .await;
        assert!(
            reply.starts_with("Model switched to `gpt-6-sol`\nProvider: openai-codex"),
            "{reply}"
        );
        let stored = rig.model("A").unwrap();
        assert_eq!(stored, "openai-codex/gpt-6-sol");
        assert!(make_transport(&stored, rig.home.path(), &rig.secrets).is_ok());

        // A bare name stays with that provider; naming one leaves it.
        rig.reply("A", "u1", "/model gpt-6-luna").await;
        assert_eq!(rig.model("A").as_deref(), Some("openai-codex/gpt-6-luna"));
        assert_eq!(
            rig.reply("A", "u1", "/model alpha-1").await,
            MODEL_NOT_LISTED
        );
        let listing = rig.reply("A", "u1", "/model").await;
        assert!(
            listing.contains("Current: `gpt-6-luna` on openai-codex"),
            "{listing}"
        );
        assert!(listing.contains("• `gpt-6-luna` (current)"), "{listing}");
        let other = rig.reply("A", "u1", "/model --provider=openai").await;
        assert!(
            other.contains("Models on openai (live):\n• `alpha-1`"),
            "{other}"
        );
        rig.reply("A", "u1", "/model openai/ALPHA-1").await;
        assert_eq!(rig.model("A").as_deref(), Some("alpha-1"));
        let kept = std::fs::read_to_string(rig.home.path().join("config.yaml")).unwrap();
        assert_eq!(kept, "model:\n  provider: openai\n  default: alpha-1\n");
    }

    #[tokio::test]
    async fn model_reset_returns_to_the_default() {
        let rig = model_rig();
        let sid = rig.sid("A");
        assert_eq!(
            rig.reply("A", "u1", "/model reset").await,
            "No session model override is active — already using `alpha-1` (the channel/global \
             default)."
        );
        rig.reply("A", "u1", "/model beta-2").await;
        assert_eq!(
            rig.reply("A", "u1", "/model reset").await,
            "Session model override cleared — now using `alpha-1` (the channel/global default). \
             Conversation history kept."
        );
        assert_eq!((rig.model("A"), rig.sid("A")), (None, sid));
    }

    #[test]
    fn model_listing_is_bounded_and_counts_are_grouped() {
        let ids: Vec<String> = (0..MODEL_LIST_MAX + 3)
            .map(|n| format!("m-{n:02}"))
            .collect();
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let base = models_endpoint(&ids);
        let rig = rig(&[
            ("OPENAI_API_KEY", "sk-test"),
            ("HERMES_LLM_BASE_URL", &base),
        ]);
        let text = list_models(&rig.profile, &rig.secrets, Some("m-01".to_owned()), None);
        assert_eq!(text.matches('•').count(), MODEL_LIST_MAX, "{text}");
        assert!(text.contains("(+3 more)"), "{text}");
        assert!(text.contains("• `m-01` (current)"), "{text}");
        for (number, shown) in [(7, "7"), (128_000, "128,000"), (1_050_000, "1,050,000")] {
            assert_eq!(grouped(number), shown);
        }
    }
}
