//! The commands that only look: `/whoami`, `/profile`, `/platforms`,
//! `/version`, `/debug`, `/status`, `/agents` (and its alias `/tasks`),
//! `/context` (`/ctx`), `/usage`, `/billing` and `/insights`.
//!
//! **Ownership.** What a chat is told about sessions covers those its route
//! has had, as recorded in the mailbox ([`Mailbox::owned`]). Their ids are
//! part of every query on the transcript store, so nothing of another chat,
//! of the terminal or of a scheduled job is ever read for an answer. That
//! holds for the current session too: an id the route does not own reads
//! like a session in which nothing was said.
//!
//! **Figures.** Token counts are those the provider reported. Where none
//! were recorded the reply says so and gives an estimate, marked with `~`.
//! A cost nobody recorded is unavailable, never zero.
//!
//! **Disclosure.** Replies name the bound profile, never another one, and
//! carry no path, process id, credential or log text. Reading creates
//! nothing: a profile without a transcript store has an empty history.
//!
//! [`Mailbox::owned`]: hermes_store::messaging::Mailbox::owned

use hermes_agent::policy::estop_is_engaged;
use hermes_agent::turn_factory::resolve_chat_model;
use hermes_context::estimate_messages_tokens_rough;
use hermes_contracts::SessionId;
use hermes_gateway::Kind;
use hermes_store::{ReadOnlyStore, StoreResult};
use serde_json::json;

use super::preferences::{SlashAccess, access};
use super::{Command, Context, Effect, truthy};
use crate::dashboard_api_ops::{
    USAGE_DEFAULT_DAYS, USAGE_MAX_DAYS, UsageReport, UsageSum, owned_usage,
};
use crate::messaging::busy::{Phase, View};
use crate::state::HEALTHY_PLATFORM_STATES;

/// The profile's transcript store.
const STATE_DB_FILE: &str = "state.db";
const SECONDS_PER_DAY: i64 = 86_400;
/// Most rows one section of a list shows.
const LIST_MAX: usize = 12;
/// Most models `/insights` lists.
const MODELS_MAX: usize = 5;
/// Longest outside text repeated in a reply, in characters.
const ECHO_MAX_CHARS: usize = 100;
/// Smallest cost the four decimals of a reply can show.
const COST_MIN_SHOWN: f64 = 0.0001;

const NONE: &str = "(none)";
const UNAVAILABLE: &str = "unavailable";
const NO_USAGE: &str = "No usage data available for this session.";
const RESET_UNAVAILABLE: &str =
    "Banked usage resets are not available from this chat. Nothing was changed.";
const NO_BALANCE: &str = "Provider balance unavailable.";
const BILLING_UNAVAILABLE: &str =
    "Top-ups and plan changes are not available from this chat. Nothing was changed.";
const BILLING_USAGE: &str = "Usage: /billing [topup|upgrade]";
const INSIGHTS_USAGE: &str = "Usage: `/insights [days]`";
const PLATFORMS_USAGE: &str = "Usage: `/platforms [list]`";
const PLATFORMS_FIXED: &str =
    "Pausing or resuming a platform is not available from this chat. Nothing was changed.";
const DEBUG_NO_UPLOAD: &str = "Nothing was uploaded. This gateway sends no debug reports; \
     `/debug` shows its counts and capabilities here.";
const CONTEXT_SCOPE: &str = "_(Estimated from the saved conversation; the system prompt and tool \
     definitions are not included.)_";

/// How a permission key that is not a command's name is typed, as a refusal
/// shows it too.
const KEY_FORMS: [(&str, &str); 4] = [
    ("goal-add", "/goal add|remove|subgoals"),
    ("model-runtime", "/model --runtime"),
    ("status-egress", "/status (egress)"),
    ("help-pages", "/help <page>"),
];

/// Handle `cmd` when it belongs to this module; `None` for every other
/// command. Nothing here changes anything. An `Err` means a store could not
/// be read.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let args = cmd.args.trim();
    let reply = match cmd.name.as_str() {
        "whoami" => whoami(cx),
        "profile" => format!("👤 **Profile:** `{}`", plain(&cx.profile.name)),
        "platforms" => platforms(cx, args),
        "version" => format!(
            "Hermes Agent v{}",
            cx.state.profile_view(&cx.profile.home).version
        ),
        "debug" => debug(cx, args).await?,
        "status" => status(cx, cmd).await?,
        "agents" => agents(cx).await?,
        "context" => context(cx).await?,
        "usage" => usage(cx, args).await?,
        "billing" => billing(cx, args).await?,
        "insights" => insights(cx, args).await?,
        _ => return Ok(None),
    };
    Ok(Some(Effect::Reply(reply)))
}

// ------------------------------------------------- sender and daemon

/// Who the sender is here, and which commands they can run.
fn whoami(cx: &Context<'_>) -> String {
    let (message, route) = (&cx.event.msg, &cx.event.route);
    let scope = if route.kind == Kind::Dm {
        "DM"
    } else {
        "group/channel"
    };
    let mut lines = vec![
        format!("**You** — {} ({scope})", plain(&message.platform)),
        format!("User ID: `{}`", plain(&message.user_id)),
        format!("Chat: `{}`", plain(&route.chat)),
        match &route.thread {
            Some(thread) => format!("Thread: `{}`", plain(thread)),
            None => "Thread: none".to_owned(),
        },
    ];
    let slash = SlashAccess::of(cx.config, cx.event);
    lines.push(match slash.granted() {
        _ if cx.operator => "Tier: **admin**\nSlash commands: all available".to_owned(),
        None => "Tier: unrestricted (no admin list configured for this scope)\n\
                 Slash commands: all except those for operators of this bot"
            .to_owned(),
        Some(granted) => {
            let mut keys: Vec<&str> = granted
                .iter()
                .map(String::as_str)
                .filter(|key| !matches!(*key, "help" | "whoami"))
                .collect();
            keys.sort_unstable();
            let keys = ["help", "whoami"].into_iter().chain(keys);
            let typed: Vec<String> = keys.map(key_form).collect();
            format!(
                "Tier: user\nSlash commands you can run: {}",
                typed.join(", ")
            )
        }
    });
    lines.join("\n")
}

/// How the command behind a permission key is typed.
fn key_form(key: &str) -> String {
    KEY_FORMS
        .iter()
        .find(|(known, _)| *known == key)
        .map_or_else(
            || format!("/{}", plain(key)),
            |(_, form)| (*form).to_owned(),
        )
}

fn healthy(state: &str) -> bool {
    HEALTHY_PLATFORM_STATES.contains(&state)
}

/// The profile's connected platforms, separated by commas.
fn connected(cx: &Context<'_>) -> String {
    let platforms = cx.state.profile_platforms(&cx.profile.home);
    let names: Vec<String> = platforms
        .iter()
        .filter(|(_, state)| healthy(state))
        .map(|(name, _)| plain(name))
        .collect();
    if names.is_empty() {
        NONE.to_owned()
    } else {
        names.join(", ")
    }
}

fn platforms(cx: &Context<'_>, args: &str) -> String {
    match args.split_whitespace().next().map(str::to_lowercase) {
        None => {}
        Some(action) if action == "list" => {}
        Some(action) if matches!(action.as_str(), "pause" | "resume") => {
            return PLATFORMS_FIXED.to_owned();
        }
        Some(_) => return PLATFORMS_USAGE.to_owned(),
    }
    let mut lines = vec![
        "**Gateway platforms**".to_owned(),
        format!("Connected: {}", connected(cx)),
    ];
    let platforms = cx.state.profile_platforms(&cx.profile.home);
    let others = platforms.iter().filter(|(_, state)| !healthy(state));
    lines.extend(others.map(|(name, state)| format!("  · {} — {}", plain(name), plain(state))));
    if lines.len() == 2 {
        lines.push(format!("Failed/paused: {NONE}"));
    }
    lines.join("\n")
}

/// Counts and capabilities. The totals of the whole daemon include other
/// profiles, so only an operator sees them.
async fn debug(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if !args.is_empty() {
        return Ok(DEBUG_NO_UPLOAD.to_owned());
    }
    let view = cx.state.profile_view(&cx.profile.home);
    let owned = owned(cx).await?;
    let work = work(cx, &owned).await;
    let approvals = work.turn.as_ref().map_or(0, |turn| turn.approvals.len());
    let platform = cx.event.msg.platform.as_str();
    let capabilities = cx.registry.get(platform).map(|adapter| {
        let can = adapter.capabilities();
        let all = [
            (can.text_send, "text"),
            (can.media_send, "media"),
            (can.voice_send, "voice"),
            (can.edit_message, "edit"),
            (can.delete_message, "delete"),
            (can.typing, "typing"),
            (can.reactions, "reactions"),
            (can.chat_info, "chat info"),
        ];
        let names: Vec<&str> = all.iter().filter(|(can, _)| *can).map(|c| c.1).collect();
        names.join(", ")
    });
    let mut lines = vec![
        "🔎 **Debug**".to_owned(),
        format!("Version: {}", view.version),
        format!(
            "Gateway: {}, up {}",
            plain(&view.gateway_state),
            elapsed(i64::try_from(view.uptime_s).unwrap_or(i64::MAX))
        ),
        format!(
            "Platforms: {} of {} connected",
            view.connected, view.configured
        ),
        format!(
            "This chat: {} sessions, {} running, {} queued, {approvals} approvals waiting",
            owned.len(),
            work.count(),
            waiting(cx).await?
        ),
        format!(
            "Capabilities ({}): {}",
            plain(platform),
            capabilities.as_deref().unwrap_or(UNAVAILABLE)
        ),
    ];
    if cx.operator {
        lines.push(format!(
            "Messages since start, all profiles: {} received, {} completed, {} failed, {} refused",
            cx.state.received(),
            cx.state.completed(),
            cx.state.handler_failures(),
            cx.state.rejected()
        ));
    }
    Ok(lines.join("\n"))
}

// ------------------------------------------------------------- /status

/// `/status`, and with the `status-egress` permission what is known about
/// the egress proxy. Either permission admits the command; each one shows
/// only its own part.
async fn status(cx: &Context<'_>, cmd: &Command) -> Result<String, String> {
    let slash = SlashAccess::of(cx.config, cx.event);
    let may = |key: &str| cx.operator || slash.granted().is_none_or(|keys| keys.contains(key));
    let enabled = cx
        .config
        .get("proxy")
        .and_then(|proxy| proxy.get("enabled"))
        .is_some_and(truthy);
    let egress = format!(
        "Egress proxy status\n\nEnabled in config: {}\n\
         Running: no — this gateway has no egress proxy",
        if enabled { "yes" } else { "no" }
    );
    if !may("status") {
        return Ok(match access(cx.config, cx.event, cmd) {
            Ok(()) => egress,
            Err(refusal) => refusal,
        });
    }
    let mut text = session_status(cx).await?;
    if enabled && may("status-egress") {
        text = format!("{text}\n\n{egress}");
    }
    Ok(text)
}

async fn session_status(cx: &Context<'_>) -> Result<String, String> {
    let owned = owned(cx).await?;
    let model = next_model(cx).await?;
    let work = work(cx, &owned).await;
    let current = current(cx, &owned);
    let found = read(cx, move |store| {
        Ok((
            sessions(store, &current)?.pop(),
            owned_usage(store, &current, 0.0)?.totals,
        ))
    })
    .await?;
    let (session, used) = found.unwrap_or_default();
    let mut lines = vec![
        "📊 **Hermes Gateway Status**".to_owned(),
        String::new(),
        format!("**Session ID:** `{}`", plain(cx.sid)),
    ];
    if let Some(session) = session {
        if let Some(title) = &session.title {
            lines.push(format!("**Title:** {}", plain(title)));
        }
        lines.push(format!("**Created:** {}", stamp(&session.started)));
        lines.push(format!("**Last Activity:** {}", stamp(&session.active)));
    }
    lines.push(format!("**Model:** `{}`", plain(&model)));
    if used.recorded() {
        lines.push(format!(
            "**Lifetime tokens billed:** {} _(not your current context size; use `/context`)_",
            grouped(used.total_tokens())
        ));
    } else if used.messages > 0 {
        lines.push("**Lifetime tokens billed:** not recorded".to_owned());
    }
    let running = if work.turn.is_some() { "Yes ⚡" } else { "No" };
    let home = cx.profile.home.clone();
    let paused = if blocking(move || estop_is_engaged(&home)).await? {
        "Yes — new work is on hold"
    } else {
        "No"
    };
    lines.extend([
        format!("**Agent Running:** {running}"),
        format!("**Running:** {}", work.count()),
        format!("**Queued follow-ups:** {}", waiting(cx).await?),
        format!("**Paused:** {paused}"),
        String::new(),
        format!("**Connected Platforms:** {}", connected(cx)),
    ]);
    Ok(lines.join("\n"))
}

/// The model the chat's next turn runs with.
async fn next_model(cx: &Context<'_>) -> Result<String, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    let (profile, secrets) = (cx.profile.clone(), cx.secrets.clone());
    blocking(move || match mailbox.model(&k) {
        Ok(Some(model)) => Ok(model),
        Ok(None) => Ok(resolve_chat_model(
            &profile.home,
            profile.python_root.as_deref(),
            &secrets,
        )),
        Err(err) => Err(mailbox_error(err)),
    })
    .await?
}

// ------------------------------------------------------------- /agents

/// What is running for a route right now.
struct Work {
    /// The chat's own turn.
    turn: Option<View>,
    /// Its other sessions in use.
    background: Vec<String>,
}

impl Work {
    fn count(&self) -> usize {
        usize::from(self.turn.is_some()) + self.background.len()
    }
}

/// The route's live work: its own turn, and those of its sessions `owned`
/// that something else is using.
async fn work(cx: &Context<'_>, owned: &[String]) -> Work {
    let turn = cx.live.view(cx.key).await;
    let parent = turn
        .as_ref()
        .map(|turn| turn.sid.as_deref().unwrap_or(cx.sid));
    let in_use = cx.state.inflight_session_ids_for(&cx.profile.home);
    let background = owned
        .iter()
        .filter(|sid| Some(sid.as_str()) != parent && in_use.contains(*sid))
        .cloned()
        .collect();
    Work { turn, background }
}

async fn agents(cx: &Context<'_>) -> Result<String, String> {
    let owned = owned(cx).await?;
    let Work { turn, background } = work(cx, &owned).await;
    let mut lines = vec!["🤖 **Active Agents & Tasks**".to_owned(), String::new()];
    if turn.is_none() && background.is_empty() {
        lines.push("No active agents or running tasks.".to_owned());
        return Ok(lines.join("\n"));
    }
    let parent = turn.as_ref().and_then(|turn| turn.sid.clone());
    let mut shown: Vec<String> = background.iter().take(LIST_MAX).cloned().collect();
    shown.extend(parent.clone().filter(|sid| owned.contains(sid)));
    let known = read(cx, move |store| sessions(store, &shown))
        .await?
        .unwrap_or_default();
    // ` · model · title` of a session, as far as they are known.
    let about = |sid: &str| {
        let row = known.iter().find(|row| row.sid == sid);
        let model = row.and_then(|row| row.model.as_deref());
        let title = row.and_then(|row| row.title.as_deref());
        let model = model.map(|model| format!(" · `{}`", plain(model)));
        let title = title.map(|title| format!(" · {}", plain(title)));
        model.unwrap_or_default() + &title.unwrap_or_default()
    };
    lines.push(format!(
        "**Active agents:** {}",
        usize::from(turn.is_some())
    ));
    if let Some(turn) = &turn {
        let state = match turn.phase {
            Phase::Starting => "starting",
            Phase::Running | Phase::Protected => "running",
            Phase::Finishing => "finishing",
        };
        let session = parent
            .as_deref()
            .map_or_else(String::new, |sid| format!("`{}` · ", plain(sid)));
        // Started times are UTC seconds; a fraction of one is not shown.
        let seconds = cx.now.saturating_sub(turn.started as i64);
        lines.push(format!(
            "1. {session}{state} · {}{} · this chat",
            elapsed(seconds),
            parent.as_deref().map(about).unwrap_or_default()
        ));
    }
    if !background.is_empty() {
        lines.push(String::new());
        lines.push(format!("**Background work:** {}", background.len()));
        let rows = background.iter().take(LIST_MAX);
        lines.extend(rows.map(|sid| format!("- `{}`{}", plain(sid), about(sid))));
        let hidden = background.len().saturating_sub(LIST_MAX);
        if hidden > 0 {
            lines.push(format!("... and {hidden} more"));
        }
    }
    Ok(lines.join("\n"))
}

// ------------------------------------------------ /context and /usage

async fn context(cx: &Context<'_>) -> Result<String, String> {
    let current = current(cx, &owned(cx).await?);
    let model = next_model(cx).await?;
    let found = read(cx, move |store| {
        Ok((
            saved(store, &current)?,
            owned_usage(store, &current, 0.0)?.totals,
        ))
    })
    .await?;
    let ((messages, tokens), used) = found.unwrap_or_default();
    let mut lines = vec![
        "🧠 **Context Window**".to_owned(),
        String::new(),
        format!("Model: `{}`", plain(&model)),
    ];
    if messages == 0 {
        lines.push("No context data available yet. Send a message to start a session.".to_owned());
    } else {
        lines.push(format!(
            "Estimated context: ~{} tokens across {} messages",
            grouped(tokens),
            grouped(messages)
        ));
        lines.push(CONTEXT_SCOPE.to_owned());
    }
    if used.recorded() {
        lines.extend([
            String::new(),
            format!(
                "Session totals (cumulative across {} API calls)",
                grouped(used.api_calls)
            ),
            format!(
                "Input {} · Output {} · Reasoning {}",
                grouped(used.input),
                grouped(used.output),
                grouped(used.reasoning)
            ),
            format!("Total billed: {}", grouped(used.total_tokens())),
            "_Throughput, not context size — each call re-sends the window above._".to_owned(),
        ]);
    }
    Ok(lines.join("\n"))
}

/// What the chat's current session has used.
async fn usage(cx: &Context<'_>, args: &str) -> Result<String, String> {
    match args.split_whitespace().next().map(str::to_lowercase) {
        None => {}
        Some(word) if word == "reset" => return Ok(RESET_UNAVAILABLE.to_owned()),
        Some(_) => {
            return Ok(format!(
                "Unknown /usage subcommand: `{}`. Try `/usage`.",
                plain(args)
            ));
        }
    }
    let current = current(cx, &owned(cx).await?);
    let found = read(cx, move |store| {
        Ok((
            sessions(store, &current)?.pop(),
            saved(store, &current)?,
            owned_usage(store, &current, 0.0)?,
        ))
    })
    .await?;
    let Some((Some(session), (messages, tokens), used)) = found else {
        return Ok(NO_USAGE.to_owned());
    };
    let UsageReport { totals, by_model } = used;
    if !totals.recorded() {
        if messages == 0 {
            return Ok(NO_USAGE.to_owned());
        }
        return Ok([
            "📊 **Session Info**".to_owned(),
            format!("Messages: {}", grouped(messages)),
            format!("Estimated context: ~{} tokens", grouped(tokens)),
            "Tokens billed: not recorded".to_owned(),
            format!("Cost: {}", cost(&totals)),
        ]
        .join("\n"));
    }
    let mut lines = vec!["📊 **Session Token Usage**".to_owned()];
    lines.extend(
        by_model
            .iter()
            .map(|(model, _)| format!("Model: `{}`", plain(model))),
    );
    lines.extend([
        format!("Period: this session, started {}", stamp(&session.started)),
        format!("Input tokens: {}", grouped(totals.input)),
        format!("Output tokens: {}", grouped(totals.output)),
        format!("Cache read tokens: {}", grouped(totals.cache_read)),
        format!("Cache write tokens: {}", grouped(totals.cache_write)),
        format!("Total: {}", grouped(totals.total_tokens())),
        format!("API calls: {}", grouped(totals.api_calls)),
        format!("Cost: {}", cost(&totals)),
    ]);
    Ok(lines.join("\n"))
}

// --------------------------------------------- /billing and /insights

/// What this chat has used lately. No provider here can be asked for a
/// balance, which the reply says instead of leaving it out.
async fn billing(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let wants_change = match args.to_lowercase().as_str() {
        "" => false,
        "topup" | "upgrade" => true,
        _ => return Ok(BILLING_USAGE.to_owned()),
    };
    let totals = recent(cx, USAGE_DEFAULT_DAYS).await?.totals;
    let mut lines = vec![
        "💳 **Billing**".to_owned(),
        format!("Period: this chat's sessions started in the last {USAGE_DEFAULT_DAYS} days"),
    ];
    if totals.recorded() {
        lines.extend([
            format!("Sessions: {}", grouped(totals.sessions)),
            format!("Total: {} tokens", grouped(totals.total_tokens())),
            format!("API calls: {}", grouped(totals.api_calls)),
            format!("Cost: {}", cost(&totals)),
        ]);
    } else {
        lines.push("No usage recorded.".to_owned());
    }
    lines.push(String::new());
    lines.push(NO_BALANCE.to_owned());
    if wants_change {
        lines.push(BILLING_UNAVAILABLE.to_owned());
    }
    Ok(lines.join("\n"))
}

async fn insights(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let days = match parse_days(args) {
        Ok(days) => days,
        Err(refusal) => return Ok(refusal),
    };
    let UsageReport { totals, by_model } = recent(cx, days).await?;
    if totals.sessions == 0 {
        return Ok(format!("No sessions found in the last {days} days."));
    }
    let tokens = |sum: &UsageSum| {
        if sum.recorded() {
            grouped(sum.total_tokens())
        } else {
            "unrecorded".to_owned()
        }
    };
    let split = if totals.recorded() {
        format!(
            " (in: {} / out: {})",
            grouped(totals.total_tokens().saturating_sub(totals.output)),
            grouped(totals.output)
        )
    } else {
        String::new()
    };
    let mut lines = vec![
        format!("📊 **Hermes Insights** — Last {days} days"),
        String::new(),
        format!(
            "**Sessions:** {} | **Messages:** {} | **Tool calls:** {}",
            grouped(totals.sessions),
            grouped(totals.messages),
            grouped(totals.tool_calls)
        ),
        format!("**Tokens:** {}{split}", tokens(&totals)),
        format!("**Cost:** {}", cost(&totals)),
        String::new(),
        "**🤖 Models:**".to_owned(),
    ];
    lines.extend(by_model.iter().take(MODELS_MAX).map(|(model, sum)| {
        format!(
            "  `{}` — {} sessions, {} tokens",
            plain(model),
            grouped(sum.sessions),
            tokens(sum)
        )
    }));
    let hidden = by_model.len().saturating_sub(MODELS_MAX);
    if hidden > 0 {
        lines.push(format!("  ... and {hidden} more"));
    }
    lines.push(String::new());
    lines.push("_Counts this chat's sessions that started in that time._".to_owned());
    Ok(lines.join("\n"))
}

/// The days `/insights` was asked for: nothing, `N` or `--days N`. `Err` is
/// the answer to anything else. Phones turn two hyphens into a dash.
fn parse_days(args: &str) -> Result<i64, String> {
    let words: Vec<&str> = args.split_whitespace().collect();
    let value = match words[..] {
        [] => return Ok(USAGE_DEFAULT_DAYS),
        [value] if value.bytes().all(|byte| byte.is_ascii_digit()) => value,
        [flag, value]
            if flag.trim_start_matches(['-', '\u{2012}', '\u{2013}', '\u{2014}', '\u{2015}'])
                == "days"
                && flag != "days" =>
        {
            value
        }
        _ => return Err(INSIGHTS_USAGE.to_owned()),
    };
    match value.parse::<i64>() {
        Ok(days) if days > 0 => Ok(days.min(USAGE_MAX_DAYS)),
        _ => Err(format!("Invalid --days value: {}", plain(value))),
    }
}

/// Usage of the chat's sessions that started in the last `days` days.
async fn recent(cx: &Context<'_>, days: i64) -> Result<UsageReport, String> {
    let owned = owned(cx).await?;
    let since = cx.now.saturating_sub(days.saturating_mul(SECONDS_PER_DAY));
    let found = read(cx, move |store| owned_usage(store, &owned, since as f64)).await?;
    Ok(found.unwrap_or_default())
}

/// The cost of `sum` as it was recorded: `~` marks an estimate, and a sum
/// that leaves sessions out says so.
fn cost(sum: &UsageSum) -> String {
    let Some(amount) = sum.known_cost else {
        return UNAVAILABLE.to_owned();
    };
    let mark = if sum.estimated > 0 { "~" } else { "" };
    let mut text = if amount <= 0.0 && sum.included == sum.priced {
        "included".to_owned()
    } else if amount > 0.0 && amount < COST_MIN_SHOWN {
        format!("{mark}<${COST_MIN_SHOWN:.4}")
    } else {
        format!("{mark}${amount:.4}")
    };
    if sum.unpriced > 0 {
        text.push_str(&format!(
            " (recorded for {} of {} sessions)",
            sum.priced,
            sum.priced + sum.unpriced
        ));
    }
    text
}

// -------------------------------------------------------------- stores

/// Every session the chat owns.
async fn owned(cx: &Context<'_>) -> Result<Vec<String>, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || mailbox.owned(&k))
        .await?
        .map_err(mailbox_error)
}

/// The chat's current session as a scope for a query: empty when the chat
/// does not own it.
fn current(cx: &Context<'_>, owned: &[String]) -> Vec<String> {
    let sids = owned.iter().filter(|sid| *sid == cx.sid);
    sids.cloned().collect()
}

/// Messages waiting in this chat.
async fn waiting(cx: &Context<'_>) -> Result<i64, String> {
    let (path, k) = (cx.mailbox.path().to_path_buf(), cx.key.to_owned());
    blocking(move || {
        ReadOnlyStore::open_read_only(&path)?.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT COUNT(*) FROM inbox WHERE k = ?1 AND state = 'waiting'",
                [&k],
                |row| row.get(0),
            )?)
        })
    })
    .await?
    .map_err(mailbox_error)
}

/// What the transcript store knows about one session.
struct Session {
    sid: String,
    title: Option<String>,
    model: Option<String>,
    /// When it started and when something last happened in it, UTC.
    started: Option<String>,
    active: Option<String>,
}

/// The rows of the sessions `sids`, which the caller knows to be the
/// chat's. One that was never stored has none.
fn sessions(store: &ReadOnlyStore, sids: &[String]) -> StoreResult<Vec<Session>> {
    store.with_connection(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id, NULLIF(TRIM(title), ''), NULLIF(model, ''), \
             strftime('%Y-%m-%d %H:%M', started_at, 'unixepoch'), \
             strftime('%Y-%m-%d %H:%M', MAX(started_at, COALESCE(last_activity_at, 0), \
             COALESCE((SELECT MAX(timestamp) FROM messages \
             WHERE session_id = sessions.id AND active = 1), 0)), 'unixepoch') \
             FROM sessions WHERE id IN (SELECT value FROM json_each(?1))",
        )?;
        let rows = stmt.query_map([json!(sids).to_string()], |row| {
            Ok(Session {
                sid: row.get(0)?,
                title: row.get(1)?,
                model: row.get(2)?,
                started: row.get(3)?,
                active: row.get(4)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    })
}

/// How many messages the sessions `sids` hold, and an estimate of their
/// tokens.
fn saved(store: &ReadOnlyStore, sids: &[String]) -> StoreResult<(i64, i64)> {
    let (mut messages, mut tokens) = (0, 0);
    for sid in sids {
        let rows = store.load_messages(&SessionId::new(sid.as_str()))?;
        messages += rows.len();
        tokens += estimate_messages_tokens_rough(&rows);
    }
    let count = |number| i64::try_from(number).unwrap_or(i64::MAX);
    Ok((count(messages), count(tokens)))
}

/// Read the profile's transcript store off the reactor. `None` when there
/// is none yet; looking does not create one.
async fn read<T: Send + 'static>(
    cx: &Context<'_>,
    query: impl FnOnce(&ReadOnlyStore) -> StoreResult<T> + Send + 'static,
) -> Result<Option<T>, String> {
    let path = cx.profile.home.join(STATE_DB_FILE);
    blocking(move || {
        let exists = path
            .try_exists()
            .map_err(|err| format!("session store: {err}"))?;
        if !exists {
            return Ok(None);
        }
        ReadOnlyStore::open_read_only(&path)
            .and_then(|store| query(&store))
            .map(Some)
            .map_err(|err| format!("session store: {err}"))
    })
    .await?
}

fn mailbox_error(err: hermes_store::StoreError) -> String {
    format!("messaging store: {err}")
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

// ---------------------------------------------------------------- text

/// A time the store formatted.
fn stamp(time: &Option<String>) -> String {
    match time {
        Some(time) => format!("{time} UTC"),
        None => "unknown".to_owned(),
    }
}

/// `125` as `2m 5s`.
fn elapsed(seconds: i64) -> String {
    let seconds = seconds.max(0);
    let (minutes, hours) = (seconds / 60, seconds / 3_600);
    if hours > 0 {
        format!("{hours}h {}m", minutes % 60)
    } else if minutes > 0 {
        format!("{minutes}m {}s", seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

/// `1234567` as `1,234,567`.
fn grouped(number: i64) -> String {
    let digits = number.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if number < 0 {
        out.push('-');
    }
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Text from outside, fit to be put into a formatted reply: on one line,
/// without invisible characters or marks that would format or link it, and
/// not too long.
fn plain(raw: &str) -> String {
    let visible: String = raw
        .chars()
        .filter(|c| {
            c.is_whitespace()
                || !(c.is_control()
                    || matches!(c,
                        '*' | '`' | '[' | ']' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{2069}' | '\u{feff}' | '\u{fff9}'..='\u{fffc}'))
        })
        .collect();
    let text = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match text.char_indices().nth(ECHO_MAX_CHARS) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::sync::Arc;

    use async_trait::async_trait;
    use hermes_agent::policy::estop_engage;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId};
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, Event, InboundMessage, Kind,
        OutboundMessage, PlatformAdapter, ReceiptId,
    };
    use hermes_store::messaging::Mailbox;
    use hermes_store::{MessageRepo as _, SessionRepo as _, StoreHolder};
    use serde_json::{Value, json};

    use crate::commands::preferences::{access, is_operator};
    use crate::commands::{Viewer, help, parse};
    use crate::cron_ticker::ProfileInfo;
    use crate::messaging::approvals::Requests;
    use crate::messaging::busy::{Arrival, Lease, Live, Mode, Queued, Turn};
    use crate::state::{RuntimeState, STATE_RUNNING};

    /// 2023-11-14 22:13:20 UTC.
    const NOW: i64 = 1_700_000_000;
    const DAY: i64 = 86_400;
    const ALICE: &str = "42";
    const BOB: &str = "77";
    const SECRET: &str = "123456:for-test-bot-token";
    /// Every name this module answers.
    const NAMES: [&str; 11] = [
        "whoami",
        "profile",
        "platforms",
        "version",
        "debug",
        "status",
        "agents",
        "context",
        "usage",
        "billing",
        "insights",
    ];

    struct Telegram;

    #[async_trait]
    impl PlatformAdapter for Telegram {
        fn platform(&self) -> &str {
            "telegram"
        }

        async fn send(&self, _: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported("telegram", "send"))
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                typing: true,
                ..AdapterCapabilities::text_only()
            }
        }
    }

    /// The profile `work` of a daemon that also serves `default`. Commands
    /// run in the private chat of `user`, unless a thread is given.
    struct Rig {
        root: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Requests,
    }

    fn rig() -> Rig {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("profiles").join("work");
        std::fs::create_dir_all(&home).unwrap();
        let env = ProcessEnvSnapshot::from_vars([
            ("TELEGRAM_BOT_TOKEN", SECRET),
            ("HERMES_LLM_MODEL", "model-now"),
        ]);
        let mut registry = AdapterRegistry::new();
        registry.register(Box::new(Telegram)).unwrap();
        Rig {
            profile: ProfileInfo {
                name: "work".to_owned(),
                home: home.clone(),
                root: root.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, &home, None),
            config: json!({"platforms": {"telegram": {"token": SECRET}}}),
            mailbox: Mailbox::open(&home).unwrap(),
            state: Arc::new(RuntimeState::new(4242, root.path().to_path_buf())),
            registry,
            live: Live::new(0.0),
            requests: Requests::new(),
            root,
        }
    }

    fn key(user: &str) -> String {
        json!(["telegram", "main", user, "dm", null, null]).to_string()
    }

    fn event(user: &str, text: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: user.to_owned(),
            user_id: user.to_owned(),
            text: text.to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: NOW as f64,
        });
        event.route.kind = Kind::Dm;
        event
    }

    /// What a session has used, as its row records it.
    #[derive(Clone, Copy)]
    struct Used {
        title: &'static str,
        model: &'static str,
        started: i64,
        input: i64,
        output: i64,
        cost: Option<f64>,
        status: Option<&'static str>,
    }

    const ALPHA: Used = Used {
        title: "Alpha plan",
        model: "model-a",
        started: NOW - DAY,
        input: 1_000,
        output: 200,
        cost: Some(0.25),
        status: Some("estimated"),
    };
    const BETA: Used = Used {
        title: "Beta diary",
        model: "model-b",
        started: NOW - DAY,
        input: 70_000,
        output: 9_000,
        cost: Some(9.5),
        status: Some("estimated"),
    };

    impl Rig {
        fn sid(&self, user: &str) -> String {
            let sid = self.mailbox.route(&key(user), false).unwrap();
            sid.as_str().to_owned()
        }

        fn store(&self) -> StoreHolder {
            StoreHolder::open_own_db(&self.profile.home.join("state.db")).unwrap()
        }

        /// Create session `sid` with these messages and no recorded usage.
        fn talk(&self, sid: &str, messages: &[(&str, &str)]) {
            let store = self.store();
            store
                .ensure_session(&EnsureSessionRequest {
                    session_id: SessionId::new(sid),
                    source: "telegram".to_owned(),
                    parent_session_id: None,
                    model: None,
                    user_id: None,
                    session_key: None,
                })
                .unwrap();
            store
                .append_messages(&AppendMessagesRequest {
                    session_id: SessionId::new(sid),
                    messages: messages
                        .iter()
                        .map(|(role, text)| MessageRecord {
                            role: (*role).to_owned(),
                            content: Some((*text).to_owned()),
                            tool_name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            timestamp: NOW as f64,
                            message_uid: None,
                        })
                        .collect(),
                })
                .unwrap();
        }

        /// Create session `sid` with two messages and this usage.
        fn used(&self, sid: &str, used: Used) {
            self.talk(sid, &[("user", "12345678"), ("assistant", "1234")]);
            self.store()
                .with_connection(|conn| {
                    let changed = conn.execute(
                        "UPDATE sessions SET title = ?2, model = ?3, started_at = ?4, \
                         last_activity_at = ?4, input_tokens = ?5, output_tokens = ?6, \
                         reasoning_tokens = 7, api_call_count = 3, estimated_cost_usd = ?7, \
                         cost_status = ?8 WHERE id = ?1",
                        (
                            sid,
                            used.title,
                            used.model,
                            used.started as f64,
                            used.input,
                            used.output,
                            used.cost,
                            used.status,
                        ),
                    )?;
                    assert_eq!(changed, 1);
                    Ok(())
                })
                .unwrap();
        }

        async fn handle(
            &self,
            event: &Event,
            k: &str,
            sid: &str,
        ) -> Result<Option<Effect>, String> {
            let view = self.live.view(k).await;
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event,
                key: k,
                sid,
                generation: view.as_ref().map_or(0, |view| view.generation),
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW,
                busy: view.is_some(),
                operator: is_operator(&self.config, event),
                confirmed: false,
            };
            dispatch(&cx, &parse(&event.msg.text).expect("a command")).await
        }

        async fn reply_in(&self, user: &str, sid: &str, text: &str) -> String {
            match self.handle(&event(user, text), &key(user), sid).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn reply(&self, user: &str, text: &str) -> String {
            self.reply_in(user, &self.sid(user), text).await
        }

        async fn post(&self, user: &str, id: &str) -> Option<Lease> {
            let arrival = Arrival {
                k: key(user),
                id: json!(["telegram", "main", user, id]).to_string(),
                mode: Mode::Queue,
                queued: Queued {
                    event: event(user, "go on"),
                    model: None,
                    parent: None,
                    fork: false,
                },
                now: (NOW - 125) as f64,
            };
            self.live
                .accept(&self.mailbox, arrival)
                .await
                .unwrap()
                .lease
        }

        /// Start a turn in the chat of `user`.
        async fn running(&self, user: &str) -> (Lease, Turn) {
            let lease = self.post(user, "first").await.expect("an idle chat");
            let turn = self.live.begin(&self.mailbox, &lease).await.unwrap();
            let turn = turn.expect("a waiting row");
            assert!(self.live.running(&turn, &self.sid(user)).await);
            (lease, turn)
        }
    }

    fn bytes(home: &Path, name: &str) -> Option<Vec<u8>> {
        std::fs::read(home.join(name)).ok()
    }

    #[tokio::test]
    async fn info_two_chats() {
        let rig = rig();
        // Alice had an earlier session; Bob and the terminal have theirs.
        let older = rig.sid(ALICE);
        rig.used(
            &older,
            Used {
                title: "Alpha draft",
                input: 10,
                output: 5,
                ..ALPHA
            },
        );
        let alice = rig.mailbox.route(&key(ALICE), true).unwrap();
        let alice = alice.as_str().to_owned();
        let bob = rig.sid(BOB);
        assert_ne!(older, alice);
        rig.used(&alice, ALPHA);
        rig.used(&bob, BETA);
        rig.used(
            "cli-1",
            Used {
                title: "Terminal work",
                model: "model-c",
                ..BETA
            },
        );
        let _alice_turn = rig.running(ALICE).await;
        let _bob_turn = rig.running(BOB).await;
        let _in_use = [older.as_str(), &alice, &bob, "cli-1"]
            .map(|sid| rig.state.track_inflight_session(&rig.profile.home, sid));

        assert_eq!(
            rig.reply(ALICE, "/usage").await,
            "📊 **Session Token Usage**\n\
             Model: `model-a`\n\
             Period: this session, started 2023-11-13 22:13 UTC\n\
             Input tokens: 1,000\n\
             Output tokens: 200\n\
             Cache read tokens: 0\n\
             Cache write tokens: 0\n\
             Total: 1,200\n\
             API calls: 3\n\
             Cost: ~$0.2500"
        );
        assert_eq!(
            rig.reply(ALICE, "/insights").await,
            "📊 **Hermes Insights** — Last 30 days\n\n\
             **Sessions:** 2 | **Messages:** 4 | **Tool calls:** 0\n\
             **Tokens:** 1,215 (in: 1,010 / out: 205)\n\
             **Cost:** ~$0.5000\n\n\
             **🤖 Models:**\n  \
             `model-a` — 2 sessions, 1,215 tokens\n\n\
             _Counts this chat's sessions that started in that time._"
        );
        assert_eq!(
            rig.reply(ALICE, "/agents").await,
            format!(
                "🤖 **Active Agents & Tasks**\n\n\
                 **Active agents:** 1\n\
                 1. `{alice}` · running · 2m 5s · `model-a` · Alpha plan · this chat\n\n\
                 **Background work:** 1\n\
                 - `{older}` · `model-a` · Alpha draft"
            )
        );

        // Neither chat learns anything of the other or of the terminal,
        // from any command, also when it names the other's session.
        let of_alice = [alice.as_str(), &older, "Alpha", "model-a", "1,200", "1,215"];
        let of_bob = [bob.as_str(), "Beta", "model-b", "79,000", "9.5"];
        let of_cli = ["cli-1", "Terminal", "model-c", "158,000"];
        for name in NAMES {
            let text = format!("/{name}");
            for sid in [&alice, &bob] {
                let reply = rig.reply_in(ALICE, sid, &text).await;
                for foreign in of_bob[1..].iter().chain(&of_cli) {
                    assert!(!reply.contains(foreign), "{text} shows {foreign}: {reply}");
                }
            }
            let to_alice = rig.reply(ALICE, &text).await;
            assert!(!to_alice.contains(&bob), "{text}: {to_alice}");
            let to_bob = rig.reply(BOB, &text).await;
            for foreign in of_alice.iter().chain(&of_cli) {
                assert!(
                    !to_bob.contains(foreign),
                    "{text} shows {foreign}: {to_bob}"
                );
            }
        }
        assert!(rig.reply(BOB, "/insights").await.contains("79,000"));
        assert!(rig.reply(BOB, "/agents").await.contains("Beta diary"));
    }

    #[tokio::test]
    async fn info_no_secrets() {
        let mut rig = rig();
        rig.config["platforms"]["telegram"]["extra"] = json!({"allow_admin_from": [ALICE]});
        rig.state.set_gateway_state(STATE_RUNNING);
        rig.state.set_platform_state("slack", "running");
        let home = rig.profile.home.clone();
        rig.state.set_profile_platform(&home, "telegram", "running");
        rig.state.set_profile_platform(&home, "discord", "closed");

        let mut topic = event(BOB, "/whoami");
        topic.msg.chat_id = "-100".to_owned();
        topic.route.chat = "-100".to_owned();
        topic.route.kind = Kind::Thread;
        topic.route.thread = Some("9".to_owned());
        let k = json!(["telegram", "main", "-100", "thread", "9", null]).to_string();
        let sid = rig.mailbox.route(&k, false).unwrap();
        assert_eq!(
            rig.handle(&topic, &k, sid.as_str()).await,
            Ok(Some(Effect::Reply(
                "**You** — telegram (group/channel)\n\
                 User ID: `77`\n\
                 Chat: `-100`\n\
                 Thread: `9`\n\
                 Tier: unrestricted (no admin list configured for this scope)\n\
                 Slash commands: all except those for operators of this bot"
                    .to_owned()
            )))
        );
        assert_eq!(
            rig.reply(ALICE, "/platforms").await,
            "**Gateway platforms**\nConnected: telegram\n  · discord — closed"
        );
        assert_eq!(rig.reply(ALICE, "/profile").await, "👤 **Profile:** `work`");
        let version = rig.state.status_payload().version;
        assert_eq!(
            rig.reply(ALICE, "/version").await,
            format!("Hermes Agent v{version}")
        );
        let debug = rig.reply(ALICE, "/debug").await;
        assert!(debug.contains("Platforms: 1 of 2 connected"), "{debug}");
        assert!(
            debug.contains("Capabilities (telegram): text, typing"),
            "{debug}"
        );
        // Totals of the whole daemon are for its operators.
        assert!(debug.contains("all profiles"), "{debug}");
        assert!(!rig.reply(BOB, "/debug").await.contains("all profiles"));

        rig.used(&rig.sid(ALICE), ALPHA);
        let root = rig.root.path().display().to_string();
        let token = rig.state.dashboard_session_token().to_owned();
        for user in [ALICE, BOB] {
            for name in NAMES {
                let reply = rig.reply(user, &format!("/{name}")).await;
                for hidden in [
                    SECRET, &root, &token, "state.db", "slack", "default", "4242",
                ] {
                    assert!(!reply.contains(hidden), "/{name} shows {hidden}: {reply}");
                }
            }
        }
    }

    #[tokio::test]
    async fn info_status_counts_and_pause() {
        let rig = rig();
        let sid = rig.sid(ALICE);
        assert_eq!(
            rig.reply(ALICE, "/status").await,
            format!(
                "📊 **Hermes Gateway Status**\n\n\
                 **Session ID:** `{sid}`\n\
                 **Model:** `model-now`\n\
                 **Agent Running:** No\n\
                 **Running:** 0\n\
                 **Queued follow-ups:** 0\n\
                 **Paused:** No\n\n\
                 **Connected Platforms:** (none)"
            )
        );
        rig.mailbox
            .set_model(&key(ALICE), Some("model-chosen"))
            .unwrap();
        rig.used(&sid, ALPHA);
        let _turn = rig.running(ALICE).await;
        assert!(rig.post(ALICE, "second").await.is_none());
        assert!(rig.post(ALICE, "third").await.is_none());
        // Another chat's work is not counted here.
        let _other = rig.running(BOB).await;
        rig.post(BOB, "more").await;
        estop_engage(&rig.profile.home, "because of /srv/private").unwrap();
        let home = rig.profile.home.clone();
        rig.state.set_profile_platform(&home, "telegram", "running");
        assert_eq!(
            rig.reply(ALICE, "/status").await,
            format!(
                "📊 **Hermes Gateway Status**\n\n\
                 **Session ID:** `{sid}`\n\
                 **Title:** Alpha plan\n\
                 **Created:** 2023-11-13 22:13 UTC\n\
                 **Last Activity:** 2023-11-14 22:13 UTC\n\
                 **Model:** `model-chosen`\n\
                 **Lifetime tokens billed:** 1,200 _(not your current context size; use \
                 `/context`)_\n\
                 **Agent Running:** Yes ⚡\n\
                 **Running:** 1\n\
                 **Queued follow-ups:** 2\n\
                 **Paused:** Yes — new work is on hold\n\n\
                 **Connected Platforms:** telegram"
            )
        );
    }

    #[tokio::test]
    async fn info_status_egress_is_its_own_permission() {
        let mut rig = rig();
        rig.used(&rig.sid(BOB), BETA);
        rig.config["proxy"] = json!({"enabled": true});
        let mut allow = |keys: Value| {
            rig.config["platforms"]["telegram"]["extra"] =
                json!({"allow_admin_from": [ALICE], "user_allowed_commands": keys});
        };
        allow(json!(["status-egress"]));
        let egress = "Egress proxy status\n\nEnabled in config: yes\n\
                      Running: no — this gateway has no egress proxy";
        assert_eq!(rig.reply(BOB, "/status").await, egress);

        let mut allow = |keys: Value| {
            rig.config["platforms"]["telegram"]["extra"]["user_allowed_commands"] = keys;
        };
        allow(json!(["status"]));
        let status = rig.reply(BOB, "/status").await;
        assert!(status.contains("Beta diary"), "{status}");
        assert!(!status.contains("Egress"), "{status}");

        let status = rig.reply(ALICE, "/status").await;
        assert!(status.ends_with(egress), "{status}");
        // Neither permission: what the access check answers.
        rig.config["platforms"]["telegram"]["extra"]["user_allowed_commands"] = json!([]);
        let refused = rig.reply(BOB, "/status").await;
        assert!(
            refused.starts_with("⛔ /status is admin-only here."),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn info_restricted_senders_keep_help_and_whoami() {
        let mut rig = rig();
        rig.config["platforms"]["telegram"]["extra"] = json!({
            "allow_admin_from": [ALICE],
            "user_allowed_commands": ["usage", "egress"],
        });
        let event = event(BOB, "/whoami");
        for text in ["/help", "/whoami"] {
            assert_eq!(access(&rig.config, &event, &parse(text).unwrap()), Ok(()));
        }
        assert!(access(&rig.config, &event, &parse("/insights").unwrap()).is_err());
        let none = std::collections::HashSet::new();
        let viewer = Viewer {
            operator: false,
            granted: Some(&none),
        };
        assert!(help(&rig.config, viewer).contains("`/whoami`"));

        let reply = rig.reply(BOB, "/whoami").await;
        assert!(
            reply.ends_with(
                "Tier: user\nSlash commands you can run: /help, /whoami, /status (egress), /usage"
            ),
            "{reply}"
        );
        let reply = rig.reply(ALICE, "/whoami").await;
        assert!(
            reply.ends_with("Tier: **admin**\nSlash commands: all available"),
            "{reply}"
        );
    }

    #[tokio::test]
    async fn info_unknown_cost_is_unavailable() {
        let rig = rig();
        let sid = rig.sid(ALICE);
        // The Python store writes an unknown cost as zero.
        for (cost, status) in [
            (None, None),
            (Some(0.0), None),
            (Some(0.0), Some("unknown")),
            (None, Some("estimated")),
        ] {
            rig.used(
                &sid,
                Used {
                    cost,
                    status,
                    ..ALPHA
                },
            );
            for text in ["/usage", "/billing", "/insights"] {
                let reply = rig.reply(ALICE, text).await;
                assert!(reply.contains("unavailable"), "{text}: {reply}");
                assert!(!reply.contains('$'), "{text}: {reply}");
            }
        }
        for (cost, status, shown) in [
            (0.0, "estimated", "Cost: ~$0.0000"),
            (0.0, "included", "Cost: included"),
            (0.000_01, "estimated", "Cost: ~<$0.0001"),
            (1.5, "actual", "Cost: $1.5000"),
        ] {
            rig.used(
                &sid,
                Used {
                    cost: Some(cost),
                    status: Some(status),
                    ..ALPHA
                },
            );
            let reply = rig.reply(ALICE, "/usage").await;
            assert!(reply.ends_with(shown), "{reply}");
        }
        // A sum that leaves a session out says so.
        let next = rig.mailbox.route(&key(ALICE), true).unwrap();
        rig.used(
            next.as_str(),
            Used {
                title: "Alpha review",
                cost: None,
                status: None,
                ..ALPHA
            },
        );
        assert_eq!(
            rig.reply(ALICE, "/billing").await,
            "💳 **Billing**\n\
             Period: this chat's sessions started in the last 30 days\n\
             Sessions: 2\n\
             Total: 2,400 tokens\n\
             API calls: 6\n\
             Cost: $1.5000 (recorded for 1 of 2 sessions)\n\n\
             Provider balance unavailable."
        );
    }

    #[tokio::test]
    async fn info_usage_without_provider_figures_is_not_zero() {
        let rig = rig();
        let sid = rig.sid(ALICE);
        rig.talk(&sid, &[("user", "12345678"), ("assistant", "1234")]);
        assert_eq!(
            rig.reply(ALICE, "/usage").await,
            "📊 **Session Info**\n\
             Messages: 2\n\
             Estimated context: ~3 tokens\n\
             Tokens billed: not recorded\n\
             Cost: unavailable"
        );
        assert_eq!(
            rig.reply(ALICE, "/context").await,
            "🧠 **Context Window**\n\n\
             Model: `model-now`\n\
             Estimated context: ~3 tokens across 2 messages\n\
             _(Estimated from the saved conversation; the system prompt and tool definitions are \
             not included.)_"
        );
        rig.used(&sid, ALPHA);
        let context = rig.reply(ALICE, "/context").await;
        assert!(
            context.ends_with(
                "Session totals (cumulative across 3 API calls)\n\
                 Input 1,000 · Output 200 · Reasoning 7\n\
                 Total billed: 1,200\n\
                 _Throughput, not context size — each call re-sends the window above._"
            ),
            "{context}"
        );
    }

    #[tokio::test]
    async fn info_empty_history_is_an_empty_view() {
        let rig = rig();
        // First without a transcript store at all, then with an empty one.
        for _ in 0..2 {
            for (text, expected) in [
                ("/usage", "No usage data available for this session."),
                ("/insights 7", "No sessions found in the last 7 days."),
                (
                    "/context",
                    "🧠 **Context Window**\n\nModel: `model-now`\nNo context data available yet. \
                     Send a message to start a session.",
                ),
                (
                    "/agents",
                    "🤖 **Active Agents & Tasks**\n\nNo active agents or running tasks.",
                ),
                (
                    "/billing",
                    "💳 **Billing**\nPeriod: this chat's sessions started in the last 30 \
                     days\nNo usage recorded.\n\nProvider balance unavailable.",
                ),
            ] {
                assert_eq!(rig.reply(ALICE, text).await, expected);
            }
            assert!(rig.reply(ALICE, "/status").await.contains("No"));
            drop(rig.store());
        }
    }

    #[tokio::test]
    async fn info_insights_range() {
        let rig = rig();
        let older = rig.sid(ALICE);
        rig.used(
            &older,
            Used {
                title: "Alpha draft",
                started: NOW - 40 * DAY,
                model: "model-old",
                ..ALPHA
            },
        );
        let sid = rig.mailbox.route(&key(ALICE), true).unwrap();
        rig.used(sid.as_str(), ALPHA);
        for (text, days, sessions) in [
            ("/insights", 30, 1),
            ("/insights 60", 60, 2),
            ("/insights --days 60", 60, 2),
            // Telegram turns two hyphens into a dash.
            ("/insights \u{2014}days 60", 60, 2),
            ("/insights 9999", 365, 2),
        ] {
            let reply = rig.reply(ALICE, text).await;
            assert!(
                reply.contains(&format!("Last {days} days"))
                    && reply.contains(&format!("**Sessions:** {sessions} ")),
                "{text}: {reply}"
            );
        }
        for (text, expected) in [
            ("/insights 0", "Invalid --days value: 0"),
            ("/insights --days soon", "Invalid --days value: soon"),
            ("/insights `x`", "Usage: `/insights [days]`"),
            ("/insights --days", "Usage: `/insights [days]`"),
        ] {
            assert_eq!(rig.reply(ALICE, text).await, expected);
        }
    }

    #[tokio::test]
    async fn info_changes_nothing() {
        let rig = rig();
        let home = rig.profile.home.clone();
        let sid = rig.sid(ALICE);
        for name in NAMES {
            rig.reply_in(ALICE, &sid, &format!("/{name}")).await;
        }
        assert!(!home.join("state.db").exists(), "a look created the store");
        rig.used(&sid, ALPHA);
        let before = (bytes(&home, "state.db"), rig.state.status_payload());
        let settings = rig.mailbox.settings(&key(ALICE)).unwrap();
        for text in [
            "/whoami",
            "/status",
            "/context all",
            "/agents",
            "/insights",
            "/usage reset --force",
            "/billing topup",
            "/billing upgrade",
            "/platforms pause telegram",
            "/platforms resume telegram",
            "/debug upload",
        ] {
            rig.reply_in(ALICE, &sid, text).await;
        }
        let mut after = (bytes(&home, "state.db"), rig.state.status_payload());
        after.1.uptime_s = before.1.uptime_s;
        assert!(before == after, "a read-only command changed something");
        assert_eq!(rig.mailbox.settings(&key(ALICE)).unwrap(), settings);
        for (text, expected) in [
            (
                "/usage everything",
                "Unknown /usage subcommand: `everything`.",
            ),
            ("/usage reset", "Nothing was changed."),
            ("/billing topup", "Provider balance unavailable."),
            ("/billing refund", "Usage: /billing [topup|upgrade]"),
            ("/platforms pause telegram", "Nothing was changed."),
            ("/platforms reboot", "Usage: `/platforms [list]`"),
            ("/debug upload", "Nothing was uploaded."),
        ] {
            let reply = rig.reply_in(ALICE, &sid, text).await;
            assert!(reply.contains(expected), "{text}: {reply}");
        }
    }

    #[tokio::test]
    async fn info_leaves_other_commands_alone() {
        let rig = rig();
        for text in ["/help", "/stop", "/model", "/nonsense"] {
            let sid = rig.sid(ALICE);
            let handled = rig.handle(&event(ALICE, text), &key(ALICE), &sid).await;
            assert_eq!(handled, Ok(None), "{text}");
        }
    }
}
