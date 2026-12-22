//! The commands that change how one chat is served: `/mute`, `/busy`,
//! `/footer`, `/verbose` and `/voice`; and `/sethome`, which names the
//! profile's destination for cron jobs and cross-platform messages.
//!
//! **Chat settings** live in the JSON object the mailbox keeps per route
//! key. A command changes its own key in there and leaves the others, so
//! two chats never share a setting and a chat that set nothing follows
//! `config.yaml`. Turns and intake read them back through [`ChatSettings`].
//! A fresh session (`/new`) starts without them.
//!
//! **Home channel.** `/sethome` is for operators and takes the destination
//! from the event alone; what is typed after it is not looked at. It saves
//! the profile's settings first and then switches the live route, and it
//! confirms only when both happened. Where the environment the daemon was
//! started with names another destination, that one would win again at the
//! next start: nothing is changed and the answer names it. Being the home
//! channel admits nobody.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use hermes_agent::turn_factory::speech::{SpeechKind, resolve_speech_route};
use hermes_gateway::{Event, Route};
use hermes_store::messaging::Mailbox;
use serde_json::{Map, Value, json};

use super::{Command, Context, Effect, resolve, truthy};
use crate::dashboard_api_messaging::{HOME_ENV_THREAD_SUFFIX, home_env_var, save_home};
use crate::messaging::busy::Mode;
use crate::platforms::{effective_home_channel, isolated_secrets, set_live_home};

const LOG: &str = "hermes-daemon commands";

// Keys of a chat's settings.
const BUSY_KEY: &str = "busy_input_mode";
const MUTE_KEY: &str = "mute_until";
const FOOTER_KEY: &str = "footer";
const VERBOSE_KEY: &str = "verbose";
const VOICE_KEY: &str = "voice";

/// [`MUTE_KEY`] of a mute without an end. Any other value is the Unix
/// second it ends at.
const MUTED_FOR_GOOD: i64 = -1;

const MINUTE: i64 = 60;
const HOUR: i64 = 60 * MINUTE;
const DAY: i64 = 24 * HOUR;

/// Longest the platform may take to name the chat.
const CHAT_NAME_TIMEOUT: Duration = Duration::from_secs(5);
/// Longest chat name or typed word repeated in a reply, in characters.
const ECHO_MAX_CHARS: usize = 100;

/// The speech provider a profile uses without `tts.provider`.
const DEFAULT_TTS_PROVIDER: &str = "edge";
/// What the footer shows without `fields`.
const DEFAULT_FOOTER_FIELDS: [&str; 3] = ["model", "context_pct", "cwd"];

const HOME_NOT_OPERATOR: &str =
    "⛔ Only an operator of this bot can set the home channel. Nothing was changed.";
const MUTE_USAGE: &str = "Usage: `/mute [duration]` — e.g. `/mute`, `/mute 30m`, `/mute 2h`.";
const UNMUTED: &str = "🔊 Unmuted — I'm listening to this chat again.";
const MUTED: &str = "🔇 Muted. I'll ignore messages in this chat until you send `/mute` again — slash \
     commands still work.";
const FOOTER_USAGE: &str = "Usage: `/footer [on|off|status]`";
const VERBOSE_USAGE: &str =
    "Usage: `/verbose` cycles tool progress; `/verbose off|new|all|verbose` sets it.";
const VERBOSE_NOT_ENABLED: &str = "The `/verbose` command is not enabled for messaging platforms.\n\n\
     Enable it in `config.yaml`:\n```yaml\ndisplay:\n  tool_progress_command: true\n```";
const VOICE_CHANNELS: &str = "Voice channels are not supported on this platform.";
const VOICE_OFF: &str = "Voice mode disabled. Text-only replies.";

/// Serialises the read-change-write of chat settings.
static CHAT_WRITES: Mutex<()> = Mutex::new(());
/// Serialises `/sethome`, so that the saved and the live destination are
/// always those of the same command.
static HOME_WRITES: Mutex<()> = Mutex::new(());

/// Handle `cmd` when it belongs to this module; `None` for every other
/// command. An `Err` means a store failed and the command did not take
/// effect.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let reply = match cmd.name.as_str() {
        "sethome" => set_home(cx).await,
        "mute" => mute(cx, &cmd.args).await,
        "busy" => busy(cx, &cmd.args).await,
        "footer" => footer(cx, &cmd.args).await,
        "verbose" => verbose(cx, &cmd.args).await,
        "voice" => voice(cx, &cmd.args).await,
        _ => return Ok(None),
    };
    reply.map(|text| Some(Effect::Reply(text)))
}

// ------------------------------------------------------- chat settings

/// How much of the tool activity a chat is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolProgress {
    /// None of it.
    Off,
    /// A call when the tool changes.
    New,
    /// Every call, shortened.
    All,
    /// Every call with its full arguments.
    Verbose,
}

impl ToolProgress {
    fn parse(word: &str) -> Option<Self> {
        match word {
            "off" => Some(Self::Off),
            "new" => Some(Self::New),
            "all" => Some(Self::All),
            "verbose" => Some(Self::Verbose),
            _ => None,
        }
    }

    /// A value of `config.yaml`, where YAML turns `off` into a boolean.
    /// `log` writes to a file instead of the chat. `None` for a value that
    /// means nothing, which must not turn the display on.
    fn configured(value: &Value) -> Option<Self> {
        let word = match value {
            Value::Bool(on) => return Some(if *on { Self::All } else { Self::Off }),
            Value::String(word) => word.trim().to_lowercase(),
            Value::Number(number) => number.to_string(),
            _ => return None,
        };
        match word.as_str() {
            "0" | "false" | "no" | "log" => Some(Self::Off),
            "1" | "true" | "yes" | "on" => Some(Self::All),
            word => Self::parse(word),
        }
    }

    /// What a platform shows when nothing is configured: nothing where
    /// each call would stay behind as a message of its own.
    fn built_in(platform: &str) -> Self {
        match platform {
            "telegram" | "slack" | "bluebubbles" | "photon" | "signal" | "whatsapp_cloud"
            | "email" | "sms" | "webhook" => Self::Off,
            "matrix" | "mattermost" | "buzz" | "whatsapp" => Self::New,
            _ => Self::All,
        }
    }

    fn next(self) -> Self {
        match self {
            Self::Off => Self::New,
            Self::New => Self::All,
            Self::All => Self::Verbose,
            Self::Verbose => Self::Off,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::New => "new",
            Self::All => "all",
            Self::Verbose => "verbose",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Off => "⚙️ Tool progress: **OFF** — no tool activity shown.",
            Self::New => {
                "⚙️ Tool progress: **NEW** — shown when tool changes (preview length: \
                 `display.tool_preview_length`, default 40)."
            }
            Self::All => {
                "⚙️ Tool progress: **ALL** — every tool call shown (preview length: \
                 `display.tool_preview_length`, default 40)."
            }
            Self::Verbose => "⚙️ Tool progress: **VERBOSE** — every tool call with full arguments.",
        }
    }
}

/// When a chat gets spoken replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceMode {
    /// Never.
    Off,
    /// In answer to a voice message.
    VoiceOnly,
    /// Always.
    All,
}

impl VoiceMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::VoiceOnly => "voice_only",
            Self::All => "all",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off (text only)",
            Self::VoiceOnly => "On (voice reply to voice messages)",
            Self::All => "TTS (voice reply to all messages)",
        }
    }
}

/// What one chat set for itself. A value that is missing, or that no
/// command here writes, counts as not set.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatSettings(Map<String, Value>);

impl ChatSettings {
    /// Read the settings of a route as [`Mailbox::settings`] returns them.
    pub fn parse(json: &str) -> Result<Self, String> {
        serde_json::from_str(json)
            .map(Self)
            .map_err(|_| "the settings of this chat are unreadable".to_owned())
    }

    /// What a message does that arrives now, while a turn is running.
    pub fn busy_mode(&self, config: &Value) -> Mode {
        let configured = || parse_mode(config.pointer("/display/busy_input_mode")?.as_str()?);
        self.text(BUSY_KEY)
            .and_then(parse_mode)
            .or_else(configured)
            .unwrap_or(Mode::Interrupt)
    }

    /// Whether the chat is muted at `now`, in Unix seconds.
    pub fn muted(&self, now: i64) -> bool {
        self.0
            .get(MUTE_KEY)
            .and_then(Value::as_i64)
            .is_some_and(|until| until == MUTED_FOR_GOOD || until > now)
    }

    /// Whether to drop the message `text` because the chat is muted. Slash
    /// commands always get through, or nobody could lift the mute.
    pub fn ignores(&self, text: &str, now: i64) -> bool {
        self.muted(now) && super::parse(text).is_none()
    }

    /// Whether final replies carry the runtime footer.
    pub fn footer(&self, config: &Value, platform: &str) -> bool {
        self.0
            .get(FOOTER_KEY)
            .and_then(Value::as_bool)
            .unwrap_or_else(|| configured_footer(config, platform).0)
    }

    /// How much tool activity to show.
    pub fn tool_progress(&self, config: &Value, platform: &str) -> ToolProgress {
        self.text(VERBOSE_KEY)
            .and_then(ToolProgress::parse)
            .unwrap_or_else(|| configured_progress(config, platform))
    }

    /// When to speak a reply; `None` when the chat never chose.
    pub fn voice(&self) -> Option<VoiceMode> {
        [VoiceMode::Off, VoiceMode::VoiceOnly, VoiceMode::All]
            .into_iter()
            .find(|mode| self.text(VOICE_KEY) == Some(mode.as_str()))
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.0.get(key)?.as_str()
    }

    fn set(&mut self, key: &str, value: Value) {
        self.0.insert(key.to_owned(), value);
    }
}

/// A busy mode by name.
fn parse_mode(word: &str) -> Option<Mode> {
    match word.trim().to_lowercase().as_str() {
        "queue" => Some(Mode::Queue),
        "steer" => Some(Mode::Steer),
        "interrupt" => Some(Mode::Interrupt),
        _ => None,
    }
}

/// Whether `config.yaml` turns the footer on, and the fields it shows. The
/// platform's own section wins over the general one, key by key.
fn configured_footer(config: &Value, platform: &str) -> (bool, Vec<String>) {
    let general = config.pointer("/display/runtime_footer");
    let own = platform_display(config, platform).and_then(|p| p.get("runtime_footer"));
    let find = |key: &str| {
        own.and_then(|section| section.get(key))
            .or_else(|| general.and_then(|section| section.get(key)))
    };
    let fields = [own, general]
        .into_iter()
        .flatten()
        .filter_map(|section| section.get("fields")?.as_array())
        .find(|fields| !fields.is_empty())
        .map(|fields| {
            let text = |field: &Value| match field {
                Value::String(name) => name.clone(),
                other => other.to_string(),
            };
            fields.iter().map(text).collect()
        })
        .unwrap_or_else(|| DEFAULT_FOOTER_FIELDS.map(str::to_owned).to_vec());
    (find("enabled").is_some_and(truthy), fields)
}

/// The tool progress `config.yaml` asks for on `platform`. A value that
/// means nothing is passed over for the next one.
fn configured_progress(config: &Value, platform: &str) -> ToolProgress {
    let display = config.get("display");
    [
        platform_display(config, platform).and_then(|p| p.get("tool_progress")),
        // Where versions before config 16 kept it.
        display.and_then(|d| d.get("tool_progress_overrides")?.get(platform)),
        display.and_then(|d| d.get("tool_progress")),
    ]
    .into_iter()
    .flatten()
    .find_map(ToolProgress::configured)
    .unwrap_or_else(|| ToolProgress::built_in(platform))
}

/// `display.platforms.<platform>`.
fn platform_display<'a>(config: &'a Value, platform: &str) -> Option<&'a Value> {
    config.get("display")?.get("platforms")?.get(platform)
}

/// This chat's settings as they are now.
async fn settings(cx: &Context<'_>) -> Result<ChatSettings, String> {
    let (mailbox, key) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || read_settings(&mailbox, &key)).await?
}

fn read_settings(mailbox: &Mailbox, key: &str) -> Result<ChatSettings, String> {
    ChatSettings::parse(&mailbox.settings(key).map_err(store_error)?)
}

/// Change this chat's settings and return what `change` did. Keys it does
/// not touch stay.
async fn update<T: Send + 'static>(
    cx: &Context<'_>,
    change: impl FnOnce(&mut ChatSettings) -> T + Send + 'static,
) -> Result<T, String> {
    let (mailbox, key) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || {
        let _one = CHAT_WRITES.lock().unwrap_or_else(PoisonError::into_inner);
        let mut settings = read_settings(&mailbox, &key)?;
        let before = settings.clone();
        let done = change(&mut settings);
        if settings != before {
            let json = Value::Object(settings.0).to_string();
            mailbox.set_settings(&key, &json).map_err(store_error)?;
        }
        Ok(done)
    })
    .await?
}

// --------------------------------------------------------------- /mute

/// Read a duration, a positive whole number directly followed by `m` or
/// `h`, as seconds. `None` for anything else, including one too long to
/// count.
pub fn parse_duration(raw: &str) -> Option<i64> {
    let (digits, unit) = [("m", MINUTE), ("h", HOUR)]
        .into_iter()
        .find_map(|(suffix, unit)| Some((raw.strip_suffix(suffix)?, unit)))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits
        .parse::<i64>()
        .ok()
        .filter(|count| *count > 0)?
        .checked_mul(unit)
}

/// A duration in its two largest units.
fn format_duration(seconds: i64) -> String {
    let (days, hours) = (seconds / DAY, seconds % DAY / HOUR);
    let minutes = seconds % HOUR / MINUTE;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{}m", minutes.max(1))
    }
}

/// `/mute` mutes the chat until the next `/mute`; `/mute 30m` for a while,
/// in place of any mute in force.
async fn mute(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let now = cx.now;
    if args.is_empty() {
        return update(cx, move |settings| {
            if settings.muted(now) {
                settings.0.remove(MUTE_KEY);
                UNMUTED.to_owned()
            } else {
                settings.set(MUTE_KEY, json!(MUTED_FOR_GOOD));
                MUTED.to_owned()
            }
        })
        .await;
    }
    let expiry = parse_duration(&args.to_lowercase())
        .and_then(|seconds| Some((seconds, now.checked_add(seconds)?)));
    let Some((seconds, until)) = expiry else {
        return Ok(MUTE_USAGE.to_owned());
    };
    update(cx, move |settings| settings.set(MUTE_KEY, json!(until))).await?;
    Ok(format!(
        "🔇 Muted for {}. I'll ignore messages in this chat until then — slash commands still \
         work, and `/mute` again lifts it early.",
        format_duration(seconds)
    ))
}

// --------------------------------------------------------------- /busy

/// `/busy` shows or sets what a message does while a turn is running.
async fn busy(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if matches!(args.to_lowercase().as_str(), "" | "status") {
        let (name, behavior) = match settings(cx).await?.busy_mode(cx.config) {
            Mode::Queue => ("queue", "queues for next turn"),
            Mode::Steer => ("steer", "steers into current run (after next tool call)"),
            Mode::Interrupt => ("interrupt", "interrupts current run"),
        };
        return Ok(format!(
            "**Busy input mode:** `{name}`\nMessages while busy: _{behavior}_\n\
             Change with `/busy queue`, `/busy steer`, or `/busy interrupt`."
        ));
    }
    let Some(mode) = parse_mode(args) else {
        return Ok(format!(
            "Unknown mode `{}`. Use `/busy queue`, `/busy steer`, or `/busy interrupt`.",
            plain(args)
        ));
    };
    let (name, behavior) = match mode {
        Mode::Queue => (
            "queue",
            "Messages will be queued for the next turn while Hermes is busy.",
        ),
        Mode::Steer => (
            "steer",
            "Messages will be steered into the current run (after the next tool call).",
        ),
        Mode::Interrupt => (
            "interrupt",
            "Messages will interrupt the current run while Hermes is busy.",
        ),
    };
    update(cx, move |settings| settings.set(BUSY_KEY, json!(name))).await?;
    Ok(format!(
        "Busy input mode set to **`{name}`** (saved).\n_{behavior}_"
    ))
}

// ------------------------------------------------------------- /footer

/// `/footer` toggles, sets or shows the runtime footer of this chat.
async fn footer(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let platform = cx.event.msg.platform.as_str();
    let state = |on: bool| if on { "ON" } else { "OFF" };
    let wanted = match args.to_lowercase().as_str() {
        "status" | "?" => {
            let on = settings(cx).await?.footer(cx.config, platform);
            let (_, fields) = configured_footer(cx.config, platform);
            return Ok(format!(
                "📎 Runtime footer: **{}**\nFields: `{}`\nPlatform: `{platform}`",
                state(on),
                fields.join(", ")
            ));
        }
        "" => None,
        "on" | "enable" | "true" | "1" => Some(true),
        "off" | "disable" | "false" | "0" => Some(false),
        _ => return Ok(FOOTER_USAGE.to_owned()),
    };
    let (config, platform) = (cx.config.clone(), platform.to_owned());
    let on = update(cx, move |settings| {
        let on = wanted.unwrap_or_else(|| !settings.footer(&config, &platform));
        settings.set(FOOTER_KEY, json!(on));
        on
    })
    .await?;
    Ok(format!(
        "📎 Runtime footer: **{}**\n_(saved for this chat — takes effect on next message)_",
        state(on)
    ))
}

// ------------------------------------------------------------ /verbose

/// `/verbose` steps this chat through the tool progress modes, or sets one.
async fn verbose(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if !resolve("verbose").is_some_and(|descriptor| descriptor.enabled(cx.config)) {
        return Ok(VERBOSE_NOT_ENABLED.to_owned());
    }
    let wanted = ToolProgress::parse(&args.to_lowercase());
    if wanted.is_none() && !args.is_empty() {
        return Ok(VERBOSE_USAGE.to_owned());
    }
    let (config, platform) = (cx.config.clone(), cx.event.msg.platform.clone());
    let mode = update(cx, move |settings| {
        let mode = wanted.unwrap_or_else(|| settings.tool_progress(&config, &platform).next());
        settings.set(VERBOSE_KEY, json!(mode.as_str()));
        mode
    })
    .await?;
    Ok(format!(
        "{}\n_(saved for this chat — takes effect on next message)_",
        mode.description()
    ))
}

// -------------------------------------------------------------- /voice

/// Whether a reply could be spoken in this chat; the error says why not.
fn speech(cx: &Context<'_>) -> Result<(), String> {
    let sends_voice = cx
        .registry
        .get(&cx.event.msg.platform)
        .is_some_and(|adapter| adapter.capabilities().voice_send);
    if !sends_voice {
        return Err("this platform cannot send voice messages".to_owned());
    }
    let provider = cx
        .config
        .pointer("/tts/provider")
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or(DEFAULT_TTS_PROVIDER);
    resolve_speech_route(SpeechKind::Tts, provider, cx.config, Some(cx.secrets)).map(|_| ())
}

fn voice_unavailable(reason: &str) -> String {
    format!("Voice replies are not available here: {reason}.")
}

/// `/voice` toggles, sets or shows spoken replies. The modes that speak
/// are offered and accepted only where a speech provider can serve them.
async fn voice(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let speech = speech(cx);
    let wanted = match args.to_lowercase().as_str() {
        "status" => {
            // Effective mode: the chat's own choice wins, else the
            // `voice.auto_tts` config default (plan 07 S15b), else Off.
            let mode = settings(cx).await?.voice().unwrap_or_else(|| {
                if crate::messaging::voice_auto_tts_config_enabled(cx.config) {
                    VoiceMode::VoiceOnly
                } else {
                    VoiceMode::Off
                }
            });
            let mut reply = format!("Voice mode: {}", mode.label());
            if let Err(reason) = speech {
                reply.push_str(&format!("\n⚠️ {}", voice_unavailable(&reason)));
            }
            return Ok(reply);
        }
        "channel" | "join" | "leave" => return Ok(VOICE_CHANNELS.to_owned()),
        "" => None,
        "on" | "enable" => Some(VoiceMode::VoiceOnly),
        "tts" => Some(VoiceMode::All),
        "off" | "disable" => Some(VoiceMode::Off),
        _ => {
            let modes = if speech.is_ok() { "on|off|tts" } else { "off" };
            return Ok(format!("Usage: `/voice [{modes}|status]`"));
        }
    };
    update(cx, move |settings| {
        let mode = wanted.unwrap_or(match settings.voice() {
            None | Some(VoiceMode::Off) => VoiceMode::VoiceOnly,
            Some(_) => VoiceMode::Off,
        });
        if mode != VoiceMode::Off
            && let Err(reason) = &speech
        {
            return format!("{} Nothing was changed.", voice_unavailable(reason));
        }
        settings.set(VOICE_KEY, json!(mode.as_str()));
        match (wanted, mode) {
            (None, mode) => voice_help(mode, speech.is_ok()),
            (_, VoiceMode::Off) => VOICE_OFF.to_owned(),
            (_, VoiceMode::VoiceOnly) => {
                "Voice mode enabled.\nI'll reply with voice when you send \
                 voice messages.\nUse /voice tts to get voice replies for all messages."
                    .to_owned()
            }
            (_, VoiceMode::All) => {
                "Auto-TTS enabled.\nAll replies will include a voice message.".to_owned()
            }
        }
    })
    .await
}

/// The answer to a bare `/voice`: what it did and what else there is.
fn voice_help(mode: VoiceMode, can_speak: bool) -> String {
    let toggled = match mode {
        VoiceMode::Off => "Voice mode disabled.",
        _ => "Voice mode enabled.",
    };
    let mut help = format!("{toggled}\n\n**How /voice works**\n");
    if can_speak {
        help.push_str(
            "• `/voice on` — voice reply when you send a voice message\n\
             • `/voice tts` — voice reply to *every* message\n",
        );
    }
    help.push_str(
        "• `/voice off` — back to text-only replies\n\
         • `/voice status` — show the current mode",
    );
    if can_speak {
        help.push_str("\n• `/voice` (no argument) — quick toggle between on and off");
    }
    help
}

// ------------------------------------------------------------ /sethome

/// What became of a `/sethome`.
#[derive(Debug)]
enum HomeChange {
    /// Saved and live.
    Done,
    /// The environment names other values; nothing was changed.
    Overridden {
        /// The variables that do.
        variables: Vec<String>,
        /// Where deliveries go.
        effective: Option<Route>,
    },
    /// The settings could not be saved.
    NotSaved(&'static str),
    /// Saved for the next start, but deliveries still go where they went.
    NotLive(Option<Route>),
}

/// Make the chat and topic the command came from the profile's home
/// channel.
async fn set_home(cx: &Context<'_>) -> Result<String, String> {
    if !cx.operator {
        return Ok(HOME_NOT_OPERATOR.to_owned());
    }
    let platform = cx.event.msg.platform.clone();
    let route = home_route(cx.event);
    let name = chat_name(cx, &platform, &route.chat).await;
    let (profile, environment) = (cx.profile.clone(), cx.state.env_snapshot());
    let (mailbox, account) = (cx.mailbox.clone(), cx.account.to_owned());
    let (target, title) = (route.clone(), name.clone());
    let change = blocking(move || {
        let _one = HOME_WRITES.lock().unwrap_or_else(PoisonError::into_inner);
        // A store that fails is noticed here, before anything is changed.
        let before = effective_home_channel(&mailbox, &platform, &account, None)?;
        // Only the default profile sees the daemon's environment.
        if profile.name == hermes_home::DEFAULT_PROFILE {
            let variables = overriding(&platform, &target, |key| environment.get(key));
            if !variables.is_empty() {
                let secrets = isolated_secrets(&profile, &environment);
                let effective = home_from_env(&platform, |key| secrets.get(key)).or(before);
                return Ok(HomeChange::Overridden {
                    variables,
                    effective,
                });
            }
        }
        let thread = target.thread.as_deref();
        if let Err(reason) = save_home(&profile.home, &platform, &target.chat, thread, &title) {
            return Ok(HomeChange::NotSaved(reason));
        }
        match set_live_home(&mailbox, &platform, &account, Some(&target)) {
            Ok(()) => Ok(HomeChange::Done),
            Err(err) => {
                eprintln!("{LOG}: the home channel is saved but not live: {err}");
                Ok(HomeChange::NotLive(before))
            }
        }
    })
    .await?;
    change.map(|change| home_reply(&change, &name, &route.chat))
}

fn home_reply(change: &HomeChange, name: &str, chat: &str) -> String {
    match change {
        HomeChange::Done => format!(
            "✅ Home channel set to **{name}** (ID: {chat}).\n\
             Cron jobs and cross-platform messages will be delivered here."
        ),
        HomeChange::Overridden {
            variables,
            effective,
        } => format!(
            "⚠️ The home channel was not changed. The environment Hermes was started with sets \
             {}, which overrides what is saved here. Cron jobs and cross-platform messages go to \
             {}. Change or remove that there, restart Hermes and send /sethome again.",
            variables
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(" and "),
            destination(effective.as_ref())
        ),
        HomeChange::NotSaved(reason) => format!("Failed to save home channel: {reason}"),
        HomeChange::NotLive(before) => format!(
            "⚠️ The home channel was saved, but the running gateway could not switch to it. Until \
             Hermes restarts, cron jobs and cross-platform messages go to {}. Send /sethome again \
             to retry.",
            destination(before.as_ref())
        ),
    }
}

/// A destination in words.
fn destination(route: Option<&Route>) -> String {
    match route {
        None => "the destination configured before, if any".to_owned(),
        Some(route) => match &route.thread {
            Some(thread) => format!("chat `{}`, topic `{thread}`", route.chat),
            None => format!("chat `{}`", route.chat),
        },
    }
}

/// Where the event came from, as a destination. Slack gives a message
/// outside a thread its own id as thread, to reply under; a home channel
/// is not tied to that one message.
fn home_route(event: &Event) -> Route {
    let mut route = event.route.clone();
    let synthetic = |thread: &String| {
        event.msg.platform == "slack" && event.msg.message_id.as_ref() == Some(thread)
    };
    route.thread = route
        .thread
        .filter(|thread| !thread.trim().is_empty() && !synthetic(thread));
    route
}

/// The home variables in the process environment, read through `process`,
/// that would win over `target` once it is saved.
///
/// A blank chat variable hides the one in `.env` and leaves the decision to
/// `config.yaml`, which has the same target, so it overrides nothing and
/// neither does the topic that goes with it.
fn overriding<'a>(
    platform: &str,
    target: &Route,
    process: impl Fn(&str) -> Option<&'a str>,
) -> Vec<String> {
    let Some(chat_var) = home_env_var(platform) else {
        return Vec::new();
    };
    let chat = process(&chat_var).map(str::trim);
    if chat == Some("") {
        return Vec::new();
    }
    let thread_var = format!("{chat_var}{HOME_ENV_THREAD_SUFFIX}");
    let thread = process(&thread_var).map(str::trim);
    let mut variables = Vec::new();
    if chat.is_some_and(|chat| chat != target.chat) {
        variables.push(chat_var);
    }
    if thread.is_some_and(|thread| thread != target.thread.as_deref().unwrap_or_default()) {
        variables.push(thread_var);
    }
    variables
}

/// The destination the home variables name, read through `value`.
fn home_from_env<'a>(platform: &str, value: impl Fn(&str) -> Option<&'a str>) -> Option<Route> {
    let chat_var = home_env_var(platform)?;
    let text = |key: &str| {
        let text = value(key)?.trim();
        (!text.is_empty()).then(|| text.to_owned())
    };
    Some(Route {
        chat: text(&chat_var)?,
        // Not known from an id alone; nothing is delivered by this route.
        kind: hermes_gateway::Kind::Group,
        thread: text(&format!("{chat_var}{HOME_ENV_THREAD_SUFFIX}")),
        scope: None,
    })
}

/// What the platform calls the chat, or its id.
async fn chat_name(cx: &Context<'_>, platform: &str, chat: &str) -> String {
    let adapter = cx
        .registry
        .get(platform)
        .filter(|adapter| adapter.capabilities().chat_info);
    let Some(adapter) = adapter else {
        return chat.to_owned();
    };
    match tokio::time::timeout(CHAT_NAME_TIMEOUT, adapter.get_chat_info(chat)).await {
        Ok(Ok(info)) => {
            let name = plain(&info.name);
            if name.is_empty() {
                chat.to_owned()
            } else {
                name
            }
        }
        Ok(Err(err)) => {
            eprintln!("{LOG}: no name for the home channel: {err}");
            chat.to_owned()
        }
        Err(_) => {
            eprintln!("{LOG}: no name for the home channel: {platform} did not answer in time");
            chat.to_owned()
        }
    }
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

fn store_error(err: hermes_store::StoreError) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::messaging::chat_key;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, ChatInfo, InboundMessage, Kind,
        OutboundMessage, PlatformAdapter, ReceiptId,
    };

    use crate::commands::parse;
    use crate::cron_ticker::ProfileInfo;
    use crate::messaging::approvals::Requests;
    use crate::messaging::busy::Live;
    use crate::platforms::{self, FACTORIES};
    use crate::state::RuntimeState;

    const NOW: i64 = 1_000;
    const ACCOUNT: &str = "123";
    const CHAT_VAR: &str = "TELEGRAM_HOME_CHANNEL";
    const THREAD_VAR: &str = "TELEGRAM_HOME_CHANNEL_THREAD_ID";

    /// A Telegram that knows the titles of its chats and can send voice.
    struct FakeTelegram;

    #[async_trait]
    impl PlatformAdapter for FakeTelegram {
        fn platform(&self) -> &str {
            "telegram"
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Ok("receipt".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                chat_info: true,
                voice_send: true,
                ..AdapterCapabilities::text_only()
            }
        }
        async fn get_chat_info(&self, chat_id: &str) -> Result<ChatInfo, AdapterError> {
            match chat_id {
                "-8" => Ok(ChatInfo {
                    name: "Ops \n*room*".to_owned(),
                    chat_type: "forum".to_owned(),
                    username: None,
                }),
                _ => Err(AdapterError::unsupported("telegram", "get_chat_info")),
            }
        }
    }

    /// One profile with a Telegram bot.
    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        env: ProcessEnvSnapshot,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Requests,
    }

    /// Where a command comes from.
    #[derive(Clone, Copy)]
    struct At {
        chat: &'static str,
        kind: Kind,
        thread: Option<&'static str>,
    }

    const TOPIC: At = At {
        chat: "-8",
        kind: Kind::Group,
        thread: Some("7"),
    };
    const DM: At = At {
        chat: "42",
        kind: Kind::Dm,
        thread: None,
    };

    impl At {
        fn event(self, text: &str) -> Event {
            let mut event = Event::legacy(InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: self.chat.to_owned(),
                user_id: "u1".to_owned(),
                text: text.to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: NOW as f64,
            });
            event.route.kind = self.kind;
            event.route.thread = self.thread.map(str::to_owned);
            event
        }

        /// As the host forms it.
        fn key(self) -> String {
            let event = self.event("");
            let chat = chat_key("default", &event, true, false);
            json!(["telegram", ACCOUNT, chat, self.kind, self.thread, null]).to_string()
        }
    }

    fn rig_for(profile: &str, env: &[(&str, &str)]) -> Rig {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join(".env"),
            "# my bot\nTELEGRAM_BOT_TOKEN=123:abc\nOTHER=\"two words\"\n",
        )
        .unwrap();
        let env = ProcessEnvSnapshot::from_vars(env.iter().copied());
        let state = RuntimeState::new(1, home.path().to_path_buf());
        state.set_env_snapshot(Arc::new(env.clone()));
        let mut registry = AdapterRegistry::new();
        registry.register(Box::new(FakeTelegram)).unwrap();
        Rig {
            profile: ProfileInfo {
                name: profile.to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            env,
            config: json!({}),
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(state),
            registry,
            live: Live::new(0.0),
            requests: Requests::new(),
            home,
        }
    }

    fn rig() -> Rig {
        rig_for("default", &[])
    }

    impl Rig {
        /// Send `text` from `at` and return the answer.
        async fn run(&self, at: At, operator: bool, text: &str) -> Result<String, String> {
            let (event, key) = (at.event(text), at.key());
            let sid = self.mailbox.route(&key, false).unwrap();
            let secrets = platforms::isolated_secrets(&self.profile, &self.env);
            let cx = Context {
                profile: &self.profile,
                secrets: &secrets,
                config: &self.config,
                event: &event,
                key: &key,
                sid: sid.as_str(),
                generation: 0,
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: ACCOUNT,
                now: NOW,
                busy: false,
                operator,
                confirmed: false,
            };
            match dispatch(&cx, &parse(text).unwrap()).await? {
                Some(Effect::Reply(reply)) => Ok(reply),
                other => panic!("{text} was not answered: {other:?}"),
            }
        }

        fn settings(&self, at: At) -> Value {
            serde_json::from_str(&self.mailbox.settings(&at.key()).unwrap()).unwrap()
        }

        /// The destination in use now, as chat and topic.
        fn live_home(&self) -> Option<(String, Option<String>)> {
            let p = json!(["telegram", ACCOUNT]).to_string();
            let route = self.mailbox.home(&p).unwrap()?;
            let route: Route = serde_json::from_str(&route).unwrap();
            Some((route.chat, route.thread))
        }

        /// The destination a restarted gateway reads from the settings.
        fn reopened_home(&self) -> Option<(String, Option<String>)> {
            let catalogs =
                platforms::collect(vec![self.profile.clone()], &self.env, FACTORIES).unwrap();
            let route = catalogs[0].bindings["telegram"].home.clone()?;
            Some((route.chat, route.thread))
        }

        fn file(&self, name: &str) -> Option<String> {
            std::fs::read_to_string(self.home.path().join(name)).ok()
        }
    }

    fn at(chat: &str, thread: Option<&str>) -> Option<(String, Option<String>)> {
        Some((chat.to_owned(), thread.map(str::to_owned)))
    }

    #[tokio::test]
    async fn settings_home_topic() {
        let rig = rig();
        let reply = rig.run(TOPIC, true, "/sethome").await.unwrap();
        assert_eq!(
            reply,
            "✅ Home channel set to **Ops room** (ID: -8).\n\
             Cron jobs and cross-platform messages will be delivered here."
        );
        assert_eq!(rig.live_home(), at("-8", Some("7")));
        assert_eq!(rig.reopened_home(), at("-8", Some("7")));

        // A plain chat has no topic: the old one goes, now and after a
        // restart. Without a title the chat id is the name.
        let reply = rig.run(DM, true, "/sethome").await.unwrap();
        assert!(
            reply.starts_with("✅ Home channel set to **42** (ID: 42).\n"),
            "{reply}"
        );
        assert_eq!(rig.live_home(), at("42", None));
        assert_eq!(rig.reopened_home(), at("42", None));

        // The rest of the file is as the owner wrote it.
        let env = rig.file(".env").unwrap();
        assert!(
            env.starts_with("# my bot\nTELEGRAM_BOT_TOKEN=123:abc\nOTHER=\"two words\"\n"),
            "{env}"
        );
    }

    #[tokio::test]
    async fn settings_home_second_profile_inherits_nothing() {
        // The shell that started the daemon names a home for the default
        // profile's bot.
        let env = [(CHAT_VAR, "-100111"), (THREAD_VAR, "5")];
        let work = rig_for("work", &env);
        assert_eq!(work.reopened_home(), None);
        assert_eq!(work.live_home(), None);
        work.run(DM, true, "/sethome").await.unwrap();
        assert_eq!(work.live_home(), at("42", None));
        assert_eq!(work.reopened_home(), at("42", None));

        let default = rig_for("default", &env);
        assert_eq!(default.live_home(), None);
        assert_eq!(default.reopened_home(), at("-100111", Some("5")));
    }

    #[tokio::test]
    async fn settings_home_needs_an_operator() {
        let rig = rig();
        let before = rig.file(".env");
        let reply = rig.run(TOPIC, false, "/sethome").await.unwrap();
        assert!(!reply.contains('✅'), "{reply}");
        assert_eq!(rig.live_home(), None);
        assert_eq!(rig.file(".env"), before);
        assert_eq!(rig.file("config.yaml"), None);

        // A typed destination is not one.
        rig.run(DM, true, "/sethome -999 13").await.unwrap();
        assert_eq!(rig.live_home(), at("42", None));
        assert_eq!(rig.reopened_home(), at("42", None));
    }

    #[tokio::test]
    async fn settings_mute() {
        assert_eq!(parse_duration("30m"), Some(1_800));
        assert_eq!(parse_duration("2h"), Some(7_200));
        for bad in [
            "",
            "m",
            "0m",
            "0h",
            "-5m",
            "+5m",
            "5",
            "5s",
            "5d",
            "1.5h",
            "5 m",
            "5mm",
            "٣m",
            "99999999999999999999h",
            "9223372036854775807h",
        ] {
            assert_eq!(parse_duration(bad), None, "{bad:?}");
        }

        let rig = rig();
        let reply = rig.run(DM, false, "/mute 30m").await.unwrap();
        assert!(reply.starts_with("🔇 Muted for 30m. "), "{reply}");
        assert_eq!(rig.settings(DM), json!({"mute_until": NOW + 1_800}));
        // A duration replaces the mute in force.
        let reply = rig.run(DM, false, "/mute 2h").await.unwrap();
        assert!(reply.starts_with("🔇 Muted for 2h 0m. "), "{reply}");
        assert_eq!(rig.settings(DM), json!({"mute_until": NOW + 7_200}));
        // Another chat is not affected.
        assert_eq!(rig.settings(TOPIC), json!({}));

        // Refused input changes nothing. The last one is a duration that can
        // be counted, but not added to the present.
        let huge = format!("/mute {}m", i64::MAX / 60);
        for bad in [
            "/mute soon",
            "/mute 0m",
            "/mute 30",
            "/mute 30m please",
            &huge,
        ] {
            let reply = rig.run(DM, false, bad).await.unwrap();
            assert!(reply.starts_with("Usage: `/mute [duration]`"), "{reply}");
            assert_eq!(rig.settings(DM), json!({"mute_until": NOW + 7_200}));
        }

        let reply = rig.run(DM, false, "/mute").await.unwrap();
        assert_eq!(reply, "🔊 Unmuted — I'm listening to this chat again.");
        assert_eq!(rig.settings(DM), json!({}));
        let reply = rig.run(DM, false, "/mute").await.unwrap();
        assert!(reply.starts_with("🔇 Muted. "), "{reply}");
        assert_eq!(rig.settings(DM), json!({"mute_until": -1}));
    }

    #[tokio::test]
    async fn settings_busy() {
        let mut rig = rig();
        rig.config = json!({"display": {"busy_input_mode": "queue"}});
        let reply = rig.run(DM, false, "/busy").await.unwrap();
        assert!(reply.contains("`queue`"), "{reply}");
        assert!(reply.contains("queues for next turn"), "{reply}");

        let reply = rig.run(DM, false, "/busy drop").await.unwrap();
        assert_eq!(
            reply,
            "Unknown mode `drop`. Use `/busy queue`, `/busy steer`, or `/busy interrupt`."
        );
        assert_eq!(rig.settings(DM), json!({}));

        let reply = rig.run(DM, false, "/busy Steer").await.unwrap();
        assert!(reply.contains("**`steer`**"), "{reply}");
        assert_eq!(rig.settings(DM), json!({"busy_input_mode": "steer"}));
        let reply = rig.run(DM, false, "/busy status").await.unwrap();
        assert!(reply.contains("`steer`"), "{reply}");
        // Another chat keeps the configured mode.
        let reply = rig.run(TOPIC, false, "/busy status").await.unwrap();
        assert!(reply.contains("`queue`"), "{reply}");
    }

    #[tokio::test]
    async fn settings_home_names_what_the_environment_overrides() {
        let untouched = |rig: &Rig, env: &Option<String>| {
            assert_eq!(rig.live_home(), None);
            assert_eq!(&rig.file(".env"), env);
            assert_eq!(rig.file("config.yaml"), None);
        };
        // Another chat, in a topic of its own.
        let rig = rig_for("default", &[(CHAT_VAR, "-100111"), (THREAD_VAR, "5")]);
        let before = rig.file(".env");
        let reply = rig.run(DM, true, "/sethome").await.unwrap();
        assert!(!reply.contains('✅'), "{reply}");
        assert!(reply.contains("`TELEGRAM_HOME_CHANNEL`"), "{reply}");
        assert!(reply.contains("chat `-100111`, topic `5`"), "{reply}");
        untouched(&rig, &before);

        // The same chat, but another topic.
        let rig = rig_for("default", &[(CHAT_VAR, "-8"), (THREAD_VAR, "5")]);
        let before = rig.file(".env");
        let reply = rig.run(TOPIC, true, "/sethome").await.unwrap();
        assert!(
            reply.contains("sets `TELEGRAM_HOME_CHANNEL_THREAD_ID`,"),
            "{reply}"
        );
        assert!(reply.contains("chat `-8`, topic `5`"), "{reply}");
        untouched(&rig, &before);

        // What names the same place, or leaves it to the settings, is no
        // conflict, and what is confirmed is what a restart finds.
        for env in [
            vec![(CHAT_VAR, "-8"), (THREAD_VAR, "7")],
            vec![(CHAT_VAR, "-8")],
            vec![(THREAD_VAR, "7")],
            vec![(CHAT_VAR, ""), (THREAD_VAR, "5")],
        ] {
            let rig = rig_for("default", &env);
            let reply = rig.run(TOPIC, true, "/sethome").await.unwrap();
            assert!(reply.contains('✅'), "{env:?}: {reply}");
            assert_eq!(rig.live_home(), at("-8", Some("7")), "{env:?}");
            assert_eq!(rig.reopened_home(), at("-8", Some("7")), "{env:?}");
        }
    }

    #[tokio::test]
    async fn settings_home_confirms_nothing_half_done() {
        let rig = rig();
        rig.run(TOPIC, true, "/sethome").await.unwrap();
        // The settings cannot be saved: the live route stays with them.
        std::fs::write(rig.home.path().join("config.yaml"), "platforms: 3\n").unwrap();
        let reply = rig.run(DM, true, "/sethome").await.unwrap();
        assert!(
            reply.starts_with("Failed to save home channel: "),
            "{reply}"
        );
        assert!(
            !reply.contains(rig.home.path().to_str().unwrap()),
            "{reply}"
        );
        assert_eq!(rig.live_home(), at("-8", Some("7")));
        assert_eq!(rig.file("config.yaml").unwrap(), "platforms: 3\n");
        assert!(
            rig.file(".env")
                .unwrap()
                .contains("TELEGRAM_HOME_CHANNEL=-8\n")
        );

        // Saved, but not switched.
        let change = HomeChange::NotLive(Some(TOPIC.event("").route));
        let reply = home_reply(&change, "Ana", "42");
        assert!(!reply.contains('✅'), "{reply}");
        assert!(reply.contains("chat `-8`, topic `7`"), "{reply}");
    }

    #[test]
    fn settings_home_is_not_tied_to_one_slack_message() {
        let mut event = DM.event("/sethome");
        event.route.thread = Some("m1".to_owned());
        assert_eq!(home_route(&event).thread.as_deref(), Some("m1"));
        event.msg.platform = "slack".to_owned();
        assert_eq!(home_route(&event).thread, None);
        event.route.thread = Some("m0".to_owned());
        assert_eq!(home_route(&event).thread.as_deref(), Some("m0"));
        event.route.thread = Some(String::new());
        assert_eq!(home_route(&event).thread, None);
    }

    #[test]
    fn settings_mute_never_silences_commands() {
        let muted = ChatSettings::parse(r#"{"mute_until": 1060}"#).unwrap();
        assert!(muted.ignores("hello", NOW));
        assert!(muted.ignores("/home/me/notes.txt", NOW), "a path");
        for command in ["/mute", "/stop", "/nosuch", " /help"] {
            assert!(!muted.ignores(command, NOW), "{command}");
        }
        assert!(!muted.ignores("hello", NOW + 60), "it ran out");
        let for_good = ChatSettings::parse(r#"{"mute_until": -1}"#).unwrap();
        assert!(for_good.ignores("hello", i64::MAX));
        assert!(!ChatSettings::default().ignores("hello", NOW));
        assert!(ChatSettings::parse("[]").is_err());
    }

    #[tokio::test]
    async fn settings_keep_each_other() {
        let mut rig = rig();
        rig.config = json!({"display": {"tool_progress_command": true}});
        rig.run(DM, false, "/mute").await.unwrap();
        let key = DM.key();
        let linked = r#"{"topic_session":"s1","mute_until":-1}"#;
        rig.mailbox.set_settings(&key, linked).unwrap();
        for command in ["/busy queue", "/footer on", "/verbose new", "/mute"] {
            rig.run(DM, false, command).await.unwrap();
        }
        let expected = json!({
            "topic_session": "s1", "busy_input_mode": "queue", "footer": true, "verbose": "new",
        });
        assert_eq!(rig.settings(DM), expected);
        assert_eq!(rig.settings(TOPIC), json!({}));
        let stored = ChatSettings::parse(&rig.mailbox.settings(&key).unwrap()).unwrap();
        assert_eq!(stored.busy_mode(&rig.config), Mode::Queue);
    }

    #[tokio::test]
    async fn settings_footer() {
        let mut rig = rig();
        rig.config = json!({"display": {
            "runtime_footer": {"enabled": false, "fields": ["model", "cost"]},
            "platforms": {"telegram": {"runtime_footer": {"enabled": true}}},
        }});
        let reply = rig.run(DM, false, "/footer status").await.unwrap();
        assert_eq!(
            reply,
            "📎 Runtime footer: **ON**\nFields: `model, cost`\nPlatform: `telegram`"
        );
        // It toggles what is in effect, not what was never set.
        let reply = rig.run(DM, false, "/footer").await.unwrap();
        assert!(reply.starts_with("📎 Runtime footer: **OFF**\n"), "{reply}");
        assert_eq!(rig.settings(DM), json!({"footer": false}));
        for (word, on) in [
            ("on", true),
            ("off", false),
            ("enable", true),
            ("disable", false),
            ("TRUE", true),
            ("false", false),
            ("1", true),
            ("0", false),
        ] {
            rig.run(DM, false, &format!("/footer {word}"))
                .await
                .unwrap();
            assert_eq!(rig.settings(DM), json!({"footer": on}), "{word}");
        }
        let reply = rig.run(DM, false, "/footer maybe").await.unwrap();
        assert_eq!(reply, FOOTER_USAGE);
        assert_eq!(rig.settings(DM), json!({"footer": false}));
    }

    #[tokio::test]
    async fn settings_verbose() {
        let mut rig = rig();
        let reply = rig.run(DM, false, "/verbose all").await.unwrap();
        assert_eq!(reply, VERBOSE_NOT_ENABLED);
        assert_eq!(rig.settings(DM), json!({}));

        rig.config = json!({"display": {"tool_progress_command": true, "tool_progress": false}});
        for mode in ["new", "all", "verbose", "off", "new"] {
            let reply = rig.run(DM, false, "/verbose").await.unwrap();
            assert!(reply.contains(&mode.to_uppercase()), "{reply}");
            assert_eq!(rig.settings(DM), json!({"verbose": mode}));
        }
        assert_eq!(
            rig.run(DM, false, "/verbose loud").await.unwrap(),
            VERBOSE_USAGE
        );
        rig.run(DM, false, "/verbose Verbose").await.unwrap();
        assert_eq!(rig.settings(DM), json!({"verbose": "verbose"}));
    }

    #[test]
    fn settings_verbose_default_follows_the_configuration() {
        let unset = ChatSettings::default();
        let mode = |config: Value, platform: &str| unset.tool_progress(&config, platform);
        assert_eq!(mode(json!({}), "telegram"), ToolProgress::Off);
        assert_eq!(mode(json!({}), "matrix"), ToolProgress::New);
        assert_eq!(mode(json!({}), "discord"), ToolProgress::All);
        let config = json!({"display": {
            "tool_progress": "verbose",
            "tool_progress_overrides": {"telegram": "new"},
            "platforms": {"telegram": {"tool_progress": "loud"}},
        }});
        // A typo is passed over, not taken for "on".
        assert_eq!(mode(config.clone(), "telegram"), ToolProgress::New);
        assert_eq!(mode(config, "discord"), ToolProgress::Verbose);
        let config = json!({"display": {"tool_progress": "loud"}});
        assert_eq!(mode(config, "telegram"), ToolProgress::Off);
    }

    #[tokio::test]
    async fn settings_voice() {
        // The default provider is not part of this build: nothing that
        // speaks is offered or accepted.
        let mut rig = rig();
        for command in ["/voice", "/voice on", "/voice enable", "/voice tts"] {
            let reply = rig.run(DM, false, command).await.unwrap();
            assert!(
                reply.starts_with("Voice replies are not available"),
                "{reply}"
            );
            assert_eq!(rig.settings(DM), json!({}), "{command}");
        }
        let reply = rig.run(DM, false, "/voice what").await.unwrap();
        assert_eq!(reply, "Usage: `/voice [off|status]`");
        assert_eq!(rig.run(DM, false, "/voice off").await.unwrap(), VOICE_OFF);
        assert_eq!(rig.settings(DM), json!({"voice": "off"}));

        rig.config = json!({"tts": {"provider": "openai", "openai": {"api_key": "sk-test"}}});
        for (command, mode) in [
            ("/voice on", "voice_only"),
            ("/voice disable", "off"),
            ("/voice", "voice_only"),
            ("/voice", "off"),
            ("/voice TTS", "all"),
        ] {
            let reply = rig.run(DM, false, command).await.unwrap();
            assert!(!reply.contains("sk-test"), "{reply}");
            assert_eq!(rig.settings(DM), json!({"voice": mode}), "{command}");
        }
        let reply = rig.run(DM, false, "/voice status").await.unwrap();
        assert_eq!(reply, "Voice mode: TTS (voice reply to all messages)");
        let reply = rig.run(DM, false, "/voice").await.unwrap();
        assert!(reply.contains("`/voice tts`"), "{reply}");
        assert_eq!(
            rig.run(DM, false, "/voice join").await.unwrap(),
            VOICE_CHANNELS
        );

        // A platform without voice messages cannot have it either.
        rig.registry = AdapterRegistry::new();
        let reply = rig.run(DM, false, "/voice on").await.unwrap();
        assert!(reply.contains("cannot send voice messages"), "{reply}");
    }
}
