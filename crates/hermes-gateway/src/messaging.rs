//! Rich messaging wire records shared by every platform adapter.
//!
//! [`Event`] wraps the frozen legacy [`InboundMessage`] with its
//! outbound [`Route`], provider files and callback metadata. Wire
//! enum names are lowercase. [`Event`]'s `Debug` output deliberately
//! omits message and callback contents.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::adapter::InboundMessage;
use crate::webhook::hex_encode;

/// Default maximum text length, in platform units, for adapters that
/// do not report their own [`Limits`].
pub const DEFAULT_TEXT_LIMIT: usize = 4096;
/// Default maximum caption length for adapters that do not report
/// their own [`Limits`].
pub const DEFAULT_CAPTION_LIMIT: usize = 1024;

/// Conversation shape of a [`Route`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// One-to-one conversation.
    Dm,
    /// Multi-party conversation without a topic.
    Group,
    /// Broadcast channel.
    Channel,
    /// Topic or thread within a conversation.
    Thread,
}

/// Media category of a [`RemoteFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    /// Still image.
    Image,
    /// Voice note.
    Voice,
    /// Audio attachment.
    Audio,
    /// Video attachment.
    Video,
    /// Generic document attachment.
    Document,
}

/// One file referenced by an inbound event, not yet downloaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFile {
    /// Provider file id, opaque to the gateway.
    pub id: String,
    /// Media category.
    pub kind: FileKind,
    /// Provider display name, when supplied.
    pub name: Option<String>,
    /// Provider MIME type, when supplied.
    pub mime: Option<String>,
    /// Provider-reported size in bytes, when supplied.
    pub size: Option<u64>,
}

/// Outbound destination of an inbound event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Route {
    /// Platform chat or channel identifier.
    pub chat: String,
    /// Conversation shape.
    pub kind: Kind,
    /// Topic or thread identifier within the chat, when applicable.
    pub thread: Option<String>,
    /// Workspace scope (for example a Slack workspace), when applicable.
    pub scope: Option<String>,
}

/// One normalised inbound event.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Legacy inbound message. `msg.chat_id` always equals
    /// `route.chat`.
    pub msg: InboundMessage,
    /// Conversation this event arrived in and replies must use.
    pub route: Route,
    /// Stable across retries and unique within account and chat.
    pub event_id: String,
    /// Files referenced by the message, not yet downloaded.
    pub files: Vec<RemoteFile>,
    /// Whether platform addressing (mention, reply or group policy)
    /// selected this event for the bot. Authorization is core-checked
    /// separately.
    pub addressed: bool,
    /// Callback query id and opaque action, when the event is a
    /// callback instead of a plain message.
    pub callback: Option<(String, String)>,
    /// Whether the sender is a bot.
    pub bot: bool,
}

/// Platform size limits reported by an adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Maximum text length, in platform units.
    pub text: usize,
    /// Maximum caption length.
    pub caption: usize,
    /// Whether limits count UTF-16 code units.
    pub utf16: bool,
    /// Maximum number of message parts, when the platform caps them.
    pub max_parts: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            text: DEFAULT_TEXT_LIMIT,
            caption: DEFAULT_CAPTION_LIMIT,
            utf16: false,
            max_parts: None,
        }
    }
}

/// Where the live connection of an adapter is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveState {
    /// Connecting for the first time.
    Starting,
    /// Connected and receiving.
    Running,
    /// The connection was lost and is being made again.
    Reconnecting,
    /// Given up; nothing is tried again without the operator.
    Failed,
    /// Shut down on purpose.
    Closed,
}

/// One control offered beside a prompt, such as a button or a reaction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Choice {
    /// What the control shows.
    pub label: String,
    /// What comes back as the action of [`Event::callback`] when somebody
    /// uses it, unchanged. It is no authorization: whoever handles the
    /// callback checks the actor and the prompt it came from.
    pub action: String,
}

/// First field of an approval action.
const APPROVAL_ACTION_PREFIX: &str = "ea";
/// Longest request id an approval action may carry, in bytes. With the
/// longest prefix (`ea:session:`) it stays within 64 bytes, the smallest
/// limit any platform puts on a control's data.
const APPROVAL_ID_MAX_BYTES: usize = 53;
/// The answers to an approval prompt in display order: the label, then the
/// word the action carries.
const APPROVAL_ANSWERS: [(&str, &str); 4] = [
    ("✅ Once", "once"),
    ("✅ Session", "session"),
    ("✅ Always", "always"),
    ("❌ Deny", "deny"),
];

/// The controls of an approval prompt for request `id`, each with the action
/// `ea:<once|session|always|deny>:<id>`. `None` when the id is not made of
/// ASCII letters, digits, `-` and `_`, or is too long: it could then add a
/// field to the action or be cut off.
pub fn approval_choices(id: &str) -> Option<Vec<Choice>> {
    let plain = !id.is_empty()
        && id.len() <= APPROVAL_ID_MAX_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    plain.then(|| {
        APPROVAL_ANSWERS
            .iter()
            .map(|(label, answer)| Choice {
                label: (*label).to_owned(),
                action: format!("{APPROVAL_ACTION_PREFIX}:{answer}:{id}"),
            })
            .collect()
    })
}

/// Downloaded remote file bytes.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Download {
    /// File contents. Callers enforce their own size budget via the
    /// `max` argument of the download verb before retaining these.
    pub bytes: Vec<u8>,
    /// MIME type of the downloaded content.
    pub mime: String,
}

impl Event {
    /// Adapt a legacy [`InboundMessage`] into an [`Event`].
    ///
    /// The route is a group with no thread or scope, the event is
    /// addressed and not from a bot, and there are no files and no
    /// callback. The event id prefers the provider message id; when
    /// the adapter has no reliable id it falls back to a SHA-256
    /// fingerprint of the serialised message. That fingerprint is
    /// best effort only: adapters with reliable ids (for example
    /// Telegram update ids) must build their own events carrying
    /// them.
    pub fn legacy(msg: InboundMessage) -> Self {
        let event_id = match &msg.message_id {
            Some(id) if !id.is_empty() => id.clone(),
            _ => fallback_event_id(&msg),
        };
        Self {
            route: Route {
                chat: msg.chat_id.clone(),
                kind: Kind::Group,
                thread: None,
                scope: None,
            },
            msg,
            event_id,
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }
}

/// Escape one opaque key component: percent first, then colon, so a
/// literal `%` cannot be confused with an escaped colon and ids such
/// as Matrix room ids keep their meaning without adding separators.
fn escape_component(value: &str) -> String {
    value.replace('%', "%25").replace(':', "%3A")
}

/// Lowercase wire name of a conversation [`Kind`].
fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Dm => "dm",
        Kind::Group => "group",
        Kind::Channel => "channel",
        Kind::Thread => "thread",
    }
}

/// `agent:<namespace>` prefix for `profile`: empty and `default` map
/// to `agent:main`, a literal `main` profile to `agent:main~`, and any
/// other profile to `agent:<profile>`.
fn session_key_namespace(profile: &str) -> String {
    if profile.is_empty() || profile == "default" {
        "agent:main".to_owned()
    } else if profile == "main" {
        "agent:main~".to_owned()
    } else {
        format!("agent:{}", escape_component(profile))
    }
}

/// Deterministic chat key for `event` under `profile`.
///
/// Layout: namespace, platform, lowercase kind, Slack scope (only for
/// the `slack` platform), chat, then participant and thread. DMs omit
/// the participant unless the chat is empty, in which case the sender
/// stands before the thread. Non-DM conversations append the sender
/// only when `group_per_user` and (there is no thread or
/// `thread_per_user` is set), after the thread. Every opaque
/// component has `%` and `:` escaped.
///
/// The string alone can collide (user `7` in group `-8` versus topic
/// `7` in the same group); durable storage therefore keeps kind,
/// thread and scope as separate JSON values alongside this key.
pub fn chat_key(
    profile: &str,
    event: &Event,
    group_per_user: bool,
    thread_per_user: bool,
) -> String {
    let platform = event.msg.platform.as_str();
    let chat = event.route.chat.as_str();
    let thread = event
        .route
        .thread
        .as_deref()
        .filter(|thread| !thread.is_empty());
    let sender = (!event.msg.user_id.is_empty()).then_some(event.msg.user_id.as_str());

    let mut parts = vec![
        session_key_namespace(profile),
        escape_component(platform),
        kind_name(event.route.kind).to_owned(),
    ];
    if platform == "slack"
        && let Some(scope) = event
            .route
            .scope
            .as_deref()
            .filter(|scope| !scope.is_empty())
    {
        parts.push(escape_component(scope));
    }
    if !chat.is_empty() {
        parts.push(escape_component(chat));
    }
    if event.route.kind == Kind::Dm {
        if chat.is_empty()
            && let Some(sender) = sender
        {
            parts.push(escape_component(sender));
        }
        if let Some(thread) = thread {
            parts.push(escape_component(thread));
        }
    } else {
        if let Some(thread) = thread {
            parts.push(escape_component(thread));
        }
        let isolate = group_per_user && !(thread.is_some() && !thread_per_user);
        if isolate && let Some(sender) = sender {
            parts.push(escape_component(sender));
        }
    }
    parts.join(":")
}

/// Length of one scalar in the unit a platform limit counts.
fn scalar_units(ch: char, utf16: bool) -> usize {
    if utf16 { ch.len_utf16() } else { 1 }
}

/// Split plain `text` into pieces of at most `limit` units, rejoining
/// losslessly (`parts.concat() == text`).
///
/// Units are Unicode scalars, or UTF-16 code units when `utf16` is set
/// (see [`Limits::utf16`]). A piece breaks after the last newline that
/// fits the budget, else after the last space, else at the last scalar
/// boundary that fits; the delimiter stays at the end of the piece it
/// closes, so nothing is dropped or invented. A scalar, and therefore a
/// UTF-16 surrogate pair, is never divided.
///
/// No piece is empty. Empty input and a `limit` below two units yield
/// no parts: two is the smallest budget that holds every scalar in both
/// counting modes. The caller treats a nonempty input that produced no
/// parts as an error, and enforces any [`Limits::max_parts`] cap itself
/// (Telegram sends the whole text as a `response.md` upload instead).
/// This splits plain text only; it does not understand markup.
pub fn chunks(text: &str, limit: usize, utf16: bool) -> Vec<String> {
    if limit < 2 {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        // `fit` is the byte length of the longest prefix within budget.
        let mut used = 0usize;
        let mut fit = rest.len();
        for (index, ch) in rest.char_indices() {
            used += scalar_units(ch, utf16);
            if used > limit {
                fit = index;
                break;
            }
        }
        if fit == rest.len() {
            parts.push(rest.to_owned());
            break;
        }
        // `limit >= 2` guarantees at least one scalar fits, so `fit > 0`.
        let window = &rest[..fit];
        let cut = window
            .rfind('\n')
            .or_else(|| window.rfind(' '))
            .map_or(fit, |at| at + 1);
        let (piece, tail) = rest.split_at(cut);
        parts.push(piece.to_owned());
        rest = tail;
    }
    parts
}

/// SHA-256 fingerprint of the serialised legacy message, used only
/// when the provider supplied no usable message id.
fn fallback_event_id(msg: &InboundMessage) -> String {
    let bytes = serde_json::to_vec(msg).unwrap_or_else(|_| {
        format!(
            "{}\0{}\0{}\0{}\0{:?}\0{}",
            msg.platform,
            msg.chat_id,
            msg.user_id,
            msg.text,
            msg.message_id,
            msg.timestamp.to_bits()
        )
        .into_bytes()
    });
    let digest = Sha256::digest(&bytes);
    hex_encode(&digest)
}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event")
            .field("route.kind", &self.route.kind)
            .field("file_count", &self.files.len())
            .field("addressed", &self.addressed)
            .field("bot", &self.bot)
            .field("has_callback", &self.callback.is_some())
            .field("has_thread", &self.route.thread.is_some())
            .field("has_scope", &self.route.scope.is_some())
            .finish()
    }
}

impl fmt::Debug for Download {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Download")
            .field("mime", &self.mime)
            .field("byte_len", &self.bytes.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(
        platform: &str,
        chat: &str,
        user: &str,
        kind: Kind,
        thread: Option<&str>,
        scope: Option<&str>,
    ) -> Event {
        Event {
            msg: InboundMessage {
                platform: platform.to_owned(),
                chat_id: chat.to_owned(),
                user_id: user.to_owned(),
                text: "hi".to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: 1.0,
            },
            route: Route {
                chat: chat.to_owned(),
                kind,
                thread: thread.map(ToOwned::to_owned),
                scope: scope.map(ToOwned::to_owned),
            },
            event_id: "e1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    /// Length of `s` in the unit `chunks` counts.
    fn units(s: &str, utf16: bool) -> usize {
        if utf16 {
            s.encode_utf16().count()
        } else {
            s.chars().count()
        }
    }

    /// Assert the contract every split must keep: lossless rejoin, no
    /// empty piece, every piece within budget.
    fn assert_split(input: &str, limit: usize, utf16: bool) -> Vec<String> {
        let parts = chunks(input, limit, utf16);
        assert_eq!(parts.concat(), input, "rejoin differs (limit {limit})");
        for part in &parts {
            assert!(!part.is_empty(), "empty piece (limit {limit})");
            assert!(
                units(part, utf16) <= limit,
                "piece of {} units exceeds {limit}",
                units(part, utf16)
            );
        }
        parts
    }

    #[test]
    fn chunks_emoji() {
        // Newlines: the split prefers the last newline inside the budget.
        let lines = format!("{}\n{}\n{}", "a".repeat(30), "b".repeat(30), "c".repeat(30));
        let parts = assert_split(&lines, 64, true);
        assert_eq!(parts.len(), 2);
        assert!(parts[0].ends_with('\n'));

        // 4095 ASCII plus one emoji: 4097 UTF-16 units, so the pair
        // must move whole into the second piece.
        let edge = format!("{}😀", "a".repeat(4095));
        let parts = assert_split(&edge, 4096, true);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], "a".repeat(4095));
        assert_eq!(parts[1], "😀");
        // Counting scalars instead, the same text fits in one piece.
        assert_eq!(assert_split(&edge, 4096, false).len(), 1);

        // 8193 ASCII has no delimiter: hard splits at the budget.
        let long = "a".repeat(8193);
        let parts = assert_split(&long, 4096, true);
        assert_eq!(
            parts.iter().map(|p| p.len()).collect::<Vec<_>>(),
            [4096, 4096, 1]
        );
    }

    #[test]
    fn chunks_prefers_newline_then_space() {
        let text = "aaaa bbbb\ncccc dddd";
        // Window "aaaa bbbb\nc" holds a newline: break after it.
        assert_eq!(chunks(text, 11, false), ["aaaa bbbb\n", "cccc dddd"]);
        // No newline in the window: break after the last space.
        assert_eq!(chunks("aaaa bbbb cccc", 12, false), ["aaaa bbbb ", "cccc"]);
        // Neither: hard split at the budget.
        assert_eq!(chunks("abcdefgh", 3, false), ["abc", "def", "gh"]);
        // Delimiters are preserved, including runs of them.
        assert_split("a\n\n\n b  c\n", 3, false);
    }

    #[test]
    fn chunks_never_split_scalar_or_surrogate_pair() {
        let emoji = "😀".repeat(10);
        // Budget 3 UTF-16 units holds one emoji (2 units), never 1.5.
        let parts = assert_split(&emoji, 3, true);
        assert_eq!(parts.len(), 10);
        // Budget 2 is the smallest accepted: exactly one emoji each.
        assert_eq!(assert_split(&emoji, 2, true).len(), 10);
        // Scalar counting packs three per piece.
        assert_eq!(assert_split(&emoji, 3, false).len(), 4);
        // Mixed widths across many budgets stay lossless and in budget.
        let mixed = "añ漢😀 x\n😀😀é漢 \u{10FFFF}z".repeat(7);
        for limit in 2..40 {
            for utf16 in [false, true] {
                assert_split(&mixed, limit, utf16);
            }
        }
    }

    #[test]
    fn chunks_degenerate_inputs_yield_no_parts() {
        assert!(chunks("", 4096, true).is_empty());
        assert!(chunks("hello", 0, false).is_empty());
        assert!(chunks("hello", 1, false).is_empty());
        assert!(chunks("😀", 1, true).is_empty());
        assert_eq!(chunks("hello", 2, false), ["he", "ll", "o"]);
        // Text that fits is one untouched piece.
        assert_eq!(chunks("hi there", 4096, true), ["hi there"]);
    }

    #[test]
    fn chat_key_matrix() {
        // Plan examples with the default profile.
        let dm = event("telegram", "42", "42", Kind::Dm, None, None);
        assert_eq!(chat_key("", &dm, true, false), "agent:main:telegram:dm:42");
        assert_eq!(
            chat_key("default", &dm, true, false),
            "agent:main:telegram:dm:42"
        );
        // DM participant is omitted when the chat id is present.
        let dm_other = event("telegram", "42", "7", Kind::Dm, None, None);
        assert_eq!(
            chat_key("", &dm_other, true, false),
            "agent:main:telegram:dm:42"
        );
        // DM with an empty chat falls back to the sender, before any thread.
        let dm_bare = event("telegram", "", "42", Kind::Dm, None, None);
        assert_eq!(
            chat_key("", &dm_bare, true, false),
            "agent:main:telegram:dm:42"
        );
        let dm_bare_thread = event("telegram", "", "42", Kind::Dm, Some("7"), None);
        assert_eq!(
            chat_key("", &dm_bare_thread, true, false),
            "agent:main:telegram:dm:42:7"
        );

        // Group without a thread appends the sender per-user.
        let group = event("telegram", "-8", "42", Kind::Group, None, None);
        assert_eq!(
            chat_key("default", &group, true, false),
            "agent:main:telegram:group:-8:42"
        );
        // A different participant gets a different key.
        let group_other = event("telegram", "-8", "99", Kind::Group, None, None);
        assert_eq!(
            chat_key("default", &group_other, true, false),
            "agent:main:telegram:group:-8:99"
        );
        // Shared group key omits the sender entirely.
        assert_eq!(
            chat_key("default", &group, false, false),
            "agent:main:telegram:group:-8"
        );

        // Topic 7: the thread occupies the slot after the chat and the
        // sender is omitted unless thread_per_user is set.
        let topic = event("telegram", "-8", "42", Kind::Group, Some("7"), None);
        assert_eq!(
            chat_key("default", &topic, true, false),
            "agent:main:telegram:group:-8:7"
        );
        assert_eq!(
            chat_key("default", &topic, true, true),
            "agent:main:telegram:group:-8:7:42"
        );
        // User 7 without a thread textually collides with topic 7 above;
        // the JSON route key keeps kind/thread/scope separate.
        let user7 = event("telegram", "-8", "7", Kind::Group, None, None);
        assert_eq!(
            chat_key("default", &user7, true, false),
            "agent:main:telegram:group:-8:7"
        );

        // Profile namespaces.
        assert_eq!(
            chat_key("main", &dm, true, false),
            "agent:main~:telegram:dm:42"
        );
        assert_eq!(
            chat_key("work", &dm, true, false),
            "agent:work:telegram:dm:42"
        );

        // Slack scope precedes the chat; other platforms omit scope.
        let slack = event("slack", "C1", "U1", Kind::Group, None, Some("T123"));
        assert_eq!(
            chat_key("", &slack, true, false),
            "agent:main:slack:group:T123:C1:U1"
        );
        let telegram_scoped = event("telegram", "42", "42", Kind::Dm, None, Some("T123"));
        assert_eq!(
            chat_key("", &telegram_scoped, true, false),
            "agent:main:telegram:dm:42"
        );

        // Channel keys follow the non-DM participant rule.
        let channel = event("telegram", "-100", "42", Kind::Channel, None, None);
        assert_eq!(
            chat_key("", &channel, true, false),
            "agent:main:telegram:channel:-100:42"
        );

        // Matrix opaque ids keep their colons escaped, percent first.
        let matrix_dm = event(
            "matrix",
            "!room:matrix.org",
            "@alice:matrix.org",
            Kind::Dm,
            None,
            None,
        );
        assert_eq!(
            chat_key("", &matrix_dm, true, false),
            "agent:main:matrix:dm:!room%3Amatrix.org"
        );
        let matrix_group = event(
            "matrix",
            "!room:matrix.org",
            "@alice:matrix.org",
            Kind::Group,
            None,
            None,
        );
        assert_eq!(
            chat_key("", &matrix_group, true, false),
            "agent:main:matrix:group:!room%3Amatrix.org:@alice%3Amatrix.org"
        );
        let percent = event("matrix", "a%b:c", "u%1", Kind::Dm, None, None);
        assert_eq!(
            chat_key("", &percent, true, false),
            "agent:main:matrix:dm:a%25b%3Ac"
        );
    }
}
