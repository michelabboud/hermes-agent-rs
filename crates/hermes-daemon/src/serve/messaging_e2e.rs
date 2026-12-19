//! Messaging end to end and offline: a Telegram update goes in, the daemon
//! as it is in production admits it, runs one stored turn and delivers the
//! answer once.
//!
//! Only the two providers are local ([`messaging_fixture`](super::messaging_fixture)).
//! What a chat shows is the proof of a delivery, and the ledger has to agree
//! with it: a final counts when the text the user sees is the answer, not
//! when something was sent.

use hermes_contracts::SessionId;
use hermes_cron::CronStore;
use hermes_gateway::messaging::chat_key;
use hermes_gateway::{Event, InboundMessage, Kind, Route};
use hermes_store::ReadOnlyStore;
use serde_json::{Value, json};

use super::messaging_fixture::{
    ACTOR, ANSWER, Call, Chats, Intake, Message, PATIENCE, PLATFORM, REPORT, REPORT_PROMPT, Rig,
    dm, in_topic,
};
use super::*;
use crate::cron_ticker::seed_overdue_chat_job;

/// Nobody the bot knows.
const STRANGER: i64 = 666;
/// A forum and two of its topics.
const FORUM: i64 = -8;
const TOPIC: i64 = 7;
const OTHER_TOPIC: i64 = 9;

/// Previews at once, so that the test sees the first piece of an answer.
const STREAMING: &str =
    "streaming:\n  enabled: true\n  edit_interval: 0.05\n  buffer_threshold: 1\n";

/// The sessions of the chat with [`ACTOR`], the latest first.
fn sessions(rig: &Rig, kind: Kind, chat: i64, topic: Option<i64>) -> Vec<String> {
    let mut event = Event::legacy(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: chat.to_string(),
        user_id: ACTOR.to_string(),
        text: String::new(),
        message_id: None,
        timestamp: 0.0,
    });
    event.route = Route {
        chat: chat.to_string(),
        kind,
        thread: topic.map(|topic| topic.to_string()),
        scope: None,
    };
    let key = chat_key(hermes_home::DEFAULT_PROFILE, &event, true, false);
    let (kind, thread, scope) = (event.route.kind, event.route.thread, event.route.scope);
    let k = json!([PLATFORM, rig.bot.account, key, kind, thread, scope]).to_string();
    Mailbox::open(&rig.home).unwrap().owned(&k).unwrap()
}

/// Role and text of every stored message of a session, without the prompt.
fn transcript(rig: &Rig, session: &str) -> Vec<(String, String)> {
    let store = ReadOnlyStore::open_read_only(&rig.home.join("state.db")).unwrap();
    let rows = store.load_messages(&SessionId::new(session.to_owned()));
    rows.unwrap()
        .into_iter()
        .filter(|row| row.role != "system")
        .map(|row| (row.role, row.content.unwrap_or_default()))
        .collect()
}

/// Turns of a chat in which every question got the answer.
fn answered<'a>(questions: &[&'a str], answer: &'a str) -> Vec<(&'a str, &'a str)> {
    let turn = |question: &&'a str| [("user", *question), ("assistant", answer)];
    questions.iter().flat_map(turn).collect()
}

fn pairs(rows: &[(String, String)]) -> Vec<(&str, &str)> {
    rows.iter()
        .map(|(role, text)| (role.as_str(), text.as_str()))
        .collect()
}

/// What the ledger says about the final that answers `update`.
fn final_receipt(rig: &Rig, chat: i64, update: i64) -> Option<(String, Option<String>)> {
    let (chat, update) = (chat.to_string(), update.to_string());
    let turn = json!([PLATFORM, rig.bot.account, chat, update, "turn"]);
    let mailbox = Mailbox::open(&rig.home).unwrap();
    mailbox.send_state(&format!("{turn}:final:0")).unwrap()
}

#[tokio::test]
async fn messaging_e2e_polling() {
    let answer = ANSWER.concat();
    let rig = Rig::new(Intake::Polling, STREAMING).await;
    let daemon = rig.boot().await;

    // A stranger, then the actor, whose update comes twice.
    let asked_at = Instant::now();
    rig.model.pause();
    rig.bot.deliver([
        dm(100, STRANGER, "let me in"),
        dm(101, ACTOR, "first question"),
        dm(101, ACTOR, "first question"),
    ]);
    let preview = format!("{} ▉", ANSWER[0].trim_end());
    let shown = |text: &str, times: usize| {
        let texts = vec![text.to_owned(); times];
        move |chats: &Chats| chats.texts(ACTOR, None) == texts
    };
    rig.bot.until("a preview", shown(&preview, 1)).await;
    rig.model.resume();
    rig.bot.until("the answer", shown(&answer, 1)).await;
    let typing = rig.bot.look(|chats| {
        let typing = chats.count("sendChatAction");
        let finals = |call: &&Call| call.body["text"] == answer.as_str();
        let finals = chats.calls.iter().filter(finals).count();
        assert_eq!(finals, 1, "finalized once: {:?}", chats.calls);
        typing
    });
    // One signal for a turn, repeated only while the turn goes on.
    let repeats =
        asked_at.elapsed().as_secs() / crate::messaging::stream::TYPING_INTERVAL.as_secs();
    let allowed = 1..=1 + usize::try_from(repeats).unwrap();
    assert!(allowed.contains(&typing), "{typing} not in {allowed:?}");
    let confirmed = |chats: &Chats| chats.pending.is_empty();
    rig.bot
        .until("the updates to be confirmed", confirmed)
        .await;
    let asked = rig.model.asked();
    assert_eq!(asked.len(), 1, "{asked:?}");
    assert!(asked[0].streamed);
    assert_eq!(asked[0].turns(), [("user", "first question")]);
    assert_eq!(daemon.stop(&rig.home).await, 2);

    // The next process is told of the same update again, and goes on with
    // the conversation.
    let daemon = rig.boot().await;
    rig.bot.deliver([
        dm(101, ACTOR, "first question"),
        dm(102, ACTOR, "second question"),
    ]);
    rig.bot.until("the second answer", shown(&answer, 2)).await;
    let asked = rig.model.asked();
    assert_eq!(asked.len(), 2, "the repeated update ran no turn: {asked:?}");
    let mut continued = answered(&["first question"], &answer);
    continued.push(("user", "second question"));
    assert_eq!(asked[1].turns(), continued);

    // A new session, once it is confirmed.
    let says = |start: &'static str| {
        move |chats: &Chats| {
            let texts = chats.texts(ACTOR, None);
            texts.last().is_some_and(|text| text.starts_with(start))
        }
    };
    rig.idle(&daemon).await;
    rig.bot.deliver([dm(103, ACTOR, "/new")]);
    rig.bot
        .until("the question", says("⚠️ **Confirm /new**"))
        .await;
    assert_eq!(sessions(&rig, Kind::Dm, ACTOR, None).len(), 1);
    rig.idle(&daemon).await;
    rig.bot.deliver([dm(104, ACTOR, "/approve")]);
    rig.bot
        .until("the reset", says("✨ New session started"))
        .await;
    rig.idle(&daemon).await;
    rig.bot.deliver([dm(105, ACTOR, "third question")]);
    let third = |chats: &Chats| chats.texts(ACTOR, None).last() == Some(&answer.as_str());
    rig.bot.until("the third answer", third).await;
    let asked = rig.model.asked();
    assert_eq!(asked.len(), 3, "commands ask no model: {asked:?}");
    assert_eq!(asked[2].turns(), [("user", "third question")]);
    // The repeated update among them: the mailbox refused it, not the memory
    // of an adapter that has only just started.
    assert_eq!(daemon.stop(&rig.home).await, 5);

    // What the model was asked is what is stored, in the two sessions.
    let sessions = sessions(&rig, Kind::Dm, ACTOR, None);
    let [latest, first] = sessions.as_slice() else {
        panic!("two sessions: {sessions:?}");
    };
    let old = transcript(&rig, first);
    let both = answered(&["first question", "second question"], &answer);
    assert_eq!(pairs(&old), both);
    let new = transcript(&rig, latest);
    assert_eq!(pairs(&new), answered(&["third question"], &answer));
    rig.bot.look(|chats| {
        assert!(chats.texts(STRANGER, None).is_empty());
        assert!(chats.messages.iter().all(|message| message.chat == ACTOR));
        let used = [
            "deleteWebhook",
            "editMessageText",
            "getMe",
            "getUpdates",
            "sendChatAction",
            "sendMessage",
        ];
        assert_eq!(chats.methods(), used.into());
    });
    rig.assert_faultless();
}

#[tokio::test]
async fn messaging_e2e_webhook() {
    let answer = ANSWER.concat();
    let rig = Rig::new(Intake::Webhook, "").await;
    let job = seed_overdue_chat_job(
        &rig.home,
        PLATFORM,
        &format!("{FORUM}:{TOPIC}"),
        REPORT_PROMPT,
    );
    let daemon = rig.boot().await;

    let question = in_topic(200, FORUM, TOPIC, "question in seven");
    let other = in_topic(201, FORUM, OTHER_TOPIC, "question in nine");
    let forged = rig.hook_with(&daemon, &question, "another-secret").await;
    assert_eq!(forged.unwrap(), 403);
    for update in [&question, &other, &question] {
        assert_eq!(rig.hook(&daemon, update).await.unwrap(), 200);
    }
    // Both topics get their own answer, and the due job reports to one.
    let report = REPORT.concat();
    rig.bot
        .until("two answers and the report", |chats| {
            let mut seven = chats.texts(FORUM, Some(TOPIC));
            seven.sort_unstable();
            let nine = chats.texts(FORUM, Some(OTHER_TOPIC));
            seven == [answer.as_str(), &report] && nine == [answer.as_str()]
        })
        .await;

    let gateway = rig.status(daemon.gateway).await;
    let dashboard = rig.status(daemon.dashboard).await;
    for status in [&gateway, &dashboard] {
        assert_eq!(status["status"], "ok", "{status}");
        assert_eq!(status["gateway_state"], "running");
        assert_eq!(status["platforms"], json!({PLATFORM: "running"}));
        assert_eq!(status["handler_failures"], 0);
    }
    let shown = &dashboard["gateway_platforms"][PLATFORM]["state"];
    assert_eq!(shown, "running");
    let lanes = daemon.state.deliveries(&rig.home).unwrap();
    assert!(lanes.has_adapter(PLATFORM), "{lanes:?}");
    let before = rig.model.asked().len();
    assert_eq!(before, 3, "two questions and the job");

    // A final is under way when the daemon is told to stop.
    rig.bot.hold(&answer);
    let last = in_topic(202, FORUM, TOPIC, "last words");
    assert_eq!(rig.hook(&daemon, &last).await.unwrap(), 200);
    rig.bot.until("the last final", |chats| chats.holding).await;
    daemon.stop.send_replace(true);
    let late = in_topic(203, FORUM, TOPIC, "too late");
    match rig.hook(&daemon, &late).await {
        Ok(status) => assert_eq!(status, 503, "Telegram keeps it"),
        Err(closed) => assert!(closed.is_request(), "{closed:?}"),
    }
    let draining = async {
        while daemon.state.gateway_state() != crate::state::STATE_DRAINING {
            tokio::task::yield_now().await;
        }
    };
    let draining = tokio::time::timeout(PATIENCE, draining).await;
    draining.expect("it drains while the final is held");
    assert!(!daemon.served(), "it waits for the final");
    assert_ne!(daemon.state.platforms()[PLATFORM], "closed");
    let answers = |chats: &Chats| {
        let seven = chats.texts(FORUM, Some(TOPIC));
        seven.iter().filter(|text| **text == answer).count()
    };
    assert_eq!(rig.bot.look(answers), 1, "the last one has not arrived");
    rig.bot.release();
    let taken_in = daemon.ended(&rig.home).await;
    // The replay came as far as the mailbox, the late one did not come in.
    assert_eq!(taken_in, 4);

    // One final for each update, and the ledger has the receipt of each.
    assert_eq!(rig.bot.look(answers), 2);
    let messages = rig.bot.look(|chats| chats.messages.clone());
    let find = |topic: i64, text: &str| -> Vec<&Message> {
        let wanted = |one: &&Message| one.topic == Some(topic) && one.text == text;
        messages.iter().filter(wanted).collect()
    };
    assert_eq!(messages.len(), 4, "{messages:?}");
    let (seven, nine) = (find(TOPIC, &answer), find(OTHER_TOPIC, &answer));
    for (update, message) in [(200, seven[0]), (201, nine[0]), (202, seven[1])] {
        let receipt = Some(("delivered".to_owned(), Some(message.id.to_string())));
        assert_eq!(final_receipt(&rig, FORUM, update), receipt);
    }
    assert_eq!(final_receipt(&rig, FORUM, 203), None);
    let waiting = Mailbox::open(&rig.home).unwrap().recover().unwrap();
    assert!(waiting.is_empty(), "nothing was admitted late: {waiting:?}");
    assert_eq!(rig.model.asked().len(), before + 1);

    // The job went out through the bot, and its receipt is the message.
    let attempts = CronStore::open(&rig.home.join("cron.db")).unwrap();
    let attempts = attempts.list_attempts(&job).unwrap();
    let [attempt] = attempts.as_slice() else {
        panic!("one attempt: {attempts:?}");
    };
    assert_eq!(attempt.status, "delivered", "{attempt:?}");
    let reported = json!([find(TOPIC, &report)[0].id.to_string()]).to_string();
    assert_eq!(attempt.receipt_id, Some(reported), "one receipt a part");

    // Two topics are two conversations.
    let of = |topic| sessions(&rig, Kind::Group, FORUM, Some(topic));
    let (seven, nine) = (of(TOPIC), of(OTHER_TOPIC));
    assert_eq!((seven.len(), nine.len()), (1, 1));
    assert_ne!(seven, nine);
    let (seven, nine) = (transcript(&rig, &seven[0]), transcript(&rig, &nine[0]));
    let asked = ["question in seven", "last words"];
    assert_eq!(pairs(&seven), answered(&asked, &answer));
    assert_eq!(pairs(&nine), answered(&["question in nine"], &answer));

    rig.bot.look(|chats| {
        let used = ["getMe", "sendChatAction", "sendMessage", "setWebhook"];
        assert_eq!(chats.methods(), used.into(), "and no getUpdates");
        let typed: Vec<&Value> = chats
            .calls
            .iter()
            .filter(|call| call.method == "sendChatAction")
            .map(|call| &call.body["message_thread_id"])
            .collect();
        for topic in [TOPIC, OTHER_TOPIC] {
            assert!(typed.contains(&&json!(topic)), "{typed:?}");
        }
    });
    rig.assert_faultless();
}
