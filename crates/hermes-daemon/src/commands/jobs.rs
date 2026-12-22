//! The commands for work that goes on after the answer: `/goal`, `/loop`,
//! `/refine` and `/review`, which work on the conversation's goal, and
//! `/bg` and `/btw`, which start a child beside the conversation. `/agents`
//! is answered here too while the chat has children: what
//! [`info`] lists, and then those.
//!
//! **State.** A goal and a loop are rows of the session in the profile's
//! `state.db`. The goals watcher drives them; nothing here runs or times
//! anything. Looking uses a read-only connection, so it also works while a
//! turn holds the store. A change opens the store through the watcher's own
//! [`open_goal_store`], which no turn can share, and then looks at the chat
//! again. A change that lost a race, or that could not get the store,
//! changed nothing and is answered with that, never with a success.
//!
//! **Words.** The control words of `/goal` and `/loop` are never read as the
//! text of a goal or a loop. `/goal -- <text>` sets a goal that starts with
//! one. Adding, removing and listing criteria is a permission of its own,
//! `goal-add`, and a gate, which runs a shell command, needs an operator.
//!
//! **Children.** [`start`] gives a child a session of its own and makes it
//! the chat's before anything else happens, so `/stop` reaches it from the
//! first moment. The parent's route is never touched. `/btw` copies the
//! conversation up to its last finished answer: what a running turn has
//! stored so far is not copied, and while the transcript may be about to be
//! rewritten the copy waits.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use hermes_agent::policy::{estop_is_engaged, estop_paused_notice};
use hermes_agent::turn_factory::resolve_chat_model;
use hermes_contracts::SessionId;
use hermes_gateway::Kind;
use hermes_goals::{
    GoalContract, GoalState, GoalStatus, GoalStore, GoalsError, LoopCadence, LoopDefinition,
    LoopMode, LoopSettings, LoopState, LoopStatus, LoopStore, NeverWaitingProbe, StateMetaStore,
    build_gate, format_interval, freeze_digest, goal_key, loop_key, next_continuation_prompt,
    parse_contract, pid_alive_probe, render_gates,
};
use hermes_store::messaging::Mailbox;
use hermes_store::state_meta::StateMetaHolder;
use hermes_store::{ReadOnlyStore, StoreError, StoreHolder, StoreResult};
use serde_json::{Map, Value};

use super::{Command, Context, Effect, info, preferences};
use crate::goals_watcher::{make_goal_judge, open_goal_store};
use crate::messaging::busy::{Adopted, CHILD_CAPACITY, Child, NewChild, Queued};
use crate::state::InflightSessionGuard;

const LOG: &str = "hermes-daemon commands";

/// The profile's transcript store.
const STATE_DB_FILE: &str = "state.db";
/// How often a fork looks whether the transcript has settled.
const SETTLE_INTERVAL: Duration = Duration::from_millis(100);
/// How much of a child's request its replies repeat, in characters.
const PREVIEW_CHARS: usize = 60;
/// Most of an objective the contract draft is shown, in characters.
const DRAFT_MAX_CHARS: usize = 4_000;
/// A goal this long is not repeated to the agent when the last message
/// already said it, in characters.
const KICK_MIN_CHARS: usize = 400;
/// Reason recorded on what the user paused.
const USER_PAUSED: &str = "user-paused";

const MOVED: &str = "This chat moved to another session in the meantime. Nothing was changed. Send the command \
     again if you still want it.";
/// The store was written by someone else between reading and writing.
const CHANGED: &str = "This was changed by something else at the same moment. Nothing was done. Look at its \
     status, then send the command again if you still want it.";
/// The store stayed with a turn for longer than a command may wait.
const STORE_BUSY: &str = "⏳ The session store is in use by a running turn. Nothing was changed. Try again when it \
     has finished, or `/stop` it first.";

const NO_GOAL: &str = "No active goal. Set one with /goal <text>.";
const BUSY_GOAL: &str = "Agent is running — use /goal status / pause / clear / wait mid-run, or /stop before \
     setting a new goal.";
const DRAFT_USAGE: &str = "Usage: /goal draft <objective in plain language>";
const ADD_USAGE: &str =
    "Usage: /goal add <criterion> (use /goal -- <text> for a goal that starts with 'add')";
const REMOVE_USAGE: &str = "Usage: /goal remove <N|all> (N is the 1-based subgoal number from /goal subgoals; use \
     /goal -- <text> for a goal that starts with 'remove')";
const WAIT_USAGE: &str = "Usage: /goal wait <pid> [reason]";
const GATE_USAGE: &str =
    "Usage: /goal gate [list | add [--freeze <path>] <command> | remove <N> | clear]";
const GATE_DENIED: &str = "⛔ /goal gate add requires an explicitly configured gateway admin (allow_admin_from for \
     DMs, group_allow_admin_from for groups).";
const NO_CONTRACT: &str =
    "(no completion contract — set one with /goal draft <objective> or inline field: value lines)";
const NO_SUBGOALS: &str = "(no subgoals — use /goal add <criterion> to add criteria)";

const NO_LOOP: &str = "No loop set. Start one with /loop [interval] <prompt>.";
const BUSY_LOOP: &str = "Agent is running — use /loop status / pause / stop mid-run, or /stop before setting a \
     new loop.";
const LOOP_HELP: &str =
    "Usage: /loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]
  /loop 5m check the deploy status      — first run now, then every 5m
  /loop every 10m /recap                — loop a slash command
  /loop keep fixing tests until green   — self-paced (backs off while output is unchanged)
  /loop 2m poll CI --times 30           — stop after 30 runs (default cap: 100)
  /loop 10m check CI --later --forever  — first run in 10m, no run limit
  /loop 5m watch the queue --until queue is empty
  /loop every 1.5h summarize the inbox  — 1.5h / 90min / 1d spellings work too
Controls: /loop status · /loop pause · /loop resume · /loop stop (or off)
The loop also stops itself when the agent replies with LOOP_COMPLETE.";

const BG_USAGE: &str = "Usage: /bg <prompt>\nExample: /bg Summarize the top HN stories today\n\nRuns the prompt in a \
     separate session. You can keep chatting — the result will appear here when done.";
const BTW_USAGE: &str = "Usage: /btw <question>\nExample: /btw which file was that error in?\n\nAnswers a quick side \
     question about this conversation without interrupting it. For an independent background task, \
     use /bg <prompt>.";
const NO_CONVERSATION: &str =
    "No conversation yet — send your question as a normal message instead.";
const CHILD_STOPPED: &str = "Stopped before it started. Nothing was run.";
/// What [`info`] says when it has nothing to list.
const NO_AGENTS: &str = "No active agents or running tasks.";

/// Run `cmd` if it belongs to this module; `None` otherwise.
///
/// `Err` means a store failed and the command did not take effect.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let effect = match cmd.name.as_str() {
        "goal" => goal(cx, cmd).await?,
        "loop" => repeat(cx, &cmd.args).await?,
        "refine" => revise(cx, &REFINE, &cmd.args).await?,
        "review" => revise(cx, &REVIEW, &cmd.args).await?,
        "bg" => background(&cmd.args),
        "btw" => side_question(cx, &cmd.args).await?,
        "agents" => return agents(cx, cmd).await,
        _ => return Ok(None),
    };
    Ok(Some(effect))
}

fn reply(text: impl Into<String>) -> Effect {
    Effect::Reply(text.into())
}

/// The first word of `text` and what follows it.
fn split_word(text: &str) -> (&str, &str) {
    let text = text.trim_start();
    let end = text.find(char::is_whitespace).unwrap_or(text.len());
    let (word, rest) = text.split_at(end);
    (word, rest.trim_start())
}

/// The ending of a counted English noun.
fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// Text from outside, fit to be put into a formatted reply: on one line,
/// without marks or invisible characters, at most `max` characters.
fn inline(raw: &str, max: usize) -> String {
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
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text,
    }
}

/// `section.key` of the configuration as a whole number, `default` when it
/// is missing or not a number.
fn config_int(config: &Value, section: &str, key: &str, default: i64) -> i64 {
    let value = config.get(section).and_then(|section| section.get(key));
    let number = match value {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|n| n as i64)),
        Some(Value::String(text)) => text.trim().parse().ok(),
        _ => None,
    };
    number.unwrap_or(default)
}

/// Whether a turn or a compression of this chat is under way.
async fn running(cx: &Context<'_>) -> bool {
    cx.busy || cx.live.view(cx.key).await.is_some()
}

// --------------------------------------------------------- the store

/// How a change ended.
enum Change<T> {
    /// It is stored.
    Done(T),
    /// Nothing was changed, and this is why.
    Refused(String),
}

impl<T> Change<T> {
    fn reply(self, done: impl FnOnce(T) -> String) -> Effect {
        match self {
            Self::Done(result) => reply(done(result)),
            Self::Refused(why) => reply(why),
        }
    }
}

/// Sort what a goal or loop store answered to `name`: a lost race or a
/// request the state does not allow is an answer, anything else an error.
fn settle<T>(name: &str, result: hermes_goals::Result<T>) -> Result<Change<T>, String> {
    match result {
        Ok(result) => Ok(Change::Done(result)),
        Err(GoalsError::Conflict { .. } | GoalsError::RetryExhausted { .. }) => {
            Ok(Change::Refused(CHANGED.to_owned()))
        }
        Err(
            err @ (GoalsError::InvalidInput(_)
            | GoalsError::IndexOutOfRange(_)
            | GoalsError::InvalidTransition { .. }),
        ) => Ok(Change::Refused(format!("{name}: {err}"))),
        Err(err) => Err(format!("{name}: {err}")),
    }
}

/// Open the profile's store for a change. The refusal is the answer when a
/// turn kept it for too long.
async fn open(cx: &Context<'_>) -> Result<Change<StateMetaHolder>, String> {
    let home = cx.profile.home.clone();
    opened(blocking(move || open_goal_store(&home)).await?)
}

fn opened<T>(store: StoreResult<T>) -> Result<Change<T>, String> {
    match store {
        Ok(store) => Ok(Change::Done(store)),
        Err(StoreError::WriterLockHeld { .. } | StoreError::WriteBusy { .. }) => {
            Ok(Change::Refused(STORE_BUSY.to_owned()))
        }
        Err(err) => Err(state_error(err)),
    }
}

/// Close `store`, which is file work.
async fn close<T: Send + 'static>(store: T) -> Result<(), String> {
    blocking(move || drop(store)).await
}

/// Run `work` for `name` on the current session's rows, while no turn of
/// the profile can write them.
///
/// Opening the store can wait for a turn, so the chat is looked at again
/// afterwards. With `idle`, a turn that runs by then refuses the change
/// with that text.
async fn change<T: Send + 'static>(
    cx: &Context<'_>,
    name: &'static str,
    idle: Option<&str>,
    work: impl FnOnce(StateMetaHolder, &str) -> hermes_goals::Result<T> + Send + 'static,
) -> Result<Change<T>, String> {
    if let Some(busy) = idle
        && running(cx).await
    {
        return Ok(Change::Refused(busy.to_owned()));
    }
    let _in_use = cx.state.track_inflight_session(&cx.profile.home, cx.sid);
    let store = match open(cx).await? {
        Change::Done(store) => store,
        Change::Refused(why) => return Ok(Change::Refused(why)),
    };
    let refusal = match idle {
        Some(busy) if cx.live.view(cx.key).await.is_some() => Ok(Some(busy)),
        _ => is_current(cx).await.map(|same| (!same).then_some(MOVED)),
    };
    match refusal {
        Ok(None) => {
            let sid = cx.sid.to_owned();
            blocking(move || settle(name, work(store, &sid))).await?
        }
        Ok(Some(why)) => {
            close(store).await?;
            Ok(Change::Refused(why.to_owned()))
        }
        Err(err) => {
            close(store).await?;
            Err(err)
        }
    }
}

/// Whether the chat is still in the session the sender saw.
async fn is_current(cx: &Context<'_>) -> Result<bool, String> {
    let now = mailbox(cx, |mailbox, k| mailbox.route(k, false)).await?;
    Ok(now.as_str() == cx.sid)
}

/// Read the profile's store off the reactor, without waiting for a turn.
/// `None` when there is no store yet.
async fn read<T: Send + 'static>(
    cx: &Context<'_>,
    query: impl FnOnce(&ReadOnlyStore, &str) -> StoreResult<T> + Send + 'static,
) -> Result<Option<T>, String> {
    let (path, sid) = (cx.profile.home.join(STATE_DB_FILE), cx.sid.to_owned());
    blocking(move || {
        let exists = path
            .try_exists()
            .map_err(|err| format!("session store: {err}"))?;
        if !exists {
            return Ok(None);
        }
        let store = ReadOnlyStore::open_read_only(&path).map_err(state_error)?;
        query(&store, &sid).map(Some).map_err(state_error)
    })
    .await?
}

/// The stored text of the state row `key`.
async fn row(cx: &Context<'_>, key: String) -> Result<Option<String>, String> {
    let row = read(cx, move |store, _| {
        store.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT (SELECT value FROM state_meta WHERE key = ?1)",
                [key],
                |row| row.get::<_, Option<String>>(0),
            )?)
        })
    });
    Ok(row.await?.flatten())
}

/// The session's goal, however it stands; a cleared one is none.
async fn current_goal(cx: &Context<'_>) -> Result<Option<GoalState>, String> {
    let key = goal_key(cx.sid).map_err(|err| err.to_string())?;
    let Some(raw) = row(cx, key.clone()).await? else {
        return Ok(None);
    };
    let goal = GoalState::from_json_with_key(&key, &raw).map_err(|err| err.to_string())?;
    Ok((goal.status != GoalStatus::Cleared).then_some(goal))
}

/// The session's loop, however it stands; a cleared one is none.
async fn current_loop(cx: &Context<'_>) -> Result<Option<LoopState>, String> {
    let key = loop_key(cx.sid).map_err(|err| err.to_string())?;
    let Some(raw) = row(cx, key.clone()).await? else {
        return Ok(None);
    };
    let state = LoopState::from_json_with_key(&key, &raw).map_err(|err| err.to_string())?;
    Ok((state.status != LoopStatus::Cleared).then_some(state))
}

/// Run one mailbox operation on this route off the reactor.
async fn mailbox<T: Send + 'static>(
    cx: &Context<'_>,
    operation: impl FnOnce(&Mailbox, &str) -> StoreResult<T> + Send + 'static,
) -> Result<T, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || operation(&mailbox, &k))
        .await?
        .map_err(|err| format!("messaging store: {err}"))
}

fn state_error(err: StoreError) -> String {
    format!("session store: {err}")
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

// ------------------------------------------------------------- /goal

async fn goal(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    let (word, rest) = split_word(&cmd.args);
    let verb = word.to_lowercase();
    if matches!(verb.as_str(), "add" | "remove" | "subgoals")
        && let Err(denied) = preferences::access(cx.config, cx.event, cmd)
    {
        return Ok(reply(denied));
    }
    let effect = match verb.as_str() {
        "" | "status" => status(cx, |_| None).await?,
        "show" => status(cx, |goal| Some(contract_lines(goal, NO_CONTRACT))).await?,
        "subgoals" => status(cx, |goal| Some(subgoal_lines(goal))).await?,
        "pause" => {
            let paused = on_goal(cx, "/goal pause", "No goal set.", pause_goal);
            paused
                .await?
                .reply(|goal| format!("⏸ Goal paused: {}", goal.goal))
        }
        "resume" | "continue" | "unpause" => resume(cx).await?,
        "clear" | "stop" | "done" if !rest.is_empty() => {
            return Ok(reply(format!(
                "Nothing was changed. `/goal {verb}` on its own ends the goal. To set a goal that \
                 starts with this word, send:\n/goal -- {}",
                cmd.args
            )));
        }
        "clear" | "stop" | "done" => clear(cx).await?,
        "unwait" => {
            const NONE: &str = "No wait barrier set.";
            let lifted = on_goal(cx, "/goal unwait", NONE, |goals, sid, _| {
                Ok(goals.stop_waiting(sid)?.then_some(()))
            });
            lifted
                .await?
                .reply(|()| "▶ Wait barrier cleared — goal loop resumes.".to_owned())
        }
        "wait" => return wait(cx, rest).await,
        "add" => return add(cx, rest).await,
        "remove" => return remove(cx, rest).await,
        "gate" => return gate(cx, rest).await,
        "draft" => return draft(cx, rest).await,
        "--" => return set_goal(cx, rest, Contract::Inline).await,
        _ => return set_goal(cx, &cmd.args, Contract::Inline).await,
    };
    Ok(if rest.is_empty() {
        effect
    } else {
        with_note(
            effect,
            &format!(
                "\n(ignored {rest:?}: a control command never sets goal text — use /goal -- <text> \
                 when the goal really starts with a control word.)"
            ),
        )
    })
}

/// `effect` with `note` after what it tells the sender.
fn with_note(effect: Effect, note: &str) -> Effect {
    match effect {
        Effect::Reply(text) => Effect::Reply(text + note),
        Effect::Turn {
            prompt,
            notice,
            model,
        } => Effect::Turn {
            prompt,
            notice: Some(notice.unwrap_or_default() + note),
            model,
        },
        other => other,
    }
}

/// The status line, and below it what `more` says about the goal.
async fn status(
    cx: &Context<'_>,
    more: impl FnOnce(&GoalState) -> Option<String>,
) -> Result<Effect, String> {
    let Some(goal) = current_goal(cx).await? else {
        return Ok(reply(NO_GOAL));
    };
    let line = goal_line(&goal, cx.now as f64);
    Ok(reply(match more(&goal) {
        Some(more) => format!("{line}\n{more}"),
        None => line,
    }))
}

/// Change the goal that is active or paused; without one the answer is
/// `missing`, as it is when `work` finds nothing to do.
async fn on_goal<T: Send + 'static>(
    cx: &Context<'_>,
    name: &'static str,
    missing: &str,
    work: impl FnOnce(&GoalStore<StateMetaHolder>, &str, f64) -> hermes_goals::Result<Option<T>>
    + Send
    + 'static,
) -> Result<Change<T>, String> {
    let goal = current_goal(cx).await?;
    if !goal.is_some_and(|goal| goal.status.has_goal()) {
        return Ok(Change::Refused(missing.to_owned()));
    }
    let now = cx.now as f64;
    let changed = change(cx, name, None, move |store, sid| {
        work(&GoalStore::new(store), sid, now)
    });
    Ok(match changed.await? {
        Change::Done(Some(done)) => Change::Done(done),
        Change::Done(None) => Change::Refused(missing.to_owned()),
        Change::Refused(why) => Change::Refused(why),
    })
}

/// The goal that is active or paused.
fn open_goal<S: StateMetaStore>(
    goals: &GoalStore<S>,
    sid: &str,
) -> hermes_goals::Result<Option<GoalState>> {
    Ok(goals.get_goal(sid)?.filter(|goal| goal.status.has_goal()))
}

fn pause_goal<S: StateMetaStore>(
    goals: &GoalStore<S>,
    sid: &str,
    now: f64,
) -> hermes_goals::Result<Option<GoalState>> {
    if open_goal(goals, sid)?.is_none() {
        return Ok(None);
    }
    goals.pause_goal(sid, USER_PAUSED, now).map(Some)
}

/// Resume with a full turn budget.
fn resume_goal<S: StateMetaStore>(
    goals: &GoalStore<S>,
    sid: &str,
    now: f64,
) -> hermes_goals::Result<Option<GoalState>> {
    if open_goal(goals, sid)?.is_none() {
        return Ok(None);
    }
    goals.resume_goal(sid, true, now).map(Some)
}

/// Clear the goal, also one that is finished.
fn clear_goal<S: StateMetaStore>(
    goals: &GoalStore<S>,
    sid: &str,
) -> hermes_goals::Result<Option<GoalState>> {
    let goal = goals.get_goal(sid)?;
    if goal.is_none_or(|goal| goal.status == GoalStatus::Cleared) {
        return Ok(None);
    }
    goals.clear_goal(sid).map(Some)
}

async fn clear(cx: &Context<'_>) -> Result<Effect, String> {
    const NONE: &str = "No active goal.";
    if current_goal(cx).await?.is_none() {
        return Ok(reply(NONE));
    }
    let cleared = change(cx, "/goal clear", None, |store, sid| {
        clear_goal(&GoalStore::new(store), sid)
    });
    Ok(cleared
        .await?
        .reply(|goal| goal.map_or(NONE, |_| "✓ Goal cleared.").to_owned()))
}

async fn resume(cx: &Context<'_>) -> Result<Effect, String> {
    let resumed = on_goal(cx, "/goal resume", "No goal to resume.", resume_goal);
    Ok(match resumed.await? {
        Change::Done(goal) => Effect::Turn {
            prompt: next_continuation_prompt(&goal).unwrap_or_else(|| goal.goal.clone()),
            notice: Some(format!(
                "▶ Goal resumed: {}\nContinuing now — I'll take the next step right away.",
                goal.goal
            )),
            model: None,
        },
        Change::Refused(why) => reply(why),
    })
}

/// Where a new goal's completion contract comes from.
enum Contract {
    /// `field: value` lines in the goal's own text.
    Inline,
    /// The model drafted it.
    Drafted(GoalContract),
    /// The model was asked and gave nothing usable.
    Undrafted,
}

async fn set_goal(cx: &Context<'_>, text: &str, source: Contract) -> Result<Effect, String> {
    const DRAFT_HINT: &str = "\nTighten any field by re-setting the goal with inline lines (e.g. verify: <command>), \
         then /goal resume. Use /goal show to review.";
    const NO_DRAFT: &str = "\nCouldn't draft a contract (aux model unavailable) — running as a free-form goal. The \
         per-turn judge still applies.";
    let (headline, contract) = match &source {
        Contract::Inline => parse_contract(text),
        Contract::Drafted(contract) => (text.trim().to_owned(), contract.clone()),
        Contract::Undrafted => (text.trim().to_owned(), GoalContract::default()),
    };
    // A goal given only as `outcome: …` is that outcome.
    let headline = if headline.is_empty() {
        contract.outcome.clone()
    } else {
        headline
    };
    if headline.is_empty() {
        return Ok(reply("Invalid goal: goal text is empty"));
    }
    let budget = config_int(cx.config, "goals", "max_turns", 0).max(0);
    let mut state = GoalState::new(headline, budget, cx.now as f64);
    state.contract = contract;
    let stored = change(cx, "/goal", Some(BUSY_GOAL), move |store, sid| {
        let goals = GoalStore::new(store);
        let previous = open_goal(&goals, sid)?;
        goals.set_goal(sid, &state)?;
        Ok((state, previous))
    });
    let (state, previous) = match stored.await? {
        Change::Done(stored) => stored,
        Change::Refused(why) => return Ok(reply(why)),
    };
    let mut notice = format!(
        "⊙ Goal set ({}-turn budget): {}\nI'll keep working until the goal is done, you pause/clear \
         it, or the budget is exhausted.\nControls: /goal status · /goal pause · /goal resume · \
         /goal clear",
        state.max_turns, state.goal
    );
    if let Some(previous) = previous.filter(|previous| previous.goal != state.goal) {
        notice += &format!("\n(replaced the previous goal)\n  was: {}", previous.goal);
    }
    let contract = contract_lines(&state, "");
    match source {
        Contract::Inline if contract.is_empty() => {}
        Contract::Inline => notice += &format!("\nCompletion contract:\n{contract}"),
        Contract::Drafted(_) => {
            notice += &format!("\nDrafted completion contract:\n{contract}{DRAFT_HINT}");
        }
        Contract::Undrafted => notice += NO_DRAFT,
    }
    Ok(Effect::Turn {
        prompt: kick(cx, &state.goal).await,
        notice: Some(notice),
        model: None,
    })
}

/// The first prompt of a new goal: its text, unless it is long and the
/// last message already was that text.
async fn kick(cx: &Context<'_>, goal: &str) -> String {
    const CONTINUE: &str =
        "[Goal set] Continue with the goal you were just given; there is no need to re-read it.";
    let flat = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    let wanted = flat(goal);
    let length = wanted.chars().count();
    if length < KICK_MIN_CHARS {
        return goal.to_owned();
    }
    let last = read(cx, |store, sid| {
        store.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT (SELECT content FROM messages WHERE session_id = ?1 AND active = 1 \
                 AND role = 'user' ORDER BY id DESC LIMIT 1)",
                [sid],
                |row| row.get::<_, Option<String>>(0),
            )?)
        })
    });
    let last = match last.await {
        Ok(last) => last.flatten().map(|last| flat(&last)).unwrap_or_default(),
        Err(err) => {
            // The goal is set; saying it twice does no harm.
            eprintln!("{LOG}: /goal could not read the last message: {err}");
            String::new()
        }
    };
    // Four fifths of the message or more is the goal.
    if last.contains(&wanted) && length * 5 >= last.chars().count() * 4 {
        CONTINUE.to_owned()
    } else {
        goal.to_owned()
    }
}

/// `/goal draft <objective>`: let the judge's model write the contract.
async fn draft(cx: &Context<'_>, objective: &str) -> Result<Effect, String> {
    if objective.is_empty() {
        return Ok(reply(DRAFT_USAGE));
    }
    if running(cx).await {
        return Ok(reply(BUSY_GOAL));
    }
    let (profile, secrets) = (cx.profile.clone(), cx.secrets.clone());
    let judge = blocking(move || {
        let home = profile.home.as_path();
        if estop_is_engaged(home) {
            return Err(estop_paused_notice(home));
        }
        let model = resolve_chat_model(home, profile.python_root.as_deref(), &secrets);
        Ok(make_goal_judge(home, &model, &secrets))
    });
    let judge = match judge.await? {
        Ok(judge) => judge,
        Err(paused) => return Ok(reply(paused)),
    };
    let answer = match judge {
        Some(judge) => {
            let shown: String = objective.chars().take(DRAFT_MAX_CHARS).collect();
            let question = format!("Objective:\n{shown}");
            judge.complete_text(DRAFT_INSTRUCTIONS, &question).await
        }
        None => Err("no usable model".to_owned()),
    };
    let contract = match answer {
        Ok(answer) => drafted(&answer),
        Err(err) => {
            eprintln!("{LOG}: /goal draft got no contract: {err}");
            None
        }
    };
    let source = contract.map_or(Contract::Undrafted, Contract::Drafted);
    set_goal(cx, objective, source).await
}

/// The contract in a model's answer, which may put text around the JSON
/// object. `None` when no field has any text.
fn drafted(answer: &str) -> Option<GoalContract> {
    let object = answer.get(answer.find('{')?..=answer.rfind('}')?)?;
    let object: Map<String, Value> = serde_json::from_str(object).ok()?;
    let field = |name: &str| {
        let text = object.get(name).and_then(Value::as_str);
        text.unwrap_or_default().trim().to_owned()
    };
    let contract = GoalContract {
        outcome: field("outcome"),
        verification: field("verification"),
        constraints: field("constraints"),
        boundaries: field("boundaries"),
        stop_when: field("stop_when"),
    };
    (!contract.is_empty()).then_some(contract)
}

async fn add(cx: &Context<'_>, text: &str) -> Result<Effect, String> {
    if text.is_empty() {
        return Ok(reply(ADD_USAGE));
    }
    let text = text.to_owned();
    let added = on_goal(cx, "/goal add", NO_GOAL, move |goals, sid, _| {
        goals.add_subgoal(sid, &text).map(Some)
    });
    Ok(added.await?.reply(|goal| {
        let added = goal.subgoals.last().map_or("", String::as_str);
        format!("✓ Added subgoal {}: {added}", goal.subgoals.len())
    }))
}

async fn remove(cx: &Context<'_>, which: &str) -> Result<Effect, String> {
    const NONE: &str = "No subgoals to clear.";
    if which.eq_ignore_ascii_case("all") {
        let cleared = on_goal(cx, "/goal remove", NO_GOAL, |goals, sid, _| {
            goals.clear_subgoals(sid).map(Some)
        });
        return Ok(cleared.await?.reply(|count| match count {
            0 => NONE.to_owned(),
            count => format!("✓ Cleared {count} subgoal{}.", plural(count)),
        }));
    }
    let Ok(index) = which.parse::<usize>() else {
        return Ok(reply(REMOVE_USAGE));
    };
    let removed = on_goal(cx, "/goal remove", NO_GOAL, move |goals, sid, _| {
        let before = open_goal(goals, sid)?
            .map(|goal| goal.subgoals)
            .unwrap_or_default();
        goals.remove_subgoal(sid, index)?;
        Ok(index.checked_sub(1).and_then(|n| before.get(n).cloned()))
    });
    Ok(removed
        .await?
        .reply(|text| format!("✓ Removed subgoal {index}: {text}")))
}

/// `/goal wait <pid> [reason]`: hold the goal until a process ends.
async fn wait(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    let (pid, reason) = split_word(args);
    if pid.is_empty() {
        return Ok(reply(WAIT_USAGE));
    }
    let Ok(pid) = pid.parse::<i64>() else {
        return Ok(reply("/goal wait: <pid> must be an integer process id."));
    };
    let why = reason.to_owned();
    let parked = on_goal(cx, "/goal wait", NO_GOAL, move |goals, sid, now| {
        goals
            .wait_on_pid(sid, pid, &why, now, pid_alive_probe)
            .map(Some)
    });
    let reason = match reason {
        "" => String::new(),
        reason => format!(" ({reason})"),
    };
    Ok(parked
        .await?
        .reply(|_| format!("⏳ Goal parked on pid {pid}{reason}. Loop pauses until it exits.")))
}

/// `/goal gate`: the commands that must pass before the goal is done.
async fn gate(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    let (verb, rest) = split_word(args);
    match verb.to_lowercase().as_str() {
        "" | "list" => status(cx, |goal| Some(render_gates(Some(goal)))).await,
        "add" => add_gate(cx, rest).await,
        "remove" => {
            let Ok(index) = rest.parse::<usize>() else {
                return Ok(reply(GATE_USAGE));
            };
            let removed = on_goal(cx, "/goal gate remove", NO_GOAL, move |goals, sid, _| {
                let before = open_goal(goals, sid)?
                    .map(|goal| goal.gates)
                    .unwrap_or_default();
                goals.remove_gate(sid, index)?;
                Ok(index.checked_sub(1).and_then(|n| before.get(n).cloned()))
            });
            Ok(removed
                .await?
                .reply(|gate| format!("✓ Gate removed: $ {}", gate.command)))
        }
        "clear" if rest.is_empty() => {
            let cleared = on_goal(cx, "/goal gate clear", NO_GOAL, |goals, sid, _| {
                let before = open_goal(goals, sid)?.map_or(0, |goal| goal.gates.len());
                goals.clear_gates(sid)?;
                Ok(Some(before))
            });
            Ok(cleared
                .await?
                .reply(|count| format!("✓ Cleared {count} gate{}.", plural(count))))
        }
        _ => Ok(reply(GATE_USAGE)),
    }
}

/// `/goal gate add`: consent to run a command of the sender's on this host
/// after every turn. That is an operator's to give.
async fn add_gate(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    const NAME: &str = "/goal gate add";
    if !cx.operator {
        return Ok(reply(GATE_DENIED));
    }
    let (paths, command) = match parse_freeze(args) {
        Ok(parsed) => parsed,
        Err(why) => return Ok(reply(format!("{NAME}: {why}"))),
    };
    if command.is_empty() {
        return Ok(reply(GATE_USAGE));
    }
    // Gates run in the profile's home; the frozen paths are read there too.
    let (home, command) = (cx.profile.home.clone(), command.to_owned());
    let added = on_goal(cx, NAME, NO_GOAL, move |goals, sid, _| {
        let mut frozen = BTreeMap::new();
        for path in paths {
            let digest = freeze_digest(&path, Some(&home), true)?;
            frozen.insert(path, digest);
        }
        let gate = build_gate(&command, frozen)?;
        goals.add_gate(sid, gate.clone())?;
        Ok(Some(gate))
    });
    Ok(added.await?.reply(|gate| {
        let mut text = format!(
            "⚿ Gate added: $ {} ({} retries, {}s timeout). It must pass before the goal can complete.",
            gate.command, gate.max_retries, gate.timeout_seconds
        );
        if !gate.frozen.is_empty() {
            let paths: Vec<&str> = gate.frozen.keys().map(String::as_str).collect();
            text += &format!(
                " Frozen: {} (any edit to them fails the gate).",
                paths.join(", ")
            );
        }
        text
    }))
}

/// Take the leading `--freeze` flags off a gate's command. The value is one
/// quoted path or a comma-separated list, after a space or `=`.
fn parse_freeze(args: &str) -> Result<(Vec<String>, &str), &'static str> {
    const MISSING: &str = "--freeze needs a path";
    let mut paths = Vec::new();
    let mut rest = args.trim_start();
    while let Some(after) = rest.strip_prefix("--freeze") {
        let value = match after.strip_prefix('=') {
            Some(value) => value,
            None if after.is_empty() || after.starts_with(char::is_whitespace) => {
                after.trim_start()
            }
            None => break,
        };
        let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''));
        let (found, after) = if let Some(quote) = quote {
            let (path, after) = value[1..].split_once(quote).ok_or("unclosed quote")?;
            if !(after.is_empty() || after.starts_with(char::is_whitespace)) {
                return Err("a quoted --freeze path must be followed by a space");
            }
            (vec![path], after)
        } else {
            let end = value.find(char::is_whitespace).unwrap_or(value.len());
            let (list, after) = value.split_at(end);
            (list.split(',').collect(), after)
        };
        if found.iter().any(|path| path.trim().is_empty()) {
            return Err(MISSING);
        }
        paths.extend(found.into_iter().map(str::to_owned));
        rest = after.trim_start();
    }
    Ok((paths, rest.trim_end()))
}

/// Whether the goal waits for something that has not happened yet.
fn parked(goal: &GoalState, now: f64) -> bool {
    GoalStore::<StateMetaHolder>::barrier_still_waiting(
        goal,
        now,
        &pid_alive_probe,
        &NeverWaitingProbe,
        &|| 0,
    )
}

fn goal_line(goal: &GoalState, now: f64) -> String {
    let mut meta = format!("{}/{} turns", goal.turns_used, goal.max_turns);
    let subgoals = goal.subgoals.len();
    if subgoals > 0 {
        meta += &format!(", {subgoals} subgoal{}", plural(subgoals));
    }
    if goal.has_contract() {
        meta += ", contract";
    }
    let gates = goal.gates.len();
    if gates > 0 {
        meta += &format!(", {gates} gate{}", plural(gates));
    }
    let text = &goal.goal;
    let reason = |reason: &Option<String>| reason.clone().filter(|reason| !reason.is_empty());
    match goal.status {
        GoalStatus::Active if parked(goal, now) => {
            let why = reason(&goal.waiting_reason);
            if goal.waiting_until != 0.0 {
                let left = (goal.waiting_until - now).max(0.0).ceil();
                let why = why.map_or_else(String::new, |why| format!(" — {why}"));
                return format!("⏳ Goal (parked {left}s{why}, {meta}): {text}");
            }
            let on = why
                .or_else(|| goal.waiting_on_pid.map(|pid| format!("pid {pid}")))
                .unwrap_or_else(|| "another session".to_owned());
            format!("⏳ Goal (parked on {on}, {meta}): {text}")
        }
        GoalStatus::Active => format!("⊙ Goal (active, {meta}): {text}"),
        GoalStatus::Paused => {
            let why = reason(&goal.paused_reason);
            let why = why.map_or_else(String::new, |why| format!(" — {why}"));
            format!("⏸ Goal (paused, {meta}{why}): {text}")
        }
        GoalStatus::Done => format!("✓ Goal done ({meta}): {text}"),
        status => format!("Goal ({}, {meta}): {text}", status.as_str()),
    }
}

/// The contract as a list, `missing` when it has no field.
fn contract_lines(goal: &GoalState, missing: &str) -> String {
    let contract = &goal.contract;
    let fields = [
        ("Outcome", &contract.outcome),
        ("Verification", &contract.verification),
        ("Constraints", &contract.constraints),
        ("Boundaries", &contract.boundaries),
        ("Stop when blocked", &contract.stop_when),
    ];
    let lines: Vec<String> = fields
        .into_iter()
        .filter(|(_, value)| !value.trim().is_empty())
        .map(|(label, value)| format!("- {label}: {}", value.trim()))
        .collect();
    if lines.is_empty() {
        return missing.to_owned();
    }
    lines.join("\n")
}

fn subgoal_lines(goal: &GoalState) -> String {
    if goal.subgoals.is_empty() {
        return NO_SUBGOALS.to_owned();
    }
    let lines = goal.subgoals.iter().zip(1..);
    let lines: Vec<String> = lines.map(|(text, n)| format!("- {n}. {text}")).collect();
    lines.join("\n")
}

// ------------------------------------------------------------- /loop

async fn repeat(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    let loops = loop_settings(cx.config);
    let now = cx.now as f64;
    match args.to_lowercase().as_str() {
        "" | "status" => {
            let state = current_loop(cx).await?;
            return Ok(reply(state.map_or_else(
                || NO_LOOP.to_owned(),
                |state| loop_line(&state, now),
            )));
        }
        "help" | "--help" | "-h" => return Ok(reply(LOOP_HELP)),
        "pause" => {
            let paused = on_loop(cx, "/loop pause", "No loop set.", loops, |loops, sid| {
                loops.pause_loop(sid, USER_PAUSED)
            });
            return Ok(paused.await?.reply(|state| {
                format!(
                    "⏸ Loop paused: {}\nUse /loop resume to continue.",
                    state.prompt
                )
            }));
        }
        "resume" => {
            const NONE: &str = "No loop to resume.";
            let resumed = on_loop(cx, "/loop resume", NONE, loops, move |loops, sid| {
                loops.resume_loop(sid, now)
            });
            return Ok(resumed
                .await?
                .reply(|state| format!("▶ Loop resumed ({}): {}", cadence(&state), state.prompt)));
        }
        "stop" | "clear" | "cancel" | "off" => {
            const NONE: &str = "No active loop.";
            let stopped = on_loop(cx, "/loop stop", NONE, loops, |loops, sid| {
                Ok(loops.clear_loop(sid)?.then_some(()))
            });
            return Ok(stopped.await?.reply(|()| "✓ Loop stopped.".to_owned()));
        }
        _ => {}
    }
    let (word, _) = split_word(args);
    let verb = word.to_lowercase();
    if matches!(
        verb.as_str(),
        "status" | "pause" | "resume" | "stop" | "clear" | "cancel" | "off"
    ) {
        return Ok(reply(format!(
            "Nothing was changed. `/loop {verb}` takes nothing after it. To loop a prompt that starts \
             with this word, put an interval first:\n/loop 10m {args}"
        )));
    }
    match parse_loop(args) {
        Ok(request) => set_loop(cx, request, loops).await,
        Err(why) => Ok(reply(format!("/loop: {why}"))),
    }
}

fn loop_settings(config: &Value) -> LoopSettings {
    let default = LoopSettings::default();
    let get = |key, default| config_int(config, "loops", key, default);
    LoopSettings {
        min_interval_seconds: get("min_interval_seconds", default.min_interval_seconds),
        default_max_ticks: get("max_ticks", default.default_max_ticks),
        self_paced_floor_seconds: get("self_paced_floor_seconds", default.self_paced_floor_seconds),
        self_paced_ceiling_seconds: get(
            "self_paced_ceiling_seconds",
            default.self_paced_ceiling_seconds,
        ),
    }
}

/// Change the session's loop; without one the answer is `missing`, as it is
/// when `work` finds nothing to do.
async fn on_loop<T: Send + 'static>(
    cx: &Context<'_>,
    name: &'static str,
    missing: &str,
    settings: LoopSettings,
    work: impl FnOnce(&LoopStore<StateMetaHolder>, &str) -> hermes_goals::Result<Option<T>>
    + Send
    + 'static,
) -> Result<Change<T>, String> {
    if current_loop(cx).await?.is_none() {
        return Ok(Change::Refused(missing.to_owned()));
    }
    let changed = change(cx, name, None, move |store, sid| {
        work(&LoopStore::with_settings(store, settings), sid)
    });
    Ok(match changed.await? {
        Change::Done(Some(done)) => Change::Done(done),
        Change::Done(None) => Change::Refused(missing.to_owned()),
        Change::Refused(why) => Change::Refused(why),
    })
}

/// What a word says about a loop's interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interval {
    /// A whole number of seconds, at least one.
    Seconds(i64),
    /// It is written as an interval, but nothing can be timed by it: it is
    /// negative, less than a second, or too long to count.
    Unusable,
    /// It is not an interval. A bare number is none either.
    None,
}

/// Read `30s`, `5m`, `2h`, `1h30m`, `1.5h`, `90min` or `1d`.
fn interval(word: &str) -> Interval {
    let word = word.to_ascii_lowercase();
    let (negative, mut rest) = match word.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, word.as_str()),
    };
    if rest.is_empty() {
        return Interval::None;
    }
    let mut total = Some(0_i64);
    let mut smallest = i64::MAX;
    while !rest.is_empty() {
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.'));
        let (number, after) = rest.split_at(end.unwrap_or(rest.len()));
        let end = after.find(|c: char| !c.is_ascii_alphabetic());
        let (unit, after) = after.split_at(end.unwrap_or(after.len()));
        let Some(unit) = unit_seconds(unit).filter(|unit| *unit < smallest) else {
            return Interval::None;
        };
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        if (whole.is_empty() && fraction.is_empty()) || fraction.contains('.') {
            return Interval::None;
        }
        total = total.and_then(|total| total.checked_add(scaled(whole, fraction, unit)?));
        smallest = unit;
        rest = after;
    }
    match total {
        Some(seconds) if seconds > 0 && !negative => Interval::Seconds(seconds),
        _ => Interval::Unusable,
    }
}

fn unit_seconds(unit: &str) -> Option<i64> {
    Some(match unit {
        "s" | "sec" | "secs" | "second" | "seconds" => 1,
        "m" | "min" | "mins" | "minute" | "minutes" => 60,
        "h" | "hr" | "hrs" | "hour" | "hours" => 3_600,
        "d" | "day" | "days" => 86_400,
        _ => return None,
    })
}

/// `whole.fraction` times `unit`, rounded down. `None` when it does not fit.
fn scaled(whole: &str, fraction: &str, unit: i64) -> Option<i64> {
    /// More digits than this cannot make a second of the longest unit.
    const FRACTION_DIGITS: usize = 6;
    let whole = match whole {
        "" => 0,
        digits => digits.parse::<i64>().ok()?,
    };
    let fraction = &fraction[..fraction.len().min(FRACTION_DIGITS)];
    let mut part = unit;
    if fraction.is_empty() {
        part = 0;
    } else {
        part = part.checked_mul(fraction.parse().ok()?)?;
        part /= 10_i64.checked_pow(u32::try_from(fraction.len()).ok()?)?;
    }
    whole.checked_mul(unit)?.checked_add(part)
}

/// A loop as it was asked for.
struct LoopRequest {
    cadence: LoopCadence,
    prompt: String,
    until: String,
    times: i64,
    forever: bool,
    later: bool,
}

/// Read `[every] [interval] <prompt>` and the flags, which may stand
/// anywhere after it. `--until` takes all text that follows. The text of
/// the prompt is otherwise kept as it was typed.
fn parse_loop(args: &str) -> Result<LoopRequest, String> {
    let (cadence, mut rest) = lead(args)?;
    let mut request = LoopRequest {
        cadence,
        prompt: String::new(),
        until: String::new(),
        times: 0,
        forever: false,
        later: false,
    };
    let mut until = false;
    while !rest.trim_start().is_empty() {
        let start = rest.len() - rest.trim_start().len();
        let end = rest[start..]
            .find(char::is_whitespace)
            .map_or(rest.len(), |n| start + n);
        let (piece, after) = rest.split_at(end);
        rest = after;
        match &piece[start..] {
            "--forever" => request.forever = true,
            "--later" => request.later = true,
            "--times" => {
                let count = rest.split_whitespace().next().unwrap_or_default();
                let times = count.parse().ok().filter(|times: &i64| *times > 0);
                request.times = times
                    .ok_or_else(|| format!("--times expects a positive integer, got '{count}'"))?;
                rest = &rest.trim_start()[count.len()..];
            }
            "--until" if !until => until = true,
            _ if until => request.until.push_str(piece),
            _ => request.prompt.push_str(piece),
        }
    }
    request.prompt = request.prompt.trim().to_owned();
    request.until = request.until.trim().to_owned();
    if request.prompt.is_empty() {
        return Err("missing prompt (usage: /loop [interval] <prompt>)".to_owned());
    }
    if until && request.until.is_empty() {
        return Err("--until needs a condition".to_owned());
    }
    Ok(request)
}

/// The cadence a request opens with, and what follows it.
fn lead(args: &str) -> Result<(LoopCadence, &str), String> {
    let (first, rest) = split_word(args);
    let every = first.eq_ignore_ascii_case("every");
    let (word, rest) = if every {
        split_word(rest)
    } else {
        (first, rest)
    };
    let mut found = (interval(word), rest);
    if every && found.0 == Interval::None {
        // `every 5 minutes`.
        let (unit, rest) = split_word(rest);
        found = (interval(&format!("{word}{unit}")), rest);
    }
    match found {
        (Interval::Seconds(seconds), rest) => {
            Ok((LoopCadence::IntervalSeconds(seconds as f64), rest))
        }
        (Interval::Unusable, _) => Err(format!(
            "'{}' is not an interval a loop can use. Give a positive time such as 30s, 5m or 2h.",
            inline(word, PREVIEW_CHARS)
        )),
        (Interval::None, _) => Ok((LoopCadence::SelfPaced, args)),
    }
}

async fn set_loop(
    cx: &Context<'_>,
    request: LoopRequest,
    settings: LoopSettings,
) -> Result<Effect, String> {
    let settings = settings.clamped();
    let now = cx.now as f64;
    let goal = current_goal(cx).await?;
    let driving = goal.is_some_and(|goal| goal.is_active() && !parked(&goal, now));
    let raised = matches!(request.cadence, LoopCadence::IntervalSeconds(asked)
        if asked < settings.min_interval_seconds as f64);
    let definition = LoopDefinition {
        times: request.times,
        until: request.until,
        forever: request.forever,
        later: request.later,
        route: route(cx),
        ..LoopDefinition::new(request.prompt, request.cadence)
    };
    let own = settings.clone();
    let stored = change(cx, "/loop", Some(BUSY_LOOP), move |store, sid| {
        let loops = LoopStore::with_settings(store, own);
        let previous = loops.get_loop(sid)?;
        let state = loops.set_loop(sid, &definition, now)?;
        let replaced = previous.is_some_and(|previous| previous.status.has_loop());
        Ok((state, replaced))
    });
    Ok(stored.await?.reply(|(state, replaced)| {
        let floor = format_interval(settings.min_interval_seconds as f64);
        let first = format_interval(state.current_delay);
        let mut lines = vec![format!("↻ Loop set ({}): {}", pace(&state), state.prompt)];
        if replaced {
            lines.push("(replaced the previous loop for this session)".to_owned());
        }
        if raised {
            lines.push(format!(
                "(interval raised to the {floor} minimum — loops.min_interval_seconds)"
            ));
        }
        if state.mode == LoopMode::SelfPaced {
            lines.push(format!(
                "Self-paced: first check in {first}; backs off up to {} while nothing changes.",
                format_interval(settings.self_paced_ceiling_seconds as f64)
            ));
        }
        if state.times > 0 {
            let ending = if state.times == 1 { "" } else { "s" };
            lines.push(format!("Runs {} time{ending}, then stops.", state.times));
        } else if state.max_ticks > 0 {
            lines.push(format!(
                "Backstop budget: {} ticks (loops.max_ticks; 0 = unlimited).",
                state.max_ticks
            ));
        } else {
            lines.push("No run limit: runs until /loop stop.".to_owned());
        }
        if !state.until.is_empty() {
            lines.push(format!("Stops when: {}", state.until));
        }
        let wakeup = if state.next_due_at > now {
            format!("in {first}")
        } else {
            "fires now, then on the cadence above".to_owned()
        };
        lines.push(format!(
            "First wakeup {wakeup}. Controls: /loop status · pause · resume · stop."
        ));
        if driving {
            lines.push(
                "Note: an active /goal is driving this session — loop wakeups defer until the goal \
                 finishes, pauses, or parks."
                    .to_owned(),
            );
        }
        lines.join("\n")
    }))
}

/// Where the loop was asked for, for whoever delivers its wakeups.
fn route(cx: &Context<'_>) -> Map<String, Value> {
    let (message, route) = (&cx.event.msg, &cx.event.route);
    let kind = match route.kind {
        Kind::Dm => "dm",
        Kind::Group => "group",
        Kind::Channel => "channel",
        Kind::Thread => "thread",
    };
    let fields = [
        ("platform", message.platform.as_str()),
        ("chat_id", route.chat.as_str()),
        ("chat_type", kind),
        ("thread_id", route.thread.as_deref().unwrap_or_default()),
        ("user_id", message.user_id.as_str()),
        ("profile", cx.profile.name.as_str()),
    ];
    fields
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(name, value)| (name.to_owned(), Value::from(value)))
        .collect()
}

/// How often a loop runs.
fn pace(state: &LoopState) -> String {
    match state.mode {
        LoopMode::Interval => format!("every {}", format_interval(state.interval_seconds)),
        LoopMode::SelfPaced => "self-paced".to_owned(),
        LoopMode::EveryNTurns => format!("every {} turns", state.cadence_every_n_turns),
    }
}

/// [`pace`], and where a self-paced loop has got to.
fn cadence(state: &LoopState) -> String {
    let pace = pace(state);
    if state.mode == LoopMode::SelfPaced && state.current_delay > 0.0 {
        let delay = format_interval(state.current_delay);
        return format!("{pace}, currently {delay}");
    }
    pace
}

fn loop_line(state: &LoopState, now: f64) -> String {
    let fired = state.ticks_fired;
    let ticks = format!("{fired} tick{}", if fired == 1 { "" } else { "s" });
    let mut caps = if state.times > 0 {
        format!("{fired}/{} runs", state.times)
    } else if state.max_ticks > 0 {
        format!("{fired}/{} budget", state.max_ticks)
    } else if fired > 0 {
        format!("no limit, {ticks}")
    } else {
        "no limit".to_owned()
    };
    if !state.until.is_empty() {
        caps += &format!(", until: {}", state.until);
    }
    let (cadence, prompt) = (cadence(state), &state.prompt);
    let because = |reason: &Option<String>| {
        let reason = reason.as_deref().filter(|reason| !reason.is_empty());
        reason.map_or_else(String::new, |reason| format!(" — {reason}"))
    };
    match state.status {
        LoopStatus::Active => {
            let next = if state.awaiting_response {
                ", wakeup running".to_owned()
            } else if LoopStore::<StateMetaHolder>::is_due_state(state, now) {
                ", due now".to_owned()
            } else if state.mode == LoopMode::EveryNTurns {
                String::new()
            } else {
                format!(", next in {}", format_interval(state.next_due_at - now))
            };
            format!("↻ Loop (active, {cadence}, {caps}{next}): {prompt}")
        }
        LoopStatus::Paused => {
            let why = because(&state.paused_reason);
            format!("⏸ Loop (paused, {cadence}, {caps}{why}): {prompt}")
        }
        LoopStatus::Done | LoopStatus::Cleared => {
            let why = because(&state.last_stop_reason);
            format!("✓ Loop finished ({ticks}{why}): {prompt}")
        }
    }
}

// ------------------------------------------------ /refine and /review

/// A turn that looks back at the work on the goal.
struct Revision {
    name: &'static str,
    /// What the turn is asked to do, after the goal and its contract.
    instructions: &'static str,
    /// Put before what the sender added.
    focus: &'static str,
    /// Put after it.
    closing: &'static str,
    notice: &'static str,
}

const REFINE: Revision = Revision {
    name: "refine",
    instructions: REFINE_INSTRUCTIONS,
    focus: "The user explicitly requested this review with the following focus — prioritize it over the \
            general instructions above:",
    closing: "",
    notice: "⚗ Refining against the goal",
};

const REVIEW: Revision = Revision {
    name: "review",
    instructions: REVIEW_INSTRUCTIONS,
    focus: "Additional review instructions from the user:",
    closing: "\n\nBe direct and specific; do not soften findings.",
    notice: "🔎 Reviewing the work against the goal",
};

async fn revise(cx: &Context<'_>, kind: &Revision, focus: &str) -> Result<Effect, String> {
    let name = kind.name;
    if running(cx).await {
        return Ok(reply(format!(
            "Agent is running — wait for the turn to finish, then /{name}."
        )));
    }
    let talked = read(cx, |store, sid| {
        store.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM messages WHERE session_id = ?1 AND active = 1)",
                [sid],
                |row| row.get::<_, bool>(0),
            )?)
        })
    });
    if !talked.await?.unwrap_or(false) {
        return Ok(reply(format!(
            "Nothing to {name} yet — send a message first."
        )));
    }
    let Some(goal) = current_goal(cx).await? else {
        return Ok(reply(NO_GOAL));
    };
    let mut prompt = format!(
        "[/{name}]\nGoal: {}\n\nCompletion contract:\n{}",
        goal.goal,
        contract_lines(&goal, "(none stated; the goal text is the contract)")
    );
    for (text, n) in goal.subgoals.iter().zip(1..) {
        prompt += &format!("\n- Extra criterion {n}: {text}");
    }
    prompt += &format!("\n\n{}", kind.instructions);
    if !focus.is_empty() {
        prompt += &format!("\n\n{}\n{focus}", kind.focus);
    }
    prompt += kind.closing;
    Ok(Effect::Turn {
        prompt,
        notice: Some(format!("{}: {}", kind.notice, goal.goal)),
        model: None,
    })
}

// ------------------------------------------- /bg, /btw and /agents

fn background(prompt: &str) -> Effect {
    if prompt.is_empty() {
        return reply(BG_USAGE);
    }
    Effect::Child {
        prompt: prompt.to_owned(),
        fork: false,
    }
}

async fn side_question(cx: &Context<'_>, question: &str) -> Result<Effect, String> {
    if question.is_empty() {
        return Ok(reply(BTW_USAGE));
    }
    let tail = read(cx, |store, sid| {
        store.with_connection(|conn| {
            Ok(conn.query_row(SETTLED_TAIL, [sid], |row| row.get::<_, Option<i64>>(0))?)
        })
    });
    if tail.await?.flatten().is_none() {
        return Ok(reply(NO_CONVERSATION));
    }
    Ok(Effect::Child {
        prompt: question.to_owned(),
        fork: true,
    })
}

/// The last finished answer of a session. A running turn stores its rows as
/// it goes; what comes after this one may be part of it.
const SETTLED_TAIL: &str = "SELECT MAX(id) FROM messages WHERE session_id = ?1 AND active = 1 \
     AND role = 'assistant' AND (tool_calls IS NULL OR tool_calls IN ('', '[]', 'null'))";

/// The result of [`start`].
#[derive(Debug)]
pub enum Started {
    /// The child is the chat's, and ready to run.
    Running(Box<Job>),
    /// There is no child, and this is the answer.
    Refused(String),
}

/// A child ready to run. Whoever runs it keeps this until its answer is
/// delivered; dropping it ends the child.
#[must_use = "dropping the job ends the child"]
pub struct Job {
    /// The chat's hold on it: its session, and the token a stop fires.
    pub child: Child,
    /// What to run. The event is the one that asked, with its route, so the
    /// answer goes to the chat and thread the request came from.
    pub queued: Queued,
    /// What to tell the sender now.
    pub notice: String,
    /// `/agents` sees the session, and the dashboard does not delete it.
    _in_use: InflightSessionGuard,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("child", &self.child)
            .field("queued", &self.queued)
            .finish_non_exhaustive()
    }
}

/// Carry out [`Effect::Child`]: make a child of this chat that runs
/// `prompt` in a session of its own, with `fork` one that starts from a
/// copy of the conversation.
///
/// The child is the chat's before anything is awaited on its behalf, and a
/// fork may wait for a compression; run this beside the chat, not in its
/// way. `store` is the profile's store when the caller already holds it, as
/// a running turn does; otherwise a fork opens it. The parent's route and
/// session stay as they are.
pub async fn start(
    cx: &Context<'_>,
    prompt: &str,
    fork: bool,
    store: Option<Arc<StoreHolder>>,
) -> Result<Started, String> {
    let sid = SessionId::fresh().as_str().to_owned();
    let in_use = cx.state.track_inflight_session(&cx.profile.home, &sid);
    let child = NewChild {
        sid,
        label: prompt.to_owned(),
        generation: cx.generation,
        started: cx.now as f64,
    };
    let refused = |why: &str| Ok(Started::Refused(why.to_owned()));
    let child = match cx.live.adopt(cx.mailbox, cx.key, child).await? {
        Adopted::Owned(child) => child,
        Adopted::Stopped => return refused(CHILD_STOPPED),
        Adopted::Full => {
            return refused(&format!(
                "This chat already has {CHILD_CAPACITY} background jobs. Wait for one to finish, or \
                 end them all with `/stop`."
            ));
        }
    };
    if !is_current(cx).await? {
        return refused(MOVED);
    }
    if fork && let Some(why) = copy(cx, &child, store).await? {
        return refused(&why);
    }
    let preview = inline(prompt, PREVIEW_CHARS);
    let notice = if fork {
        format!(
            "💬 Side question: \"{preview}\"\nAnswering from a snapshot of this conversation — the \
             current work continues."
        )
    } else {
        format!(
            "🔄 Background task started: \"{preview}\"\nTask ID: {}\nYou can keep chatting — results \
             will appear when done.",
            child.sid
        )
    };
    let mut event = cx.event.clone();
    event.msg.text = prompt.to_owned();
    event.callback = None;
    Ok(Started::Running(Box::new(Job {
        child,
        queued: Queued {
            event,
            model: None,
            parent: Some(cx.sid.to_owned()),
            fork,
        },
        notice,
        _in_use: in_use,
    })))
}

/// Give `child` the conversation up to its last finished answer. The text
/// says why not.
async fn copy(
    cx: &Context<'_>,
    child: &Child,
    shared: Option<Arc<StoreHolder>>,
) -> Result<Option<String>, String> {
    let refused = |why: &str| Ok(Some(why.to_owned()));
    loop {
        tokio::select! {
            biased;
            () = child.cancel.cancelled() => return refused(CHILD_STOPPED),
            () = unguarded(cx) => {}
        }
        let store = match &shared {
            Some(store) => Arc::clone(store),
            None => match open(cx).await? {
                Change::Done(store) => Arc::clone(store.holder()),
                Change::Refused(why) => return Ok(Some(why)),
            },
        };
        // Opening it can take a while: look again before writing.
        let guarded = cx.live.guarded(cx.key).await;
        let current = is_current(cx).await;
        if guarded || child.cancel.is_cancelled() || !matches!(current, Ok(true)) {
            close(store).await?;
            if child.cancel.is_cancelled() {
                return refused(CHILD_STOPPED);
            }
            if !current? {
                return refused(MOVED);
            }
            continue;
        }
        let (parent, new) = (SessionId::new(cx.sid), SessionId::new(child.sid.as_str()));
        let copied = blocking(move || {
            let tail = store.with_connection(|conn| {
                Ok(conn.query_row(SETTLED_TAIL, [parent.as_str()], |row| {
                    row.get::<_, Option<i64>>(0)
                })?)
            })?;
            let Some(tail) = tail else {
                return Ok(false);
            };
            store.fork_session(&parent, &new, None, Some(tail))?;
            Ok(true)
        });
        return match copied.await?.map_err(state_error)? {
            true => Ok(None),
            false => refused(NO_CONVERSATION),
        };
    }
}

/// Ends when nothing is about to rewrite the transcript.
async fn unguarded(cx: &Context<'_>) {
    while cx.live.guarded(cx.key).await {
        tokio::time::sleep(SETTLE_INTERVAL).await;
    }
}

/// What [`info`] lists, and the chat's children.
async fn agents(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let children = cx.live.children(cx.key);
    let listed = info::dispatch(cx, cmd).await?;
    let Some(Effect::Reply(text)) = &listed else {
        return Ok(listed);
    };
    if children.is_empty() {
        return Ok(listed);
    }
    let text = text.strip_suffix(NO_AGENTS).unwrap_or(text).trim_end();
    let mut lines = vec![
        text.to_owned(),
        String::new(),
        format!("**Background jobs:** {}", children.len()),
    ];
    lines.extend(children.iter().map(|child| {
        let age = format_interval(cx.now as f64 - child.started);
        let label = inline(&child.label, PREVIEW_CHARS);
        format!("- `{}` · {age} · {label}", child.sid)
    }));
    Ok(Some(reply(lines.join("\n"))))
}

// ------------------------------------------------- upstream's texts

/// What drafts a completion contract for `/goal draft`.
const DRAFT_INSTRUCTIONS: &str = r#"You turn a user's plain-language objective into a structured completion contract for an autonomous coding agent. The contract has five fields:
- outcome: the single end state that must be true when done
- verification: the specific test / command / artifact that PROVES the outcome (must be concrete and checkable)
- constraints: what must NOT change or regress
- boundaries: which files, dirs, tools, or systems are in scope
- stop_when: the condition under which the agent should stop and ask for human input instead of pushing on

Infer sensible, specific values from the objective and any project context implied by it. Prefer concrete verification (a named test command, a build, a benchmark) over vague phrases. Keep each field to one or two sentences. If a field genuinely cannot be inferred, use an empty string for it.

Reply ONLY with a single JSON object on one line:
{"outcome": "...", "verification": "...", "constraints": "...", "boundaries": "...", "stop_when": "..."}"#;

/// What `/review` asks for.
const REVIEW_INSTRUCTIONS: &str = r#"Act as an independent senior reviewer. Thoroughly review the work presented in the conversation excerpt provided in your context: investigate any code, pull request, branch, commit, documentation, design, or other artifact it references (open the PR, read the diff, run the code or tests where feasible) rather than judging from the excerpt alone. Produce a full, structured review: what the work does, whether it is correct and complete, concrete defects or risks found (with file/line references where possible), what was verified vs. only read, and a clear final verdict with recommended next steps."#;

/// What `/refine` asks for.
const REFINE_INSTRUCTIONS: &str = r#"Review the conversation above and update two things:

**Memory**: TWO distinct stores — pick the right one for each fact:
  • USER.md (memory tool, target='user'): who the user is — persona, preferences, communication and work style, personal details they revealed, and expectations about how you should behave.
  • MEMORY.md (memory tool, target='memory'): facts about the ENVIRONMENT you operate in — tool quirks, project conventions, config gotchas, paths and endpoints that matter.

One fact goes to ONE store, never both — writing it to both bloats both files until they hit their size limits and crowds out the facts that matter; misrouting it puts it where the next session won't look. If the tool schema lists only one target, that store is the only one enabled — use it and skip the other.

Save only facts GROUNDED in this conversation — a user message or tool result you can point to. Never infer the user's traits, skill level, role, mood or preferences from topic, tone or tools used, and never turn a one-off request into a standing preference (in either store) unless the user marked it general ('always', 'from now on', 'remember') or stated a standing like/dislike ('I hate X', 'stop doing Y'). If unsure, leave it out — a wrong fact misleads every future session.

**Skills**: how to do this class of task. Be ACTIVE — most sessions produce at least one skill update. A pass that does nothing is a missed learning opportunity, not a neutral outcome.

Target shape of the skill library: CLASS-LEVEL skills with a SKILL.md of always-on rules and a small `references/` set of topical depth — not narrow one-session skills, and not an umbrella hoarding a references/ file per session.

What a skill IS: the instructions for doing a class of task the most efficient and correct way, to THIS user's specifications — the procedure, the tools and commands that work, the order, the user's preferences for how the result should look, and the pitfalls that cost time. A future session should be able to follow it and produce what the user wants on the first try. Everything below is about writing that well:
  • Procedure first: the steps in the order they are done, with the concrete commands, tool calls, and decision points. Lessons and pitfalls attach to the step they affect.
  • A pitfall is a generalizable rule + one clause of WHY (the mechanism), imperative. 'Grep the test tree for the SYMBOL before widening a helper signature — hand-rolled mocks reimplement the old shape and fail on a shard you did not run.' Not a narrative of what happened this session.
  • No PR/issue numbers, dates, ticket IDs, or quoted user text as content — the rule must stand without the incident behind it. Keep a short quote ONLY when the quote itself is the clearest statement of the rule.
  • The same lesson learned twice is ONE rule. Before adding, search the skill (and its references/) for the rule already stated; strengthen or clarify it rather than appending a second copy.
  • Not a duplicate of what the environment already teaches: repo AGENTS.md files, tool schema descriptions, and other always-loaded context. A skill carries the WORKFLOW and the pitfalls; it does not restate the codebase map or a tool's parameter list.
  • Always-on rules (standing user preferences, gates that apply to every instance of the task) live in SKILL.md itself, whole. references/ is for depth that is only needed sometimes: a decision table, a recipe, a domain note — each file topical and reusable, never '<date>-<incident>.md'. Prefer extending an existing references/ file over creating one; a skill with dozens of one-off references is the failure shape, not the goal.
  • Fix the skill in place when it is wrong: edit the sentence that misled, do not append 'UPDATE: actually...' underneath it.

Signals that warrant a skill update (any one is enough):
  • User corrected your style, tone, format, legibility, verbosity, or approach. Frustration is a FIRST-CLASS skill signal, not just a memory signal. 'stop doing X', 'don't format like this', 'I hate when you Y' — embed the lesson in the skill that governs that task so the next session starts fixed.
  • Non-trivial technique, fix, workaround, or debugging path emerged.
  • A skill that was loaded or consulted turned out wrong, missing, or outdated — patch it now.

Preference order for skills — pick the earliest that fits:
  1. UPDATE A CURRENTLY-LOADED SKILL. Check what skills were loaded via /skill-name or skill_view in the conversation. If one of them covers the learning, PATCH it first (re-load it with skill_view during this review — see Read-before-write below). It was in play; it's the right place, whoever wrote it.
  2. UPDATE AN EXISTING UMBRELLA (skills_list + skill_view to find the right one). Patch it.
  3. ADD A SUPPORT FILE under an existing umbrella via skill_manage action=write_file. Three kinds: `references/<topic>.md` for topical depth (decision tables, recipes, quirks, condensed domain notes) — extend an existing topical file before creating one, never a per-session file; `templates/<name>.<ext>` for starter files meant to be copied and modified; `scripts/<name>.<ext>` for statically re-runnable actions (verification, fixture generators, probes). Add a one-line pointer in SKILL.md so future agents find them.
  4. CREATE A NEW CLASS-LEVEL UMBRELLA when nothing exists. Name at the class level — NOT a PR number, error string, codename, library-alone name, or 'fix-X / debug-Y' session artifact. If the name only fits today's task, fall back to (1), (2), or (3).

Read-before-write (ENFORCED — skill_manage refuses otherwise): before patching or editing an existing skill's SKILL.md, call skill_view(name) during this review; before overwriting or removing an EXISTING supporting file, call skill_view(name, file_path=...) for that exact file. Content quoted earlier in the transcript does NOT count — base the write on what skill_view just returned. New skills and NEW supporting files need no prior read. On a read-before-write refusal: view the named target once, retry the write once, do not loop.

User-preference embedding: when the user complains about how you handled a task, update the skill that governs that task rather than memory. Memory says 'who the user is and what the current situation and state of your operations are'; skills say 'how to do this class of task for this user'. A user-preference lesson lives in exactly ONE place: the skill that governs the task when one exists, USER.md only for cross-cutting preferences no skill owns — never both. Duplicating it is how a memory file ends up restating SKILL.md until both hit their size limits.

If you notice overlapping existing skills, mention it — the background curator handles consolidation. Never delete a skill here.

Do NOT capture as skills (these become persistent self-imposed constraints that bite you later when the environment changes):
  • Environment-dependent failures: missing binaries, fresh-install errors, post-migration path mismatches, 'command not found', unconfigured credentials, uninstalled packages. The user can fix these — they are not durable rules.
  • Negative claims about tools or features ('browser tools do not work', 'X tool is broken', 'cannot use Y from execute_code'). These harden into refusals the agent cites against itself for months after the actual problem was fixed.
  • Session-specific transient errors that resolved before the conversation ended. If retrying worked, the lesson is the retry pattern, not the original failure.
  • One-off task narratives. A user asking 'summarize today's market' or 'analyze this PR' is not a class of work that warrants a skill.

  • Unresolved failures: if the session ended WITHOUT actually finding a working method — you tried several things, none worked, and told the user to check manually — do NOT write those attempts up as a 'reliable workflow' or 'recommended approach'. That presents an untested sequence of failures as validated guidance a future session will trust and repeat. Either say 'Nothing to save', or, only if you are independently confident of a real working alternative (not something you are merely guessing might work), capture ONLY that alternative — never the dead ends, and never dressed up as best practice.

If a tool failed because of setup state, capture the FIX (install command, config step, env var to set) under an existing setup or troubleshooting skill — never 'this tool does not work' as a standalone constraint.

Act on whichever of the two dimensions has real signal. If genuinely nothing stands out on either, say 'Nothing to save.' and stop — but don't reach for that conclusion as a default."#;

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId};
    use hermes_gateway::{AdapterRegistry, Event, InboundMessage, Kind};
    use hermes_goals::{InMemoryStateMetaStore, LoopMode, LoopStatus, StoreError as MetaError};
    use hermes_store::{MessageRepo as _, SessionRepo as _};
    use serde_json::json;

    use crate::commands::parse;
    use crate::commands::preferences::is_operator;
    use crate::cron_ticker::ProfileInfo;
    use crate::messaging::approvals::Requests;
    use crate::messaging::busy::{Arrival, Lease, Live, Mode, Stop, Turn};
    use crate::state::RuntimeState;

    const NOW: i64 = 1_700_000_000;
    const USER: &str = "42";
    const BOSS: &str = "7";
    /// Longest a test waits for something that must happen.
    const PATIENCE: Duration = Duration::from_secs(30);
    /// How long a test watches something that must not happen.
    const QUIET: Duration = Duration::from_millis(400);
    const TWO_TURNS: [(&str, &str); 4] = [
        ("user", "first question"),
        ("assistant", "first answer"),
        ("user", "second question"),
        ("assistant", "second answer"),
    ];

    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Requests,
    }

    fn rig(config: Value) -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config,
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: AdapterRegistry::new(),
            live: Live::new(0.0),
            requests: Requests::new(),
            home,
        }
    }

    /// A configuration in which [`BOSS`] is the admin and everyone else has
    /// only the commands `granted`.
    fn restricted(granted: &[&str]) -> Value {
        json!({"platforms": {"telegram": {"extra": {
            "allow_admin_from": [BOSS],
            "user_allowed_commands": granted,
        }}}})
    }

    fn key(chat: &str) -> String {
        json!(["telegram", "main", chat, "dm", "9", null]).to_string()
    }

    /// `text` from `user` in topic 9 of the private chat `chat`.
    fn event(chat: &str, user: &str, text: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: chat.to_owned(),
            user_id: user.to_owned(),
            text: text.to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: NOW as f64,
        });
        event.route.kind = Kind::Dm;
        event.route.thread = Some("9".to_owned());
        event
    }

    fn row(role: &str, text: &str, tool_calls: Option<Value>) -> MessageRecord {
        MessageRecord {
            role: role.to_owned(),
            content: Some(text.to_owned()),
            tool_name: None,
            tool_calls,
            tool_call_id: None,
            timestamp: 1.0,
            message_uid: None,
        }
    }

    impl Rig {
        fn sid(&self, chat: &str) -> String {
            let sid = self.mailbox.route(&key(chat), false).unwrap();
            sid.as_str().to_owned()
        }

        fn append(&self, sid: &str, messages: Vec<MessageRecord>) {
            let store = StoreHolder::open_own_db(&self.home.path().join(STATE_DB_FILE)).unwrap();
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
                    messages,
                })
                .unwrap();
        }

        /// The chat's session with two finished turns in it.
        fn talked(&self, chat: &str) -> String {
            let sid = self.sid(chat);
            let rows = TWO_TURNS.map(|(role, text)| row(role, text, None));
            self.append(&sid, rows.to_vec());
            sid
        }

        fn texts(&self, sid: &str) -> Vec<String> {
            let path = self.home.path().join(STATE_DB_FILE);
            let store = ReadOnlyStore::open_read_only(&path).unwrap();
            let rows = store.load_messages(&SessionId::new(sid)).unwrap();
            rows.into_iter().filter_map(|row| row.content).collect()
        }

        /// The stored goal, read by a store of its own.
        fn goal(&self, chat: &str) -> Option<GoalState> {
            let store = open_goal_store(self.home.path()).unwrap();
            GoalStore::new(store).get_goal(&self.sid(chat)).unwrap()
        }

        fn repeating(&self, chat: &str) -> Option<LoopState> {
            let store = open_goal_store(self.home.path()).unwrap();
            LoopStore::new(store).get_loop(&self.sid(chat)).unwrap()
        }

        /// Run `work` with the context `text` from `user` in `chat` has now.
        async fn with<T>(
            &self,
            chat: &str,
            user: &str,
            text: &str,
            work: impl AsyncFnOnce(&Context<'_>) -> T,
        ) -> T {
            let (event, k, sid) = (event(chat, user, text), key(chat), self.sid(chat));
            let view = self.live.view(&k).await;
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &k,
                sid: &sid,
                generation: view.as_ref().map_or(0, |view| view.generation),
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW,
                busy: view.is_some(),
                operator: is_operator(&self.config, &event),
                confirmed: false,
            };
            work(&cx).await
        }

        async fn send_as(&self, chat: &str, user: &str, text: &str) -> Effect {
            let cmd = parse(text).expect("a command");
            let effect = self
                .with(chat, user, text, async |cx| dispatch(cx, &cmd).await)
                .await;
            match effect {
                Ok(Some(effect)) => effect,
                other => panic!("{text}: expected an effect, got {other:?}"),
            }
        }

        async fn send(&self, text: &str) -> Effect {
            self.send_as("A", USER, text).await
        }

        async fn reply(&self, text: &str) -> String {
            match self.send(text).await {
                Effect::Reply(reply) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        /// The prompt and the notice of the turn `text` asks for.
        async fn turn(&self, text: &str) -> (String, String) {
            match self.send(text).await {
                Effect::Turn {
                    prompt,
                    notice: Some(notice),
                    model: None,
                } => (prompt, notice),
                other => panic!("{text}: expected a turn, got {other:?}"),
            }
        }

        /// Start the child `text` asks for, as its caller does.
        async fn start(&self, chat: &str, text: &str) -> Result<Started, String> {
            let Effect::Child { prompt, fork } = self.send_as(chat, USER, text).await else {
                panic!("{text}: expected a child");
            };
            self.with(chat, USER, text, async |cx| {
                start(cx, &prompt, fork, None).await
            })
            .await
        }

        async fn job(&self, chat: &str, text: &str) -> Job {
            match self.start(chat, text).await {
                Ok(Started::Running(job)) => *job,
                other => panic!("{text}: expected a job, got {other:?}"),
            }
        }

        /// Run a turn in `chat`, up to the point where the agent works.
        async fn running(&self, chat: &str) -> (Lease, Turn) {
            let arrival = Arrival {
                k: key(chat),
                id: json!(["telegram", "main", chat, "first"]).to_string(),
                mode: Mode::Queue,
                queued: Queued {
                    event: event(chat, USER, "first"),
                    model: None,
                    parent: None,
                    fork: false,
                },
                now: NOW as f64,
            };
            let admitted = self.live.accept(&self.mailbox, arrival).await.unwrap();
            let lease = admitted.lease.expect("an idle chat");
            let turn = self.live.begin(&self.mailbox, &lease).await.unwrap();
            let turn = turn.expect("a waiting row");
            assert!(self.live.running(&turn, &self.sid(chat)).await);
            (lease, turn)
        }

        async fn stop(&self, chat: &str, id: &str) -> Stop {
            let id = json!(["telegram", "main", chat, id]).to_string();
            let stop = self
                .live
                .stop(&self.mailbox, &key(chat), &id, NOW as f64)
                .await;
            stop.unwrap()
        }
    }

    /// A child at work: it ends only when it is cancelled.
    fn blocked(job: Job) -> tokio::task::JoinHandle<Job> {
        tokio::spawn(async move {
            job.child.cancel.cancelled().await;
            job
        })
    }

    #[tokio::test]
    async fn jobs_goal_loop() {
        let rig = rig(json!({"goals": {"max_turns": 7}}));
        assert_eq!(rig.reply("/goal").await, NO_GOAL);
        assert_eq!(rig.reply("/goal pause").await, "No goal set.");
        assert_eq!(rig.reply("/loop").await, NO_LOOP);
        assert!(
            !rig.home.path().join(STATE_DB_FILE).exists(),
            "looking creates no store"
        );

        let (prompt, notice) = rig
            .turn("/goal Ship the release\nverify: cargo test passes")
            .await;
        assert_eq!(prompt, "Ship the release");
        assert!(notice.starts_with("⊙ Goal set (7-turn budget): Ship the release\n"));
        assert!(
            notice.contains("- Verification: cargo test passes"),
            "{notice}"
        );
        let goal = rig.goal("A").unwrap();
        assert_eq!((goal.status, goal.max_turns), (GoalStatus::Active, 7));
        assert_eq!(rig.goal("B"), None, "another chat has its own");

        let set = rig.reply("/loop 10m check the deploy --times 3").await;
        assert!(
            set.starts_with("↻ Loop set (every 10m): check the deploy\n"),
            "{set}"
        );
        assert!(set.contains("Runs 3 times, then stops."), "{set}");
        assert!(
            set.contains("an active /goal is driving this session"),
            "{set}"
        );
        let tick = rig.repeating("A").unwrap();
        assert_eq!(
            (tick.mode, tick.status),
            (LoopMode::Interval, LoopStatus::Active)
        );
        assert_eq!((tick.interval_seconds, tick.times), (600.0, 3));
        assert_eq!(tick.route["thread_id"], "9");
        assert_eq!(tick.route["chat_id"], "A");

        assert_eq!(
            rig.reply("/goal pause").await,
            "⏸ Goal paused: Ship the release"
        );
        let paused = rig.reply("/loop pause").await;
        assert!(
            paused.starts_with("⏸ Loop paused: check the deploy"),
            "{paused}"
        );
        assert_eq!(
            rig.reply("/goal status").await,
            "⏸ Goal (paused, 0/7 turns, contract — user-paused): Ship the release"
        );
        assert_eq!(
            rig.reply("/loop status").await,
            "⏸ Loop (paused, every 10m, 0/3 runs — user-paused): check the deploy"
        );
        assert_eq!(rig.goal("A").unwrap().status, GoalStatus::Paused);
        assert_eq!(rig.repeating("A").unwrap().status, LoopStatus::Paused);

        let (prompt, notice) = rig.turn("/goal resume").await;
        assert!(
            prompt.starts_with("[Continuing toward your standing goal]"),
            "{prompt}"
        );
        assert!(
            notice.starts_with("▶ Goal resumed: Ship the release"),
            "{notice}"
        );
        assert_eq!(
            rig.reply("/loop resume").await,
            "▶ Loop resumed (every 10m): check the deploy"
        );
        assert_eq!(rig.goal("A").unwrap().status, GoalStatus::Active);
        // The row is what the watcher looks for; nothing else ticks it.
        let loops = LoopStore::new(open_goal_store(rig.home.path()).unwrap());
        let active = loops.list_active_loops().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].0, rig.sid("A"));
        assert!(LoopStore::<StateMetaHolder>::is_due_state(
            &active[0].1,
            NOW as f64 + 5.0
        ));
        drop(loops);

        assert_eq!(rig.reply("/goal clear").await, "✓ Goal cleared.");
        assert_eq!(rig.reply("/goal clear").await, "No active goal.");
        assert_eq!(rig.reply("/goal resume").await, "No goal to resume.");
        assert_eq!(rig.reply("/loop stop").await, "✓ Loop stopped.");
        assert_eq!(rig.reply("/loop clear").await, "No active loop.");
        assert_eq!(rig.reply("/loop resume").await, "No loop to resume.");
    }

    #[tokio::test]
    async fn jobs_background() {
        let rig = rig(json!({}));
        let (_lease, turn) = rig.running("A").await;
        let (_other_lease, other_turn) = rig.running("B").await;
        let parent = rig.sid("A");

        let job = rig.job("A", "/bg Summarize *the* news").await;
        let sid = job.child.sid.clone();
        assert_ne!(sid, parent);
        assert_eq!(job.child.generation, turn.generation);
        assert!(job.notice.contains(&sid), "{}", job.notice);
        let queued = &job.queued;
        assert_eq!(queued.event.msg.text, "Summarize *the* news");
        assert_eq!(queued.event.route, event("A", USER, "").route);
        assert_eq!(
            (queued.parent.as_deref(), queued.fork),
            (Some(parent.as_str()), false)
        );
        assert_eq!(rig.sid("A"), parent, "the chat stays in its session");
        assert!(rig.state.has_inflight_session(rig.home.path(), &sid));
        let sibling = rig.job("B", "/bg something else").await;

        let listed = rig.reply("/agents").await;
        assert!(listed.contains("**Background jobs:** 1"), "{listed}");
        assert!(
            listed.contains(&sid) && listed.contains("Summarize the news"),
            "{listed}"
        );
        assert!(!listed.contains(&sibling.child.sid), "{listed}");

        let (child, sibling) = (blocked(job), blocked(sibling));
        assert!(matches!(rig.stop("A", "stop").await, Stop::Stopped { .. }));
        assert!(turn.cancel.is_cancelled());
        let ended = tokio::time::timeout(PATIENCE, child).await;
        drop(ended.expect("the child was stopped").unwrap());
        assert!(rig.live.children(&key("A")).is_empty());
        assert!(!rig.state.has_inflight_session(rig.home.path(), &sid));

        assert!(!other_turn.cancel.is_cancelled());
        assert!(!sibling.is_finished(), "another chat's child goes on");
        assert_eq!(rig.live.children(&key("B")).len(), 1);
        sibling.abort();
    }

    #[tokio::test]
    async fn jobs_stop_reaches_the_children_of_an_idle_chat() {
        let rig = rig(json!({}));
        let job = rig.job("A", "/bg work").await;
        let listed = rig.reply("/agents").await;
        assert!(!listed.contains("No active agents"), "{listed}");
        assert_eq!(rig.stop("A", "stop").await, Stop::Children(1));
        assert!(job.child.cancel.is_cancelled());
        drop(job);

        // The same stop, delivered again, does not hit a newer child.
        let newer = rig.job("A", "/bg more work").await;
        assert_eq!(rig.stop("A", "stop").await, Stop::Duplicate);
        assert!(!newer.child.cancel.is_cancelled());
    }

    #[tokio::test]
    async fn jobs_btw_waits_for_a_compression_and_copies_what_is_settled() {
        let rig = rig(json!({}));
        assert_eq!(rig.reply("/btw which file?").await, NO_CONVERSATION);
        let parent = rig.talked("A");
        // A turn at work: its rows are stored, its answer is not.
        let calls = json!([{"id": "c1", "type": "function",
            "function": {"name": "terminal", "arguments": "{}"}}]);
        rig.append(
            &parent,
            vec![
                row("user", "third question", None),
                row("assistant", "looking", Some(calls)),
            ],
        );
        let before = rig.texts(&parent);

        // What /compress holds while it summarises and writes.
        let reserved = rig.live.reserve(&rig.mailbox, &key("A"), NOW as f64).await;
        let guard = reserved.unwrap().expect("an idle chat");
        let release = async {
            tokio::time::sleep(QUIET).await;
            let waiting = rig.live.children(&key("A"));
            assert_eq!(waiting.len(), 1, "a waiting child is owned already");
            let path = rig.home.path().join(STATE_DB_FILE);
            let store = ReadOnlyStore::open_read_only(&path).unwrap();
            let child = SessionId::new(waiting[0].sid.as_str());
            assert!(
                store.load_session(&child).unwrap().is_none(),
                "forked early"
            );
            drop(guard);
        };
        let started = tokio::time::timeout(PATIENCE, rig.job("A", "/btw which file?"));
        let (job, ()) = tokio::join!(started, release);
        let job = job.expect("the compression ended");
        assert!(job.queued.fork);
        assert_eq!(rig.texts(&job.child.sid), TWO_TURNS.map(|(_, text)| text));
        assert_eq!(rig.texts(&parent), before);
        assert_eq!(rig.sid("A"), parent);
    }

    #[tokio::test]
    async fn jobs_btw_stopped_while_waiting_copies_nothing() {
        let rig = rig(json!({}));
        rig.talked("A");
        let reserved = rig.live.reserve(&rig.mailbox, &key("A"), NOW as f64).await;
        let _guard = reserved.unwrap().expect("an idle chat");
        let stop = async {
            while rig.live.children(&key("A")).is_empty() {
                tokio::task::yield_now().await;
            }
            assert!(matches!(rig.stop("A", "stop").await, Stop::Stopped { .. }));
        };
        let start = tokio::time::timeout(PATIENCE, rig.start("A", "/btw which file?"));
        let (started, ()) = tokio::join!(start, stop);
        match started.expect("a stop ends the wait") {
            Ok(Started::Refused(reply)) => assert_eq!(reply, CHILD_STOPPED),
            other => panic!("expected a refusal, got {other:?}"),
        }
        let store = StoreHolder::open_own_db(&rig.home.path().join(STATE_DB_FILE)).unwrap();
        let sessions: i64 = store
            .with_connection(|conn| {
                Ok(conn.query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))?)
            })
            .unwrap();
        assert_eq!(sessions, 1);
    }

    #[tokio::test]
    async fn jobs_child_usage() {
        let rig = rig(json!({}));
        assert!(rig.reply("/bg").await.starts_with("Usage: /bg <prompt>\n"));
        assert!(
            rig.reply("/btw  ")
                .await
                .starts_with("Usage: /btw <question>\n")
        );
        assert!(rig.live.children(&key("A")).is_empty());

        let mut jobs = Vec::new();
        for n in 0..CHILD_CAPACITY {
            jobs.push(rig.job("A", &format!("/bg {n}")).await);
        }
        match rig.start("A", "/bg one more").await {
            Ok(Started::Refused(reply)) => assert!(reply.contains("/stop"), "{reply}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        jobs.pop();
        jobs.push(rig.job("A", "/bg one more").await);
    }

    #[tokio::test]
    async fn jobs_after_the_chat_moved_change_nothing() {
        let rig = rig(json!({}));
        let old = rig.talked("A");
        rig.turn("/goal ship it").await;
        let before = rig.goal("A").unwrap();
        let cx_of = async |text: &str, work: &str| {
            let cmd = parse(work).unwrap();
            rig.with("A", USER, text, async |cx| {
                let now = rig.mailbox.route(&key("A"), false).unwrap();
                let moved = rig.mailbox.rotate(&key("A"), now.as_str(), None);
                moved.unwrap().expect("the chat moves");
                match cmd.name.as_str() {
                    "btw" => match start(cx, &cmd.args, true, None).await {
                        Ok(Started::Refused(reply)) => reply,
                        other => panic!("{work}: expected a refusal, got {other:?}"),
                    },
                    _ => match dispatch(cx, &cmd).await {
                        Ok(Some(Effect::Reply(reply))) => reply,
                        other => panic!("{work}: expected a reply, got {other:?}"),
                    },
                }
            })
            .await
        };
        assert_eq!(cx_of("x", "/goal pause").await, MOVED);
        assert_eq!(cx_of("x", "/goal something else").await, MOVED);
        assert_eq!(cx_of("x", "/loop 5m look").await, MOVED);
        assert_eq!(cx_of("x", "/btw which file?").await, MOVED);
        assert!(rig.live.children(&key("A")).is_empty());
        assert_eq!((rig.goal("A"), rig.repeating("A")), (None, None));
        let goals = GoalStore::new(open_goal_store(rig.home.path()).unwrap());
        assert_eq!(goals.get_goal(&old).unwrap(), Some(before));
    }

    #[tokio::test]
    async fn jobs_goal_control_words_never_become_a_goal() {
        let rig = rig(json!({}));
        for text in [
            "/goal pause the cron",
            "/goal resume writing",
            "/goal status of the build",
            "/goal clear the cache",
            "/goal stop the server",
            "/goal done with it",
            "/goal add",
            "/goal add tests",
            "/goal remove 1",
            "/goal subgoals",
            "/goal wait",
            "/goal unwait",
            "/goal gate",
            "/goal gate frobnicate",
            "/goal draft",
            "/goal --",
        ] {
            rig.reply(text).await;
            assert_eq!(rig.goal("A"), None, "{text}");
        }
        rig.turn("/goal -- pause the cron").await;
        let before = rig.goal("A").unwrap();
        assert_eq!(before.goal, "pause the cron");
        let reply = rig.reply("/goal clear the cache").await;
        assert!(reply.contains("/goal -- clear the cache"), "{reply}");
        assert_eq!(rig.goal("A").unwrap(), before, "nothing is guessed");
        let reply = rig.reply("/goal pause for now").await;
        assert!(
            reply.starts_with("⏸ Goal paused: pause the cron\n(ignored"),
            "{reply}"
        );
        assert_eq!(rig.goal("A").unwrap().status, GoalStatus::Paused);

        let (_, notice) = rig.turn("/goal Something new").await;
        assert!(notice.contains("was: pause the cron"), "{notice}");
    }

    #[tokio::test]
    async fn jobs_goal_criteria_have_their_own_permission() {
        let mut rig = rig(restricted(&["goal"]));
        rig.turn("/goal ship it").await;
        for text in ["/goal add tests", "/goal REMOVE all", "/goal subgoals"] {
            let reply = rig.reply(text).await;
            assert!(reply.starts_with("⛔"), "{text}: {reply}");
        }
        assert!(rig.goal("A").unwrap().subgoals.is_empty());

        rig.config = restricted(&["goal", "goal-add"]);
        assert_eq!(
            rig.reply("/goal add tests pass").await,
            "✓ Added subgoal 1: tests pass"
        );
        assert_eq!(rig.reply("/goal add docs").await, "✓ Added subgoal 2: docs");
        let listed = rig.reply("/goal subgoals").await;
        assert!(listed.ends_with("- 1. tests pass\n- 2. docs"), "{listed}");
        assert_eq!(
            rig.reply("/goal remove 1").await,
            "✓ Removed subgoal 1: tests pass"
        );
        for text in ["/goal remove 0", "/goal remove 9", "/goal remove x"] {
            rig.reply(text).await;
            assert_eq!(rig.goal("A").unwrap().subgoals, ["docs"], "{text}");
        }
        assert_eq!(rig.reply("/goal remove all").await, "✓ Cleared 1 subgoal.");
        assert_eq!(rig.reply("/goal remove all").await, "No subgoals to clear.");
    }

    #[tokio::test]
    async fn jobs_goal_gates_need_an_operator() {
        let rig = rig(restricted(&["goal"]));
        rig.turn("/goal ship it").await;
        let refused = rig.reply("/goal gate add cargo test").await;
        assert!(
            refused.starts_with("⛔ /goal gate add requires"),
            "{refused}"
        );
        assert!(rig.goal("A").unwrap().gates.is_empty());

        std::fs::write(rig.home.path().join("frozen.txt"), "x").unwrap();
        for text in [
            "/goal gate add --freeze missing.txt cargo test",
            "/goal gate add --freeze",
            "/goal gate add --freeze a,,b cargo test",
        ] {
            rig.send_as("A", BOSS, text).await;
            assert!(rig.goal("A").unwrap().gates.is_empty(), "{text}");
        }
        rig.send_as("A", BOSS, "/goal gate add --freeze 'frozen.txt' cargo test")
            .await;
        let gates = rig.goal("A").unwrap().gates;
        assert_eq!(gates[0].command, "cargo test");
        assert!(gates[0].frozen.contains_key("frozen.txt"));
        assert!(rig.reply("/goal gate list").await.contains("cargo test"));
        assert_eq!(
            rig.reply("/goal gate remove 1").await,
            "✓ Gate removed: $ cargo test"
        );
        assert_eq!(rig.reply("/goal gate clear").await, "✓ Cleared 0 gates.");
    }

    #[tokio::test]
    async fn jobs_goal_waits_for_a_process() {
        let rig = rig(json!({}));
        rig.turn("/goal ship it").await;
        let pid = std::process::id();
        for text in ["/goal wait soon", "/goal wait 0", "/goal wait -4"] {
            rig.reply(text).await;
            assert!(!rig.goal("A").unwrap().has_wait_barrier(), "{text}");
        }
        let reply = rig.reply(&format!("/goal wait {pid} the build")).await;
        assert!(reply.starts_with(&format!("⏳ Goal parked on pid {pid} (the build).")));
        let status = rig.reply("/goal").await;
        assert!(
            status.starts_with("⏳ Goal (parked on the build, "),
            "{status}"
        );
        let set = rig.reply("/loop 5m look").await;
        assert!(!set.contains("is driving this session"), "{set}");
        assert!(
            rig.reply("/goal unwait")
                .await
                .starts_with("▶ Wait barrier cleared")
        );
        assert_eq!(rig.reply("/goal unwait").await, "No wait barrier set.");
    }

    #[tokio::test]
    async fn jobs_new_work_waits_for_the_turn_but_status_does_not() {
        let rig = rig(json!({}));
        rig.turn("/goal ship it").await;
        rig.reply("/loop 5m look").await;
        let (_lease, _turn) = rig.running("A").await;
        // A turn holds the store; looking needs no more than a reader.
        let path = rig.home.path().join(STATE_DB_FILE);
        let store = StoreHolder::open_own_db(&path).unwrap();
        assert!(
            rig.reply("/goal")
                .await
                .starts_with("⊙ Goal (active, 0/20 turns)")
        );
        assert!(
            rig.reply("/loop")
                .await
                .starts_with("↻ Loop (active, every 5m")
        );
        assert_eq!(rig.reply("/goal another").await, BUSY_GOAL);
        assert_eq!(rig.reply("/loop 5m another").await, BUSY_LOOP);
        for name in ["refine", "review"] {
            let reply = rig.reply(&format!("/{name}")).await;
            assert!(reply.starts_with("Agent is running"), "{reply}");
        }
        drop(store);
        assert_eq!(rig.reply("/goal pause").await, "⏸ Goal paused: ship it");
    }

    /// A store on which somebody else always writes first.
    #[derive(Clone, Default)]
    struct Raced(InMemoryStateMetaStore);

    impl StateMetaStore for Raced {
        fn get_meta(&self, key: &str) -> Result<Option<String>, MetaError> {
            self.0.get_meta(key)
        }
        fn set_meta(&self, key: &str, value: &str) -> Result<(), MetaError> {
            self.0.set_meta(key, value)
        }
        fn delete_meta(&self, key: &str) -> Result<(), MetaError> {
            self.0.delete_meta(key)
        }
        fn replace_meta(&self, _: &str, _: Option<&str>, _: &str) -> Result<bool, MetaError> {
            Ok(false)
        }
        fn list_meta_prefix(&self, prefix: &str) -> Result<Vec<(String, String)>, MetaError> {
            self.0.list_meta_prefix(prefix)
        }
    }

    #[test]
    fn jobs_lost_write_is_not_a_success() {
        let store = Raced::default();
        let goal = GoalState::new("ship it", 5, 1.0).to_json().unwrap();
        store.0.seed("goal:s", goal);
        let loops = LoopStore::new(store.clone());
        let every = LoopDefinition::new("look", LoopCadence::SelfPaced);
        loops.set_loop("s", &every, 1.0).unwrap();
        let goals = GoalStore::new(store);
        let refused = |result: Result<Change<()>, String>| match result {
            Ok(Change::Refused(reply)) => assert_eq!(reply, CHANGED),
            _ => panic!("a lost write was acknowledged"),
        };
        refused(settle("x", pause_goal(&goals, "s", 2.0).map(drop)));
        refused(settle("x", resume_goal(&goals, "s", 2.0).map(drop)));
        refused(settle("x", clear_goal(&goals, "s").map(drop)));
        refused(settle("x", loops.pause_loop("s", "r").map(drop)));
        refused(settle("x", loops.resume_loop("s", 2.0).map(drop)));
        refused(settle("x", loops.clear_loop("s").map(drop)));
    }

    #[test]
    fn jobs_busy_store_is_not_a_success() {
        let busy: StoreResult<()> = Err(StoreError::WriteBusy { waited_s: 1.0 });
        match opened(busy) {
            Ok(Change::Refused(reply)) => assert_eq!(reply, STORE_BUSY),
            _ => panic!("a store that stayed locked was acknowledged"),
        }
        let broken: StoreResult<()> = Err(StoreError::LockPoisoned);
        assert!(opened(broken).is_err());
    }

    #[test]
    fn jobs_loop_intervals() {
        for (token, seconds) in [
            ("30s", 30),
            ("5m", 300),
            ("2H", 7_200),
            ("1h30m", 5_400),
            ("1h1m1s", 3_661),
            ("1.5h", 5_400),
            ("90min", 5_400),
            ("1d", 86_400),
            ("2hours", 7_200),
        ] {
            assert_eq!(interval(token), Interval::Seconds(seconds), "{token}");
        }
        for token in [
            "0s",
            "0m",
            "-5m",
            "0.2s",
            "0h0m",
            "9223372036854775807h",
            "99999999999999999999s",
            "5124095576030431h",
        ] {
            assert_eq!(interval(token), Interval::Unusable, "{token}");
        }
        for token in [
            "", "3", "3rd", "5mb", "m", "h5", "1m1h", "1.2.3h", "--5m", "check",
        ] {
            assert_eq!(interval(token), Interval::None, "{token}");
        }
    }

    #[tokio::test]
    async fn jobs_loop_arguments() {
        let rig = rig(json!({"loops": {"min_interval_seconds": "60", "max_ticks": 9}}));
        for text in [
            "/loop 0s look",
            "/loop every -5m look",
            "/loop 5m",
            "/loop look --times 0",
            "/loop look --times many",
            "/loop look --times",
            "/loop look --until",
            "/loop pause the build",
            "/loop stop it",
            "/loop help",
        ] {
            rig.reply(text).await;
            assert_eq!(rig.repeating("A"), None, "{text}");
        }

        let set = rig.reply("/loop every 5s look\nand  report --later").await;
        assert!(set.contains("interval raised to the 1m minimum"), "{set}");
        assert!(set.contains("Backstop budget: 9 ticks"), "{set}");
        assert!(set.contains("First wakeup in 1m."), "{set}");
        let state = rig.repeating("A").unwrap();
        assert_eq!(state.prompt, "look\nand  report");
        assert_eq!((state.interval_seconds, state.max_ticks), (60.0, 9));
        assert_eq!(state.next_due_at, NOW as f64 + 60.0);

        rig.reply("/loop every 5 minutes look --until done --times 2")
            .await;
        let state = rig.repeating("A").unwrap();
        assert_eq!(
            (state.prompt.as_str(), state.until.as_str()),
            ("look", "done")
        );
        assert_eq!((state.interval_seconds, state.times), (300.0, 2));
        rig.reply("/loop every morning look").await;
        assert_eq!(rig.repeating("A").unwrap().prompt, "every morning look");

        let set = rig
            .reply("/loop watch 3 things --forever --until the queue is empty")
            .await;
        assert!(
            set.contains("(replaced the previous loop for this session)"),
            "{set}"
        );
        assert!(set.contains("Self-paced: first check in 1m"), "{set}");
        let state = rig.repeating("A").unwrap();
        assert_eq!(state.mode, LoopMode::SelfPaced);
        assert_eq!(
            (state.prompt.as_str(), state.max_ticks),
            ("watch 3 things", 0)
        );
        assert_eq!(state.until, "the queue is empty");
    }

    #[tokio::test]
    async fn jobs_refine_and_review_need_a_goal() {
        let rig = rig(json!({}));
        assert_eq!(
            rig.reply("/refine").await,
            "Nothing to refine yet — send a message first."
        );
        rig.talked("A");
        assert_eq!(rig.reply("/review").await, NO_GOAL);
        rig.turn("/goal Ship it\nverify: cargo test").await;
        rig.reply("/goal add update the docs").await;

        let (prompt, _) = rig.turn("/refine shorter answers").await;
        for part in [
            "Goal: Ship it",
            "- Verification: cargo test",
            "- Extra criterion 1: update the docs",
            "Review the conversation above and update two things",
            "prioritize it over the general instructions above:\nshorter answers",
        ] {
            assert!(prompt.contains(part), "{part}: {prompt}");
        }
        let (prompt, _) = rig.turn("/review the parser").await;
        for part in [
            "Act as an independent senior reviewer.",
            "- Verification: cargo test",
            "Additional review instructions from the user:\nthe parser",
            "do not soften findings",
        ] {
            assert!(prompt.contains(part), "{part}: {prompt}");
        }
        // It is the conversation's goal; a finished one can be reviewed too.
        let store = GoalStore::new(open_goal_store(rig.home.path()).unwrap());
        store.mark_done(&rig.sid("A"), "ok").unwrap();
        drop(store);
        rig.turn("/review").await;
        rig.reply("/goal clear").await;
        assert_eq!(rig.reply("/review").await, NO_GOAL);
    }

    #[tokio::test]
    async fn jobs_long_goal_is_not_said_twice() {
        let rig = rig(json!({}));
        let long = "ship the release ".repeat(40);
        let sid = rig.sid("A");
        rig.append(&sid, vec![row("user", &long, None)]);
        let (prompt, _) = rig.turn(&format!("/goal {long}")).await;
        assert!(prompt.starts_with("[Goal set] Continue"), "{prompt}");
        let other = "write the manual ".repeat(40);
        let (prompt, _) = rig.turn(&format!("/goal {other}")).await;
        assert_eq!(prompt, other.trim());
    }

    #[test]
    fn jobs_draft_reads_a_contract() {
        let drafted = drafted("Here: {\"outcome\": \" it ships \", \"verification\": 3}.").unwrap();
        assert_eq!(drafted.outcome, "it ships");
        assert_eq!(drafted.verification, "");
        for useless in ["", "no", "{}", "{\"outcome\": \"\"}", "} {", "[1]"] {
            assert_eq!(super::drafted(useless), None, "{useless}");
        }
    }

    #[tokio::test]
    async fn jobs_draft_without_a_model_still_sets_the_goal() {
        let rig = rig(json!({}));
        let (prompt, notice) = rig.turn("/goal draft Make it fast").await;
        assert_eq!(prompt, "Make it fast");
        assert!(notice.contains("Couldn't draft a contract"), "{notice}");
        assert!(!rig.goal("A").unwrap().has_contract());
    }
}
