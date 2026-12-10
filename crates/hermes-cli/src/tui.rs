//! Embedded full-screen terminal chat client (`hermes-agent tui`).
//!
//! The pure [`App`] reducer (`handle_key` -> [`Action`]) is separated
//! from terminal IO so the editing/scroll/submit logic is unit-testable
//! headless. Terminal IO runs a crossterm key-reader on a blocking
//! thread feeding an async loop (same pattern as the reedline REPL:
//! blocking terminal reads never run on a runtime worker), and each
//! submitted turn runs on a spawned tokio task calling the existing
//! in-process `run_one_turn` path. The Agent/Transport API is
//! turn-final (a whole `Vec<NormalizedEvent>` is collected before any
//! tool dispatch and there is no observer hook), so the UI shows a
//! working status while a turn runs, then appends the final reply;
//! a failed turn appends an error line. Nothing here panics on IO or
//! turn errors.
//!
//! Rendering mirrors the Python classic TUI startup screen
//! (`hermes_cli/banner.py` + status-bar mixin): logo block, the
//! bordered session panel with caduceus hero and real tool/skills
//! groups, welcome/tip lines, then a role-gutter transcript with
//! markdown-lite assistant text, a borderless composer bracketed
//! by rules, and the `☤ model · ctx … · ⏲ …` status bar. The
//! renderer interprets the stored `You:`/`Assistant:`/`Error:`/
//! `System:`/`Plain:` lines (plus the banner sentinel) into
//! styled, wrapped rows.

use std::fmt;
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use tokio::sync::mpsc;

use super::ChatContext;

/// Python Ink TUI dark palette (research spec section 1), mapped
/// to ratatui `Color::Rgb`. `#[allow(dead_code)]` keeps the full
/// token set for parity features this turn-final engine does not
/// reach yet (completion popup, selection, syntax lexer tiers).
#[allow(dead_code)]
mod theme {
    use ratatui::style::Color;

    pub const PRIMARY: Color = Color::Rgb(0xFF, 0xD7, 0x00);
    pub const ACCENT: Color = Color::Rgb(0xFF, 0xBF, 0x00);
    pub const BORDER: Color = Color::Rgb(0xCD, 0x7F, 0x32);
    pub const TEXT: Color = Color::Rgb(0xFF, 0xF8, 0xDC);
    pub const MUTED: Color = Color::Rgb(0xCA, 0x9E, 0x1D);
    pub const LABEL: Color = Color::Rgb(0xD7, 0xA8, 0x1D);
    pub const OK: Color = Color::Rgb(0x4C, 0xAF, 0x50);
    pub const ERROR: Color = Color::Rgb(0xEF, 0x53, 0x50);
    pub const WARN: Color = Color::Rgb(0xFF, 0xA7, 0x26);
    pub const TOOL: Color = Color::Rgb(0xFF, 0xBF, 0x00);
    pub const THINKING: Color = Color::Rgb(0xCA, 0x9E, 0x1D);
    pub const PROMPT: Color = Color::Rgb(0xFF, 0xF8, 0xDC);
    pub const SESSION_LABEL: Color = Color::Rgb(0xCA, 0x9E, 0x1D);
    pub const SESSION_BORDER: Color = Color::Rgb(0xCA, 0x9E, 0x1D);
    pub const STATUS_FG: Color = Color::Rgb(0xC0, 0xC0, 0xC0);
    pub const STATUS_GOOD: Color = Color::Rgb(0x8F, 0xBC, 0x8F);
    pub const STATUS_WARN: Color = Color::Rgb(0xFF, 0xD7, 0x00);
    pub const STATUS_BAD: Color = Color::Rgb(0xFF, 0x8C, 0x00);
    pub const STATUS_CRITICAL: Color = Color::Rgb(0xFF, 0x6B, 0x6B);
    pub const COMPLETION_BG: Color = Color::Rgb(0x1A, 0x1A, 0x2E);
    pub const COMPLETION_CURRENT_BG: Color = Color::Rgb(0x33, 0x33, 0x55);
    pub const SELECTION_BG: Color = Color::Rgb(0x3A, 0x3A, 0x55);
    pub const SYNTAX_STRING: Color = Color::Rgb(0xFF, 0xBF, 0x00);
    pub const SYNTAX_NUMBER: Color = Color::Rgb(0xFF, 0xF8, 0xDC);
    pub const SYNTAX_KEYWORD: Color = Color::Rgb(0xCD, 0x7F, 0x32);
    pub const SYNTAX_COMMENT: Color = Color::Rgb(0xCA, 0x9E, 0x1D);
    pub const SHELL_DOLLAR: Color = Color::Rgb(0x4D, 0xAB, 0xF7);
    pub const DIFF_ADDED: Color = Color::Rgb(0xDC, 0xFF, 0xDC);
    pub const DIFF_REMOVED: Color = Color::Rgb(0xFF, 0xDC, 0xDC);
    pub const DIFF_ADDED_WORD: Color = Color::Rgb(0x24, 0x8A, 0x3D);
    pub const DIFF_REMOVED_WORD: Color = Color::Rgb(0xCF, 0x22, 0x2E);
    /// Classic banner dim (`banner.py` default `#B8860B`).
    pub const BANNER_DIM: Color = Color::Rgb(0xB8, 0x86, 0x0B);
    /// Classic banner session line (`banner.py` `session_border`).
    pub const SESSION_TEXT: Color = Color::Rgb(0x8B, 0x86, 0x82);
}

use theme::*;

/// Stored as the first transcript line at startup. The renderer
/// expands it into the width-tiered banner plus session panel, so
/// the banner scrolls away naturally and `Ctrl+L` clear behaves
/// exactly as before (the sentinel line is cleared with the rest).
const BANNER_LINE: &str = "\u{1}hermes-banner";

/// Exact Python `LOGO_ART` (6 rows, width 101); row colors are
/// PRIMARY, PRIMARY, ACCENT, ACCENT, BORDER, BORDER.
const LOGO_ART: [&str; 6] = [
    "██╗  ██╗███████╗██████╗ ███╗   ███╗███████╗███████╗       █████╗  ██████╗ ███████╗███╗   ██╗████████╗",
    "██║  ██║██╔════╝██╔══██╗████╗ ████║██╔════╝██╔════╝      ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝",
    "███████║█████╗  ██████╔╝██╔████╔██║█████╗  ███████╗█████╗███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   ",
    "██╔══██║██╔══╝  ██╔══██╗██║╚██╔╝██║██╔══╝  ╚════██║╚════╝██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   ",
    "██║  ██║███████╗██║  ██║██║ ╚═╝ ██║███████╗███████║      ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   ",
    "╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝╚══════╝      ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   ",
];
const LOGO_ROW_COLORS: [Color; 6] = [PRIMARY, PRIMARY, ACCENT, ACCENT, BORDER, BORDER];

/// Exact Python caduceus hero art (15 rows; `banner.py`
/// `HERMES_CADUCEUS`), left column of the startup panel.
const CADUCEUS_ART: [&str; 15] = [
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⡀⠀⣀⣀⠀⢀⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⢀⣠⣴⣾⣿⣿⣇⠸⣿⣿⠇⣸⣿⣿⣷⣦⣄⡀⠀⠀⠀⠀⠀⠀",
    "⠀⢀⣠⣴⣶⠿⠋⣩⡿⣿⡿⠻⣿⡇⢠⡄⢸⣿⠟⢿⣿⢿⣍⠙⠿⣶⣦⣄⡀⠀",
    "⠀⠀⠉⠉⠁⠶⠟⠋⠀⠉⠀⢀⣈⣁⡈⢁⣈⣁⡀⠀⠉⠀⠙⠻⠶⠈⠉⠉⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣴⣿⡿⠛⢁⡈⠛⢿⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠿⣿⣦⣤⣈⠁⢠⣴⣿⠿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠉⠻⢿⣿⣦⡉⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⢷⣦⣈⠛⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢠⣴⠦⠈⠙⠿⣦⡄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⣤⡈⠁⢤⣿⠇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠛⠷⠄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⠑⢶⣄⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣿⠁⢰⡆⠈⡿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠳⠈⣡⠞⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
];
const CADUCEUS_ROW_COLORS: [Color; 15] = [
    BORDER, BORDER, ACCENT, ACCENT, PRIMARY, PRIMARY, ACCENT, ACCENT, BORDER, BORDER, BANNER_DIM,
    BANNER_DIM, BANNER_DIM, BANNER_DIM, BANNER_DIM,
];
const CADUCEUS_WIDTH: usize = 30;

/// Startup lines under the panel (classic CLI welcome + tip).
const WELCOME_LINE: &str = "Welcome to Hermes Agent! Type your message or /help for commands.";
const TIP_LINE: &str =
    "✦ Tip: SOUL.md is the agent's primary identity file — customize it to shape behavior.";

/// Python FaceTicker default style: kaomoji faces rotating every
/// 2500ms (25 ticks at the 100ms cadence), verb rotating in step.
const KAOMOJI_FACES: [&str; 15] = [
    "(｡•́︿•̀｡)",
    "(◔_◔)",
    "(¬‿¬)",
    "( •_•)>⌐■-■",
    "(⌐■_■)",
    "(´･_･`)",
    "◉_◉",
    "(°ロ°)",
    "( ˘⌣˘)♡",
    "ヽ(>∀<☆)☆",
    "٩(๑❛┗❛๑)۶",
    "(⊙_⊙)",
    "(¬_¬)",
    "( ͡° ͜ʖ ͡°)",
    "ಠ_ಠ",
];
const TICK_MS: u64 = 100;
const VERBS: [&str; 15] = [
    "pondering",
    "contemplating",
    "musing",
    "cogitating",
    "ruminating",
    "deliberating",
    "mulling",
    "reflecting",
    "processing",
    "reasoning",
    "analyzing",
    "computing",
    "synthesizing",
    "formulating",
    "brainstorming",
];
/// Composer placeholders, rotating one step per submitted prompt;
/// the first (fresh-launch) entry matches the Python TUI.
const PLACEHOLDERS: [&str; 8] = [
    "Set a reminder or schedule a recurring task",
    "Ask me anything…",
    "Try \"explain this codebase\"",
    "Try \"write a test for…\"",
    "Try \"refactor the auth module\"",
    "Try \"/help\" for commands",
    "Try \"fix the lint errors\"",
    "Try \"how does the config loader work?\"",
];
const BUSY_PLACEHOLDER: &str = "Ctrl+C to interrupt…";
const DEFAULT_MODEL: &str = "gpt-4o-mini";

/// Lines scrolled per PageUp/PageDown press.
const SCROLL_PAGE: usize = 10;

/// What [`App::handle_key`] decided a key press means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Key handled (or ignored) with no externally visible effect.
    None,
    /// Submit this (non-empty, non-whitespace) input as a chat turn.
    Submit(String),
    /// Quit the TUI.
    Quit,
}

/// Pure chat-client state. `cursor` is a byte offset into `input`,
/// always on a char boundary. `scroll_offset` counts lines hidden
/// below the visible window: 0 pins the view to the latest lines.
pub struct App {
    profile_name: String,
    transcript: Vec<String>,
    input: String,
    cursor: usize,
    busy: bool,
    scroll_offset: usize,
    /// Spinner tick count, advanced by [`App::tick`] while busy.
    tick_count: u64,
    busy_since: Option<Instant>,
    created_at: Instant,
    model_name: String,
    /// Effective session id (`/new` and `/resume` rotate it); shown
    /// in the startup panel's Session line.
    session_id: String,
    /// Real registered tools grouped by toolset (banner panel).
    tools_by_toolset: Vec<(String, Vec<String>)>,
    /// Real skills on disk grouped by category (banner panel).
    skills_by_category: Vec<(String, Vec<String>)>,
    /// Model context window in tokens, when known.
    context_length: Option<usize>,
    /// Rough token estimate of the stored transcript after the
    /// last completed turn; `None` before the first turn.
    ctx_used: Option<usize>,
    /// Frozen duration of the last completed turn (`⏲` segment).
    last_turn_elapsed: Option<Duration>,
    /// When the last turn finished (idle-since `✓` segment).
    last_finished_at: Option<Instant>,
    /// Submitted prompts so far; drives placeholder rotation.
    prompt_count: usize,
}

impl App {
    pub fn new(profile_name: impl Into<String>) -> Self {
        Self {
            profile_name: profile_name.into(),
            transcript: Vec::new(),
            input: String::new(),
            cursor: 0,
            busy: false,
            scroll_offset: 0,
            tick_count: 0,
            busy_since: None,
            created_at: Instant::now(),
            model_name: std::env::var("HERMES_LLM_MODEL")
                .unwrap_or_else(|_| DEFAULT_MODEL.to_owned()),
            session_id: String::new(),
            tools_by_toolset: Vec::new(),
            skills_by_category: Vec::new(),
            context_length: None,
            ctx_used: None,
            last_turn_elapsed: None,
            last_finished_at: None,
            prompt_count: 0,
        }
    }

    /// Install the real banner data (tools, skills, session,
    /// context window) resolved at startup by the runner.
    pub fn set_banner_data(
        &mut self,
        tools_by_toolset: Vec<(String, Vec<String>)>,
        skills_by_category: Vec<(String, Vec<String>)>,
        session_id: String,
        context_length: Option<usize>,
    ) {
        self.tools_by_toolset = tools_by_toolset;
        self.skills_by_category = skills_by_category;
        self.session_id = session_id;
        self.context_length = context_length;
    }

    /// Advance the working-spinner animation by one tick (100ms
    /// of busy time in the live loop via `TICK_MS`).
    pub fn tick(&mut self) {
        self.tick_count = self.tick_count.wrapping_add(1);
    }

    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Current composer placeholder (rotates per submitted prompt).
    pub fn placeholder(&self) -> &str {
        PLACEHOLDERS[self.prompt_count % PLACEHOLDERS.len()]
    }

    pub fn busy_elapsed(&self) -> Option<Duration> {
        self.busy_since.map(|started| started.elapsed())
    }

    pub fn session_elapsed(&self) -> Duration {
        self.created_at.elapsed()
    }

    pub fn profile_name(&self) -> &str {
        &self.profile_name
    }

    pub fn transcript(&self) -> &[String] {
        &self.transcript
    }

    pub fn input(&self) -> &str {
        &self.input
    }

    /// Cursor position as a char count from the start of the input.
    pub fn cursor_chars(&self) -> usize {
        self.input[..self.cursor].chars().count()
    }

    pub fn is_busy(&self) -> bool {
        self.busy
    }

    pub fn scroll_offset(&self) -> usize {
        self.scroll_offset
    }

    /// Append one transcript line (system notices, welcome text).
    pub fn append_line(&mut self, line: impl Into<String>) {
        self.transcript.push(line.into());
        self.clamp_scroll();
    }

    fn finish_turn(&mut self) {
        self.last_turn_elapsed = self.busy_since.map(|started| started.elapsed());
        self.last_finished_at = Some(Instant::now());
        self.busy = false;
        self.busy_since = None;
    }

    /// Append a finished assistant reply and mark the turn done.
    pub fn append_reply(&mut self, text: &str) {
        let mut lines = text.lines();
        match lines.next() {
            Some(first) => self.transcript.push(format!("Assistant: {first}")),
            None => self.transcript.push("Assistant:".to_owned()),
        }
        for line in lines {
            self.transcript.push(line.to_owned());
        }
        self.finish_turn();
        self.clamp_scroll();
    }

    /// Append a turn error line and mark the turn done.
    pub fn append_error(&mut self, error: &str) {
        self.transcript.push(format!("Error: {error}"));
        self.finish_turn();
        self.clamp_scroll();
    }

    /// Append local slash-command output rows (system style).
    pub fn push_system(&mut self, lines: &[String]) {
        let mut iter = lines.iter();
        let Some(first) = iter.next() else {
            return;
        };
        self.transcript.push(format!("System: {first}"));
        for line in iter {
            self.transcript.push(line.clone());
        }
        self.clamp_scroll();
    }

    /// The transcript slice visible in a window `height` lines tall,
    /// honouring the bottom-relative scroll offset. Retained as
    /// the pure stored-line windowing API (reducer tests); the
    /// renderer windows its own expanded rows by the same offset.
    #[allow(dead_code)]
    pub fn visible_transcript(&self, height: usize) -> &[String] {
        if height == 0 || self.transcript.is_empty() {
            return &[];
        }
        let max_scroll = self.transcript().len() - 1;
        let end = self.transcript().len() - self.scroll_offset().min(max_scroll);
        let start = end.saturating_sub(height);
        &self.transcript()[start..end]
    }

    fn clamp_scroll(&mut self) {
        if self.transcript.is_empty() {
            self.scroll_offset = 0;
        } else {
            let max_scroll = self.transcript.len() - 1;
            if self.scroll_offset > max_scroll {
                self.scroll_offset = max_scroll;
            }
        }
    }

    fn scroll_up(&mut self) {
        if self.transcript.is_empty() {
            self.scroll_offset = 0;
            return;
        }
        let max_scroll = self.transcript.len() - 1;
        self.scroll_offset = (self.scroll_offset + SCROLL_PAGE).min(max_scroll);
    }

    fn scroll_down(&mut self) {
        self.scroll_offset = self.scroll_offset.saturating_sub(SCROLL_PAGE);
    }

    fn prev_boundary(&self) -> usize {
        self.input[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(index, _)| index)
            .unwrap_or(0)
    }

    fn next_boundary(&self) -> usize {
        self.input[self.cursor..]
            .chars()
            .next()
            .map(|ch| self.cursor + ch.len_utf8())
            .unwrap_or(self.cursor)
    }

    /// Handle one key event. KeyRelease events (sent by some
    /// terminals for every press) are always ignored.
    pub fn handle_key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'C') if ctrl => Action::Quit,
            KeyCode::Char('u' | 'U') if ctrl => {
                self.input.clear();
                self.cursor = 0;
                Action::None
            }
            KeyCode::Char('l' | 'L') if ctrl => {
                self.transcript.clear();
                self.scroll_offset = 0;
                Action::None
            }
            KeyCode::Char(_) if ctrl || key.modifiers.contains(KeyModifiers::ALT) => Action::None,
            KeyCode::Esc => {
                if self.busy {
                    Action::None
                } else {
                    Action::Quit
                }
            }
            KeyCode::Enter => {
                if self.busy || self.input.trim().is_empty() {
                    return Action::None;
                }
                let text = self.input.clone();
                self.input.clear();
                self.cursor = 0;
                if text.trim_start().starts_with('/') {
                    // Local slash commands dispatch in the runner;
                    // they never become model turns and never set busy.
                    return Action::Submit(text);
                }
                self.transcript.push(format!("You: {text}"));
                self.busy = true;
                self.busy_since = Some(Instant::now());
                self.scroll_offset = 0;
                self.prompt_count += 1;
                Action::Submit(text)
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    let start = self.prev_boundary();
                    self.input.replace_range(start..self.cursor, "");
                    self.cursor = start;
                }
                Action::None
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    let end = self.next_boundary();
                    self.input.replace_range(self.cursor..end, "");
                }
                Action::None
            }
            KeyCode::Left => {
                self.cursor = self.prev_boundary();
                Action::None
            }
            KeyCode::Right => {
                self.cursor = self.next_boundary();
                Action::None
            }
            KeyCode::Home => {
                self.cursor = 0;
                Action::None
            }
            KeyCode::End => {
                self.cursor = self.input.len();
                Action::None
            }
            KeyCode::PageUp => {
                self.scroll_up();
                Action::None
            }
            KeyCode::PageDown => {
                self.scroll_down();
                Action::None
            }
            KeyCode::Char(ch) if !ch.is_control() => {
                self.input.insert(self.cursor, ch);
                self.cursor += ch.len_utf8();
                Action::None
            }
            _ => Action::None,
        }
    }
}

/// Failure modes of [`run`], mapped to exit codes by the caller.
#[derive(Debug)]
pub enum RunError {
    /// stdin or stdout is not a terminal; refused before any
    /// terminal IO (caller maps this to exit code 2).
    NotTty,
    /// Terminal setup/draw failed after the TTY check passed.
    Failed(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::NotTty => write!(f, "requires a terminal on stdin and stdout"),
            RunError::Failed(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for RunError {}

/// Events from the blocking key-reader thread.
enum InputEvent {
    Key(KeyEvent),
    Resize,
}

/// Restores cooked mode and the normal screen on drop, covering
/// every exit path (including unwind) after terminal setup begins.
struct RestoreOnDrop;

impl Drop for RestoreOnDrop {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Owned copy of the chat context, so a turn task can run
/// `run_one_turn` (env transport, own-profile store) without
/// borrowing the caller's context.
fn clone_context(ctx: &ChatContext) -> ChatContext {
    ChatContext {
        profile_name: ctx.profile_name.clone(),
        profile_home: ctx.profile_home.clone(),
        model: ctx.model.clone(),
        session_id: ctx.session_id.clone(),
        store: ctx.store.clone(),
        context_length: ctx.context_length,
        skills_roots: ctx.skills_roots.clone(),
    }
}

/// Blocking producer: polls crossterm events and forwards key
/// presses and resizes until told to shut down. Runs inside
/// `spawn_blocking`; the poll timeout bounds shutdown latency.
fn produce_keys(tx: mpsc::Sender<InputEvent>, shutdown: Arc<AtomicBool>) {
    while !shutdown.load(Ordering::SeqCst) {
        match event::poll(Duration::from_millis(50)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key)) if key.kind != KeyEventKind::Release => {
                    if tx.blocking_send(InputEvent::Key(key)).is_err() {
                        break;
                    }
                }
                Ok(Event::Resize(_, _)) => {
                    if tx.blocking_send(InputEvent::Resize).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            },
            Ok(false) => {}
            Err(_) => break,
        }
    }
}

/// Model basename with the `.gguf` suffix removed (Python banner
/// and status-bar display form; separators preserved).
fn model_basename(model: &str) -> &str {
    let tail = model.rsplit('/').next().unwrap_or(model);
    tail.strip_suffix(".gguf").unwrap_or(tail)
}

/// Banner `_short_label`: truncate to 25 chars + `...` past 28.
fn banner_model_label(model: &str) -> String {
    let base = model_basename(model);
    if base.chars().count() > 28 {
        let head: String = base.chars().take(25).collect();
        format!("{head}...")
    } else {
        base.to_owned()
    }
}

/// Status-bar model label: basename (opaque RID prefix stripped),
/// truncated to 23 chars + `...` past 26.
fn status_model_label(model: &str) -> String {
    let base = model_basename(model);
    let base = base
        .strip_prefix("ri.language-model-service..language-model.")
        .unwrap_or(base);
    if base.chars().count() > 26 {
        let head: String = base.chars().take(23).collect();
        format!("{head}...")
    } else {
        base.to_owned()
    }
}

/// Python `_format_context_length`: `128000` → `128K`, `1048576` → `1M`.
fn format_context_length(tokens: usize) -> String {
    for (unit, div) in [("M", 1_000_000usize), ("K", 1_000usize)] {
        if tokens >= div {
            let val = tokens as f64 / div as f64;
            let rounded = val.round();
            return if (val - rounded).abs() < 0.05 {
                format!("{rounded:.0}{unit}")
            } else {
                format!("{val:.1}{unit}")
            };
        }
    }
    tokens.to_string()
}

/// Compact token counts (`999`, `1.2k`, `3M`) for status segments.
fn compact_number(n: usize) -> String {
    if n >= 1_000_000 {
        let val = n as f64 / 1_000_000.0;
        let text = format!("{val:.1}");
        format!("{}M", text.trim_end_matches(".0"))
    } else if n >= 1_000 {
        let val = n as f64 / 1_000.0;
        let text = format!("{val:.1}");
        format!("{}k", text.trim_end_matches(".0"))
    } else {
        n.to_string()
    }
}

/// 10-cell context fill bar; unknown percent renders empty.
fn ctx_bar(pct: Option<usize>) -> String {
    let filled = pct.map(|p| (p.min(100) * 10 + 50) / 100).unwrap_or(0);
    format!("{}{}", "█".repeat(filled), "░".repeat(10 - filled))
}

/// Home-relative cwd label (`~` for the home directory itself).
fn cwd_label() -> String {
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        if cwd == home {
            return "~".to_owned();
        }
        if let Some(rest) = cwd.strip_prefix(&format!("{home}/")) {
            return format!("~/{rest}");
        }
    }
    cwd
}

/// Research `fmtDuration`: `12s`, `3m 4s`, or `2h 5m`.
fn fmt_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{}h {}m", secs / 3600, (secs % 3600) / 60)
    }
}

fn spinner_frame(tick: u64) -> &'static str {
    KAOMOJI_FACES[((tick / 25) % KAOMOJI_FACES.len() as u64) as usize]
}

/// Verb rotates every 25 ticks (2500ms at the 100ms cadence).
fn verb_for_tick(tick: u64) -> &'static str {
    VERBS[((tick / 25) % VERBS.len() as u64) as usize]
}

/// Research `padVerb`: `{verb}…` padded to 14 chars.
fn pad_verb(verb: &str) -> String {
    let padded = format!("{verb}…");
    let width = padded.chars().count();
    if width >= 14 {
        padded
    } else {
        format!("{}{}", padded, " ".repeat(14 - width))
    }
}

fn busy_status_text(app: &App) -> String {
    let elapsed = app.busy_elapsed().unwrap_or_default();
    format!(
        "{} {} · {}",
        spinner_frame(app.tick_count()),
        pad_verb(verb_for_tick(app.tick_count())),
        fmt_duration(elapsed)
    )
}

/// One styled character; wrapping and inline markdown operate on
/// these so styles survive line breaks and continuation rows can
/// align under the entry text.
type StyledChars = Vec<(char, Style)>;

fn styled_text(text: &str, style: Style) -> StyledChars {
    text.chars().map(|ch| (ch, style)).collect()
}

fn spans_from_styled(chars: &StyledChars) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for &(ch, style) in chars {
        match spans.last_mut() {
            Some(last) if last.style == style => last.content.to_mut().push(ch),
            _ => spans.push(Span::styled(ch.to_string(), style)),
        }
    }
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

/// Wrap styled chars to `width` columns. Word mode keeps words
/// whole (hard-splitting overlong ones); hard mode breaks anywhere
/// (code lines).
fn wrap_styled(chars: StyledChars, width: usize, hard: bool) -> Vec<StyledChars> {
    if width == 0 {
        return vec![Vec::new()];
    }
    if chars.is_empty() {
        return vec![Vec::new()];
    }
    if hard {
        return chars.chunks(width).map(|chunk| chunk.to_vec()).collect();
    }
    // Tokenize into words, remembering each separator space style
    // and any leading indent.
    let mut words: Vec<(StyledChars, Style)> = Vec::new();
    let mut current: StyledChars = Vec::new();
    let mut sep_style = Style::default();
    let mut leading = 0usize;
    for (ch, style) in chars {
        if ch == ' ' {
            if current.is_empty() {
                if words.is_empty() {
                    leading += 1;
                }
            } else {
                words.push((std::mem::take(&mut current), sep_style));
            }
            sep_style = style;
        } else {
            current.push((ch, style));
        }
    }
    if !current.is_empty() {
        words.push((current, sep_style));
    }
    let mut lines: Vec<StyledChars> = Vec::new();
    let mut line: StyledChars = Vec::new();
    if leading > 0 && leading < width {
        line.extend(std::iter::repeat_n((' ', Style::default()), leading));
    }
    for (word, word_sep_style) in words {
        let sep = if line.is_empty() { 0 } else { 1 };
        if line.len() + sep + word.len() <= width {
            if sep == 1 {
                line.push((' ', word_sep_style));
            }
            line.extend(word);
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line));
        }
        if word.len() > width {
            let mut chunks = word.chunks(width);
            let mut tail: StyledChars = chunks.next_back().map(|c| c.to_vec()).unwrap_or_default();
            for chunk in chunks {
                lines.push(chunk.to_vec());
            }
            if tail.len() == width {
                lines.push(std::mem::take(&mut tail));
            }
            line = tail;
        } else {
            line = word;
        }
    }
    lines.push(line);
    lines
}

fn push_wrapped(
    lines: &mut Vec<Line<'static>>,
    first_prefix: &str,
    first_style: Style,
    cont_prefix: &str,
    body: StyledChars,
    width: usize,
    hard: bool,
) {
    let gutter = first_prefix.chars().count();
    let avail = width.saturating_sub(gutter).max(1);
    for (index, segment) in wrap_styled(body, avail, hard).into_iter().enumerate() {
        let (prefix, style) = if index == 0 {
            (first_prefix, first_style)
        } else {
            (cont_prefix, Style::default())
        };
        let mut spans = vec![Span::styled(prefix.to_owned(), style)];
        spans.extend(spans_from_styled(&segment));
        lines.push(Line::from(spans));
    }
}

fn find_seq(chars: &[char], from: usize, needle: &[char]) -> Option<usize> {
    if needle.is_empty() || chars.len() < needle.len() {
        return None;
    }
    (from..=chars.len() - needle.len()).find(|&start| &chars[start..start + needle.len()] == needle)
}

/// Inline markdown-lite: `code`, **bold**, __bold__, *italic*,
/// _italic_ (word-boundary only), ~~strike~~, ==highlight==, and
/// [label](url) links. Markers are stripped and replaced with
/// styles; unmatched markers stay literal.
fn inline_styled(text: &str, base: Style) -> StyledChars {
    let chars: Vec<char> = text.chars().collect();
    let mut out: StyledChars = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let boundary = i == 0 || chars[i - 1] == ' ';
        let pair: Option<(usize, Style, usize)> = if ch == '`' {
            find_seq(&chars, i + 1, &['`'])
                .map(|end| (end, base.fg(ACCENT).add_modifier(Modifier::DIM), 1))
        } else if ch == '*' && chars.get(i + 1) == Some(&'*') {
            find_seq(&chars, i + 2, &['*', '*'])
                .map(|end| (end, base.add_modifier(Modifier::BOLD), 2))
        } else if ch == '_' && chars.get(i + 1) == Some(&'_') {
            find_seq(&chars, i + 2, &['_', '_'])
                .map(|end| (end, base.add_modifier(Modifier::BOLD), 2))
        } else if ch == '~' && chars.get(i + 1) == Some(&'~') {
            find_seq(&chars, i + 2, &['~', '~'])
                .map(|end| (end, base.add_modifier(Modifier::CROSSED_OUT), 2))
        } else if ch == '=' && chars.get(i + 1) == Some(&'=') {
            find_seq(&chars, i + 2, &['=', '='])
                .map(|end| (end, Style::default().fg(DIFF_ADDED_WORD).bg(DIFF_ADDED), 2))
        } else if ch == '*' {
            find_seq(&chars, i + 1, &['*']).map(|end| (end, base.add_modifier(Modifier::ITALIC), 1))
        } else if ch == '_' && boundary {
            find_seq(&chars, i + 1, &['_']).map(|end| (end, base.add_modifier(Modifier::ITALIC), 1))
        } else {
            None
        };
        if let Some((end, style, marker_len)) = pair
            && end > i + marker_len
        {
            let inner: StyledChars = chars[i + marker_len..end]
                .iter()
                .map(|c| (*c, style))
                .collect();
            out.extend(inner);
            i = end + marker_len;
            continue;
        }
        if ch == '['
            && let Some(close) = find_seq(&chars, i + 1, &[']'])
            && chars.get(close + 1) == Some(&'(')
            && let Some(url_end) = find_seq(&chars, close + 2, &[')'])
        {
            let label: StyledChars = chars[i + 1..close]
                .iter()
                .map(|c| (*c, base.fg(ACCENT).add_modifier(Modifier::UNDERLINED)))
                .collect();
            if !label.is_empty() {
                out.extend(label);
                i = url_end + 1;
                continue;
            }
        }
        out.push((ch, base));
        i += 1;
    }
    out
}

/// User body style: label color, with `@word` segments in accent.
fn user_styled(text: &str) -> StyledChars {
    let label = Style::default().fg(LABEL);
    let accent = Style::default().fg(ACCENT);
    let mut out: StyledChars = Vec::new();
    let mut word_start = true;
    let mut in_at_word = false;
    for ch in text.chars() {
        if ch == ' ' {
            word_start = true;
            in_at_word = false;
            out.push((ch, label));
            continue;
        }
        if word_start && ch == '@' {
            in_at_word = true;
        }
        word_start = false;
        out.push((ch, if in_at_word { accent } else { label }));
    }
    out
}

/// Python logo block above the panel: at 95+ columns, with a
/// blank row after (`banner.py` prints it at `columns >= 95`).
fn logo_lines(width: usize) -> Vec<Line<'static>> {
    if width < 95 {
        return Vec::new();
    }
    let mut lines: Vec<Line<'static>> = LOGO_ART
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let mut style = Style::default().fg(LOGO_ROW_COLORS[index]);
            if index < 2 {
                style = style.add_modifier(Modifier::BOLD);
            }
            Line::from(Span::styled((*row).to_owned(), style))
        })
        .collect();
    lines.push(Line::raw(String::new()));
    lines
}

/// Border title: `Hermes Agent v{VERSION} ({DATE}) · stable ·
/// local {sha12}`, degrading to the base label when the full form
/// does not fit the panel width.
fn banner_title(width: usize) -> String {
    let base = format!(
        "Hermes Agent v{} ({})",
        env!("HERMES_VERSION"),
        env!("HERMES_BUILD_DATE")
    );
    let sha: String = env!("HERMES_GIT_SHA").chars().take(12).collect();
    let full = if sha.is_empty() {
        format!("{base} · stable")
    } else {
        format!("{base} · stable · local {sha}")
    };
    let room = width.saturating_sub(2);
    if full.chars().count() + 2 <= room {
        full
    } else if base.chars().count() + 2 <= room {
        base
    } else {
        String::new()
    }
}

/// Python `_truncate_tool_names`: cut a toolset's list to ~42
/// columns; `None` marks the elided tail (rendered `...`).
fn truncate_tool_names(tool_names: &[String]) -> Vec<Option<String>> {
    if tool_names.join(", ").len() <= 45 {
        return tool_names.iter().cloned().map(Some).collect();
    }
    let mut short_names: Vec<Option<String>> = Vec::new();
    let mut length = 0usize;
    for name in tool_names {
        if length + name.len() + 2 > 42 {
            short_names.push(None);
            break;
        }
        short_names.push(Some(name.clone()));
        length += name.len() + 2;
    }
    short_names
}

/// Python `_pack_skill_names`: join into `avail` columns, ending
/// with `+N more` when they do not all fit.
fn pack_skill_names(skill_names: &[String], avail: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut length = 0usize;
    for (index, name) in skill_names.iter().enumerate() {
        let needed = (if parts.is_empty() { 0 } else { 2 }) + name.len();
        let after = skill_names.len() - (index + 1);
        let ind_len = if after > 0 {
            format!(", +{after} more").len()
        } else {
            0
        };
        if !parts.is_empty() && length + needed + ind_len > avail {
            parts.push(format!("+{} more", skill_names.len() - parts.len()));
            break;
        }
        length += needed;
        parts.push(name.clone());
    }
    parts.join(", ")
}

fn styled_join(parts: &[(&str, Style)]) -> StyledChars {
    let mut out: StyledChars = Vec::new();
    for (text, style) in parts {
        out.extend(styled_text(text, *style));
    }
    out
}

/// Truncate or space-pad styled chars to exactly `width` columns.
fn fit_styled(chars: &StyledChars, width: usize) -> StyledChars {
    let mut out: StyledChars = chars.iter().take(width).copied().collect();
    while out.len() < width {
        out.push((' ', Style::default()));
    }
    out
}

/// Left panel column under the caduceus: model line, cwd, session.
fn panel_info_lines(app: &App) -> Vec<StyledChars> {
    let dim = Style::default().fg(BANNER_DIM);
    let mut lines: Vec<StyledChars> = Vec::new();
    let model = app.model_name();
    if model.trim().is_empty() || model.eq_ignore_ascii_case("unknown") {
        lines.push(styled_join(&[
            (
                "no model configured",
                Style::default().fg(ERROR).add_modifier(Modifier::BOLD),
            ),
            (" ", dim),
            ("— run /model or hermes setup", dim),
        ]));
    } else {
        let label = banner_model_label(model);
        let mut parts: Vec<(String, Style)> = vec![(label, Style::default().fg(ACCENT))];
        if let Some(context_length) = app.context_length {
            parts.push((
                format!(" · {} context", format_context_length(context_length)),
                dim,
            ));
        }
        parts.push((" · Nous Research".to_owned(), dim));
        let refs: Vec<(&str, Style)> = parts.iter().map(|(t, s)| (t.as_str(), *s)).collect();
        lines.push(styled_join(&refs));
    }
    let cwd = std::env::current_dir()
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    lines.push(styled_text(&cwd, dim));
    if !app.session_id.is_empty() {
        lines.push(styled_text(
            &format!("Session: {}", app.session_id),
            Style::default().fg(SESSION_TEXT),
        ));
    }
    lines
}

/// Left panel column: blank, caduceus art, blank, info lines.
fn panel_left_lines(info: &[StyledChars]) -> Vec<StyledChars> {
    let mut lines: Vec<StyledChars> = vec![Vec::new()];
    for (row, color) in CADUCEUS_ART.iter().zip(CADUCEUS_ROW_COLORS.iter()) {
        lines.push(styled_text(row, Style::default().fg(*color)));
    }
    lines.push(Vec::new());
    lines.extend(info.iter().cloned());
    lines
}

/// Right panel column: Available Tools (8 toolsets max), blank,
/// Available Skills (all categories), blank, profile, summary.
fn panel_right_lines(app: &App, right_width: usize) -> Vec<StyledChars> {
    let dim = Style::default().fg(BANNER_DIM);
    let text = Style::default().fg(TEXT);
    let heading = Style::default().fg(ACCENT).add_modifier(Modifier::BOLD);
    let mut lines: Vec<StyledChars> = Vec::new();
    lines.push(styled_text("Available Tools", heading));
    let total_tools: usize = app
        .tools_by_toolset
        .iter()
        .map(|(_, tools)| tools.len())
        .sum();
    for (toolset, tools) in app.tools_by_toolset.iter().take(8) {
        let mut row: StyledChars = styled_text(&format!("{toolset}: "), dim);
        for (index, name) in truncate_tool_names(tools).into_iter().enumerate() {
            if index > 0 {
                row.extend(styled_text(", ", text));
            }
            match name {
                Some(name) => row.extend(styled_text(&name, text)),
                None => row.extend(styled_text("...", dim)),
            }
        }
        lines.push(row);
    }
    if app.tools_by_toolset.len() > 8 {
        lines.push(styled_text(
            &format!("(and {} more toolsets...)", app.tools_by_toolset.len() - 8),
            dim,
        ));
    }
    lines.push(Vec::new());
    lines.push(styled_text("Available Skills", heading));
    let total_skills: usize = app
        .skills_by_category
        .iter()
        .map(|(_, skills)| skills.len())
        .sum();
    if app.skills_by_category.is_empty() {
        lines.push(styled_text("No skills installed", dim));
    } else {
        for (category, skills) in &app.skills_by_category {
            let avail = right_width
                .saturating_sub(category.chars().count() + 2)
                .max(20);
            let mut row: StyledChars = styled_text(&format!("{category}: "), dim);
            row.extend(styled_text(&pack_skill_names(skills, avail), text));
            lines.push(row);
        }
    }
    lines.push(Vec::new());
    if !app.profile_name().is_empty() && app.profile_name() != "default" {
        lines.push(styled_join(&[
            ("Profile:", heading),
            (" ", text),
            (app.profile_name(), text),
        ]));
    }
    lines.push(styled_text(
        &format!("{total_tools} tools · {total_skills} skills · /help for commands"),
        dim,
    ));
    lines
}

/// Session panel (Python `banner.py`): round border, version title
/// in the top border, caduceus left column, tools/skills right
/// column; stacks to one column when the pair cannot fit.
fn panel_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    if width < 20 {
        return Vec::new();
    }
    let inner = width.saturating_sub(2);
    let bar = Style::default().fg(BORDER);
    let title = banner_title(width);
    let mut lines: Vec<Line<'static>> = Vec::new();
    if title.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("╭{}╮", "─".repeat(inner)),
            bar,
        )));
    } else {
        let title_len = title.chars().count() + 2;
        let left = inner.saturating_sub(title_len) / 2;
        let right = inner.saturating_sub(left + title_len);
        lines.push(Line::from(vec![
            Span::styled(format!("╭{} ", "─".repeat(left)), bar),
            Span::styled(
                title,
                Style::default().fg(PRIMARY).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" {}╮", "─".repeat(right)), bar),
        ]));
    }
    let content = width.saturating_sub(6);
    let info = panel_info_lines(app);
    // The left column widens past the art for long info lines
    // (model name, cwd), exactly as Python's table does.
    let left_width = info
        .iter()
        .map(StyledChars::len)
        .max()
        .unwrap_or(0)
        .max(CADUCEUS_WIDTH);
    let wide = content >= left_width + 2 + 40;
    let mut body: Vec<StyledChars> = Vec::new();
    if wide {
        let right_width = content - left_width - 2;
        let left = panel_left_lines(&info);
        let right = panel_right_lines(app, right_width);
        let empty: StyledChars = Vec::new();
        for index in 0..left.len().max(right.len()) {
            let mut row: StyledChars = styled_text("│", bar);
            row.extend(styled_text("  ", Style::default()));
            row.extend(fit_styled(left.get(index).unwrap_or(&empty), left_width));
            row.extend(styled_text("  ", Style::default()));
            row.extend(fit_styled(right.get(index).unwrap_or(&empty), right_width));
            row.extend(styled_text("  ", Style::default()));
            row.extend(styled_text("│", bar));
            body.push(row);
        }
    } else {
        let mut stacked = info;
        stacked.push(Vec::new());
        stacked.extend(panel_right_lines(app, content));
        for row in &stacked {
            let mut line: StyledChars = styled_text("│", bar);
            line.extend(styled_text("  ", Style::default()));
            line.extend(fit_styled(row, content));
            line.extend(styled_text("  ", Style::default()));
            line.extend(styled_text("│", bar));
            body.push(line);
        }
    }
    lines.extend(
        body.into_iter()
            .map(|row| Line::from(spans_from_styled(&row))),
    );
    lines.push(Line::from(Span::styled(
        format!("╰{}╯", "─".repeat(inner)),
        bar,
    )));
    lines
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    System,
    User,
    Assistant,
}

fn emit_assistant_line(
    lines: &mut Vec<Line<'static>>,
    width: usize,
    text: &str,
    is_first: bool,
    fence: &mut Option<String>,
) {
    let first_prefix = if is_first { "┊ " } else { "   " };
    let first_style = if is_first {
        Style::default().fg(BORDER)
    } else {
        Style::default()
    };
    let cont_prefix = "   ";
    let body_style = Style::default().fg(TEXT);
    if let Some(lang) = fence.clone() {
        if text.trim_start().starts_with("```") {
            *fence = None;
            return;
        }
        let style = if lang == "diff" && text.starts_with('+') {
            Style::default().fg(DIFF_ADDED_WORD).bg(DIFF_ADDED)
        } else if lang == "diff" && text.starts_with('-') {
            Style::default().fg(DIFF_REMOVED_WORD).bg(DIFF_REMOVED)
        } else if lang == "diff" && text.starts_with("@@") {
            Style::default().fg(MUTED)
        } else if text.trim_start().starts_with("//") {
            Style::default().fg(SYNTAX_COMMENT)
        } else {
            Style::default().fg(SYNTAX_NUMBER)
        };
        let mut body = styled_text("  ", Style::default());
        body.extend(styled_text(text, style));
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            body,
            width,
            true,
        );
        return;
    }
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let lang = rest.trim().to_owned();
        *fence = Some(lang.clone());
        let label = if lang.is_empty() {
            "─".to_owned()
        } else {
            format!("─ {lang}")
        };
        let mut body = styled_text("  ", Style::default());
        body.extend(styled_text(&label, Style::default().fg(MUTED)));
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            body,
            width,
            true,
        );
        return;
    }
    if text.is_empty() {
        lines.push(Line::raw(String::new()));
        return;
    }
    let hashes = trimmed.chars().take_while(|ch| *ch == '#').count();
    if hashes > 0 && (trimmed.len() == hashes || trimmed.as_bytes().get(hashes) == Some(&b' ')) {
        let content = trimmed[hashes..].trim_start();
        let heading = Style::default().fg(ACCENT).add_modifier(Modifier::BOLD);
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            inline_styled(content, heading),
            width,
            false,
        );
        return;
    }
    if trimmed.len() >= 3 && trimmed.chars().all(|ch| "-*_".contains(ch)) {
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            styled_text(&"─".repeat(36), Style::default().fg(MUTED)),
            width,
            false,
        );
        return;
    }
    let indent_len = text.len() - trimmed.len();
    let indent = " ".repeat(indent_len / 2 * 2);
    if let Some(after) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        let (marker, content) = if let Some(rest) = after.strip_prefix("[ ] ") {
            ("☐ ", rest)
        } else if let Some(rest) = after
            .strip_prefix("[x] ")
            .or_else(|| after.strip_prefix("[X] "))
        {
            ("☑ ", rest)
        } else {
            ("• ", after)
        };
        let mut body = styled_text(&indent, Style::default());
        body.extend(styled_text(marker, Style::default().fg(MUTED)));
        body.extend(inline_styled(content, body_style));
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            body,
            width,
            false,
        );
        return;
    }
    let digits: usize = trimmed.chars().take_while(|ch| ch.is_ascii_digit()).count();
    if digits > 0 && trimmed[digits..].starts_with(". ") {
        let mut body = styled_text(&indent, Style::default());
        body.extend(styled_text(
            &format!("{}. ", &trimmed[..digits]),
            Style::default().fg(MUTED),
        ));
        body.extend(inline_styled(&trimmed[digits + 2..], body_style));
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            body,
            width,
            false,
        );
        return;
    }
    if let Some(rest) = trimmed.strip_prefix('>') {
        let mut body = styled_text(&indent, Style::default());
        body.extend(styled_text("│ ", Style::default().fg(MUTED)));
        body.extend(inline_styled(rest.trim_start(), body_style));
        push_wrapped(
            lines,
            first_prefix,
            first_style,
            cont_prefix,
            body,
            width,
            false,
        );
        return;
    }
    push_wrapped(
        lines,
        first_prefix,
        first_style,
        cont_prefix,
        inline_styled(text, body_style),
        width,
        false,
    );
}

/// Build every rendered transcript row (banner expansion, role
/// gutters, markdown-lite assistant text, turn separators, and
/// the busy spinner row) before bottom-pinned windowing.
fn transcript_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut mode = Mode::System;
    let mut fence: Option<String> = None;
    let mut user_seen = 0usize;
    for stored in app.transcript() {
        if stored == BANNER_LINE {
            lines.extend(logo_lines(width));
            lines.extend(panel_lines(app, width));
            mode = Mode::System;
            fence = None;
            continue;
        }
        if let Some(text) = stored.strip_prefix("Plain: ") {
            // Flush-left welcome/tip lines (no gutter, no dot).
            mode = Mode::System;
            fence = None;
            push_wrapped(
                &mut lines,
                "",
                Style::default(),
                "",
                styled_text(text, Style::default().fg(TEXT)),
                width,
                false,
            );
            continue;
        }
        if let Some(text) = stored.strip_prefix("You: ") {
            user_seen += 1;
            mode = Mode::User;
            fence = None;
            if user_seen > 1 {
                lines.push(Line::raw(String::new()));
                lines.push(Line::from(Span::styled(
                    "───".to_owned(),
                    Style::default().fg(BORDER),
                )));
            }
            push_wrapped(
                &mut lines,
                "❯ ",
                Style::default().fg(LABEL).add_modifier(Modifier::BOLD),
                "  ",
                user_styled(text),
                width,
                false,
            );
            continue;
        }
        if let Some(error) = stored.strip_prefix("Error: ") {
            mode = Mode::System;
            fence = None;
            push_wrapped(
                &mut lines,
                "· ",
                Style::default().fg(MUTED),
                "   ",
                styled_text(error, Style::default().fg(ERROR)),
                width,
                false,
            );
            continue;
        }
        if let Some(text) = stored.strip_prefix("System: ") {
            mode = Mode::System;
            fence = None;
            push_wrapped(
                &mut lines,
                "· ",
                Style::default().fg(MUTED),
                "   ",
                styled_text(text, Style::default()),
                width,
                false,
            );
            continue;
        }
        let assistant_text = stored
            .strip_prefix("Assistant: ")
            .or_else(|| stored.strip_prefix("Assistant:"));
        if let Some(text) = assistant_text {
            mode = Mode::Assistant;
            emit_assistant_line(&mut lines, width, text, true, &mut fence);
            continue;
        }
        match mode {
            Mode::Assistant => emit_assistant_line(&mut lines, width, stored, false, &mut fence),
            Mode::User => push_wrapped(
                &mut lines,
                "  ",
                Style::default(),
                "  ",
                user_styled(stored),
                width,
                false,
            ),
            Mode::System => push_wrapped(
                &mut lines,
                "· ",
                Style::default().fg(MUTED),
                "   ",
                styled_text(stored, Style::default()),
                width,
                false,
            ),
        }
    }
    if app.is_busy() {
        lines.push(Line::from(vec![
            Span::styled("┊ ".to_owned(), Style::default().fg(BORDER)),
            Span::styled(busy_status_text(app), Style::default().fg(MUTED)),
        ]));
    }
    lines
}

fn has_turns(app: &App) -> bool {
    app.transcript()
        .iter()
        .any(|line| line.starts_with("You: ") || line.starts_with("Assistant:"))
}

/// Bottom status bar (classic CLI shape): ` ☤ {model} · ctx {used}
/// · [{bar}] {pct} · {session duration} · ⏲ {last prompt} · ~`.
/// The busy slot carries the rotating face/verb/elapsed instead of
/// `☤`. Tail segments (bar, idle-since) shed first on narrow rows.
fn status_line(app: &App, width: usize) -> Line<'static> {
    let muted = Style::default().fg(MUTED);
    let slot = if app.is_busy() {
        busy_status_text(app)
    } else {
        "☤".to_owned()
    };
    let pct = match (app.ctx_used, app.context_length) {
        (Some(used), Some(max)) if max > 0 => Some((used * 100) / max),
        _ => None,
    };
    let ctx_seg = match (app.ctx_used, app.context_length) {
        (Some(used), Some(max)) => {
            format!("ctx {}/{}", compact_number(used), compact_number(max))
        }
        (Some(used), None) => format!("ctx {} tok", compact_number(used)),
        (None, _) => "ctx --".to_owned(),
    };
    let bar_text = format!(
        "[{}] {}",
        ctx_bar(pct),
        pct.map(|p| format!("{p}%"))
            .unwrap_or_else(|| "--".to_owned())
    );
    let prompt_seg = if app.is_busy() {
        format!("⏱ {}", fmt_duration(app.busy_elapsed().unwrap_or_default()))
    } else if let Some(elapsed) = app.last_turn_elapsed {
        format!("⏲ {}", fmt_duration(elapsed))
    } else {
        "⏲ 0s".to_owned()
    };
    let idle_seg = if app.is_busy() {
        None
    } else {
        app.last_finished_at
            .map(|finished| format!("✓ {}", fmt_duration(finished.elapsed())))
    };
    // Slot and model sit together (`☤ {model}`), no separator.
    let mut ordered: Vec<String> = vec![
        format!("{slot} {}", status_model_label(app.model_name())),
        ctx_seg,
    ];
    if width >= 72 {
        ordered.push(bar_text);
    }
    ordered.push(fmt_duration(app.session_elapsed()));
    ordered.push(prompt_seg);
    if width >= 76
        && let Some(idle) = idle_seg
    {
        ordered.push(idle);
    }
    let cwd = cwd_label();
    if !cwd.is_empty() {
        ordered.push(cwd);
    }
    // Shed trailing segments (cwd last-kept before idle) until fit.
    let sep = " · ";
    let mut chars: StyledChars = styled_text(" ", muted);
    let mut used = chars.len();
    for (index, segment) in ordered.iter().enumerate() {
        let seg_len = segment.chars().count() + if index == 0 { 0 } else { sep.len() };
        if index > 0 && used + seg_len > width && width > 0 {
            break;
        }
        if index > 0 {
            chars.extend(styled_text(sep, muted));
        }
        chars.extend(styled_text(segment, muted));
        used += seg_len;
    }
    chars.truncate(width.max(1));
    Line::from(spans_from_styled(&chars))
}

fn render(app: &App, frame: &mut ratatui::Frame) {
    // Classic zone order (screenshot): transcript (flex), rule,
    // composer input row, rule, status bar.
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(0),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(frame.area());

    // Transcript: flush-left flex area, bottom-pinned by rows.
    let inner = chunks[0];
    let all_lines = transcript_lines(app, inner.width as usize);
    let visible: Vec<Line<'static>> = if all_lines.is_empty() || inner.height == 0 {
        Vec::new()
    } else {
        let max_scroll = all_lines.len() - 1;
        let end = all_lines.len() - app.scroll_offset().min(max_scroll);
        let start = end.saturating_sub(inner.height as usize);
        all_lines[start..end].to_vec()
    };
    frame.render_widget(Paragraph::new(visible), inner);

    let rule = Line::from(Span::styled(
        "─".repeat(chunks[1].width as usize),
        Style::default().fg(BORDER),
    ));
    frame.render_widget(Paragraph::new(rule.clone()), chunks[1]);
    frame.render_widget(Paragraph::new(rule), chunks[3]);
    frame.render_widget(
        Paragraph::new(status_line(app, chunks[4].width as usize)),
        chunks[4],
    );

    // Composer: borderless single row, flush left. Prompt glyph
    // ❯ in prompt color (profile-prefixed when non-default; $ in
    // shell color when the draft starts with `!`). Empty drafts
    // show the placeholder rotation, or the busy interrupt hint
    // once the first turn has happened; the placeholder's first
    // char is drawn as a reverse chip under the cursor.
    let input_area = chunks[2];
    let composer_inner = input_area;
    let shell = app.input().starts_with('!');
    let prompt_text = if shell {
        "$".to_owned()
    } else if app.profile_name().is_empty() || app.profile_name() == "default" {
        "❯".to_owned()
    } else {
        format!("{} ❯", app.profile_name())
    };
    let prompt_style = if shell {
        Style::default()
            .fg(SHELL_DOLLAR)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(PROMPT).add_modifier(Modifier::BOLD)
    };
    let prompt_display = format!("{prompt_text} ");
    let prompt_width = prompt_display.chars().count() as u16;
    let avail = composer_inner.width.saturating_sub(prompt_width) as usize;
    let mut spans = vec![Span::styled(prompt_display, prompt_style)];
    let mut cursor_x = composer_inner.x + prompt_width;
    if app.input().is_empty() {
        let placeholder = if app.is_busy() && has_turns(app) {
            BUSY_PLACEHOLDER
        } else {
            app.placeholder()
        };
        let mut chars = placeholder.chars();
        if let Some(first) = chars.next() {
            spans.push(Span::styled(
                first.to_string(),
                Style::default().fg(Color::Black).bg(MUTED),
            ));
            spans.push(Span::styled(
                chars.collect::<String>(),
                Style::default().fg(MUTED),
            ));
        }
    } else {
        let chars: Vec<char> = app.input().chars().collect();
        let cursor = app.cursor_chars();
        let start = if avail == 0 || cursor < avail {
            0
        } else {
            cursor + 1 - avail
        };
        let end = (start + avail).min(chars.len());
        let visible: String = chars[start..end].iter().collect();
        spans.push(Span::styled(visible, Style::default().fg(TEXT)));
        cursor_x += (cursor - start) as u16;
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), composer_inner);
    if input_area.height > 0 && composer_inner.width > 0 {
        let max_x = input_area.x + input_area.width.saturating_sub(1);
        frame.set_cursor_position((cursor_x.min(max_x), input_area.y));
    }
}

/// Run the TUI against an already-built chat context. Refuses
/// early (exit-code-2 path in the caller) when stdin or stdout is
/// not a terminal, before any terminal IO happens.
pub async fn run(ctx: &ChatContext) -> Result<(), RunError> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        eprintln!("hermes-agent tui: requires a terminal on stdin and stdout");
        return Err(RunError::NotTty);
    }

    crossterm::terminal::enable_raw_mode().map_err(|e| RunError::Failed(e.to_string()))?;
    let mut stdout = io::stdout();
    if let Err(e) = crossterm::execute!(stdout, EnterAlternateScreen) {
        let _ = crossterm::terminal::disable_raw_mode();
        return Err(RunError::Failed(e.to_string()));
    }
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = match Terminal::new(backend) {
        Ok(terminal) => terminal,
        Err(e) => {
            let _ = crossterm::terminal::disable_raw_mode();
            let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen);
            return Err(RunError::Failed(e.to_string()));
        }
    };
    // Restores the terminal when this scope exits, on normal,
    // error, and quit paths alike (and during unwind).
    let _restore = RestoreOnDrop;

    run_loop(&mut terminal, ctx).await
}

/// Outcome of one local slash command in the runner.
enum SlashOutcome {
    /// Leave the TUI.
    Quit,
    /// Handled locally; no model turn.
    Handled,
}

/// Fresh session id for `/new` (time-derived, no registry needed).
fn fresh_session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("chat-{nanos:x}")
}

/// Dispatch one `/…` line locally. Slash lines never reach the
/// model: known commands act here, unknown ones say so.
fn handle_tui_command(
    app: &mut App,
    ctx: &ChatContext,
    text: &str,
    session_override: &mut Option<String>,
    model_override: &mut Option<String>,
) -> SlashOutcome {
    let mut parts = text.splitn(2, char::is_whitespace);
    let name = parts
        .next()
        .unwrap_or("")
        .trim_start_matches('/')
        .to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");
    let effective_session = session_override
        .clone()
        .unwrap_or_else(|| ctx.session_id.clone());
    let effective_model = model_override.clone().unwrap_or_else(|| ctx.model.clone());
    match name.as_str() {
        "help" => {
            app.push_system(&[
                "Commands:".to_owned(),
                "/help — this list".to_owned(),
                "/status — profile, model, session, working directory".to_owned(),
                "/model <name> — switch model for this TUI session".to_owned(),
                "/new — start a new session".to_owned(),
                "/list — list sessions in this profile".to_owned(),
                "/resume <session-id> — switch to an existing session".to_owned(),
                "/clear — clear the transcript".to_owned(),
                "/exit, /quit — leave the TUI".to_owned(),
                "Anything else is sent to the model.".to_owned(),
            ]);
        }
        "exit" | "quit" => return SlashOutcome::Quit,
        "clear" => {
            app.transcript.clear();
            app.scroll_offset = 0;
            app.push_system(&["Transcript cleared.".to_owned()]);
        }
        "status" => {
            let cwd = std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "?".to_owned());
            app.push_system(&[
                format!("Profile: {}", ctx.profile_name),
                format!("Model: {effective_model}"),
                format!("Session: {effective_session}"),
                format!("Working directory: {cwd}"),
            ]);
        }
        "model" => {
            if arg.is_empty() {
                app.push_system(&[
                    format!("Model: {effective_model}"),
                    "Usage: /model <name> switches the model for this TUI session.".to_owned(),
                ]);
            } else {
                *model_override = Some(arg.to_owned());
                app.model_name = arg.to_owned();
                app.push_system(&[format!("Model switched to {arg} for this session.")]);
            }
        }
        "new" => {
            let id = fresh_session_id();
            *session_override = Some(id.clone());
            app.session_id = id.clone();
            app.transcript.clear();
            app.scroll_offset = 0;
            app.push_system(&[format!("New session: {id}")]);
        }
        "list" => {
            match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
                Ok(store) => match store.list_sessions() {
                    Ok(sessions) if sessions.is_empty() => {
                        app.push_system(&["No sessions yet.".to_owned()]);
                    }
                    Ok(sessions) => {
                        let mut lines = vec!["Sessions:".to_owned()];
                        for s in &sessions {
                            let marker = if s.id == effective_session {
                                "  <- current"
                            } else {
                                ""
                            };
                            lines.push(format!("{} ({} messages){marker}", s.id, s.messages));
                        }
                        app.push_system(&lines);
                    }
                    Err(e) => app.push_system(&[format!("Cannot list sessions: {e}")]),
                },
                Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
            }
        }
        "resume" => {
            if arg.is_empty() {
                app.push_system(&["Usage: /resume <session-id> (see /list).".to_owned()]);
            } else {
                match hermes_store::ReadOnlyStore::open_read_only(
                    &ctx.profile_home.join("state.db"),
                ) {
                    Ok(store) => match store.list_sessions() {
                        Ok(sessions) => match sessions.iter().find(|s| s.id == arg) {
                            Some(found) => {
                                let n = found.messages;
                                *session_override = Some(arg.to_owned());
                                app.session_id = arg.to_owned();
                                app.transcript.clear();
                                app.scroll_offset = 0;
                                app.push_system(&[format!(
                                    "Resumed session {arg} ({n} messages)."
                                )]);
                            }
                            None => {
                                app.push_system(&[format!("No such session: {arg} (try /list).")]);
                            }
                        },
                        Err(e) => app.push_system(&[format!("Cannot list sessions: {e}")]),
                    },
                    Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
                }
            }
        }
        _ => {
            app.push_system(&[format!("Unknown command: /{name} (try /help)")]);
        }
    }
    SlashOutcome::Handled
}

/// Scan skills roots for `SKILL.md` entries grouped by category
/// (category directories, or flat skills under `general`), sorted.
/// Missing roots scan as empty — the panel then says so honestly.
fn scan_skills(roots: &[std::path::PathBuf]) -> Vec<(String, Vec<String>)> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut by_category: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for root in roots {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let mut found = false;
            if let Ok(subs) = std::fs::read_dir(&path) {
                for sub in subs.flatten() {
                    let sub_name = sub.file_name().to_string_lossy().into_owned();
                    if sub_name.starts_with('.') {
                        continue;
                    }
                    if sub.path().join("SKILL.md").is_file() {
                        by_category
                            .entry(name.clone())
                            .or_default()
                            .insert(sub_name);
                        found = true;
                    }
                }
            }
            if !found && path.join("SKILL.md").is_file() {
                by_category
                    .entry("general".to_owned())
                    .or_default()
                    .insert(name);
            }
        }
    }
    by_category
        .into_iter()
        .map(|(category, skills)| (category, skills.into_iter().collect()))
        .collect()
}

async fn run_loop<W: Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    ctx: &ChatContext,
) -> Result<(), RunError> {
    let mut app = App::new(ctx.profile_name.clone());
    app.model_name = ctx.model.clone();
    let tools_by_toolset = super::cli_tool_registry()
        .map(|registry| super::cli_tool_groups(&registry.definitions()))
        .unwrap_or_default();
    app.set_banner_data(
        tools_by_toolset,
        scan_skills(&ctx.skills_roots),
        ctx.session_id.clone(),
        ctx.context_length,
    );
    // First transcript block: expanded by the renderer into the
    // logo plus startup panel. It scrolls away naturally as turns
    // append below it; welcome/tip lines sit under the panel.
    app.append_line(BANNER_LINE);
    app.append_line(format!("Plain: {WELCOME_LINE}"));
    app.append_line(format!("Plain: {TIP_LINE}"));

    let shutdown = Arc::new(AtomicBool::new(false));
    let (key_tx, mut key_rx) = mpsc::channel::<InputEvent>(32);
    let reader_shutdown = shutdown.clone();
    let key_handle = tokio::task::spawn_blocking(move || produce_keys(key_tx, reader_shutdown));

    let (turn_tx, mut turn_rx) = mpsc::channel::<Result<(String, Option<usize>), String>>(4);
    // `/new`/`/resume`/`/model` rotate per-submit clones of the
    // base context; the base itself never changes.
    let mut session_override: Option<String> = None;
    let mut model_override: Option<String> = None;

    let mut outcome: Result<(), RunError> = Ok(());
    // Redraw only on events: keys, turn results, resizes, and --
    // while busy -- spinner ticks at the research cadence.
    if let Err(e) = terminal.draw(|frame| render(&app, frame)) {
        outcome = Err(RunError::Failed(e.to_string()));
    }
    let mut tick_interval = tokio::time::interval(Duration::from_millis(TICK_MS));
    let mut last_idle_secs = 0u64;
    'outer: loop {
        if outcome.is_err() {
            break;
        }
        tokio::select! {
            biased;
            maybe_key = key_rx.recv() => {
                match maybe_key {
                    None => break 'outer,
                    Some(InputEvent::Resize) => {}
                    Some(InputEvent::Key(key)) => {
                        match app.handle_key(key) {
                            Action::Quit => break 'outer,
                            Action::None => {}
                            Action::Submit(text) => {
                                let trimmed = text.trim();
                                let mut send_turn = true;
                                if trimmed.starts_with('/') {
                                    match handle_tui_command(
                                        &mut app,
                                        ctx,
                                        trimmed,
                                        &mut session_override,
                                        &mut model_override,
                                    ) {
                                        SlashOutcome::Quit => break 'outer,
                                        SlashOutcome::Handled => send_turn = false,
                                    }
                                }
                                if send_turn {
                                    let tx = turn_tx.clone();
                                    let mut turn_ctx = clone_context(ctx);
                                    turn_ctx.session_id = session_override
                                        .clone()
                                        .unwrap_or_else(|| ctx.session_id.clone());
                                    if let Some(m) = &model_override {
                                        turn_ctx.model = m.clone();
                                    }
                                    tokio::spawn(async move {
                                        let result =
                                            super::run_one_turn_with_usage(&turn_ctx, &text).await;
                                        let _ = tx.send(result).await;
                                    });
                                }
                            }
                        }
                    }
                }
            }
            maybe_turn = turn_rx.recv() => {
                match maybe_turn {
                    Some(Ok((reply, used))) => {
                        app.append_reply(&reply);
                        if used.is_some() {
                            app.ctx_used = used;
                        }
                    }
                    Some(Err(error)) => app.append_error(&error),
                    // The sender half is held for the whole loop, so
                    // a closed channel means the loop cannot go on.
                    None => break 'outer,
                }
            }
            _ = tick_interval.tick() => {
                if app.is_busy() {
                    app.tick();
                } else {
                    // Idle: redraw only when the whole-second clock
                    // (session duration, idle-since) rolls over.
                    let secs = app.session_elapsed().as_secs();
                    if secs == last_idle_secs {
                        continue 'outer;
                    }
                    last_idle_secs = secs;
                }
            }
        }
        if let Err(e) = terminal.draw(|frame| render(&app, frame)) {
            outcome = Err(RunError::Failed(e.to_string()));
            break;
        }
    }

    shutdown.store(true, Ordering::SeqCst);
    drop(key_rx);
    let _ = key_handle.await;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(ch: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(ch), KeyModifiers::CONTROL)
    }

    fn type_str(app: &mut App, text: &str) {
        for ch in text.chars() {
            assert_eq!(app.handle_key(key(KeyCode::Char(ch))), Action::None);
        }
    }

    fn app_with_lines(count: usize) -> App {
        let mut app = App::new("default");
        for i in 0..count {
            app.append_line(format!("line {i}"));
        }
        app
    }

    #[test]
    fn printable_chars_insert_at_cursor() {
        let mut app = App::new("default");
        type_str(&mut app, "ac");
        assert_eq!(app.input(), "ac");
        assert_eq!(app.cursor_chars(), 2);
        // Insert in the middle after moving the cursor left.
        app.handle_key(key(KeyCode::Left));
        app.handle_key(key(KeyCode::Char('b')));
        assert_eq!(app.input(), "abc");
        assert_eq!(app.cursor_chars(), 2);
    }

    #[test]
    fn backspace_deletes_before_cursor_and_stops_at_bounds() {
        let mut app = App::new("default");
        // Empty input: noop, no panic.
        assert_eq!(app.handle_key(key(KeyCode::Backspace)), Action::None);
        assert_eq!(app.input(), "");
        type_str(&mut app, "ab");
        app.handle_key(key(KeyCode::Backspace));
        assert_eq!(app.input(), "a");
        assert_eq!(app.cursor_chars(), 1);
        // Cursor at start: noop.
        app.handle_key(key(KeyCode::Left));
        app.handle_key(key(KeyCode::Backspace));
        assert_eq!(app.input(), "a");
        assert_eq!(app.cursor_chars(), 0);
    }

    #[test]
    fn cursor_moves_clamp_at_bounds() {
        let mut app = App::new("default");
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.cursor_chars(), 0);
        type_str(&mut app, "xy");
        app.handle_key(key(KeyCode::Right));
        assert_eq!(app.cursor_chars(), 2);
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.cursor_chars(), 1);
        app.handle_key(key(KeyCode::Left));
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.cursor_chars(), 0);
        app.handle_key(key(KeyCode::Right));
        assert_eq!(app.cursor_chars(), 1);
    }

    #[test]
    fn slash_submit_defers_to_runner_without_busy_or_user_row() {
        // Slash lines dispatch locally in the runner: the App must
        // not record a user turn or enter the busy state for them.
        let mut app = App::new("default");
        type_str(&mut app, "/help");
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(action, Action::Submit("/help".to_owned()));
        assert!(!app.is_busy());
        assert_eq!(app.input(), "");
        assert!(
            app.transcript().iter().all(|l| !l.starts_with("You:")),
            "slash lines never become user rows: {:?}",
            app.transcript()
        );
    }

    #[test]
    fn submit_clears_input_sets_busy_and_records_line() {
        let mut app = App::new("default");
        type_str(&mut app, "hello");
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(action, Action::Submit("hello".to_owned()));
        assert_eq!(app.input(), "");
        assert_eq!(app.cursor_chars(), 0);
        assert!(app.is_busy());
        assert_eq!(app.transcript(), ["You: hello"]);
    }

    #[test]
    fn empty_submit_is_noop() {
        let mut app = App::new("default");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert!(!app.is_busy());
        assert!(app.transcript().is_empty());
        // Whitespace-only input is also not submittable.
        type_str(&mut app, "   ");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert!(!app.is_busy());
        assert_eq!(app.input(), "   ");
    }

    #[test]
    fn submit_blocked_while_busy() {
        let mut app = App::new("default");
        type_str(&mut app, "first");
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit("first".to_owned())
        );
        type_str(&mut app, "second");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input(), "second");
        assert_eq!(app.transcript(), ["You: first"]);
    }

    #[test]
    fn reply_and_error_clear_busy() {
        let mut app = App::new("default");
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        app.append_reply("hello\nworld");
        assert!(!app.is_busy());
        assert_eq!(app.transcript(), ["You: hi", "Assistant: hello", "world"]);

        type_str(&mut app, "again");
        app.handle_key(key(KeyCode::Enter));
        app.append_error("boom");
        assert!(!app.is_busy());
        assert_eq!(
            app.transcript().last().map(String::as_str),
            Some("Error: boom")
        );
    }

    #[test]
    fn ctrl_c_quits_idle_and_busy() {
        let mut app = App::new("default");
        assert_eq!(app.handle_key(ctrl('c')), Action::Quit);
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        assert_eq!(app.handle_key(ctrl('c')), Action::Quit);
    }

    #[test]
    fn esc_quits_only_when_idle() {
        let mut app = App::new("default");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Quit);
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
        app.append_reply("done");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Quit);
    }

    #[test]
    fn scroll_clamps_at_both_ends() {
        let mut app = app_with_lines(25);
        // PageDown at the bottom is a noop.
        assert_eq!(app.handle_key(key(KeyCode::PageDown)), Action::None);
        assert_eq!(app.scroll_offset(), 0);
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(app.scroll_offset(), SCROLL_PAGE);
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(app.scroll_offset(), 2 * SCROLL_PAGE);
        app.handle_key(key(KeyCode::PageUp));
        // Clamped to len - 1, never past the first line.
        assert_eq!(app.scroll_offset(), 24);
        app.handle_key(key(KeyCode::PageDown));
        assert_eq!(app.scroll_offset(), 24 - SCROLL_PAGE);
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        assert_eq!(app.scroll_offset(), 0);
    }

    #[test]
    fn scroll_on_empty_transcript_stays_zero() {
        let mut app = App::new("default");
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(app.scroll_offset(), 0);
        assert!(app.visible_transcript(10).is_empty());
    }

    #[test]
    fn visible_transcript_pins_to_bottom_until_scrolled() {
        let mut app = app_with_lines(25);
        assert_eq!(app.visible_transcript(10).len(), 10);
        assert_eq!(app.visible_transcript(10)[9], "line 24");
        app.handle_key(key(KeyCode::PageUp));
        let visible = app.visible_transcript(10);
        assert_eq!(visible.len(), 10);
        assert_eq!(visible[0], "line 5");
        assert_eq!(visible[9], "line 14");
    }

    #[test]
    fn ctrl_u_clears_input_only() {
        let mut app = App::new("default");
        app.append_line("keep me");
        type_str(&mut app, "draft text");
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.handle_key(ctrl('u')), Action::None);
        assert_eq!(app.input(), "");
        assert_eq!(app.cursor_chars(), 0);
        assert_eq!(app.transcript(), ["keep me"]);
    }

    #[test]
    fn ctrl_l_clears_transcript_only() {
        let mut app = app_with_lines(3);
        type_str(&mut app, "draft");
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(app.handle_key(ctrl('l')), Action::None);
        assert!(app.transcript().is_empty());
        assert_eq!(app.scroll_offset(), 0);
        assert_eq!(app.input(), "draft");
    }

    #[test]
    fn release_events_and_unhandled_ctrl_chars_are_ignored() {
        let mut app = App::new("default");
        let mut release = KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE);
        release.kind = KeyEventKind::Release;
        assert_eq!(app.handle_key(release), Action::None);
        assert_eq!(app.input(), "");
        assert_eq!(app.handle_key(ctrl('a')), Action::None);
        assert_eq!(app.input(), "");
    }

    #[test]
    fn unicode_insert_and_backspace_by_char() {
        let mut app = App::new("default");
        type_str(&mut app, "aé");
        assert_eq!(app.cursor_chars(), 2);
        app.handle_key(key(KeyCode::Backspace));
        assert_eq!(app.input(), "a");
        assert_eq!(app.cursor_chars(), 1);
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.cursor_chars(), 0);
    }

    // -- Headless rendering (TestBackend) visual-parity tests --

    fn render_terminal(
        app: &App,
        width: u16,
        height: u16,
    ) -> Terminal<ratatui::backend::TestBackend> {
        let backend = ratatui::backend::TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| render(app, frame)).unwrap();
        terminal
    }

    fn buffer_text(terminal: &Terminal<ratatui::backend::TestBackend>) -> String {
        let buffer = terminal.backend().buffer().clone();
        let width = buffer.area.width as usize;
        let mut text = String::new();
        for row in buffer.content.chunks(width.max(1)) {
            for cell in row {
                text.push_str(cell.symbol());
            }
            text.push('\n');
        }
        text
    }

    fn row_text(terminal: &Terminal<ratatui::backend::TestBackend>, y: u16) -> String {
        let buffer = terminal.backend().buffer();
        let mut text = String::new();
        for x in buffer.area.left()..buffer.area.right() {
            text.push_str(buffer[(x, y)].symbol());
        }
        text
    }

    fn first_fg(terminal: &Terminal<ratatui::backend::TestBackend>, symbol: &str) -> Option<Color> {
        let buffer = terminal.backend().buffer();
        buffer
            .content
            .iter()
            .find(|cell| cell.symbol() == symbol)
            .map(|cell| cell.fg)
    }

    fn app_with_banner() -> App {
        let mut app = App::new("default");
        app.append_line(BANNER_LINE);
        app
    }

    fn submit(app: &mut App, text: &str) {
        type_str(app, text);
        assert!(matches!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit(_)
        ));
    }

    #[test]
    fn banner_renders_logo_panel_and_real_groups_at_wide_width() {
        let mut app = app_with_banner();
        app.set_banner_data(
            vec![
                (
                    "file".to_owned(),
                    vec![
                        "patch".to_owned(),
                        "read_file".to_owned(),
                        "search_files".to_owned(),
                        "write_file".to_owned(),
                    ],
                ),
                ("terminal".to_owned(), vec!["terminal".to_owned()]),
            ],
            vec![(
                "general".to_owned(),
                vec!["browser-visualization".to_owned()],
            )],
            "chat-demo".to_owned(),
            Some(128_000),
        );
        let terminal = render_terminal(&app, 170, 40);
        let text = buffer_text(&terminal);
        for row in LOGO_ART {
            assert!(
                text.lines().any(|line| line.trim() == row.trim()),
                "missing exact logo row: {row:?}\n{text}"
            );
        }
        // Border title carries version, date, stable channel, sha.
        assert!(text.contains("Hermes Agent v"), "{text}");
        assert!(text.contains("· stable · local "), "{text}");
        // Caduceus hero + left info lines.
        assert!(text.contains(CADUCEUS_ART[2]), "{text}");
        assert!(text.contains("128K context"), "{text}");
        assert!(text.contains("Session: chat-demo"), "{text}");
        // Right column: tools then skills, footer summary.
        assert!(text.contains("Available Tools"), "{text}");
        assert!(
            text.contains("file: patch, read_file, search_files, write_file"),
            "{text}"
        );
        assert!(text.contains("terminal: terminal"), "{text}");
        assert!(text.contains("Available Skills"), "{text}");
        assert!(text.contains("general: browser-visualization"), "{text}");
        assert!(
            text.contains("5 tools · 1 skills · /help for commands"),
            "{text}"
        );
    }

    #[test]
    fn banner_without_logo_at_80_cols_still_renders_panel() {
        let app = app_with_banner();
        let terminal = render_terminal(&app, 80, 30);
        let text = buffer_text(&terminal);
        assert!(text.contains("Hermes Agent"), "{text}");
        assert!(text.contains("Available Tools"), "{text}");
        assert!(text.contains("No skills installed"), "{text}");
        assert!(
            text.contains("0 tools · 0 skills · /help for commands"),
            "{text}"
        );
        // Logo art needs 95+ columns (Python gate).
        assert!(!text.contains(LOGO_ART[0].trim_end()), "{text}");
        assert!(
            !app.transcript()
                .iter()
                .any(|line| line.starts_with("You: "))
        );
        assert!(!text.contains("no messages"), "{text}");
    }

    #[test]
    fn composer_shows_prompt_glyph_and_launch_placeholder() {
        let app = app_with_banner();
        let terminal = render_terminal(&app, 80, 24);
        let text = buffer_text(&terminal);
        // Fresh launch shows the Python first placeholder exactly;
        // it rotates after the first submitted prompt.
        assert_eq!(
            app.placeholder(),
            "Set a reminder or schedule a recurring task"
        );
        assert!(text.contains(app.placeholder()), "{text}");
        let composer_row = row_text(&terminal, 21);
        assert!(composer_row.contains('❯'), "{composer_row}");
        // With no user turn yet, the only ❯ is the composer prompt.
        assert_eq!(first_fg(&terminal, "❯"), Some(PROMPT));
    }

    #[test]
    fn busy_empty_composer_shows_interrupt_placeholder_after_first_turn() {
        let mut app = app_with_banner();
        submit(&mut app, "hi");
        app.append_reply("hello");
        submit(&mut app, "again");
        assert!(app.is_busy());
        let terminal = render_terminal(&app, 80, 24);
        let text = buffer_text(&terminal);
        assert!(text.contains(BUSY_PLACEHOLDER), "{text}");
    }

    #[test]
    fn status_bar_matches_classic_shape_idle_and_after_turn() {
        let mut app = app_with_banner();
        app.model_name = "openai/gpt-4o-mini".to_owned();
        let terminal = render_terminal(&app, 170, 30);
        let status_row = row_text(&terminal, 29);
        assert!(status_row.contains('☤'), "{status_row}");
        assert!(status_row.contains("gpt-4o-mini"), "{status_row}");
        assert!(status_row.contains("ctx --"), "{status_row}");
        assert!(status_row.contains("[░░░░░░░░░░] --"), "{status_row}");
        assert!(status_row.contains("⏲ 0s"), "{status_row}");
        assert!(status_row.contains(" · "), "{status_row}");
        assert!(!status_row.contains("profile:"), "{status_row}");
        // Rules bracket the composer directly above the bar.
        assert!(row_text(&terminal, 26).contains('─'));
        assert!(row_text(&terminal, 28).contains('─'));
        // After a turn: ctx estimate + frozen prompt timer appear.
        submit(&mut app, "hi");
        app.append_reply("hello");
        app.ctx_used = Some(2_500);
        app.context_length = Some(128_000);
        let status_row = row_text(&render_terminal(&app, 170, 30), 29);
        assert!(status_row.contains("ctx 2.5k/128k"), "{status_row}");
        assert!(
            status_row.contains("[░░░░░░░░░░] 1%") || status_row.contains("1%"),
            "{status_row}"
        );
        // Turn finished: idle-since segment appears (the frozen
        // prompt timer is near zero for an instant test reply).
        assert!(status_row.contains("✓ 0s"), "{status_row}");
    }

    #[test]
    fn role_gutters_and_colors_match_research() {
        let mut app = app_with_banner();
        submit(&mut app, "hello there");
        app.append_reply("hi back");
        let terminal = render_terminal(&app, 80, 24);
        let text = buffer_text(&terminal);
        assert!(text.contains("❯ hello there"), "{text}");
        assert!(text.contains("┊ hi back"), "{text}");
        assert_eq!(first_fg(&terminal, "❯"), Some(LABEL));
        assert_eq!(first_fg(&terminal, "┊"), Some(BORDER));
        // No literal legacy role words are rendered.
        assert!(!text.contains("You:"), "{text}");
        assert!(!text.contains("Assistant:"), "{text}");
    }

    #[test]
    fn assistant_markdown_lite_strips_markers_and_styles_text() {
        let mut app = app_with_banner();
        submit(&mut app, "docs please");
        app.append_reply(
            "# Title\n\n- first item\n\n```rust\nlet x = 1;\n```\n\nsome **bold** and `code` here",
        );
        let terminal = render_terminal(&app, 100, 30);
        let text = buffer_text(&terminal);
        assert!(text.contains("Title"), "{text}");
        assert!(!text.contains("# Title"), "{text}");
        assert!(text.contains("• first item"), "{text}");
        assert!(text.contains("─ rust"), "{text}");
        assert!(text.contains("let x = 1;"), "{text}");
        assert!(!text.contains("```"), "{text}");
        assert!(text.contains("some bold and code here"), "{text}");
        assert!(!text.contains("**bold**"), "{text}");
    }

    #[test]
    fn spinner_frame_advances_between_ticks_while_busy() {
        let mut app = app_with_banner();
        submit(&mut app, "hi");
        let first = buffer_text(&render_terminal(&app, 80, 24));
        // Face 0 contains combining accents that split across cells
        // in the test buffer, so assert on its stable opening + verb.
        assert!(first.contains("(｡"), "{first}");
        assert!(first.contains("pondering…"), "{first}");
        // Face and verb rotate together every 25 ticks (2500ms).
        for _ in 0..25 {
            app.tick();
        }
        assert_eq!(app.tick_count(), 25);
        let second = buffer_text(&render_terminal(&app, 80, 24));
        assert!(second.contains("(◔_◔)"), "{second}");
        assert!(!second.contains("pondering…"), "{second}");
        assert!(second.contains("contemplating…"), "{second}");
    }

    #[test]
    fn model_labels_and_duration_formatting_match_python() {
        assert_eq!(status_model_label("openai/gpt-4o-mini"), "gpt-4o-mini");
        assert_eq!(
            status_model_label("deepseek/DeepSeek-V4.1-Flash-1017"),
            "DeepSeek-V4.1-Flash-1017"
        );
        assert_eq!(banner_model_label("x/model.gguf"), "model");
        assert_eq!(format_context_length(128_000), "128K");
        assert_eq!(format_context_length(1_048_576), "1M");
        assert_eq!(format_context_length(999), "999");
        assert_eq!(compact_number(2_500), "2.5k");
        assert_eq!(compact_number(128_000), "128k");
        assert_eq!(ctx_bar(None), "░░░░░░░░░░");
        assert_eq!(ctx_bar(Some(50)), "█████░░░░░");
        assert_eq!(fmt_duration(Duration::from_secs(9)), "9s");
        assert_eq!(fmt_duration(Duration::from_secs(65)), "1m 5s");
        assert_eq!(fmt_duration(Duration::from_secs(3661)), "1h 1m");
        assert_eq!(pad_verb("musing").chars().count(), 14);
        assert!(pad_verb("musing").starts_with("musing…"));
    }

    #[test]
    fn banner_pack_and_truncate_match_python_helpers() {
        let names: Vec<String> = ["alpha", "beta", "gamma", "delta"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(pack_skill_names(&names, 100), "alpha, beta, gamma, delta");
        assert_eq!(pack_skill_names(&names, 12), "alpha, +3 more");
        let tools: Vec<String> = [
            "mobile_alarm_cancel",
            "mobile_alarm_create",
            "mobile_alarm_list",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let truncated = truncate_tool_names(&tools);
        assert_eq!(truncated.len(), 3);
        assert_eq!(truncated[2], None);
        let few = vec!["read_file".to_owned()];
        assert_eq!(
            truncate_tool_names(&few),
            vec![Some("read_file".to_owned())]
        );
    }
}
