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

use std::fmt;
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use tokio::sync::mpsc;

use super::ChatContext;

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
        }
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
        self.busy = false;
        self.clamp_scroll();
    }

    /// Append a turn error line and mark the turn done.
    pub fn append_error(&mut self, error: &str) {
        self.transcript.push(format!("Error: {error}"));
        self.busy = false;
        self.clamp_scroll();
    }

    /// The transcript slice visible in a window `height` lines tall,
    /// honouring the bottom-relative scroll offset.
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
                self.transcript.push(format!("You: {text}"));
                self.input.clear();
                self.cursor = 0;
                self.busy = true;
                self.scroll_offset = 0;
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
        store: ctx.store.clone(),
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

fn render(app: &App, frame: &mut ratatui::Frame) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(0),
            Constraint::Length(3),
        ])
        .split(frame.area());

    let state = if app.is_busy() { "working..." } else { "ready" };
    let status = format!(
        "profile: {} | {state} | Enter send | Ctrl+C/Esc quit | PgUp/PgDn scroll | Ctrl+U clear input | Ctrl+L clear transcript",
        app.profile_name()
    );
    frame.render_widget(
        Paragraph::new(status).style(Style::default().add_modifier(Modifier::BOLD)),
        chunks[0],
    );

    let height = chunks[1].height.saturating_sub(2) as usize;
    let lines: Vec<Line> = app
        .visible_transcript(height)
        .iter()
        .map(|line| Line::from(line.clone()))
        .collect();
    frame.render_widget(
        Paragraph::new(lines)
            .block(Block::default().borders(Borders::ALL).title(" Transcript "))
            .wrap(Wrap { trim: false }),
        chunks[1],
    );

    let input_area = chunks[2];
    let inner_width = input_area.width.saturating_sub(2) as usize;
    let chars: Vec<char> = app.input().chars().collect();
    let cursor = app.cursor_chars();
    let start = if inner_width == 0 || cursor < inner_width {
        0
    } else {
        cursor + 1 - inner_width
    };
    let end = (start + inner_width).min(chars.len());
    let visible: String = chars[start..end].iter().collect();
    frame.render_widget(
        Paragraph::new(visible).block(Block::default().borders(Borders::ALL).title(" Message ")),
        input_area,
    );
    if inner_width > 0 && input_area.height > 0 {
        let x = input_area.x + 1 + (cursor - start) as u16;
        let y = input_area.y + 1;
        frame.set_cursor_position((x, y));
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

async fn run_loop<W: Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    ctx: &ChatContext,
) -> Result<(), RunError> {
    let mut app = App::new(ctx.profile_name.clone());
    app.append_line(format!("Hermes TUI - profile {}", ctx.profile_name));
    app.append_line("Type a message and press Enter. Ctrl+C quits.");

    let shutdown = Arc::new(AtomicBool::new(false));
    let (key_tx, mut key_rx) = mpsc::channel::<InputEvent>(32);
    let reader_shutdown = shutdown.clone();
    let key_handle = tokio::task::spawn_blocking(move || produce_keys(key_tx, reader_shutdown));

    let (turn_tx, mut turn_rx) = mpsc::channel::<Result<String, String>>(4);

    let mut outcome: Result<(), RunError> = Ok(());
    'outer: loop {
        if let Err(e) = terminal.draw(|frame| render(&app, frame)) {
            outcome = Err(RunError::Failed(e.to_string()));
            break;
        }
        tokio::select! {
            biased;
            maybe_key = key_rx.recv() => {
                match maybe_key {
                    None => break 'outer,
                    Some(InputEvent::Resize) => continue 'outer,
                    Some(InputEvent::Key(key)) => {
                        match app.handle_key(key) {
                            Action::Quit => break 'outer,
                            Action::None => {}
                            Action::Submit(text) => {
                                let tx = turn_tx.clone();
                                let turn_ctx = clone_context(ctx);
                                tokio::spawn(async move {
                                    let result = super::run_one_turn(&turn_ctx, &text).await;
                                    let _ = tx.send(result).await;
                                });
                            }
                        }
                    }
                }
            }
            maybe_turn = turn_rx.recv() => {
                match maybe_turn {
                    Some(Ok(reply)) => app.append_reply(&reply),
                    Some(Err(error)) => app.append_error(&error),
                    // The sender half is held for the whole loop, so
                    // a closed channel means the loop cannot go on.
                    None => break 'outer,
                }
            }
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
}
