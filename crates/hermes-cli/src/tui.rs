//! Embedded full-screen terminal chat client (`hermes-agent tui`).
//!
//! The pure [`App`] reducer (`handle_key` -> [`Action`]) is separated
//! from terminal IO so the editing/scroll/submit logic is unit-testable
//! headless. Terminal IO runs a crossterm key-reader on a blocking
//! thread feeding an async loop (same pattern as the reedline REPL:
//! blocking terminal reads never run on a runtime worker), and each
//! submitted turn runs on a spawned tokio task calling the existing
//! in-process `run_one_turn` path. While a turn runs, a
//! [`hermes_agent::TurnObserver`] forwards live text/tool fragments
//! into the runner, which renders streaming rows; when the turn
//! finishes the final reply replaces them, and a failed turn
//! appends an error line. Nothing here panics on IO or turn errors.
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

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph};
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

/// Transcript lines scrolled per mouse-wheel notch.
const WHEEL_LINES: usize = 3;

/// List rows moved per mouse-wheel notch over a picker overlay.
const WHEEL_OVERLAY_ROWS: i64 = 1;

/// Environment switches for boot-time mouse capture (mirrors the
/// upstream Ink env precedence): explicit tracking mode first,
/// then the disable flag, then Termux defaults off.
const MOUSE_TRACKING_ENV: &str = "HERMES_TUI_MOUSE_TRACKING";
const MOUSE_DISABLE_ENV: &str = "HERMES_TUI_DISABLE_MOUSE";
const TERMUX_VERSION_ENV: &str = "TERMUX_VERSION";

/// `make_transport`'s built-in OpenAI base URL when neither the
/// shell nor config sets one.
const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

/// Terminal backends offered by the setup wizard (upstream
/// `setup_terminal.py` picker order).
const SETUP_TERMINAL_BACKENDS: &[&str] = &["local", "docker", "modal", "daytona", "vercel", "ssh"];

/// `display.tool_progress` values the setup wizard accepts.
const SETUP_TOOL_PROGRESS_VALUES: &[&str] = &["off", "new", "all", "verbose", "log"];

/// Setup wizard agent defaults (upstream `_apply_default_agent_settings`
/// quick path and the 0.50 compression default).
const SETUP_FIRST_RUN_MAX_TURNS: &str = "150";
const SETUP_DEFAULT_MAX_TURNS: &str = "90";
const SETUP_DEFAULT_COMPRESSION: &str = "0.50";
const SETUP_COMPRESSION_MIN: f64 = 0.50;
const SETUP_COMPRESSION_MAX: f64 = 0.95;

/// Suffix stamped on setup backups (`<file>.bak-setup-<unix>`).
const SETUP_BACKUP_SUFFIX: &str = ".bak-setup-";

/// `/queue` usage line for malformed verbs.
const QUEUE_USAGE: &str =
    "Usage: /queue [list|clear|add <prompt>|edit <n> <prompt>|rm <n>|move <a> <b>]";

/// Built-in dashboard themes (names mirror the daemon's
/// `BUILTIN_THEMES` table); `/theme` only ever sets these or a
/// user theme from `<profile>/dashboard-themes/`.
const DASHBOARD_BUILTIN_THEMES: &[&str] = &[
    "default",
    "default-large",
    "nous-blue",
    "midnight",
    "ember",
    "mono",
    "cyberpunk",
    "rose",
];

/// Default Nous portal URL when a key is configured but config
/// sets no `portal.portal_url` (mirrors the daemon portal API).
const NOUS_PORTAL_DEFAULT_URL: &str = "https://portal.nousresearch.com";
/// Nous subscription management page (mirrors the daemon portal API).
const NOUS_SUBSCRIPTION_URL: &str = "https://portal.nousresearch.com/manage-subscription";

/// Memory entry delimiter in `MEMORY.md`/`USER.md` files.
const MEMORY_ENTRY_DELIMITER: &str = "\n§\n";
/// Entries previewed by `/journey` at most.
const JOURNEY_MEMORY_PREVIEW_MAX: usize = 10;
/// Chars kept per `/journey` memory preview line.
const JOURNEY_MEMORY_CLIP: usize = 80;

/// Harness rows recorded in the picker while rendering so a later
/// mouse click can hit-test against the exact drawn geometry:
/// (row y, first drawn x, one past last drawn x, filtered index).
type OverlayHit = (u16, u16, u16, usize);

/// What [`App::handle_key`] decided a key press means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Key handled (or ignored) with no externally visible effect.
    None,
    /// Submit this (non-empty, non-whitespace) input as a chat turn.
    Submit(String),
    /// Quit the TUI.
    Quit,
    /// Interrupt the running turn (Ctrl-C/Esc while busy, `/stop`).
    Interrupt,
    /// An overlay picker confirmed this value.
    OverlaySelect(OverlayKind, String),
    /// The setup wizard reached its Review step confirmed: the
    /// runner applies the draft transaction (writes + notices).
    SetupConfirm,
}

/// Runtime TUI palette subset a `/skin` can repaint: picker box,
/// setup box, rules-adjacent accents, and the composer prompt.
/// The `default` skin's hexes reproduce the compile-time gold
/// palette exactly, so default rendering is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SkinPalette {
    title: Color,
    accent: Color,
    border: Color,
    prompt: Color,
}

impl SkinPalette {
    /// The built-in `default` skin (upstream hexes, which match
    /// the `theme` consts: title `#FFD700`, accent `#FFBF00`,
    /// border `#CD7F32`, prompt `#FFF8DC`).
    const DEFAULT: SkinPalette = SkinPalette {
        title: PRIMARY,
        accent: ACCENT,
        border: BORDER,
        prompt: PROMPT,
    };
}

/// Built-in skins as `(name, title, accent, border, prompt)` hex
/// values copied from upstream `skin_engine._BUILTIN_SKINS`.
const BUILTIN_SKINS: &[(&str, &str, &str, &str, &str)] = &[
    ("default", "#FFD700", "#FFBF00", "#CD7F32", "#FFF8DC"),
    ("ares", "#C7A96B", "#DD4A3A", "#A93333", "#F1E6CF"),
    ("mono", "#E6EDF3", "#AAAAAA", "#5E5E5E", "#C9D1D9"),
    ("slate", "#7EB8F6", "#8EA8FF", "#4169E1", "#C9D1D9"),
    ("daylight", "#0F172A", "#1D4ED8", "#2563EB", "#111827"),
    ("warm-lightmode", "#5C3D11", "#8B4513", "#8B6914", "#2C1810"),
    ("poseidon", "#A9DFFF", "#5DB8F5", "#2A6FB9", "#EAF7FF"),
    ("sisyphus", "#F5F5F5", "#E7E7E7", "#B7B7B7", "#F5F5F5"),
    ("charizard", "#FFD39A", "#F29C38", "#C75B1D", "#FFF0D4"),
];

/// Parse a `#RRGGBB` hex color; anything else is `None`.
fn hex_color(text: &str) -> Option<Color> {
    let hex = text.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(hex.get(0..2)?, 16).ok()?;
    let g = u8::from_str_radix(hex.get(2..4)?, 16).ok()?;
    let b = u8::from_str_radix(hex.get(4..6)?, 16).ok()?;
    Some(Color::Rgb(r, g, b))
}

/// Palette for a built-in skin name.
fn builtin_skin_palette(name: &str) -> Option<SkinPalette> {
    let row = BUILTIN_SKINS.iter().find(|(n, ..)| *n == name)?;
    Some(SkinPalette {
        title: hex_color(row.1)?,
        accent: hex_color(row.2)?,
        border: hex_color(row.3)?,
        prompt: hex_color(row.4)?,
    })
}

/// User skin names from `<profile>/skins/*.yaml` (file stems,
/// sorted by the directory walk order made deterministic here).
fn user_skin_names(home: &std::path::Path) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(entries) = std::fs::read_dir(home.join("skins")) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("yaml")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            {
                names.push(stem.to_owned());
            }
        }
    }
    names.sort();
    names
}

/// Palette for `name`: built-ins first, then a user skin file
/// whose `colors` carry any of the four repaint keys (missing
/// keys fall back to the default palette's value).
fn skin_palette_for(home: &std::path::Path, name: &str) -> Option<SkinPalette> {
    if let Some(palette) = builtin_skin_palette(name) {
        return Some(palette);
    }
    let path = home.join("skins").join(format!("{name}.yaml"));
    let text = std::fs::read_to_string(&path).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let colors = value.get("colors")?;
    let pick = |key: &str, fallback: Color| -> Color {
        colors
            .get(key)
            .and_then(serde_json::Value::as_str)
            .and_then(hex_color)
            .unwrap_or(fallback)
    };
    let default = SkinPalette::DEFAULT;
    Some(SkinPalette {
        title: pick("banner_title", default.title),
        accent: pick("banner_accent", default.accent),
        border: pick("banner_border", default.border),
        prompt: pick("prompt", default.prompt),
    })
}

/// All skin names `/skin` accepts (built-ins, then user files).
fn all_skin_names(home: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = BUILTIN_SKINS
        .iter()
        .map(|(n, ..)| (*n).to_owned())
        .collect();
    for user in user_skin_names(home) {
        if !names.contains(&user) {
            names.push(user);
        }
    }
    names
}

/// One wizard step. Picker steps are `Model`/`Terminal`/
/// `Deferred`; text steps edit `SetupWizard::text`; `Review`
/// confirms the whole transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SetupStep {
    Model,
    CustomModel,
    BaseUrl,
    ApiKey,
    Terminal,
    MaxTurns,
    Compression,
    ToolProgress,
    Deferred,
    Review,
}

impl SetupStep {
    fn title(self) -> &'static str {
        match self {
            SetupStep::Model => "Model & provider",
            SetupStep::CustomModel => "Custom model",
            SetupStep::BaseUrl => "Base URL (optional)",
            SetupStep::ApiKey => "API key",
            SetupStep::Terminal => "Terminal backend",
            SetupStep::MaxTurns => "Max turns",
            SetupStep::Compression => "Compression threshold",
            SetupStep::ToolProgress => "Tool progress",
            SetupStep::Deferred => "Messaging, tools, voice",
            SetupStep::Review => "Review & confirm",
        }
    }

    fn is_text(self) -> bool {
        matches!(
            self,
            SetupStep::CustomModel
                | SetupStep::BaseUrl
                | SetupStep::ApiKey
                | SetupStep::MaxTurns
                | SetupStep::Compression
                | SetupStep::ToolProgress
        )
    }
}

/// In-memory wizard values only; nothing reaches disk until the
/// Review step confirms the transaction.
#[derive(Debug, Clone)]
struct SetupDraft {
    model: String,
    custom_model: bool,
    base_url: String,
    /// Entered key (draft-only until confirm; never rendered raw).
    api_key: Option<String>,
    terminal: String,
    max_turns: String,
    compression: String,
    tool_progress: String,
}

/// Interactive `/setup` wizard state (see `handle_setup_key`).
#[derive(Debug, Clone)]
struct SetupWizard {
    step: SetupStep,
    draft: SetupDraft,
    /// Profile home every write targets (own profile only).
    home: PathBuf,
    /// Current text-step buffer (masked when the step is `ApiKey`).
    text: String,
    model_selected: usize,
    terminal_selected: usize,
    /// Last validation error, rendered in the wizard footer.
    error: Option<String>,
}

/// Sentinel picker values for the model step's non-list rows.
const SETUP_MODEL_CUSTOM: &str = "__custom__";
const SETUP_MODEL_KEEP: &str = "__keep__";

/// Which picker an [`Overlay`] serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OverlayKind {
    Model,
    Session,
    Provider,
}

/// Modal picker state: filterable list, `↑↓` + Enter, Esc closes.
#[derive(Debug, Clone)]
pub(crate) struct Overlay {
    kind: OverlayKind,
    title: String,
    /// `(value, label)` rows in display order.
    items: Vec<(String, String)>,
    selected: usize,
    filter: String,
}

impl Overlay {
    fn filtered(&self) -> Vec<&(String, String)> {
        if self.filter.is_empty() {
            return self.items.iter().collect();
        }
        let needle = self.filter.to_lowercase();
        self.items
            .iter()
            .filter(|(value, label)| {
                value.to_lowercase().contains(&needle) || label.to_lowercase().contains(&needle)
            })
            .collect()
    }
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
    /// Last submitted user prompt (the `/retry` target).
    last_user_text: String,
    /// Live streaming rows for the in-flight turn (text fragments
    /// merged in arrival order, tool calls with pending state);
    /// cleared when the turn finishes and the final reply lands.
    live_rows: Vec<LiveRow>,
    /// Open picker overlay, when one is showing.
    overlay: Option<Overlay>,
    /// `/verbose`: reasoning rows render while a turn streams.
    verbose: bool,
    /// `/timestamps`: `[HH:MM]` prefixes on new transcript rows.
    show_timestamps: bool,
    /// Drafts submitted with Enter while a turn runs, drained one
    /// per turn completion by the runner (`/queue` lists them).
    queue: VecDeque<String>,
    /// `/details`: live pending tool rows show their args tail.
    show_tool_args: bool,
    /// `/statusbar`: the bottom status bar renders.
    show_statusbar: bool,
    /// Queue index loaded into the composer for editing
    /// (Up/Down cycles queued drafts; Esc cancels, Ctrl-X
    /// deletes). While set, the runner pauses queue draining.
    queue_edit: Option<usize>,
    /// Open `/setup` wizard, when one is showing.
    setup: Option<SetupWizard>,
    /// Mouse capture active (`/mouse` toggles at runtime; the
    /// boot default comes from the mouse env switches).
    mouse_enabled: bool,
    /// Active `/skin` name and its repaint palette.
    skin_name: String,
    skin: SkinPalette,
    /// Picker row geometry recorded by the last draw, for mouse
    /// hit-testing (`render` takes `&App`, hence `RefCell`).
    overlay_hits: RefCell<Vec<OverlayHit>>,
}

/// One live turn row: streamed assistant text, or a tool call.
#[derive(Debug, Clone)]
enum LiveRow {
    Text(String),
    Reasoning(String),
    Tool {
        name: String,
        args: String,
        result: Option<(bool, String)>,
    },
}

/// Boot-time mouse default from an env lookup (split out so
/// tests can pin the precedence without mutating process env):
/// explicit tracking mode wins (`off`/`none`/`0`/`false`
/// disable, anything else enables), then the disable flag,
/// then Termux defaults off; otherwise on.
fn mouse_enabled_from(get: &dyn Fn(&str) -> Option<String>) -> bool {
    if let Some(mode) = get(MOUSE_TRACKING_ENV) {
        let mode = mode.trim().to_lowercase();
        if !mode.is_empty() {
            return !matches!(mode.as_str(), "off" | "none" | "0" | "false");
        }
    }
    if get(MOUSE_DISABLE_ENV).is_some() {
        return false;
    }
    if get(TERMUX_VERSION_ENV).is_some() {
        return false;
    }
    true
}

/// Boot-time mouse default from the process environment.
fn mouse_default_enabled() -> bool {
    mouse_enabled_from(&|name| std::env::var(name).ok())
}

/// Model-step picker values: the known models, then the custom
/// and keep-current sentinel rows.
fn setup_model_values() -> Vec<&'static str> {
    let mut values: Vec<&'static str> = super::KNOWN_MODELS.iter().map(|(name, _)| *name).collect();
    values.push(SETUP_MODEL_CUSTOM);
    values.push(SETUP_MODEL_KEEP);
    values
}

/// Terminal-step rows: the known backends, with the draft's
/// current backend prepended when it is not one of them (so an
/// exotic configured value stays selectable as keep-current).
fn setup_terminal_items(current: &str) -> Vec<String> {
    let mut items: Vec<String> = SETUP_TERMINAL_BACKENDS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    if !items.iter().any(|item| item == current) {
        items.insert(0, current.to_owned());
    }
    items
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
            last_user_text: String::new(),
            live_rows: Vec::new(),
            overlay: None,
            verbose: false,
            show_timestamps: false,
            queue: VecDeque::new(),
            show_tool_args: true,
            show_statusbar: true,
            queue_edit: None,
            setup: None,
            mouse_enabled: mouse_default_enabled(),
            skin_name: "default".to_owned(),
            skin: SkinPalette::DEFAULT,
            overlay_hits: RefCell::new(Vec::new()),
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
        self.live_rows.clear();
    }

    /// Fold one live streaming update into the in-flight rows:
    /// text fragments merge into the trailing text row, argument
    /// fragments append to the matching pending tool row.
    pub fn on_live(&mut self, event: LiveEvent) {
        match event {
            LiveEvent::Text(fragment) => match self.live_rows.last_mut() {
                Some(LiveRow::Text(text)) => text.push_str(&fragment),
                _ => self.live_rows.push(LiveRow::Text(fragment)),
            },
            LiveEvent::Reasoning(fragment) => match self.live_rows.last_mut() {
                Some(LiveRow::Reasoning(text)) => text.push_str(&fragment),
                _ => self.live_rows.push(LiveRow::Reasoning(fragment)),
            },
            LiveEvent::ToolStart(name) => self.live_rows.push(LiveRow::Tool {
                name,
                args: String::new(),
                result: None,
            }),
            LiveEvent::ToolArgs(name, fragment) => {
                let pending = self.live_rows.iter_mut().rev().find_map(|row| match row {
                    LiveRow::Tool {
                        name: row_name,
                        args,
                        result: None,
                    } if *row_name == name => Some(args),
                    _ => None,
                });
                match pending {
                    Some(args) => {
                        if args.len() < 500 {
                            args.push_str(&fragment);
                        }
                    }
                    None => self.live_rows.push(LiveRow::Tool {
                        name,
                        args: fragment,
                        result: None,
                    }),
                }
            }
            LiveEvent::ToolResult {
                name,
                is_error,
                preview,
            } => {
                let pending = self.live_rows.iter_mut().rev().find_map(|row| match row {
                    LiveRow::Tool {
                        name: row_name,
                        result,
                        ..
                    } if *row_name == name && result.is_none() => Some(result),
                    _ => None,
                });
                match pending {
                    Some(slot) => *slot = Some((is_error, preview)),
                    None => self.live_rows.push(LiveRow::Tool {
                        name,
                        args: String::new(),
                        result: Some((is_error, preview)),
                    }),
                }
            }
        }
        self.clamp_scroll();
    }

    /// `[HH:MM]` UTC prefix when timestamps are on.
    fn stamp(&self, text: &str) -> String {
        if self.show_timestamps {
            format!("[{}] {text}", hhmm_utc())
        } else {
            text.to_owned()
        }
    }

    /// Trim the transcript back to just before the last `You:` row
    /// carrying `text` (the `/retry` UI half; the store half is
    /// `StoreHolder::undo_last_exchange`).
    pub fn trim_last_exchange(&mut self, text: &str) {
        let needle = format!("You: {text}");
        let stamped_suffix = format!("] {text}");
        let pos = self.transcript.iter().rposition(|line| {
            line == &needle || (line.starts_with("You: [") && line.ends_with(&stamped_suffix))
        });
        if let Some(pos) = pos {
            self.transcript.truncate(pos);
        }
        self.live_rows.clear();
        self.clamp_scroll();
    }

    /// Begin one user turn in the UI: record the prompt, push the
    /// `You:` row, and enter the busy state. Callers guarantee the
    /// previous turn has finished (idle Enter, queue drain, retry,
    /// steer resubmit all funnel through here).
    pub fn begin_turn(&mut self, text: &str) {
        self.last_user_text = text.to_owned();
        let stamped = self.stamp(text);
        self.transcript.push(format!("You: {stamped}"));
        self.busy = true;
        self.busy_since = Some(Instant::now());
        self.scroll_offset = 0;
        self.prompt_count += 1;
    }

    /// Number of drafts waiting in the submit queue.
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Pop the oldest queued draft (the runner drains one per
    /// completed turn).
    pub fn dequeue_queued(&mut self) -> Option<String> {
        self.queue.pop_front()
    }

    /// Drop every queued draft; returns how many were removed.
    pub fn clear_queue(&mut self) -> usize {
        let removed = self.queue.len();
        self.queue.clear();
        removed
    }

    /// `/queue` listing lines (numbered, FIFO order).
    pub fn queue_lines(&self) -> Vec<String> {
        if self.queue.is_empty() {
            return vec!["Queue is empty.".to_owned()];
        }
        let mut lines = vec![format!("Queued ({}):", self.queue.len())];
        for (index, text) in self.queue.iter().enumerate() {
            lines.push(format!("{}. {text}", index + 1));
        }
        lines
    }

    /// Whether a queued draft is loaded into the composer for
    /// editing (the runner pauses draining while this is set).
    pub fn is_editing_queue(&self) -> bool {
        self.queue_edit.is_some()
    }

    /// 0-based index being edited, when one is.
    pub fn queue_edit_index(&self) -> Option<usize> {
        self.queue_edit
    }

    /// Enqueue one draft at the tail (FIFO); `false` when the
    /// text is blank.
    pub fn queue_enqueue(&mut self, text: &str) -> bool {
        if text.trim().is_empty() {
            return false;
        }
        self.queue.push_back(text.to_owned());
        true
    }

    /// Replace the queued draft at 0-based `index`; `false` when
    /// out of range. Editing that index refreshes the composer.
    pub fn queue_replace(&mut self, index: usize, text: &str) -> bool {
        let Some(slot) = self.queue.get_mut(index) else {
            return false;
        };
        *slot = text.to_owned();
        if self.queue_edit == Some(index) {
            self.input = text.to_owned();
            self.cursor = self.input.len();
        }
        true
    }

    /// Remove the queued draft at 0-based `index`; `false` when
    /// out of range. Fixing up an in-progress edit index keeps
    /// the composer text if the edited item itself was removed
    /// by a slash verb (edit mode ends; the text stays draft).
    pub fn queue_remove(&mut self, index: usize) -> bool {
        if index >= self.queue.len() {
            return false;
        }
        self.queue.remove(index);
        match self.queue_edit {
            Some(edit) if edit == index => self.queue_edit = None,
            Some(edit) if edit > index => self.queue_edit = Some(edit - 1),
            _ => {}
        }
        true
    }

    /// Move the queued draft at 0-based `from` to 0-based `to`;
    /// `false` when either index is out of range.
    pub fn queue_move(&mut self, from: usize, to: usize) -> bool {
        if from >= self.queue.len() || to >= self.queue.len() || from == to {
            return from == to && from < self.queue.len();
        }
        let Some(item) = self.queue.remove(from) else {
            return false;
        };
        self.queue.insert(to, item);
        if let Some(edit) = self.queue_edit {
            self.queue_edit = Some(match edit {
                e if e == from => to,
                e if from < e && e <= to => e - 1,
                e if to <= e && e < from => e + 1,
                e => e,
            });
        }
        true
    }

    /// Cycle queue editing: `delta -1` (Up) starts at the first
    /// queued draft (or wraps to the previous), `+1` (Down) at
    /// the last (or wraps to the next). Loads the draft into the
    /// composer. Returns `false` when the queue is empty.
    pub fn cycle_queue_edit(&mut self, delta: i64) -> bool {
        if self.queue.is_empty() {
            return false;
        }
        let len = self.queue.len() as i64;
        let next = match self.queue_edit {
            None if delta < 0 => 0i64,
            None => len - 1,
            Some(edit) => (edit as i64 + delta).rem_euclid(len),
        } as usize;
        self.queue_edit = Some(next);
        self.input = self.queue[next].clone();
        self.cursor = self.input.len();
        true
    }

    /// Cancel queue editing: the loaded draft is dropped from
    /// the composer and the queue itself is untouched.
    pub fn cancel_queue_edit(&mut self) {
        self.queue_edit = None;
        self.input.clear();
        self.cursor = 0;
    }

    /// Delete the queued draft under edit (Ctrl-X) and clear the
    /// composer. Returns `false` when not editing.
    pub fn delete_edited_queue_item(&mut self) -> bool {
        let Some(index) = self.queue_edit else {
            return false;
        };
        let removed = self.queue_remove(index);
        self.queue_edit = None;
        self.input.clear();
        self.cursor = 0;
        removed
    }

    /// Trim the transcript back `n` exchanges: truncate at the
    /// nth-from-last `You:` row (stamped rows included), clearing
    /// live rows. Returns how many exchanges were actually trimmed
    /// (0 when the transcript holds no `You:` row).
    pub fn trim_exchanges_back(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let you_rows: Vec<usize> = self
            .transcript
            .iter()
            .enumerate()
            .filter(|(_, line)| line.starts_with("You:"))
            .map(|(index, _)| index)
            .collect();
        if you_rows.is_empty() {
            self.live_rows.clear();
            self.clamp_scroll();
            return 0;
        }
        let trimmed = n.min(you_rows.len());
        let pos = you_rows[you_rows.len() - trimmed];
        self.transcript.truncate(pos);
        self.live_rows.clear();
        self.clamp_scroll();
        trimmed
    }

    /// Append a finished assistant reply and mark the turn done.
    pub fn append_reply(&mut self, text: &str) {
        let mut lines = text.lines();
        match lines.next() {
            Some(first) => {
                let stamped = self.stamp(first);
                self.transcript.push(format!("Assistant: {stamped}"))
            }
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
        let stamped = self.stamp(error);
        self.transcript.push(format!("Error: {stamped}"));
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
        self.scroll_up_by(SCROLL_PAGE);
    }

    fn scroll_up_by(&mut self, lines: usize) {
        if self.transcript.is_empty() {
            self.scroll_offset = 0;
            return;
        }
        let max_scroll = self.transcript.len() - 1;
        self.scroll_offset = (self.scroll_offset + lines).min(max_scroll);
    }

    fn scroll_down(&mut self) {
        self.scroll_down_by(SCROLL_PAGE);
    }

    fn scroll_down_by(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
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
    /// Keys while a picker overlay is open: arrows move, typing
    /// filters, Enter selects, Esc/Ctrl-C closes (never quits).
    fn handle_overlay_key(&mut self, key: KeyEvent) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                self.overlay = None;
                Action::None
            }
            KeyCode::Char('c' | 'C') if ctrl => {
                self.overlay = None;
                Action::None
            }
            KeyCode::Enter => {
                let Some(overlay) = self.overlay.take() else {
                    return Action::None;
                };
                let filtered = overlay.filtered();
                match filtered.get(overlay.selected.min(filtered.len().saturating_sub(1))) {
                    Some((value, _)) => Action::OverlaySelect(overlay.kind, value.clone()),
                    None => Action::None,
                }
            }
            KeyCode::Up => {
                self.overlay_move(-1);
                Action::None
            }
            KeyCode::Down => {
                self.overlay_move(1);
                Action::None
            }
            KeyCode::Backspace => {
                if let Some(overlay) = &mut self.overlay {
                    overlay.filter.pop();
                    overlay.selected = 0;
                }
                Action::None
            }
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                if let Some(overlay) = &mut self.overlay {
                    overlay.filter.push(c);
                    overlay.selected = 0;
                }
                Action::None
            }
            _ => Action::None,
        }
    }

    fn overlay_move(&mut self, delta: i64) {
        let Some(overlay) = &mut self.overlay else {
            return;
        };
        let count = overlay.filtered().len();
        if count == 0 {
            return;
        }
        let next = (overlay.selected as i64 + delta).clamp(0, count as i64 - 1);
        overlay.selected = next as usize;
    }

    /// Setup wizard keys (the wizard owns the keyboard while
    /// open, ahead of pickers and the composer): Esc/Ctrl-C
    /// cancel everything with zero writes, Left goes back one
    /// step, Right/Enter advances (validating text steps),
    /// Up/Down move picker steps, typing edits text steps.
    fn handle_setup_key(&mut self, key: KeyEvent) -> Action {
        let Some(step) = self.setup.as_ref().map(|wizard| wizard.step) else {
            return Action::None;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                self.setup = None;
                self.push_system(&["Setup cancelled. No changes were saved.".to_owned()]);
                Action::None
            }
            KeyCode::Char('c' | 'C') if ctrl => {
                self.setup = None;
                self.push_system(&["Setup cancelled. No changes were saved.".to_owned()]);
                Action::None
            }
            KeyCode::Left => {
                self.setup_back();
                Action::None
            }
            KeyCode::Right => self.setup_advance(),
            KeyCode::Enter => self.setup_advance(),
            KeyCode::Up => {
                self.setup_move(-1);
                Action::None
            }
            KeyCode::Down => {
                self.setup_move(1);
                Action::None
            }
            KeyCode::Backspace if step.is_text() => {
                if let Some(wizard) = &mut self.setup {
                    wizard.text.pop();
                }
                Action::None
            }
            KeyCode::Char(ch)
                if !ctrl
                    && !key.modifiers.contains(KeyModifiers::ALT)
                    && step.is_text()
                    && !ch.is_control() =>
            {
                if let Some(wizard) = &mut self.setup {
                    wizard.text.push(ch);
                }
                Action::None
            }
            _ => Action::None,
        }
    }

    fn setup_move(&mut self, delta: i64) {
        let Some(wizard) = &mut self.setup else {
            return;
        };
        match wizard.step {
            SetupStep::Model => {
                let count = setup_model_values().len();
                let next = (wizard.model_selected as i64 + delta).clamp(0, count as i64 - 1);
                wizard.model_selected = next as usize;
            }
            SetupStep::Terminal => {
                let count = setup_terminal_items(&wizard.draft.terminal).len();
                let next = (wizard.terminal_selected as i64 + delta).clamp(0, count as i64 - 1);
                wizard.terminal_selected = next as usize;
            }
            _ => {}
        }
    }

    fn setup_back(&mut self) {
        let Some(wizard) = &mut self.setup else {
            return;
        };
        wizard.error = None;
        match wizard.step {
            SetupStep::Model | SetupStep::Deferred => {}
            SetupStep::CustomModel => wizard.step = SetupStep::Model,
            SetupStep::BaseUrl => {
                if wizard.draft.custom_model {
                    wizard.text = wizard.draft.model.clone();
                    wizard.step = SetupStep::CustomModel;
                } else {
                    wizard.step = SetupStep::Model;
                }
            }
            SetupStep::ApiKey => {
                wizard.text = wizard.draft.base_url.clone();
                wizard.step = SetupStep::BaseUrl;
            }
            SetupStep::Terminal => {
                wizard.text = wizard.draft.api_key.clone().unwrap_or_default();
                wizard.step = SetupStep::ApiKey;
            }
            SetupStep::MaxTurns => wizard.step = SetupStep::Terminal,
            SetupStep::Compression => {
                wizard.text = wizard.draft.max_turns.clone();
                wizard.step = SetupStep::MaxTurns;
            }
            SetupStep::ToolProgress => {
                wizard.text = wizard.draft.compression.clone();
                wizard.step = SetupStep::Compression;
            }
            SetupStep::Review => {
                wizard.text = wizard.draft.tool_progress.clone();
                wizard.step = SetupStep::ToolProgress;
            }
        }
    }

    /// Enter/Right on the current wizard step: validate and
    /// advance, close with guidance from Deferred, or confirm
    /// (Review) via `Action::SetupConfirm`.
    fn setup_advance(&mut self) -> Action {
        let Some(step) = self.setup.as_ref().map(|wizard| wizard.step) else {
            return Action::None;
        };
        match step {
            SetupStep::Model => {
                let (value, custom, keep_model) = {
                    let wizard = self.setup.as_ref().expect("wizard present");
                    let values = setup_model_values();
                    let picked = values
                        .get(wizard.model_selected.min(values.len() - 1))
                        .map(|s| (*s).to_owned())
                        .unwrap_or_default();
                    (
                        picked.clone(),
                        picked == SETUP_MODEL_CUSTOM,
                        wizard.draft.model.clone(),
                    )
                };
                let wizard = self.setup.as_mut().expect("wizard present");
                wizard.error = None;
                if custom {
                    wizard.text = if wizard.draft.custom_model {
                        wizard.draft.model.clone()
                    } else {
                        String::new()
                    };
                    wizard.step = SetupStep::CustomModel;
                } else {
                    if value != SETUP_MODEL_KEEP {
                        wizard.draft.model = value;
                        wizard.draft.custom_model = false;
                    } else {
                        wizard.draft.model = keep_model;
                    }
                    wizard.text = wizard.draft.base_url.clone();
                    wizard.step = SetupStep::BaseUrl;
                }
                Action::None
            }
            SetupStep::CustomModel => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let trimmed = wizard.text.trim().to_owned();
                if trimmed.is_empty() {
                    wizard.error = Some("Model name cannot be empty — Esc to cancel.".to_owned());
                } else if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
                    wizard.error = Some("Model name cannot contain spaces.".to_owned());
                } else {
                    wizard.draft.model = trimmed;
                    wizard.draft.custom_model = true;
                    wizard.text = wizard.draft.base_url.clone();
                    wizard.error = None;
                    wizard.step = SetupStep::BaseUrl;
                }
                Action::None
            }
            SetupStep::BaseUrl => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let trimmed = wizard.text.trim().to_owned();
                let valid = trimmed.is_empty()
                    || ((trimmed.starts_with("http://") || trimmed.starts_with("https://"))
                        && !trimmed.chars().any(|c| c.is_whitespace() || c.is_control()));
                if valid {
                    wizard.draft.base_url = trimmed;
                    wizard.text = wizard.draft.api_key.clone().unwrap_or_default();
                    wizard.error = None;
                    wizard.step = SetupStep::ApiKey;
                } else {
                    wizard.error = Some(
                        "Enter a valid http(s) URL, or leave it empty for the default.".to_owned(),
                    );
                }
                Action::None
            }
            SetupStep::ApiKey => {
                let wizard = self.setup.as_mut().expect("wizard present");
                wizard.draft.api_key = if wizard.text.trim().is_empty() {
                    None
                } else {
                    Some(wizard.text.clone())
                };
                wizard.error = None;
                wizard.step = SetupStep::Terminal;
                Action::None
            }
            SetupStep::Terminal => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let items = setup_terminal_items(&wizard.draft.terminal);
                if let Some(picked) =
                    items.get(wizard.terminal_selected.min(items.len().saturating_sub(1)))
                {
                    wizard.draft.terminal = (*picked).clone();
                }
                wizard.text = wizard.draft.max_turns.clone();
                wizard.error = None;
                wizard.step = SetupStep::MaxTurns;
                Action::None
            }
            SetupStep::MaxTurns => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let trimmed = wizard.text.trim().to_owned();
                let valid = trimmed.is_empty() || trimmed.parse::<u64>().is_ok_and(|n| n > 0);
                if valid {
                    wizard.draft.max_turns = trimmed;
                    wizard.text = wizard.draft.compression.clone();
                    wizard.error = None;
                    wizard.step = SetupStep::Compression;
                } else {
                    wizard.error = Some(
                        "max_turns must be a positive integer (or empty to keep the current value)."
                            .to_owned(),
                    );
                }
                Action::None
            }
            SetupStep::Compression => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let trimmed = wizard.text.trim().to_owned();
                let valid = trimmed.is_empty()
                    || trimmed.parse::<f64>().is_ok_and(|n| {
                        (SETUP_COMPRESSION_MIN..=SETUP_COMPRESSION_MAX).contains(&n)
                    });
                if valid {
                    wizard.draft.compression = trimmed;
                    wizard.text = wizard.draft.tool_progress.clone();
                    wizard.error = None;
                    wizard.step = SetupStep::ToolProgress;
                } else {
                    wizard.error = Some(format!(
                        "Compression threshold must be between {SETUP_COMPRESSION_MIN:.2} and {SETUP_COMPRESSION_MAX:.2} (or empty to keep the current value)."
                    ));
                }
                Action::None
            }
            SetupStep::ToolProgress => {
                let wizard = self.setup.as_mut().expect("wizard present");
                let trimmed = wizard.text.trim().to_owned();
                if trimmed.is_empty() || SETUP_TOOL_PROGRESS_VALUES.contains(&trimmed.as_str()) {
                    wizard.draft.tool_progress = trimmed;
                    wizard.error = None;
                    wizard.step = SetupStep::Review;
                } else {
                    wizard.error = Some(
                        "tool_progress must be one of off, new, all, verbose, log (or empty)."
                            .to_owned(),
                    );
                }
                Action::None
            }
            SetupStep::Deferred => {
                self.setup = None;
                self.push_system(&[
                    "Messaging, tools, and voice setup are not part of this wizard yet.".to_owned(),
                    "Use /providers and /connect for sign-in, /tools to list tools.".to_owned(),
                    "Nothing was changed by this step.".to_owned(),
                ]);
                Action::None
            }
            SetupStep::Review => Action::SetupConfirm,
        }
    }

    /// Mouse input: wheel scrolls the transcript (or moves the
    /// open picker/wizard selection), left click selects a
    /// picker row and a second click on the selected row
    /// confirms it. Returns the same actions as the keyboard.
    pub fn handle_mouse(&mut self, event: MouseEvent) -> Action {
        match event.kind {
            MouseEventKind::ScrollUp => {
                if self.setup.is_some() {
                    self.setup_move(-1);
                } else if self.overlay.is_some() {
                    self.overlay_move(-WHEEL_OVERLAY_ROWS);
                } else {
                    self.scroll_up_by(WHEEL_LINES);
                }
                Action::None
            }
            MouseEventKind::ScrollDown => {
                if self.setup.is_some() {
                    self.setup_move(1);
                } else if self.overlay.is_some() {
                    self.overlay_move(WHEEL_OVERLAY_ROWS);
                } else {
                    self.scroll_down_by(WHEEL_LINES);
                }
                Action::None
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if !self.overlay.is_some() {
                    return Action::None;
                }
                let hits = self.overlay_hits.borrow().clone();
                let Some(&(_, _, _, index)) = hits.iter().find(|(y, x0, x1, _)| {
                    event.row == *y && event.column >= *x0 && event.column < *x1
                }) else {
                    return Action::None;
                };
                let already_selected = self
                    .overlay
                    .as_ref()
                    .is_some_and(|overlay| overlay.selected == index);
                if !already_selected {
                    if let Some(overlay) = &mut self.overlay {
                        overlay.selected = index;
                    }
                    return Action::None;
                }
                let Some(overlay) = self.overlay.take() else {
                    return Action::None;
                };
                let filtered = overlay.filtered();
                match filtered.get(index) {
                    Some((value, _)) => Action::OverlaySelect(overlay.kind, value.clone()),
                    None => Action::None,
                }
            }
            _ => Action::None,
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        if self.setup.is_some() {
            return self.handle_setup_key(key);
        }
        if self.overlay.is_some() {
            return self.handle_overlay_key(key);
        }
        // Queue editing owns Esc/Ctrl-X/Up/Down/Enter while a
        // queued draft is loaded; other keys fall through to
        // normal composer editing below.
        if self.queue_edit.is_some() {
            match key.code {
                KeyCode::Esc => {
                    self.cancel_queue_edit();
                    return Action::None;
                }
                KeyCode::Char('x' | 'X') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.delete_edited_queue_item();
                    return Action::None;
                }
                KeyCode::Up => {
                    self.cycle_queue_edit(-1);
                    return Action::None;
                }
                KeyCode::Down => {
                    self.cycle_queue_edit(1);
                    return Action::None;
                }
                KeyCode::Enter => {
                    let index = self.queue_edit.unwrap_or(0);
                    let text = self.input.clone();
                    if text.trim().is_empty() {
                        self.cancel_queue_edit();
                        return Action::None;
                    }
                    self.queue_remove(index);
                    self.queue_edit = None;
                    self.input.clear();
                    self.cursor = 0;
                    if self.busy {
                        if text.trim_start().starts_with('/') {
                            return Action::Submit(text);
                        }
                        // Edited prompts promote to the front of
                        // the queue (next drained after this turn).
                        self.queue.push_front(text);
                        return Action::None;
                    }
                    if text.trim_start().starts_with('/') {
                        return Action::Submit(text);
                    }
                    self.begin_turn(&text);
                    return Action::Submit(text);
                }
                _ => {}
            }
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'C') if ctrl => {
                if self.busy {
                    Action::Interrupt
                } else {
                    Action::Quit
                }
            }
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
                    Action::Interrupt
                } else {
                    Action::Quit
                }
            }
            KeyCode::Enter => {
                if self.busy {
                    // `/stop` submits mid-turn (interrupt, unchanged);
                    // turnless local commands that must act now
                    // (`/steer`, `/queue`, `/busy`, `/details`,
                    // `/statusbar`, `/copy`) also pass through to the
                    // runner without becoming turns. Every other
                    // draft queues FIFO and drains after this turn.
                    if self.input.trim() == "/stop" {
                        self.input.clear();
                        self.cursor = 0;
                        return Action::Submit("/stop".to_owned());
                    }
                    if self.input.trim().is_empty() {
                        return Action::None;
                    }
                    let draft = self.input.clone();
                    let first = draft.split_whitespace().next().unwrap_or("");
                    let slash_name = first.trim_start_matches('/').to_lowercase();
                    let passthrough = draft.trim_start().starts_with('/')
                        && matches!(
                            slash_name.as_str(),
                            "steer"
                                | "s"
                                | "queue"
                                | "q"
                                | "busy"
                                | "details"
                                | "statusbar"
                                | "copy"
                                | "yolo"
                                | "approvals"
                                | "mouse"
                        );
                    self.input.clear();
                    self.cursor = 0;
                    if passthrough {
                        return Action::Submit(draft);
                    }
                    self.queue.push_back(draft);
                    return Action::None;
                }
                if self.input.trim().is_empty() {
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
                self.begin_turn(&text);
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
            KeyCode::Up if self.input.is_empty() && !self.queue.is_empty() => {
                self.cycle_queue_edit(-1);
                Action::None
            }
            KeyCode::Down if self.input.is_empty() && !self.queue.is_empty() => {
                self.cycle_queue_edit(1);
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
    Mouse(MouseEvent),
    Resize,
}

/// Restores cooked mode and the normal screen on drop, covering
/// every exit path (including unwind) after terminal setup begins.
struct RestoreOnDrop;

impl Drop for RestoreOnDrop {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
    }
}

/// Owned copy of the chat context, so a turn task can run
/// `run_one_turn` (env transport, own-profile store) without
/// borrowing the caller's context.
/// One live-streaming update from a running turn (see
/// [`hermes_agent::TurnObserver`]).
#[derive(Debug, Clone)]
pub(crate) enum LiveEvent {
    Text(String),
    Reasoning(String),
    ToolStart(String),
    ToolArgs(String, String),
    ToolResult {
        name: String,
        is_error: bool,
        preview: String,
    },
}

/// Forwards turn-observer callbacks into the runner loop as
/// [`LiveEvent`]s (best-effort: a full/closed channel drops).
struct ChannelObserver {
    tx: mpsc::Sender<LiveEvent>,
}

impl hermes_agent::TurnObserver for ChannelObserver {
    fn on_text_delta(&self, fragment: &str) {
        let _ = self.tx.try_send(LiveEvent::Text(fragment.to_owned()));
    }
    fn on_reasoning_delta(&self, fragment: &str) {
        let _ = self.tx.try_send(LiveEvent::Reasoning(fragment.to_owned()));
    }
    fn on_tool_call_start(&self, name: &str) {
        let _ = self.tx.try_send(LiveEvent::ToolStart(name.to_owned()));
    }
    fn on_tool_call_args(&self, name: &str, fragment: &str) {
        let _ = self
            .tx
            .try_send(LiveEvent::ToolArgs(name.to_owned(), fragment.to_owned()));
    }
    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str) {
        let _ = self.tx.try_send(LiveEvent::ToolResult {
            name: name.to_owned(),
            is_error,
            preview: preview.to_owned(),
        });
    }
}

/// Spawn one chat turn on a cloned context (session/model
/// overrides applied), reporting `(reply, ctx estimate)`; live
/// fragments stream through `live_tx`'s observer.
fn spawn_turn(
    turn_tx: &mpsc::Sender<Result<(String, Option<usize>), String>>,
    live_tx: &mpsc::Sender<LiveEvent>,
    ctx: &ChatContext,
    session_override: &Option<String>,
    model_override: &Option<String>,
    text: &str,
) -> hermes_agent::CancellationToken {
    let tx = turn_tx.clone();
    let observer: Arc<dyn hermes_agent::TurnObserver> = Arc::new(ChannelObserver {
        tx: live_tx.clone(),
    });
    let cancel = hermes_agent::CancellationToken::new();
    let turn_cancel = cancel.clone();
    let mut turn_ctx = clone_context(ctx);
    turn_ctx.session_id = session_override
        .clone()
        .unwrap_or_else(|| ctx.session_id.clone());
    if let Some(m) = model_override {
        turn_ctx.model = m.clone();
    }
    let text = text.to_owned();
    tokio::spawn(async move {
        let result =
            super::run_one_turn_with_usage(&turn_ctx, &text, Some(observer), Some(turn_cancel))
                .await;
        let _ = tx.send(result).await;
    });
    cancel
}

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
                Ok(Event::Mouse(mouse)) => {
                    if tx.blocking_send(InputEvent::Mouse(mouse)).is_err() {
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

/// `HH:MM` UTC clock for `/timestamps` row prefixes.
fn hhmm_utc() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{:02}:{:02}", (secs / 3600) % 24, (secs / 60) % 60)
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
        let has_visible = app
            .live_rows
            .iter()
            .any(|row| !matches!(row, LiveRow::Reasoning(_)) || app.verbose);
        if !has_visible {
            lines.push(Line::from(vec![
                Span::styled("┊ ".to_owned(), Style::default().fg(BORDER)),
                Span::styled(busy_status_text(app), Style::default().fg(MUTED)),
            ]));
        } else {
            // Live rows: streamed text (assistant gutter) and tool
            // calls in arrival order, replacing the spinner row.
            for row in &app.live_rows {
                match row {
                    LiveRow::Reasoning(text) => {
                        if !app.verbose {
                            continue;
                        }
                        for (index, line) in text.lines().enumerate() {
                            let mut body: StyledChars =
                                styled_text("✦ ", Style::default().fg(MUTED));
                            body.extend(styled_text(
                                line,
                                Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                            ));
                            let (prefix, style) = if index == 0 {
                                ("┊ ", Style::default().fg(BORDER))
                            } else {
                                ("   ", Style::default())
                            };
                            push_wrapped(&mut lines, prefix, style, "   ", body, width, false);
                        }
                    }
                    LiveRow::Text(text) => {
                        for (index, line) in text.lines().enumerate() {
                            let (prefix, style) = if index == 0 {
                                ("┊ ", Style::default().fg(BORDER))
                            } else {
                                ("   ", Style::default())
                            };
                            push_wrapped(
                                &mut lines,
                                prefix,
                                style,
                                "   ",
                                inline_styled(line, Style::default().fg(TEXT)),
                                width,
                                false,
                            );
                        }
                    }
                    LiveRow::Tool { name, args, result } => {
                        let (glyph, glyph_style, tail, tail_style) = match result {
                            None => (
                                "⚡ ",
                                Style::default().fg(ACCENT),
                                if app.show_tool_args {
                                    format!(" {args}")
                                } else {
                                    String::new()
                                },
                                Style::default().fg(MUTED),
                            ),
                            Some((false, preview)) => (
                                "✓ ",
                                Style::default().fg(OK),
                                format!(" — {preview}"),
                                Style::default().fg(TEXT),
                            ),
                            Some((true, preview)) => (
                                "✗ ",
                                Style::default().fg(ERROR),
                                format!(" — {preview}"),
                                Style::default().fg(ERROR),
                            ),
                        };
                        let mut body: StyledChars = styled_text(glyph, glyph_style);
                        body.extend(styled_text(name, Style::default().fg(TOOL)));
                        body.extend(styled_text(&tail, tail_style));
                        push_wrapped(
                            &mut lines,
                            "┊ ",
                            Style::default().fg(BORDER),
                            "   ",
                            body,
                            width,
                            false,
                        );
                    }
                }
            }
        }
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
    if let Some(edit) = app.queue_edit_index() {
        ordered.push(format!(
            "editing queued {}/{} · Ctrl+X delete · Esc cancel",
            edit + 1,
            app.queue_len()
        ));
    } else if app.queue_len() > 0 {
        ordered.push(format!("{} queued", app.queue_len()));
    }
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

/// Centered picker box over the frame: bordered title, windowed
/// item list with the selection reversed, filter + hint footer.
/// Records each drawn row's geometry into `hits` for mouse
/// hit-testing (cleared here, rewritten every draw).
fn draw_overlay(
    frame: &mut ratatui::Frame,
    overlay: &Overlay,
    palette: &SkinPalette,
    hits: &RefCell<Vec<OverlayHit>>,
) {
    let area = frame.area();
    let filtered = overlay.filtered();
    let visible_rows = (filtered.len().min(12)) as u16;
    let height = (visible_rows + 4).min(area.height.saturating_sub(2)).max(4);
    let width = 64u16
        .min(area.width.saturating_sub(4))
        .max(20)
        .min(area.width);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let rect = Rect {
        x,
        y,
        width,
        height,
    };
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.border))
        .title(Span::styled(
            format!(" {} ", overlay.title),
            Style::default()
                .fg(palette.title)
                .add_modifier(Modifier::BOLD),
        ));
    let inner_height = height.saturating_sub(2) as usize;
    let start = overlay
        .selected
        .saturating_sub(visible_rows as usize / 2)
        .min(filtered.len().saturating_sub(visible_rows as usize));
    let mut hits_now: Vec<OverlayHit> = Vec::new();
    let mut lines: Vec<Line<'static>> = Vec::new();
    for (index, (_, label)) in filtered
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows as usize)
    {
        let selected = index == overlay.selected;
        let marker = if selected { "▸ " } else { "  " };
        let mut style = Style::default().fg(TEXT);
        if selected {
            style = style.add_modifier(Modifier::REVERSED);
        }
        let marker_span = if selected {
            Span::styled(marker.to_owned(), Style::default().fg(palette.accent)).patch_style(style)
        } else {
            Span::styled(marker.to_owned(), style)
        };
        hits_now.push((
            rect.y + 1 + (index - start) as u16,
            rect.x,
            rect.x + rect.width,
            index,
        ));
        lines.push(Line::from(vec![
            marker_span,
            Span::styled(label.clone(), style),
        ]));
    }
    *hits.borrow_mut() = hits_now;
    if filtered.is_empty() {
        lines.push(Line::from(Span::styled(
            "No matches".to_owned(),
            Style::default().fg(MUTED),
        )));
    }
    while lines.len() + 2 < inner_height {
        lines.push(Line::raw(String::new()));
    }
    lines.push(Line::from(Span::styled(
        format!("Filter: {}▌", overlay.filter),
        Style::default().fg(MUTED),
    )));
    lines.push(Line::from(Span::styled(
        "↑↓ move · Enter select · Esc close · click a row twice to pick".to_owned(),
        Style::default().fg(MUTED),
    )));
    frame.render_widget(Paragraph::new(lines).block(block), rect);
}

/// Body lines for the wizard Review step (also the confirm
/// summary prefix): draft values with the key masked, and the
/// exact files a confirm writes.
fn setup_review_lines(wizard: &SetupWizard) -> Vec<String> {
    let key_state = match &wizard.draft.api_key {
        Some(_) => "•••• (new entry)".to_owned(),
        None => "(kept)".to_owned(),
    };
    let env_path = wizard.home.join(".env");
    let config_path = wizard.home.join("config.yaml");
    vec![
        format!("Model: {}", wizard.draft.model),
        format!(
            "Base URL: {}",
            if wizard.draft.base_url.is_empty() {
                format!("{DEFAULT_OPENAI_BASE_URL} (default)")
            } else {
                wizard.draft.base_url.clone()
            }
        ),
        format!("API key (OPENAI_API_KEY): {key_state}"),
        format!("Terminal backend: {}", wizard.draft.terminal),
        format!(
            "Max turns: {}",
            if wizard.draft.max_turns.is_empty() {
                "(kept current)".to_owned()
            } else {
                wizard.draft.max_turns.clone()
            }
        ),
        format!(
            "Compression threshold: {}",
            if wizard.draft.compression.is_empty() {
                "(kept current)".to_owned()
            } else {
                wizard.draft.compression.clone()
            }
        ),
        format!(
            "Tool progress: {}",
            if wizard.draft.tool_progress.is_empty() {
                "(unset)".to_owned()
            } else {
                wizard.draft.tool_progress.clone()
            }
        ),
        format!("Writes: {}", config_path.display()),
        format!(
            "Writes: {} (OPENAI_API_KEY if entered, TERMINAL_ENV)",
            env_path.display()
        ),
        "Previous files are backed up next to them before writing.".to_owned(),
        "YAML comments in config.yaml are not preserved by the write.".to_owned(),
    ]
}

/// Centered wizard box: step title, picker rows or masked text
/// buffer, review lines on the final step, error + hint footer.
fn draw_setup(frame: &mut ratatui::Frame, wizard: &SetupWizard, palette: &SkinPalette) {
    let area = frame.area();
    let width = 64u16
        .min(area.width.saturating_sub(4))
        .max(20)
        .min(area.width);
    let height = 16u16.min(area.height.saturating_sub(2)).max(6);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let rect = Rect {
        x,
        y,
        width,
        height,
    };
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.border))
        .title(Span::styled(
            format!(" Setup — {} ", wizard.step.title()),
            Style::default()
                .fg(palette.title)
                .add_modifier(Modifier::BOLD),
        ));
    let inner_height = height.saturating_sub(2) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    match wizard.step {
        SetupStep::Model => {
            let values = setup_model_values();
            let base = model_basename(&wizard.draft.model);
            for (index, value) in values.iter().enumerate() {
                let selected = index == wizard.model_selected;
                let label = match *value {
                    SETUP_MODEL_CUSTOM => "Custom OpenAI-compatible model…".to_owned(),
                    SETUP_MODEL_KEEP => format!("Keep current ({})", wizard.draft.model),
                    name => {
                        let marker = if name == base { "  <- current" } else { "" };
                        format!("{name}{marker}")
                    }
                };
                let marker = if selected { "▸ " } else { "  " };
                let mut style = Style::default().fg(TEXT);
                if selected {
                    style = style.add_modifier(Modifier::REVERSED);
                }
                lines.push(Line::from(Span::styled(format!("{marker}{label}"), style)));
            }
            lines.push(Line::from(Span::styled(
                "Sign in for other providers any time with /connect.".to_owned(),
                Style::default().fg(MUTED),
            )));
        }
        SetupStep::Terminal => {
            for (index, name) in setup_terminal_items(&wizard.draft.terminal)
                .iter()
                .enumerate()
            {
                let selected = index == wizard.terminal_selected;
                let marker = if selected { "▸ " } else { "  " };
                let mut style = Style::default().fg(TEXT);
                if selected {
                    style = style.add_modifier(Modifier::REVERSED);
                }
                lines.push(Line::from(Span::styled(format!("{marker}{name}"), style)));
            }
            lines.push(Line::from(Span::styled(
                "Writes terminal.backend and mirrors TERMINAL_ENV in .env.".to_owned(),
                Style::default().fg(MUTED),
            )));
        }
        SetupStep::Deferred => {
            lines.push(Line::from(Span::styled(
                "Messaging platforms, tool toggles, and voice are not wizard steps yet.".to_owned(),
                Style::default().fg(TEXT),
            )));
            lines.push(Line::from(Span::styled(
                "Use /providers and /connect for sign-in, /tools and /plugins to inspect."
                    .to_owned(),
                Style::default().fg(MUTED),
            )));
        }
        SetupStep::Review => {
            for line in setup_review_lines(wizard) {
                lines.push(Line::from(Span::styled(line, Style::default().fg(TEXT))));
            }
        }
        text_step => {
            let prompt = match text_step {
                SetupStep::CustomModel => "Model id:",
                SetupStep::BaseUrl => "Base URL (empty = default):",
                SetupStep::ApiKey => "OPENAI_API_KEY (empty keeps the existing key):",
                SetupStep::MaxTurns => "agent.max_turns (empty keeps current):",
                SetupStep::Compression => "compression.threshold 0.50–0.95 (empty keeps current):",
                SetupStep::ToolProgress => {
                    "display.tool_progress off|new|all|verbose|log (empty = unset):"
                }
                _ => "",
            };
            lines.push(Line::from(Span::styled(
                prompt.to_owned(),
                Style::default().fg(MUTED),
            )));
            let shown = if text_step == SetupStep::ApiKey {
                "•".repeat(wizard.text.chars().count())
            } else {
                wizard.text.clone()
            };
            if text_step == SetupStep::ApiKey {
                let already = std::env::var("OPENAI_API_KEY").is_ok_and(|v| !v.trim().is_empty());
                if already {
                    lines.push(Line::from(Span::styled(
                        "A key is already configured (OPENAI_API_KEY).".to_owned(),
                        Style::default().fg(MUTED),
                    )));
                }
            }
            lines.push(Line::from(Span::styled(
                format!("{shown}▌"),
                Style::default().fg(TEXT),
            )));
        }
    }
    while lines.len() + 2 < inner_height {
        lines.push(Line::raw(String::new()));
    }
    if let Some(error) = &wizard.error {
        lines.push(Line::from(Span::styled(
            error.clone(),
            Style::default().fg(ERROR),
        )));
    }
    lines.push(Line::from(Span::styled(
        "Enter/→ next · ← back · Esc cancel (no changes saved)".to_owned(),
        Style::default().fg(MUTED),
    )));
    frame.render_widget(Paragraph::new(lines).block(block), rect);
}

fn render(app: &App, frame: &mut ratatui::Frame) {
    // Classic zone order (screenshot): transcript (flex), rule,
    // composer input row, rule, status bar.
    let mut zone_constraints = vec![
        Constraint::Min(0),
        Constraint::Length(1),
        Constraint::Length(1),
    ];
    if app.show_statusbar {
        zone_constraints.push(Constraint::Length(1));
        zone_constraints.push(Constraint::Length(1));
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(zone_constraints)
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
    if app.show_statusbar {
        frame.render_widget(Paragraph::new(rule), chunks[3]);
        frame.render_widget(
            Paragraph::new(status_line(app, chunks[4].width as usize)),
            chunks[4],
        );
    }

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
        Style::default()
            .fg(app.skin.prompt)
            .add_modifier(Modifier::BOLD)
    };
    let prompt_display = format!("{prompt_text} ");
    let prompt_width = prompt_display.chars().count() as u16;
    let avail = composer_inner.width.saturating_sub(prompt_width) as usize;
    let mut spans = vec![Span::styled(prompt_display, prompt_style)];
    let mut cursor_x = composer_inner.x + prompt_width;
    if app.input().is_empty() {
        let queued_placeholder;
        let placeholder = if app.is_busy() && has_turns(app) {
            if app.queue_len() == 0 {
                BUSY_PLACEHOLDER
            } else {
                queued_placeholder = format!("{BUSY_PLACEHOLDER} · {} queued", app.queue_len());
                &queued_placeholder
            }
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
    if let Some(wizard) = &app.setup {
        draw_setup(frame, wizard, &app.skin);
    } else if let Some(overlay) = &app.overlay {
        draw_overlay(frame, overlay, &app.skin, &app.overlay_hits);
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
    // Boot reset: clear any mouse modes a previous crashed TUI
    // left armed before enabling ours (when env allows it).
    let _ = crossterm::execute!(stdout, DisableMouseCapture);
    if let Err(e) = crossterm::execute!(stdout, EnterAlternateScreen) {
        let _ = crossterm::terminal::disable_raw_mode();
        return Err(RunError::Failed(e.to_string()));
    }
    if mouse_default_enabled()
        && let Err(e) = crossterm::execute!(stdout, EnableMouseCapture)
    {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        return Err(RunError::Failed(e.to_string()));
    }
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = match Terminal::new(backend) {
        Ok(terminal) => terminal,
        Err(e) => {
            let _ = crossterm::terminal::disable_raw_mode();
            let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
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
    /// Resend this prompt as a fresh turn (`/retry`).
    Retry(String),
    /// Force a full terminal redraw (`/redraw`).
    Redraw,
    /// Start a device-code login for this provider (`/connect`).
    Connect(String),
    /// Run `hermes update` (`/update`).
    Update,
    /// Cancel the running turn (`/stop`).
    Interrupt,
    /// Steer the running turn (or prompt when idle) (`/steer`).
    Steer(String),
    /// Copy this text to the clipboard via OSC 52 (`/copy`).
    Copy(String),
    /// Compress the stored middle history (`/compress`).
    Compress,
    /// Enable or disable mouse capture (`/mouse on|off`).
    MouseToggle(bool),
}

/// A `/steer` captured mid-turn: the turn is cancelled and its
/// exchange is undone/resubmitted combined once the cancelled
/// result arrives.
struct PendingSteer {
    original: String,
    instruction: String,
}

/// How one dispatched slash line ended in the runner.
enum SlashDispatch {
    Quit,
    TurnStarted,
    Turnless,
}

/// Standard-alphabet base64 with padding (RFC 4648), hand-written
/// so `/copy` needs no new dependency.
fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let second = *chunk.get(1).unwrap_or(&0);
        let third = *chunk.get(2).unwrap_or(&0);
        let triple = ((chunk[0] as u32) << 16) | ((second as u32) << 8) | third as u32;
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Last assistant block in the transcript: first line strips the
/// `Assistant: ` prefix, continuations stay raw, and the block
/// stops at the next `You:`/`Error:`/`System:` row or banner.
fn last_assistant_block(transcript: &[String]) -> Option<String> {
    let start = transcript
        .iter()
        .rposition(|line| line.starts_with("Assistant:"))?;
    let first = &transcript[start];
    let head = first
        .strip_prefix("Assistant: ")
        .or_else(|| first.strip_prefix("Assistant:"))
        .unwrap_or(first.as_str());
    let mut lines = vec![head.to_owned()];
    for line in &transcript[start + 1..] {
        if line.starts_with("You:")
            || line.starts_with("Error:")
            || line.starts_with("System:")
            || line == BANNER_LINE
        {
            break;
        }
        lines.push(line.clone());
    }
    let text = lines.join("\n");
    if text.is_empty() { None } else { Some(text) }
}

/// Clip text to `max` chars with an ellipsis tail.
fn clip_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_owned()
    } else {
        let head: String = text.chars().take(max).collect();
        format!("{}…", head.trim_end())
    }
}

/// Resolve a captured steer into its resubmit text: undo the
/// in-flight exchange in the store, trim its UI rows, and combine
/// the original prompt with the steering instruction.
fn resolve_steer(
    app: &mut App,
    ctx: &ChatContext,
    session_override: &Option<String>,
    steer: PendingSteer,
) -> String {
    let effective = session_override
        .clone()
        .unwrap_or_else(|| ctx.session_id.clone());
    let _ = ctx
        .store
        .undo_last_exchange(&hermes_contracts::SessionId::new(effective));
    if steer.original.trim().is_empty() {
        steer.instruction
    } else {
        app.trim_last_exchange(&steer.original);
        format!(
            "{}\n\nSteering instruction: {}",
            steer.original, steer.instruction
        )
    }
}

/// Fresh session id for `/new` (time-derived, no registry needed).
fn fresh_session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("chat-{nanos:x}")
}

/// `/providers` rows from the daemon catalog (no secret material:
/// detail is a source label or preview tail only).
fn provider_lines(providers: &[hermes_daemon::dashboard_api_oauth::ProviderInfo]) -> Vec<String> {
    let mut lines = vec!["Providers:".to_owned()];
    for provider in providers {
        let state = if provider.logged_in {
            if provider.detail.is_empty() {
                "logged in".to_owned()
            } else {
                format!("logged in · {}", provider.detail)
            }
        } else {
            "not logged in".to_owned()
        };
        lines.push(format!(
            "{} — {} [{}] — {}",
            provider.id, provider.name, provider.flow, state
        ));
    }
    lines.push("Sign in with /connect <provider-id> (device flow).".to_owned());
    lines
}

/// `/history` rows: user+assistant messages numbered, bodies
/// clipped to `preview` chars (Python core.ts shape).
fn format_history(messages: &[hermes_contracts::MessageRecord], preview: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut index = 0usize;
    for message in messages {
        if message.role != "user" && message.role != "assistant" {
            continue;
        }
        index += 1;
        let tag = if message.role == "user" {
            "you"
        } else {
            "hermes"
        };
        lines.push(format!("[{index} {tag}]"));
        let body = message.content.as_deref().unwrap_or("").trim();
        let tool_calls = message
            .tool_calls
            .as_ref()
            .and_then(serde_json::Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        let body = if !body.is_empty() {
            body.to_owned()
        } else if tool_calls == 1 {
            "(1 tool call)".to_owned()
        } else if tool_calls > 1 {
            format!("({tool_calls} tool calls)")
        } else {
            "(empty)".to_owned()
        };
        let clipped = if body.chars().count() > preview {
            let head: String = body.chars().take(preview).collect();
            format!("{}…", head.trim_end())
        } else {
            body
        };
        lines.extend(clipped.lines().map(str::to_owned));
    }
    lines
}

/// Last `n` lines of `text` (log tails).
fn tail_lines_text(text: &str, n: usize) -> Vec<String> {
    let all: Vec<&str> = text.lines().collect();
    let start = all.len().saturating_sub(n);
    all[start..].iter().map(|line| (*line).to_owned()).collect()
}

/// Basic secret scrub for `/save … redact`: drops configured key
/// values and `sk-…` token runs wherever they appear.
fn redact_text(text: &str) -> String {
    let mut out = text.to_owned();
    for name in ["OPENAI_API_KEY", "HERMES_LLM_API_KEY"] {
        if let Ok(value) = std::env::var(name)
            && value.len() >= 8
        {
            out = out.replace(&value, "***");
        }
    }
    let mut scrubbed = String::with_capacity(out.len());
    let mut chars = out.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == 's' && chars.peek() == Some(&'k') && {
            let mut peek = chars.clone();
            peek.next();
            peek.peek() == Some(&'-')
        } {
            scrubbed.push_str("***");
            // Swallow the rest of the token run.
            for skipped in chars.by_ref() {
                if !(skipped.is_ascii_alphanumeric() || matches!(skipped, '-' | '_')) {
                    scrubbed.push(skipped);
                    break;
                }
            }
            continue;
        }
        scrubbed.push(ch);
    }
    scrubbed
}

fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `/save` argument parse: `[json|md|html] [filename] [redact]`.
fn parse_save_args(arg: &str) -> (String, Option<String>, bool) {
    let mut format = "md".to_owned();
    let mut filename: Option<String> = None;
    let mut redact = false;
    for token in arg.split_whitespace() {
        match token {
            "json" | "md" | "html" => format = token.to_owned(),
            "redact" => redact = true,
            other => filename = Some(other.to_owned()),
        }
    }
    (format, filename, redact)
}

/// `/save` export bodies per format (system rows excluded).
fn render_save(
    format: &str,
    session_id: &str,
    messages: &[hermes_contracts::MessageRecord],
) -> String {
    let rows: Vec<&hermes_contracts::MessageRecord> =
        messages.iter().filter(|m| m.role != "system").collect();
    match format {
        "json" => {
            let items: Vec<serde_json::Value> = rows
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "role": m.role,
                        "content": m.content,
                        "tool_name": m.tool_name,
                        "tool_calls": m.tool_calls,
                    })
                })
                .collect();
            serde_json::json!({"session_id": session_id, "messages": items}).to_string()
        }
        "html" => {
            let mut body = format!(
                "<!doctype html>\n<title>Hermes session {}</title>\n<pre>\n",
                html_escape(session_id)
            );
            for m in rows {
                let tag = match m.role.as_str() {
                    "user" => "you",
                    "assistant" => "hermes",
                    other => other,
                };
                body.push_str(&format!(
                    "[{tag}]\n{}\n\n",
                    html_escape(m.content.as_deref().unwrap_or(""))
                ));
            }
            body.push_str("</pre>\n");
            body
        }
        _ => {
            let mut body = format!("# Hermes session {session_id}\n");
            for m in rows {
                let tag = match m.role.as_str() {
                    "user" => "you",
                    "assistant" => "hermes",
                    other => other,
                };
                body.push_str(&format!(
                    "\n## {tag}\n\n{}\n",
                    m.content.as_deref().unwrap_or("")
                ));
            }
            body
        }
    }
}

/// Shared `/resume` body (command arm and the session picker).
fn resume_session(
    app: &mut App,
    ctx: &ChatContext,
    session_override: &mut Option<String>,
    arg: &str,
) {
    match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
        Ok(store) => match store.list_sessions() {
            Ok(sessions) => match sessions.iter().find(|s| s.id == arg) {
                Some(found) => {
                    let n = found.messages;
                    *session_override = Some(arg.to_owned());
                    app.session_id = arg.to_owned();
                    app.transcript.clear();
                    app.scroll_offset = 0;
                    app.push_system(&[format!("Resumed session {arg} ({n} messages).")]);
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

/// Read the profile `config.yaml` as a JSON object. A missing
/// or empty file reads as an empty object; a malformed or
/// non-mapping file is an error naming the path (callers refuse
/// to write rather than clobber a config they cannot parse).
fn read_profile_config_value(home: &std::path::Path) -> Result<serde_json::Value, String> {
    let path = home.join("config.yaml");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Ok(serde_json::json!({}));
        }
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    let value = hermes_yaml::parse_yaml_to_value(&text)
        .map_err(|e| format!("{} does not parse: {e}", path.display()))?;
    match value {
        serde_json::Value::Null => Ok(serde_json::json!({})),
        object @ serde_json::Value::Object(_) => Ok(object),
        _ => Err(format!(
            "{} is not a mapping; a mapping config is required.",
            path.display()
        )),
    }
}

/// One nested string key (`section.key`) from a config value.
fn config_get_str(value: &serde_json::Value, section: &str, key: &str) -> Option<String> {
    value
        .get(section)?
        .get(key)?
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
}

/// Set `section.key = value`, promoting `section` to a mapping
/// when it is missing or not one already.
fn config_set_nested(
    root: &mut serde_json::Value,
    section: &str,
    key: &str,
    value: serde_json::Value,
) {
    if !root.is_object() {
        *root = serde_json::json!({});
    }
    let map = root.as_object_mut().expect("object ensured above");
    let entry = map
        .entry(section.to_owned())
        .or_insert_with(|| serde_json::json!({}));
    if !entry.is_object() {
        *entry = serde_json::json!({});
    }
    entry
        .as_object_mut()
        .expect("object ensured above")
        .insert(key.to_owned(), value);
}

/// Write `data` to `path` via a same-directory temp file, fsync,
/// and rename, so readers never see a partial file. Unix mode
/// `mode` is applied to the temp file before the rename.
fn atomic_write_file(path: &std::path::Path, data: &str, mode: u32) -> Result<(), String> {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("cannot write {}: no file name", path.display()))?;
    let mut tmp = path.to_path_buf();
    tmp.set_file_name(format!("{file_name}.tmp-{}", std::process::id()));
    let write = (|| -> io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(data.as_bytes())?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode))?;
        }
        #[cfg(not(unix))]
        {
            let _ = mode;
        }
        std::fs::rename(&tmp, path)
    })();
    match write {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(format!("cannot write {}: {e}", path.display()))
        }
    }
}

/// Apply `section.key = value` to the profile config (read,
/// patch, atomic write). Errors name the config path.
fn write_config_patch(
    home: &std::path::Path,
    section: &str,
    key: &str,
    value: serde_json::Value,
) -> Result<(), String> {
    let mut root = read_profile_config_value(home)?;
    config_set_nested(&mut root, section, key, value);
    let emitted = hermes_yaml::emit_yaml(&root)
        .map_err(|e| format!("cannot emit {}: {e}", home.join("config.yaml").display()))?;
    atomic_write_file(&home.join("config.yaml"), &emitted, 0o644)
}

/// Encode one `.env` value, double-quoting when it carries
/// whitespace or comment/quote characters.
fn env_value_encode(value: &str) -> String {
    if value
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '#' | '"' | '\\' | '\''))
    {
        format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        value.to_owned()
    }
}

/// Replace-or-append `KEY=value` lines in `.env` text, preserving
/// every other line (comments included) verbatim.
fn edit_env_text(existing: &str, updates: &[(String, String)]) -> String {
    let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
    for (key, value) in updates {
        let encoded = format!("{}={}", key, env_value_encode(value));
        let mut replaced = false;
        for line in &mut lines {
            let trimmed = line.trim_start();
            let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed);
            if let Some((existing_key, _)) = trimmed.split_once('=')
                && existing_key.trim() == key.as_str()
            {
                *line = encoded.clone();
                replaced = true;
                break;
            }
        }
        if !replaced {
            lines.push(encoded);
        }
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// Split a draft model into `(provider, model)`: a
/// `provider/name` prefix wins, otherwise the OpenAI provider.
fn setup_split_model(model: &str) -> (&str, &str) {
    match model.split_once('/') {
        Some((provider, rest)) if !provider.is_empty() && !rest.is_empty() => (provider, rest),
        _ => ("openai", model),
    }
}

/// Effective model string for a draft (provider-prefixed when
/// the provider is not OpenAI, mirroring `config_model_at`).
fn setup_effective_model(draft: &SetupDraft) -> String {
    let (provider, model) = setup_split_model(&draft.model);
    if provider != "openai" {
        format!("{provider}/{model}")
    } else {
        model.to_owned()
    }
}

/// Pure draft-to-config patch for the setup confirm: deep-merges
/// onto the existing mapping, preserving unknown keys and the
/// existing `model` shape (string stays a string) unless a
/// non-OpenAI provider or a custom base URL forces the object
/// shape. Empty numeric/text fields keep the current values.
fn build_setup_config(existing: &serde_json::Value, draft: &SetupDraft) -> serde_json::Value {
    let mut root = if existing.is_object() {
        existing.clone()
    } else {
        serde_json::json!({})
    };
    let (provider, model_name) = setup_split_model(&draft.model);
    let base = draft.base_url.trim();
    let base_nondefault = !base.is_empty() && base != DEFAULT_OPENAI_BASE_URL;
    let existing_context_length = root
        .get("model")
        .and_then(|model| model.get("context_length"))
        .cloned();
    let model_value = if provider != "openai" || base_nondefault {
        let mut model = serde_json::json!({"provider": provider, "default": model_name});
        if !base.is_empty() {
            model["base_url"] = serde_json::json!(base);
        }
        if let Some(context_length) = existing_context_length {
            model["context_length"] = context_length;
        }
        model
    } else if root.get("model").is_some_and(|m| m.is_string()) {
        serde_json::json!(model_name)
    } else {
        let mut model = serde_json::json!({"default": model_name});
        if let Some(context_length) = existing_context_length {
            model["context_length"] = context_length;
        }
        model
    };
    if let Some(map) = root.as_object_mut() {
        map.insert("model".to_owned(), model_value);
    }
    config_set_nested(
        &mut root,
        "terminal",
        "backend",
        serde_json::json!(draft.terminal),
    );
    if let Ok(turns) = draft.max_turns.trim().parse::<u64>()
        && turns > 0
    {
        config_set_nested(&mut root, "agent", "max_turns", serde_json::json!(turns));
    }
    if let Ok(threshold) = draft.compression.trim().parse::<f64>() {
        config_set_nested(&mut root, "compression", "enabled", serde_json::json!(true));
        config_set_nested(
            &mut root,
            "compression",
            "threshold",
            serde_json::json!(threshold),
        );
    }
    if !draft.tool_progress.trim().is_empty() {
        config_set_nested(
            &mut root,
            "display",
            "tool_progress",
            serde_json::json!(draft.tool_progress.trim()),
        );
    }
    root
}

/// Build the wizard draft pre-filled from disk. Errors when the
/// config exists but does not parse (the caller refuses to open
/// the wizard then, writing nothing).
fn build_setup_wizard(
    home: &std::path::Path,
    effective_model: &str,
    section: Option<&str>,
) -> Result<SetupWizard, String> {
    let config = read_profile_config_value(home)?;
    let configured_model = super::config_model_at(home);
    let first_run = configured_model.is_none();
    let model = configured_model.unwrap_or_else(|| effective_model.to_owned());
    let base = model_basename(&model).to_owned();
    let custom_model = !super::KNOWN_MODELS.iter().any(|(name, _)| *name == base);
    let base_url = config_get_str(&config, "model", "base_url")
        .or_else(|| {
            std::env::var("HERMES_LLM_BASE_URL")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .unwrap_or_default();
    let terminal =
        config_get_str(&config, "terminal", "backend").unwrap_or_else(|| "local".to_owned());
    let max_turns = config
        .get("agent")
        .and_then(|agent| agent.get("max_turns"))
        .and_then(|value| match value {
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| {
            if first_run {
                SETUP_FIRST_RUN_MAX_TURNS.to_owned()
            } else {
                SETUP_DEFAULT_MAX_TURNS.to_owned()
            }
        });
    let compression = config
        .get("compression")
        .and_then(|compression| compression.get("threshold"))
        .and_then(|value| match value {
            serde_json::Value::Number(n) => n.as_f64().map(|f| format!("{f:.2}")),
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| SETUP_DEFAULT_COMPRESSION.to_owned());
    let draft = SetupDraft {
        tool_progress: config_get_str(&config, "display", "tool_progress").unwrap_or_default(),
        model,
        custom_model,
        base_url,
        api_key: None,
        terminal: terminal.clone(),
        max_turns: max_turns.clone(),
        compression,
    };
    let model_values = setup_model_values();
    let model_selected = if draft.custom_model {
        model_values
            .iter()
            .position(|value| *value == SETUP_MODEL_CUSTOM)
            .unwrap_or(0)
    } else {
        model_values
            .iter()
            .position(|value| *value == base)
            .unwrap_or(0)
    };
    let terminal_items = setup_terminal_items(&terminal);
    let terminal_selected = terminal_items
        .iter()
        .position(|item| item == &terminal)
        .unwrap_or(0);
    let (step, text) = match section {
        Some("terminal") => (SetupStep::Terminal, String::new()),
        Some("gateway") | Some("tools") => (SetupStep::Deferred, String::new()),
        Some("agent") => (SetupStep::MaxTurns, max_turns),
        _ => (SetupStep::Model, String::new()),
    };
    Ok(SetupWizard {
        step,
        draft,
        home: home.to_path_buf(),
        text,
        model_selected,
        terminal_selected,
        error: None,
    })
}

/// Apply the wizard draft transaction: back up both files
/// first, write `.env` then `config.yaml` atomically, and
/// restore both byte-for-byte when a later write fails. Pushes
/// the user-facing notices itself and returns the effective
/// model on success (the runner installs it as the session
/// model override). The wizard is closed either way.
fn apply_setup_wizard(app: &mut App) -> Option<String> {
    let wizard = app.setup.take()?;
    let home = wizard.home.clone();
    let draft = &wizard.draft;
    let config_path = home.join("config.yaml");
    let env_path = home.join(".env");

    let restore = |backups: &[(PathBuf, PathBuf)], created: &[&PathBuf]| -> Vec<String> {
        let mut failed = Vec::new();
        for (original, backup) in backups {
            if std::fs::copy(backup, original).is_err() {
                failed.push(backup.display().to_string());
            }
        }
        for path in created {
            let _ = std::fs::remove_file(path);
        }
        failed
    };

    let existing = match read_profile_config_value(&home) {
        Ok(value) => value,
        Err(e) => {
            app.push_system(&[format!(
                "Setup failed: {e} Nothing was written; re-run /setup."
            )]);
            return None;
        }
    };
    let patched = build_setup_config(&existing, draft);

    let config_existed = config_path.exists();
    let env_existed = env_path.exists();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();
    for original in [&config_path, &env_path] {
        if original.exists() {
            let file_name = original
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let backup = home.join(format!("{file_name}{SETUP_BACKUP_SUFFIX}{stamp}"));
            match std::fs::copy(original, &backup) {
                Ok(_) => backups.push(((*original).clone(), backup)),
                Err(e) => {
                    app.push_system(&[format!(
                        "Setup failed: cannot back up {} ({e}). Nothing was written.",
                        original.display()
                    )]);
                    return None;
                }
            }
        }
    }

    let fail_after_write = |app: &mut App,
                            backups: &[(PathBuf, PathBuf)],
                            created: &[&PathBuf],
                            error: String| {
        let failed = restore(backups, created);
        if failed.is_empty() {
            app.push_system(&[format!("Setup failed ({error}); previous config restored.")]);
        } else {
            app.push_system(&[format!(
                "Setup failed ({error}); restore FAILED — backups are at {}. Restore them manually.",
                failed.join(", ")
            )]);
        }
    };

    // .env first (when it carries updates), then config.yaml.
    let mut env_updates: Vec<(String, String)> = Vec::new();
    if let Some(key) = &draft.api_key
        && !key.trim().is_empty()
    {
        env_updates.push(("OPENAI_API_KEY".to_owned(), key.trim().to_owned()));
    }
    env_updates.push(("TERMINAL_ENV".to_owned(), draft.terminal.clone()));
    let env_existing = match std::fs::read_to_string(&env_path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            fail_after_write(
                app,
                &backups,
                &[],
                format!("cannot read {}: {e}", env_path.display()),
            );
            return None;
        }
    };
    let env_text = edit_env_text(&env_existing, &env_updates);
    if let Err(e) = atomic_write_file(&env_path, &env_text, 0o600) {
        let created: Vec<&PathBuf> = if env_existed {
            Vec::new()
        } else {
            vec![&env_path]
        };
        fail_after_write(app, &backups, &created, e);
        return None;
    }

    let write_config = (|| -> Result<(), String> {
        let emitted = hermes_yaml::emit_yaml(&patched)
            .map_err(|e| format!("cannot emit {}: {e}", config_path.display()))?;
        atomic_write_file(&config_path, &emitted, 0o644)
    })();
    if let Err(e) = write_config {
        let mut created: Vec<&PathBuf> = Vec::new();
        if !env_existed {
            created.push(&env_path);
        }
        if !config_existed {
            created.push(&config_path);
        }
        fail_after_write(app, &backups, &created, e);
        return None;
    }

    let mut lines = vec!["Setup saved.".to_owned()];
    for (_, backup) in &backups {
        lines.push(format!(
            "Previous config backed up to: {}",
            backup.display()
        ));
    }
    lines.push(format!(
        "Wrote {} and {}.",
        config_path.display(),
        env_path.display()
    ));
    lines.push(format!(
        "Model {} applies in this session; the API key and base URL apply on next TUI launch.",
        setup_effective_model(draft)
    ));
    lines.push("Restart the gateway/dashboard to apply outside this TUI.".to_owned());
    app.push_system(&lines);
    Some(setup_effective_model(draft))
}

/// Retired upstream slash names -> their current spelling
/// (upstream `COMMAND_REGISTRY` retired table). `/details` is
/// deliberately absent: this TUI implements the bare toggle
/// under that name, so retiring it would break the live arm.
const RETIRED_SLASH_NAMES: &[(&str, &str)] = &[
    ("set-home", "sethome"),
    ("platform", "platforms"),
    ("gateway", "platforms"),
    ("snapshot", "backup snapshot"),
    ("snap", "backup snapshot"),
    ("export", "backup export"),
    ("import", "backup import"),
    ("sessions", "resume"),
    ("session", "resume"),
    ("switch", "resume"),
    ("reload-mcp", "reload mcp"),
    ("reload-skills", "reload skills"),
    ("focus", "verbose focus"),
    ("battery", "statusbar battery"),
    ("indicator", "statusbar indicator"),
    ("egress", "status"),
    ("codex-runtime", "model --runtime"),
    ("hatch", "pet hatch"),
    ("generate-pet", "pet hatch"),
    ("subgoal", "goal add"),
    ("commands", "help"),
    ("topup", "billing topup"),
    ("subscription", "billing upgrade"),
    ("upgrade", "billing upgrade"),
    ("heartbeat", "loop --later --forever"),
    ("hb", "loop"),
    ("proactive", "loop"),
    ("density", "verbose density"),
    ("detail", "verbose details"),
];

fn retired_notice_target(name: &str) -> Option<&'static str> {
    RETIRED_SLASH_NAMES
        .iter()
        .find(|(old, _)| *old == name)
        .map(|(_, new)| *new)
}

/// Live alias -> canonical arm name. Only aliases whose target
/// arm exists in this TUI are mapped; `fork`/`compose` stay
/// unmapped because their upstream targets are not the local
/// arms with those names (`/branch` is git here, `/prompt`
/// prints rather than composes).
fn canonical_slash_alias(name: &str) -> &str {
    match name {
        "reset" => "new",
        "compact" => "compress",
        "sb" => "statusbar",
        "ts" => "timestamps",
        "q" => "queue",
        "s" => "steer",
        "tasks" => "agents",
        "ctx" => "context",
        "v" => "version",
        "learning" | "memory-graph" => "journey",
        other => other,
    }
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
    // Retired upstream names get their rename notice (never a
    // silent alias); live aliases map onto their canonical arm.
    if let Some(new_name) = retired_notice_target(&name) {
        app.push_system(&[format!("`/{name}` is now `/{new_name}`.")]);
        return SlashOutcome::Handled;
    }
    let name = canonical_slash_alias(&name).to_owned();
    match name.as_str() {
        "help" => {
            app.push_system(&[
                "Commands:".to_owned(),
                "/help — this list".to_owned(),
                "/status — profile, model, session, working directory".to_owned(),
                "/whoami — profile identity summary".to_owned(),
                "/profile — profile paths and skills roots".to_owned(),
                "/context — stored messages and context estimate".to_owned(),
                "/version — build version".to_owned(),
                "/model — list models; /model <name> switches model".to_owned(),
                "/providers, /connectors — list providers and login state".to_owned(),
                "/connect <id> — device-code sign-in for a provider".to_owned(),
                "/new — start a new session".to_owned(),
                "/list — list sessions in this profile".to_owned(),
                "/resume <session-id> — switch to an existing session".to_owned(),
                "/title [name] — show or set the session title".to_owned(),
                "/history — this session's messages".to_owned(),
                "/tools — registered tools by toolset".to_owned(),
                "/skills — installed skills by category".to_owned(),
                "/config — resolved profile configuration".to_owned(),
                "/logs [n] — recent log lines".to_owned(),
                "/save [json|md|html] [file] [redact] — export conversation".to_owned(),
                "/retry — resend the last prompt".to_owned(),
                "/undo — remove the last exchange".to_owned(),
                "/stop — interrupt the running turn".to_owned(),
                "/queue [list|clear|add|edit|rm|move] — queued prompts (Up/Down edits while busy)"
                    .to_owned(),
                "/steer <instruction> — steer the running turn (sends as a prompt when idle)"
                    .to_owned(),
                "/copy — copy the last reply to the clipboard".to_owned(),
                "/compress — summarize older stored messages".to_owned(),
                "/setup — interactive setup wizard (/setup status = checklist)".to_owned(),
                "/agents — delegated (child) sessions".to_owned(),
                "/busy — running-turn state".to_owned(),
                "/details — toggle live tool-call arguments".to_owned(),
                "/statusbar — toggle the status bar".to_owned(),
                "/memory — MEMORY.md and USER.md previews".to_owned(),
                "/branch — git branch and dirty count".to_owned(),
                "/diff — git diffstat for the working directory".to_owned(),
                "/rollback [n] — undo the last n exchanges".to_owned(),
                "/replay — re-append stored messages to the transcript".to_owned(),
                "/prompt — show the stored system prompt".to_owned(),
                "/verbose — toggle reasoning rows".to_owned(),
                "/timestamps — toggle [HH:MM] row prefixes".to_owned(),
                "/usage — session messages and context estimate".to_owned(),
                "/journey — learned skills and memory entries (read-only)".to_owned(),
                "/plugins — user plugins (read-only list)".to_owned(),
                "/platforms — gateway running state (read-only)".to_owned(),
                "/billing — Nous portal sign-in state (balances not available)".to_owned(),
                "/theme [name] — dashboard theme (does not repaint this TUI)".to_owned(),
                "/skin [name] — TUI skin for accents, prompt, and pickers".to_owned(),
                "/mouse [on|off|status] — mouse capture toggle".to_owned(),
                "/reload — rescan tools and skills".to_owned(),
                "/personality [text] — show or write SOUL.md".to_owned(),
                "/update — run hermes update".to_owned(),
                "/redraw — force a full redraw".to_owned(),
                "/clear — clear the transcript".to_owned(),
                "/pet, /bg, /voice, /browser, /yolo, /approvals — not available in this build (notice only)"
                    .to_owned(),
                "/exit, /quit — leave the TUI".to_owned(),
                "Unknown /commands are rejected here (try /help); anything else is sent to the model."
                    .to_owned(),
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
            let mut lines = vec![
                format!("Profile: {}", ctx.profile_name),
                format!("Model: {effective_model}"),
                format!("Session: {effective_session}"),
            ];
            if let Ok(store) =
                hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db"))
                && let Ok(Some(title)) = store.session_title(&effective_session)
            {
                lines.push(format!("Title: {title}"));
            }
            lines.push(format!("Working directory: {cwd}"));
            app.push_system(&lines);
        }
        "model" => {
            if arg.is_empty() {
                let current_base = model_basename(&effective_model);
                let items: Vec<(String, String)> = super::KNOWN_MODELS
                    .iter()
                    .map(|(name, window)| {
                        let marker = if *name == current_base {
                            "  <- current"
                        } else {
                            ""
                        };
                        (
                            (*name).to_owned(),
                            format!(
                                "{name} ({} context){marker}",
                                format_context_length(*window)
                            ),
                        )
                    })
                    .collect();
                let selected = items
                    .iter()
                    .position(|(value, _)| value == current_base)
                    .unwrap_or(0);
                app.overlay = Some(Overlay {
                    kind: OverlayKind::Model,
                    title: format!("Select model (current: {effective_model})"),
                    items,
                    selected,
                    filter: String::new(),
                });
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
                match hermes_store::ReadOnlyStore::open_read_only(
                    &ctx.profile_home.join("state.db"),
                ) {
                    Ok(store) => match store.list_sessions() {
                        Ok(sessions) if !sessions.is_empty() => {
                            app.overlay = Some(Overlay {
                                kind: OverlayKind::Session,
                                title: "Resume session".to_owned(),
                                items: sessions
                                    .iter()
                                    .map(|s| {
                                        (
                                            s.id.clone(),
                                            format!("{} — {} messages", s.id, s.messages),
                                        )
                                    })
                                    .collect(),
                                selected: sessions
                                    .iter()
                                    .position(|s| s.id == effective_session)
                                    .unwrap_or(0),
                                filter: String::new(),
                            });
                        }
                        Ok(_) => {
                            app.push_system(&["No sessions yet.".to_owned()]);
                        }
                        Err(e) => app.push_system(&[format!("Cannot list sessions: {e}")]),
                    },
                    Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
                }
            } else {
                resume_session(app, ctx, session_override, arg);
            }
        }
        "providers" | "connectors" => {
            let providers = hermes_daemon::dashboard_api_oauth::list_providers(&ctx.profile_home);
            app.push_system(&provider_lines(&providers));
        }
        "connect" => {
            let id = arg.split_whitespace().next().unwrap_or("");
            if id.is_empty() {
                let providers =
                    hermes_daemon::dashboard_api_oauth::list_providers(&ctx.profile_home);
                app.overlay = Some(Overlay {
                    kind: OverlayKind::Provider,
                    title: "Connect provider".to_owned(),
                    items: providers
                        .iter()
                        .map(|p| {
                            let state = if p.logged_in {
                                "logged in"
                            } else {
                                "not logged in"
                            };
                            (
                                p.id.clone(),
                                format!("{} — {} [{}] — {}", p.id, p.name, p.flow, state),
                            )
                        })
                        .collect(),
                    selected: 0,
                    filter: String::new(),
                });
            } else {
                let providers =
                    hermes_daemon::dashboard_api_oauth::list_providers(&ctx.profile_home);
                match providers.iter().find(|p| p.id == id) {
                    Some(provider) if provider.flow == "device_code" => {
                        return SlashOutcome::Connect(id.to_owned());
                    }
                    Some(provider) => {
                        app.push_system(&[format!(
                            "{} uses an external CLI; run `{}` manually.",
                            provider.id, provider.cli_command
                        )]);
                    }
                    None => {
                        let ids: Vec<&str> = providers.iter().map(|p| p.id.as_str()).collect();
                        app.push_system(&[format!(
                            "Unknown provider {id}. Available: {}",
                            ids.join(", ")
                        )]);
                    }
                }
            }
        }
        "tools" => {
            let total: usize = app
                .tools_by_toolset
                .iter()
                .map(|(_, tools)| tools.len())
                .sum();
            let mut lines = vec![format!("Tools ({total}):")];
            for (toolset, tools) in &app.tools_by_toolset {
                lines.push(format!("{toolset}: {}", tools.join(", ")));
            }
            app.push_system(&lines);
        }
        "skills" => {
            let skills = scan_skills(&ctx.skills_roots);
            if skills.is_empty() {
                app.push_system(&["No skills installed.".to_owned()]);
            } else {
                let total: usize = skills.iter().map(|(_, names)| names.len()).sum();
                let mut lines = vec![format!("Skills ({total}):")];
                for (category, names) in &skills {
                    lines.push(format!("{category}: {}", names.join(", ")));
                }
                app.push_system(&lines);
            }
        }
        "history" => {
            let preview: usize = arg
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(400)
                .max(80);
            match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
                Ok(store) => match store
                    .load_messages(&hermes_contracts::SessionId::new(effective_session.clone()))
                {
                    Ok(messages) => {
                        let lines = format_history(&messages, preview);
                        if lines.is_empty() {
                            app.push_system(&["No conversation yet.".to_owned()]);
                        } else {
                            app.push_system(&lines);
                        }
                    }
                    Err(e) => app.push_system(&[format!("Cannot load history: {e}")]),
                },
                Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
            }
        }
        "config" => {
            let key_names: Vec<&str> = ["OPENAI_API_KEY", "HERMES_LLM_API_KEY"]
                .into_iter()
                .filter(|name| std::env::var(name).is_ok_and(|v| !v.trim().is_empty()))
                .collect();
            let key_state = if key_names.is_empty() {
                "not configured".to_owned()
            } else {
                format!("configured ({})", key_names.join(", "))
            };
            let terminal_state = if std::env::var("HERMES_NO_TERMINAL_TOOL").as_deref() == Ok("1") {
                "off (HERMES_NO_TERMINAL_TOOL=1)"
            } else {
                "on"
            };
            let window = match app.context_length {
                Some(n) => format_context_length(n),
                None => "unknown".to_owned(),
            };
            app.push_system(&[
                format!("Profile: {}", ctx.profile_name),
                format!("Home: {}", ctx.profile_home.display()),
                format!("Config: {}", ctx.profile_home.join("config.yaml").display()),
                format!("State DB: {}", ctx.profile_home.join("state.db").display()),
                format!("Model: {effective_model}"),
                format!("Context window: {window}"),
                format!("Terminal tool: {terminal_state}"),
                format!("Provider key: {key_state}"),
            ]);
        }
        "logs" => {
            let n: usize = arg
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(20)
                .clamp(1, 80);
            let logs_dir = ctx.profile_home.join("logs");
            let mut candidates: Vec<std::path::PathBuf> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&logs_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let is_log = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e == "log" || e == "out");
                    if is_log {
                        candidates.push(path);
                    }
                }
            }
            let preferred = candidates
                .iter()
                .find(|p| p.file_name().is_some_and(|n| n == "hermes.log"))
                .cloned()
                .or_else(|| {
                    candidates
                        .into_iter()
                        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
                });
            match preferred {
                None => {
                    app.push_system(&[format!("No log files under {} yet.", logs_dir.display())])
                }
                Some(path) => match std::fs::read(&path) {
                    Ok(bytes) => {
                        let start = bytes.len().saturating_sub(262_144);
                        let text = String::from_utf8_lossy(&bytes[start..]);
                        let name = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "?".to_owned());
                        let mut lines = vec![format!("— {name} (last {n})")];
                        lines.extend(tail_lines_text(&text, n));
                        app.push_system(&lines);
                    }
                    Err(e) => app.push_system(&[format!("Cannot read {}: {e}", path.display())]),
                },
            }
        }
        "save" => {
            match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
                Ok(store) => match store
                    .load_messages(&hermes_contracts::SessionId::new(effective_session.clone()))
                {
                    Ok(messages) => {
                        let (format, filename, redact) = parse_save_args(arg);
                        let ext = format.as_str();
                        let short: String = effective_session.chars().take(8).collect();
                        let name =
                            filename.unwrap_or_else(|| format!("hermes-session-{short}.{ext}"));
                        let path = {
                            let candidate = std::path::PathBuf::from(&name);
                            if candidate.is_absolute() {
                                candidate
                            } else {
                                std::env::current_dir()
                                    .unwrap_or_else(|_| std::path::PathBuf::from("."))
                                    .join(candidate)
                            }
                        };
                        let mut body = render_save(&format, &effective_session, &messages);
                        if redact {
                            body = redact_text(&body);
                        }
                        match std::fs::write(&path, &body) {
                            Ok(()) => app.push_system(&[format!(
                                "Saved {} ({} bytes).",
                                path.display(),
                                body.len()
                            )]),
                            Err(e) => app
                                .push_system(&[format!("Cannot save to {}: {e}", path.display())]),
                        }
                    }
                    Err(e) => app.push_system(&[format!("Cannot load session: {e}")]),
                },
                Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
            }
        }
        "title" => {
            if arg.is_empty() {
                match hermes_store::ReadOnlyStore::open_read_only(
                    &ctx.profile_home.join("state.db"),
                ) {
                    Ok(store) => match store.session_title(&effective_session) {
                        Ok(Some(title)) => {
                            app.push_system(&[format!("Title: {title}")]);
                        }
                        Ok(None) => {
                            app.push_system(&["No title set. Usage: /title <name>".to_owned()]);
                        }
                        Err(e) => app.push_system(&[format!("Cannot read title: {e}")]),
                    },
                    Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
                }
            } else {
                let sid = hermes_contracts::SessionId::new(effective_session.clone());
                // The session row may not exist until the first turn
                // seeds it; create it so /title works before then.
                use hermes_store::SessionRepo as _;
                let _ = ctx
                    .store
                    .ensure_session(&hermes_contracts::EnsureSessionRequest {
                        session_id: sid.clone(),
                        source: "cli".to_owned(),
                        parent_session_id: None,
                        model: None,
                        user_id: None,
                        session_key: None,
                    });
                match ctx.store.set_session_title(&sid, arg) {
                    Ok(()) => app.push_system(&[format!("Title set to: {arg}")]),
                    Err(e) => app.push_system(&[format!("Cannot set title: {e}")]),
                }
            }
        }
        "retry" => {
            if app.last_user_text.is_empty() {
                app.push_system(&["Nothing to retry yet.".to_owned()]);
            } else {
                return SlashOutcome::Retry(app.last_user_text.clone());
            }
        }
        "redraw" => return SlashOutcome::Redraw,
        "update" => return SlashOutcome::Update,
        "stop" => {
            if app.is_busy() {
                return SlashOutcome::Interrupt;
            }
            app.push_system(&["Nothing is running.".to_owned()]);
        }
        "queue" => {
            // Upstream grammar: list/clear act only alone; the
            // management verbs need their indexes; anything else
            // queues the whole argument as a prompt.
            let mut tokens = arg.splitn(2, char::is_whitespace);
            let verb = tokens.next().unwrap_or("").to_lowercase();
            let rest = tokens.next().map(str::trim).unwrap_or("");
            match verb.as_str() {
                "" | "list" | "ls" | "show" if rest.is_empty() => {
                    app.push_system(&app.queue_lines());
                }
                "clear" if rest.is_empty() => {
                    app.queue_edit = None;
                    let removed = app.clear_queue();
                    app.push_system(&[format!("Cleared {removed} queued prompt(s).")]);
                }
                "add" if !rest.is_empty() => {
                    app.queue_enqueue(rest);
                    app.push_system(&[format!(
                        "Queued as #{}: {}",
                        app.queue_len(),
                        clip_chars(rest, JOURNEY_MEMORY_CLIP)
                    )]);
                }
                "edit" | "set" => {
                    let mut parts = rest.splitn(2, char::is_whitespace);
                    let number = parts.next().unwrap_or("").parse::<usize>();
                    let text = parts.next().map(str::trim).unwrap_or("");
                    match number {
                        Ok(n) if !text.is_empty() && n >= 1 => {
                            if app.queue_replace(n - 1, text) {
                                app.push_system(&[format!("Updated queued prompt {n}.")]);
                            } else {
                                app.push_system(&[format!("No queued prompt {n}.")]);
                            }
                        }
                        _ => {
                            // Bad index or missing text enqueues
                            // the whole argument (upstream rule).
                            app.queue_enqueue(arg);
                            app.push_system(&[format!(
                                "Queued as #{}: {}",
                                app.queue_len(),
                                clip_chars(arg, JOURNEY_MEMORY_CLIP)
                            )]);
                        }
                    }
                }
                "rm" | "remove" | "delete" | "del" | "pop" => {
                    let mut parts = rest.split_whitespace();
                    let first = parts.next();
                    let extra = parts.next().is_some();
                    match (first.and_then(|n| n.parse::<usize>().ok()), extra) {
                        (Some(n), false) if n >= 1 => {
                            if app.queue_remove(n - 1) {
                                app.push_system(&[format!("Removed queued prompt {n}.")]);
                            } else {
                                app.push_system(&[format!("No queued prompt {n}.")]);
                            }
                        }
                        _ => app.push_system(&[QUEUE_USAGE.to_owned()]),
                    }
                }
                "move" => {
                    let mut parts = rest.split_whitespace();
                    let parsed = (
                        parts.next().and_then(|n| n.parse::<usize>().ok()),
                        parts.next().and_then(|n| n.parse::<usize>().ok()),
                        parts.next().is_some(),
                    );
                    match parsed {
                        (Some(a), Some(b), false) if a >= 1 && b >= 1 => {
                            if app.queue_move(a - 1, b - 1) {
                                app.push_system(&[format!("Moved queued prompt {a} to {b}.")]);
                            } else {
                                app.push_system(&[format!(
                                    "No queued prompt {} (queue has {}).",
                                    if a > app.queue_len() { a } else { b },
                                    app.queue_len()
                                )]);
                            }
                        }
                        _ => app.push_system(&[QUEUE_USAGE.to_owned()]),
                    }
                }
                _ => {
                    app.queue_enqueue(arg);
                    app.push_system(&[format!(
                        "Queued as #{}: {}",
                        app.queue_len(),
                        clip_chars(arg, JOURNEY_MEMORY_CLIP)
                    )]);
                }
            }
        }
        "steer" => {
            if arg.is_empty() {
                app.push_system(&["Usage: /steer <instruction>".to_owned()]);
            } else {
                return SlashOutcome::Steer(arg.to_owned());
            }
        }
        "copy" => match last_assistant_block(app.transcript()) {
            Some(text) => return SlashOutcome::Copy(text),
            None => app.push_system(&["Nothing to copy yet.".to_owned()]),
        },
        "compress" => {
            if app.is_busy() {
                app.push_system(&["Wait for the turn to finish first.".to_owned()]);
            } else {
                return SlashOutcome::Compress;
            }
        }
        "setup" => {
            let section_word = arg.split_whitespace().next().unwrap_or("");
            if section_word == "status" {
                let home = &ctx.profile_home;
                let config_path = home.join("config.yaml");
                let db_path = home.join("state.db");
                let key_names: Vec<&str> = ["OPENAI_API_KEY", "HERMES_LLM_API_KEY"]
                    .into_iter()
                    .filter(|name| std::env::var(name).is_ok_and(|v| !v.trim().is_empty()))
                    .collect();
                let key_state = if key_names.is_empty() {
                    "not configured".to_owned()
                } else {
                    format!("configured ({})", key_names.join(", "))
                };
                let window = match app.context_length {
                    Some(n) => format_context_length(n),
                    None => "unknown".to_owned(),
                };
                let skills_total: usize = app
                    .skills_by_category
                    .iter()
                    .map(|(_, skills)| skills.len())
                    .sum();
                let tools_total: usize = app
                    .tools_by_toolset
                    .iter()
                    .map(|(_, tools)| tools.len())
                    .sum();
                let present = |path: &std::path::Path| {
                    if path.exists() { "present" } else { "missing" }
                };
                let mut lines = vec![
                    "Setup checklist:".to_owned(),
                    format!(
                        "Profile {}: {} ([{}])",
                        ctx.profile_name,
                        home.display(),
                        present(home)
                    ),
                    format!(
                        "Config {}: [{}]",
                        config_path.display(),
                        present(&config_path)
                    ),
                    format!("Model: {effective_model} (context {window})"),
                    format!("API key: {key_state}"),
                    format!("Skills: {skills_total} installed across roots"),
                    format!("Tools: {tools_total} registered"),
                    format!("State DB {}: [{}]", db_path.display(), present(&db_path)),
                ];
                if !config_path.exists() {
                    lines.push(format!(
                        "Next: create {} (model/provider settings), then restart.",
                        config_path.display()
                    ));
                }
                if key_names.is_empty() {
                    lines.push(format!(
                        "Next: set OPENAI_API_KEY in {} or your shell environment.",
                        home.join(".env").display()
                    ));
                }
                if !db_path.exists() {
                    lines.push(
                        "Next: send any chat message to create the state database.".to_owned(),
                    );
                }
                lines.push("Next: /config for details, /model to switch models.".to_owned());
                app.push_system(&lines);
            } else if matches!(
                section_word,
                "" | "model" | "terminal" | "gateway" | "tools" | "agent"
            ) {
                if app.is_busy() {
                    app.push_system(&["Wait for the turn to finish first.".to_owned()]);
                } else {
                    let section = if section_word.is_empty() {
                        None
                    } else {
                        Some(section_word)
                    };
                    match build_setup_wizard(&ctx.profile_home, &effective_model, section) {
                        Ok(wizard) => app.setup = Some(wizard),
                        Err(e) => app
                            .push_system(&[format!("Cannot open setup: {e} Nothing was changed.")]),
                    }
                }
            } else {
                app.push_system(&[format!(
                    "Unknown setup section: {section_word}. Valid: model, terminal, gateway, tools, agent, status."
                )]);
            }
        }
        "agents" => {
            match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
                Ok(store) => {
                    let queried = store.with_connection(|conn| {
                        let mut stmt = conn.prepare(
                            "SELECT id, COALESCE(parent_session_id, ''), \
                             COALESCE(source, ''), COALESCE(message_count, 0), \
                             COALESCE(model, ''), COALESCE(title, ''), \
                             COALESCE(started_at, 0) \
                             FROM sessions \
                             WHERE parent_session_id IS NOT NULL \
                             AND parent_session_id <> '' \
                             ORDER BY started_at DESC LIMIT 10",
                        )?;
                        let rows = stmt.query_map([], |row| {
                            Ok((
                                row.get::<_, String>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, String>(2)?,
                                row.get::<_, i64>(3)?,
                                row.get::<_, String>(4)?,
                                row.get::<_, String>(5)?,
                                row.get::<_, i64>(6)?,
                            ))
                        })?;
                        let mut out = Vec::new();
                        for row in rows {
                            out.push(row?);
                        }
                        Ok(out)
                    });
                    match queried {
                        Ok(agents) if agents.is_empty() => {
                            app.push_system(&["No delegated agents.".to_owned()]);
                        }
                        Ok(agents) => {
                            let mut lines = vec!["Delegated agents:".to_owned()];
                            for (id, parent, source, messages, model, title, _started) in agents {
                                let current = if id == effective_session {
                                    " <- current"
                                } else {
                                    ""
                                };
                                lines.push(format!(
                                    "{id} — parent {parent} [{source}] {messages} msgs \
                                     model={model} title={title}{current}"
                                ));
                            }
                            app.push_system(&lines);
                        }
                        Err(e) => app.push_system(&[format!("Cannot list agents: {e}")]),
                    }
                }
                Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
            }
        }
        "busy" => {
            if app.is_busy() {
                app.push_system(&[format!(
                    "Busy: turn running ({} elapsed, {} queued).",
                    fmt_duration(app.busy_elapsed().unwrap_or_default()),
                    app.queue_len()
                )]);
            } else {
                app.push_system(&[format!(
                    "Idle: no turn running ({} queued).",
                    app.queue_len()
                )]);
            }
        }
        "details" => {
            app.show_tool_args = !app.show_tool_args;
            app.push_system(&[format!(
                "Tool args {}.",
                if app.show_tool_args {
                    "shown"
                } else {
                    "hidden"
                }
            )]);
        }
        "statusbar" => {
            app.show_statusbar = !app.show_statusbar;
            app.push_system(&[format!(
                "Status bar {}.",
                if app.show_statusbar { "on" } else { "off" }
            )]);
        }
        "memory" => {
            let mut lines: Vec<String> = Vec::new();
            for file in ["MEMORY.md", "USER.md"] {
                let path = ctx.profile_home.join("memories").join(file);
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        lines.push(format!("{}:", path.display()));
                        let body: Vec<String> = text.lines().take(8).map(str::to_owned).collect();
                        if body.is_empty() {
                            lines.push("(empty)".to_owned());
                        } else {
                            lines.extend(body);
                        }
                    }
                    Err(_) => lines.push(format!("(no {file} yet — {})", path.display())),
                }
            }
            app.push_system(&lines);
        }
        "branch" => {
            let output = std::process::Command::new("git")
                .args(["rev-parse", "--abbrev-ref", "HEAD"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .output();
            match output {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    app.push_system(&["git not found on PATH.".to_owned()]);
                }
                Err(e) => {
                    app.push_system(&[format!("Cannot run git: {e}")]);
                }
                Ok(out) if !out.status.success() => {
                    app.push_system(&[format!("Not a git repository (cwd {}).", cwd_label())]);
                }
                Ok(out) => {
                    let branch = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    let short = std::process::Command::new("git")
                        .args(["rev-parse", "--short", "HEAD"])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::piped())
                        .stderr(std::process::Stdio::piped())
                        .output()
                        .ok()
                        .filter(|o| o.status.success())
                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                        .unwrap_or_default();
                    let dirty = std::process::Command::new("git")
                        .args(["status", "--porcelain"])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::piped())
                        .stderr(std::process::Stdio::piped())
                        .output()
                        .ok()
                        .filter(|o| o.status.success())
                        .map(|o| {
                            String::from_utf8_lossy(&o.stdout)
                                .lines()
                                .filter(|line| !line.is_empty())
                                .count()
                        })
                        .unwrap_or(0);
                    let head = if branch == "HEAD" {
                        format!("Detached HEAD: {short}")
                    } else if short.is_empty() {
                        format!("Branch: {branch}")
                    } else {
                        format!("Branch: {branch} ({short})")
                    };
                    let tree = if dirty == 0 {
                        "Working tree: clean.".to_owned()
                    } else {
                        format!("Working tree: dirty ({dirty} changes).")
                    };
                    app.push_system(&[head, tree]);
                }
            }
        }
        "rollback" => {
            if app.is_busy() {
                app.push_system(&["Wait for the turn to finish first.".to_owned()]);
            } else {
                let parsed = arg.split_whitespace().next().map(str::parse::<usize>);
                match parsed {
                    Some(Err(_)) => {
                        app.push_system(&["Usage: /rollback [n]".to_owned()]);
                    }
                    Some(Ok(0)) => {
                        app.push_system(&["Usage: /rollback [n]".to_owned()]);
                    }
                    _ => {
                        let count = parsed.and_then(Result::ok).unwrap_or(1).clamp(1, 10);
                        let sid = hermes_contracts::SessionId::new(effective_session.clone());
                        let mut removed_total = 0usize;
                        let mut exchanges = 0usize;
                        let mut failure: Option<String> = None;
                        for _ in 0..count {
                            match ctx.store.undo_last_exchange(&sid) {
                                Ok(0) => break,
                                Ok(removed) => {
                                    removed_total += removed;
                                    exchanges += 1;
                                }
                                Err(e) => {
                                    failure = Some(e.to_string());
                                    break;
                                }
                            }
                        }
                        if exchanges > 0 {
                            app.trim_exchanges_back(exchanges);
                        }
                        match failure {
                            Some(e) => {
                                app.push_system(&[format!("Cannot rollback: {e}")]);
                            }
                            None if exchanges == 0 => {
                                app.push_system(&["Nothing to roll back.".to_owned()]);
                            }
                            None => {
                                app.push_system(&[format!(
                                    "Rolled back {exchanges} exchange(s) \
                                     ({removed_total} rows)."
                                )]);
                            }
                        }
                    }
                }
            }
        }
        "replay" => {
            if app.is_busy() {
                app.push_system(&["Wait for the turn to finish first.".to_owned()]);
            } else {
                match hermes_store::ReadOnlyStore::open_read_only(
                    &ctx.profile_home.join("state.db"),
                ) {
                    Ok(store) => match store
                        .load_messages(&hermes_contracts::SessionId::new(effective_session.clone()))
                    {
                        Ok(messages) if messages.is_empty() => {
                            app.push_system(&["No messages to replay.".to_owned()]);
                        }
                        Ok(messages) => {
                            app.push_system(&[format!(
                                "— replay: {effective_session} ({} messages) —",
                                messages.len()
                            )]);
                            for message in &messages {
                                let content = message.content.as_deref().unwrap_or("");
                                match message.role.as_str() {
                                    "system" => {}
                                    "user" => {
                                        let mut lines = content.lines();
                                        match lines.next() {
                                            Some(first) => {
                                                let stamped = app.stamp(first);
                                                app.append_line(format!("You: {stamped}"));
                                            }
                                            None => app.append_line("You:".to_owned()),
                                        }
                                        for line in lines {
                                            app.append_line(line);
                                        }
                                    }
                                    "assistant" => {
                                        if content.is_empty()
                                            && message
                                                .tool_calls
                                                .as_ref()
                                                .and_then(serde_json::Value::as_array)
                                                .is_some_and(|calls| !calls.is_empty())
                                        {
                                            app.append_line("Assistant: (tool call)".to_owned());
                                        } else {
                                            let mut lines = content.lines();
                                            match lines.next() {
                                                Some(first) => {
                                                    let stamped = app.stamp(first);
                                                    app.append_line(format!(
                                                        "Assistant: {stamped}"
                                                    ));
                                                }
                                                None => app.append_line("Assistant:".to_owned()),
                                            }
                                            for line in lines {
                                                app.append_line(line);
                                            }
                                        }
                                    }
                                    "tool" => {
                                        let name = message.tool_name.as_deref().unwrap_or("tool");
                                        app.append_line(format!("System: {name}: {content}"));
                                    }
                                    other => {
                                        app.append_line(format!("System: {other}: {content}"));
                                    }
                                }
                            }
                            app.scroll_offset = 0;
                        }
                        Err(e) => app.push_system(&[format!("Cannot load history: {e}")]),
                    },
                    Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
                }
            }
        }
        "prompt" => {
            match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
                Ok(store) => match store
                    .load_messages(&hermes_contracts::SessionId::new(effective_session.clone()))
                {
                    Ok(messages) => match messages.iter().find(|m| m.role == "system") {
                        Some(system) => {
                            let content = system.content.as_deref().unwrap_or("");
                            let total_chars = content.chars().count();
                            let total_lines = content.lines().count();
                            let mut lines = vec![format!("System prompt ({total_chars} chars):")];
                            lines.extend(content.lines().take(30).map(str::to_owned));
                            if total_lines > 30 {
                                lines.push(format!(
                                    "… ({} more lines; {total_chars} chars total)",
                                    total_lines - 30
                                ));
                            }
                            app.push_system(&lines);
                        }
                        None => app.push_system(&[
                            "No system prompt recorded for this session.".to_owned()
                        ]),
                    },
                    Err(e) => app.push_system(&[format!("Cannot load history: {e}")]),
                },
                Err(e) => app.push_system(&[format!("Cannot open session store: {e}")]),
            }
        }
        "verbose" => {
            app.verbose = !app.verbose;
            app.push_system(&[format!(
                "Verbose {}.",
                if app.verbose {
                    "on (reasoning rows shown while streaming)"
                } else {
                    "off"
                }
            )]);
        }
        "timestamps" => {
            app.show_timestamps = !app.show_timestamps;
            app.push_system(&[format!(
                "Timestamps {}.",
                if app.show_timestamps { "on" } else { "off" }
            )]);
        }
        "usage" => {
            let count =
                hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db"))
                    .and_then(|store| {
                        store.load_messages(&hermes_contracts::SessionId::new(
                            effective_session.clone(),
                        ))
                    })
                    .map(|messages| messages.len());
            let ctx_seg = match (app.ctx_used, app.context_length) {
                (Some(used), Some(max)) if max > 0 => format!(
                    "~{}/{} tok ({}%)",
                    compact_number(used),
                    compact_number(max),
                    used * 100 / max
                ),
                (Some(used), Some(_)) => format!("~{} tok (window unknown)", compact_number(used)),
                (Some(used), None) => format!("~{} tok (window unknown)", compact_number(used)),
                (None, Some(max)) => format!("-- (window {})", compact_number(max)),
                (None, None) => "-- (no completed turn yet)".to_owned(),
            };
            let mut lines = vec![format!("Session: {effective_session}")];
            match count {
                Ok(n) => lines.push(format!("Messages: {n}")),
                Err(e) => lines.push(format!("Messages: cannot load ({e})")),
            }
            lines.push(format!("Context: {ctx_seg}"));
            lines.push(format!(
                "Tools: {} registered",
                app.tools_by_toolset
                    .iter()
                    .map(|(_, tools)| tools.len())
                    .sum::<usize>()
            ));
            app.push_system(&lines);
        }
        "undo" => {
            if app.is_busy() {
                app.push_system(&["Wait for the turn to finish first.".to_owned()]);
            } else if app.last_user_text.is_empty() {
                app.push_system(&["Nothing to undo.".to_owned()]);
            } else {
                let sid = hermes_contracts::SessionId::new(effective_session.clone());
                match ctx.store.undo_last_exchange(&sid) {
                    Ok(removed) => {
                        let text = app.last_user_text.clone();
                        app.trim_last_exchange(&text);
                        app.push_system(&[format!("Undid last exchange ({removed} rows).")]);
                    }
                    Err(e) => app.push_system(&[format!("Cannot undo: {e}")]),
                }
            }
        }
        "reload" => {
            let tools = super::cli_tool_registry(&ctx.skills_roots)
                .map(|registry| super::cli_tool_groups(&registry.definitions()))
                .unwrap_or_default();
            let skills = scan_skills(&ctx.skills_roots);
            let tool_count: usize = tools.iter().map(|(_, t)| t.len()).sum();
            let skill_count: usize = skills.iter().map(|(_, s)| s.len()).sum();
            app.tools_by_toolset = tools;
            app.skills_by_category = skills;
            app.push_system(&[format!(
                "Reloaded: {tool_count} tools, {skill_count} skills."
            )]);
        }
        "personality" => {
            let path = ctx.profile_home.join("SOUL.md");
            if arg.is_empty() {
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        let mut lines: Vec<String> =
                            text.lines().take(10).map(str::to_owned).collect();
                        if lines.is_empty() {
                            lines.push("(empty SOUL.md)".to_owned());
                        }
                        app.push_system(&lines);
                    }
                    Err(_) => {
                        app.push_system(&[format!(
                            "No SOUL.md at {} yet. Usage: /personality <identity text>",
                            path.display()
                        )]);
                    }
                }
            } else {
                let write = (|| -> std::io::Result<()> {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&path, arg)
                })();
                match write {
                    Ok(()) => app.push_system(&[
                        "Wrote SOUL.md (applies from the next session).".to_owned()
                    ]),
                    Err(e) => app.push_system(&[format!("Cannot write SOUL.md: {e}")]),
                }
            }
        }
        "version" => {
            app.push_system(&[format!("hermes-agent tui {}", env!("CARGO_PKG_VERSION"))]);
        }
        "whoami" => {
            app.push_system(&[
                format!("Profile: {}", ctx.profile_name),
                format!("Model: {effective_model}"),
                format!("Session: {effective_session}"),
                format!("Home: {}", ctx.profile_home.display()),
            ]);
        }
        "profile" => {
            let roots = if ctx.skills_roots.is_empty() {
                "(none)".to_owned()
            } else {
                ctx.skills_roots
                    .iter()
                    .map(|root| root.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            app.push_system(&[
                format!("Profile: {}", ctx.profile_name),
                format!("Home: {}", ctx.profile_home.display()),
                format!("Config: {}", ctx.profile_home.join("config.yaml").display()),
                format!("State DB: {}", ctx.profile_home.join("state.db").display()),
                format!("Skills roots ({}) : {roots}", ctx.skills_roots.len()),
            ]);
        }
        "context" => {
            let count =
                hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db"))
                    .and_then(|store| {
                        store.load_messages(&hermes_contracts::SessionId::new(
                            effective_session.clone(),
                        ))
                    })
                    .map(|messages| messages.len());
            let ctx_seg = match (app.ctx_used, app.context_length) {
                (Some(used), Some(max)) if max > 0 => format!(
                    "~{}/{} tok ({}%)",
                    compact_number(used),
                    compact_number(max),
                    used * 100 / max
                ),
                (Some(used), _) => format!("~{} tok (window unknown)", compact_number(used)),
                (None, Some(max)) => format!("-- (window {})", compact_number(max)),
                (None, None) => "-- (no completed turn yet)".to_owned(),
            };
            let mut lines = vec![format!("Session: {effective_session}")];
            match count {
                Ok(n) => lines.push(format!("Messages: {n}")),
                Err(e) => lines.push(format!("Messages: cannot load ({e})")),
            }
            lines.push(format!("Context: {ctx_seg}"));
            app.push_system(&lines);
        }
        "diff" => {
            let output = std::process::Command::new("git")
                .args(["diff", "--stat"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .output();
            match output {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    app.push_system(&["git not found on PATH.".to_owned()]);
                }
                Err(e) => {
                    app.push_system(&[format!("Cannot run git: {e}")]);
                }
                Ok(out) if !out.status.success() => {
                    app.push_system(&[format!("Not a git repository (cwd {}).", cwd_label())]);
                }
                Ok(out) => {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let stat_lines: Vec<String> = text
                        .lines()
                        .filter(|line| !line.trim().is_empty())
                        .map(str::to_owned)
                        .collect();
                    if stat_lines.is_empty() {
                        app.push_system(&["No unstaged changes.".to_owned()]);
                    } else {
                        let mut lines = vec!["Unstaged changes (git diff --stat):".to_owned()];
                        lines.extend(stat_lines.into_iter().take(20));
                        app.push_system(&lines);
                    }
                }
            }
        }
        "theme" => {
            let home = &ctx.profile_home;
            let mut available: Vec<String> = DASHBOARD_BUILTIN_THEMES
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            if let Ok(entries) = std::fs::read_dir(home.join("dashboard-themes")) {
                let mut user: Vec<String> = entries
                    .flatten()
                    .filter_map(|entry| {
                        let path = entry.path();
                        (path.extension().and_then(|e| e.to_str()) == Some("yaml"))
                            .then(|| path.file_stem()?.to_str().map(str::to_owned))
                            .flatten()
                    })
                    .collect();
                user.sort();
                for name in user {
                    if !available.contains(&name) {
                        available.push(name);
                    }
                }
            }
            match read_profile_config_value(home) {
                Err(e) => {
                    app.push_system(&[format!("Cannot read dashboard theme: {e}")]);
                }
                Ok(config) => {
                    let active = config_get_str(&config, "dashboard", "theme")
                        .unwrap_or_else(|| "default".to_owned());
                    let wanted = arg.split_whitespace().next().unwrap_or("");
                    if wanted.is_empty() {
                        app.push_system(&[
                            format!("Dashboard theme: {active}"),
                            format!("Themes: {}", available.join(", ")),
                            "This changes the dashboard theme only; it does not repaint this TUI (see /skin)."
                                .to_owned(),
                        ]);
                    } else if available.iter().any(|name| name == wanted) {
                        match write_config_patch(
                            home,
                            "dashboard",
                            "theme",
                            serde_json::json!(wanted),
                        ) {
                            Ok(()) => app.push_system(&[format!(
                                "Dashboard theme set to {wanted}. (This TUI does not repaint; see /skin.)"
                            )]),
                            Err(e) => app
                                .push_system(&[format!("Cannot set dashboard theme: {e}")]),
                        }
                    } else {
                        app.push_system(&[format!(
                            "Unknown theme {wanted}. Available: {}",
                            available.join(", ")
                        )]);
                    }
                }
            }
        }
        "skin" => {
            let home = &ctx.profile_home;
            let wanted = arg.split_whitespace().next().unwrap_or("");
            if wanted.is_empty() {
                let names = all_skin_names(home);
                let markers: Vec<String> = names
                    .iter()
                    .map(|name| {
                        if name == &app.skin_name {
                            format!("{name} <- active")
                        } else {
                            name.clone()
                        }
                    })
                    .collect();
                app.push_system(&[
                    format!("TUI skin: {} (active)", app.skin_name),
                    format!("Skins: {}", markers.join(", ")),
                    "Applies to this TUI's picker/setup accents, rules, and composer prompt."
                        .to_owned(),
                ]);
            } else {
                match skin_palette_for(home, wanted) {
                    Some(palette) => {
                        match write_config_patch(home, "display", "skin", serde_json::json!(wanted))
                        {
                            Ok(()) => {
                                app.skin_name = wanted.to_owned();
                                app.skin = palette;
                                app.push_system(&[format!(
                                    "Skin set to {wanted} (applies to this TUI's accents, rules, prompt, and pickers)."
                                )]);
                            }
                            Err(e) => app.push_system(&[format!("Cannot set skin: {e}")]),
                        }
                    }
                    None => app.push_system(&[format!(
                        "Unknown skin {wanted}. Available: {}",
                        all_skin_names(home).join(", ")
                    )]),
                }
            }
        }
        "journey" => {
            let verb = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            if verb == "delete" || verb == "edit" {
                app.push_system(&[
                    "/journey delete and edit are not available in this build (read-only list only). Nothing was deleted or changed."
                        .to_owned(),
                ]);
            } else if verb.is_empty() || verb == "list" {
                let home = &ctx.profile_home;
                let mut lines = vec!["Journey:".to_owned()];
                let mut ledger_paths: Vec<PathBuf> = ctx
                    .skills_roots
                    .iter()
                    .map(|root| root.join(".usage.json"))
                    .collect();
                ledger_paths.push(home.join("skills").join(".usage.json"));
                let ledger_path = ledger_paths.iter().find(|path| path.is_file()).cloned();
                match ledger_path {
                    Some(path) => match hermes_skills::UsageLedger::load(&path) {
                        Ok(ledger) => {
                            let mut learned: Vec<(&String, &hermes_skills::UsageRecord)> = ledger
                                .all()
                                .iter()
                                .filter(|(_, rec)| {
                                    rec.created_by.as_deref() == Some("agent")
                                        || rec.activity_count() > 0
                                })
                                .collect();
                            learned.sort_by(|a, b| {
                                b.1.last_used_at
                                    .cmp(&a.1.last_used_at)
                                    .then_with(|| a.0.cmp(b.0))
                            });
                            lines.push(format!("Learned skills ({}):", learned.len()));
                            for (name, rec) in learned {
                                lines.push(format!(
                                    "{name} — used {}×, viewed {}×, patched {}× (last {})",
                                    rec.use_count,
                                    rec.view_count,
                                    rec.patch_count,
                                    rec.last_used_at.as_deref().unwrap_or("-")
                                ));
                            }
                        }
                        Err(e) => {
                            lines.push(format!("Learned skills: cannot read usage ledger ({e})."));
                        }
                    },
                    None => {
                        let skills = scan_skills(&ctx.skills_roots);
                        let total: usize = skills.iter().map(|(_, names)| names.len()).sum();
                        lines.push(format!(
                            "Learned skills: no usage ledger found ({total} skills installed)."
                        ));
                        for (category, names) in &skills {
                            lines.push(format!("{category}: {}", names.join(", ")));
                        }
                    }
                }
                let memory_path = home.join("memories").join("MEMORY.md");
                let entries: Vec<String> = std::fs::read_to_string(&memory_path)
                    .map(|text| {
                        text.split(MEMORY_ENTRY_DELIMITER)
                            .map(str::trim)
                            .filter(|entry| !entry.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                if entries.is_empty() {
                    lines.push("Memory entries: none yet.".to_owned());
                } else {
                    lines.push(format!("Memory entries ({}):", entries.len()));
                    for entry in entries.iter().take(JOURNEY_MEMORY_PREVIEW_MAX) {
                        lines.push(format!(
                            "- {}",
                            clip_chars(&entry.replace('\n', " "), JOURNEY_MEMORY_CLIP)
                        ));
                    }
                }
                app.push_system(&lines);
            } else {
                app.push_system(&["Usage: /journey [list|delete <id>|edit <id>]".to_owned()]);
            }
        }
        "plugins" => {
            let verb = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            if verb == "update" || verb == "auto-update" {
                app.push_system(&[format!(
                    "/plugins {verb} is not available in this build: plugin install and update are not wired yet. Nothing was updated."
                )]);
            } else if verb.is_empty() || verb == "list" {
                let home = &ctx.profile_home;
                let dir = home.join("plugins");
                let mut names: Vec<String> = Vec::new();
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if path.is_dir() && path.join("plugin.yaml").is_file() {
                            names.push(entry.file_name().to_string_lossy().into_owned());
                        }
                    }
                }
                names.sort();
                let mut lines = vec!["Plugins:".to_owned()];
                if names.is_empty() {
                    lines.push(format!("No user plugins found under {}.", dir.display()));
                } else {
                    for name in &names {
                        lines.push(format!("- {name} (plugin.yaml)"));
                    }
                }
                match read_profile_config_value(home) {
                    Ok(config) => {
                        for key in ["enabled", "disabled"] {
                            if let Some(list) = config
                                .get("plugins")
                                .and_then(|p| p.get(key))
                                .and_then(|v| {
                                    v.as_array().map(|items| {
                                        items
                                            .iter()
                                            .filter_map(serde_json::Value::as_str)
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    })
                                })
                                && !list.is_empty()
                            {
                                lines.push(format!("{key} in config: {list}"));
                            }
                        }
                    }
                    Err(e) => lines.push(format!("Cannot read plugin config ({e}).")),
                }
                app.push_system(&lines);
            } else {
                app.push_system(&["Usage: /plugins [list|update]".to_owned()]);
            }
        }
        "platforms" => {
            let verb = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            if verb == "pause" || verb == "resume" {
                app.push_system(&[format!(
                    "/platforms {verb} acts on a running gateway's adapter: send it from a messaging chat."
                )]);
            } else {
                let home = &ctx.profile_home;
                let record = hermes_daemon::pid_lock::read_pid_record(
                    &home.join(hermes_daemon::pid_lock::PID_FILENAME),
                );
                let detail = "Platform detail is available from the gateway/dashboard status API; this chat cannot list adapters.".to_owned();
                match record {
                    Some(rec) if hermes_daemon::pid_lock::record_pid_is_live(&rec) => {
                        app.push_system(&[
                            format!(
                                "Gateway: running (pid {}, home {}).",
                                rec.pid, rec.hermes_home
                            ),
                            detail,
                        ]);
                    }
                    Some(rec) => {
                        app.push_system(&[
                            format!("Gateway: not running (stale pid record {}).", rec.pid),
                            detail,
                        ]);
                    }
                    None => {
                        app.push_system(&[
                            format!(
                                "Gateway: not running (no {} record under {}).",
                                hermes_daemon::pid_lock::PID_FILENAME,
                                home.display()
                            ),
                            detail,
                        ]);
                    }
                }
            }
        }
        "billing" => {
            let home = &ctx.profile_home;
            let verb = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            let has_nous = std::env::var("NOUS_API_KEY").is_ok_and(|v| !v.trim().is_empty())
                || std::fs::read_to_string(home.join(".env"))
                    .ok()
                    .and_then(|text| hermes_config::parse_dotenv_layer(&text).ok())
                    .is_some_and(|keys| keys.contains_key("NOUS_API_KEY"));
            let config = read_profile_config_value(home).unwrap_or_else(|_| serde_json::json!({}));
            let provider = config_get_str(&config, "model", "provider").unwrap_or_default();
            let configured = has_nous || !provider.is_empty();
            let portal_url = config_get_str(&config, "portal", "portal_url")
                .or_else(|| has_nous.then(|| NOUS_PORTAL_DEFAULT_URL.to_owned()));
            let unavailable = "/billing balance and top-up are not available in this build: the Nous billing account API is not wired yet. Nothing was charged.".to_owned();
            if matches!(verb.as_str(), "topup" | "upgrade" | "balance") {
                let mut lines = vec![unavailable];
                if let Some(url) = &portal_url {
                    lines.push(format!("Manage your plan at {url}"));
                }
                app.push_system(&lines);
            } else {
                let mut lines = vec![
                    format!(
                        "Nous portal: {} (NOUS_API_KEY {}).",
                        if configured {
                            "configured"
                        } else {
                            "not configured"
                        },
                        if has_nous {
                            "configured"
                        } else {
                            "not configured"
                        }
                    ),
                    format!("Subscription: {NOUS_SUBSCRIPTION_URL}"),
                    unavailable,
                ];
                if let Some(url) = &portal_url {
                    lines.push(format!("Portal: {url}"));
                }
                app.push_system(&lines);
            }
        }
        "pet" => {
            app.push_system(&[
                "/pet is not available in this build: no pet renderer is wired for the terminal UI yet. Nothing was changed."
                    .to_owned(),
            ]);
        }
        "bg" => {
            app.push_system(&[
                "/bg is not available in this build: background sessions cannot be started from this chat yet, so nothing was queued."
                    .to_owned(),
            ]);
        }
        "voice" => {
            let verb = arg
                .split_whitespace()
                .next()
                .unwrap_or("status")
                .to_lowercase();
            if verb == "status" {
                app.push_system(&[
                    "/voice status is not available in this build: microphone capture and spoken playback are not wired into this terminal UI."
                        .to_owned(),
                ]);
            } else {
                app.push_system(&[format!(
                    "/voice {verb} is not available in this build: microphone capture and spoken playback are not wired into this terminal UI, so voice mode was not enabled."
                )]);
            }
        }
        "browser" => {
            let verb = arg
                .split_whitespace()
                .next()
                .unwrap_or("connect")
                .to_lowercase();
            app.push_system(&[format!(
                "/browser {verb} is not available in this build: this terminal UI cannot attach to your running browser. Nothing was changed."
            )]);
        }
        "yolo" => {
            app.push_system(&[
                "/yolo is not available in this build: tool approvals are not wired into this terminal UI, so no approval gate was changed and YOLO mode stays off."
                    .to_owned(),
            ]);
        }
        "approvals" => {
            app.push_system(&[
                "/approvals is not available in this build: tool approvals are not wired into this terminal UI, so nothing was changed."
                    .to_owned(),
            ]);
        }
        "approve" | "deny" => {
            app.push_system(&[format!(
                "/{name} is not available in this build: tool approvals are not wired into this terminal UI, so nothing was {}.",
                if name == "approve" { "approved" } else { "denied" }
            )]);
        }
        "mouse" => {
            let verb = arg
                .split_whitespace()
                .next()
                .unwrap_or("status")
                .to_lowercase();
            match verb.as_str() {
                "on" => return SlashOutcome::MouseToggle(true),
                "off" => return SlashOutcome::MouseToggle(false),
                "" | "status" => {
                    app.push_system(&[format!(
                        "Mouse tracking {} (toggle with /mouse on|off).",
                        if app.mouse_enabled { "on" } else { "off" }
                    )]);
                }
                _ => app.push_system(&["Usage: /mouse [on|off|status]".to_owned()]),
            }
        }
        "fork" => {
            app.push_system(&[
                "/fork is not available in this build: session forking is not wired yet. Nothing was forked."
                    .to_owned(),
            ]);
        }
        "compose" => {
            app.push_system(&[
                "/compose is not available in this build: opening an editor is not wired yet. Nothing was changed. (/prompt shows the stored system prompt.)"
                    .to_owned(),
            ]);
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

/// Dispatch one slash line through [`handle_tui_command`] and act
/// on its outcome in the runner (shared by the key-submit arm and
/// the queue drain at loop top).
#[allow(clippy::too_many_arguments)]
fn dispatch_slash<W: Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    app: &mut App,
    ctx: &ChatContext,
    text: &str,
    session_override: &mut Option<String>,
    model_override: &mut Option<String>,
    turn_tx: &mpsc::Sender<Result<(String, Option<usize>), String>>,
    live_tx: &mpsc::Sender<LiveEvent>,
    notice_tx: &mpsc::Sender<String>,
    current_cancel: &mut Option<hermes_agent::CancellationToken>,
    pending_steer: &mut Option<PendingSteer>,
    needs_clear: &mut bool,
) -> SlashDispatch {
    match handle_tui_command(app, ctx, text, session_override, model_override) {
        SlashOutcome::Quit => SlashDispatch::Quit,
        SlashOutcome::Handled => SlashDispatch::Turnless,
        SlashOutcome::Retry(retry_text) => {
            // Python retry: undo the last exchange (store + UI), resend.
            let effective = session_override
                .clone()
                .unwrap_or_else(|| ctx.session_id.clone());
            let _ = ctx
                .store
                .undo_last_exchange(&hermes_contracts::SessionId::new(effective));
            app.trim_last_exchange(&retry_text);
            app.begin_turn(&retry_text);
            *current_cancel = Some(spawn_turn(
                turn_tx,
                live_tx,
                ctx,
                session_override,
                model_override,
                &retry_text,
            ));
            SlashDispatch::TurnStarted
        }
        SlashOutcome::Redraw => {
            *needs_clear = true;
            SlashDispatch::Turnless
        }
        SlashOutcome::Connect(id) => {
            let tx = notice_tx.clone();
            let home = ctx.profile_home.clone();
            let profile = ctx.profile_name.clone();
            tokio::spawn(async move {
                run_device_login(home, profile, id, tx).await;
            });
            SlashDispatch::Turnless
        }
        SlashOutcome::Update => {
            let tx = notice_tx.clone();
            let profile = ctx.profile_name.clone();
            tokio::spawn(async move {
                run_update_task(tx, profile).await;
            });
            SlashDispatch::Turnless
        }
        SlashOutcome::Interrupt => {
            *pending_steer = None;
            if let Some(token) = current_cancel.take() {
                token.cancel();
            }
            app.push_system(&["[turn interrupted]".to_owned()]);
            SlashDispatch::Turnless
        }
        SlashOutcome::Steer(instruction) => {
            if app.is_busy() {
                match pending_steer.as_mut() {
                    Some(pending) => {
                        pending.instruction = format!("{}\n\n{}", pending.instruction, instruction);
                    }
                    None => {
                        *pending_steer = Some(PendingSteer {
                            original: app.last_user_text.clone(),
                            instruction,
                        });
                        if let Some(token) = current_cancel.take() {
                            token.cancel();
                        }
                        app.push_system(&["[steering]".to_owned()]);
                    }
                }
                SlashDispatch::Turnless
            } else {
                app.begin_turn(&instruction);
                *current_cancel = Some(spawn_turn(
                    turn_tx,
                    live_tx,
                    ctx,
                    session_override,
                    model_override,
                    &instruction,
                ));
                SlashDispatch::TurnStarted
            }
        }
        SlashOutcome::Copy(text) => {
            let sequence = format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()));
            let written = terminal
                .backend_mut()
                .write_all(sequence.as_bytes())
                .and_then(|()| terminal.backend_mut().flush());
            match written {
                Ok(()) => app.push_system(&[format!(
                    "Copied {} chars to clipboard.",
                    text.chars().count()
                )]),
                Err(e) => {
                    app.push_system(&[format!("Cannot copy to clipboard: {e}")]);
                }
            }
            SlashDispatch::Turnless
        }
        SlashOutcome::Compress => {
            let tx = notice_tx.clone();
            let mut task_ctx = clone_context(ctx);
            task_ctx.session_id = session_override
                .clone()
                .unwrap_or_else(|| ctx.session_id.clone());
            if let Some(model) = model_override {
                task_ctx.model = model.clone();
            }
            tokio::spawn(async move {
                run_compress_task(task_ctx, tx).await;
            });
            SlashDispatch::Turnless
        }
        SlashOutcome::MouseToggle(on) => {
            let result = {
                let backend = terminal.backend_mut();
                if on {
                    crossterm::execute!(backend, EnableMouseCapture)
                } else {
                    crossterm::execute!(backend, DisableMouseCapture)
                }
            };
            match result {
                Ok(()) => {
                    app.mouse_enabled = on;
                    app.push_system(&[format!(
                        "Mouse tracking {}.",
                        if on { "on" } else { "off" }
                    )]);
                }
                Err(e) => {
                    app.push_system(&[format!("Cannot change mouse tracking: {e}")]);
                }
            }
            SlashDispatch::Turnless
        }
    }
}

/// Apply one picker confirmation (keyboard Enter or mouse
/// double-click share this path in the runner).
fn apply_overlay_select(
    app: &mut App,
    ctx: &ChatContext,
    session_override: &mut Option<String>,
    model_override: &mut Option<String>,
    notice_tx: &mpsc::Sender<String>,
    kind: OverlayKind,
    value: String,
) {
    match kind {
        OverlayKind::Model => {
            *model_override = Some(value.clone());
            app.model_name = value.clone();
            app.push_system(&[format!("Model switched to {value} for this session.")]);
        }
        OverlayKind::Session => {
            resume_session(app, ctx, session_override, &value);
        }
        OverlayKind::Provider => {
            let providers = hermes_daemon::dashboard_api_oauth::list_providers(&ctx.profile_home);
            match providers.iter().find(|p| p.id == value) {
                Some(p) if p.flow == "device_code" => {
                    let tx = notice_tx.clone();
                    let home = ctx.profile_home.clone();
                    let profile = ctx.profile_name.clone();
                    tokio::spawn(async move {
                        run_device_login(home, profile, value, tx).await;
                    });
                }
                Some(p) => {
                    app.push_system(&[format!(
                        "{} uses an external CLI; run `{}` manually.",
                        p.id, p.cli_command
                    )]);
                }
                None => {
                    app.push_system(&[format!("Unknown provider {value}.")]);
                }
            }
        }
    }
}

/// Trailing live rows kept verbatim by `/compress`.
const COMPRESS_KEEP_LAST: usize = 6;

/// `/compress`: summarize the stored middle history (`messages[1..
/// len-6]`, clipped) with the effective model and persist it via
/// `StoreHolder::compress_middle`. Every failure path sends one
/// notice and leaves the stored history unchanged.
async fn run_compress_task(ctx: ChatContext, tx: mpsc::Sender<String>) {
    let session_id = hermes_contracts::SessionId::new(ctx.session_id.clone());
    let reader =
        match hermes_store::ReadOnlyStore::open_read_only(&ctx.profile_home.join("state.db")) {
            Ok(reader) => reader,
            Err(e) => {
                let _ = tx
                    .send(format!("Compression failed: cannot read session: {e}"))
                    .await;
                return;
            }
        };
    let messages = match reader.load_messages(&session_id) {
        Ok(messages) => messages,
        Err(e) => {
            let _ = tx
                .send(format!("Compression failed: cannot read session: {e}"))
                .await;
            return;
        }
    };
    let Some(carrier_idx) = messages.iter().position(|m| m.role != "system") else {
        let _ = tx.send("Nothing to compress yet.".to_owned()).await;
        return;
    };
    let mut tail_start = messages.len().saturating_sub(COMPRESS_KEEP_LAST);
    while tail_start > carrier_idx + 1 && messages[tail_start].role == "tool" {
        tail_start -= 1;
    }
    if tail_start <= carrier_idx + 1 {
        let _ = tx
            .send(format!(
                "Nothing to compress: only {} messages stored.",
                messages.len()
            ))
            .await;
        return;
    }
    // Include the carrier row itself: its text is overwritten by the
    // summary, so it must be part of what gets summarized.
    let mut excerpt = String::new();
    for message in &messages[carrier_idx..tail_start] {
        excerpt.push_str(&format!(
            "{}: {}\n\n",
            message.role,
            clip_chars(message.content.as_deref().unwrap_or(""), 2_000)
        ));
    }
    let prompt = format!(
        "Summarize the following conversation excerpt so the conversation can \
         continue: preserve facts, decisions, file paths, and the user's \
         requests; be concise.\n\n{}",
        excerpt.trim()
    );
    let model = ctx.model.clone();
    let transport = match super::make_transport(&model, &ctx.profile_home) {
        Ok(transport) => transport,
        Err(e) => {
            let _ = tx.send(format!("Compression failed: {e}")).await;
            return;
        }
    };
    let request = hermes_llm::NormalizedRequest::new(
        model,
        vec![serde_json::json!({"role": "user", "content": prompt})],
    );
    let response = match transport.complete(&request).await {
        Ok(response) => response,
        Err(e) => {
            let _ = tx.send(format!("Compression failed: {e}")).await;
            return;
        }
    };
    let summary = response.text.trim();
    if summary.is_empty() {
        let _ = tx
            .send(
                "Compression failed: model returned an empty summary; \
                 history unchanged."
                    .to_owned(),
            )
            .await;
        return;
    }
    let carrier = format!("[Context compressed]\n{summary}");
    match ctx
        .store
        .compress_middle(&session_id, COMPRESS_KEEP_LAST, &carrier)
    {
        Ok(0) => {
            let _ = tx.send("Nothing to compress.".to_owned()).await;
        }
        Ok(dropped) => {
            let _ = tx
                .send(format!(
                    "Compressed {dropped} messages into a summary \
                     (kept last {COMPRESS_KEEP_LAST})."
                ))
                .await;
        }
        Err(e) => {
            let _ = tx.send(format!("Compression failed: {e}")).await;
        }
    }
}

/// `/connect` device-code login: start via the daemon's in-process
/// OAuth API, show the verification URL/code, then poll the session
/// (notice lines stream into the transcript) until it settles.
async fn run_device_login(
    home: std::path::PathBuf,
    profile: String,
    provider_id: String,
    tx: mpsc::Sender<String>,
) {
    use hermes_daemon::dashboard_api_oauth as oauth;
    let name = oauth::list_providers(&home)
        .iter()
        .find(|p| p.id == provider_id)
        .map(|p| p.name.clone())
        .unwrap_or_else(|| provider_id.clone());
    let profile_name = if profile == "default" || profile.is_empty() {
        None
    } else {
        Some(profile)
    };
    let start = match oauth::start_device_login(&provider_id, profile_name, home).await {
        Ok(start) => start,
        Err(e) => {
            let _ = tx
                .send(format!("Connect failed ({}): {}", e.code, e.message))
                .await;
            return;
        }
    };
    if tx
        .send(format!(
            "Device login for {name}: open {} and enter code {} (expires in {}m). Waiting…",
            start.verification_url,
            start.user_code,
            start.expires_in / 60
        ))
        .await
        .is_err()
    {
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(start.expires_in.max(60));
    loop {
        tokio::time::sleep(Duration::from_secs(start.poll_interval.max(2))).await;
        match oauth::poll_device_login(&start.session_id) {
            None => {
                let _ = tx.send("Login session ended.".to_owned()).await;
                return;
            }
            Some(status) => match status.status.as_str() {
                "approved" => {
                    let _ = tx.send(format!("Connected to {name}.")).await;
                    return;
                }
                "pending" => {
                    if Instant::now() >= deadline {
                        oauth::cancel_device_login(&start.session_id);
                        let _ = tx
                            .send("Device code expired — run /connect again.".to_owned())
                            .await;
                        return;
                    }
                }
                other => {
                    let detail = status.message.unwrap_or_default();
                    let _ = tx.send(format!("Login {other}: {detail}")).await;
                    return;
                }
            },
        }
    }
}

/// `/update`: run this binary's `update` subcommand as a subprocess
/// (its stdout/stderr would fight the alternate screen if inherited)
/// and stream its lines in as notices.
async fn run_update_task(tx: mpsc::Sender<String>, profile: String) {
    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::process::Command;
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            let _ = tx.send(format!("Cannot locate hermes binary: {e}")).await;
            return;
        }
    };
    let mut cmd = Command::new(exe);
    if profile != "default" && !profile.is_empty() {
        cmd.args(["-p", &profile]);
    }
    cmd.arg("update")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = tx.send(format!("Update failed to start: {e}")).await;
            return;
        }
    };
    let _ = tx.send("Running hermes update…".to_owned()).await;
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let tx2 = tx.clone();
        readers.push(tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx2.send(line).await.is_err() {
                    break;
                }
            }
        }));
    }
    if let Some(stderr) = child.stderr.take() {
        let tx2 = tx.clone();
        readers.push(tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx2.send(line).await.is_err() {
                    break;
                }
            }
        }));
    }
    let status = child.wait().await;
    for reader in readers {
        let _ = reader.await;
    }
    match status {
        Ok(s) if s.success() => {
            let _ = tx.send("Update finished.".to_owned()).await;
        }
        Ok(s) => {
            let _ = tx.send(format!("Update failed (exit {s}).")).await;
        }
        Err(e) => {
            let _ = tx.send(format!("Update failed: {e}")).await;
        }
    }
}

async fn run_loop<W: Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    ctx: &ChatContext,
) -> Result<(), RunError> {
    let mut app = App::new(ctx.profile_name.clone());
    app.model_name = ctx.model.clone();
    let tools_by_toolset = super::cli_tool_registry(&ctx.skills_roots)
        .map(|registry| super::cli_tool_groups(&registry.definitions()))
        .unwrap_or_default();
    app.set_banner_data(
        tools_by_toolset,
        scan_skills(&ctx.skills_roots),
        ctx.session_id.clone(),
        ctx.context_length,
    );
    // Boot skin: a saved `display.skin` repaints this TUI's
    // accents/prompt/pickers from the first frame.
    if let Ok(config) = read_profile_config_value(&ctx.profile_home)
        && let Some(saved) = config_get_str(&config, "display", "skin")
        && let Some(palette) = skin_palette_for(&ctx.profile_home, &saved)
    {
        app.skin_name = saved;
        app.skin = palette;
    }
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
    // Background notices (`/connect`, `/update`) stream in as
    // system lines; the kept sender keeps `recv` from ever
    // reporting a closed channel while the loop runs.
    let (notice_tx, mut notice_rx) = mpsc::channel::<String>(32);
    let _notice_keep = notice_tx.clone();
    // Live turn fragments (streamed text/tool rows).
    let (live_tx, mut live_rx) = mpsc::channel::<LiveEvent>(256);
    let _live_keep = live_tx.clone();
    let mut needs_clear = false;
    // Live turn's cancel token (`/stop`, Ctrl-C/Esc while busy).
    let mut current_cancel: Option<hermes_agent::CancellationToken> = None;
    // `/new`/`/resume`/`/model` rotate per-submit clones of the
    // base context; the base itself never changes.
    let mut session_override: Option<String> = None;
    let mut model_override: Option<String> = None;
    // Steer resubmit waiting for the cancelled turn's result, and
    // the queued/steered text the loop-top drain dispatches next.
    let mut pending_steer: Option<PendingSteer> = None;
    let mut pending_submit: Option<String> = None;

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
        // Loop-top drain: while idle with no overlay open, resolve
        // a captured steer first (priority over the queue), then
        // dispatch queued texts one turn per completed turn.
        // Turnless slashes keep draining; a started turn (or an
        // overlay opening) pauses the drain. Non-slash texts begin
        // their turn here because `handle_key` only begins turns
        // for idle Enter.
        loop {
            if app.is_busy()
                || app.overlay.is_some()
                || app.setup.is_some()
                || app.is_editing_queue()
            {
                break;
            }
            if let Some(steer) = pending_steer.take() {
                pending_submit = Some(resolve_steer(&mut app, ctx, &session_override, steer));
            }
            if pending_submit.is_none() {
                pending_submit = app.dequeue_queued();
            }
            let Some(text) = pending_submit.take() else {
                break;
            };
            let trimmed = text.trim();
            if trimmed.starts_with('/') {
                match dispatch_slash(
                    terminal,
                    &mut app,
                    ctx,
                    trimmed,
                    &mut session_override,
                    &mut model_override,
                    &turn_tx,
                    &live_tx,
                    &notice_tx,
                    &mut current_cancel,
                    &mut pending_steer,
                    &mut needs_clear,
                ) {
                    SlashDispatch::Quit => break 'outer,
                    SlashDispatch::TurnStarted => break,
                    SlashDispatch::Turnless => continue,
                }
            } else {
                app.begin_turn(&text);
                current_cancel = Some(spawn_turn(
                    &turn_tx,
                    &live_tx,
                    ctx,
                    &session_override,
                    &model_override,
                    &text,
                ));
                break;
            }
        }
        if needs_clear {
            let _ = terminal.clear();
            needs_clear = false;
            if let Err(e) = terminal.draw(|frame| render(&app, frame)) {
                outcome = Err(RunError::Failed(e.to_string()));
                break;
            }
        }
        tokio::select! {
            biased;
            maybe_key = key_rx.recv() => {
                match maybe_key {
                    None => break 'outer,
                    Some(InputEvent::Resize) => {}
                    Some(InputEvent::Mouse(mouse)) => {
                        if let Action::OverlaySelect(kind, value) = app.handle_mouse(mouse) {
                            apply_overlay_select(
                                &mut app,
                                ctx,
                                &mut session_override,
                                &mut model_override,
                                &notice_tx,
                                kind,
                                value,
                            );
                        }
                    }
                    Some(InputEvent::Key(key)) => {
                        match app.handle_key(key) {
                            Action::Quit => break 'outer,
                            Action::None => {}
                            Action::Interrupt => {
                                pending_steer = None;
                                if let Some(token) = current_cancel.take() {
                                    token.cancel();
                                }
                                app.push_system(&["[turn interrupted]".to_owned()]);
                            }
                            Action::OverlaySelect(kind, value) => {
                                apply_overlay_select(
                                    &mut app,
                                    ctx,
                                    &mut session_override,
                                    &mut model_override,
                                    &notice_tx,
                                    kind,
                                    value,
                                );
                            }
                            Action::SetupConfirm => {
                                if let Some(model) = apply_setup_wizard(&mut app) {
                                    model_override = Some(model.clone());
                                    app.model_name = model;
                                }
                            }
                            Action::Submit(text) => {
                                let trimmed = text.trim();
                                if trimmed.starts_with('/') {
                                    match dispatch_slash(
                                        terminal,
                                        &mut app,
                                        ctx,
                                        trimmed,
                                        &mut session_override,
                                        &mut model_override,
                                        &turn_tx,
                                        &live_tx,
                                        &notice_tx,
                                        &mut current_cancel,
                                        &mut pending_steer,
                                        &mut needs_clear,
                                    ) {
                                        SlashDispatch::Quit => break 'outer,
                                        SlashDispatch::TurnStarted
                                        | SlashDispatch::Turnless => {}
                                    }
                                } else {
                                    current_cancel = Some(spawn_turn(
                                        &turn_tx,
                                        &live_tx,
                                        ctx,
                                        &session_override,
                                        &model_override,
                                        &text,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            maybe_turn = turn_rx.recv() => {
                current_cancel = None;
                match maybe_turn {
                    Some(Ok((reply, used))) => {
                        if pending_steer.is_some() {
                            // Steered turn: suppress the cancelled
                            // reply; the loop-top drain undoes and
                            // resubmits the combined prompt.
                            app.finish_turn();
                        } else {
                            app.append_reply(&reply);
                            if used.is_some() {
                                app.ctx_used = used;
                            }
                        }
                    }
                    Some(Err(error)) => {
                        if pending_steer.is_some() {
                            app.finish_turn();
                        } else {
                            app.append_error(&error);
                        }
                    }
                    // The sender half is held for the whole loop, so
                    // a closed channel means the loop cannot go on.
                    None => break 'outer,
                }
            }
            maybe_live = live_rx.recv() => {
                if let Some(event) = maybe_live {
                    app.on_live(event);
                }
            }
            maybe_notice = notice_rx.recv() => {
                if let Some(line) = maybe_notice {
                    app.push_system(&[line]);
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
        if needs_clear {
            let _ = terminal.clear();
            needs_clear = false;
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
        // Enter while busy no longer submits a turn: the draft is
        // queued FIFO (input cleared, no transcript row yet) for
        // the runner to drain after the running turn finishes.
        let mut app = App::new("default");
        type_str(&mut app, "first");
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit("first".to_owned())
        );
        type_str(&mut app, "second");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input(), "");
        assert_eq!(app.queue_len(), 1);
        assert_eq!(app.dequeue_queued(), Some("second".to_owned()));
        assert_eq!(app.transcript(), ["You: first"]);
    }

    #[test]
    fn busy_enter_queues_fifo_and_passthrough_commands_submit() {
        let mut app = App::new("default");
        type_str(&mut app, "first");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        // Ordinary drafts queue in order without touching the
        // transcript or the prompt counter.
        type_str(&mut app, "queued-one");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        type_str(&mut app, "queued-two");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input(), "");
        assert_eq!(app.transcript(), ["You: first"]);
        assert_eq!(app.prompt_count, 1);
        assert_eq!(
            app.queue_lines(),
            ["Queued (2):", "1. queued-one", "2. queued-two"]
        );
        // Turnless commands that must act mid-turn submit instead
        // of queueing (and are not added to the queue).
        for command in ["/steer hold on", "/queue", "/busy", "/details"] {
            type_str(&mut app, command);
            assert_eq!(
                app.handle_key(key(KeyCode::Enter)),
                Action::Submit(command.to_owned()),
                "{command} must pass through while busy"
            );
            assert_eq!(app.queue_len(), 2, "{command} must not queue");
        }
        // FIFO drain, then clear reports the removed count.
        assert_eq!(app.dequeue_queued(), Some("queued-one".to_owned()));
        assert_eq!(app.clear_queue(), 1);
        assert_eq!(app.queue_len(), 0);
        assert_eq!(app.dequeue_queued(), None);
        assert_eq!(app.queue_lines(), ["Queue is empty."]);
    }

    #[test]
    fn busy_enter_whitespace_queues_nothing() {
        let mut app = App::new("default");
        type_str(&mut app, "first");
        app.handle_key(key(KeyCode::Enter));
        type_str(&mut app, "   ");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.queue_len(), 0);
        assert_eq!(app.input(), "   ");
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
    fn ctrl_c_quits_idle_and_interrupts_busy() {
        let mut app = App::new("default");
        assert_eq!(app.handle_key(ctrl('c')), Action::Quit);
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        assert_eq!(app.handle_key(ctrl('c')), Action::Interrupt);
    }

    #[test]
    fn esc_quits_idle_and_interrupts_busy() {
        let mut app = App::new("default");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Quit);
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Interrupt);
        app.append_reply("done");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Quit);
    }

    #[test]
    fn stop_submits_mid_turn_other_drafts_wait() {
        let mut app = App::new("default");
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        // Other drafts queue (input cleared) instead of submitting
        // or waiting in the composer.
        type_str(&mut app, "later");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input(), "");
        assert_eq!(app.queue_len(), 1);
        // `/stop` still submits mid-turn and is never queued.
        type_str(&mut app, "/stop");
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit("/stop".to_owned())
        );
        assert_eq!(app.queue_len(), 1);
    }

    #[test]
    fn overlay_filter_navigate_select_and_cancel() {
        let mut app = App::new("default");
        app.overlay = Some(Overlay {
            kind: OverlayKind::Model,
            title: "Select model".to_owned(),
            items: vec![
                ("gpt-4o-mini".into(), "gpt-4o-mini (128K)".into()),
                ("gpt-4o".into(), "gpt-4o (128K)".into()),
                ("o4-mini".into(), "o4-mini (200K)".into()),
            ],
            selected: 0,
            filter: String::new(),
        });
        // Typing filters; arrows move within the filtered list.
        for c in "gpt-4".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        app.handle_key(key(KeyCode::Down));
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(
            action,
            Action::OverlaySelect(OverlayKind::Model, "gpt-4o".to_owned())
        );
        assert!(app.overlay.is_none());
        // Esc closes without selecting (and never quits).
        app.overlay = Some(Overlay {
            kind: OverlayKind::Model,
            title: "Select model".to_owned(),
            items: vec![("x".into(), "x".into())],
            selected: 0,
            filter: String::new(),
        });
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
        assert!(app.overlay.is_none());
    }

    #[test]
    fn reasoning_rows_render_only_when_verbose() {
        let mut app = App::new("default");
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        app.on_live(LiveEvent::Reasoning("pondering deeply".into()));
        let text = buffer_text(&render_terminal(&app, 80, 24));
        assert!(!text.contains("pondering deeply"), "hidden by default");
        app.verbose = true;
        let text = buffer_text(&render_terminal(&app, 80, 24));
        assert!(text.contains("pondering deeply"), "shown when verbose");
        assert!(text.contains('✦'), "{text}");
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

    fn msg(role: &str, content: Option<&str>) -> hermes_contracts::MessageRecord {
        hermes_contracts::MessageRecord {
            role: role.to_owned(),
            content: content.map(str::to_owned),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        }
    }

    #[test]
    fn history_format_numbers_clips_and_marks_tool_only_rows() {
        let mut tool_only = msg("assistant", None);
        tool_only.tool_calls = Some(serde_json::json!([{"id": "c1"}]));
        let messages = vec![
            msg("system", Some("secret prompt")),
            msg("user", Some("hello there")),
            msg("assistant", Some("hi back")),
            tool_only,
            msg("tool", Some("result")),
        ];
        let lines = format_history(&messages, 400);
        assert_eq!(
            lines,
            [
                "[1 you]",
                "hello there",
                "[2 hermes]",
                "hi back",
                "[3 hermes]",
                "(1 tool call)"
            ]
        );
        let long = vec![msg("user", Some(&"x".repeat(100)))];
        let clipped = format_history(&long, 10);
        assert_eq!(clipped[1].chars().count(), 11);
        assert!(clipped[1].ends_with('…'));
    }

    #[test]
    fn save_args_render_and_redact_match_shapes() {
        assert_eq!(parse_save_args(""), ("md".to_owned(), None, false));
        assert_eq!(
            parse_save_args("json out.json redact"),
            ("json".to_owned(), Some("out.json".to_owned()), true)
        );
        assert_eq!(parse_save_args("html"), ("html".to_owned(), None, false));
        let messages = vec![
            msg("system", Some("hidden")),
            msg("user", Some("key is sk-abc123XYZ9 ok")),
            msg("assistant", Some("done <b>")),
        ];
        let md = render_save("md", "sess-1", &messages);
        assert!(md.contains("# Hermes session sess-1"), "{md}");
        assert!(md.contains("## you"), "{md}");
        assert!(!md.contains("hidden"), "{md}");
        let redacted = redact_text(&md);
        assert!(!redacted.contains("sk-abc123XYZ9"), "{redacted}");
        assert!(redacted.contains("***"), "{redacted}");
        let html = render_save("html", "sess-1", &messages);
        assert!(html.contains("&lt;b&gt;"), "{html}");
        let json: serde_json::Value =
            serde_json::from_str(&render_save("json", "sess-1", &messages)).expect("json");
        assert_eq!(json["session_id"], "sess-1");
        assert_eq!(json["messages"].as_array().expect("rows").len(), 2);
    }

    #[test]
    fn provider_lines_and_log_tail_format() {
        let providers = vec![
            hermes_daemon::dashboard_api_oauth::ProviderInfo {
                id: "nous".to_owned(),
                name: "Nous Portal".to_owned(),
                flow: "device_code".to_owned(),
                cli_command: "hermes auth add nous".to_owned(),
                logged_in: true,
                detail: "…abcdef".to_owned(),
            },
            hermes_daemon::dashboard_api_oauth::ProviderInfo {
                id: "anthropic".to_owned(),
                name: "Anthropic Account".to_owned(),
                flow: "external".to_owned(),
                cli_command: "hermes auth add anthropic".to_owned(),
                logged_in: false,
                detail: String::new(),
            },
        ];
        let lines = provider_lines(&providers);
        assert!(
            lines[1].contains("nous — Nous Portal [device_code] — logged in · …abcdef"),
            "{lines:?}"
        );
        assert!(lines[2].contains("not logged in"), "{lines:?}");
        assert_eq!(tail_lines_text("a\nb\nc\nd", 2), ["c", "d"]);
        assert_eq!(tail_lines_text("a", 5), ["a"]);
    }

    #[test]
    fn live_rows_merge_fragments_and_clear_on_finish() {
        let mut app = App::new("default");
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        app.on_live(LiveEvent::Text("Hel".into()));
        app.on_live(LiveEvent::Text("lo".into()));
        app.on_live(LiveEvent::ToolStart("read_file".into()));
        app.on_live(LiveEvent::ToolArgs("read_file".into(), "{\"path\":".into()));
        app.on_live(LiveEvent::ToolArgs(
            "read_file".into(),
            "\"/tmp/x\"}".into(),
        ));
        app.on_live(LiveEvent::ToolResult {
            name: "read_file".into(),
            is_error: false,
            preview: "contents".into(),
        });
        app.on_live(LiveEvent::Text(" world".into()));
        assert_eq!(app.live_rows.len(), 3);
        // Busy render shows merged text and the completed tool row.
        let text = buffer_text(&render_terminal(&app, 80, 24));
        assert!(text.contains("Hello"), "live text shown: {text}");
        assert!(text.contains("✓ read_file"), "tool result row: {text}");
        assert!(text.contains("contents"), "{text}");
        app.append_reply("Hello world");
        assert!(app.live_rows.is_empty(), "final reply replaces live rows");
        let text = buffer_text(&render_terminal(&app, 80, 24));
        assert!(text.contains("┊ Hello world"), "{text}");
    }

    #[test]
    fn trim_last_exchange_cuts_ui_back_to_the_prompt() {
        let mut app = App::new("default");
        type_str(&mut app, "first");
        app.handle_key(key(KeyCode::Enter));
        app.append_reply("one");
        type_str(&mut app, "second");
        app.handle_key(key(KeyCode::Enter));
        app.append_error("boom");
        app.trim_last_exchange("second");
        assert_eq!(app.last_user_text, "second");
        assert!(!app.transcript.iter().any(|l| l.contains("boom")));
        assert!(app.transcript.iter().any(|l| l == "You: first"));
        assert!(!app.transcript.iter().any(|l| l == "You: second"));
    }

    #[test]
    fn submit_records_last_user_text_for_retry() {
        let mut app = App::new("default");
        type_str(&mut app, "again please");
        assert!(matches!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit(_)
        ));
        assert_eq!(app.last_user_text, "again please");
    }

    #[test]
    fn trim_exchanges_back_truncates_at_nth_from_last_you_row() {
        let mut app = App::new("default");
        for (prompt, reply) in [("one", "r1"), ("two", "r2"), ("three", "r3")] {
            type_str(&mut app, prompt);
            app.handle_key(key(KeyCode::Enter));
            app.append_reply(reply);
        }
        assert_eq!(app.trim_exchanges_back(1), 1);
        assert!(app.transcript().iter().any(|l| l == "You: two"));
        assert!(!app.transcript().iter().any(|l| l == "You: three"));
        assert_eq!(app.trim_exchanges_back(2), 2);
        assert!(app.transcript().is_empty());
        assert_eq!(app.trim_exchanges_back(1), 0);
        assert_eq!(app.trim_exchanges_back(0), 0);
    }

    #[test]
    fn trim_exchanges_back_handles_stamped_rows() {
        let mut app = App::new("default");
        app.show_timestamps = true;
        type_str(&mut app, "alpha");
        app.handle_key(key(KeyCode::Enter));
        app.append_reply("r-alpha");
        type_str(&mut app, "beta");
        app.handle_key(key(KeyCode::Enter));
        app.append_reply("r-beta");
        assert_eq!(app.trim_exchanges_back(1), 1);
        assert!(
            app.transcript()
                .iter()
                .any(|l| l.starts_with("You: [") && l.ends_with("] alpha")),
            "{:?}",
            app.transcript()
        );
        assert!(
            !app.transcript()
                .iter()
                .any(|l| l.starts_with("You:") && l.ends_with("] beta")),
            "{:?}",
            app.transcript()
        );
    }

    #[test]
    fn last_assistant_block_extracts_first_line_and_continuations() {
        let transcript: Vec<String> = [
            "Plain: welcome",
            "You: first question",
            "Assistant: hello there",
            "second line raw",
            "third line",
            "You: next question",
            "Assistant: latest reply",
            "continuation here",
            "System: a notice",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        assert_eq!(
            last_assistant_block(&transcript).as_deref(),
            Some("latest reply\ncontinuation here")
        );
        // Stamped first lines keep their stamp after the prefix strip.
        let stamped = vec![
            "Assistant: [09:41] stamped reply".to_owned(),
            "tail".to_owned(),
        ];
        assert_eq!(
            last_assistant_block(&stamped).as_deref(),
            Some("[09:41] stamped reply\ntail")
        );
        // No assistant block, and an empty one, both read as nothing.
        assert_eq!(last_assistant_block(&[]), None);
        assert_eq!(last_assistant_block(&["You: only".to_owned()]), None);
        assert_eq!(last_assistant_block(&["Assistant:".to_owned()]), None);
        // Error rows also terminate the block.
        let errored = vec![
            "Assistant: partial".to_owned(),
            "Error: boom".to_owned(),
            "ignored".to_owned(),
        ];
        assert_eq!(last_assistant_block(&errored).as_deref(), Some("partial"));
    }

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
        assert_eq!(base64_encode("hé".as_bytes()), "aMOp");
        assert_eq!(base64_encode(b"\xff\xfe"), "//4=");
    }

    #[test]
    fn details_toggle_hides_pending_tool_args_tail() {
        let mut app = App::new("default");
        type_str(&mut app, "hi");
        app.handle_key(key(KeyCode::Enter));
        app.on_live(LiveEvent::ToolStart("read_file".to_owned()));
        app.on_live(LiveEvent::ToolArgs(
            "read_file".to_owned(),
            "{\"path\":\"x\"}".to_owned(),
        ));
        // Default preserves the pre-toggle rendering: args shown.
        let shown = buffer_text(&render_terminal(&app, 80, 24));
        assert!(shown.contains("{\"path\":\"x\"}"), "{shown}");
        app.show_tool_args = false;
        let hidden = buffer_text(&render_terminal(&app, 80, 24));
        assert!(!hidden.contains("{\"path\":\"x\"}"), "{hidden}");
        assert!(hidden.contains("read_file"), "{hidden}");
    }

    #[test]
    fn statusbar_toggle_hides_bar_and_grows_transcript() {
        let mut app = app_with_banner();
        let shown = buffer_text(&render_terminal(&app, 80, 24));
        assert!(shown.contains('☤'), "{shown}");
        app.show_statusbar = false;
        let hidden = buffer_text(&render_terminal(&app, 80, 24));
        assert!(!hidden.contains('☤'), "{hidden}");
        // Composer moves to the last row when the bottom rule and
        // status bar are omitted.
        let last_row = row_text(&render_terminal(&app, 80, 24), 23);
        assert!(last_row.contains('❯'), "{last_row}");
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

    // -- Wave: aliases/retired, queue editing, setup wizard,
    // mouse, theme/skin, and the misc honest commands --

    fn joined(app: &App) -> String {
        app.transcript().join("\n")
    }

    fn test_ctx(home: &std::path::Path) -> ChatContext {
        let store =
            crate::StoreHolder::open_own_db(&home.join("state.db")).expect("open own temp db");
        ChatContext {
            profile_name: "default".to_owned(),
            profile_home: home.to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            session_id: "test-session".to_owned(),
            store: Arc::new(store),
            context_length: None,
            skills_roots: Vec::new(),
        }
    }

    fn run_cmd(app: &mut App, ctx: &ChatContext, text: &str) -> SlashOutcome {
        let mut session_override = None;
        let mut model_override = None;
        handle_tui_command(app, ctx, text, &mut session_override, &mut model_override)
    }

    fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn help_trailer_is_truthful_and_lists_real_aliases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/help");
        let text = joined(&app);
        assert!(
            text.contains(
                "Unknown /commands are rejected here (try /help); anything else is sent to the model."
            ),
            "{text}"
        );
        assert!(
            !text.contains("Anything else is sent to the model."),
            "{text}"
        );
        assert!(text.contains("/providers, /connectors"), "{text}");
        assert!(text.contains("/setup — interactive setup wizard"), "{text}");
        assert!(text.contains("/mouse [on|off|status]"), "{text}");
    }

    #[test]
    fn aliases_map_to_live_arms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/v");
        assert!(
            joined(&app).contains("hermes-agent tui"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/sb");
        assert!(!app.show_statusbar);
        assert!(joined(&app).contains("Status bar off."), "{}", joined(&app));
        run_cmd(&mut app, &ctx, "/reset");
        assert!(joined(&app).contains("New session:"), "{}", joined(&app));
        run_cmd(&mut app, &ctx, "/q");
        assert!(joined(&app).contains("Queue is empty."), "{}", joined(&app));
    }

    #[test]
    fn retired_names_print_rename_notices_and_details_stays_live() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/subscription");
        assert!(
            joined(&app).contains("`/subscription` is now `/billing upgrade`."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/sessions");
        assert!(
            joined(&app).contains("`/sessions` is now `/resume`."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/detail");
        assert!(
            joined(&app).contains("`/detail` is now `/verbose details`."),
            "{}",
            joined(&app)
        );
        // Bare /details remains the live toggle arm in this TUI.
        let before = app.show_tool_args;
        run_cmd(&mut app, &ctx, "/details");
        assert_eq!(app.show_tool_args, !before);
    }

    #[test]
    fn queue_slash_verbs_manage_edit_remove_move_and_enqueue() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/queue add first prompt");
        assert_eq!(app.queue_lines(), ["Queued (1):", "1. first prompt"]);
        assert!(
            joined(&app).contains("Queued as #1: first prompt"),
            "{}",
            joined(&app)
        );
        // A non-verb argument queues whole, upstream-style.
        run_cmd(&mut app, &ctx, "/queue second prompt");
        assert_eq!(app.queue_len(), 2);
        run_cmd(&mut app, &ctx, "/queue edit 1 first edited");
        assert_eq!(
            app.queue_lines(),
            ["Queued (2):", "1. first edited", "2. second prompt"]
        );
        run_cmd(&mut app, &ctx, "/queue edit 9 nope");
        assert!(
            joined(&app).contains("No queued prompt 9."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/queue move 2 1");
        assert_eq!(
            app.queue_lines(),
            ["Queued (2):", "1. second prompt", "2. first edited"]
        );
        run_cmd(&mut app, &ctx, "/queue rm 1");
        assert!(
            joined(&app).contains("Removed queued prompt 1."),
            "{}",
            joined(&app)
        );
        assert_eq!(app.queue_len(), 1);
        run_cmd(&mut app, &ctx, "/queue rm");
        assert!(joined(&app).contains(QUEUE_USAGE), "{}", joined(&app));
        run_cmd(&mut app, &ctx, "/queue rm 9");
        assert!(
            joined(&app).contains("No queued prompt 9."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/queue clear");
        assert!(
            joined(&app).contains("Cleared 1 queued prompt(s)."),
            "{}",
            joined(&app)
        );
        assert_eq!(app.queue_len(), 0);
    }

    #[test]
    fn queue_edit_cycle_cancel_delete_and_busy_resubmit_promotes_front() {
        let mut app = App::new("default");
        type_str(&mut app, "first");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        app.queue_enqueue("alpha");
        app.queue_enqueue("beta");
        // Up from an empty composer loads the first queued draft.
        app.handle_key(key(KeyCode::Up));
        assert_eq!(app.input(), "alpha");
        assert_eq!(app.queue_edit_index(), Some(0));
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.input(), "beta");
        assert_eq!(app.queue_edit_index(), Some(1));
        // Down wraps; Esc cancels editing without touching the queue.
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.queue_edit_index(), Some(0));
        app.handle_key(key(KeyCode::Esc));
        assert_eq!(app.input(), "");
        assert_eq!(app.queue_edit_index(), None);
        assert_eq!(app.queue_len(), 2);
        // Ctrl-X deletes the draft under edit.
        app.handle_key(key(KeyCode::Up));
        assert_eq!(app.handle_key(ctrl('x')), Action::None);
        assert_eq!(app.queue_lines(), ["Queued (1):", "1. beta"]);
        assert_eq!(app.input(), "");
        // Resubmitting an edited draft while busy promotes it.
        app.queue_enqueue("gamma");
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.input(), "gamma");
        type_str(&mut app, "!");
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.queue_lines(), ["Queued (2):", "1. gamma!", "2. beta"]);
        assert_eq!(app.queue_edit_index(), None);
    }

    #[test]
    fn queue_edit_resubmit_idle_starts_a_turn() {
        let mut app = App::new("default");
        app.queue_enqueue("solo draft");
        app.handle_key(key(KeyCode::Up));
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Action::Submit("solo draft".to_owned())
        );
        assert!(app.is_busy());
        assert_eq!(app.queue_len(), 0);
    }

    #[test]
    fn busy_passthrough_includes_queue_and_notice_aliases() {
        let mut app = App::new("default");
        type_str(&mut app, "turn");
        app.handle_key(key(KeyCode::Enter));
        assert!(app.is_busy());
        for draft in ["/q", "/yolo", "/s hold on"] {
            type_str(&mut app, draft);
            assert_eq!(
                app.handle_key(key(KeyCode::Enter)),
                Action::Submit(draft.to_owned()),
                "{draft} must pass through while busy"
            );
            assert_eq!(app.queue_len(), 0, "{draft} must not queue");
        }
    }

    #[test]
    fn queue_editing_status_segment_renders() {
        let mut app = App::new("default");
        type_str(&mut app, "turn");
        app.handle_key(key(KeyCode::Enter));
        app.queue_enqueue("alpha");
        app.queue_enqueue("beta");
        app.handle_key(key(KeyCode::Up));
        let text = buffer_text(&render_terminal(&app, 170, 24));
        assert!(text.contains("editing queued 1/2"), "{text}");
        assert!(text.contains("Ctrl+X delete"), "{text}");
    }

    #[test]
    fn setup_status_keeps_the_checklist_verbatim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/setup status");
        assert!(
            joined(&app).contains("Setup checklist:"),
            "{}",
            joined(&app)
        );
        assert!(app.setup.is_none());
    }

    #[test]
    fn setup_open_prefills_and_cancel_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let config_path = home.join("config.yaml");
        std::fs::write(&config_path, "model: gpt-4o\n").expect("seed config");
        let before = std::fs::read(&config_path).expect("read config");
        let ctx = test_ctx(home);
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/setup");
        let wizard = app.setup.as_ref().expect("wizard opens");
        assert_eq!(wizard.step, SetupStep::Model);
        assert_eq!(wizard.draft.model, "gpt-4o");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
        assert!(app.setup.is_none());
        assert!(
            joined(&app).contains("Setup cancelled. No changes were saved."),
            "{}",
            joined(&app)
        );
        assert_eq!(std::fs::read(&config_path).expect("read config"), before);
        let leftovers: Vec<String> = std::fs::read_dir(home)
            .expect("read home")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".bak-setup-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "cancel must not back up: {leftovers:?}"
        );
    }

    #[test]
    fn setup_malformed_config_refuses_to_open() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join("config.yaml"), "a: 1\na: 2\n").expect("seed bad config");
        let ctx = test_ctx(home);
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/setup");
        assert!(app.setup.is_none());
        let text = joined(&app);
        assert!(text.contains("Cannot open setup:"), "{text}");
        assert!(text.contains("does not parse"), "{text}");
        assert!(text.contains("Nothing was changed."), "{text}");
    }

    #[test]
    fn setup_busy_and_unknown_section_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        type_str(&mut app, "turn");
        app.handle_key(key(KeyCode::Enter));
        run_cmd(&mut app, &ctx, "/setup");
        assert!(app.setup.is_none());
        assert!(
            joined(&app).contains("Wait for the turn to finish first."),
            "{}",
            joined(&app)
        );
        app.append_reply("done");
        run_cmd(&mut app, &ctx, "/setup bogus");
        assert!(app.setup.is_none());
        assert!(
            joined(&app).contains(
                "Unknown setup section: bogus. Valid: model, terminal, gateway, tools, agent, status."
            ),
            "{}",
            joined(&app)
        );
    }

    #[test]
    fn setup_validation_rejections_stay_on_step() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/setup");
        {
            let wizard = app.setup.as_mut().expect("wizard");
            wizard.step = SetupStep::CustomModel;
            wizard.text = String::new();
        }
        assert_eq!(app.handle_key(key(KeyCode::Enter)), Action::None);
        {
            let wizard = app.setup.as_ref().expect("wizard");
            assert_eq!(wizard.step, SetupStep::CustomModel);
            assert!(
                wizard
                    .error
                    .as_deref()
                    .is_some_and(|e| e.contains("cannot be empty")),
                "{:?}",
                wizard.error
            );
        }
        app.setup.as_mut().expect("wizard").text = "has space".to_owned();
        app.handle_key(key(KeyCode::Enter));
        let wizard = app.setup.as_ref().expect("wizard");
        assert_eq!(wizard.step, SetupStep::CustomModel);
        assert!(
            wizard
                .error
                .as_deref()
                .is_some_and(|e| e.contains("cannot contain spaces")),
            "{:?}",
            wizard.error
        );
    }

    #[test]
    fn setup_confirm_writes_config_env_and_backups_without_leaking_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "model: gpt-4o-mini\ncustom_key: keep\n",
        )
        .expect("seed config");
        std::fs::write(home.join(".env"), "# comment\nFOO=bar\n").expect("seed env");
        let ctx = test_ctx(home);
        let mut app = App::new("default");
        let mut wizard = build_setup_wizard(home, "gpt-4o-mini", None).expect("wizard");
        wizard.draft.model = "gpt-4o".to_owned();
        wizard.draft.api_key = Some("sk-test-secret-123".to_owned());
        wizard.draft.terminal = "docker".to_owned();
        wizard.draft.max_turns = "42".to_owned();
        wizard.draft.compression = "0.75".to_owned();
        wizard.draft.tool_progress = "all".to_owned();
        app.setup = Some(wizard);
        let picked = apply_setup_wizard(&mut app);
        assert_eq!(picked.as_deref(), Some("gpt-4o"));
        assert!(app.setup.is_none());
        let config = read_profile_config_value(home).expect("config parses after write");
        // The pre-existing string `model:` shape is preserved.
        assert_eq!(config["model"], serde_json::json!("gpt-4o"));
        assert_eq!(config["terminal"]["backend"], serde_json::json!("docker"));
        assert_eq!(config["agent"]["max_turns"], serde_json::json!(42));
        assert_eq!(config["compression"]["threshold"], serde_json::json!(0.75));
        assert_eq!(config["compression"]["enabled"], serde_json::json!(true));
        assert_eq!(config["display"]["tool_progress"], serde_json::json!("all"));
        assert_eq!(config["custom_key"], serde_json::json!("keep"));
        let env_text = std::fs::read_to_string(home.join(".env")).expect("read env");
        assert!(env_text.contains("# comment"), "{env_text}");
        assert!(env_text.contains("FOO=bar"), "{env_text}");
        assert!(
            env_text.contains("OPENAI_API_KEY=sk-test-secret-123"),
            "{env_text}"
        );
        assert!(env_text.contains("TERMINAL_ENV=docker"), "{env_text}");
        let backups: Vec<String> = std::fs::read_dir(home)
            .expect("read home")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".bak-setup-"))
            .collect();
        assert_eq!(backups.len(), 2, "both files backed up: {backups:?}");
        let transcript = joined(&app);
        assert!(transcript.contains("Setup saved."), "{transcript}");
        assert!(!transcript.contains("sk-test-secret-123"), "{transcript}");
        let _ = ctx;
    }

    #[test]
    fn setup_confirm_failure_leaves_existing_files_untouched() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), "FOO=bar\n").expect("seed env");
        let env_before = std::fs::read(home.join(".env")).expect("read env");
        let mut app = App::new("default");
        let mut wizard = build_setup_wizard(home, "gpt-4o-mini", None).expect("wizard");
        wizard.draft.api_key = Some("sk-should-not-land".to_owned());
        app.setup = Some(wizard);
        // Corrupt the config after the wizard opened: the confirm
        // re-read must abort before any write.
        std::fs::write(home.join("config.yaml"), "a: 1\na: 2\n").expect("corrupt config");
        assert_eq!(apply_setup_wizard(&mut app), None);
        assert_eq!(
            std::fs::read(home.join(".env")).expect("read env"),
            env_before
        );
        let text = joined(&app);
        assert!(text.contains("Setup failed:"), "{text}");
        assert!(text.contains("Nothing was written"), "{text}");
        assert!(!text.contains("sk-should-not-land"), "{text}");
    }

    #[test]
    fn setup_key_step_masks_the_secret_in_render() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut app = App::new("default");
        app.setup = Some(SetupWizard {
            step: SetupStep::ApiKey,
            draft: SetupDraft {
                model: "gpt-4o".to_owned(),
                custom_model: false,
                base_url: String::new(),
                api_key: None,
                terminal: "local".to_owned(),
                max_turns: String::new(),
                compression: String::new(),
                tool_progress: String::new(),
            },
            home: dir.path().to_path_buf(),
            text: "sk-secret999".to_owned(),
            model_selected: 0,
            terminal_selected: 0,
            error: None,
        });
        let text = buffer_text(&render_terminal(&app, 80, 24));
        assert!(text.contains("••••••••••••"), "{text}");
        assert!(!text.contains("sk-secret999"), "{text}");
    }

    #[test]
    fn mouse_wheel_scrolls_transcript_and_moves_picker() {
        let mut app = app_with_lines(25);
        app.handle_mouse(mouse(MouseEventKind::ScrollUp, 5, 5));
        assert_eq!(app.scroll_offset(), WHEEL_LINES);
        app.handle_mouse(mouse(MouseEventKind::ScrollDown, 5, 5));
        assert_eq!(app.scroll_offset(), 0);
        app.overlay = Some(Overlay {
            kind: OverlayKind::Model,
            title: "Select model".to_owned(),
            items: vec![
                ("a".into(), "a".into()),
                ("b".into(), "b".into()),
                ("c".into(), "c".into()),
            ],
            selected: 0,
            filter: String::new(),
        });
        app.handle_mouse(mouse(MouseEventKind::ScrollDown, 40, 12));
        assert_eq!(app.overlay.as_ref().expect("overlay").selected, 1);
        app.handle_mouse(mouse(MouseEventKind::ScrollUp, 40, 12));
        assert_eq!(app.overlay.as_ref().expect("overlay").selected, 0);
        // Wheel over the picker must not scroll the transcript.
        assert_eq!(app.scroll_offset(), 0);
    }

    #[test]
    fn mouse_click_selects_then_second_click_confirms() {
        let mut app = App::new("default");
        app.overlay = Some(Overlay {
            kind: OverlayKind::Model,
            title: "Select model".to_owned(),
            items: vec![
                ("gpt-4o-mini".into(), "gpt-4o-mini".into()),
                ("gpt-4o".into(), "gpt-4o".into()),
                ("o4-mini".into(), "o4-mini".into()),
            ],
            selected: 0,
            filter: String::new(),
        });
        // Clicking outside the picker is ignored.
        assert_eq!(
            app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 0)),
            Action::None
        );
        assert_eq!(app.overlay.as_ref().expect("overlay").selected, 0);
        let _ = render_terminal(&app, 80, 24);
        let hits = app.overlay_hits.borrow().clone();
        assert_eq!(hits.len(), 3, "every drawn row is hit-testable: {hits:?}");
        let (row_y, x0, _, _) = hits[1];
        // First click on row 2 selects it without confirming.
        assert_eq!(
            app.handle_mouse(mouse(
                MouseEventKind::Down(MouseButton::Left),
                x0 + 1,
                row_y
            )),
            Action::None
        );
        assert_eq!(app.overlay.as_ref().expect("overlay").selected, 1);
        // Second click on the selected row confirms.
        assert_eq!(
            app.handle_mouse(mouse(
                MouseEventKind::Down(MouseButton::Left),
                x0 + 1,
                row_y
            )),
            Action::OverlaySelect(OverlayKind::Model, "gpt-4o".to_owned())
        );
        assert!(app.overlay.is_none());
    }

    #[test]
    fn mouse_env_precedence_matches_upstream_order() {
        let none = |_: &str| None;
        assert!(mouse_enabled_from(&none));
        let disabled = |name: &str| (name == MOUSE_DISABLE_ENV).then(|| "1".to_owned());
        assert!(!mouse_enabled_from(&disabled));
        let tracking_off = |name: &str| (name == MOUSE_TRACKING_ENV).then(|| "off".to_owned());
        assert!(!mouse_enabled_from(&tracking_off));
        // Explicit tracking mode wins over the disable flag.
        let tracking_wins = |name: &str| match name {
            MOUSE_TRACKING_ENV => Some("all".to_owned()),
            MOUSE_DISABLE_ENV => Some("1".to_owned()),
            _ => None,
        };
        assert!(mouse_enabled_from(&tracking_wins));
        let termux = |name: &str| (name == TERMUX_VERSION_ENV).then(|| "1".to_owned());
        assert!(!mouse_enabled_from(&termux));
    }

    #[test]
    fn mouse_slash_toggles_via_outcome_and_status_reads_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        app.mouse_enabled = true;
        run_cmd(&mut app, &ctx, "/mouse status");
        assert!(
            joined(&app).contains("Mouse tracking on"),
            "{}",
            joined(&app)
        );
        assert!(matches!(
            run_cmd(&mut app, &ctx, "/mouse off"),
            SlashOutcome::MouseToggle(false)
        ));
        assert!(matches!(
            run_cmd(&mut app, &ctx, "/mouse on"),
            SlashOutcome::MouseToggle(true)
        ));
        run_cmd(&mut app, &ctx, "/mouse bogus");
        assert!(
            joined(&app).contains("Usage: /mouse [on|off|status]"),
            "{}",
            joined(&app)
        );
    }

    #[test]
    fn theme_and_skin_persist_and_skin_repaints() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let ctx = test_ctx(home);
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/theme bogus-x");
        assert!(
            joined(&app).contains("Unknown theme bogus-x."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/theme midnight");
        assert!(
            joined(&app).contains("Dashboard theme set to midnight."),
            "{}",
            joined(&app)
        );
        let config = read_profile_config_value(home).expect("config parses");
        assert_eq!(config["dashboard"]["theme"], serde_json::json!("midnight"));
        run_cmd(&mut app, &ctx, "/skin ares");
        assert_eq!(app.skin_name, "ares");
        assert_eq!(app.skin.accent, Color::Rgb(0xDD, 0x4A, 0x3A));
        let config = read_profile_config_value(home).expect("config parses");
        assert_eq!(config["display"]["skin"], serde_json::json!("ares"));
        run_cmd(&mut app, &ctx, "/skin bogus-x");
        assert!(
            joined(&app).contains("Unknown skin bogus-x."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/skin");
        assert!(joined(&app).contains("ares <- active"), "{}", joined(&app));
    }

    #[test]
    fn journey_plugins_platforms_billing_and_honest_notices() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::create_dir_all(home.join("plugins").join("demo")).expect("plugin dir");
        std::fs::write(
            home.join("plugins").join("demo").join("plugin.yaml"),
            "name: demo\n",
        )
        .expect("plugin yaml");
        std::fs::create_dir_all(home.join("memories")).expect("memories dir");
        std::fs::write(
            home.join("memories").join("MEMORY.md"),
            "fact one\n§\nsecond fact",
        )
        .expect("memory file");
        let ctx = test_ctx(home);
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/journey");
        let text = joined(&app);
        assert!(text.contains("Memory entries (2):"), "{text}");
        assert!(text.contains("- fact one"), "{text}");
        run_cmd(&mut app, &ctx, "/journey delete 1");
        assert!(
            joined(&app).contains(
                "/journey delete and edit are not available in this build (read-only list only). Nothing was deleted or changed."
            ),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/plugins");
        assert!(
            joined(&app).contains("- demo (plugin.yaml)"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/plugins update");
        assert!(
            joined(&app).contains(
                "/plugins update is not available in this build: plugin install and update are not wired yet. Nothing was updated."
            ),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/platforms");
        assert!(
            joined(&app).contains("Gateway: not running"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/platforms pause telegram");
        assert!(
            joined(&app).contains(
                "/platforms pause acts on a running gateway's adapter: send it from a messaging chat."
            ),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/billing topup");
        assert!(
            joined(&app).contains("Nothing was charged."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/pet");
        assert!(
            joined(&app).contains(
                "/pet is not available in this build: no pet renderer is wired for the terminal UI yet. Nothing was changed."
            ),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/yolo");
        assert!(
            joined(&app).contains("YOLO mode stays off"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/bg");
        assert!(
            joined(&app).contains("nothing was queued"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/fork");
        assert!(
            joined(&app).contains("Nothing was forked."),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/compose");
        assert!(
            joined(&app).contains("opening an editor is not wired yet"),
            "{}",
            joined(&app)
        );
    }

    #[test]
    fn info_commands_report_real_local_facts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = test_ctx(dir.path());
        let mut app = App::new("default");
        run_cmd(&mut app, &ctx, "/whoami");
        assert!(
            joined(&app).contains("Profile: default"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/profile");
        assert!(joined(&app).contains("State DB:"), "{}", joined(&app));
        run_cmd(&mut app, &ctx, "/context");
        assert!(joined(&app).contains("Messages:"), "{}", joined(&app));
        run_cmd(&mut app, &ctx, "/version");
        assert!(
            joined(&app).contains("hermes-agent tui"),
            "{}",
            joined(&app)
        );
        run_cmd(&mut app, &ctx, "/diff");
        assert!(joined(&app).contains("changes"), "{}", joined(&app));
    }
}
