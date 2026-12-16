//! Extras catalog and the install-extras operation.
//!
//! Catalog (corpus-building subtask, per the Wave 4 contract): the
//! union of Python `pm/extras.py` ANCHORS (extra -> anchor module(s)
//! proving installation) and `pyproject.toml`
//! `[project.optional-dependencies]` names, with platform gates
//! verbatim from `[tool.hermes.extras-platforms]` and the opt-in set
//! from `[tool.hermes] opt-in-extras` (`kittentts` only). Gate
//! markers are stored verbatim; [`gate_allows`] evaluates the PEP
//! 508 subset the shipped gates use.
//!
//! Install-extras is modeled LAST as ordered steps
//! ([`InstallPlan`]) with per-step failure reporting
//! ([`InstallReport`]): validate catalog -> platform gates ->
//! acquire pm lock -> uv sync -> record facts -> verify anchors.
//! The anchor step is a labeled seam: this crate has no Python
//! interpreter to import-probe, so it reports
//! [`StepStatus::SeamDeferred`] instead of pretending success.
//! Python's prompt/decline/TTY policy and in-process adoption are
//! likewise out of this facade (recorded gaps).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::durable::durable_write_str;
use crate::error::{PmError, PmResult};
use crate::facts::{FactRecord, FactsStore};
use crate::lock::PmLock;
use crate::uv::{self, SyncMode, UvConfig};

/// One catalog entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraDef {
    /// Extra name (pyproject spelling).
    pub name: &'static str,
    /// Anchor module(s); ALL must be present for availability
    /// (Python tuple = all required).
    pub anchors: &'static [&'static str],
    /// PEP 508 marker from `[tool.hermes.extras-platforms]`,
    /// verbatim, when this extra is platform-gated.
    pub platform_gate: Option<&'static str>,
    /// True when only explicit selection installs it (bundles pass
    /// `--no-extra` for opt-ins).
    pub opt_in: bool,
    /// True for umbrella extras (`all`, `termux-all`) whose anchors
    /// are a fallback spelling rather than a single import proof.
    pub umbrella: bool,
}

const fn def(name: &'static str, anchors: &'static [&'static str]) -> ExtraDef {
    ExtraDef {
        name,
        anchors,
        platform_gate: None,
        opt_in: false,
        umbrella: false,
    }
}

const fn gated(
    name: &'static str,
    anchors: &'static [&'static str],
    gate: &'static str,
) -> ExtraDef {
    ExtraDef {
        name,
        anchors,
        platform_gate: Some(gate),
        opt_in: false,
        umbrella: false,
    }
}

/// The frozen extras catalog. Order matches Python ANCHORS first,
/// then pyproject-only names.
pub const CATALOG: &[ExtraDef] = &[
    def("anthropic", &["anthropic"]),
    def("bedrock", &["boto3"]),
    def("vertex", &["google.auth"]),
    def("azure-identity", &["azure.identity"]),
    def("exa", &["exa_py"]),
    def("firecrawl", &["firecrawl"]),
    def("parallel-web", &["parallel"]),
    def("ddgs", &["ddgs"]),
    def("otlp", &["opentelemetry.sdk"]),
    def("mistral", &["mistralai"]),
    def("edge-tts", &["edge_tts"]),
    gated("neutts", &["neutts"], "python_version < '3.14'"),
    ExtraDef {
        name: "kittentts",
        anchors: &["kittentts", "soundfile"],
        platform_gate: Some(
            "(platform_machine != 'ARM64' or sys_platform != 'win32') and (platform_machine != 'x86_64' or sys_platform != 'darwin') and sys_platform != 'android'",
        ),
        opt_in: true,
        umbrella: false,
    },
    gated(
        "piper",
        &["piper"],
        "(platform_machine != 'ARM64' or sys_platform != 'win32') and (platform_machine != 'x86_64' or sys_platform != 'darwin') and sys_platform != 'android'",
    ),
    def("tts-premium", &["elevenlabs"]),
    def("voice", &["faster_whisper"]),
    gated(
        "stt-whisper",
        &["faster_whisper"],
        "(platform_machine != 'ARM64' or sys_platform != 'win32') and (platform_machine != 'x86_64' or platform_system != 'Darwin') and sys_platform != 'android'",
    ),
    def("audio-io", &["sounddevice", "numpy"]),
    def("silk", &["pilk"]),
    def("wake", &["pyopen_wakeword"]),
    gated(
        "wake-openwakeword",
        &["pyopen_wakeword"],
        "(platform_machine != 'ARM64' or sys_platform != 'win32') and (platform_machine != 'x86_64' or sys_platform != 'darwin')",
    ),
    def("wake-sherpa", &["sherpa_onnx"]),
    def("wake-porcupine", &["pvporcupine"]),
    def("fal", &["fal_client"]),
    def("messaging", &["telegram"]),
    def("telegram", &["telegram"]),
    def("discord", &["discord"]),
    def("slack", &["slack_bolt"]),
    gated(
        "matrix",
        &[
            "mautrix",
            "asyncpg",
            "aiosqlite",
            "markdown",
            "aiohttp_socks",
        ],
        "sys_platform == 'linux'",
    ),
    gated(
        "matrix-e2ee",
        &["olm", "unpaddedbase64", "Crypto", "base58"],
        "sys_platform == 'linux'",
    ),
    def("feishu", &["lark_oapi"]),
    def("keychain", &["keyring"]),
    def("teams", &["microsoft_teams.apps"]),
    def("modal", &["modal"]),
    def("daytona", &["daytona"]),
    def("vercel", &["vercel"]),
    def(
        "google",
        &[
            "googleapiclient",
            "google.auth",
            "google_auth_oauthlib.flow",
            "google_auth_httplib2",
        ],
    ),
    gated(
        "google-chat",
        &["google.cloud.pubsub_v1"],
        "platform_machine != 'ARM64' or sys_platform != 'win32'",
    ),
    def("youtube", &["youtube_transcript_api"]),
    def("acp", &["acp"]),
    def("web", &["fastapi"]),
    def("doc-extract", &["anydoc"]),
    def(
        "documents",
        &["docx", "openpyxl", "pptx", "reportlab", "pypdf"],
    ),
    def("documents-pdf", &["pdfplumber", "pypdfium2"]),
    def("computer-use", &["mcp"]),
    def("trace-upload", &["huggingface_hub"]),
    // Back-compat alias: Pillow is a core dep; the anchor keeps
    // availability checks meaningful (Python extras.py note).
    def("vision", &["PIL"]),
    // pyproject-only names (no ANCHORS entry upstream): anchor is
    // the PEP 685 dash->underscore fallback spelling.
    def("uvloop", &["uvloop"]),
    def("cron", &["cron"]),
    def("mcp", &["mcp"]),
    def("nemo-relay", &["nemo_relay"]),
    def("sms", &["sms"]),
    def("pty", &["pty"]),
    def("termux", &["termux"]),
    ExtraDef {
        name: "all",
        anchors: &["all"],
        platform_gate: None,
        opt_in: false,
        umbrella: true,
    },
    ExtraDef {
        name: "termux-all",
        anchors: &["termux_all"],
        platform_gate: None,
        opt_in: false,
        umbrella: true,
    },
];

/// Look up a catalog entry by exact (already canonical) name.
pub fn lookup(name: &str) -> Option<&'static ExtraDef> {
    CATALOG.iter().find(|d| d.name == name)
}

/// Anchor modules for an extra: catalog anchors when known, else
/// the Python `_anchors` fallback (dash -> underscore).
pub fn anchors_for(name: &str) -> Vec<String> {
    match lookup(name) {
        Some(def) => def.anchors.iter().map(|s| (*s).to_owned()).collect(),
        None => vec![name.replace('-', "_")],
    }
}

/// Platform values a gate is evaluated against. Python marker
/// names: `sys_platform`, `platform_machine`, `platform_system`,
/// `python_version` (the shipped stt-whisper gate uses
/// `platform_system`, upstream pyproject verbatim).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Platform {
    /// e.g. `"linux"`, `"darwin"`, `"win32"`.
    pub sys_platform: String,
    /// e.g. `"x86_64"`, `"ARM64"`.
    pub platform_machine: String,
    /// e.g. `"Linux"`, `"Darwin"`, `"Windows"`.
    pub platform_system: String,
    /// Dotted version, e.g. `"3.14"`.
    pub python_version: String,
}

impl Platform {
    /// Host platform. `sys_platform` from `std::env::consts::OS`
    /// (windows -> win32, macos -> darwin); `platform_machine` maps
    /// aarch64 -> ARM64. `python_version` comes from
    /// `HERMES_PM_PYTHON_VERSION`, default `"3.14"` (the PM runtime
    /// pins `>=3.14,<3.15` upstream); callers that know their
    /// interpreter version should override the field.
    pub fn current() -> Self {
        let sys_platform = match std::env::consts::OS {
            "windows" => "win32",
            "macos" => "darwin",
            other => other,
        }
        .to_owned();
        let platform_machine = match std::env::consts::ARCH {
            "aarch64" => "ARM64",
            other => other,
        }
        .to_owned();
        let python_version = std::env::var("HERMES_PM_PYTHON_VERSION")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "3.14".to_owned());
        // Python platform.system(): Windows/Darwin/Linux (android
        // reports Linux). Derived from sys_platform so the two
        // spellings can never disagree inside one Platform.
        let platform_system = match sys_platform.as_str() {
            "win32" => "Windows",
            "darwin" => "Darwin",
            _ => "Linux",
        }
        .to_owned();
        Self {
            sys_platform,
            platform_machine,
            platform_system,
            python_version,
        }
    }
}

// ---------------------------------------------------------------------
// PEP 508 gate subset evaluator. Supports the shipped gates:
// identifiers sys_platform / platform_machine / python_version,
// single-quoted string literals, ==, !=, <, <=, >, >=, and/or/not,
// parentheses. Anything unparsable or naming an unknown variable
// evaluates to `None`; callers fail OPEN (Python parity: malformed
// marker -> True, the resolver decides).

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Op(&'static str),
    And,
    Or,
    Not,
    LParen,
    RParen,
}

fn tokenize_gate(marker: &str) -> Option<Vec<Tok>> {
    let chars: Vec<char> = marker.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            '\'' | '"' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    if chars[i] == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    s.push(chars[i]);
                    i += 1;
                }
                if !closed {
                    return None;
                }
                toks.push(Tok::Str(s));
            }
            '=' | '!' | '<' | '>' => {
                let two: String = chars[i..].iter().take(2).collect();
                let op = match two.as_str() {
                    "==" => Some("=="),
                    "!=" => Some("!="),
                    "<=" => Some("<="),
                    ">=" => Some(">="),
                    _ => None,
                };
                if let Some(op) = op {
                    toks.push(Tok::Op(op));
                    i += 2;
                } else if c == '<' {
                    toks.push(Tok::Op("<"));
                    i += 1;
                } else if c == '>' {
                    toks.push(Tok::Op(">"));
                    i += 1;
                } else {
                    return None;
                }
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let mut s = String::new();
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    s.push(chars[i]);
                    i += 1;
                }
                match s.as_str() {
                    "and" => toks.push(Tok::And),
                    "or" => toks.push(Tok::Or),
                    "not" => toks.push(Tok::Not),
                    _ => toks.push(Tok::Ident(s)),
                }
            }
            _ => return None,
        }
    }
    Some(toks)
}

fn version_tuple(v: &str) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for part in v.split('.') {
        if part.is_empty() {
            return None;
        }
        out.push(part.parse::<u64>().ok()?);
    }
    Some(out)
}

fn compare_versions(a: &str, b: &str) -> Option<std::cmp::Ordering> {
    let mut ta = version_tuple(a)?;
    let mut tb = version_tuple(b)?;
    let len = ta.len().max(tb.len());
    ta.resize(len, 0);
    tb.resize(len, 0);
    Some(ta.cmp(&tb))
}

struct GateParser<'a> {
    toks: &'a [Tok],
    pos: usize,
    platform: &'a Platform,
}

impl<'a> GateParser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn parse_or(&mut self) -> Option<bool> {
        let mut value = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::Or)) {
            self.pos += 1;
            let rhs = self.parse_and()?;
            value = value || rhs;
        }
        Some(value)
    }

    fn parse_and(&mut self) -> Option<bool> {
        let mut value = self.parse_not()?;
        while matches!(self.peek(), Some(Tok::And)) {
            self.pos += 1;
            let rhs = self.parse_not()?;
            value = value && rhs;
        }
        Some(value)
    }

    fn parse_not(&mut self) -> Option<bool> {
        if matches!(self.peek(), Some(Tok::Not)) {
            self.pos += 1;
            return self.parse_not().map(|v| !v);
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Option<bool> {
        if matches!(self.peek(), Some(Tok::LParen)) {
            self.pos += 1;
            let value = self.parse_or()?;
            if !matches!(self.peek(), Some(Tok::RParen)) {
                return None;
            }
            self.pos += 1;
            return Some(value);
        }
        let ident = match self.peek() {
            Some(Tok::Ident(name)) => name.clone(),
            _ => return None,
        };
        self.pos += 1;
        let op = match self.peek() {
            Some(Tok::Op(op)) => *op,
            _ => return None,
        };
        self.pos += 1;
        let literal = match self.peek() {
            Some(Tok::Str(s)) => s.clone(),
            _ => return None,
        };
        self.pos += 1;
        let actual = match ident.as_str() {
            "sys_platform" => self.platform.sys_platform.as_str(),
            "platform_machine" => self.platform.platform_machine.as_str(),
            "platform_system" => self.platform.platform_system.as_str(),
            "python_version" => self.platform.python_version.as_str(),
            _ => return None,
        };
        let ordering = if ident == "python_version" {
            compare_versions(actual, &literal)?
        } else {
            actual.cmp(literal.as_str())
        };
        Some(match op {
            "==" => ordering == std::cmp::Ordering::Equal,
            "!=" => ordering != std::cmp::Ordering::Equal,
            "<" => ordering == std::cmp::Ordering::Less,
            "<=" => ordering != std::cmp::Ordering::Greater,
            ">" => ordering == std::cmp::Ordering::Greater,
            ">=" => ordering != std::cmp::Ordering::Less,
            _ => return None,
        })
    }
}

/// Evaluate a PEP 508-subset gate marker. `None` when the marker is
/// outside the supported subset or malformed (fail-open upstream).
pub fn eval_gate(marker: &str, platform: &Platform) -> Option<bool> {
    let toks = tokenize_gate(marker)?;
    if toks.is_empty() {
        return None;
    }
    let mut parser = GateParser {
        toks: &toks,
        pos: 0,
        platform,
    };
    let value = parser.parse_or()?;
    if parser.pos != toks.len() {
        return None;
    }
    Some(value)
}

/// True when `extra` may be installed on `platform`: no gate, a
/// malformed gate (fail-open), or a gate that evaluates true.
/// Unknown extras have no gate and read as supported here; install
/// planning separately refuses unknown names.
pub fn extra_supported_on(name: &str, platform: &Platform) -> bool {
    match lookup(name) {
        Some(def) => match def.platform_gate {
            None => true,
            Some(gate) => eval_gate(gate, platform).unwrap_or(true),
        },
        None => true,
    }
}

// ---------------------------------------------------------------------
// Install-extras plan + executor (explicitly LAST, ordered steps).

/// Ordered step kinds of an install-extras operation. The order is
/// the contract: catalog validation and platform gates run before
/// any mutation; the pm lock is held across sync + facts; anchor
/// verification is last and is a labeled seam in this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    /// Every requested extra exists in the catalog.
    ValidateCatalog,
    /// Every requested extra passes its platform gate.
    CheckPlatformGates,
    /// Acquire the pm lock (held through RecordFacts).
    AcquireLock,
    /// `uv sync --extra ...` for the whole requested set at once.
    SyncWithUv,
    /// Append the committed state fact (stamp + extras).
    RecordFacts,
    /// Anchor import probe — seam (no Python interpreter here).
    VerifyAnchors,
}

impl StepKind {
    /// Stable step name for reports.
    pub fn name(&self) -> &'static str {
        match self {
            StepKind::ValidateCatalog => "validate-catalog",
            StepKind::CheckPlatformGates => "check-platform-gates",
            StepKind::AcquireLock => "acquire-lock",
            StepKind::SyncWithUv => "sync-with-uv",
            StepKind::RecordFacts => "record-facts",
            StepKind::VerifyAnchors => "verify-anchors",
        }
    }
}

/// The canonical step order for install-extras.
pub const STEP_ORDER: [StepKind; 6] = [
    StepKind::ValidateCatalog,
    StepKind::CheckPlatformGates,
    StepKind::AcquireLock,
    StepKind::SyncWithUv,
    StepKind::RecordFacts,
    StepKind::VerifyAnchors,
];

/// A planned install-extras operation: canonical sorted extras and
/// the ordered steps to execute them.
#[derive(Debug, Clone, PartialEq)]
pub struct InstallPlan {
    /// Canonical, deduplicated, sorted extra names.
    pub extras: Vec<String>,
    /// Steps in execution order (always [`STEP_ORDER`]).
    pub steps: Vec<StepKind>,
}

/// Build (but do not execute) an install plan. Validates shapes
/// ([`uv::validate_extra`]) and catalog membership; platform gates
/// are evaluated at execution time against a supplied platform so
/// tests can pin one.
pub fn plan_install_extras(requested: &[String]) -> PmResult<InstallPlan> {
    let mut set = BTreeSet::new();
    for name in requested {
        let canonical = uv::validate_extra(name)?;
        if lookup(&canonical).is_none() {
            return Err(PmError::UnknownExtra { name: canonical });
        }
        set.insert(canonical);
    }
    Ok(InstallPlan {
        extras: set.into_iter().collect(),
        steps: STEP_ORDER.to_vec(),
    })
}

/// Per-step outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    /// Step ran and succeeded.
    Ok,
    /// Step ran and failed; later steps were skipped.
    Failed,
    /// Step did not run because an earlier step failed.
    Skipped,
    /// Step is modeled but not executed by this crate (seam).
    SeamDeferred,
}

/// One step's report line.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    /// Which step.
    pub step: StepKind,
    /// Outcome.
    pub status: StepStatus,
    /// Human-readable detail (error text, or seam explanation).
    pub detail: String,
}

/// Full install-extras execution report.
#[derive(Debug, Clone, PartialEq)]
pub struct InstallReport {
    /// Per-step reports in plan order.
    pub steps: Vec<StepReport>,
    /// Extras the plan targeted.
    pub extras: Vec<String>,
}

impl InstallReport {
    /// True when no step failed (seam-deferred steps do not fail
    /// the install; they are reported honestly instead).
    pub fn is_ok(&self) -> bool {
        self.steps.iter().all(|s| s.status != StepStatus::Failed)
    }
}

/// Execute an install plan against `home` with the fixed-template
/// uv runner. `source_dir` is the project uv syncs in; `python` is
/// the interpreter path template slot. Execution stops at the
/// first failure; remaining steps report [`StepStatus::Skipped`].
pub fn execute_install_extras(
    plan: &InstallPlan,
    home: &Path,
    config: &UvConfig,
    source_dir: &Path,
    python: &Path,
    platform: &Platform,
) -> InstallReport {
    let mut reports: Vec<StepReport> = Vec::new();
    let mut lock: Option<PmLock> = None;
    let mut failed = false;

    let mut run_step = |kind: StepKind| -> Result<String, String> {
        match kind {
            StepKind::ValidateCatalog => {
                for extra in &plan.extras {
                    if lookup(extra).is_none() {
                        return Err(format!("unknown extra {extra:?}"));
                    }
                }
                Ok(format!("{} extras in catalog", plan.extras.len()))
            }
            StepKind::CheckPlatformGates => {
                for extra in &plan.extras {
                    if !extra_supported_on(extra, platform) {
                        let gate = lookup(extra)
                            .and_then(|d| d.platform_gate)
                            .unwrap_or("<none>");
                        return Err(format!(
                            "extra {extra:?} is gated off on this platform (gate: {gate})"
                        ));
                    }
                }
                Ok("all gates pass".into())
            }
            StepKind::AcquireLock => match PmLock::acquire(home) {
                Ok(held) => {
                    lock = Some(held);
                    Ok("pm lock acquired".into())
                }
                Err(e) => Err(format!("{e}")),
            },
            StepKind::SyncWithUv => {
                let spec = uv::templates::sync(
                    source_dir,
                    python,
                    &plan.extras,
                    &[],
                    SyncMode::Frozen,
                    false,
                )
                .map_err(|e| format!("{e}"))?;
                uv::run_checked(config, &spec)
                    .map(|_| format!("uv sync ok for {:?}", plan.extras))
                    .map_err(|e| format!("{e}"))
            }
            StepKind::RecordFacts => {
                if lock.is_none() {
                    return Err(
                        "RecordFacts requires a held pm lock (AcquireLock step missing)".into(),
                    );
                }
                let store = FactsStore::new(home);
                let stamp = format!("extras:{}", plan.extras.join(","));
                store
                    .append_locked(FactRecord::state("extras", stamp, plan.extras.clone()))
                    .map(|out| format!("fact recorded ({} records)", out.records_after))
                    .map_err(|e| format!("{e}"))
            }
            StepKind::VerifyAnchors => Ok(
                "anchor import-probe deferred: hermes-pm has no Python interpreter seam \
                 (catalog anchors recorded in CATALOG; probe belongs to the Python pm layer)"
                    .into(),
            ),
        }
    };

    for kind in &plan.steps {
        if failed {
            reports.push(StepReport {
                step: *kind,
                status: StepStatus::Skipped,
                detail: "not run: earlier step failed".into(),
            });
            continue;
        }
        if *kind == StepKind::VerifyAnchors {
            match run_step(*kind) {
                Ok(detail) => reports.push(StepReport {
                    step: *kind,
                    status: StepStatus::SeamDeferred,
                    detail,
                }),
                Err(detail) => {
                    failed = true;
                    reports.push(StepReport {
                        step: *kind,
                        status: StepStatus::Failed,
                        detail,
                    });
                }
            }
            continue;
        }
        match run_step(*kind) {
            Ok(detail) => reports.push(StepReport {
                step: *kind,
                status: StepStatus::Ok,
                detail,
            }),
            Err(detail) => {
                failed = true;
                reports.push(StepReport {
                    step: *kind,
                    status: StepStatus::Failed,
                    detail,
                });
            }
        }
    }
    // Lock drops here (end of fn), after RecordFacts — by design.
    drop(lock);
    InstallReport {
        steps: reports,
        extras: plan.extras.clone(),
    }
}

// ---------------------------------------------------------------------
// Declined-extras ledger (`declined-extras.json`). Python parity:
// a damaged ledger RAISES (never reads as none-declined); reasons
// are whitespace-collapsed and truncated to 300 chars; writes only
// on change, via durable_write.

/// Declined ledger file name inside the pm home.
pub const DECLINED_FILENAME: &str = "declined-extras.json";

/// One declined extra with its recorded reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclinedExtra {
    /// Canonical extra name.
    pub extra: String,
    /// Whitespace-collapsed reason, at most 300 chars.
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DeclinedLedger {
    schema: u32,
    declined: Vec<DeclinedExtra>,
}

/// Collapse whitespace runs to single spaces and truncate to 300
/// chars (Python `record_declined_extras` parity).
pub fn collapse_reason(reason: &str) -> String {
    let joined: Vec<&str> = reason.split_whitespace().collect();
    let collapsed = joined.join(" ");
    collapsed.chars().take(300).collect()
}

fn declined_path(home: &Path) -> PathBuf {
    home.join(DECLINED_FILENAME)
}

/// Read the declined ledger. Missing file reads as empty; a damaged
/// file is [`PmError::CorruptDeclined`] (fail-closed).
pub fn read_declined(home: &Path) -> PmResult<Vec<DeclinedExtra>> {
    let path = declined_path(home);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(PmError::io(path, e)),
    };
    let ledger: DeclinedLedger =
        serde_json::from_str(&text).map_err(|e| PmError::CorruptDeclined {
            detail: format!("{e}"),
        })?;
    if ledger.schema != 1 {
        return Err(PmError::CorruptDeclined {
            detail: format!("unsupported schema {}", ledger.schema),
        });
    }
    Ok(ledger.declined)
}

/// Record declined extras (canonicalized, deduplicated, sorted by
/// extra name). Writes only when the ledger changes. Returns true
/// when a write happened.
pub fn record_declined(home: &Path, extras: &[String], reason: &str) -> PmResult<bool> {
    let reason = collapse_reason(reason);
    let mut merged: Vec<DeclinedExtra> = read_declined(home)?
        .into_iter()
        .filter(|d| {
            !extras
                .iter()
                .any(|e| uv::canonical_extra_name(e) == d.extra)
        })
        .collect();
    for extra in extras {
        let canonical = uv::validate_extra(extra)?;
        merged.push(DeclinedExtra {
            extra: canonical,
            reason: reason.clone(),
        });
    }
    merged.sort_by(|a, b| a.extra.cmp(&b.extra));
    merged.dedup_by(|a, b| a.extra == b.extra);
    let current = read_declined(home)?;
    if current == merged {
        return Ok(false);
    }
    let ledger = DeclinedLedger {
        schema: 1,
        declined: merged,
    };
    let json = serde_json::to_string_pretty(&ledger).map_err(|e| PmError::InvalidData {
        detail: format!("declined serialize: {e}"),
    })?;
    durable_write_str(&declined_path(home), &json)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn platform(sys: &str, machine: &str, python: &str) -> Platform {
        let platform_system = match sys {
            "win32" => "Windows",
            "darwin" => "Darwin",
            _ => "Linux",
        }
        .to_owned();
        Platform {
            sys_platform: sys.to_owned(),
            platform_machine: machine.to_owned(),
            platform_system,
            python_version: python.to_owned(),
        }
    }

    #[cfg(unix)]
    fn write_fake_uv(dir: &Path, exit_code: i32) -> PathBuf {
        let script = dir.join("uv");
        let body = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nif [ {exit_code} -ne 0 ]; then echo fake-uv-failure >&2; exit {exit_code}; fi\n",
            dir.join("fake-argv.txt").display()
        );
        std::fs::write(&script, body).expect("write fake uv");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        script
    }

    #[test]
    fn catalog_covers_python_anchors_table() {
        // Every key of pm/extras.py ANCHORS must be present.
        for name in [
            "anthropic",
            "bedrock",
            "vertex",
            "azure-identity",
            "exa",
            "firecrawl",
            "parallel-web",
            "ddgs",
            "otlp",
            "mistral",
            "edge-tts",
            "neutts",
            "kittentts",
            "piper",
            "tts-premium",
            "voice",
            "stt-whisper",
            "audio-io",
            "silk",
            "wake",
            "wake-openwakeword",
            "wake-sherpa",
            "wake-porcupine",
            "fal",
            "messaging",
            "telegram",
            "discord",
            "slack",
            "matrix",
            "matrix-e2ee",
            "feishu",
            "keychain",
            "teams",
            "modal",
            "daytona",
            "vercel",
            "google",
            "google-chat",
            "youtube",
            "acp",
            "web",
            "doc-extract",
            "documents",
            "documents-pdf",
            "computer-use",
            "trace-upload",
            "vision",
        ] {
            assert!(lookup(name).is_some(), "catalog missing {name}");
        }
        // pyproject-only names.
        for name in [
            "uvloop",
            "cron",
            "mcp",
            "nemo-relay",
            "sms",
            "pty",
            "termux",
            "termux-all",
            "all",
        ] {
            assert!(lookup(name).is_some(), "catalog missing {name}");
        }
    }

    #[test]
    fn catalog_anchor_semantics() {
        assert_eq!(lookup("matrix-e2ee").expect("def").anchors.len(), 4);
        assert_eq!(
            anchors_for("matrix-e2ee"),
            vec!["olm", "unpaddedbase64", "Crypto", "base58"]
        );
        assert_eq!(anchors_for("vision"), vec!["PIL"]);
        assert_eq!(anchors_for("documents").len(), 5);
        // Unknown extra fallback: dash -> underscore (Python _anchors).
        assert_eq!(anchors_for("some-new-extra"), vec!["some_new_extra"]);
        assert!(lookup("some-new-extra").is_none());
        // Opt-in set is exactly kittentts (pyproject).
        let opt_ins: Vec<&str> = CATALOG
            .iter()
            .filter(|d| d.opt_in)
            .map(|d| d.name)
            .collect();
        assert_eq!(opt_ins, vec!["kittentts"]);
        assert!(lookup("all").expect("all").umbrella);
    }

    #[test]
    fn platform_gates_evaluate_shipped_markers() {
        let linux = platform("linux", "x86_64", "3.14");
        let darwin = platform("darwin", "x86_64", "3.14");
        assert!(extra_supported_on("matrix", &linux));
        assert!(!extra_supported_on("matrix", &darwin));
        assert!(!extra_supported_on(
            "matrix-e2ee",
            &platform("win32", "AMD64", "3.14")
        ));
        // stt-whisper: gated off win-arm64 and darwin-x64 and android.
        assert!(extra_supported_on("stt-whisper", &linux));
        assert!(!extra_supported_on(
            "stt-whisper",
            &platform("win32", "ARM64", "3.14")
        ));
        assert!(!extra_supported_on("stt-whisper", &darwin));
        assert!(!extra_supported_on(
            "stt-whisper",
            &platform("android", "aarch64", "3.14")
        ));
        // neutts: python < 3.14.
        assert!(extra_supported_on(
            "neutts",
            &platform("linux", "x86_64", "3.13")
        ));
        assert!(!extra_supported_on(
            "neutts",
            &platform("linux", "x86_64", "3.14")
        ));
        // google-chat: not win-arm64.
        assert!(!extra_supported_on(
            "google-chat",
            &platform("win32", "ARM64", "3.14")
        ));
        assert!(extra_supported_on("google-chat", &darwin));
        // Ungated extras always supported.
        assert!(extra_supported_on("web", &darwin));
    }

    #[test]
    fn malformed_gate_fails_open() {
        let linux = platform("linux", "x86_64", "3.14");
        assert_eq!(eval_gate("sys_platform ==", &linux), None);
        assert_eq!(eval_gate("bogus_var == 'x'", &linux), None);
        assert_eq!(eval_gate("(((", &linux), None);
        assert_eq!(eval_gate("", &linux), None);
        // Supported subset still parses.
        assert_eq!(eval_gate("sys_platform == 'linux'", &linux), Some(true));
        assert_eq!(
            eval_gate("not (sys_platform == 'linux')", &linux),
            Some(false)
        );
    }

    #[test]
    fn plan_is_ordered_with_extras_last_and_validates() {
        let plan =
            plan_install_extras(&["web".into(), "matrix".into(), "web".into()]).expect("plan");
        assert_eq!(plan.extras, vec!["matrix".to_string(), "web".to_string()]);
        assert_eq!(plan.steps, STEP_ORDER.to_vec());
        assert_eq!(plan.steps.last(), Some(&StepKind::VerifyAnchors));
        let err = plan_install_extras(&["nope-extra".into()]).expect_err("unknown refused at plan");
        assert!(matches!(err, PmError::UnknownExtra { .. }), "{err:?}");
        let err = plan_install_extras(&["web;id".into()]).expect_err("injection refused at plan");
        assert!(matches!(err, PmError::InvalidExtra { .. }), "{err:?}");
    }

    #[cfg(unix)]
    #[test]
    fn execute_success_runs_all_steps_and_records_fact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("pm-home");
        std::fs::create_dir_all(&home).expect("home");
        let uv_path = write_fake_uv(dir.path(), 0);
        let config = UvConfig::new(uv_path);
        let plan = plan_install_extras(&["web".into(), "acp".into()]).expect("plan");
        let report = execute_install_extras(
            &plan,
            &home,
            &config,
            dir.path(),
            &dir.path().join("python"),
            &platform("linux", "x86_64", "3.14"),
        );
        assert!(report.is_ok(), "{:?}", report.steps);
        let statuses: Vec<StepStatus> = report.steps.iter().map(|s| s.status).collect();
        assert_eq!(
            statuses,
            vec![
                StepStatus::Ok,
                StepStatus::Ok,
                StepStatus::Ok,
                StepStatus::Ok,
                StepStatus::Ok,
                StepStatus::SeamDeferred,
            ]
        );
        let argv = std::fs::read_to_string(dir.path().join("fake-argv.txt")).expect("argv");
        assert!(argv.contains("sync"), "{argv}");
        assert!(argv.contains("--extra\nweb"), "{argv}");
        let read = FactsStore::new(&home).read().expect("facts");
        assert_eq!(read.records.len(), 1);
        assert_eq!(read.records[0].name, "extras");
        assert_eq!(
            read.records[0].extras,
            vec!["acp".to_string(), "web".to_string()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn execute_gate_failure_skips_mutating_steps() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("pm-home");
        std::fs::create_dir_all(&home).expect("home");
        let uv_path = write_fake_uv(dir.path(), 0);
        let config = UvConfig::new(uv_path);
        let plan = plan_install_extras(&["matrix".into()]).expect("plan");
        let report = execute_install_extras(
            &plan,
            &home,
            &config,
            dir.path(),
            &dir.path().join("python"),
            &platform("darwin", "x86_64", "3.14"),
        );
        assert!(!report.is_ok());
        assert_eq!(report.steps[1].status, StepStatus::Failed);
        assert!(
            report.steps[1].detail.contains("matrix"),
            "{}",
            report.steps[1].detail
        );
        for step in &report.steps[2..] {
            assert_eq!(step.status, StepStatus::Skipped, "{}", step.step.name());
        }
        let read = FactsStore::new(&home).read().expect("facts");
        assert!(read.records.is_empty(), "nothing recorded on gate failure");
    }

    #[cfg(unix)]
    #[test]
    fn execute_uv_failure_skips_facts_step() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("pm-home");
        std::fs::create_dir_all(&home).expect("home");
        let uv_path = write_fake_uv(dir.path(), 3);
        let config = UvConfig::new(uv_path);
        let plan = plan_install_extras(&["web".into()]).expect("plan");
        let report = execute_install_extras(
            &plan,
            &home,
            &config,
            dir.path(),
            &dir.path().join("python"),
            &platform("linux", "x86_64", "3.14"),
        );
        assert!(!report.is_ok());
        let sync_step = report
            .steps
            .iter()
            .find(|s| s.step == StepKind::SyncWithUv)
            .expect("sync step");
        assert_eq!(sync_step.status, StepStatus::Failed);
        assert!(
            sync_step.detail.contains("exited 3"),
            "{}",
            sync_step.detail
        );
        let facts_step = report
            .steps
            .iter()
            .find(|s| s.step == StepKind::RecordFacts)
            .expect("facts step");
        assert_eq!(facts_step.status, StepStatus::Skipped);
        let read = FactsStore::new(&home).read().expect("facts");
        assert!(read.records.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn execute_lock_contention_fails_acquire_step() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("pm-home");
        std::fs::create_dir_all(&home).expect("home");
        let uv_path = write_fake_uv(dir.path(), 0);
        let config = UvConfig::new(uv_path);
        let _held = PmLock::acquire(&home).expect("hold lock");
        let plan = plan_install_extras(&["web".into()]).expect("plan");
        let report = execute_install_extras(
            &plan,
            &home,
            &config,
            dir.path(),
            &dir.path().join("python"),
            &platform("linux", "x86_64", "3.14"),
        );
        assert!(!report.is_ok());
        let lock_step = report
            .steps
            .iter()
            .find(|s| s.step == StepKind::AcquireLock)
            .expect("lock step");
        assert_eq!(lock_step.status, StepStatus::Failed);
    }

    #[test]
    fn declined_roundtrip_truncation_and_no_change_write() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        assert!(read_declined(home).expect("empty").is_empty());
        let long_reason = format!("  many   spaces {}\n", "x".repeat(400));
        let wrote = record_declined(home, &["Matrix".into(), "kittentts".into()], &long_reason)
            .expect("record");
        assert!(wrote);
        let read = read_declined(home).expect("read");
        assert_eq!(read.len(), 2);
        assert_eq!(read[0].extra, "kittentts");
        assert_eq!(read[1].extra, "matrix");
        assert!(read[0].reason.chars().count() <= 300);
        assert!(!read[0].reason.contains("  "));
        // Same record again: no write.
        let wrote_again =
            record_declined(home, &["matrix".into(), "kittentts".into()], &long_reason)
                .expect("record again");
        assert!(!wrote_again, "unchanged ledger is not rewritten");
    }

    #[test]
    fn damaged_declined_ledger_raises_never_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(DECLINED_FILENAME), "{broken").expect("seed");
        let err = read_declined(dir.path()).expect_err("damaged raises");
        assert!(matches!(err, PmError::CorruptDeclined { .. }), "{err:?}");
        std::fs::write(
            dir.path().join(DECLINED_FILENAME),
            r#"{"schema":99,"declined":[]}"#,
        )
        .expect("seed schema");
        let err = read_declined(dir.path()).expect_err("bad schema raises");
        assert!(matches!(err, PmError::CorruptDeclined { .. }), "{err:?}");
    }
}
