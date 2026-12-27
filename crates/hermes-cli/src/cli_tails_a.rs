//! Wave 11.3 CLI verb tails A: `send`, `fallback`, `worktree`,
//! `config migrate` (the config-migration ladder wiring), and `lsp`.
//!
//! Integration contract (the dispatch stage in `main.rs` calls this
//! before the 11.1 prescan refusal for these heads):
//!
//! ```ignore
//! if let Some(code) = cli_tails_a::run_tails_a_verb(
//!     head, &rest_args, &paths.profile_home, &secrets,
//! ).await {
//!     return code;
//! }
//! ```
//!
//! `head` is the lowercase top-level verb; `args` is the raw argv
//! after `head` (for `head == "config"`, `args[0]` is the config
//! sub-verb and only `migrate` is claimed here). `secrets` is the
//! caller's [`ProfileSecrets`] snapshot (the same one chat turns
//! use); handlers here never read the process environment or print
//! secret values. Returns `None` when the head is not owned by this
//! module so the caller falls through to its existing handling
//! (including the named prescan refusal for undelivered verbs).
//! Exit codes: 0 ok, 1 operational failure, 2 usage (send only,
//! matching upstream `send_cmd.py`).
#![allow(dead_code)] // entrypoints are wired by the integration stage

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::tui::{ConfigEdit, try_update_profile_config};
use hermes_agent::turn_factory::{FallbackProbeError, ProfileSecrets, fallback_probe_transport};
use hermes_lsp::install_catalog::{self, InstallEnv};
use serde_json::{Value, json};

fn ok() -> ExitCode {
    ExitCode::SUCCESS
}
fn fail() -> ExitCode {
    ExitCode::FAILURE
}
fn usage() -> ExitCode {
    ExitCode::from(2)
}

/// Dispatch one Wave 11.3 tail verb. See the module docs for the
/// integration contract.
pub async fn run_tails_a_verb(
    head: &str,
    args: &[String],
    home: &Path,
    secrets: &ProfileSecrets,
) -> Option<ExitCode> {
    match head.to_ascii_lowercase().as_str() {
        "send" => Some(run_send(args, home, secrets).await),
        "fallback" => Some(run_fallback(args, home, secrets).await),
        "worktree" => Some(run_worktree(args, home)),
        "migrate" => Some(run_bare_migrate(args, home)),
        "lsp" => Some(run_lsp(args, home)),
        "config" => match args.first().map(|s| s.to_ascii_lowercase()) {
            Some(sub) if sub == "migrate" => Some(run_config_migrate(&args[1..], home)),
            _ => None,
        },
        _ => None,
    }
}

/// Extract the first trailing global profile selection. Each raw verb
/// gives its own value flags priority, and `--` ends profile scanning.
pub(crate) fn extract_global_profile(
    head: &str,
    args: &[String],
) -> Result<(Option<String>, Vec<String>), String> {
    let value_flags: &[&str] = match head {
        "send" => &["--to", "-t", "--file", "-f", "--subject", "-s", "--mention"],
        "worktree" => &["--repo", "--older-than", "--branch", "--base", "--path"],
        "fallback" => &["--base-url", "--api-mode"],
        _ => &[],
    };
    let mut profile = None;
    let mut cleaned = Vec::with_capacity(args.len());
    let mut args = args.iter();
    while let Some(token) = args.next() {
        if token == "--" {
            cleaned.push(token.clone());
            cleaned.extend(args.cloned());
            break;
        }
        let (flag, joined) = token
            .split_once('=')
            .map_or((token.as_str(), None), |(flag, value)| (flag, Some(value)));
        if flag == "--profile" || flag == "-p" {
            let value = joined
                .or_else(|| args.next().map(String::as_str))
                .filter(|value| !value.is_empty() && !value.starts_with('-'))
                .ok_or_else(|| format!("error: {flag} requires a profile name"))?;
            profile.get_or_insert_with(|| value.to_owned());
        } else if let Some(value) = token.strip_prefix("-p") {
            profile.get_or_insert_with(|| value.to_owned());
        } else {
            cleaned.push(token.clone());
            if joined.is_none() && value_flags.contains(&flag) {
                cleaned.extend(args.next().cloned());
            }
        }
    }
    Ok((profile, cleaned))
}

// ---------------------------------------------------------------------
// Shared config helpers (profile config.yaml via the TUI locked
// atomic writer, so unknown keys survive writes untouched).
// ---------------------------------------------------------------------

fn read_config(home: &Path) -> Result<Value, String> {
    crate::tui::read_profile_config(home)
}

fn write_config(home: &Path, patch: impl FnOnce(&mut Value)) -> Result<(), String> {
    crate::tui::update_profile_config(home, patch)
}

fn cfg_str<'a>(doc: &'a Value, path: &[&str]) -> Option<&'a str> {
    let mut cur = doc;
    for seg in path {
        cur = cur.get(*seg)?;
    }
    cur.as_str().filter(|s| !s.trim().is_empty())
}

/// `platforms.<id>.home_channel` (string id or `{chat_id}` map).
fn config_home_chat(doc: &Value, platform: &str) -> Option<String> {
    let hc = doc.get("platforms")?.get(platform)?.get("home_channel")?;
    match hc {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Value::Object(_) => hc
            .get("chat_id")
            .or_else(|| hc.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_owned()),
        _ => None,
    }
}

fn platform_enabled(doc: &Value, platform: &str) -> bool {
    // Absent section means "not explicitly disabled": token presence
    // decides configuration (upstream env-configured platforms).
    match doc
        .get("platforms")
        .and_then(|p| p.get(platform))
        .and_then(|p| p.get("enabled"))
    {
        Some(Value::Bool(b)) => *b,
        _ => true,
    }
}

// ---------------------------------------------------------------------
// `hermes fallback` — the fallback provider chain.
//
// Upstream shape (fallback_config.py `get_fallback_chain`,
// fallback_cmd.py `_write_chain`): effective chain = usable
// `fallback_providers` entries in order, then usable legacy
// `fallback_model` entries not duplicating an earlier route;
// entries are `{provider, model, base_url?, api_mode?}` maps.
// Writing the chain sets `fallback_providers` and drops the legacy
// key, so there is one source of truth. Bare `add`/`remove` and a
// `clear` without `--yes` prompt on a terminal through the shared
// numbered picker; unattended runs keep the argv forms
// (`add <provider> <model>`, `remove <index|provider>`) and the
// explicit `--yes`.
// ---------------------------------------------------------------------

#[derive(Clone, PartialEq)]
struct FallbackEntry {
    provider: String,
    model: String,
    base_url: Option<String>,
    api_mode: Option<String>,
    /// Inline entry credential (raw, `${VAR}`-unexpanded): read by
    /// the `--live` probe only, exactly as turn rungs resolve it
    /// (inline key, else `key_env`, else the wire's profile
    /// credential). Never serialized, never printed.
    api_key: Option<String>,
    key_env: Option<String>,
}

impl std::fmt::Debug for FallbackEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FallbackEntry")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("api_mode", &self.api_mode)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("key_env", &self.key_env)
            .finish()
    }
}

impl FallbackEntry {
    fn identity(&self) -> (String, String, String) {
        (
            normalize_provider_id(&self.provider),
            self.model.trim().to_lowercase(),
            self.base_url
                .as_deref()
                .unwrap_or("")
                .trim()
                .trim_end_matches('/')
                .to_lowercase(),
        )
    }
    fn describe(&self) -> String {
        let text = match &self.base_url {
            Some(base) => format!("{}  (via {})  [{base}]", self.model, self.provider),
            None => format!("{}  (via {})", self.model, self.provider),
        };
        clean_picker_text(&text)
    }
    fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("provider".into(), json!(self.provider));
        map.insert("model".into(), json!(self.model));
        if let Some(base) = &self.base_url {
            map.insert("base_url".into(), json!(base));
        }
        if let Some(mode) = &self.api_mode {
            map.insert("api_mode".into(), json!(mode));
        }
        Value::Object(map)
    }
}

fn normalize_provider_id(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        // Legacy pre-rename ids (upstream fallback_config.py:22-42).
        "opencode-zen" | "zen" => "opencode".to_owned(),
        other => other.to_owned(),
    }
}

fn entry_from_value(raw: &Value) -> Result<FallbackEntry, String> {
    let Value::Object(map) = raw else {
        return Err("not a {provider, model} mapping".to_owned());
    };
    let text = |key: &str| {
        map.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    let (Some(provider), Some(model)) = (text("provider"), text("model")) else {
        let missing: Vec<&str> = ["provider", "model"]
            .into_iter()
            .filter(|k| text(k).is_none())
            .collect();
        return Err(format!("missing {}", missing.join(" and ")));
    };
    // base_url is normalized (trimmed, trailing slashes stripped).
    let base_url = text("base_url").map(|b| b.trim_end_matches('/').to_owned());
    Ok(FallbackEntry {
        provider,
        model,
        base_url,
        api_mode: text("api_mode"),
        // Carried for the --live probe's credential resolution
        // only; the `fallback add` writer never persists them (see
        // to_json, which omits both).
        api_key: text("api_key"),
        key_env: text("key_env").or_else(|| text("api_key_env")),
    })
}

/// Effective chain plus dropped-entry diagnostics (location and
/// reason only, never entry values — upstream
/// `describe_dropped_fallback_entries`).
fn read_fallback_chain(doc: &Value) -> (Vec<FallbackEntry>, Vec<String>) {
    let mut chain: Vec<FallbackEntry> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut dropped: Vec<String> = Vec::new();
    for key in ["fallback_providers", "fallback_model"] {
        let Some(raw) = doc.get(key) else { continue };
        let declared: Vec<(String, &Value)> = match raw {
            Value::Array(items) => items
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_blank_entry(v))
                .map(|(i, v)| (format!("{key}[{i}]"), v))
                .collect(),
            _ if !is_blank_entry(raw) => vec![(key.to_owned(), raw)],
            _ => Vec::new(),
        };
        for (where_, entry) in declared {
            match entry_from_value(entry) {
                Ok(parsed) => {
                    if seen.insert(parsed.identity()) {
                        chain.push(parsed);
                    }
                }
                Err(reason) => dropped.push(format!("{where_}: {reason}")),
            }
        }
    }
    (chain, dropped)
}

fn is_blank_entry(v: &Value) -> bool {
    matches!(v, Value::Null)
        || (v.is_object() && v.as_object().is_some_and(|m| m.is_empty()))
        || v.as_str().is_some_and(|s| s.trim().is_empty())
}

fn primary_entry(doc: &Value) -> Option<FallbackEntry> {
    let model_cfg = doc.get("model")?;
    match model_cfg {
        Value::Object(_) => {
            let provider = cfg_str(doc, &["model", "provider"])?;
            let model = cfg_str(doc, &["model", "default"])
                .or_else(|| cfg_str(doc, &["model", "model"]))?;
            Some(FallbackEntry {
                provider: provider.to_owned(),
                model: model.to_owned(),
                base_url: cfg_str(doc, &["model", "base_url"]).map(ToOwned::to_owned),
                api_mode: cfg_str(doc, &["model", "api_mode"]).map(ToOwned::to_owned),
                api_key: None,
                key_env: None,
            })
        }
        Value::String(s) if !s.trim().is_empty() => Some(FallbackEntry {
            provider: String::new(),
            model: s.trim().to_owned(),
            base_url: None,
            api_mode: None,
            api_key: None,
            key_env: None,
        }),
        _ => None,
    }
}

const FALLBACK_PICKER_TTY_REASON: &str = "the interactive provider/model picker needs a terminal; pass the selection as argv: `hermes fallback add <provider> <model>`";

/// Flatten picker display text: control characters (ANSI
/// escapes, newlines) from vendor-listed model ids or config
/// values become spaces, so a compromised endpoint cannot
/// forge terminal lines through picker rows (house pattern,
/// cf. `crate::pets`). Ordinary spacing is preserved.
fn clean_picker_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Numbered one-shot picker shared by the fallback verbs (and the
/// MoA configure flow): print `title`, the labels one-based, and a
/// `0. Cancel` row, then read one line. Blank, `Cancel`, `0`, an
/// out-of-range number, and EOF all cancel (`Ok(None)`); a valid
/// row returns its zero-based index.
pub(crate) fn choose_numbered<R: BufRead, W: Write>(
    input: &mut R,
    out: &mut W,
    title: &str,
    labels: &[String],
) -> std::io::Result<Option<usize>> {
    writeln!(out, "{}", clean_picker_text(title))?;
    for (i, label) in labels.iter().enumerate() {
        writeln!(out, "  {}. {}", i + 1, clean_picker_text(label))?;
    }
    writeln!(out, "  0. Cancel")?;
    write!(out, "Enter number: ")?;
    out.flush()?;
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let choice = line.trim();
    if choice.is_empty() || choice.eq_ignore_ascii_case("cancel") || choice == "0" {
        return Ok(None);
    }
    Ok(match choice.parse::<usize>() {
        Ok(n) if (1..=labels.len()).contains(&n) => Some(n - 1),
        _ => None,
    })
}

/// Slugify a `custom_providers` entry name the way provider slugs
/// are derived from it (mirrors turn_factory's listing slug).
fn slugify_provider_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Providers offered by the interactive add picker, in order: the
/// configured primary, `custom_providers` entries, then providers
/// already in the chain (deduplicated). Falls back to the
/// effective listing provider so the picker is never empty when a
/// listing exists.
fn fallback_provider_candidates(home: &Path, doc: &Value, secrets: &ProfileSecrets) -> Vec<String> {
    fn push(out: &mut Vec<String>, candidate: String) {
        let candidate = candidate.trim().to_owned();
        if !candidate.is_empty()
            && !candidate.eq_ignore_ascii_case("auto")
            && !out.iter().any(|seen| seen.eq_ignore_ascii_case(&candidate))
        {
            out.push(candidate);
        }
    }
    let mut out: Vec<String> = Vec::new();
    if let Some(primary) = primary_entry(doc)
        && !primary.provider.trim().is_empty()
    {
        push(&mut out, primary.provider.clone());
    }
    if let Some(entries) = doc.get("custom_providers").and_then(Value::as_array) {
        for entry in entries {
            if let Some(name) = entry.get("name").and_then(Value::as_str) {
                push(&mut out, slugify_provider_name(name));
            }
        }
    }
    for entry in &read_fallback_chain(doc).0 {
        push(&mut out, entry.provider.clone());
    }
    if out.is_empty() {
        let effective = primary_entry(doc)
            .map(|primary| primary.model)
            .unwrap_or_default();
        let listing = crate::tui::setup_model_listing_for_provider(home, secrets, "", &effective);
        push(&mut out, listing.provider.clone());
    }
    out
}

fn fb_unavailable(verb: &str, reason: &str) -> ExitCode {
    eprintln!(
        "hermes fallback {verb}: not available in this build: {reason}. Nothing was changed."
    );
    fail()
}

async fn run_fallback(args: &[String], home: &Path, secrets: &ProfileSecrets) -> ExitCode {
    let (sub, rest): (String, &[String]) = match args.first() {
        None => ("list".to_owned(), &[]),
        Some(s) => (s.to_ascii_lowercase(), &args[1..]),
    };
    match sub.as_str() {
        "" | "list" | "ls" | "show" => fallback_list(home),
        "add" => fallback_add(home, secrets, rest),
        "remove" | "rm" => fallback_remove(home, rest),
        "clear" => fallback_clear(home, rest),
        "check" => {
            if rest.iter().any(|a| a == "--live") {
                fallback_check_live(home, secrets, rest.iter().any(|a| a == "--json")).await
            } else {
                fallback_check(home, rest)
            }
        }
        other => {
            eprintln!(
                "Unknown fallback subcommand: {other}\nUse one of: list, add, remove, clear, check"
            );
            fail()
        }
    }
}

fn load_chain_or_report(
    home: &Path,
    empty_message: &str,
) -> Result<(Value, Vec<FallbackEntry>, Vec<String>), ExitCode> {
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}. Nothing was changed.");
            return Err(fail());
        }
    };
    let (chain, dropped) = read_fallback_chain(&doc);
    if chain.is_empty() {
        report_empty_fallback_chain(&dropped, empty_message);
    }
    Ok((doc, chain, dropped))
}

fn report_empty_fallback_chain(dropped: &[String], empty_message: &str) {
    if dropped.is_empty() {
        println!("\n{empty_message}\n");
    } else {
        for line in dropped {
            println!("  ! {line}");
        }
        println!("\n  Declared fallback entries above are unusable (see hermes fallback check).\n");
    }
}

fn set_fallback_chain(root: &mut Value, chain: &[FallbackEntry]) {
    let map = root.as_object_mut().expect("profile config is a mapping");
    map.insert(
        "fallback_providers".into(),
        Value::Array(chain.iter().map(FallbackEntry::to_json).collect()),
    );
    map.remove("fallback_model");
}

fn fallback_list(home: &Path) -> ExitCode {
    let (doc, chain, dropped) =
        match load_chain_or_report(home, "  No fallback providers configured.") {
            Ok(v) => v,
            Err(code) => return code,
        };
    if chain.is_empty() {
        if dropped.is_empty() {
            println!("  Add one with:  hermes fallback add <provider> <model>\n");
        }
        return ok();
    }
    println!();
    if let Some(primary) = primary_entry(&doc) {
        let prov = if primary.provider.is_empty() {
            "?"
        } else {
            primary.provider.as_str()
        };
        println!("  Primary:   {}  (via {prov})\n", primary.model);
    }
    let noun = if chain.len() == 1 { "entry" } else { "entries" };
    println!("  Fallback chain ({} {}):", chain.len(), noun);
    for (i, entry) in chain.iter().enumerate() {
        println!("    {}. {}", i + 1, entry.describe());
    }
    for line in &dropped {
        println!("  ! dropped unusable entry: {line}");
    }
    println!("\n  Tried in order when the primary fails (rate-limit, 5xx, connection errors).");
    ok()
}

fn fallback_add(home: &Path, secrets: &ProfileSecrets, rest: &[String]) -> ExitCode {
    // Parse `add <provider> <model>` (or one `provider/model` token)
    // plus `--base-url`/`--api-mode`. With no selector, a terminal
    // gets the provider/model picker; unattended runs refuse by name.
    let mut positional: Vec<String> = Vec::new();
    let mut base_url: Option<String> = None;
    let mut api_mode: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--base-url" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!(
                        "hermes fallback add: --base-url needs a value. Nothing was changed."
                    );
                    return fail();
                };
                base_url = Some(v.clone());
                i += 2;
            }
            "--api-mode" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!(
                        "hermes fallback add: --api-mode needs a value. Nothing was changed."
                    );
                    return fail();
                };
                api_mode = Some(v.clone());
                i += 2;
            }
            other if other.starts_with("--") => {
                eprintln!("hermes fallback add: unknown flag {other}. Nothing was changed.");
                return fail();
            }
            other => {
                positional.push(other.to_owned());
                i += 1;
            }
        }
    }
    if positional.is_empty() {
        if !std::io::stdin().is_terminal() {
            return fb_unavailable("add", FALLBACK_PICKER_TTY_REASON);
        }
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let stdout = std::io::stdout();
        let mut output = stdout.lock();
        return fallback_add_pick(home, secrets, base_url, api_mode, &mut input, &mut output);
    }
    let (provider, model) = match positional.as_slice() {
        [p, m] => (p.clone(), m.clone()),
        [single] => match single.split_once('/') {
            Some((p, m)) if !p.is_empty() && !m.is_empty() => (p.to_owned(), m.to_owned()),
            _ => return fb_unavailable("add", FALLBACK_PICKER_TTY_REASON),
        },
        _ => return fb_unavailable("add", FALLBACK_PICKER_TTY_REASON),
    };
    if provider.trim().is_empty() || model.trim().is_empty() {
        eprintln!(
            "hermes fallback add: provider and model must be non-empty. Nothing was changed."
        );
        return fail();
    }
    add_fallback_entry(
        home,
        &FallbackEntry {
            provider: provider.trim().to_owned(),
            model: model.trim().to_owned(),
            base_url: base_url.map(|b| b.trim().trim_end_matches('/').to_owned()),
            api_mode,
            api_key: None,
            key_env: None,
        },
    )
}

/// Append one entry through the shared locked writer: the primary
/// itself and duplicates are named no-change successes. Only the
/// fallback chain changes; the primary model and `auth.json` are
/// never touched here.
fn add_fallback_entry(home: &Path, new_entry: &FallbackEntry) -> ExitCode {
    enum AddOutcome {
        MatchesPrimary,
        Duplicate,
        Added(usize),
    }
    match try_update_profile_config(home, |root| {
        if let Some(primary) = primary_entry(root)
            && !primary.provider.is_empty()
            && primary.identity() == new_entry.identity()
        {
            return Ok(ConfigEdit::Unchanged(AddOutcome::MatchesPrimary));
        }
        let (mut chain, _) = read_fallback_chain(root);
        if chain.iter().any(|e| e.identity() == new_entry.identity()) {
            return Ok(ConfigEdit::Unchanged(AddOutcome::Duplicate));
        }
        chain.push(new_entry.clone());
        set_fallback_chain(root, &chain);
        Ok(ConfigEdit::Write(AddOutcome::Added(chain.len())))
    }) {
        Ok(AddOutcome::MatchesPrimary) => {
            println!(
                "\n  Selected model matches the current primary ({}).",
                new_entry.describe()
            );
            println!("  A provider cannot be a fallback for itself — no change.");
            ok()
        }
        Ok(AddOutcome::Duplicate) => {
            println!(
                "\n  {} is already in the fallback chain — skipped.",
                new_entry.describe()
            );
            ok()
        }
        Ok(AddOutcome::Added(n)) => {
            println!("\n  Added fallback: {}", new_entry.describe());
            println!("  Chain is now {n} long.\n");
            ok()
        }
        Err(e) => {
            eprintln!("Cannot update configuration: {e}. Nothing was changed.");
            fail()
        }
    }
}

/// Interactive `fallback add` over injected streams: pick a
/// provider, then one of its listed models, then commit through
/// [`add_fallback_entry`]. The listing reads only — the primary
/// model and auth profile stay untouched through the picker.
fn fallback_add_pick<R: BufRead, W: Write>(
    home: &Path,
    secrets: &ProfileSecrets,
    base_url: Option<String>,
    api_mode: Option<String>,
    input: &mut R,
    out: &mut W,
) -> ExitCode {
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}. Nothing was changed.");
            return fail();
        }
    };
    let providers = fallback_provider_candidates(home, &doc, secrets);
    if providers.is_empty() {
        eprintln!("hermes fallback add: no providers are configured. Nothing was changed.");
        return fail();
    }
    let provider_idx = match choose_numbered(input, out, "Select a provider:", &providers) {
        Ok(Some(idx)) => idx,
        Ok(None) => {
            let _ = writeln!(out, "Cancelled — no change.");
            return ok();
        }
        Err(e) => {
            eprintln!("hermes fallback add: {e}. Nothing was changed.");
            return fail();
        }
    };
    let slug = &providers[provider_idx];
    let effective_model = primary_entry(&doc)
        .map(|primary| primary.model)
        .unwrap_or_default();
    let listing =
        crate::tui::setup_model_listing_for_provider(home, secrets, slug, &effective_model);
    if let Some(notice) = &listing.notice {
        let _ = writeln!(out, "{notice}");
    }
    if listing.labels.is_empty() {
        let _ = writeln!(out, "No chat models found for this provider.");
        return ok();
    }
    let model_idx = match choose_numbered(input, out, "Select a model:", &listing.labels) {
        Ok(Some(idx)) => idx,
        Ok(None) => {
            let _ = writeln!(out, "Cancelled — no change.");
            return ok();
        }
        Err(e) => {
            eprintln!("hermes fallback add: {e}. Nothing was changed.");
            return fail();
        }
    };
    let value = &listing.values[model_idx];
    let model = if listing.provider == "openai" {
        value.clone()
    } else {
        value
            .strip_prefix(&format!("{}/", listing.provider))
            .unwrap_or(value)
            .to_owned()
    };
    let model = hermes_llm::normalize_model_for_provider(&model, &listing.provider).into_owned();
    if model.trim().is_empty() {
        eprintln!(
            "hermes fallback add: provider and model must be non-empty. Nothing was changed."
        );
        return fail();
    }
    add_fallback_entry(
        home,
        &FallbackEntry {
            provider: listing.provider.clone(),
            model: model.trim().to_owned(),
            base_url: base_url.map(|b| b.trim().trim_end_matches('/').to_owned()),
            api_mode,
            api_key: None,
            key_env: None,
        },
    )
}

fn fallback_remove(home: &Path, rest: &[String]) -> ExitCode {
    if rest.len() > 2 || rest.iter().any(|a| a.starts_with("--")) {
        eprintln!(
            "Usage: hermes fallback remove [<index> | <provider> [model]]. Nothing was changed."
        );
        return fail();
    }
    if rest.is_empty() {
        if !std::io::stdin().is_terminal() {
            eprintln!(
                "hermes fallback remove: the interactive entry picker needs a terminal; \
                 pass a 1-based index or provider: hermes fallback remove <index|provider>. \
                 Nothing was changed."
            );
            return fail();
        }
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let stdout = std::io::stdout();
        let mut output = stdout.lock();
        return fallback_remove_pick(home, &mut input, &mut output);
    }
    enum RemoveOutcome {
        Empty(Vec<String>),
        Removed(FallbackEntry, usize),
    }

    match try_update_profile_config(home, |root| {
        let (mut chain, dropped) = read_fallback_chain(root);
        if chain.is_empty() {
            return Ok(ConfigEdit::Unchanged(RemoveOutcome::Empty(dropped)));
        }
        let idx = match rest {
            [one] => match one.parse::<usize>() {
                Ok(n) if (1..=chain.len()).contains(&n) => n - 1,
                Ok(n) => {
                    return Err(format!(
                        "index {n} out of range (chain has {} entries)",
                        chain.len()
                    ));
                }
                Err(_) => chain
                    .iter()
                    .position(|e| normalize_provider_id(&e.provider) == normalize_provider_id(one))
                    .ok_or_else(|| format!("no fallback entry for provider '{one}'"))?,
            },
            [provider, model] => chain
                .iter()
                .position(|e| {
                    normalize_provider_id(&e.provider) == normalize_provider_id(provider)
                        && e.model.eq_ignore_ascii_case(model)
                })
                .ok_or_else(|| format!("no fallback entry {provider} {model}"))?,
            _ => unreachable!("selector length checked above"),
        };
        let removed = chain.remove(idx);
        set_fallback_chain(root, &chain);
        Ok(ConfigEdit::Write(RemoveOutcome::Removed(
            removed,
            chain.len(),
        )))
    }) {
        Ok(RemoveOutcome::Empty(dropped)) => {
            report_empty_fallback_chain(
                &dropped,
                "  No fallback providers configured — nothing to remove.",
            );
            ok()
        }
        Ok(RemoveOutcome::Removed(removed, remaining)) => {
            println!("\n  Removed fallback: {}", removed.describe());
            if remaining > 0 {
                println!("  Chain is now {remaining} entries long.\n");
            } else {
                println!("  Fallback chain is now empty.\n");
            }
            ok()
        }
        Err(e) => {
            eprintln!("hermes fallback remove: {e}. Nothing was changed.");
            fail()
        }
    }
}

/// Bare `fallback remove` over injected streams: show the chain,
/// pick a row, then commit by identity under the write lock. The
/// chain is read unlocked only to display it; the commit re-reads
/// it under the lock.
fn fallback_remove_pick<R: BufRead, W: Write>(home: &Path, input: &mut R, out: &mut W) -> ExitCode {
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}. Nothing was changed.");
            return fail();
        }
    };
    let (chain, dropped) = read_fallback_chain(&doc);
    if chain.is_empty() {
        for line in &dropped {
            let _ = writeln!(out, "  ! {line}");
        }
        let _ = writeln!(
            out,
            "  No fallback providers configured — nothing to remove."
        );
        return ok();
    }
    let labels: Vec<String> = chain.iter().map(FallbackEntry::describe).collect();
    let picked = match choose_numbered(input, out, "Select a fallback to remove:", &labels) {
        Ok(Some(idx)) => idx,
        Ok(None) => {
            let _ = writeln!(out, "Cancelled — no change.");
            return ok();
        }
        Err(e) => {
            eprintln!("hermes fallback remove: {e}. Nothing was changed.");
            return fail();
        }
    };
    fallback_remove_picked(home, &chain[picked].identity(), out)
}

/// Commit a picked removal by entry identity against the fresh
/// chain under the write lock. A target that changed or vanished
/// since the pick is a clean cancel with no write.
fn fallback_remove_picked<W: Write>(
    home: &Path,
    picked_identity: &(String, String, String),
    out: &mut W,
) -> ExitCode {
    enum PickedRemove {
        Stale,
        Removed(FallbackEntry, usize),
    }
    match try_update_profile_config(home, |root| {
        let (mut chain, _) = read_fallback_chain(root);
        let Some(idx) = chain.iter().position(|e| e.identity() == *picked_identity) else {
            return Ok(ConfigEdit::Unchanged(PickedRemove::Stale));
        };
        let removed = chain.remove(idx);
        set_fallback_chain(root, &chain);
        Ok(ConfigEdit::Write(PickedRemove::Removed(
            removed,
            chain.len(),
        )))
    }) {
        Ok(PickedRemove::Stale) => {
            let _ = writeln!(out, "Cancelled — no change.");
            ok()
        }
        Ok(PickedRemove::Removed(removed, remaining)) => {
            let _ = writeln!(out, "\n  Removed fallback: {}", removed.describe());
            if remaining > 0 {
                let _ = writeln!(out, "  Chain is now {remaining} entries long.\n");
            } else {
                let _ = writeln!(out, "  Fallback chain is now empty.\n");
            }
            ok()
        }
        Err(e) => {
            eprintln!("hermes fallback remove: {e}. Nothing was changed.");
            fail()
        }
    }
}

fn fallback_clear(home: &Path, rest: &[String]) -> ExitCode {
    const EMPTY: &str = "  No fallback providers configured — nothing to clear.";
    if !rest.iter().any(|a| a == "--yes" || a == "-y") {
        if !std::io::stdin().is_terminal() {
            let (_doc, chain, _d) = match load_chain_or_report(home, EMPTY) {
                Ok(v) => v,
                Err(code) => return code,
            };
            if chain.is_empty() {
                return ok();
            }
            eprintln!(
                "hermes fallback clear: refusing without --yes (the confirmation prompt \
                 needs a terminal). Chain has {} entries. Nothing was changed.",
                chain.len()
            );
            return fail();
        }
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let stdout = std::io::stdout();
        let mut output = stdout.lock();
        return fallback_clear_prompt(home, &mut input, &mut output);
    }
    match try_update_profile_config(home, |root| {
        let (chain, dropped) = read_fallback_chain(root);
        if chain.is_empty() {
            return Ok(ConfigEdit::Unchanged(Some(dropped)));
        }
        set_fallback_chain(root, &[]);
        Ok(ConfigEdit::Write(None))
    }) {
        Ok(Some(dropped)) => {
            report_empty_fallback_chain(&dropped, EMPTY);
            ok()
        }
        Ok(None) => {
            println!("\n  Fallback chain cleared.\n");
            ok()
        }
        Err(e) => {
            eprintln!("Cannot update configuration: {e}. Nothing was changed.");
            fail()
        }
    }
}

/// `fallback clear` without `--yes` over injected streams: show
/// the chain and prompt; only `y`/`yes` (any case) clears. EOF
/// and any other answer are clean cancels.
fn fallback_clear_prompt<R: BufRead, W: Write>(
    home: &Path,
    input: &mut R,
    out: &mut W,
) -> ExitCode {
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}. Nothing was changed.");
            return fail();
        }
    };
    let (chain, dropped) = read_fallback_chain(&doc);
    if chain.is_empty() {
        for line in &dropped {
            let _ = writeln!(out, "  ! {line}");
        }
        let _ = writeln!(
            out,
            "  No fallback providers configured — nothing to clear."
        );
        return ok();
    }
    let noun = if chain.len() == 1 { "entry" } else { "entries" };
    let _ = writeln!(out, "Current fallback chain ({} {}):", chain.len(), noun);
    for (i, entry) in chain.iter().enumerate() {
        let _ = writeln!(out, "  {}. {}", i + 1, entry.describe());
    }
    let _ = write!(out, "Clear all entries? [y/N]: ");
    let _ = out.flush();
    let mut answer = String::new();
    match input.read_line(&mut answer) {
        Ok(_) => {}
        Err(e) => {
            eprintln!("hermes fallback clear: {e}. Nothing was changed.");
            return fail();
        }
    }
    if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
        let _ = writeln!(out, "Cancelled — no change.");
        return ok();
    }
    match try_update_profile_config(home, |root| {
        let (chain, dropped) = read_fallback_chain(root);
        if chain.is_empty() {
            return Ok(ConfigEdit::Unchanged(Some(dropped)));
        }
        set_fallback_chain(root, &[]);
        Ok(ConfigEdit::Write(None))
    }) {
        Ok(Some(dropped)) => {
            for line in &dropped {
                let _ = writeln!(out, "  ! {line}");
            }
            let _ = writeln!(
                out,
                "  No fallback providers configured — nothing to clear."
            );
            ok()
        }
        Ok(None) => {
            let _ = writeln!(out, "\n  Fallback chain cleared.\n");
            ok()
        }
        Err(e) => {
            eprintln!("Cannot update configuration: {e}. Nothing was changed.");
            fail()
        }
    }
}

fn fallback_check(home: &Path, rest: &[String]) -> ExitCode {
    let as_json = rest.iter().any(|a| a == "--json");
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}. Nothing was changed.");
            return fail();
        }
    };
    let (chain, dropped) = read_fallback_chain(&doc);
    if as_json {
        println!(
            "{}",
            json!({
                "entries": chain.iter().map(|e| json!({
                    "provider": e.provider,
                    "model": e.model,
                    "base_url": e.base_url,
                    "configured": true,
                    "status": "ready (static)",
                })).collect::<Vec<_>>(),
                "dropped": dropped,
            })
        );
    } else {
        for entry in &chain {
            println!("  ready (static)  {}", entry.describe());
        }
        for line in &dropped {
            println!("  unusable  {line}");
        }
        if chain.is_empty() && dropped.is_empty() {
            println!("  No fallback providers configured.");
        }
    }
    if dropped.is_empty() { ok() } else { fail() }
}

// ---------------------------------------------------------------------
// `hermes fallback check --live` — probe the actual fallback route.
//
// Upstream (fallback_check.py): static mode resolves each entry
// with the switch's own kwargs; `--live` sends one request on the
// client the swap builds. The live request never goes through the
// pooled turn path: its recovery ladder would retry or answer from
// another provider and hide the dead entry. Exit status is 1 when
// any checked route fails, so cron and CI can gate on it.
// ---------------------------------------------------------------------

/// Live probe prompt (upstream `_LIVE_PROMPT`).
const FALLBACK_LIVE_PROMPT: &str = "Reply with exactly: OK";
/// Room for reasoning models, which spend their first tokens
/// thinking (upstream `_LIVE_MAX_TOKENS`).
const FALLBACK_LIVE_MAX_TOKENS: u32 = 512;
/// Per-entry probe budget (upstream `_LIVE_TIMEOUT_S`).
const FALLBACK_LIVE_TIMEOUT_SECS: u64 = 30;
/// Probe error text budget (upstream `max_chars=300`): a truncated
/// scrubbed summary, never an upstream body.
const FALLBACK_LIVE_ERROR_CHARS: usize = 300;

/// Entries no single request can prove: `auto` picks its backend
/// per call (and can walk the chain); `moa` is a fan-out preset
/// whose facade only an agent binds. Both stay static (upstream
/// `_NOT_PROBED`).
const FALLBACK_NOT_PROBED: &[&str] = &["auto", "moa"];

/// Router meta-models answer under the model they picked, so the
/// reported id proves nothing (upstream `_ROUTER_AUTO_MODEL`,
/// `_ROUTER_PRESET_MARKER`).
const FALLBACK_ROUTER_AUTO_MODEL: &str = "openrouter/auto";
const FALLBACK_ROUTER_PRESET_MARKER: &str = "@preset/";

/// Azure reports the base model, not the requested deployment, so
/// the reported id proves nothing for these hosts (upstream
/// `_AZURE_HOST_LABELS`, padded with dots so sovereign clouds
/// match too).
const FALLBACK_AZURE_HOST_LABELS: &[&str] = &[
    ".openai.azure.",
    ".services.ai.azure.",
    ".cognitiveservices.azure.",
];

/// One fallback entry's live verdict (upstream `EntryCheck`).
/// `ready` is the gate verdict: false only when a checked route
/// failed. Rows this build cannot check (`unsupported`,
/// `unverified`, `ready (static)`) keep `ready = true` with an
/// honest `live_status` — never labeled a working route, never
/// failing the gate for something unattempted.
#[derive(Debug, Clone)]
struct FallbackLiveRow {
    entry: FallbackEntry,
    configured: bool,
    auth_ready: bool,
    inference_ready: Option<bool>,
    latency_ms: Option<u64>,
    model_returned: String,
    error_class: Option<String>,
    error: String,
    ready: bool,
    live_status: String,
}

/// True when `returned` (the provider-reported model) is
/// `requested` or a dated snapshot of it (upstream
/// `answered_by_requested_model`). A namespace is compared when
/// both ids carry one (`org-a/m` is not `org-b/m`); a router may
/// drop the requested one (`anthropic/claude-x` answered as
/// `claude-x`). A `:tag` the provider reports must equal the
/// requested tag (`qwen3:8b` is not `qwen3:32b`); a router may drop
/// it (`x/llama-3:free` answered as `llama-3`). Router meta-models
/// (`openrouter/auto`, `@preset/…`) match vacuously: they answer
/// under the model they picked, so the reported id proves nothing
/// (upstream `_reported_model_is_evidence`). An empty `returned`
/// counts as a match (upstream parity; the probe maps a missing
/// report to `unverified` before this is reached).
fn answered_by_requested_model(requested: &str, returned: &str) -> bool {
    let lowered = requested.trim().to_ascii_lowercase();
    if lowered.starts_with(FALLBACK_ROUTER_AUTO_MODEL)
        || lowered.contains(FALLBACK_ROUTER_PRESET_MARKER)
    {
        return true;
    }
    if returned.is_empty() {
        return true;
    }
    let (mut want, want_tag) = split_model_tag(&canonical_model_id(requested));
    let (mut got, got_tag) = split_model_tag(&canonical_model_id(returned));
    if !got_tag.is_empty() && got_tag != want_tag {
        return false;
    }
    if !want.contains('/') || !got.contains('/') {
        want = bare_model_id(&want);
        got = bare_model_id(&got);
    }
    snapshot_model_matches(&want, &got)
}

/// Split `id` on its first `:` into (head, tag) (upstream
/// `str.partition(":")`).
fn split_model_tag(id: &str) -> (String, String) {
    match id.split_once(':') {
        Some((head, tag)) => (head.to_owned(), tag.to_owned()),
        None => (id.to_owned(), String::new()),
    }
}

/// Id after the last `/` (upstream `rsplit("/", 1)[-1]`).
fn bare_model_id(id: &str) -> String {
    id.rsplit('/').next().unwrap_or(id).to_owned()
}

/// Lowercased id with a Vertex publisher path folded to its
/// publisher (`publishers/p/models/m` → `p/m`, with an optional
/// `projects/…/locations/…/` prefix dropped first; upstream
/// `_VERTEX_PUBLISHER_PATH`, whose optional prefix is likewise
/// all-or-nothing).
fn canonical_model_id(id: &str) -> String {
    let mut rest = id.trim().to_ascii_lowercase();
    if let Some(after_projects) = rest.strip_prefix("projects/") {
        let mut parts = after_projects.splitn(4, '/');
        let project = parts.next().unwrap_or("");
        let locations = parts.next().unwrap_or("");
        let location = parts.next().unwrap_or("");
        if !project.is_empty()
            && locations == "locations"
            && !location.is_empty()
            && let Some(tail) = parts.next()
        {
            rest = tail.to_owned();
        }
    }
    if let Some(after_publishers) = rest.strip_prefix("publishers/") {
        let mut parts = after_publishers.splitn(3, '/');
        let publisher = parts.next().unwrap_or("");
        let models = parts.next().unwrap_or("");
        if !publisher.is_empty()
            && models == "models"
            && let Some(tail) = parts.next()
        {
            return format!("{publisher}/{tail}");
        }
    }
    rest
}

/// True when `got` is `want` or `want` plus a dated-snapshot
/// suffix (`-2024-08-06`, `-20240806`, `-2024`, `-latest`;
/// upstream `_SNAPSHOT_SUFFIX` under `re.fullmatch`).
fn snapshot_model_matches(want: &str, got: &str) -> bool {
    let Some(rest) = got.strip_prefix(want) else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if rest == "-latest" {
        return true;
    }
    let digits = rest.strip_prefix('-').unwrap_or("");
    let bytes = digits.as_bytes();
    // `-YYYY` exactly.
    if bytes.len() == 4 && bytes.iter().all(|b| b.is_ascii_digit()) {
        return true;
    }
    // `-YYYY-?MM-?DD` exactly (byte-indexed: every split point
    // verified ASCII first, so no char-boundary panic).
    if bytes.len() < 4 || !bytes[..4].iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let tail = digits[4..].strip_prefix('-').unwrap_or(&digits[4..]);
    let tail_bytes = tail.as_bytes();
    if tail_bytes.len() < 2 || !tail_bytes[..2].iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let after_day = &tail[2..];
    let day = after_day.strip_prefix('-').unwrap_or(after_day);
    day.len() == 2 && day.bytes().all(|b| b.is_ascii_digit())
}

/// Whether a probe answer's reported model can prove which model
/// answered. Router meta-models are exempted inside
/// [`answered_by_requested_model`]; Azure endpoints report the
/// base model rather than the requested deployment, so the
/// reported id proves nothing there either (upstream
/// `_reported_model_is_evidence`). Unlike upstream, local and
/// private-network endpoints ARE evidence in this build: the Rust
/// transports surface the provider's own envelope field on every
/// wire (no adapter rebuilds it with the requested id), so the
/// reported id is compared like any other — a loopback stub
/// answering with the wrong model fails the probe.
fn reported_model_is_evidence(base_url: &str) -> bool {
    let lowered = base_url.trim().to_ascii_lowercase();
    let host = lowered
        .rsplit("://")
        .next()
        .unwrap_or("")
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("");
    let padded = format!(".{host}.");
    !FALLBACK_AZURE_HOST_LABELS
        .iter()
        .any(|label| padded.contains(label))
}

/// Upstream result label for a probe transport failure (upstream
/// `classify_api_error` reason values under the probe's `live_`
/// prefix). HTTP statuses classify first; status-less drops map to
/// the closest reason (`live_timeout`, `live_ssl_cert_verification`)
/// or `live_unknown` when nothing matches.
fn classify_live_error(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("http 401") || lower.contains("http 403") {
        "live_auth"
    } else if lower.contains("http 402") {
        "live_billing"
    } else if lower.contains("http 404") {
        "live_model_not_found"
    } else if lower.contains("http 429") {
        "live_rate_limit"
    } else if lower.contains("http 500") || lower.contains("http 502") {
        "live_server_error"
    } else if lower.contains("http 503") || lower.contains("http 529") {
        "live_overloaded"
    } else if lower.contains("timed out") || lower.contains("timeout") || lower.contains("deadline")
    {
        "live_timeout"
    } else if lower.contains("certificate") || lower.contains("tls handshake") {
        "live_ssl_cert_verification"
    } else {
        "live_unknown"
    }
}

/// Probe one statically valid entry on its own route (upstream
/// `check_entry_live`): resolve the route the swap would build,
/// bypass the pool ladder, send one minimal completion, and judge
/// the answer (usable completion, reported model). Exactly one
/// HTTP request per probed row (the transports do not retry); one
/// row's failure never stops the chain.
async fn probe_fallback_entry(
    home: &Path,
    secrets: &ProfileSecrets,
    entry: &FallbackEntry,
    primary_model: &str,
) -> FallbackLiveRow {
    let unprobed = |live_status: &str| FallbackLiveRow {
        entry: entry.clone(),
        configured: true,
        auth_ready: true,
        inference_ready: None,
        latency_ms: None,
        model_returned: String::new(),
        error_class: None,
        error: String::new(),
        ready: true,
        live_status: live_status.to_owned(),
    };
    if FALLBACK_NOT_PROBED.contains(&entry.provider.trim().to_ascii_lowercase().as_str()) {
        return unprobed("ready (static)");
    }
    let route = match fallback_probe_transport(
        &entry.provider,
        &entry.model,
        entry.base_url.as_deref(),
        entry.api_key.as_deref(),
        entry.key_env.as_deref(),
        home,
        secrets,
        primary_model,
    ) {
        Ok(route) => route,
        Err(FallbackProbeError::UnsupportedProvider(message))
        | Err(FallbackProbeError::NoEndpoint(message)) => {
            let mut row = unprobed("unsupported");
            row.error = message;
            return row;
        }
        Err(FallbackProbeError::NoCredential(message)) => {
            let mut row = unprobed("auth");
            row.auth_ready = false;
            row.ready = false;
            row.error_class = Some("auth".to_owned());
            row.error = message;
            return row;
        }
    };
    let scrub = |text: &str| {
        crate::doctor_scrub_live_error(text, std::slice::from_ref(&route.secret))
            .chars()
            .take(FALLBACK_LIVE_ERROR_CHARS)
            .collect::<String>()
    };
    let mut request = hermes_llm::NormalizedRequest::new(
        entry.model.clone(),
        vec![json!({"role": "user", "content": FALLBACK_LIVE_PROMPT})],
    );
    request.max_tokens = Some(FALLBACK_LIVE_MAX_TOKENS);
    // Provider latency, not transport construction (upstream times
    // from just before the single create call).
    let started = std::time::Instant::now();
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(FALLBACK_LIVE_TIMEOUT_SECS),
        route.transport.complete_with_reported_model(&request),
    )
    .await;
    let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let failed = |error_class: &str, error: String| FallbackLiveRow {
        entry: entry.clone(),
        configured: true,
        auth_ready: true,
        inference_ready: Some(false),
        latency_ms: Some(latency_ms),
        model_returned: String::new(),
        error_class: Some(error_class.to_owned()),
        error,
        ready: false,
        live_status: error_class.to_owned(),
    };
    let (response, reported) = match outcome {
        Err(_) => {
            return failed(
                "live_timeout",
                format!("probe timed out after {FALLBACK_LIVE_TIMEOUT_SECS}s without an answer"),
            );
        }
        Ok(Err(error)) => {
            let message = error.to_string();
            let class = match &error {
                hermes_llm::TransportError::InvalidResponse(_) => "live_response",
                _ => classify_live_error(&message),
            };
            return failed(class, scrub(&message));
        }
        Ok(Ok(answer)) => answer,
    };
    // Content (or a tool call) is the evidence a model ran, not the
    // shape (upstream `_judge_answer`); an error-finished answer is
    // no answer even with partial text.
    let usable = (!response.text.trim().is_empty() || !response.tool_calls.is_empty())
        && !matches!(response.finish_reason.as_deref(), Some("error"));
    if !usable {
        return failed(
            "live_response",
            "the provider answered without a usable completion".to_owned(),
        );
    }
    let mut row = FallbackLiveRow {
        entry: entry.clone(),
        configured: true,
        auth_ready: true,
        inference_ready: Some(true),
        latency_ms: Some(latency_ms),
        model_returned: String::new(),
        error_class: None,
        error: String::new(),
        ready: true,
        live_status: "ready".to_owned(),
    };
    // Exempt reports prove nothing about which model answered
    // (upstream `_reported_model_is_evidence`): the usable
    // completion above is the verdict, with no reported id
    // recorded.
    if !reported_model_is_evidence(&route.base_url) {
        return row;
    }
    let Some(reported) = reported else {
        // Answered, but identity unverifiable: an honest status,
        // not a working route — and not a checked failure either.
        row.inference_ready = None;
        row.live_status = "unverified".to_owned();
        row.error =
            "the provider answered but reported no model; the answering model is unverified"
                .to_owned();
        return row;
    };
    row.model_returned = reported.clone();
    if !answered_by_requested_model(&entry.model, &reported) {
        row.inference_ready = Some(false);
        row.ready = false;
        row.error_class = Some("model_mismatch".to_owned());
        row.live_status = "model_mismatch".to_owned();
        row.error = scrub(&format!(
            "requested {:?} but {reported:?} answered",
            entry.model
        ));
    }
    row
}

/// Static chain checks plus one live probe per statically valid
/// row, in chain order (upstream `run_checks` with `live`): rows
/// are independent — one row's failure never stops the chain.
/// Returns `(rows, dropped)`; an unreadable config yields no rows
/// (callers report the read error themselves, as the static check
/// does). No probe runs during ordinary list/check: only
/// [`fallback_check_live`] calls this.
async fn probe_fallback_chain(
    home: &Path,
    secrets: &ProfileSecrets,
) -> (Vec<FallbackLiveRow>, Vec<String>) {
    let doc = match read_config(home) {
        Ok(doc) => doc,
        Err(_) => return (Vec::new(), Vec::new()),
    };
    let (chain, dropped) = read_fallback_chain(&doc);
    let primary_model = primary_entry(&doc)
        .map(|entry| entry.model)
        .unwrap_or_default();
    let mut rows = Vec::with_capacity(chain.len());
    for entry in &chain {
        rows.push(probe_fallback_entry(home, secrets, entry, &primary_model).await);
    }
    (rows, dropped)
}

/// Render the live report: the static report's shape with each
/// row's live verdict (upstream `cmd_fallback_check` live output).
/// JSON keeps the static `entries`/`dropped` fields; each entry
/// gains its live status and reason plus the probe observations
/// (`latency_ms`, `model_returned`).
fn render_fallback_live_report(
    out: &mut dyn Write,
    rows: &[FallbackLiveRow],
    dropped: &[String],
    as_json: bool,
) -> std::io::Result<()> {
    if as_json {
        let entries: Vec<Value> = rows
            .iter()
            .map(|row| {
                json!({
                    "provider": row.entry.provider,
                    "model": row.entry.model,
                    "base_url": row.entry.base_url,
                    "configured": row.configured,
                    "status": "ready (static)",
                    "ready": row.ready,
                    "auth_ready": row.auth_ready,
                    "inference_ready": row.inference_ready,
                    "live_status": row.live_status,
                    "latency_ms": row.latency_ms,
                    "model_returned": row.model_returned,
                    "error_class": row.error_class,
                    "error": row.error,
                })
            })
            .collect();
        let ready = rows.iter().all(|row| row.ready);
        writeln!(
            out,
            "{}",
            json!({
                "live": true,
                "ready": ready,
                "entries": entries,
                "dropped": dropped,
            })
        )?;
        return Ok(());
    }
    for row in rows {
        writeln!(out, "  {}  {}", row.live_status, row.entry.describe())?;
        if !row.error.is_empty() {
            writeln!(out, "     {}", clean_picker_text(&row.error))?;
        }
    }
    for line in dropped {
        writeln!(out, "  unusable  {line}")?;
    }
    if rows.is_empty() && dropped.is_empty() {
        writeln!(out, "  No fallback providers configured.")?;
    }
    Ok(())
}

/// `hermes fallback check --live`: reuse the static chain checks,
/// probe each statically valid row on its own route, and report
/// with live verdicts. Returns nonzero when any checked route
/// fails (dropped entries fail as in the static check).
async fn fallback_check_live(home: &Path, secrets: &ProfileSecrets, as_json: bool) -> ExitCode {
    if let Err(e) = read_config(home) {
        eprintln!("Cannot read configuration: {e}. Nothing was changed.");
        return fail();
    }
    let (rows, dropped) = probe_fallback_chain(home, secrets).await;
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    if render_fallback_live_report(&mut output, &rows, &dropped, as_json).is_err() {
        return fail();
    }
    if dropped.is_empty() && rows.iter().all(|row| row.ready) {
        ok()
    } else {
        fail()
    }
}

// ---------------------------------------------------------------------
// `hermes send` — pipe text to a configured messaging platform.
//
// Upstream (send_cmd.py) resolves credentials from the profile
// `.env` + config and routes through the gateway's send tool
// (bot-token path for built-in platforms). This build delivers
// directly over each platform's bot HTTP API (the same calls the
// telegram/discord/slack adapters make): Telegram `sendMessage`,
// Discord `POST /channels/{id}/messages`, Slack `chat.postMessage`.
// Tokens come only from the injected [`ProfileSecrets`] snapshot;
// values are never printed. Optional `<PLATFORM>_API_BASE` secrets
// override the API base (enterprise/self-hosted endpoints and the
// loopback test stubs). `MEDIA:<path>` attachments: no rich-media
// send exists for these adapters in this build, so the caption text
// is sent and the skipped attachment is named on stderr; a message
// that is only a MEDIA token is refused by name.
// ---------------------------------------------------------------------

#[derive(Debug)]
struct SendPlatform {
    id: &'static str,
    token_env: &'static str,
    home_env: &'static str,
    base_env: &'static str,
    default_base: &'static str,
    extra_envs: &'static [&'static str],
}

const SEND_PLATFORMS: &[SendPlatform] = &[
    SendPlatform {
        id: "telegram",
        token_env: "TELEGRAM_BOT_TOKEN",
        home_env: "TELEGRAM_HOME_CHANNEL",
        base_env: "TELEGRAM_API_BASE",
        default_base: "https://api.telegram.org",
        extra_envs: &[],
    },
    SendPlatform {
        id: "discord",
        token_env: "DISCORD_BOT_TOKEN",
        home_env: "DISCORD_HOME_CHANNEL",
        base_env: "DISCORD_API_BASE",
        default_base: "https://discord.com/api/v10",
        extra_envs: &[],
    },
    SendPlatform {
        id: "slack",
        token_env: "SLACK_BOT_TOKEN",
        home_env: "SLACK_HOME_CHANNEL",
        base_env: "SLACK_API_BASE",
        default_base: "https://slack.com/api",
        extra_envs: &[],
    },
    SendPlatform {
        id: "whatsapp",
        token_env: "WHATSAPP_BRIDGE_TOKEN",
        home_env: "WHATSAPP_HOME_CHAT",
        base_env: "WHATSAPP_BRIDGE_URL",
        default_base: "http://127.0.0.1:3000",
        extra_envs: &["WHATSAPP_BRIDGE_PORT"],
    },
];

/// Capture only messaging settings for the one-shot send command.
pub(crate) fn load_send_secrets(home: &Path, python_root: Option<&Path>) -> ProfileSecrets {
    let vars = SEND_PLATFORMS
        .iter()
        .flat_map(|platform| {
            [platform.token_env, platform.home_env, platform.base_env]
                .into_iter()
                .chain(platform.extra_envs.iter().copied())
        })
        .filter_map(|key| {
            std::env::var_os(key).map(|value| (key, value.into_string().unwrap_or_default()))
        });
    let snapshot = hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(vars);
    ProfileSecrets::load(&snapshot, home, python_root)
}

fn send_platform(id: &str) -> Option<&'static SendPlatform> {
    SEND_PLATFORMS.iter().find(|p| p.id == id)
}

/// One cached channel row (upstream `channel_directory.json`
/// entry shape: id, name, optional type/guild/thread).
struct ChannelEntry {
    id: String,
    name: String,
    channel_type: Option<String>,
    guild: Option<String>,
}

/// Decoded `<home>/channel_directory.json` platforms map.
struct ChannelDirectory {
    platforms: HashMap<String, Vec<ChannelEntry>>,
}

/// Load the profile's channel directory, if any. A missing,
/// unreadable, or misshapen cache is `None` (the caller falls
/// back to the use-numeric-ID hint); corrupt rows are skipped
/// per-row rather than failing the document.
fn load_channel_directory(home: &Path) -> Option<ChannelDirectory> {
    let bytes = std::fs::read(home.join("channel_directory.json")).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let text: &str = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let doc: Value = serde_json::from_str(text).ok()?;
    let mut platforms = HashMap::new();
    for (name, rows) in doc.get("platforms")?.as_object()? {
        let mut entries = Vec::new();
        if let Some(rows) = rows.as_array() {
            for row in rows {
                let id = row.get("id").and_then(Value::as_str).unwrap_or("").trim();
                let entry_name = row.get("name").and_then(Value::as_str).unwrap_or("").trim();
                if id.is_empty() || entry_name.is_empty() {
                    continue;
                }
                let nonempty = |key: &str| {
                    row.get(key)
                        .and_then(Value::as_str)
                        .filter(|v| !v.trim().is_empty())
                        .map(ToOwned::to_owned)
                };
                entries.push(ChannelEntry {
                    id: id.to_owned(),
                    name: entry_name.to_owned(),
                    channel_type: nonempty("type"),
                    guild: nonempty("guild"),
                });
            }
        }
        platforms.insert(name.clone(), entries);
    }
    Some(ChannelDirectory { platforms })
}

/// Upstream query normalization (`_normalize_channel_query`):
/// strip `#`s, trim, lowercase.
fn normalize_channel_query(value: &str) -> String {
    value.trim_start_matches('#').trim().to_lowercase()
}

/// Human-facing target label (upstream `_channel_target_name`).
fn channel_target_label(platform: &str, entry: &ChannelEntry) -> String {
    if platform == "discord" {
        if entry.guild.is_some() {
            return format!("#{}", entry.name);
        }
        return entry.name.clone();
    }
    match &entry.channel_type {
        Some(channel_type) => format!("{} ({channel_type})", entry.name),
        None => entry.name.clone(),
    }
}

enum ChannelResolution {
    Id(String),
    Unknown,
    Ambiguous(Vec<String>),
}

/// Resolve a `#name` query within one platform's cached rows by
/// normalized name or display label. Unlike upstream first-match
/// wins, multiple rows with different IDs are ambiguous and fail.
fn resolve_channel_name(
    directory: &ChannelDirectory,
    platform: &str,
    query: &str,
) -> ChannelResolution {
    let query = normalize_channel_query(query);
    let mut ids: Vec<String> = directory
        .platforms
        .get(platform)
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .filter(|entry| {
            normalize_channel_query(&entry.name) == query
                || normalize_channel_query(&channel_target_label(platform, entry)) == query
        })
        .map(|entry| entry.id.clone())
        .collect();
    ids.sort();
    ids.dedup();
    match ids.as_slice() {
        [] => ChannelResolution::Unknown,
        [one] => ChannelResolution::Id(one.clone()),
        _ => ChannelResolution::Ambiguous(ids),
    }
}

#[derive(Debug)]
struct SendPlan {
    platform: &'static SendPlatform,
    chat: String,
    thread: Option<String>,
    text: String,
    skipped_media: Vec<String>,
    token: String,
    /// Normalized WhatsApp mention JIDs (empty for other
    /// platforms); resolved once in `run_send`.
    mentions: Vec<String>,
    /// Profile home and config doc, for adapter factories (the
    /// WhatsApp bridge reads both).
    home: PathBuf,
    doc: Value,
}

/// Split `platform[:chat[:thread]]` (upstream send_cmd.py:254-259).
fn parse_send_target(target: &str) -> Result<(String, Option<String>, Option<String>), String> {
    let parts: Vec<&str> = target.split(':').collect();
    let platform = parts
        .first()
        .copied()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if platform.is_empty() {
        return Err("empty platform in target".to_owned());
    }
    if parts.len() > 3 {
        return Err(format!(
            "target '{target}' has too many ':' segments (expected platform[:chat[:thread]])"
        ));
    }
    let seg = |i: usize| {
        parts
            .get(i)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    Ok((platform, seg(1), seg(2)))
}

/// Extract `MEDIA:<path>` tokens and `[[as_document]]` markers from
/// the message text. Returns (caption, skipped_media_paths).
fn extract_media(message: &str) -> (String, Vec<String>) {
    let mut skipped = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    for token in message.split_whitespace() {
        if let Some(path) = token.strip_prefix("MEDIA:") {
            skipped.push(path.to_owned());
        } else if token == "[[as_document]]" {
            // Document-mode marker for a MEDIA attachment; with no
            // rich send it changes nothing and is dropped with its
            // attachment (named in the notice).
        } else {
            kept.push(token.to_owned());
        }
    }
    (kept.join(" "), skipped)
}

fn resolve_send_plan(
    target: &str,
    message: &str,
    home: &Path,
    secrets: &ProfileSecrets,
    mentions: Vec<String>,
) -> Result<SendPlan, (String, bool)> {
    // Err((message, is_usage))
    let (platform_id, chat_seg, thread) = parse_send_target(target).map_err(|e| (e, true))?;
    let Some(platform) = send_platform(&platform_id) else {
        let known: Vec<&str> = SEND_PLATFORMS.iter().map(|p| p.id).collect();
        return Err((
            format!(
                "unknown platform '{platform_id}' for hermes send: known platforms: {}",
                known.join(", ")
            ),
            true,
        ));
    };
    let doc = read_config(home).unwrap_or_else(|_| json!({}));
    if !platform_enabled(&doc, platform.id) {
        return Err((
            format!(
                "platform '{}' is disabled in {} (platforms.{}.enabled is false)",
                platform.id,
                home.join("config.yaml").display(),
                platform.id
            ),
            false,
        ));
    }
    let token = secrets
        .get(platform.token_env)
        .filter(|t| !t.trim().is_empty())
        .map(ToOwned::to_owned);
    // WhatsApp credentials resolve later, in the bridge factory
    // (config, secrets, or the `.bridge-token` file); every other
    // platform needs its token up front.
    let token = match token {
        Some(token) => token,
        None if platform.id == "whatsapp" => String::new(),
        None => {
            return Err((
                format!(
                    "no {} configured for platform '{}' (set it in {} or the environment)",
                    platform.token_env,
                    platform.id,
                    home.join(".env").display()
                ),
                false,
            ));
        }
    };
    let chat = match chat_seg {
        // `#name` resolves within the target platform's cached
        // rows only (a disabled or unsupported platform already
        // failed above, so its entries can never resolve here).
        // The `:thread` segment rides through untouched.
        Some(c) if c.starts_with('#') => match load_channel_directory(home) {
            None => {
                return Err((
                    format!(
                        "unknown chat '{c}' for {}: no channel directory cache at {}; \
                             use the numeric channel id",
                        platform.id,
                        home.join("channel_directory.json").display()
                    ),
                    true,
                ));
            }
            Some(directory) => match resolve_channel_name(&directory, platform.id, &c) {
                ChannelResolution::Id(id) => id,
                ChannelResolution::Unknown => {
                    return Err((
                        format!(
                            "unknown chat '{c}' for {}: no channel directory entry matches; \
                                 use the numeric channel id",
                            platform.id
                        ),
                        true,
                    ));
                }
                ChannelResolution::Ambiguous(ids) => {
                    return Err((
                        format!(
                            "chat name '{c}' for {} is ambiguous (matches {} channels with \
                                 different IDs: {}); use the numeric channel id",
                            platform.id,
                            ids.len(),
                            ids.join(", ")
                        ),
                        true,
                    ));
                }
            },
        },
        Some(c) => c,
        None => secrets
            .get(platform.home_env)
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().to_owned())
            .or_else(|| config_home_chat(&doc, platform.id))
            .ok_or_else(|| {
                (
                    format!(
                        "unknown chat for {}: no chat in target and no home channel configured \
                         (set {} or platforms.{}.home_channel in {})",
                        platform.id,
                        platform.home_env,
                        platform.id,
                        home.join("config.yaml").display()
                    ),
                    true,
                )
            })?,
    };
    let (text, skipped_media) = extract_media(message);
    if text.trim().is_empty() && !skipped_media.is_empty() {
        return Err((
            format!(
                "message contains only MEDIA attachment(s) ({}), and rich media send is not \
                 available for {} in this build; no message was sent",
                skipped_media.join(", "),
                platform.id
            ),
            false,
        ));
    }
    Ok(SendPlan {
        platform,
        chat,
        thread,
        text,
        skipped_media,
        token,
        mentions,
        home: home.to_owned(),
        doc,
    })
}

/// Error-kind string for a `reqwest` failure, identical to the
/// hermes-telegram adapter's mapping (`adapter.rs` `post_once` /
/// `post_multipart_once`). The raw `reqwest` error is never
/// interpolated: its `Display` embeds the request URL, which for
/// Telegram contains the bot token in the path (`/bot<token>/…`)
/// and for any platform may carry userinfo credentials from a
/// configured API base.
fn send_transport_kind(e: &reqwest::Error) -> &'static str {
    if e.is_timeout() {
        "timeout"
    } else if e.is_connect() {
        "connect failure"
    } else if e.is_request() {
        "request failure"
    } else {
        "transport failure"
    }
}

/// Percent-decode `%HH` escapes lossily (test/scrub aid): the decoded
/// form reveals tokens hidden behind percent-encoding.
fn percent_decode_lossy(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn has_percent_escape(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes
        .windows(3)
        .any(|w| w[0] == b'%' && w[1].is_ascii_hexdigit() && w[2].is_ascii_hexdigit())
}

/// Scrub one URL token (`scheme://...` up to a delimiter) whose
/// credential-shaped parts must not survive display:
///
/// - percent-encoded bytes in path/query/fragment (an encoded token
///   or encoded `@`/`:` separators survive a plain substring scrub)
///   ⇒ replace the whole token with `scheme://***`;
/// - a `user:pass@` shape inside the path (proxy credentials echoed
///   in the path, outside the authority) ⇒ `scheme://***`;
/// - userinfo in the authority ⇒ `scheme://***@host...` (existing
///   behaviour, host and path kept);
/// - any query/fragment ⇒ dropped entirely (queries routinely carry
///   credentials and nested URLs), host and path kept.
///
/// URLs with none of these shapes (including a plain `@` in a path
/// segment) pass through unchanged.
fn scrub_url_token(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, after) = rest.split_at(authority_end);
    if has_percent_escape(after) {
        return format!("{scheme}://***");
    }
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let (path, _query) = after.split_at(path_end);
    // `user:pass@` smuggled into a path segment (`/.../user:pass@h/...`).
    if path.split('/').any(|seg| {
        seg.split_once('@')
            .is_some_and(|(before_at, _)| before_at.contains(':'))
    }) {
        return format!("{scheme}://***");
    }
    let host_part = match authority.find('@') {
        Some(at) => format!("***{}", &authority[at..]),
        None => authority.to_owned(),
    };
    format!("{scheme}://{host_part}{path}")
}

/// Defense-in-depth scrub for send error text before display
/// (stderr and JSON alike): remove every occurrence of the
/// configured platform token (regex-free substring replacement),
/// remove percent-encoded forms of it, strip URL userinfo
/// (`scheme://userinfo@host` becomes `scheme://***@host`), and drop
/// credential-shaped URL path/query material generically (see
/// [`scrub_url_token`]). Provider-supplied detail (Telegram
/// `description`, Discord `message`, Slack `error`) passes through
/// here so a server echoing a credential — raw, percent-encoded, or
/// as proxy userinfo in a path/query — cannot leak it.
fn scrub_send_error(text: &str, token: &str) -> String {
    let mut out = if token.is_empty() {
        text.to_owned()
    } else {
        text.replace(token, "***")
    };
    // Generic URL-token scrub.
    let mut search_from = 0;
    while search_from < out.len() {
        let Some(rel) = out[search_from..].find("://") else {
            break;
        };
        let at = search_from + rel;
        let mut scheme_start = at;
        while scheme_start > 0 {
            let prev = out[..scheme_start].chars().next_back().expect("non-empty");
            if prev.is_ascii_alphanumeric() || matches!(prev, '+' | '-' | '.') {
                scheme_start -= prev.len_utf8();
            } else {
                break;
            }
        }
        let token_start = scheme_start;
        let rest_from = at + 3;
        let token_end = out[rest_from..]
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | ']' | '}')
            })
            .map(|i| rest_from + i)
            .unwrap_or(out.len());
        let url = out[token_start..token_end].to_owned();
        let replacement = scrub_url_token(&url);
        if replacement == url {
            search_from = token_end;
            continue;
        }
        out = format!(
            "{}{}{}",
            &out[..token_start],
            replacement,
            &out[token_end..]
        );
        search_from = token_start + 3;
    }
    // Percent-encoded token forms: any whitespace-delimited token
    // whose decoded form contains the configured token is dropped.
    if !token.is_empty() && out.contains('%') {
        out = out
            .split_inclusive(|c: char| c.is_whitespace())
            .map(|piece| {
                let core = piece.trim_end();
                let suffix = &piece[core.len()..];
                if has_percent_escape(core) && percent_decode_lossy(core).contains(token) {
                    format!("***{suffix}")
                } else {
                    piece.to_owned()
                }
            })
            .collect();
    }
    out
}

async fn deliver_send(plan: &SendPlan, secrets: &ProfileSecrets) -> Result<String, String> {
    let base = secrets
        .get(plan.platform.base_env)
        .filter(|b| !b.trim().is_empty())
        .map(|b| b.trim().trim_end_matches('/').to_owned())
        .unwrap_or_else(|| plan.platform.default_base.to_owned());
    let client = reqwest::Client::new();
    match plan.platform.id {
        "telegram" => {
            let mut body = json!({"chat_id": plan.chat, "text": plan.text});
            if let Some(thread) = &plan.thread
                && let Ok(n) = thread.parse::<i64>()
            {
                body["message_thread_id"] = json!(n);
            }
            let url = format!("{base}/bot{}/sendMessage", plan.token);
            let resp = client.post(&url).json(&body).send().await.map_err(|e| {
                format!("telegram send request failed: {}", send_transport_kind(&e))
            })?;
            let status = resp.status();
            let value: Value = resp.json().await.map_err(|e| {
                format!(
                    "telegram send response unreadable: {}",
                    send_transport_kind(&e)
                )
            })?;
            if !status.is_success() || value.get("ok").and_then(Value::as_bool) != Some(true) {
                let desc = value
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown telegram error");
                return Err(scrub_send_error(
                    &format!("telegram send failed ({status}): {desc}"),
                    &plan.token,
                ));
            }
            Ok(value
                .get("result")
                .and_then(|r| r.get("message_id"))
                .map(|v| v.to_string())
                .unwrap_or_else(|| "unknown".to_owned()))
        }
        "discord" => {
            let url = format!("{base}/channels/{}/messages", plan.chat);
            let resp = client
                .post(&url)
                .header("Authorization", format!("Bot {}", plan.token))
                .header("Content-Type", "application/json")
                .json(&json!({"content": plan.text}))
                .send()
                .await
                .map_err(|e| format!("discord send request failed: {}", send_transport_kind(&e)))?;
            let status = resp.status();
            let value: Value = resp.json().await.map_err(|e| {
                format!(
                    "discord send response unreadable: {}",
                    send_transport_kind(&e)
                )
            })?;
            if !status.is_success() {
                let msg = value
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown discord error");
                return Err(scrub_send_error(
                    &format!("discord send failed ({status}): {msg}"),
                    &plan.token,
                ));
            }
            Ok(value
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned())
        }
        "slack" => {
            let mut body = json!({"channel": plan.chat, "text": plan.text});
            if let Some(thread) = &plan.thread {
                body["thread_ts"] = json!(thread);
            }
            let url = format!("{base}/chat.postMessage");
            let resp = client
                .post(&url)
                .header("Authorization", format!("Bearer {}", plan.token))
                .json(&body)
                .send()
                .await
                .map_err(|e| format!("slack send request failed: {}", send_transport_kind(&e)))?;
            let status = resp.status();
            let value: Value = resp.json().await.map_err(|e| {
                format!(
                    "slack send response unreadable: {}",
                    send_transport_kind(&e)
                )
            })?;
            if !status.is_success() || value.get("ok").and_then(Value::as_bool) != Some(true) {
                let err = value
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown slack error");
                return Err(scrub_send_error(
                    &format!("slack send failed ({status}): {err}"),
                    &plan.token,
                ));
            }
            Ok(value
                .get("ts")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned())
        }
        "whatsapp" => {
            let transport = hermes_platforms::transport::ReqwestTransport::new()
                .map_err(|e| format!("whatsapp send failed: cannot build HTTP transport: {e}"))?;
            let secret = |key: &str| secrets.get(key).map(str::to_owned);
            let adapter = hermes_platforms::whatsapp::WhatsAppConfig::from_profile(
                &plan.home,
                &plan.doc,
                &secret,
                std::sync::Arc::new(transport),
            )
            .map_err(|e| format!("whatsapp send failed: {e}; nothing was sent"))?;
            let msg = hermes_gateway::OutboundMessage {
                chat_id: plan.chat.clone(),
                text: plan.text.clone(),
                reply_to: plan.thread.clone(),
            };
            adapter
                .send_with_mentions(&msg, &plan.mentions)
                .await
                .map_err(|e| scrub_send_error(&format!("whatsapp send failed: {e}"), &plan.token))
        }
        other => Err(format!("unknown platform '{other}'")),
    }
}

fn send_list(
    home: &Path,
    secrets: &ProfileSecrets,
    filter: Option<&str>,
    as_json: bool,
) -> ExitCode {
    let doc = read_config(home).unwrap_or_else(|_| json!({}));
    // Same directory `--dry-run` and send resolve against.
    let directory = load_channel_directory(home);
    let mut platforms = BTreeMap::new();
    for p in SEND_PLATFORMS {
        if let Some(f) = filter
            && !p.id.eq_ignore_ascii_case(f.trim())
        {
            continue;
        }
        let configured = secrets
            .get(p.token_env)
            .is_some_and(|t| !t.trim().is_empty());
        let home_set = secrets
            .get(p.home_env)
            .is_some_and(|v| !v.trim().is_empty())
            || config_home_chat(&doc, p.id).is_some();
        let enabled = platform_enabled(&doc, p.id);
        // Directory entries for a disabled platform are rejected
        // (unsupported platforms never reach this loop).
        let channels: Vec<Value> = if enabled {
            directory
                .as_ref()
                .and_then(|dir| dir.platforms.get(p.id))
                .map(Vec::as_slice)
                .unwrap_or(&[])
                .iter()
                .map(|entry| {
                    json!({
                        "id": entry.id,
                        "name": entry.name,
                        "label": channel_target_label(p.id, entry),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        platforms.insert(
            p.id.to_owned(),
            json!({
                "configured": configured,
                "home_channel_set": home_set,
                "enabled": enabled,
                "credential_env": p.token_env,
                "home_env": p.home_env,
                "channels": channels,
            }),
        );
    }
    if let Some(f) = filter
        && platforms.is_empty()
    {
        let known: Vec<&str> = SEND_PLATFORMS.iter().map(|p| p.id).collect();
        eprintln!(
            "hermes send: no targets found for platform '{f}'. Known: {}",
            known.join(", ")
        );
        return fail();
    }
    if as_json {
        println!("{}", json!({"platforms": platforms}));
        return ok();
    }
    if platforms.is_empty() {
        println!("No messaging platforms configured (telegram/discord/slack bot tokens).");
        return ok();
    }
    for (id, info) in &platforms {
        let configured = info
            .get("configured")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let home_set = info
            .get("home_channel_set")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        println!(
            "{id}: {} (credential {}, home channel {})",
            if info
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                "enabled"
            } else {
                "disabled"
            },
            if configured { "set" } else { "missing" },
            if home_set { "set" } else { "unset" },
        );
        if let Some(channels) = info.get("channels").and_then(Value::as_array) {
            for channel in channels {
                let label = channel.get("label").and_then(Value::as_str).unwrap_or("?");
                let channel_id = channel.get("id").and_then(Value::as_str).unwrap_or("?");
                println!("  {label} -> {channel_id}");
            }
        }
    }
    ok()
}

async fn run_send(args: &[String], home: &Path, secrets: &ProfileSecrets) -> ExitCode {
    let mut to: Option<String> = None;
    let mut file: Option<String> = None;
    let mut subject: Option<String> = None;
    let mut mentions: Vec<String> = Vec::new();
    let mut list_targets = false;
    let mut quiet = false;
    let mut as_json = false;
    let mut dry_run = false;
    let mut message_words: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let take_value = |i: &mut usize, flag: &str| -> Option<String> {
            let v = args.get(*i + 1).cloned();
            if v.is_some() {
                *i += 1;
            } else {
                eprintln!("hermes send: {flag} needs a value");
            }
            v
        };
        match arg {
            "--" => {
                message_words.extend(args[i + 1..].iter().cloned());
                break;
            }
            "-t" | "--to" => match take_value(&mut i, arg) {
                Some(v) => to = Some(v),
                None => return usage(),
            },
            "-f" | "--file" => match take_value(&mut i, arg) {
                Some(v) => file = Some(v),
                None => return usage(),
            },
            "-s" | "--subject" => match take_value(&mut i, arg) {
                Some(v) => subject = Some(v),
                None => return usage(),
            },
            "--mention" => match take_value(&mut i, arg) {
                Some(v) => mentions.push(v),
                None => return usage(),
            },
            "-l" | "--list" => list_targets = true,
            "-q" | "--quiet" => quiet = true,
            "--json" => as_json = true,
            "--dry-run" => dry_run = true,
            other if other.starts_with("--to=") => to = Some(other[5..].to_owned()),
            other if other.starts_with("--file=") => file = Some(other[7..].to_owned()),
            other if other.starts_with("--subject=") => subject = Some(other[10..].to_owned()),
            other if other.starts_with("--") => {
                eprintln!("hermes send: unknown flag {other}");
                return usage();
            }
            other => message_words.push(other.to_owned()),
        }
        i += 1;
    }

    if list_targets {
        // `hermes send --list telegram`: the platform rides the
        // message positional (upstream send_cmd.py:203-206).
        let filter = message_words.first().map(String::as_str);
        return send_list(home, secrets, filter, as_json);
    }
    let Some(target) = to.filter(|t| !t.trim().is_empty()) else {
        eprintln!(
            "hermes send: --to PLATFORM[:chat[:thread]] is required\n\
             Examples:\n  hermes send --to telegram \"hello\"\n  \
             hermes send --to discord:123456789 --file report.md\n  \
             hermes send --list      # list available targets"
        );
        return usage();
    };
    // Mentions are WhatsApp-only and validated before anything
    // else runs (upstream send_cmd.py:216-224).
    let mentions = if mentions.is_empty() {
        Vec::new()
    } else {
        let platform_id = target
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if platform_id != "whatsapp" {
            eprintln!("hermes send: --mention is only supported for WhatsApp targets.");
            return usage();
        }
        let invalid = hermes_platforms::whatsapp::invalid_whatsapp_mentions(&mentions);
        if !invalid.is_empty() {
            eprintln!(
                "hermes send: invalid --mention value(s): {}. Use a phone number or participant JID.",
                invalid.join(", ")
            );
            return usage();
        }
        hermes_platforms::whatsapp::normalize_outbound_mentions(&mentions)
    };
    // Message body: positional words, then --file, then piped stdin.
    let positional = if message_words.is_empty() {
        None
    } else {
        Some(message_words.join(" "))
    };
    let body: Option<String> = match (positional, &file) {
        (Some(text), _) => Some(text),
        (None, Some(path)) if path == "-" => {
            use std::io::Read;
            let mut buf = String::new();
            match std::io::stdin().read_to_string(&mut buf) {
                Ok(_) => Some(buf),
                Err(e) => {
                    eprintln!("hermes send: cannot read stdin: {e}");
                    return usage();
                }
            }
        }
        (None, Some(path)) => match std::fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("hermes send: cannot read {path}: {e}");
                return usage();
            }
        },
        (None, None) => {
            if !std::io::stdin().is_terminal() {
                use std::io::Read;
                let mut buf = String::new();
                match std::io::stdin().read_to_string(&mut buf) {
                    Ok(_) => Some(buf),
                    Err(e) => {
                        eprintln!("hermes send: cannot read stdin: {e}");
                        return usage();
                    }
                }
            } else {
                None
            }
        }
    };
    let Some(mut message) = body.filter(|b| !b.trim().is_empty()) else {
        eprintln!(
            "hermes send: no message provided. Pass text as a positional argument, \
             use --file PATH, or pipe data via stdin."
        );
        return usage();
    };
    if let Some(subject) = &subject {
        message = format!("{subject}\n\n{}", message.trim_start());
    }

    let plan = match resolve_send_plan(&target, &message, home, secrets, mentions) {
        Ok(plan) => plan,
        Err((msg, is_usage)) => {
            eprintln!("hermes send: {msg}");
            return if is_usage { usage() } else { fail() };
        }
    };
    if !plan.skipped_media.is_empty() {
        eprintln!(
            "hermes send: warning: MEDIA attachment(s) {} not sent: rich media send is not \
             available for {} in this build (caption text only).",
            plan.skipped_media.join(", "),
            plan.platform.id
        );
    }
    if dry_run {
        let mut payload = json!({
            "dry_run": true,
            "platform": plan.platform.id,
            "chat_id": plan.chat,
            "thread_id": plan.thread,
            "text": plan.text,
            "skipped_media": plan.skipped_media,
        });
        if !plan.mentions.is_empty() {
            payload["mentions"] = json!(plan.mentions);
        }
        if as_json {
            println!("{payload}");
        } else if !quiet {
            println!(
                "would send to {}:{}: {}",
                plan.platform.id,
                plan.chat,
                plan.text.chars().take(120).collect::<String>()
            );
            if !plan.mentions.is_empty() {
                println!("mentions: {}", plan.mentions.join(", "));
            }
        }
        return ok();
    }
    match deliver_send(&plan, secrets).await {
        Ok(receipt) => {
            if as_json {
                println!(
                    "{}",
                    json!({
                        "success": true,
                        "platform": plan.platform.id,
                        "chat_id": plan.chat,
                        "receipt": receipt,
                    })
                );
            } else if !quiet {
                println!(
                    "sent {}:{} (receipt {receipt})",
                    plan.platform.id, plan.chat
                );
            }
            ok()
        }
        Err(e) => {
            // Defense in depth at the display boundary: applies to
            // both stderr and JSON mode output.
            let e = scrub_send_error(&e, &plan.token);
            if as_json {
                println!("{}", json!({"error": e}));
            } else {
                eprintln!("hermes send: {e}");
            }
            fail()
        }
    }
}

// ---------------------------------------------------------------------
// `hermes worktree` — git worktree audit/create/remove/prune.
//
// Upstream (subcommands/worktree.py, worktree_cmd.py) exposes
// list/prune/restore over the repo's `.worktrees/` trees with an
// archive sweep. This build implements the git-native core those
// verbs rest on: `list` (`git worktree list --porcelain`),
// `create`/`remove` (real `git worktree add/remove`) for trees
// under the profile's `worktrees/` dir, and `prune` (`git worktree
// prune` stale registrations). The upstream archive/restore sweep
// and merged-branch reclaim are not ported and refuse by name.
// All git calls use argument vectors; names are validated so no
// tree path can escape the profile worktrees root.
// ---------------------------------------------------------------------

fn git_run(repo: &Path, argv: &[&str]) -> Result<String, String> {
    let out = std::process::Command::new("git")
        .args(["-C", &repo.to_string_lossy()])
        .args(argv)
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        Err(if err.is_empty() {
            format!("git {} failed ({})", argv.join(" "), out.status)
        } else {
            err
        })
    }
}

fn git_toplevel(start: &Path) -> Result<PathBuf, String> {
    let text = git_run(start, &["rev-parse", "--show-toplevel"])?;
    let root = text.trim();
    if root.is_empty() {
        return Err(format!(
            "{} is not inside a git repository",
            start.display()
        ));
    }
    Ok(PathBuf::from(root))
}

fn validate_worktree_name(name: &str) -> Result<(), String> {
    let ok_first = name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());
    let ok_chars = name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !ok_first || !ok_chars || name.contains("..") || name.len() > 64 {
        return Err(format!(
            "invalid worktree name '{name}': use 1-64 chars of [A-Za-z0-9._-], \
             starting alphanumeric, with no '..' (paths cannot escape the worktrees directory)"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct WorktreeInfo {
    path: String,
    head: Option<String>,
    branch: Option<String>,
    detached: bool,
    bare: bool,
    locked: bool,
    prunable: bool,
}

fn git_worktree_list(repo_root: &Path) -> Result<Vec<WorktreeInfo>, String> {
    let text = git_run(repo_root, &["worktree", "list", "--porcelain"])?;
    let mut out = Vec::new();
    let mut cur: Option<WorktreeInfo> = None;
    for line in text.lines() {
        if let Some(path) = line.strip_prefix("worktree ") {
            if let Some(done) = cur.take() {
                out.push(done);
            }
            cur = Some(WorktreeInfo {
                path: path.trim().to_owned(),
                head: None,
                branch: None,
                detached: false,
                bare: false,
                locked: false,
                prunable: false,
            });
        } else if let Some(info) = cur.as_mut() {
            if let Some(h) = line.strip_prefix("HEAD ") {
                info.head = Some(h.trim().to_owned());
            } else if let Some(b) = line.strip_prefix("branch ") {
                info.branch = Some(b.trim().to_owned());
            } else if line == "detached" {
                info.detached = true;
            } else if line == "bare" {
                info.bare = true;
            } else if line.starts_with("locked") {
                info.locked = true;
            } else if line.starts_with("prunable") {
                info.prunable = true;
            }
        }
    }
    if let Some(done) = cur.take() {
        out.push(done);
    }
    Ok(out)
}

struct RepoFlag {
    repo: Option<PathBuf>,
    json: bool,
    dry_run: bool,
    force: bool,
    older_than: Option<String>,
    trees_only: bool,
    branches_only: bool,
    branch: Option<String>,
    base: Option<String>,
    path_override: Option<PathBuf>,
    positional: Vec<String>,
}

fn parse_worktree_flags(rest: &[String]) -> Result<RepoFlag, String> {
    let mut f = RepoFlag {
        repo: None,
        json: false,
        dry_run: false,
        force: false,
        older_than: None,
        trees_only: false,
        branches_only: false,
        branch: None,
        base: None,
        path_override: None,
        positional: Vec::new(),
    };
    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        let take = |i: &mut usize, flag: &str| -> Result<String, String> {
            let v = rest
                .get(*i + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))?;
            *i += 1;
            Ok(v)
        };
        match arg {
            "--json" => f.json = true,
            "--dry-run" | "-n" => f.dry_run = true,
            "--force" => f.force = true,
            "--trees-only" => f.trees_only = true,
            "--branches-only" => f.branches_only = true,
            "--repo" => f.repo = Some(PathBuf::from(take(&mut i, arg)?)),
            "--older-than" => f.older_than = Some(take(&mut i, arg)?),
            "--branch" => f.branch = Some(take(&mut i, arg)?),
            "--base" => f.base = Some(take(&mut i, arg)?),
            "--path" => f.path_override = Some(PathBuf::from(take(&mut i, arg)?)),
            other if other.starts_with("--repo=") => f.repo = Some(PathBuf::from(&other[7..])),
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => f.positional.push(other.to_owned()),
        }
        i += 1;
    }
    Ok(f)
}

fn resolve_repo(flags: &RepoFlag) -> Result<PathBuf, String> {
    let start = match &flags.repo {
        Some(p) => p.clone(),
        None => {
            std::env::current_dir().map_err(|e| format!("cannot read current directory: {e}"))?
        }
    };
    git_toplevel(&start)
}

fn run_worktree(args: &[String], home: &Path) -> ExitCode {
    let (sub, rest): (String, &[String]) = match args.first() {
        None => ("list".to_owned(), &[]),
        Some(s) => (s.to_ascii_lowercase(), &args[1..]),
    };
    let flags = match parse_worktree_flags(rest) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("hermes worktree {sub}: {e}. Nothing was changed.");
            return fail();
        }
    };
    match sub.as_str() {
        "" | "list" | "ls" | "audit" => worktree_list(&flags),
        "create" | "add" => worktree_create(&flags, home),
        "remove" | "rm" => worktree_remove(&flags, home),
        "prune" => worktree_prune(&flags),
        "restore" => worktree_restore(&flags),
        other => {
            eprintln!("Unknown worktree action: {other}");
            fail()
        }
    }
}

fn worktree_restore(flags: &RepoFlag) -> ExitCode {
    let Some(name) = flags.positional.first() else {
        eprintln!("Usage: hermes worktree restore <name> [--path DIR]");
        return fail();
    };
    let root = match resolve_repo(flags) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e} (or pass --repo <path>). Nothing was changed.");
            return fail();
        }
    };
    match crate::worktree_archive::restore_archive(&root, name, flags.path_override.as_deref()) {
        Ok(restored) => {
            println!(
                "✓ Restored {} → {}",
                restored.ref_name,
                restored.target.display()
            );
            if restored.detached {
                let head12: String = restored.head.chars().take(12).collect();
                println!(
                    "  Detached at {head12} (branch {} moved or is checked out elsewhere); \
                     create a branch with `git switch -c <name>`.",
                    restored.branch.as_deref().unwrap_or("-")
                );
            } else {
                println!("  Branch: {}", restored.branch.as_deref().unwrap_or("-"));
            }
            for item in &restored.omitted {
                println!(
                    "  Not captured (over the size cap): {} ({} MB)",
                    item.path,
                    item.bytes / 1024 / 1024
                );
            }
            ok()
        }
        Err(e) => {
            eprintln!("hermes worktree restore: {e}");
            fail()
        }
    }
}

fn worktree_list(flags: &RepoFlag) -> ExitCode {
    if let Some(days) = &flags.older_than
        && days.parse::<f64>().map(|d| d < 0.0).unwrap_or(true)
    {
        eprintln!("hermes worktree list: --older-than must be a non-negative number of days.");
        return fail();
    }
    let root = match resolve_repo(flags) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e} (or pass --repo <path>).");
            return fail();
        }
    };
    let trees = match git_worktree_list(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("hermes worktree list: {e}");
            return fail();
        }
    };
    if flags.json {
        println!(
            "{}",
            json!({
                "repo": root.display().to_string(),
                "trees": trees.iter().map(|t| json!({
                    "path": t.path,
                    "head": t.head,
                    "branch": t.branch,
                    "detached": t.detached,
                    "bare": t.bare,
                    "locked": t.locked,
                    "prunable": t.prunable,
                })).collect::<Vec<_>>(),
            })
        );
        return ok();
    }
    if trees.is_empty() {
        println!("No worktrees registered for {}.", root.display());
        return ok();
    }
    for t in &trees {
        let state = if t.prunable {
            "prunable (stale registration)"
        } else if t.locked {
            "locked"
        } else if t.bare {
            "bare"
        } else if t.detached {
            "detached"
        } else {
            "ok"
        };
        let branch = t.branch.as_deref().unwrap_or("-");
        let head = t
            .head
            .as_deref()
            .map(|h| &h[..h.len().min(12)])
            .unwrap_or("-");
        println!("{}  [{}]  {}  {}", t.path, branch, head, state);
    }
    ok()
}

fn worktrees_root(home: &Path) -> PathBuf {
    home.join("worktrees")
}

fn worktree_create(flags: &RepoFlag, home: &Path) -> ExitCode {
    let Some(name) = flags.positional.first() else {
        eprintln!(
            "Usage: hermes worktree create <name> [--branch <branch>] [--base <ref>] [--repo <path>]"
        );
        return fail();
    };
    if let Err(e) = validate_worktree_name(name) {
        eprintln!("hermes worktree create: {e}. Nothing was changed.");
        return fail();
    }
    let root = match resolve_repo(flags) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e} (or pass --repo <path>). Nothing was changed.");
            return fail();
        }
    };
    let target = worktrees_root(home).join(name);
    if target.exists() {
        eprintln!(
            "hermes worktree create: {} already exists. Nothing was changed.",
            target.display()
        );
        return fail();
    }
    if let Some(parent) = target.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!(
            "hermes worktree create: cannot create {}: {e}",
            parent.display()
        );
        return fail();
    }
    let branch = flags.branch.clone().unwrap_or_else(|| name.clone());
    // Reuse the branch when it already exists; otherwise create it
    // (optionally at --base). `git worktree add` decides nothing —
    // the argv is explicit either way.
    let branch_exists = git_run(
        &root,
        &["rev-parse", "--verify", &format!("refs/heads/{branch}")],
    )
    .is_ok();
    let target_s = target.to_string_lossy().into_owned();
    let mut argv: Vec<String> = vec!["worktree".into(), "add".into()];
    if !branch_exists {
        argv.push("-b".into());
        argv.push(branch.clone());
    }
    argv.push(target_s);
    if branch_exists {
        argv.push(branch.clone());
    } else if let Some(base) = &flags.base {
        argv.push(base.clone());
    }
    let argv_ref: Vec<&str> = argv.iter().map(String::as_str).collect();
    match git_run(&root, &argv_ref) {
        Ok(_) => {
            println!(
                "Created worktree {name} at {} (branch {branch})",
                target.display()
            );
            ok()
        }
        Err(e) => {
            eprintln!("hermes worktree create: {e}");
            fail()
        }
    }
}

fn worktree_remove(flags: &RepoFlag, home: &Path) -> ExitCode {
    let Some(name) = flags.positional.first() else {
        eprintln!("Usage: hermes worktree remove <name> [--force] [--repo <path>]");
        return fail();
    };
    if let Err(e) = validate_worktree_name(name) {
        eprintln!("hermes worktree remove: {e}. Nothing was changed.");
        return fail();
    }
    let root = match resolve_repo(flags) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e} (or pass --repo <path>). Nothing was changed.");
            return fail();
        }
    };
    let target = worktrees_root(home).join(name);
    let registered = git_worktree_list(&root)
        .map(|trees| {
            trees.iter().any(|t| {
                Path::new(&t.path) == target.as_path() || t.path == target.to_string_lossy()
            })
        })
        .unwrap_or(false);
    if !registered {
        eprintln!(
            "hermes worktree remove: no registered worktree at {} for {} (trees outside the \
             profile worktrees directory are never removed by name). Nothing was changed.",
            target.display(),
            root.display()
        );
        return fail();
    }
    let target_s = target.to_string_lossy().into_owned();
    let mut argv: Vec<&str> = vec!["worktree", "remove"];
    if flags.force {
        argv.push("--force");
    }
    argv.push(&target_s);
    match git_run(&root, &argv) {
        Ok(_) => {
            println!("Removed worktree {name} at {}", target.display());
            ok()
        }
        Err(e) => {
            eprintln!(
                "hermes worktree remove: {e} (retry with --force only if the tree is disposable)."
            );
            fail()
        }
    }
}

/// Branches never considered for deletion, in any mode
/// (upstream `_PROTECTED_BRANCHES`).
const PRUNE_PROTECTED_BRANCHES: &[&str] = &["main", "master", "develop", "dev", "trunk"];

/// Bounded cherry probe: a branch this far ahead of upstream is
/// a stale-base lane, not merged scratch (upstream
/// `_MAX_CHERRY_AHEAD`).
const PRUNE_MAX_CHERRY_AHEAD: u64 = 50;

/// Remote trunk candidates merged work is judged against, in
/// order (upstream `_REMOTE_TRUNK_CANDIDATES`).
const PRUNE_REMOTE_TRUNK: &[&str] = &["origin/HEAD", "origin/main", "origin/master"];

/// Local trunk candidates for repos with no remote-tracking refs
/// (upstream `_LOCAL_TRUNK_CANDIDATES`).
const PRUNE_LOCAL_TRUNK: &[&str] = &["main", "master"];

/// Read-only branch audit data shared by the tree sweep (which
/// ignores one tree's own checkout) and the branch pass.
struct BranchAudit {
    upstream: Option<String>,
    merged_upstream: std::collections::HashSet<String>,
    merged_head: std::collections::HashSet<String>,
    /// branch -> checking worktree path.
    active: std::collections::HashMap<String, String>,
    branches: Vec<String>,
}

/// One tree's sweep decision: the plan in dry-run, the outcome
/// live (upstream `worktree_sweep.Decision`, scoped to this
/// pruner's vocabulary).
struct SweepDecision {
    name: String,
    path: String,
    branch: Option<String>,
    /// remove | prune-registration | keep.
    action: String,
    reason: String,
    age_hours: Option<f64>,
    archive_ref: Option<String>,
    /// Plan-time untracked set, for the pre-removal reread.
    untracked: Vec<String>,
}

impl SweepDecision {
    fn keep(
        name: String,
        path: String,
        branch: Option<String>,
        reason: String,
        age_hours: Option<f64>,
    ) -> Self {
        SweepDecision {
            name,
            path,
            branch,
            action: "keep".to_owned(),
            reason,
            age_hours,
            archive_ref: None,
            untracked: Vec::new(),
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "path": self.path,
            "branch": self.branch,
            "action": self.action,
            "reason": self.reason,
            "age_hours": self.age_hours,
            "archive_ref": self.archive_ref,
        })
    }
}

/// Ref merged work is judged against: remote trunk, or the local
/// trunk when the repo has no remote-tracking refs at all. None
/// means nothing to compare against, so every consumer preserves
/// (upstream `_worktree_merge_base_ref`).
fn prune_merge_base_ref(root: &Path) -> Option<String> {
    for cand in PRUNE_REMOTE_TRUNK {
        if git_run(root, &["rev-parse", "--verify", "--quiet", cand]).is_ok() {
            return Some(cand.to_string());
        }
    }
    match git_run(
        root,
        &["for-each-ref", "--format=%(refname)", "refs/remotes"],
    ) {
        Ok(out) if out.trim().is_empty() => prune_local_trunk(root),
        _ => None,
    }
}

/// Local trunk of a repo with no remote-tracking refs: main or
/// master, else the branch checked out in the main worktree
/// (upstream `_worktree_local_trunk`).
fn prune_local_trunk(root: &Path) -> Option<String> {
    for name in PRUNE_LOCAL_TRUNK {
        if git_run(
            root,
            &[
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("refs/heads/{name}"),
            ],
        )
        .is_ok()
        {
            return Some(name.to_string());
        }
    }
    // The main worktree is listed first.
    git_worktree_list(root).ok().and_then(|trees| {
        trees.first().and_then(|t| {
            t.branch
                .as_deref()
                .and_then(|b| b.strip_prefix("refs/heads/"))
                .map(str::to_owned)
        })
    })
}

/// Read-only branch audit: every local branch, the merged sets,
/// and the checked-out map. Degrades to keep-all on any read
/// failure (upstream `audit_branches` fails safe the same way).
fn audit_branches(root: &Path) -> BranchAudit {
    let empty = || BranchAudit {
        upstream: None,
        merged_upstream: std::collections::HashSet::new(),
        merged_head: std::collections::HashSet::new(),
        active: std::collections::HashMap::new(),
        branches: Vec::new(),
    };
    let branches: Vec<String> = match git_run(root, &["branch", "--format=%(refname:short)"]) {
        Ok(out) => out
            .lines()
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty())
            .collect(),
        Err(_) => return empty(),
    };
    let mut active = std::collections::HashMap::new();
    if let Ok(trees) = git_worktree_list(root) {
        for tree in trees {
            if let Some(branch) = tree
                .branch
                .as_deref()
                .and_then(|b| b.strip_prefix("refs/heads/"))
            {
                active.entry(branch.to_owned()).or_insert(tree.path);
            }
        }
    }
    let upstream = prune_merge_base_ref(root);
    let mut merged_upstream = std::collections::HashSet::new();
    if let Some(base) = upstream.as_deref()
        && let Ok(out) = git_run(
            root,
            &["branch", "--merged", base, "--format=%(refname:short)"],
        )
    {
        merged_upstream.extend(
            out.lines()
                .map(|l| l.trim().to_owned())
                .filter(|l| !l.is_empty()),
        );
    }
    let mut merged_head = std::collections::HashSet::new();
    if let Ok(out) = git_run(
        root,
        &["branch", "--merged", "HEAD", "--format=%(refname:short)"],
    ) {
        merged_head.extend(
            out.lines()
                .map(|l| l.trim().to_owned())
                .filter(|l| !l.is_empty()),
        );
    }
    BranchAudit {
        upstream,
        merged_upstream,
        merged_head,
        active,
        branches,
    }
}

/// (delete|keep, reason) for one branch. `ignore_path` excludes
/// one tree's own checkout, for the sweep gate: a tree's branch
/// is always checked out in the tree itself, so only a checkout
/// elsewhere (or protection, or unmerged commits) keeps it.
/// Delete verdicts are exactly what non-forced `git branch -d`
/// accepts: merged into the upstream base AND into this
/// checkout. Patch-equivalent (rebased) branches stay keep:
/// upstream deletes them with `-D`, but this pruner never
/// forces, so git could not verify them — they are named for
/// explicit removal instead.
fn branch_verdict(
    audit: &BranchAudit,
    root: &Path,
    branch: &str,
    ignore_path: Option<&str>,
) -> (&'static str, String) {
    let protected = PRUNE_PROTECTED_BRANCHES.contains(&branch);
    let active_elsewhere = audit
        .active
        .get(branch)
        .is_some_and(|at| Some(at.as_str()) != ignore_path);
    if protected || audit.active.contains_key(branch) && ignore_path.is_none() {
        return ("keep", "protected or checked out".to_owned());
    }
    if protected {
        return ("keep", "protected branch".to_owned());
    }
    if active_elsewhere {
        return ("keep", "checked out in another worktree".to_owned());
    }
    let Some(upstream) = audit.upstream.as_deref() else {
        return (
            "keep",
            "no merge baseline (no remote trunk or local trunk)".to_owned(),
        );
    };
    let ahead: Option<u64> = git_run(
        root,
        &["rev-list", "--count", &format!("{upstream}..{branch}")],
    )
    .ok()
    .and_then(|out| out.trim().parse().ok());
    let Some(ahead) = ahead else {
        return (
            "keep",
            "could not count commits ahead of upstream".to_owned(),
        );
    };
    let merged_up = audit.merged_upstream.contains(branch) || ahead == 0;
    if !merged_up {
        if ahead > PRUNE_MAX_CHERRY_AHEAD {
            return ("keep", format!("{ahead} commits ahead (stale-base lane)"));
        }
        match git_run(root, &["cherry", upstream, branch]) {
            Ok(out) => {
                let lines: Vec<&str> = out
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect();
                if !lines.is_empty() && lines.iter().all(|l| l.starts_with('-')) {
                    return (
                        "keep",
                        "all commits patch-equivalent upstream (rebased); remove explicitly"
                            .to_owned(),
                    );
                }
                let unique = lines.iter().filter(|l| l.starts_with('+')).count();
                return ("keep", format!("{unique} unique commit(s) not upstream"));
            }
            Err(_) => return ("keep", "could not verify (git cherry failed)".to_owned()),
        }
    }
    if !audit.merged_head.contains(branch) {
        return (
            "keep",
            format!("fully merged into {upstream} but not into this checkout"),
        );
    }
    if ahead == 0 && !audit.merged_upstream.contains(branch) {
        return ("delete", format!("no commits beyond {upstream}"));
    }
    ("delete", format!("fully merged into {upstream}"))
}

/// (tracked_dirty, untracked): tracked changes are real work,
/// untracked files are archivable (upstream `_dirty_split`).
/// Any failure counts as tracked dirt (fail safe).
fn worktree_dirty_split(path: &Path) -> (bool, Vec<String>) {
    let out = match git_run(path, &["status", "--porcelain", "--untracked-files=normal"]) {
        Ok(out) => out,
        Err(_) => return (true, Vec::new()),
    };
    let mut untracked = Vec::new();
    let mut tracked = false;
    for line in out.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with("??") {
            untracked.push(line.get(3..).unwrap_or("").trim().to_owned());
        } else {
            tracked = true;
        }
    }
    (tracked, untracked)
}

/// Skip-worktree / assume-unchanged edits `git status` trusts
/// (upstream `hidden_index_edits`): anything but a plain cached
/// `H` tag counts as hidden work. Fails safe toward true.
fn worktree_hidden_edits(path: &Path) -> bool {
    match git_run(path, &["ls-files", "-v"]) {
        Ok(out) => out.lines().any(|l| !l.starts_with('H')),
        Err(_) => true,
    }
}

/// Kanban task trees are owned by kanban gc, never touched
/// (upstream `_KANBAN_RE` on the directory name).
fn is_kanban_tree(path: &str) -> bool {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            name.len() > 2
                && name.starts_with("t_")
                && name[2..]
                    .chars()
                    .all(|c| matches!(c, '0'..='9' | 'a'..='f'))
        })
}

/// The main checkout (a linked tree carries a `.git` file, the
/// main checkout a `.git` directory) is never a sweep
/// candidate.
fn is_main_checkout(path: &Path) -> bool {
    path.join(".git").is_dir()
}

/// Read-only sweep plan over every registered linked worktree
/// except the main checkout: missing registrations to prune,
/// keep verdicts with reasons, and snapshot-then-remove
/// candidates. `older_than_days` only restricts: a young
/// candidate is kept, never widened.
fn plan_tree_sweep(
    root: &Path,
    audit: &BranchAudit,
    older_than_days: Option<f64>,
) -> Vec<SweepDecision> {
    let trees = git_worktree_list(root).unwrap_or_default();
    let mut decisions = Vec::new();
    for tree in trees {
        if tree.bare {
            continue;
        }
        let path = PathBuf::from(&tree.path);
        if is_main_checkout(&path) {
            continue;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| tree.path.clone());
        let branch = tree
            .branch
            .as_deref()
            .and_then(|b| b.strip_prefix("refs/heads/"))
            .map(str::to_owned);
        let age_hours = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| std::time::SystemTime::now().duration_since(t).ok())
            .map(|d| d.as_secs_f64() / 3600.0);
        let mut keep = |reason: String| {
            decisions.push(SweepDecision::keep(
                name.clone(),
                tree.path.clone(),
                branch.clone(),
                reason,
                age_hours,
            ));
        };
        if !path.exists() {
            if tree.locked {
                keep("registered but missing (locked; prune explicitly)".to_owned());
            } else {
                decisions.push(SweepDecision {
                    name: name.clone(),
                    path: tree.path.clone(),
                    branch: branch.clone(),
                    action: "prune-registration".to_owned(),
                    reason: "directory missing".to_owned(),
                    age_hours: None,
                    archive_ref: None,
                    untracked: Vec::new(),
                });
            }
            continue;
        }
        if is_kanban_tree(&tree.path) {
            keep("kanban task tree (owned by kanban gc)".to_owned());
            continue;
        }
        if tree.locked {
            keep("locked".to_owned());
            continue;
        }
        let (tracked_dirty, untracked) = worktree_dirty_split(&path);
        if tracked_dirty {
            keep("uncommitted tracked changes (real work)".to_owned());
            continue;
        }
        if worktree_hidden_edits(&path) {
            keep("skip-worktree/assume-unchanged edits (real work)".to_owned());
            continue;
        }
        let Some(branch_name) = branch.clone() else {
            keep("detached HEAD (not on a branch)".to_owned());
            continue;
        };
        let (verdict, branch_reason) = branch_verdict(audit, root, &branch_name, Some(&tree.path));
        if verdict != "delete" {
            keep(format!("branch {branch_name}: {branch_reason}"));
            continue;
        }
        if let Some(threshold) = older_than_days {
            match age_hours {
                Some(hours) if hours / 24.0 < threshold => {
                    keep(format!(
                        "reapable but only {:.1}d old (--older-than {threshold})",
                        hours / 24.0
                    ));
                    continue;
                }
                None => {
                    keep("cannot determine tree age".to_owned());
                    continue;
                }
                _ => {}
            }
        }
        // Snapshot preflight now (read-only, dry-run safe); the
        // snapshot itself re-verifies at execution time.
        if let Err(e) = crate::worktree_archive::archive_preflight(&path) {
            keep(e);
            continue;
        }
        let reason = if untracked.is_empty() {
            "clean and fully merged".to_owned()
        } else {
            format!("{} untracked file(s) will be archived", untracked.len())
        };
        decisions.push(SweepDecision {
            name,
            path: tree.path.clone(),
            branch: Some(branch_name),
            action: "remove".to_owned(),
            reason,
            age_hours,
            archive_ref: None,
            untracked,
        });
    }
    decisions
}

/// Apply a frozen sweep plan: stale registrations, then
/// snapshot-then-remove per candidate. Every candidate is
/// re-gated right before removal (fresh dirt or untracked
/// changes keep it); non-forced removal has the final word, and
/// a refused removal keeps the tree with its backup ref shown.
/// Dry run writes no refs and no worktrees.
fn execute_sweep(
    root: &Path,
    decisions: &mut [SweepDecision],
    dry_run: bool,
    actions: &mut Vec<String>,
) {
    let stale: Vec<&SweepDecision> = decisions
        .iter()
        .filter(|d| d.action == "prune-registration")
        .collect();
    if !stale.is_empty() {
        if dry_run {
            for decision in stale {
                actions.push(format!("would prune stale registration {}", decision.path));
            }
        } else if let Err(e) = git_run(root, &["worktree", "prune"]) {
            actions.push(format!("failed to prune stale registrations: {e}"));
        } else {
            for decision in stale {
                actions.push(format!("pruned stale registration {}", decision.path));
            }
        }
    }
    for decision in decisions.iter_mut().filter(|d| d.action == "remove") {
        if dry_run {
            actions.push(format!(
                "would snapshot and remove {} ({})",
                decision.name, decision.reason
            ));
            continue;
        }
        let path = PathBuf::from(&decision.path);
        let record = match crate::worktree_archive::snapshot_worktree(
            root,
            &path,
            &format!("sweep: {}", decision.reason),
        ) {
            Ok(record) => record,
            Err(e) => {
                decision.action = "keep".to_owned();
                decision.reason = e;
                continue;
            }
        };
        decision.archive_ref = Some(record.ref_name.clone());
        if !record.skipped.is_empty() {
            decision.action = "keep".to_owned();
            decision.reason = format!(
                "archived to {}, kept: snapshot omitted {} file(s) over the size cap",
                record.ref_name,
                record.skipped.len()
            );
            continue;
        }
        // Reread before removal: fresh dirt, or an untracked set
        // the snapshot did not see, keeps the tree.
        let (tracked_dirty, untracked) = worktree_dirty_split(&path);
        let changed = if tracked_dirty {
            Some("uncommitted tracked changes appeared since the snapshot".to_owned())
        } else if untracked != decision.untracked {
            Some("untracked files changed since the snapshot".to_owned())
        } else {
            None
        };
        if let Some(why) = changed {
            decision.action = "keep".to_owned();
            decision.reason = format!("archived to {}, kept: {why}", record.ref_name);
            continue;
        }
        match git_run(root, &["worktree", "remove", &decision.path]) {
            Ok(_) => actions.push(format!("removed {}", decision.name)),
            Err(e) => {
                decision.action = "keep".to_owned();
                decision.reason = format!("archived to {}, kept: {e}", record.ref_name);
                actions.push(format!("failed to remove {}: {e}", decision.name));
            }
        }
    }
}

/// Delete every delete-verdict branch with non-forced `git
/// branch -d` (upstream `reclaim_branches`, minus the force:
/// git itself re-verifies merged-ness at deletion time).
fn execute_branch_pass(root: &Path, audit: &BranchAudit, dry_run: bool, actions: &mut Vec<String>) {
    for branch in &audit.branches {
        let (verdict, reason) = branch_verdict(audit, root, branch, None);
        if verdict != "delete" {
            continue;
        }
        if dry_run {
            actions.push(format!("would delete branch {branch} ({reason})"));
            continue;
        }
        match git_run(root, &["branch", "-d", branch]) {
            Ok(_) => actions.push(format!("deleted branch {branch}")),
            Err(e) => actions.push(format!("failed to delete branch {branch}: {e}")),
        }
    }
}

fn worktree_prune(flags: &RepoFlag) -> ExitCode {
    let older_than_days = match flags.older_than.as_deref() {
        None => None,
        Some(days) => match days.parse::<f64>() {
            Ok(parsed) if parsed >= 0.0 => Some(parsed),
            _ => {
                eprintln!(
                    "hermes worktree prune: --older-than must be a non-negative number of days."
                );
                return fail();
            }
        },
    };
    let root = match resolve_repo(flags) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e} (or pass --repo <path>). Nothing was changed.");
            return fail();
        }
    };
    // One read-only branch audit feeds the sweep, which gates
    // each tree on its own branch (ignoring that tree's
    // checkout). The branch pass then re-audits: removed trees
    // freed their branches, and the sweep-time audit still lists
    // them as checked out.
    let audit = audit_branches(&root);
    let mut actions: Vec<String> = Vec::new();
    let mut sweep: Vec<SweepDecision> = Vec::new();
    if !flags.branches_only {
        sweep = plan_tree_sweep(&root, &audit, older_than_days);
        execute_sweep(&root, &mut sweep, flags.dry_run, &mut actions);
    }
    if !flags.trees_only {
        let audit = audit_branches(&root);
        execute_branch_pass(&root, &audit, flags.dry_run, &mut actions);
    }
    if flags.json {
        let preserved: Vec<Value> = sweep
            .iter()
            .filter(|d| d.action == "keep")
            .map(|d| {
                json!({
                    "name": d.name,
                    "path": d.path,
                    "branch": d.branch,
                    "reason": d.reason,
                    "archive_ref": d.archive_ref,
                })
            })
            .collect();
        println!(
            "{}",
            json!({
                "repo": root.display().to_string(),
                "dry_run": flags.dry_run,
                "actions": actions,
                "preserved": preserved,
                "sweep": sweep.iter().map(SweepDecision::to_json).collect::<Vec<_>>(),
            })
        );
        return ok();
    }
    if !flags.branches_only {
        println!("{:40} {:>7}  {:20} REASON", "TREE", "IDLE", "DECISION");
        for decision in &sweep {
            let name: String = decision.name.chars().take(40).collect();
            let idle = decision
                .age_hours
                .map(|h| format!("{h:>6.1}h"))
                .unwrap_or("      -".to_owned());
            println!(
                "{name:40} {idle:>7}  {:20} {}",
                decision.action, decision.reason
            );
        }
        let mut totals: BTreeMap<&str, usize> = BTreeMap::new();
        for decision in &sweep {
            *totals.entry(decision.action.as_str()).or_default() += 1;
        }
        if totals.is_empty() {
            println!("Sweep totals: nothing to do");
        } else {
            println!(
                "Sweep totals: {}",
                totals
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    for line in &actions {
        println!("  {line}");
    }
    if actions.is_empty() {
        println!("Nothing to reclaim — all trees/branches carry real work or are in use.");
    } else {
        println!(
            "{} action(s) {}.",
            actions.len(),
            if flags.dry_run { "planned" } else { "done" }
        );
    }
    ok()
}

// ---------------------------------------------------------------------
// `hermes config migrate` — the hermes-config migration ladder.
//
// Upstream `_cmd_config_migrate` (hermes_cli/config.py) runs
// `migrate_config`: due ladder steps, backup-before-write, named
// report. The Rust ladder already lives in `hermes-config`
// (`migrate_config_file` writes `<config>.bak-v<from>` and only
// rewrites on success); this verb wires it to the profile config.
// `--dry-run` runs the pure ladder over a clone and writes nothing.
// Bare `hermes migrate` upstream is the agent-import plugin, which
// refuses by name here; `migrate xai` is the retired-xAI-model
// rewrite below. The config ladder is `config migrate`.
// ---------------------------------------------------------------------

fn run_config_migrate(args: &[String], home: &Path) -> ExitCode {
    let mut dry_run = false;
    for arg in args {
        match arg.as_str() {
            "--dry-run" => dry_run = true,
            other => {
                eprintln!("hermes config migrate: unknown flag {other}. Nothing was changed.");
                return fail();
            }
        }
    }
    let config_path = home.join("config.yaml");
    if dry_run {
        let text = match std::fs::read_to_string(&config_path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                println!(
                    "Configuration is up to date (no config at {} reads as current version {}).",
                    config_path.display(),
                    hermes_config::CURRENT_CONFIG_VERSION
                );
                return ok();
            }
            Err(e) => {
                eprintln!(
                    "hermes config migrate: cannot read {}: {e}",
                    config_path.display()
                );
                return fail();
            }
        };
        let document = match hermes_yaml::parse_yaml_to_value(&text) {
            Ok(v) => v,
            Err(e) => {
                eprintln!(
                    "hermes config migrate: {} does not parse: {e}",
                    config_path.display()
                );
                return fail();
            }
        };
        let options = hermes_config::migrations::MigrationOptions::default();
        let steps = hermes_config::default_migration_steps(&options);
        match hermes_config::run_migrations(&document, &steps, &options) {
            Ok(report) => {
                if report.applied_steps.is_empty() && report.from_version == report.to_version {
                    println!(
                        "✓ Configuration is up to date (version {}). Dry run: nothing written.",
                        report.to_version
                    );
                } else {
                    println!(
                        "Dry run: config version {} → {} ({} step(s) would run: {}). Nothing written.",
                        report.from_version,
                        report.to_version,
                        report.applied_steps.len(),
                        report
                            .applied_steps
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                ok()
            }
            Err(e) => {
                eprintln!("hermes config migrate: {e}. Nothing was changed.");
                fail()
            }
        }
    } else {
        match hermes_config::migrate_config_file(&config_path) {
            Ok(outcome) => {
                if outcome.wrote {
                    println!(
                        "✓ Configuration updated: version {} → {} ({} step(s): {}).",
                        outcome.from_version,
                        outcome.to_version,
                        outcome.applied_steps.len(),
                        outcome
                            .applied_steps
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                    if let Some(backup) = &outcome.backup_path {
                        println!("  Backup: {}", backup.display());
                    }
                } else {
                    println!(
                        "✓ Configuration is up to date (version {}).",
                        outcome.to_version
                    );
                }
                for warning in &outcome.warnings {
                    eprintln!("  warning: {warning}");
                }
                ok()
            }
            Err(e) => {
                eprintln!(
                    "hermes config migrate: {e}. Nothing was changed (the file is untouched on failure)."
                );
                fail()
            }
        }
    }
}

fn run_bare_migrate(args: &[String], home: &Path) -> ExitCode {
    let sub = args.first().map(|s| s.to_ascii_lowercase());
    match sub.as_deref() {
        Some("xai") => {
            let mut apply = false;
            let mut backup = true;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--apply" => apply = true,
                    "--no-backup" => backup = false,
                    other => {
                        eprintln!("hermes migrate xai: unknown flag {other}. Nothing was changed.");
                        return fail();
                    }
                }
            }
            migrate_xai(home, apply, backup)
        }
        Some("relay") => {
            let mut all_profiles = false;
            let mut no_validate = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--all-profiles" => all_profiles = true,
                    "--no-validate" => no_validate = true,
                    other => {
                        eprintln!(
                            "hermes migrate relay: unknown flag {other}. Nothing was changed."
                        );
                        return fail();
                    }
                }
            }
            let scope = match hermes_config::managed_scope::ManagedScope::from_process(true) {
                Ok(scope) => scope,
                Err(e) => {
                    eprintln!(
                        "hermes migrate relay: cannot load managed scope: {e}. Nothing was changed."
                    );
                    return fail();
                }
            };
            let (code, lines) = crate::relay_plugin_migrate::run_relay_migrate(
                home,
                all_profiles,
                !no_validate,
                &scope,
            );
            for line in lines {
                println!("{line}");
            }
            code
        }
        Some(other) if !other.starts_with('-') => {
            eprintln!(
                "hermes migrate {other}: not available in this build: agent-to-agent import \
                 (the agent-importers plugin) is not wired in this build. Nothing was changed \
                 (use `hermes config migrate` for the configuration migration ladder)."
            );
            fail()
        }
        _ => {
            eprintln!(
                "hermes migrate: not available in this build: importing from another agent \
                 runs through the agent-importers plugin, which is not wired in this build. \
                 Nothing was changed (use `hermes config migrate` for the configuration \
                 migration ladder)."
            );
            fail()
        }
    }
}

// ---------------------------------------------------------------------
// `hermes migrate xai` — retired xAI model rewrite (upstream
// `xai_retirement.py`). Dry run by default; `--apply` writes through
// the config write lock after rescanning. Scalar source edits preserve
// comments, quotes, ordering and symlinks; unsupported input refuses
// without publishing. Managed edits reject before the private backup.
// ---------------------------------------------------------------------

/// One retired reference, bound to its exact raw scalar path.
struct RetiredXaiRef {
    path: String,
    segments: Vec<String>,
    old: String,
    replacement: String,
    set_none_effort: bool,
    primary: bool,
}

fn retired_xai_replacement(old: &str) -> Option<(&'static str, bool)> {
    let lowered = old.trim().to_ascii_lowercase();
    let normalized = lowered
        .strip_prefix("xai/")
        .or_else(|| lowered.strip_prefix("x-ai/"))
        .unwrap_or(lowered.as_str());
    match normalized {
        "grok-4-fast-non-reasoning" | "grok-4-1-fast-non-reasoning" => Some(("grok-4.3", true)),
        "grok-4-0709"
        | "grok-4-fast-reasoning"
        | "grok-4-1-fast-reasoning"
        | "grok-code-fast-1"
        | "grok-3" => Some(("grok-4.3", false)),
        "grok-imagine-image-pro" => Some(("grok-imagine-image-quality", false)),
        _ => None,
    }
}

fn retired_ref_at(doc: &Value, segments: &[&str], primary: bool) -> Option<RetiredXaiRef> {
    let mut cur = doc;
    for seg in segments {
        cur = cur.get(*seg)?;
    }
    let old = cur.as_str()?.to_owned();
    let (replacement, set_none_effort) = retired_xai_replacement(&old)?;
    let written = old.trim();
    let lower = written.to_ascii_lowercase();
    let prefix = if primary && lower.starts_with("x-ai/") {
        &written[..5]
    } else if primary && lower.starts_with("xai/") {
        &written[..4]
    } else {
        ""
    };
    Some(RetiredXaiRef {
        path: segments.join("."),
        segments: segments.iter().map(|s| (*s).to_owned()).collect(),
        replacement: format!("{prefix}{replacement}"),
        old,
        set_none_effort,
        primary,
    })
}

fn xai_value_is_set(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|n| n != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn xai_config_provider(section: &Value) -> Option<&str> {
    section
        .get("provider")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
}

/// Runtime-normalized main slots, resolved back to their raw home.
fn xai_main_slot(doc: &Value) -> Option<(Vec<&'static str>, &Value, Option<&str>)> {
    let main = doc.get("model")?;
    if main.is_string() {
        return Some((vec!["model"], main, xai_config_provider(doc)));
    }
    let (key, selected) = ["default", "model", "name"].into_iter().find_map(|key| {
        main.get(key)
            .filter(|v| xai_value_is_set(v))
            .map(|v| (key, v))
    })?;
    let outer_provider = xai_config_provider(main).or_else(|| xai_config_provider(doc));
    if selected.is_object() {
        let (inner, selected_model) = ["model", "default"].into_iter().find_map(|key| {
            selected
                .get(key)
                .filter(|v| v.as_str().is_some_and(|s| !s.is_empty()))
                .map(|v| (key, v))
        })?;
        Some((
            vec!["model", key, inner],
            selected_model,
            xai_config_provider(selected).or(outer_provider),
        ))
    } else {
        Some((vec!["model", key], selected, outer_provider))
    }
}

fn main_model_uses_xai(doc: &Value, model: &Value, provider: Option<&str>) -> bool {
    let Some(model) = model.as_str() else {
        return false;
    };
    let model = model.trim().to_ascii_lowercase();
    if model.starts_with("xai/") || model.starts_with("x-ai/") {
        return true;
    }
    let Some(provider) = provider else {
        return false;
    };
    let provider = provider.trim().to_ascii_lowercase();
    if !matches!(
        provider.as_str(),
        "xai"
            | "x-ai"
            | "x.ai"
            | "grok"
            | "xai-oauth"
            | "grok-oauth"
            | "x-ai-oauth"
            | "xai-grok-oauth"
    ) {
        return false;
    }
    // The pinned Python migration looks up the written name, without a
    // second lookup under its canonical alias. Tuning-only blocks do not
    // replace the built-in route, and disabled declarations do not route.
    let endpoint = doc
        .get("providers")
        .and_then(Value::as_object)
        .and_then(|entries| {
            entries.iter().find_map(|(name, entry)| {
                if !name.trim().eq_ignore_ascii_case(&provider) || !entry.is_object() {
                    return None;
                }
                let enabled = entry.get("enabled").is_none_or(|value| match value {
                    Value::String(value) => !matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "false" | "0" | "no" | "off"
                    ),
                    other => xai_value_is_set(other),
                });
                if !enabled {
                    return None;
                }
                ["api", "url", "base_url"].into_iter().find_map(|key| {
                    entry
                        .get(key)
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
            })
        });
    endpoint.is_none_or(|url| {
        reqwest::Url::parse(url.trim())
            .ok()
            .is_some_and(|url| url.host_str() == Some("api.x.ai"))
    })
}

fn retired_xai_refs(doc: &Value) -> Vec<RetiredXaiRef> {
    let mut refs = Vec::new();
    let push = |segments: &[&str], primary: bool, refs: &mut Vec<RetiredXaiRef>| {
        if let Some(found) = retired_ref_at(doc, segments, primary) {
            refs.push(found);
        }
    };
    // Retain the existing Rust legacy slot alongside Python's slots.
    push(&["principal", "model"], false, &mut refs);
    if let Some(auxiliary) = doc.get("auxiliary").and_then(Value::as_object) {
        for slot in auxiliary.keys() {
            push(&["auxiliary", slot, "model"], false, &mut refs);
        }
    }
    push(&["delegation", "model"], false, &mut refs);
    push(&["tts", "xai", "model"], false, &mut refs);
    push(&["plugins", "image_gen", "xai", "model"], false, &mut refs);
    if let Some((segments, model, provider)) = xai_main_slot(doc)
        && main_model_uses_xai(doc, model, provider)
    {
        push(&segments, true, &mut refs);
    }
    refs
}

fn xai_ref_parent<'a>(root: &'a Value, found: &RetiredXaiRef) -> Option<&'a Value> {
    let mut parent = root;
    for segment in &found.segments[..found.segments.len() - 1] {
        parent = parent.get(segment)?;
    }
    Some(parent)
}

fn apply_retired_ref(root: &mut Value, found: &RetiredXaiRef) {
    let mut parent = root;
    for segment in &found.segments[..found.segments.len() - 1] {
        let Some(next) = parent.get_mut(segment) else {
            return;
        };
        parent = next;
    }
    let Some(parent) = parent.as_object_mut() else {
        return;
    };
    if let Some(key) = found.segments.last() {
        parent.insert(key.clone(), json!(found.replacement));
    }
    // Main reasoning policy is shared by other uses of this model. As in
    // Python, advise a per-model override instead of mutating that policy.
    if found.set_none_effort && !found.primary {
        parent.insert("reasoning_effort".to_owned(), json!("none"));
    }
}

/// A migration searches only literal scalars, then validates the complete
/// parsed document. There is no best-effort YAML reserialization fallback.
const XAI_SOURCE_EDIT_LIMIT: usize = 4096;

fn xai_source_error(path: &str) -> String {
    format!(
        "cannot safely edit {path} while preserving config.yaml; rewrite that slot as an ordinary quoted or plain scalar, or migrate it manually using `hermes migrate xai` preview"
    )
}

fn xai_source_matches(text: &str, expected: &Value) -> bool {
    hermes_yaml::parse_yaml_to_value(text).is_ok_and(|parsed| parsed == *expected)
}

fn replace_xai_source_scalar(
    text: &str,
    old: &str,
    new: &str,
    expected: &Value,
    path: &str,
) -> Result<(String, usize), String> {
    if old.is_empty() {
        return Err(xai_source_error(path));
    }
    for (at, _) in text.match_indices(old).take(XAI_SOURCE_EDIT_LIMIT) {
        let mut candidate = text.to_owned();
        candidate.replace_range(at..at + old.len(), new);
        if xai_source_matches(&candidate, expected) {
            return Ok((candidate, at));
        }
    }
    Err(xai_source_error(path))
}

fn add_xai_effort_sibling(
    text: &str,
    model_at: usize,
    expected: &Value,
    path: &str,
) -> Result<String, String> {
    let start = text[..model_at].rfind('\n').map_or(0, |at| at + 1);
    let end = text[model_at..]
        .find('\n')
        .map_or(text.len(), |at| model_at + at + 1);
    let line = &text[start..end];
    let indent = &line[..line.len() - line.trim_start_matches(' ').len()];
    let newline = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
    let insertion = if line.ends_with('\n') {
        format!("{indent}reasoning_effort: none{newline}")
    } else {
        format!("{newline}{indent}reasoning_effort: none")
    };
    let mut candidate = text.to_owned();
    candidate.insert_str(end, &insertion);
    if xai_source_matches(&candidate, expected) {
        return Ok(candidate);
    }
    // Flow mappings need a sibling before the owning closing brace. Parse
    // equality identifies that brace even when nested mappings follow it.
    for (relative, _) in text[model_at..]
        .match_indices('}')
        .take(XAI_SOURCE_EDIT_LIMIT)
    {
        for insertion in [", reasoning_effort: none", " reasoning_effort: none,"] {
            let mut candidate = text.to_owned();
            candidate.insert_str(model_at + relative, insertion);
            if xai_source_matches(&candidate, expected) {
                return Ok(candidate);
            }
        }
    }
    Err(xai_source_error(path))
}

fn render_xai_source(
    raw: &str,
    doc: &Value,
    refs: &[RetiredXaiRef],
) -> Result<(String, Value), String> {
    let mut source = raw.to_owned();
    let mut before = doc.clone();
    for found in refs {
        let mut expected = before.clone();
        apply_retired_ref(&mut expected, found);
        let previous_effort =
            xai_ref_parent(&before, found).and_then(|p| p.get("reasoning_effort"));
        let mut model_only = expected.clone();
        if found.set_none_effort && !found.primary {
            let mut parent = &mut model_only;
            for segment in &found.segments[..found.segments.len() - 1] {
                parent = parent
                    .get_mut(segment)
                    .ok_or_else(|| xai_source_error(&found.path))?;
            }
            let parent = parent
                .as_object_mut()
                .ok_or_else(|| xai_source_error(&found.path))?;
            if let Some(previous) = previous_effort {
                parent.insert("reasoning_effort".to_owned(), previous.clone());
            } else {
                parent.remove("reasoning_effort");
            }
        }
        let (replaced, at) = replace_xai_source_scalar(
            &source,
            &found.old,
            &found.replacement,
            &model_only,
            &found.path,
        )?;
        source = replaced;
        if expected != model_only {
            source = match previous_effort {
                Some(Value::String(old)) => {
                    replace_xai_source_scalar(&source, old, "none", &expected, &found.path)?.0
                }
                Some(Value::Bool(_) | Value::Number(_) | Value::Null) => {
                    let old = previous_effort
                        .map(Value::to_string)
                        .ok_or_else(|| xai_source_error(&found.path))?;
                    replace_xai_source_scalar(&source, &old, "\"none\"", &expected, &found.path)?.0
                }
                Some(_) => {
                    return Err(format!(
                        "{}: reasoning_effort is a mapping or list; preserve its contents and set the intended scalar manually",
                        found.path
                    ));
                }
                None => add_xai_effort_sibling(&source, at, &expected, &found.path)?,
            };
        }
        before = expected;
    }
    if !xai_source_matches(&source, &before) {
        return Err(
            "xAI migration candidate failed YAML verification; config.yaml was preserved"
                .to_owned(),
        );
    }
    Ok((source, before))
}

fn publish_xai_config(target: &Path, source: &str, original: &str) -> Result<(), String> {
    let metadata = std::fs::metadata(target)
        .map_err(|e| format!("cannot inspect {}: {e}", target.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a regular config file", target.display()));
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| format!("cannot timestamp config staging file: {e}"))?
        .as_nanos();
    let parent = target
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", target.display()))?;
    let mut staging = None;
    for attempt in 0..100u32 {
        let path = parent.join(format!(
            ".hermes-xai-{}-{stamp}-{attempt}.tmp",
            std::process::id()
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => {
                staging = Some((path, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("cannot stage config in {}: {e}", parent.display())),
        }
    }
    let (path, mut file) = staging.ok_or_else(|| {
        format!(
            "cannot allocate a unique config staging file in {}",
            parent.display()
        )
    })?;
    let write = (|| -> Result<(), String> {
        file.write_all(source.as_bytes())
            .map_err(|e| format!("cannot stage config bytes: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            std::os::unix::fs::chown(&path, Some(metadata.uid()), Some(metadata.gid()))
                .map_err(|e| format!("cannot preserve config ownership: {e}"))?;
        }
        file.set_permissions(metadata.permissions())
            .map_err(|e| format!("cannot preserve config permissions: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("cannot sync config staging file: {e}"))?;
        if std::fs::read(target).map_err(|e| format!("cannot recheck original config: {e}"))?
            != original.as_bytes()
        {
            return Err(
                "config.yaml changed during migration; rerun preview before applying".to_owned(),
            );
        }
        Ok(())
    })();
    drop(file);
    let published = write.and_then(|()| {
        std::fs::rename(&path, target)
            .map_err(|e| format!("cannot publish {}: {e}", target.display()))
    });
    if let Err(error) = published {
        return match std::fs::remove_file(&path) {
            Ok(()) => Err(error),
            Err(cleanup) => Err(format!(
                "{error}; cannot remove this migration's staging file {}: {cleanup}",
                path.display()
            )),
        };
    }
    Ok(())
}

/// Create a private, uniquely named backup of the current
/// `config.yaml` bytes under `<home>/backups/config`. Called
/// under the config write lock, before the rewrite is published.
fn create_xai_config_backup(home: &Path) -> Result<PathBuf, String> {
    let dir = home.join("backups").join("config");
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let original = std::fs::read(home.join("config.yaml"))
        .map_err(|e| format!("cannot read {} for backup: {e}", home.display()))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| format!("cannot timestamp backup: {e}"))?;
    for attempt in 0..100u32 {
        let suffix = if attempt == 0 {
            String::new()
        } else {
            format!("-{attempt}")
        };
        let path = dir.join(format!(
            "config.yaml.{}.{}{suffix}.bak",
            stamp.as_secs(),
            stamp.subsec_nanos()
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(mut file) => {
                use std::io::Write;
                file.write_all(&original)
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!("cannot create backup {}: {e}", path.display()));
            }
        }
    }
    Err(format!(
        "cannot create a unique backup under {}",
        dir.display()
    ))
}

fn print_retired_refs(refs: &[RetiredXaiRef]) {
    if refs.is_empty() {
        println!("No retired xAI models found.");
        return;
    }
    for found in refs {
        println!(
            "{}: {:?} → use {:?}",
            found.path, found.old, found.replacement
        );
        if found.set_none_effort && found.primary {
            println!(
                "  {} reasons by default. To keep reasoning off, review agent.reasoning_overrides for this model; the migration leaves existing reasoning policy unchanged.",
                found.replacement
            );
        } else if found.set_none_effort {
            println!("  Set reasoning_effort: none in this slot.");
        }
    }
}

fn migrate_xai_scoped(
    home: &Path,
    apply: bool,
    backup: bool,
    scope: &hermes_config::managed_scope::ManagedScope,
) -> Result<Vec<RetiredXaiRef>, String> {
    let _lock = if apply {
        Some(hermes_config::ConfigWriteLock::acquire(home).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let root = read_config(home)?;
    let effective = scope.apply(&root, &|name| std::env::var(name).ok());
    let effective_refs = retired_xai_refs(&effective);
    // A managed overlay may select a different model/provider than this raw
    // file. Only migrate a raw occurrence that remains active at runtime.
    let mut raw_refs = retired_xai_refs(&root);
    raw_refs.retain(|found| !found.primary);
    // A managed provider can route an otherwise ambiguous bare main id to
    // xAI. Route ownership comes from the effective config, while the path
    // and writable scalar still come exclusively from the raw document.
    if let Some((segments, _, _)) = xai_main_slot(&root)
        && let Some(found) = retired_ref_at(&root, &segments, true)
    {
        raw_refs.push(found);
    }
    let refs: Vec<_> = raw_refs
        .into_iter()
        .filter(|found| {
            effective_refs.iter().any(|active| {
                active.primary == found.primary
                    && active.old == found.old
                    && (active.segments == found.segments
                        // ManagedScope promotes only a bare model to model.default.
                        || (found.segments == ["model"] && active.segments == ["model", "default"]))
            })
        })
        .collect();
    if !apply || refs.is_empty() {
        return Ok(refs);
    }
    let config_path = home.join("config.yaml");
    let original = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("cannot read {}: {e}", config_path.display()))?;
    if !xai_source_matches(&original, &root) {
        return Err(
            "config.yaml changed during migration; rerun preview before applying".to_owned(),
        );
    }
    let (source, candidate) = render_xai_source(&original, &root, &refs)?;
    // Reject managed changes and unsupported source before creating backups.
    scope
        .ensure_config_edit(&root, &candidate)
        .map_err(|e| e.to_string())?;
    let target = std::fs::canonicalize(&config_path)
        .map_err(|e| format!("cannot resolve {}: {e}", config_path.display()))?;
    if backup {
        create_xai_config_backup(home)?;
    }
    if std::fs::canonicalize(&config_path)
        .map_err(|e| format!("cannot recheck config target: {e}"))?
        != target
    {
        return Err(
            "config.yaml link changed during migration; rerun preview before applying".to_owned(),
        );
    }
    publish_xai_config(&target, &source, &original)?;
    Ok(refs)
}

fn migrate_xai(home: &Path, apply: bool, backup: bool) -> ExitCode {
    let outcome = hermes_config::managed_scope::ManagedScope::from_process(true)
        .map_err(|e| e.to_string())
        .and_then(|scope| migrate_xai_scoped(home, apply, backup, &scope));
    match outcome {
        Ok(refs) => {
            print_retired_refs(&refs);
            ok()
        }
        Err(e) => {
            eprintln!("hermes migrate xai: {e}. Nothing was changed.");
            fail()
        }
    }
}

// ---------------------------------------------------------------------
// `hermes lsp` — status/list/which over the `lsp:` config section,
// plus enable/disable writes to `lsp.servers.<id>.disabled`
// (upstream config_defaults.py `lsp.servers` shape). Upstream also
// has install/install-all/restart over its python service; the Rust
// `hermes-lsp` crate has no installer or long-lived service here, so
// those refuse by name. Binary resolution scans PATH directly (no
// shell) using the configured command or the server id.
// ---------------------------------------------------------------------

fn lsp_servers(doc: &Value) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    if let Some(servers) = doc
        .get("lsp")
        .and_then(|l| l.get("servers"))
        .and_then(Value::as_object)
    {
        for (id, cfg) in servers {
            out.insert(id.clone(), cfg.clone());
        }
    }
    out
}

fn lsp_enabled(doc: &Value) -> bool {
    doc.get("lsp")
        .and_then(|l| l.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn lsp_server_disabled(cfg: &Value) -> bool {
    cfg.get("disabled")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn path_lookup(binary: &str) -> Option<PathBuf> {
    if binary.contains('/') {
        let p = PathBuf::from(binary);
        return p.is_file().then_some(p);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if std::fs::metadata(&candidate)
                    .map(|m| m.permissions().mode() & 0o111 != 0)
                    .unwrap_or(false)
                {
                    return Some(candidate);
                }
                continue;
            }
            #[cfg(not(unix))]
            return Some(candidate);
        }
    }
    None
}

/// server_id → install-recipe key, where the two differ
/// (upstream `_RECIPE_ALIASES`).
fn recipe_key_for(server_id: &str) -> &str {
    match server_id {
        "vue-language-server" => "@vue/language-server",
        "astro-language-server" => "@astrojs/language-server",
        "dockerfile-ls" => "dockerfile-language-server-nodejs",
        "typescript" => "typescript-language-server",
        other => other,
    }
}

/// install-recipe key → display server_id (the inverse of
/// [`recipe_key_for`]).
fn server_id_for_recipe(recipe_id: &str) -> &str {
    match recipe_id {
        "@vue/language-server" => "vue-language-server",
        "@astrojs/language-server" => "astro-language-server",
        "dockerfile-language-server-nodejs" => "dockerfile-ls",
        "typescript-language-server" => "typescript",
        other => other,
    }
}

/// Build the install environment for `home`: the split process
/// PATH plus the configured Node package manager
/// (`lsp.package_manager`, npm default; unknown values fail
/// closed so a typo never silently runs another manager).
fn lsp_install_env(home: &Path, doc: &Value) -> InstallEnv {
    let path_dirs = std::env::var_os("PATH")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    let configured = doc
        .get("lsp")
        .and_then(|l| l.get("package_manager"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let node_pm = match configured {
        None => Some(install_catalog::NodePm::Npm),
        Some(value) => install_catalog::parse_node_pm(value),
    };
    InstallEnv {
        profile_home: home.to_owned(),
        path_dirs,
        node_pm,
    }
}

fn lsp_resolve(home: &Path, server_id: &str, cfg: &Value) -> Option<PathBuf> {
    let configured = cfg
        .get("command")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    // A config command override keeps its existing meaning:
    // resolve it on PATH, with no recipe fallback.
    if let Some(command) = configured {
        return path_lookup(command);
    }
    // Managed installs: the recipe binary in the staging dir,
    // then on PATH (probing needs no package manager).
    let env = lsp_install_env(home, &Value::Null);
    let pkg = recipe_key_for(server_id);
    if let Some(recipe) = install_catalog::install_recipe(pkg)
        && let Some(staged) = install_catalog::existing_binary(&env, recipe.binary)
    {
        return Some(staged);
    }
    path_lookup(server_id)
}

/// `hermes lsp install <server>` over injected streams (upstream
/// `_cmd_install`): exact skip/progress/success/failure lines.
fn lsp_install_with_env<W1: Write, W2: Write>(
    server_id: &str,
    env: &InstallEnv,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let pkg = recipe_key_for(server_id);
    if install_catalog::detect_status(env, pkg) == "installed" {
        let _ = writeln!(out, "{server_id} already installed");
        return ok();
    }
    let _ = writeln!(out, "installing {server_id} (pkg={pkg}) ...");
    let _ = out.flush();
    match install_catalog::try_install(env, pkg) {
        Some(path) => {
            let _ = writeln!(out, "installed: {}", path.display());
            ok()
        }
        None => {
            let manual = install_catalog::install_recipe(pkg)
                .is_some_and(|r| r.strategy == install_catalog::InstallStrategy::Manual);
            if manual {
                let _ = writeln!(
                    err,
                    "{server_id}: this server requires a manual install. See documentation."
                );
            } else {
                let _ = writeln!(err, "{server_id}: install failed (see logs).");
            }
            fail()
        }
    }
}

/// `hermes lsp install-all [--include-manual]` over an injected
/// stream (upstream `_cmd_install_all`): per-package progress,
/// partial failures aggregate to exit 1.
fn lsp_install_all_with_env<W: Write>(
    include_manual: bool,
    env: &InstallEnv,
    out: &mut W,
) -> ExitCode {
    let mut rc = ok();
    for recipe in install_catalog::install_recipes() {
        if recipe.strategy == install_catalog::InstallStrategy::Manual && !include_manual {
            continue;
        }
        let server_id = server_id_for_recipe(recipe.id);
        if install_catalog::detect_status(env, recipe.id) == "installed" {
            let _ = writeln!(out, "  {server_id:<24} already installed");
            continue;
        }
        let _ = write!(out, "  installing {server_id} (pkg={}) ... ", recipe.id);
        let _ = out.flush();
        match install_catalog::try_install(env, recipe.id) {
            Some(path) => {
                let _ = writeln!(out, "ok ({})", path.display());
            }
            None => {
                let _ = writeln!(out, "FAILED");
                rc = fail();
            }
        }
    }
    rc
}

/// `hermes lsp restart`: this build owns no in-process clients
/// (diagnostics spawn per edit), so there is nothing to close;
/// the next edit starts a new client. No kill-by-name and no
/// foreign daemon signal, ever.
fn lsp_restart<W: Write>(out: &mut W) -> ExitCode {
    let _ = writeln!(
        out,
        "No persistent LSP clients. Next edit starts a new client."
    );
    ok()
}

fn run_lsp(args: &[String], home: &Path) -> ExitCode {
    let (sub, rest): (String, &[String]) = match args.first() {
        None => ("status".to_owned(), &[]),
        Some(s) => (s.to_ascii_lowercase(), &args[1..]),
    };
    match sub.as_str() {
        "status" => lsp_status(home, rest.iter().any(|a| a == "--json")),
        "list" | "ls" => lsp_list(home, rest.iter().any(|a| a == "--installed-only")),
        "which" => {
            let Some(server_id) = rest.iter().find(|a| !a.starts_with('-')) else {
                eprintln!("Usage: hermes lsp which <server>");
                return fail();
            };
            let doc = match read_config(home) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Cannot read configuration: {e}");
                    return fail();
                }
            };
            let servers = lsp_servers(&doc);
            let empty = Value::Object(serde_json::Map::new());
            let cfg = servers.get(server_id).unwrap_or(&empty);
            match lsp_resolve(home, server_id, cfg) {
                Some(path) => {
                    println!("{}", path.display());
                    ok()
                }
                None => {
                    eprintln!("{server_id}: not installed");
                    fail()
                }
            }
        }
        "enable" | "disable" => {
            let Some(server_id) = rest.iter().find(|a| !a.starts_with('-')) else {
                eprintln!("Usage: hermes lsp {sub} <server>");
                return fail();
            };
            let disabled = sub == "disable";
            let id = server_id.clone();
            match write_config(home, move |root| {
                let Value::Object(map) = root else { return };
                let lsp = map
                    .entry("lsp".to_owned())
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if !lsp.is_object() {
                    *lsp = Value::Object(serde_json::Map::new());
                }
                let servers = lsp
                    .as_object_mut()
                    .expect("lsp ensured object")
                    .entry("servers".to_owned())
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if !servers.is_object() {
                    *servers = Value::Object(serde_json::Map::new());
                }
                let entry = servers
                    .as_object_mut()
                    .expect("servers ensured object")
                    .entry(id)
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if !entry.is_object() {
                    *entry = Value::Object(serde_json::Map::new());
                }
                entry
                    .as_object_mut()
                    .expect("server entry ensured object")
                    .insert("disabled".to_owned(), json!(disabled));
            }) {
                Ok(()) => {
                    println!(
                        "LSP server {} {} in {} (lsp.servers.{}.disabled = {}).",
                        server_id,
                        if disabled { "disabled" } else { "enabled" },
                        home.join("config.yaml").display(),
                        server_id,
                        disabled
                    );
                    ok()
                }
                Err(e) => {
                    eprintln!("Cannot write configuration: {e}. Nothing was changed.");
                    fail()
                }
            }
        }
        "install" => {
            let Some(server_id) = rest.iter().find(|a| !a.starts_with('-')) else {
                eprintln!("Usage: hermes lsp install <server>");
                return fail();
            };
            // Config only supplies the Node package manager; an
            // unreadable config falls back to npm (upstream
            // `_node_package_manager`), never fails the install.
            let doc = read_config(home).unwrap_or(Value::Null);
            let env = lsp_install_env(home, &doc);
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            let stderr = std::io::stderr();
            let mut err = stderr.lock();
            lsp_install_with_env(server_id, &env, &mut out, &mut err)
        }
        "install-all" => {
            let doc = read_config(home).unwrap_or(Value::Null);
            let env = lsp_install_env(home, &doc);
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            lsp_install_all_with_env(rest.iter().any(|a| a == "--include-manual"), &env, &mut out)
        }
        "restart" => {
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            lsp_restart(&mut out)
        }
        other => {
            eprintln!("unknown lsp subcommand: {other}");
            ExitCode::from(2)
        }
    }
}

fn lsp_status(home: &Path, as_json: bool) -> ExitCode {
    let doc = match read_config(home) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}");
            return fail();
        }
    };
    let enabled = lsp_enabled(&doc);
    let servers = lsp_servers(&doc);
    let rows: Vec<Value> = servers
        .iter()
        .map(|(id, cfg)| {
            let resolved = lsp_resolve(home, id, cfg);
            json!({
                "server_id": id,
                "disabled": lsp_server_disabled(cfg),
                "binary": resolved.as_ref().map(|p| p.display().to_string()),
                "status": if lsp_server_disabled(cfg) {
                    "disabled"
                } else if resolved.is_some() {
                    "installed"
                } else {
                    "missing"
                },
            })
        })
        .collect();
    if as_json {
        println!(
            "{}",
            json!({"service": {"enabled": enabled}, "servers": rows})
        );
        return ok();
    }
    println!("LSP Service");
    println!("===========");
    println!("  enabled:         {enabled}");
    if servers.is_empty() {
        println!(
            "  servers:         none configured in lsp.servers (built-in registry resolution is not wired in this build)"
        );
    } else {
        println!("  configured servers:");
        for row in &rows {
            let id = row.get("server_id").and_then(Value::as_str).unwrap_or("?");
            let status = row.get("status").and_then(Value::as_str).unwrap_or("?");
            let binary = row.get("binary").and_then(Value::as_str).unwrap_or("-");
            println!("    - {id:<24} [{status:<9}] {binary}");
        }
    }
    ok()
}

fn lsp_list(home: &Path, installed_only: bool) -> ExitCode {
    let doc = match read_config(home) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Cannot read configuration: {e}");
            return fail();
        }
    };
    let servers = lsp_servers(&doc);
    if servers.is_empty() {
        println!("No LSP servers configured in lsp.servers.");
        return ok();
    }
    for (id, cfg) in &servers {
        let status = if lsp_server_disabled(cfg) {
            "disabled"
        } else if lsp_resolve(home, id, cfg).is_some() {
            "installed"
        } else {
            "missing"
        };
        if installed_only && status != "installed" {
            continue;
        }
        println!("{id:<24} [{status:<9}]");
    }
    ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn empty_managed_scope() -> (
        tempfile::TempDir,
        hermes_config::managed_scope::ManagedScope,
    ) {
        let dir = tempfile::TempDir::new().expect("managed dir");
        let scope =
            hermes_config::managed_scope::ManagedScope::load(dir.path(), true).expect("scope");
        (dir, scope)
    }

    #[test]
    fn relay_migrate_cmd_flags_report_and_noop() {
        // Unknown flag refuses before touching anything.
        let dir = tempfile::TempDir::new().unwrap();
        let code = run_bare_migrate(&["relay".to_owned(), "--bogus".to_owned()], dir.path());
        assert_eq!(code, ExitCode::FAILURE);

        // --no-validate migrates and reports the TOML.
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join(".env"),
            "HERMES_NEMO_RELAY_ATIF_ENABLED=1\nUNRELATED=x\n",
        )
        .unwrap();
        let (_scope_dir, scope) = empty_managed_scope();
        let (code, lines) =
            crate::relay_plugin_migrate::run_relay_migrate(dir.path(), false, false, &scope);
        assert_eq!(code, ExitCode::SUCCESS);
        let report = lines.join("\n");
        assert!(report.contains("relay-plugins.toml"), "{report}");
        assert!(report.contains("- default: "), "{report}");

        // Default validation is unavailable: reported failure.
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join(".env"),
            "HERMES_NEMO_RELAY_ATIF_ENABLED=1\n",
        )
        .unwrap();
        let (code, lines) =
            crate::relay_plugin_migrate::run_relay_migrate(dir.path(), false, true, &scope);
        assert_eq!(code, ExitCode::FAILURE);
        let report = lines.join("\n");
        assert!(report.contains("could not migrate"), "{report}");
        assert!(report.contains("--no-validate"), "{report}");
    }

    #[test]
    fn relay_migrate_cmd_all_profiles() {
        let root = tempfile::TempDir::new().unwrap();
        let root = root.path();
        std::fs::create_dir_all(root.join("profiles").join("a")).unwrap();
        std::fs::write(
            root.join("profiles").join("a").join(".env"),
            "HERMES_NEMO_RELAY_ATOF_ENABLED=true\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("profiles").join("b")).unwrap();
        std::fs::write(
            root.join("profiles").join("b").join(".env"),
            "UNRELATED=x\n",
        )
        .unwrap();
        let (_scope_dir, scope) = empty_managed_scope();
        let (code, lines) =
            crate::relay_plugin_migrate::run_relay_migrate(root, true, false, &scope);
        assert_eq!(code, ExitCode::SUCCESS);
        let report = lines.join("\n");
        assert!(report.contains("- a: "), "{report}");
        assert!(
            report.contains("nothing to migrate (no legacy exporter variables)"),
            "{report}"
        );
        assert!(
            root.join("profiles")
                .join("a")
                .join("relay-plugins.toml")
                .exists(),
            "profile a migrated"
        );
        assert!(
            !root
                .join("profiles")
                .join("b")
                .join("relay-plugins.toml")
                .exists(),
            "profile b untouched"
        );
    }

    fn words(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn secrets_for(home: &Path, extra: &[(&str, &str)]) -> ProfileSecrets {
        ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(extra.iter().copied()),
            home,
            None,
        )
    }

    fn seeded_home() -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=123456:test-token-do-not-print\nTELEGRAM_HOME_CHANNEL=-100999\n",
        )
        .expect("env");
        dir
    }

    #[test]
    fn send_target_parsing_and_unknown_platform() {
        let (_p, chat, thread) = parse_send_target("telegram:-1001:42").expect("parse");
        assert_eq!(chat.as_deref(), Some("-1001"));
        assert_eq!(thread.as_deref(), Some("42"));
        assert!(parse_send_target("telegram:a:b:c").is_err());
        let home = seeded_home();
        let secrets = secrets_for(home.path(), &[]);
        let err = match resolve_send_plan("carrier-pigeon:1", "hi", home.path(), &secrets, vec![]) {
            Ok(_) => panic!("unknown platform must be refused"),
            Err(e) => e,
        };
        assert!(
            err.0.contains("unknown platform 'carrier-pigeon'"),
            "{err:?}"
        );
        assert!(err.1, "usage error");
    }

    #[tokio::test]
    async fn send_dry_run_named_channel_and_ambiguity() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env"),
            "TELEGRAM_BOT_TOKEN=test-token\nDISCORD_BOT_TOKEN=test-token\n",
        )
        .expect("env");
        std::fs::write(
            home.join("channel_directory.json"),
            r#"{"updated_at": "2026-01-01T00:00:00", "platforms": {
              "telegram": [{"id": "-10012345", "name": "general", "type": "channel"}],
              "discord": [
                {"id": "111", "name": "general", "guild": "GuildA", "type": "channel"},
                {"id": "222", "name": "general", "guild": "GuildB", "type": "channel"}
              ]
            }}"#,
        )
        .expect("directory");
        let secrets = secrets_for(home, &[]);

        // Valid Telegram name resolves to the exact numeric target.
        let plan =
            resolve_send_plan("telegram:#general", "hi", home, &secrets, vec![]).expect("resolve");
        assert_eq!(plan.chat, "-10012345");
        // Topic/thread selection survives name resolution.
        let plan = resolve_send_plan("telegram:#general:42", "hi", home, &secrets, vec![])
            .expect("resolve");
        assert_eq!(plan.chat, "-10012345");
        assert_eq!(plan.thread.as_deref(), Some("42"));
        // Dry run reports success for the resolved name.
        let code = run_send(
            &words(&["--to", "telegram:#general", "--dry-run", "hello"]),
            home,
            &secrets,
        )
        .await;
        assert_eq!(code, ExitCode::SUCCESS);

        // Unknown name and missing cache both hint numeric IDs.
        let err =
            resolve_send_plan("telegram:#nope", "hi", home, &secrets, vec![]).expect_err("unknown");
        assert!(err.0.contains("numeric channel id"), "{}", err.0);
        let bare = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(bare.path().join(".env"), "TELEGRAM_BOT_TOKEN=x\n").expect("env");
        let bare_secrets = secrets_for(bare.path(), &[]);
        let err = resolve_send_plan(
            "telegram:#general",
            "hi",
            bare.path(),
            &bare_secrets,
            vec![],
        )
        .expect_err("nocache");
        assert!(err.0.contains("numeric channel id"), "{}", err.0);

        // Colliding Discord rows fail the real send path with no
        // transport activity: exit 2 plus zero stub connections.
        let listener = TcpListener::bind("127.0.0.1:0").expect("stub bind");
        listener.set_nonblocking(true).expect("nonblocking");
        let stub_base = format!("http://{}", listener.local_addr().expect("stub addr"));
        let stub_secrets = secrets_for(
            home,
            &[
                ("DISCORD_BOT_TOKEN", "test-token"),
                ("DISCORD_API_BASE", &stub_base),
            ],
        );
        let code = run_send(
            &words(&["--to", "discord:#general", "hello"]),
            home,
            &stub_secrets,
        )
        .await;
        assert_eq!(code, ExitCode::from(2));
        assert!(
            matches!(
                listener.accept(),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock
            ),
            "no HTTP attempt on ambiguity"
        );
    }

    #[tokio::test]
    async fn send_dry_run_resolves_home_channel_without_sending() {
        let home = seeded_home();
        let secrets = secrets_for(home.path(), &[]);
        let code = run_send(
            &words(&["--to", "telegram", "--dry-run", "hello", "there"]),
            home.path(),
            &secrets,
        )
        .await;
        assert_eq!(code, ExitCode::SUCCESS);
        // Unknown chat with no home channel is a named usage error.
        let bare = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(bare.path().join(".env"), "DISCORD_BOT_TOKEN=x\n").expect("env");
        let bare_secrets = secrets_for(bare.path(), &[]);
        let code = run_send(
            &words(&["--to", "discord", "--dry-run", "hi"]),
            bare.path(),
            &bare_secrets,
        )
        .await;
        assert_eq!(code, ExitCode::from(2));
    }

    #[tokio::test]
    async fn send_delivers_text_to_loopback_telegram_stub() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = std::thread::spawn(move || {
            listener.set_nonblocking(false).ok();
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = vec![0u8; 8192];
            let mut got = String::new();
            // Read until headers + body (Content-Length) are complete.
            loop {
                let n = stream.read(&mut buf).expect("read");
                if n == 0 {
                    break;
                }
                got.push_str(&String::from_utf8_lossy(&buf[..n]));
                if got.contains("\r\n\r\n") {
                    let head_end = got.find("\r\n\r\n").expect("head") + 4;
                    let len: usize = got[..head_end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse().ok())
                        })
                        .unwrap_or(0);
                    if got.len() >= head_end + len {
                        break;
                    }
                }
            }
            let body = r#"{"ok":true,"result":{"message_id":777}}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("write");
            got
        });
        let home = seeded_home();
        let api_base = format!("http://{addr}");
        let secrets = secrets_for(home.path(), &[("TELEGRAM_API_BASE", &api_base)]);
        let code = run_send(
            &words(&["--to", "telegram:-100123", "deploy", "ok"]),
            home.path(),
            &secrets,
        )
        .await;
        assert_eq!(code, ExitCode::SUCCESS);
        let request = server.join().expect("server thread");
        assert!(
            request.contains("/bot123456:test-token-do-not-print/sendMessage"),
            "{request}"
        );
        assert!(
            request.contains("\"chat_id\": \"-100123\"")
                || request.contains("\"chat_id\":\"-100123\""),
            "{request}"
        );
        assert!(request.contains("deploy ok"), "{request}");
    }

    fn closed_loopback_addr() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr").to_string()
    }

    #[test]
    fn scrub_send_error_removes_token_and_url_userinfo() {
        let scrubbed = scrub_send_error(
            "failed https://user:hunter2@api.example.com/bot123456:test-token-do-not-print/sendMessage token=123456:test-token-do-not-print",
            "123456:test-token-do-not-print",
        );
        assert!(
            !scrubbed.contains("123456:test-token-do-not-print"),
            "{scrubbed}"
        );
        assert!(!scrubbed.contains("hunter2"), "{scrubbed}");
        assert!(!scrubbed.contains("user:"), "{scrubbed}");
        assert!(
            scrubbed.contains("https://***@api.example.com/bot***"),
            "{scrubbed}"
        );
        // An '@' in the path (not userinfo) is left alone.
        let path_at = scrub_send_error("https://api.example.com/path@x", "tok");
        assert_eq!(path_at, "https://api.example.com/path@x");
    }

    fn pct_encode(value: &str) -> String {
        value
            .bytes()
            .map(|b| format!("%{b:02X}"))
            .collect::<Vec<_>>()
            .join("")
    }

    #[test]
    fn scrub_send_error_removes_encoded_token_and_proxy_credentials() {
        let token = "123456:test-token-do-not-print";
        let encoded = pct_encode(token);
        // Percent-encoded token in a URL path (Telegram-style /bot<token>/).
        let in_url = scrub_send_error(
            &format!("failed https://api.example.com/bot{encoded}/sendMessage"),
            token,
        );
        assert!(!in_url.contains(token), "{in_url}");
        assert!(!in_url.contains(&encoded), "{in_url}");
        assert!(!in_url.contains("test-token-do-not-print"), "{in_url}");
        assert!(in_url.contains("https://***"), "{in_url}");
        // Percent-encoded token bare (no URL).
        let bare = scrub_send_error(&format!("upstream echoed {encoded} back"), token);
        assert!(!bare.contains(&encoded), "{bare}");
        assert!(!bare.contains(token), "{bare}");
        // Proxy credentials smuggled in a query (nested URL userinfo).
        let in_query = scrub_send_error(
            "failed https://api.example.com/send?next=https://proxyuser:hunter2@up.example/x",
            token,
        );
        assert!(!in_query.contains("hunter2"), "{in_query}");
        assert!(!in_query.contains("proxyuser"), "{in_query}");
        assert!(!in_query.contains('?'), "{in_query}");
        // Proxy `user:pass@` shape inside the path.
        let in_path = scrub_send_error(
            "failed https://api.example.com/proxy/user:hunter2@up.example/send",
            token,
        );
        assert!(!in_path.contains("hunter2"), "{in_path}");
        assert!(in_path.contains("https://***"), "{in_path}");
        // Benign provider detail without URLs/tokens passes through.
        let benign = scrub_send_error("Bad Request: chat not found", token);
        assert_eq!(benign, "Bad Request: chat not found");
    }

    #[tokio::test]
    async fn telegram_send_to_closed_port_error_contains_no_token() {
        let home = seeded_home();
        let api_base = format!("http://{}", closed_loopback_addr());
        let secrets = secrets_for(home.path(), &[("TELEGRAM_API_BASE", &api_base)]);
        let plan = resolve_send_plan(
            "telegram:-100123",
            "deploy ok",
            home.path(),
            &secrets,
            vec![],
        )
        .expect("plan");
        let err = deliver_send(&plan, &secrets)
            .await
            .expect_err("closed port must fail");
        // This string is what run_send prints to stderr and, in
        // --json mode, into {"error": ...}; both must be clean.
        assert!(!err.contains("123456:test-token-do-not-print"), "{err}");
        assert!(!err.contains("test-token-do-not-print"), "{err}");
        assert!(!err.contains("/bot"), "{err}");
        assert!(err.contains("telegram send request failed:"), "{err}");
        assert!(err.contains("connect failure"), "{err}");
        let scrubbed = scrub_send_error(&err, &plan.token);
        assert_eq!(scrubbed, err);
    }

    #[tokio::test]
    async fn discord_and_slack_closed_port_errors_contain_no_credentials() {
        for (platform, env_body, base_env, target) in [
            (
                "discord",
                "DISCORD_BOT_TOKEN=discord-secret-token\nDISCORD_HOME_CHANNEL=123\n",
                "DISCORD_API_BASE",
                "discord:123",
            ),
            (
                "slack",
                "SLACK_BOT_TOKEN=slack-secret-token\nSLACK_HOME_CHANNEL=C123\n",
                "SLACK_API_BASE",
                "slack:C123",
            ),
        ] {
            let home = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(home.path().join(".env"), env_body).expect("env");
            // Userinfo in the configured base must not leak either.
            let api_base = format!("http://baseuser:basepass-secret@{}", closed_loopback_addr());
            let secrets = secrets_for(home.path(), &[(base_env, &api_base)]);
            let plan = resolve_send_plan(target, "deploy ok", home.path(), &secrets, vec![])
                .expect("plan");
            let err = deliver_send(&plan, &secrets)
                .await
                .expect_err("closed port must fail");
            assert!(!err.contains(&plan.token), "{platform}: {err}");
            assert!(!err.contains("basepass-secret"), "{platform}: {err}");
            assert!(!err.contains("baseuser"), "{platform}: {err}");
            assert!(!err.contains('@'), "{platform}: {err}");
            assert!(err.contains("connect failure"), "{platform}: {err}");
        }
    }

    #[tokio::test]
    async fn telegram_provider_error_detail_is_scrubbed_of_token() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = vec![0u8; 8192];
            let mut got = String::new();
            loop {
                let n = stream.read(&mut buf).expect("read");
                if n == 0 {
                    break;
                }
                got.push_str(&String::from_utf8_lossy(&buf[..n]));
                if got.contains("\r\n\r\n") {
                    let head_end = got.find("\r\n\r\n").expect("head") + 4;
                    let len: usize = got[..head_end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse().ok())
                        })
                        .unwrap_or(0);
                    if got.len() >= head_end + len {
                        break;
                    }
                }
            }
            let body =
                r#"{"ok":false,"description":"unauthorized bot123456:test-token-do-not-print"}"#;
            write!(
                stream,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("write");
        });
        let home = seeded_home();
        let api_base = format!("http://{addr}");
        let secrets = secrets_for(home.path(), &[("TELEGRAM_API_BASE", &api_base)]);
        let plan = resolve_send_plan(
            "telegram:-100123",
            "deploy ok",
            home.path(),
            &secrets,
            vec![],
        )
        .expect("plan");
        let err = deliver_send(&plan, &secrets)
            .await
            .expect_err("401 must fail");
        drop(server);
        assert!(!err.contains("test-token-do-not-print"), "{err}");
        assert!(!err.contains("123456:test-token-do-not-print"), "{err}");
        assert!(
            err.contains("telegram send failed (401 Unauthorized)"),
            "{err}"
        );
        assert!(err.contains("unauthorized bot***"), "{err}");
    }

    #[tokio::test]
    async fn fallback_add_list_remove_clear_persistence() {
        let home = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-main\nfallback_model:\n  - provider: anthropic\n    model: claude-legacy\n",
        )
        .expect("seed config");
        // Legacy entry is visible before any write (merged chain).
        let doc = read_config(home.path()).expect("read");
        let (chain, dropped) = read_fallback_chain(&doc);
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].model, "claude-legacy");
        assert!(dropped.is_empty());

        assert_eq!(
            run_fallback(
                &words(&["add", "google", "gemini-2.5"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after add");
        assert!(
            doc.get("fallback_model").is_none(),
            "legacy key dropped on write"
        );
        let (chain, _) = read_fallback_chain(&doc);
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[1].provider, "google");

        // Duplicate add is a named skip, still success, no growth.
        assert_eq!(
            run_fallback(
                &words(&["add", "google", "gemini-2.5"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after dup");
        assert_eq!(read_fallback_chain(&doc).0.len(), 2);

        // Primary itself cannot be added as its own fallback.
        assert_eq!(
            run_fallback(
                &words(&["add", "openai", "gpt-main"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after primary");
        assert_eq!(read_fallback_chain(&doc).0.len(), 2);

        assert_eq!(
            run_fallback(
                &words(&["remove", "1"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after remove");
        let (chain, _) = read_fallback_chain(&doc);
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].provider, "google");

        // Clear without --yes prompts; declining changes nothing.
        // (The unattended refusal needs a non-terminal stdin, which
        // a test process cannot assume, so the prompt seam carries
        // this case.)
        let mut clear_input = std::io::Cursor::new(b"n\n".to_vec());
        let mut clear_out: Vec<u8> = Vec::new();
        assert_eq!(
            fallback_clear_prompt(home.path(), &mut clear_input, &mut clear_out),
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after declined clear");
        assert_eq!(read_fallback_chain(&doc).0.len(), 1);
        assert_eq!(
            run_fallback(
                &words(&["clear", "--yes"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read after clear");
        assert!(read_fallback_chain(&doc).0.is_empty());
        assert_eq!(
            run_fallback(
                &words(&["list"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::SUCCESS
        );
    }

    #[tokio::test]
    async fn fallback_check_flags_dropped_entries() {
        let home = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "fallback_providers:\n  - provider: openai\n  - model: orphan\n",
        )
        .expect("seed");
        assert_eq!(
            run_fallback(
                &words(&["check"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::FAILURE
        );
        assert_eq!(
            run_fallback(
                &words(&["check", "--live"]),
                home.path(),
                &secrets_for(home.path(), &[])
            )
            .await,
            ExitCode::FAILURE
        );
    }

    /// OpenAI-shaped loopback stub: serves `rounds` single
    /// chat-completions responses reporting `model`, returns the
    /// concatenated raw requests for assertions.
    fn chat_stub_server(
        model: &'static str,
        rounds: usize,
    ) -> (std::net::SocketAddr, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = std::thread::spawn(move || {
            let mut got = String::new();
            for _ in 0..rounds {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = vec![0u8; 8192];
                let mut one = String::new();
                loop {
                    let n = stream.read(&mut buf).expect("read");
                    if n == 0 {
                        break;
                    }
                    one.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if one.contains("\r\n\r\n") {
                        let head_end = one.find("\r\n\r\n").expect("head") + 4;
                        let len: usize = one[..head_end]
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if one.len() >= head_end + len {
                            break;
                        }
                    }
                }
                let body = serde_json::json!({
                    "id": "chatcmpl-probe",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })
                .to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .expect("write");
                got.push_str(&one);
            }
            got
        });
        (addr, server)
    }

    #[tokio::test]
    async fn fallback_live_checks_each_endpoint() {
        // F2 RED: two loopback servers, one answering with the requested
        // model and one with a different model. Both get hit, exactly one
        // row fails, the exit is nonzero, and the credential sentinel
        // appears nowhere in the rendered report.
        let (addr_ok, server_ok) = chat_stub_server("probe-model-a", 2);
        let (addr_bad, server_bad) = chat_stub_server("wrong-model", 2);
        let home = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            format!(
                "fallback_providers:\n  - provider: openai\n    model: probe-model-a\n    base_url: http://{addr_ok}\n  - provider: openai\n    model: probe-model-b\n    base_url: http://{addr_bad}\n"
            ),
        )
        .expect("seed");
        let secrets = secrets_for(home.path(), &[("OPENAI_API_KEY", "sentinel-credential-9")]);
        let (rows, dropped) = probe_fallback_chain(home.path(), &secrets).await;
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].inference_ready, Some(true));
        assert_eq!(rows[1].inference_ready, Some(false));
        assert_eq!(rows[1].error_class.as_deref(), Some("model_mismatch"));
        assert_eq!(
            fallback_check_live(home.path(), &secrets, false).await,
            ExitCode::FAILURE
        );
        // Two requests per endpoint (probe round + check round), each a
        // chat-completions POST for the entry's own model.
        for (server, want) in [(server_ok, "probe-model-a"), (server_bad, "probe-model-b")] {
            let requests = server.join().expect("server done");
            assert_eq!(
                requests.match_indices("POST /chat/completions").count(),
                2,
                "{requests}"
            );
            assert!(requests.contains(want), "{requests}");
        }
        let mut rendered = Vec::new();
        render_fallback_live_report(&mut rendered, &rows, &dropped, false).expect("render");
        let text = String::from_utf8(rendered).expect("utf8");
        assert!(!text.contains("sentinel-credential-9"), "{text}");
    }

    #[test]
    fn fallback_live_alias_rules_match_snapshots_routers_and_tags() {
        // Exact and case-insensitive matches.
        assert!(answered_by_requested_model("gpt-4o", "gpt-4o"));
        assert!(answered_by_requested_model("GPT-4o", "gpt-4o"));
        // Dated snapshots and -latest pointers.
        assert!(answered_by_requested_model("gpt-4o", "gpt-4o-2024-08-06"));
        assert!(answered_by_requested_model("gpt-4o", "gpt-4o-20240806"));
        assert!(answered_by_requested_model(
            "claude-sonnet-4",
            "claude-sonnet-4-20250514"
        ));
        assert!(answered_by_requested_model("gpt-4o", "gpt-4o-latest"));
        // Another model is another model.
        assert!(!answered_by_requested_model("gpt-4o", "gpt-4o-mini"));
        assert!(!answered_by_requested_model("probe-model-b", "wrong-model"));
        // Namespaces compare when both carry one; a router may drop it.
        assert!(!answered_by_requested_model("org-a/m", "org-b/m"));
        assert!(answered_by_requested_model("org-a/m", "org-a/m-2024-01-01"));
        assert!(answered_by_requested_model(
            "anthropic/claude-x",
            "claude-x"
        ));
        // A reported tag must match; a router may drop it.
        assert!(!answered_by_requested_model("qwen3:8b", "qwen3:32b"));
        assert!(answered_by_requested_model("qwen3:8b", "qwen3:8b"));
        assert!(answered_by_requested_model("x/llama-3:free", "llama-3"));
        // Router meta-models match vacuously.
        assert!(answered_by_requested_model(
            "openrouter/auto",
            "anything-at-all"
        ));
        assert!(answered_by_requested_model("[m]@preset/slug", "other"));
        // Vertex publisher paths fold to the publisher.
        assert!(answered_by_requested_model(
            "projects/p/locations/l/publishers/google/models/gemini-2.0",
            "google/gemini-2.0"
        ));
    }

    #[tokio::test]
    async fn fallback_live_unprobed_rows_keep_honest_status() {
        // auto stays static, bedrock has no Rust wire, and the
        // keyless OpenAI row fails auth. Nothing here sends a
        // request (no servers exist); the keyless row still fails
        // the gate.
        let home = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "fallback_providers:\n  - provider: auto\n    model: whatever\n  - provider: bedrock\n    model: amazon.nova\n  - provider: openai\n    model: no-key-model\n",
        )
        .expect("seed");
        let secrets = secrets_for(home.path(), &[]);
        let (rows, dropped) = probe_fallback_chain(home.path(), &secrets).await;
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].live_status, "ready (static)");
        assert!(rows[0].ready);
        assert_eq!(rows[1].live_status, "unsupported");
        assert!(rows[1].ready);
        assert!(rows[1].error.contains("bedrock"), "{}", rows[1].error);
        assert_eq!(rows[2].live_status, "auth");
        assert!(!rows[2].ready);
        assert_eq!(rows[2].error_class.as_deref(), Some("auth"));
        assert_eq!(
            fallback_check_live(home.path(), &secrets, true).await,
            ExitCode::FAILURE
        );
        // JSON keeps the static fields and carries the live
        // verdict per row.
        let mut rendered = Vec::new();
        render_fallback_live_report(&mut rendered, &rows, &dropped, true).expect("render");
        let payload: serde_json::Value = serde_json::from_slice(&rendered).expect("json");
        assert_eq!(payload["live"], serde_json::json!(true));
        assert_eq!(payload["ready"], serde_json::json!(false));
        assert_eq!(
            payload["entries"][0]["status"],
            serde_json::json!("ready (static)")
        );
        assert_eq!(
            payload["entries"][1]["live_status"],
            serde_json::json!("unsupported")
        );
        assert_eq!(
            payload["entries"][2]["live_status"],
            serde_json::json!("auth")
        );
        assert!(
            payload["entries"][2]["error"]
                .as_str()
                .unwrap()
                .contains("OPENAI_API_KEY"),
            "{payload}"
        );
    }

    #[test]
    fn fallback_picker_strips_control_characters_from_labels() {
        let mut input: &[u8] = b"\n";
        let mut out: Vec<u8> = Vec::new();
        let picked = choose_numbered(
            &mut input,
            &mut out,
            "Pick\u{1b}[31mTitle",
            &["model\u{1b}[31m\nForged row".to_owned()],
        )
        .expect("picker");
        assert_eq!(picked, None);
        let text = String::from_utf8(out).expect("utf8 picker output");
        assert!(
            text.chars().all(|c| !c.is_control() || c == '\n'),
            "no control characters survive: {text:?}"
        );
        assert!(text.contains("Pick [31mTitle"), "{text}");
        assert!(text.contains("1. model [31m Forged row"), "{text}");
    }

    #[test]
    fn fallback_picker_cancel_and_commit() {
        use std::io::Cursor;
        let home = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-main\nfallback_providers:\n  - provider: anthropic\n    model: claude-legacy\n",
        )
        .expect("seed config");
        std::fs::write(home.path().join("auth.json"), "{\"providers\":{}}\n").expect("seed auth");
        let secrets = secrets_for(home.path(), &[]);
        let config_before = std::fs::read(home.path().join("config.yaml")).expect("read config");
        let auth_before = std::fs::read(home.path().join("auth.json")).expect("read auth");
        let doc_before = read_config(home.path()).expect("read doc");

        // Blank at the provider row cancels; every byte preserved.
        let mut input = Cursor::new(b"\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let code = fallback_add_pick(home.path(), &secrets, None, None, &mut input, &mut out);
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Cancelled — no change."), "{text}");
        assert_eq!(
            std::fs::read(home.path().join("config.yaml")).expect("reread config"),
            config_before
        );
        assert_eq!(
            std::fs::read(home.path().join("auth.json")).expect("reread auth"),
            auth_before
        );

        // Stale picked identity: the entry vanished before commit.
        let stale = read_fallback_chain(&doc_before).0[0].identity();
        std::fs::write(
            home.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-main\nfallback_providers: []\n",
        )
        .expect("rewrite config");
        let stale_bytes = std::fs::read(home.path().join("config.yaml")).expect("read stale");
        let mut out: Vec<u8> = Vec::new();
        let code = fallback_remove_picked(home.path(), &stale, &mut out);
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Cancelled — no change."), "{text}");
        assert_eq!(
            std::fs::read(home.path().join("config.yaml")).expect("reread stale"),
            stale_bytes
        );
        std::fs::write(home.path().join("config.yaml"), &config_before).expect("restore config");

        // Valid provider + model rows commit through the explicit-add
        // path; the primary model and auth profile stay untouched.
        let mut input = Cursor::new(b"1\n1\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let code = fallback_add_pick(home.path(), &secrets, None, None, &mut input, &mut out);
        assert_eq!(code, ExitCode::SUCCESS);
        let doc = read_config(home.path()).expect("read after pick add");
        assert_eq!(doc.get("model"), doc_before.get("model"));
        assert_eq!(
            std::fs::read(home.path().join("auth.json")).expect("auth after add"),
            auth_before
        );
        let (chain, _) = read_fallback_chain(&doc);
        assert_eq!(chain.len(), 2);
        assert!(
            chain
                .iter()
                .any(|e| e.provider == "openai" && e.model == "gpt-4o-mini"),
            "{chain:?}"
        );

        // EOF at the remove picker is a clean cancel.
        let before_remove = std::fs::read(home.path().join("config.yaml")).expect("read before");
        let mut input = Cursor::new(Vec::<u8>::new());
        let mut out: Vec<u8> = Vec::new();
        assert_eq!(
            fallback_remove_pick(home.path(), &mut input, &mut out),
            ExitCode::SUCCESS
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Cancelled — no change."), "{text}");
        assert_eq!(
            std::fs::read(home.path().join("config.yaml")).expect("reread before"),
            before_remove
        );

        // A valid remove row commits; title and cancel row are shown.
        let mut input = Cursor::new(b"2\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        assert_eq!(
            fallback_remove_pick(home.path(), &mut input, &mut out),
            ExitCode::SUCCESS
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Select a fallback to remove:"), "{text}");
        assert!(text.contains("0. Cancel"), "{text}");
        assert!(text.contains("Removed fallback"), "{text}");
        let doc = read_config(home.path()).expect("read after pick remove");
        assert_eq!(doc.get("model"), doc_before.get("model"));
        assert_eq!(
            std::fs::read(home.path().join("auth.json")).expect("auth after remove"),
            auth_before
        );
        let (chain, _) = read_fallback_chain(&doc);
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].provider, "anthropic");
    }

    #[test]
    fn fallback_clear_prompt_accepts_only_yes() {
        use std::io::Cursor;
        fn clear_case(input: &[u8]) -> (ExitCode, String, usize) {
            let home = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(
                home.path().join("config.yaml"),
                "model:\n  provider: openai\n  default: gpt-main\nfallback_providers:\n  - provider: anthropic\n    model: claude-legacy\n",
            )
            .expect("seed config");
            let mut reader = Cursor::new(input.to_vec());
            let mut out: Vec<u8> = Vec::new();
            let code = fallback_clear_prompt(home.path(), &mut reader, &mut out);
            let text = String::from_utf8(out).expect("utf8");
            let doc = read_config(home.path()).expect("read after clear prompt");
            (code, text, read_fallback_chain(&doc).0.len())
        }
        for accept in [&b"y\n"[..], &b"yes\n"[..], &b"YES\n"[..]] {
            let (code, text, remaining) = clear_case(accept);
            assert_eq!(code, ExitCode::SUCCESS, "{text}");
            assert_eq!(remaining, 0, "{text}");
            assert!(text.contains("Current fallback chain"), "{text}");
            assert!(text.contains("Clear all entries? [y/N]: "), "{text}");
        }
        for decline in [&b"n\n"[..], &b"\n"[..], &b""[..], &b"yeah\n"[..]] {
            let (code, text, remaining) = clear_case(decline);
            assert_eq!(code, ExitCode::SUCCESS, "{text}");
            assert_eq!(remaining, 1, "{text}");
            assert!(text.contains("Cancelled — no change."), "{text}");
        }
    }

    fn git_ok(dir: &Path, argv: &[&str]) {
        let out = std::process::Command::new("git")
            .args(argv)
            .current_dir(dir)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn git_out(dir: &Path, argv: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .args(argv)
            .current_dir(dir)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {argv:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    #[test]
    fn worktree_create_list_remove_in_temp_repo() {
        let repo = tempfile::TempDir::new().expect("repo");
        let home = tempfile::TempDir::new().expect("home");
        git_ok(repo.path(), &["init", "-q"]);
        git_ok(repo.path(), &["config", "user.email", "t@example.test"]);
        git_ok(repo.path(), &["config", "user.name", "Tester"]);
        std::fs::write(repo.path().join("f.txt"), "hi\n").expect("file");
        git_ok(repo.path(), &["add", "."]);
        git_ok(repo.path(), &["commit", "-qm", "init"]);

        let repo_arg = repo.path().to_string_lossy().into_owned();
        assert_eq!(
            run_worktree(
                &words(&["create", "feat-x", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        let tree = home.path().join("worktrees").join("feat-x");
        assert!(tree.join("f.txt").is_file(), "worktree checked out");

        assert_eq!(
            run_worktree(
                &words(&["list", "--repo", &repo_arg, "--json"]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        let trees = git_worktree_list(repo.path()).expect("list");
        assert!(
            trees.iter().any(|t| t.path == tree.to_string_lossy()),
            "{trees:?}"
        );
        assert!(
            trees
                .iter()
                .any(|t| t.branch.as_deref() == Some("refs/heads/feat-x"))
        );

        // Traversal names are refused before any git call.
        assert_eq!(
            run_worktree(
                &words(&["create", "../evil", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::FAILURE
        );
        assert!(!home.path().join("evil").exists());

        assert_eq!(
            run_worktree(
                &words(&["remove", "feat-x", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        assert!(!tree.exists(), "worktree removed");
        assert_eq!(
            run_worktree(
                &words(&["prune", "--repo", &repo_arg, "--dry-run"]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn worktree_restore_roundtrip_reports_branch() {
        // Usage first: restore without a name changes nothing.
        let home = tempfile::TempDir::new().expect("home");
        assert_eq!(
            run_worktree(&words(&["restore"]), home.path()),
            ExitCode::FAILURE
        );

        let repo = tempfile::TempDir::new().expect("repo");
        git_ok(repo.path(), &["init", "-q"]);
        git_ok(repo.path(), &["config", "user.email", "t@example.test"]);
        git_ok(repo.path(), &["config", "user.name", "Tester"]);
        std::fs::write(repo.path().join("f.txt"), "base\n").expect("file");
        git_ok(repo.path(), &["add", "."]);
        git_ok(repo.path(), &["commit", "-qm", "init"]);
        let head = git_out(repo.path(), &["rev-parse", "HEAD"]);
        let head = head.trim();
        git_ok(repo.path(), &["branch", "saved-br", head]);
        std::fs::write(repo.path().join("f.txt"), "staged\n").expect("staged");
        git_ok(repo.path(), &["add", "f.txt"]);
        let index_tree = git_out(repo.path(), &["write-tree"]);
        let index_commit = git_out(
            repo.path(),
            &[
                "commit-tree",
                index_tree.trim(),
                "-p",
                head,
                "-m",
                "index of cli",
            ],
        );
        // The real index ends at the working state (this fixture
        // never reads it back); the archived states stay exact.
        std::fs::write(repo.path().join("f.txt"), "working\n").expect("working");
        git_ok(repo.path(), &["add", "-A"]);
        let work_tree = git_out(repo.path(), &["write-tree"]);
        let meta = serde_json::json!({
            "version": 1,
            "name": "cli",
            "path": repo.path().to_string_lossy(),
            "repo_root": repo.path().to_string_lossy(),
            "branch": "saved-br",
            "head": head,
            "index_commit": index_commit.trim(),
            "created": 1700000000,
            "reason": "cli test",
            "skipped_untracked": [],
        });
        let message = format!("hermes worktree archive: cli\n\n{meta}\n");
        let w = git_out(
            repo.path(),
            &[
                "commit-tree",
                work_tree.trim(),
                "-p",
                head,
                "-p",
                index_commit.trim(),
                "-m",
                &message,
            ],
        );
        git_ok(
            repo.path(),
            &["update-ref", "refs/hermes/archive/cli", w.trim()],
        );
        let repo_arg = repo.path().to_string_lossy().into_owned();
        assert_eq!(
            run_worktree(
                &words(&["restore", "nope", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::FAILURE
        );
        let dest = home.path().join("restored-cli");
        assert_eq!(
            run_worktree(
                &words(&[
                    "restore",
                    "cli",
                    "--path",
                    dest.to_str().expect("utf8 dest"),
                    "--repo",
                    &repo_arg
                ]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(std::fs::read(dest.join("f.txt")).expect("f"), b"working\n");
    }

    /// Temp repo on `main` with user config (no remotes, so the
    /// local trunk judges merged state).
    fn prune_repo() -> tempfile::TempDir {
        let repo = tempfile::TempDir::new().expect("repo");
        git_ok(repo.path(), &["init", "-q"]);
        git_ok(repo.path(), &["symbolic-ref", "HEAD", "refs/heads/main"]);
        git_ok(repo.path(), &["config", "user.email", "t@example.test"]);
        git_ok(repo.path(), &["config", "user.name", "Tester"]);
        std::fs::write(repo.path().join("f.txt"), "base\n").expect("file");
        git_ok(repo.path(), &["add", "."]);
        git_ok(repo.path(), &["commit", "-qm", "init"]);
        repo
    }

    fn local_branches(repo: &Path) -> Vec<String> {
        git_out(repo, &["branch", "--format=%(refname:short)"])
            .lines()
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty())
            .collect()
    }

    #[test]
    fn worktree_prune_branches_only_safe_merge() {
        let repo = prune_repo();
        let home = tempfile::TempDir::new().expect("home");
        let repo_arg = repo.path().to_string_lossy().into_owned();
        // Merged and free: reclaimable.
        git_ok(repo.path(), &["checkout", "-qb", "merged-x"]);
        std::fs::write(repo.path().join("f.txt"), "merged\n").expect("edit");
        git_ok(repo.path(), &["commit", "-qam", "merged"]);
        git_ok(repo.path(), &["checkout", "-q", "main"]);
        git_ok(repo.path(), &["merge", "-q", "--no-ff", "merged-x"]);
        // Unique commits: kept.
        git_ok(repo.path(), &["checkout", "-qb", "unmerged-y"]);
        std::fs::write(repo.path().join("f.txt"), "unique\n").expect("edit");
        git_ok(repo.path(), &["commit", "-qam", "unique"]);
        git_ok(repo.path(), &["checkout", "-q", "main"]);
        // Checked out in a worktree: kept.
        let wt_dir = tempfile::TempDir::new().expect("wt parent");
        let checked = wt_dir.path().join("checked");
        git_ok(
            repo.path(),
            &[
                "worktree",
                "add",
                checked.to_str().expect("utf8"),
                "-b",
                "checked-z",
                "main",
            ],
        );

        // Dry run preserves everything.
        assert_eq!(
            run_worktree(
                &words(&["prune", "--branches-only", "--dry-run", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        for kept in ["merged-x", "unmerged-y", "checked-z", "main"] {
            assert!(
                local_branches(repo.path()).contains(&kept.to_owned()),
                "{kept} kept"
            );
        }
        // Live run reclaims only the merged, free branch.
        assert_eq!(
            run_worktree(
                &words(&["prune", "--branches-only", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        let branches = local_branches(repo.path());
        assert!(!branches.contains(&"merged-x".to_owned()), "{branches:?}");
        for kept in ["unmerged-y", "checked-z", "main"] {
            assert!(branches.contains(&kept.to_owned()), "{branches:?}");
        }
        assert!(
            checked.join("f.txt").is_file(),
            "checked-out tree untouched"
        );
    }

    #[test]
    fn worktree_sweep_keeps_uncaptured_tree() {
        let repo = prune_repo();
        let home = tempfile::TempDir::new().expect("home");
        let repo_arg = repo.path().to_string_lossy().into_owned();
        // A tree whose branch is merged but whose content the
        // snapshot cannot capture (embedded repo): the sweep must
        // keep the tree and its branch.
        let wt_dir = tempfile::TempDir::new().expect("wt parent");
        let lane = wt_dir.path().join("lane1");
        git_ok(
            repo.path(),
            &[
                "worktree",
                "add",
                lane.to_str().expect("utf8"),
                "-b",
                "lane1",
                "main",
            ],
        );
        let nested = lane.join("nested");
        std::fs::create_dir(&nested).expect("mkdir");
        git_ok(&nested, &["init", "-q"]);

        assert_eq!(
            run_worktree(&words(&["prune", "--repo", &repo_arg]), home.path()),
            ExitCode::SUCCESS
        );
        assert!(lane.join("f.txt").is_file(), "worktree retained");
        assert!(
            local_branches(repo.path()).contains(&"lane1".to_owned()),
            "branch retained"
        );
        assert!(
            git_out(repo.path(), &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty(),
            "no archive ref on preflight refusal"
        );
    }

    #[test]
    fn worktree_sweep_removes_clean_merged_tree() {
        let repo = prune_repo();
        let home = tempfile::TempDir::new().expect("home");
        let repo_arg = repo.path().to_string_lossy().into_owned();
        let wt_dir = tempfile::TempDir::new().expect("wt parent");
        let lane = wt_dir.path().join("lane2");
        git_ok(
            repo.path(),
            &[
                "worktree",
                "add",
                lane.to_str().expect("utf8"),
                "-b",
                "lane2",
                "main",
            ],
        );

        // Dry run writes no refs and removes nothing.
        assert_eq!(
            run_worktree(
                &words(&["prune", "--dry-run", "--repo", &repo_arg]),
                home.path()
            ),
            ExitCode::SUCCESS
        );
        assert!(lane.join("f.txt").is_file(), "tree kept on dry run");
        assert!(local_branches(repo.path()).contains(&"lane2".to_owned()));
        assert!(
            git_out(repo.path(), &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty(),
            "no archive ref on dry run"
        );
        // Live run snapshots, removes the tree, and reclaims its
        // now-free merged branch.
        assert_eq!(
            run_worktree(&words(&["prune", "--repo", &repo_arg]), home.path()),
            ExitCode::SUCCESS
        );
        assert!(!lane.exists(), "tree removed");
        assert!(
            !local_branches(repo.path()).contains(&"lane2".to_owned()),
            "merged branch reclaimed"
        );
        let refs = git_out(repo.path(), &["for-each-ref", "refs/hermes/archive/"]);
        assert!(refs.contains("lane2"), "{refs}");
        // The archive restores the removed tree.
        let back = wt_dir.path().join("lane2-back");
        let restored = crate::worktree_archive::restore_archive(repo.path(), "lane2", Some(&back))
            .expect("restore");
        assert_eq!(std::fs::read(back.join("f.txt")).expect("f"), b"base\n");
        assert_eq!(restored.branch.as_deref(), Some("lane2"));
    }

    #[test]
    fn worktree_sweep_keeps_dirty_and_detached_trees() {
        let repo = prune_repo();
        let home = tempfile::TempDir::new().expect("home");
        let repo_arg = repo.path().to_string_lossy().into_owned();
        let wt_dir = tempfile::TempDir::new().expect("wt parent");
        // Tracked dirt is real work: kept without snapshotting.
        let dirty = wt_dir.path().join("dirty");
        git_ok(
            repo.path(),
            &[
                "worktree",
                "add",
                dirty.to_str().expect("utf8"),
                "-b",
                "dirty-br",
                "main",
            ],
        );
        std::fs::write(dirty.join("f.txt"), "dirty\n").expect("dirt");
        // A detached tree is not on any branch: kept.
        let head = git_out(repo.path(), &["rev-parse", "HEAD"]);
        let loose = wt_dir.path().join("loose");
        git_ok(
            repo.path(),
            &[
                "worktree",
                "add",
                "--detach",
                loose.to_str().expect("utf8"),
                head.trim(),
            ],
        );

        assert_eq!(
            run_worktree(&words(&["prune", "--repo", &repo_arg]), home.path()),
            ExitCode::SUCCESS
        );
        assert_eq!(std::fs::read(dirty.join("f.txt")).expect("f"), b"dirty\n");
        assert!(loose.join("f.txt").is_file(), "detached tree kept");
        assert!(local_branches(repo.path()).contains(&"dirty-br".to_owned()));
        assert!(
            git_out(repo.path(), &["for-each-ref", "refs/hermes/archive/"])
                .trim()
                .is_empty(),
            "kept trees are not snapshotted"
        );
    }

    #[test]
    fn config_migrate_applies_ladder_with_backup_and_dry_run_writes_nothing() {
        let home = tempfile::TempDir::new().expect("home");
        let config = home.path().join("config.yaml");
        let seed = "_config_version: 12\nstt:\n  provider: deepgram\n  model: nova-2\n";
        std::fs::write(&config, seed).expect("seed");

        // Dry run: file byte-identical, no backup.
        assert_eq!(
            run_config_migrate(&words(&["--dry-run"]), home.path()),
            ExitCode::SUCCESS
        );
        assert_eq!(std::fs::read_to_string(&config).expect("read"), seed);
        assert!(!home.path().join("config.yaml.bak-v12").exists());

        // Apply: ladder runs (v14 moves stt.model to stt.provider
        // section), stamp reaches current, backup exists.
        assert_eq!(run_config_migrate(&[], home.path()), ExitCode::SUCCESS);
        let doc = read_config(home.path()).expect("read migrated");
        assert_eq!(
            doc.get("_config_version").and_then(Value::as_u64),
            Some(hermes_config::CURRENT_CONFIG_VERSION as u64)
        );
        assert!(
            doc.get("stt").and_then(|s| s.get("model")).is_none(),
            "v14 legacy stt.model removed: {doc}"
        );
        assert!(
            home.path().join("config.yaml.bak-v12").is_file(),
            "backup written"
        );

        // Up-to-date config is a clean no-op.
        assert_eq!(run_config_migrate(&[], home.path()), ExitCode::SUCCESS);
    }

    #[test]
    fn migrate_xai_preview_apply_roundtrip() {
        let home = tempfile::TempDir::new().expect("home");
        let config = home.path().join("config.yaml");
        let seed = "principal:\n  model: grok-4-0709\n  provider: xai\nauxiliary:\n  vision:\n    model: x-ai/grok-4-fast-non-reasoning\n    provider: xai\n  notes:\n    model: gpt-4o-mini\n";
        std::fs::write(&config, seed).expect("seed");

        // Dry run: exact bytes kept, no backup created.
        assert_eq!(migrate_xai(home.path(), false, true), ExitCode::SUCCESS);
        assert_eq!(std::fs::read_to_string(&config).expect("read"), seed);
        assert!(!home.path().join("backups/config").exists());

        // Apply: two replacements, sibling `none` only on the
        // non-reasoning auxiliary slot, backup preserves the seed.
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        let doc = read_config(home.path()).expect("read migrated");
        assert_eq!(
            doc.pointer("/principal/model").and_then(Value::as_str),
            Some("grok-4.3")
        );
        assert_eq!(doc.pointer("/principal/reasoning_effort"), None);
        assert_eq!(
            doc.pointer("/auxiliary/vision/model")
                .and_then(Value::as_str),
            Some("grok-4.3")
        );
        assert_eq!(
            doc.pointer("/auxiliary/vision/reasoning_effort")
                .and_then(Value::as_str),
            Some("none")
        );
        assert_eq!(
            doc.pointer("/auxiliary/notes/model")
                .and_then(Value::as_str),
            Some("gpt-4o-mini")
        );
        assert_eq!(doc.pointer("/auxiliary/notes/reasoning_effort"), None);
        let backup_dir = home.path().join("backups/config");
        let backups: Vec<PathBuf> = std::fs::read_dir(&backup_dir)
            .expect("backup dir")
            .map(|entry| entry.expect("backup entry").path())
            .collect();
        assert_eq!(backups.len(), 1, "{backups:?}");
        assert_eq!(
            std::fs::read_to_string(&backups[0]).expect("backup read"),
            seed
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&backups[0])
                .expect("backup metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "private backup");
        }

        // Second apply: no matches left, still success, no new backup.
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        let backups_after: Vec<PathBuf> = std::fs::read_dir(&backup_dir)
            .expect("backup dir again")
            .map(|entry| entry.expect("backup entry").path())
            .collect();
        assert_eq!(backups_after.len(), 1, "{backups_after:?}");

        // Main slots keep their raw shape and route prefix; reasoning
        // policy is left unchanged, with an advisory for the operator.
        let home2 = tempfile::TempDir::new().expect("home2");
        let seed2 = "model: \" xai/grok-4-1-fast-non-reasoning \"\n";
        std::fs::write(home2.path().join("config.yaml"), seed2).expect("seed2");
        assert_eq!(migrate_xai(home2.path(), true, false), ExitCode::SUCCESS);
        let doc2 = read_config(home2.path()).expect("read migrated2");
        assert_eq!(
            doc2.get("model").and_then(Value::as_str),
            Some("xai/grok-4.3")
        );
        assert_eq!(doc2.get("agent"), None);
        assert!(!home2.path().join("backups/config").exists());

        // Main reasoning is unchanged; the image-gen mapping carries
        // no effort sibling.
        let home3 = tempfile::TempDir::new().expect("home3");
        let seed3 = "model:\n  default: GROK-4-fast-non-reasoning\n  provider: xai\nplugins:\n  image_gen:\n    xai:\n      model: grok-imagine-image-pro\n";
        std::fs::write(home3.path().join("config.yaml"), seed3).expect("seed3");
        assert_eq!(migrate_xai(home3.path(), true, true), ExitCode::SUCCESS);
        let doc3 = read_config(home3.path()).expect("read migrated3");
        assert_eq!(
            doc3.pointer("/model/default").and_then(Value::as_str),
            Some("grok-4.3")
        );
        assert_eq!(doc3.pointer("/model/reasoning_effort"), None);
        assert_eq!(doc3.get("agent"), None);
        assert_eq!(
            doc3.pointer("/plugins/image_gen/xai/model")
                .and_then(Value::as_str),
            Some("grok-imagine-image-quality")
        );
        assert_eq!(
            doc3.pointer("/plugins/image_gen/xai/reasoning_effort"),
            None
        );
    }

    #[test]
    fn migrate_xai_main_route_is_explicit_and_custom_aware() {
        let cases = [
            (
                json!({"model": {"provider": "xai", "default": "grok-3"}}),
                true,
            ),
            (
                json!({"model": {"provider": " X.AI ", "default": "grok-3"}}),
                true,
            ),
            (
                json!({"model": {"provider": "grok-oauth", "default": "grok-3"}}),
                true,
            ),
            (json!({"provider": "xai", "model": "grok-3"}), true),
            (
                json!({"provider": "xai", "model": {"provider": "", "default": "grok-3"}}),
                true,
            ),
            (json!({"model": {"default": "grok-3"}}), false),
            (
                json!({"model": {"provider": "auto", "default": "grok-3"}}),
                false,
            ),
            (
                json!({"model": {"provider": "unknown-local", "default": "grok-3"}}),
                false,
            ),
            (
                json!({"model": {"provider": "custom", "base_url": "http://localhost:8000/v1", "default": "grok-3"}}),
                false,
            ),
            (
                json!({"model": {"provider": "openrouter", "default": "X-AI/grok-3"}}),
                true,
            ),
            (
                json!({"model": {"provider": "grok", "default": "grok-3"}, "providers": {"grok": {"base_url": "https://relay.example/v1"}}}),
                false,
            ),
            (
                json!({"model": {"provider": "xai", "default": "grok-3"}, "providers": {"XAI": {"base_url": "https://api.x.ai/v1"}}}),
                true,
            ),
            (
                json!({"model": {"provider": "xai", "default": "grok-3"}, "providers": {"xai": {"base_url": "https://api.x.ai.attacker.invalid/v1"}}}),
                false,
            ),
            (
                json!({"model": {"provider": "xai", "default": "grok-3"}, "providers": {"xai": {"base_url": "https://relay.example/v1", "enabled": false}}}),
                true,
            ),
            // The pinned Python migration checks only the written provider name.
            (
                json!({"model": {"provider": "grok", "default": "grok-3"}, "providers": {"xai": {"base_url": "https://relay.example/v1"}}}),
                true,
            ),
            (
                json!({"model": {"provider": "xai", "default": "grok-3"}, "providers": {"xai": {"timeout": 90}}}),
                true,
            ),
        ];
        for (doc, expected) in cases {
            let refs = retired_xai_refs(&doc);
            assert_eq!(!refs.is_empty(), expected, "route selection for {doc}");
        }
    }

    #[test]
    fn migrate_xai_main_slots_preserve_prefix_shape_and_agent_settings() {
        let cases = [
            (
                json!({"model": " xAI/grok-4-fast-non-reasoning "}),
                "model",
                json!({"model": "xAI/grok-4.3"}),
            ),
            (
                json!({"model": {"provider": "xai", "model": "grok-code-fast-1"}}),
                "model.model",
                json!({"model": {"provider": "xai", "model": "grok-4.3"}}),
            ),
            (
                json!({"model": {"provider": "xai", "default": "", "model": "grok-3"}}),
                "model.model",
                json!({"model": {"provider": "xai", "default": "", "model": "grok-4.3"}}),
            ),
            (
                json!({"model": {"provider": "xai", "name": "grok-3"}}),
                "model.name",
                json!({"model": {"provider": "xai", "name": "grok-4.3"}}),
            ),
            (
                json!({"model": {"default": {"provider": "xai", "model": "grok-3", "timeout": 42}}}),
                "model.default.model",
                json!({"model": {"default": {"provider": "xai", "model": "grok-4.3", "timeout": 42}}}),
            ),
            (
                json!({"model": {"default": {"provider": "xai", "default": "grok-3"}}}),
                "model.default.default",
                json!({"model": {"default": {"provider": "xai", "default": "grok-4.3"}}}),
            ),
            (
                json!({"model": {"provider": "openrouter", "default": "x-ai/grok-3"}}),
                "model.default",
                json!({"model": {"provider": "openrouter", "default": "x-ai/grok-4.3"}}),
            ),
        ];
        for (mut doc, expected_path, mut expected) in cases {
            doc["agent"] =
                json!({"reasoning_effort": "high", "reasoning_overrides": {"other-model": "low"}});
            expected["agent"] = doc["agent"].clone();
            doc["unrelated"] = json!({"keep": [1, "literal ${KEEP_ME}", true]});
            expected["unrelated"] = doc["unrelated"].clone();
            let refs = retired_xai_refs(&doc);
            assert_eq!(refs.len(), 1, "one active main slot in {doc}");
            assert_eq!(refs[0].path, expected_path);
            apply_retired_ref(&mut doc, &refs[0]);
            assert_eq!(doc, expected, "rewrite only the active scalar");
            assert!(retired_xai_refs(&doc).is_empty(), "migration is idempotent");
        }
        let inactive = json!({"model": {"provider": "xai", "default": "current-model", "model": "grok-3", "name": "grok-3"}});
        assert!(
            retired_xai_refs(&inactive).is_empty(),
            "inactive aliases are untouched"
        );
    }

    #[test]
    fn migrate_xai_primary_does_not_touch_managed_reasoning_policy() {
        let managed = tempfile::tempdir().expect("managed scope");
        std::fs::write(
            managed.path().join("config.yaml"),
            "agent:\n  reasoning_effort: high\n",
        )
        .expect("seed managed policy");
        let scope =
            hermes_config::managed_scope::ManagedScope::load(managed.path(), true).expect("scope");
        let before = json!({"model": {"provider": "xai", "default": "grok-4-fast-non-reasoning"}, "agent": {"reasoning_effort": "high"}});
        let mut after = before.clone();
        for found in retired_xai_refs(&before) {
            apply_retired_ref(&mut after, &found);
        }
        assert!(
            scope.ensure_config_edit(&before, &after).is_ok(),
            "migration changes the model, not the locked reasoning policy"
        );
        assert_eq!(after["agent"], before["agent"]);
        std::fs::write(
            managed.path().join("config.yaml"),
            "model:\n  default: grok-3\n",
        )
        .expect("seed managed model");
        let scope =
            hermes_config::managed_scope::ManagedScope::load(managed.path(), true).expect("scope");
        assert!(
            scope.ensure_config_edit(&before, &after).is_err(),
            "managed model changes still fail closed"
        );
    }

    #[test]
    fn migrate_xai_preserves_unknown_routes_and_raw_environment_references() {
        let home = tempfile::tempdir().expect("home");
        let path = home.path().join("config.yaml");
        let seed = "# Unknown main route belongs to the user\nmodel:\n  provider: private-local\n  default: grok-3\nauxiliary:\n  vision:\n    model: ${AUX_MODEL}\nagent:\n  reasoning_effort: high\n";
        std::fs::write(&path, seed).expect("seed");
        assert_eq!(migrate_xai(home.path(), false, true), ExitCode::SUCCESS);
        assert_eq!(std::fs::read_to_string(&path).expect("preview bytes"), seed);
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        assert_eq!(
            std::fs::read_to_string(&path).expect("unchanged bytes"),
            seed
        );
        assert!(
            !home.path().join("backups/config").exists(),
            "no changes means no backup"
        );

        let seed = "model:\n  provider: openrouter\n  default: x-ai/grok-4-fast-non-reasoning\nauxiliary:\n  vision:\n    model: ${AUX_MODEL}\nagent:\n  reasoning_effort: high\nunknown:\n  prompt: |\n    keep these lines\n    with exact string values\n";
        std::fs::write(&path, seed).expect("seed migration");
        let before = read_config(home.path()).expect("before");
        assert_eq!(migrate_xai(home.path(), false, true), ExitCode::SUCCESS);
        assert_eq!(std::fs::read_to_string(&path).expect("preview bytes"), seed);
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        let after = read_config(home.path()).expect("after");
        assert_eq!(after["model"]["default"], json!("x-ai/grok-4.3"));
        assert_eq!(after["agent"], before["agent"]);
        assert_eq!(after["auxiliary"], before["auxiliary"]);
        assert_eq!(after["unknown"], before["unknown"]);
        let backups: Vec<_> = std::fs::read_dir(home.path().join("backups/config"))
            .expect("backup directory")
            .map(|item| item.expect("backup entry").path())
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(
            std::fs::read_to_string(&backups[0]).expect("backup bytes"),
            seed
        );
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        assert_eq!(
            std::fs::read_dir(home.path().join("backups/config"))
                .expect("backup directory")
                .count(),
            1
        );
    }

    #[test]
    fn migrate_xai_preserves_yaml_comments_quotes_order_and_flow_shapes() {
        let home = tempfile::tempdir().expect("home");
        let path = home.path().join("config.yaml");
        let seed = "# Keep the user's config layout\r\nmodel:\r\n  provider: openrouter\r\n  default: 'x-ai/grok-3' # routing prefix\r\nagent:\r\n  reasoning_effort: high # user policy\r\nauxiliary:\r\n  vision: {provider: xai, model: \"grok-4-fast-non-reasoning\"}\r\nunknown:\r\n  prompt: \"grok-3 is documentation, not another model slot\"\r\n";
        std::fs::write(&path, seed).expect("seed");
        assert_eq!(migrate_xai(home.path(), true, false), ExitCode::SUCCESS);
        let expected = seed.replace("'x-ai/grok-3'", "'x-ai/grok-4.3'").replace(
            "\"grok-4-fast-non-reasoning\"",
            "\"grok-4.3\", reasoning_effort: none",
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("rewritten bytes"),
            expected
        );
    }

    #[test]
    fn migrate_xai_preserves_block_siblings_and_refuses_unsupported_source() {
        let home = tempfile::tempdir().expect("home");
        let path = home.path().join("config.yaml");
        let seed = "# header\nauxiliary:\n  vision:\n    model: grok-4-fast-non-reasoning # keep comment\n    extra: \"keep me\"\n";
        std::fs::write(&path, seed).expect("seed");
        assert_eq!(migrate_xai(home.path(), true, false), ExitCode::SUCCESS);
        let expected = "# header\nauxiliary:\n  vision:\n    model: grok-4.3 # keep comment\n    reasoning_effort: none\n    extra: \"keep me\"\n";
        assert_eq!(
            std::fs::read_to_string(&path).expect("rewritten bytes"),
            expected
        );
        for unsupported in [
            "model:\n  provider: xai\n  default: \"grok-\\u0033\"\n",
            "auxiliary:\n  vision:\n    model: grok-4-fast-non-reasoning\n    reasoning_effort: {unexpected: preserve-this-data}\n",
        ] {
            std::fs::write(&path, unsupported).expect("seed unsupported source");
            assert_eq!(migrate_xai(home.path(), false, true), ExitCode::SUCCESS);
            assert_eq!(migrate_xai(home.path(), true, true), ExitCode::FAILURE);
            assert_eq!(
                std::fs::read_to_string(&path).expect("original bytes"),
                unsupported
            );
            assert!(
                !home.path().join("backups/config").exists(),
                "reject before creating backups"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn migrate_xai_preserves_config_symlink_mode_and_owner() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
        let home = tempfile::tempdir().expect("home");
        let target_dir = home.path().join("dotfiles");
        std::fs::create_dir(&target_dir).expect("dotfiles");
        let target = target_dir.join("config-source.yaml");
        let alias = home.path().join("config.yaml");
        let seed = "# symlink target\nmodel:\n  provider: xai\n  default: grok-3\n";
        std::fs::write(&target, seed).expect("seed target");
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o640)).expect("mode");
        symlink(&target, &alias).expect("config link");
        let before = std::fs::metadata(&target).expect("target metadata");
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::SUCCESS);
        assert!(
            alias.is_symlink(),
            "migration must retain the dotfiles link"
        );
        assert_eq!(
            std::fs::read_to_string(&target).expect("target"),
            seed.replace("grok-3", "grok-4.3")
        );
        let after = std::fs::metadata(&target).expect("target metadata after");
        assert_eq!(after.mode() & 0o7777, before.mode() & 0o7777);
        assert_eq!((after.uid(), after.gid()), (before.uid(), before.gid()));
    }

    #[test]
    fn migrate_xai_backup_failure_never_publishes_config() {
        let home = tempfile::tempdir().expect("home");
        let path = home.path().join("config.yaml");
        let seed = "# recoverable original\nmodel:\n  provider: xai\n  default: grok-3\n";
        std::fs::write(&path, seed).expect("seed");
        std::fs::write(home.path().join("backups"), "occupied by user file")
            .expect("blocked backup directory");
        assert_eq!(migrate_xai(home.path(), true, true), ExitCode::FAILURE);
        assert_eq!(
            std::fs::read_to_string(&path).expect("original config"),
            seed
        );
        assert_eq!(
            std::fs::read_to_string(home.path().join("backups")).expect("user file"),
            "occupied by user file"
        );
    }

    #[test]
    fn migrate_xai_managed_scope_preserves_active_owner_and_refuses_before_backup() {
        use hermes_config::managed_scope::ManagedScope;
        let home = tempfile::tempdir().expect("home");
        let admin = tempfile::tempdir().expect("managed scope");
        let path = home.path().join("config.yaml");
        let policy = admin.path().join("config.yaml");
        let seed = "# main route\nmodel:\n  provider: xai\n  default: grok-4-fast-non-reasoning\nagent:\n  reasoning_effort: high\n";
        std::fs::write(&path, seed).expect("seed");
        let managed = "agent:\n  reasoning_effort: high\n";
        std::fs::write(&policy, managed).expect("managed reasoning");
        let scope = ManagedScope::load(admin.path(), true).expect("scope");
        assert_eq!(
            migrate_xai_scoped(home.path(), true, true, &scope)
                .expect("editable model")
                .len(),
            1
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("migrated"),
            seed.replace("grok-4-fast-non-reasoning", "grok-4.3")
        );
        assert_eq!(
            std::fs::read_to_string(&policy).expect("managed unchanged"),
            managed
        );

        let seed = "model:\n  provider: xai\n  default: grok-3\n";
        std::fs::write(&path, seed).expect("seed model");
        std::fs::write(&policy, "model:\n  default: current-model\n").expect("managed override");
        let scope = ManagedScope::load(admin.path(), true).expect("scope");
        assert!(
            migrate_xai_scoped(home.path(), true, true, &scope)
                .expect("inactive raw model")
                .is_empty()
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("raw model kept"),
            seed
        );

        std::fs::write(&policy, "model:\n  default: grok-3\n").expect("locked retired model");
        let scope = ManagedScope::load(admin.path(), true).expect("scope");
        let error = migrate_xai_scoped(home.path(), true, true, &scope)
            .err()
            .expect("managed refusal");
        assert!(error.contains("managed"), "{error}");
        assert_eq!(
            std::fs::read_to_string(&path).expect("refused config"),
            seed
        );
        assert_eq!(
            std::fs::read_dir(home.path().join("backups/config"))
                .expect("backups")
                .count(),
            1,
            "refused and inactive edits do not create backups"
        );

        std::fs::write(&path, "model: grok-3\n").expect("legacy bare model");
        std::fs::write(&policy, "model:\n  provider: xai\n").expect("managed provider");
        let scope = ManagedScope::load(admin.path(), true).expect("scope");
        assert_eq!(
            migrate_xai_scoped(home.path(), true, false, &scope)
                .expect("managed route selects editable scalar")
                .len(),
            1
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("bare model retained"),
            "model: grok-4.3\n"
        );

        std::fs::write(&path, seed).expect("raw builtin provider");
        std::fs::write(&policy, "model:\n  provider: custom\n").expect("managed custom route");
        let scope = ManagedScope::load(admin.path(), true).expect("scope");
        assert!(
            migrate_xai_scoped(home.path(), true, false, &scope)
                .expect("custom route preserved")
                .is_empty()
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("raw config preserved"),
            seed
        );
    }

    #[test]
    fn lsp_status_uses_schema_default_when_enabled_is_missing() {
        assert!(!lsp_enabled(&json!({})));
        assert!(!lsp_enabled(&json!({"lsp":{"servers":{}}})));
        assert!(lsp_enabled(&json!({"lsp":{"enabled":true}})));
    }

    #[test]
    fn migrate_xai_managed_default_shadows_equal_name() {
        let home = tempfile::tempdir().expect("profile");
        let admin = tempfile::tempdir().expect("policy");
        let path = home.path().join("config.yaml");
        let seed = "model:\n  provider: xai\n  name: grok-3\n";
        std::fs::write(&path, seed).expect("profile config");
        std::fs::write(
            admin.path().join("config.yaml"),
            "model:\n  default: grok-3\n",
        )
        .expect("managed default");
        let scope =
            hermes_config::managed_scope::ManagedScope::load(admin.path(), true).expect("policy");
        let refs = migrate_xai_scoped(home.path(), true, true, &scope).expect("inactive slot");
        assert!(refs.is_empty());
        assert_eq!(std::fs::read_to_string(&path).expect("original"), seed);
        assert!(!home.path().join("backups/config").exists());
    }

    #[test]
    fn lsp_disable_persists_and_status_reads_it_back() {
        let home = tempfile::TempDir::new().expect("home");
        assert_eq!(
            run_lsp(&words(&["disable", "pyright"]), home.path()),
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read");
        assert_eq!(
            doc.pointer("/lsp/servers/pyright/disabled")
                .and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            run_lsp(&words(&["status", "--json"]), home.path()),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_lsp(&words(&["enable", "pyright"]), home.path()),
            ExitCode::SUCCESS
        );
        let doc = read_config(home.path()).expect("read2");
        assert_eq!(
            doc.pointer("/lsp/servers/pyright/disabled")
                .and_then(Value::as_bool),
            Some(false)
        );
        // Restart reports the per-edit client model; a bare
        // `install` is a usage error. Live install paths are
        // covered hermetically below (a real `install` here
        // would spawn the machine's toolchain).
        assert_eq!(
            run_lsp(&words(&["install"]), home.path()),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_lsp(&words(&["restart"]), home.path()),
            ExitCode::SUCCESS
        );
    }

    fn lsp_hermetic_env(
        home: &Path,
        path_dirs: Vec<PathBuf>,
    ) -> hermes_lsp::install_catalog::InstallEnv {
        hermes_lsp::install_catalog::InstallEnv {
            profile_home: home.to_owned(),
            path_dirs,
            node_pm: Some(hermes_lsp::install_catalog::NodePm::Npm),
        }
    }

    fn write_lsp_executable(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("lsp fixture dirs");
        }
        std::fs::write(path, body).expect("lsp fixture write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
                .expect("lsp fixture chmod");
        }
    }

    #[test]
    fn lsp_install_skips_existing_and_reports_manual() {
        let home = tempfile::TempDir::new().expect("home");
        let staged = home
            .path()
            .join("lsp")
            .join("bin")
            .join("pyright-langserver");
        write_lsp_executable(&staged, "#!/bin/sh\n");
        // Empty path dirs: any spawn attempt would fail, so
        // SUCCESS proves the staged binary short-circuited.
        let env = lsp_hermetic_env(home.path(), Vec::new());
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            lsp_install_with_env("pyright", &env, &mut out, &mut err),
            ExitCode::SUCCESS
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("pyright already installed"), "{text}");

        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            lsp_install_with_env("rust-analyzer", &env, &mut out, &mut err),
            ExitCode::FAILURE
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(
            text.contains("installing rust-analyzer (pkg=rust-analyzer) ..."),
            "{text}"
        );
        let text = String::from_utf8(err).expect("utf8");
        assert!(
            text.contains(
                "rust-analyzer: this server requires a manual install. See documentation."
            ),
            "{text}"
        );
    }

    #[test]
    fn lsp_install_maps_server_id_to_recipe_pkg() {
        // Alias mapping without spawning: empty path dirs fail
        // the tool lookup, but the progress line proves the
        // recipe key used.
        let home = tempfile::TempDir::new().expect("home");
        let env = lsp_hermetic_env(home.path(), Vec::new());
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            lsp_install_with_env("typescript", &env, &mut out, &mut err),
            ExitCode::FAILURE
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(
            text.contains("installing typescript (pkg=typescript-language-server) ..."),
            "{text}"
        );
        let text = String::from_utf8(err).expect("utf8");
        assert!(
            text.contains("typescript: install failed (see logs)."),
            "{text}"
        );

        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            lsp_install_with_env("no-such-server-xyz", &env, &mut out, &mut err),
            ExitCode::FAILURE
        );
        let text = String::from_utf8(err).expect("utf8");
        assert!(
            text.contains("no-such-server-xyz: install failed (see logs)."),
            "{text}"
        );
    }

    #[test]
    fn lsp_install_env_parses_package_manager() {
        let home = tempfile::TempDir::new().expect("home");
        let doc: Value = serde_json::from_str(r#"{"lsp": {"package_manager": "pnpm"}}"#).unwrap();
        assert_eq!(
            lsp_install_env(home.path(), &doc).node_pm,
            Some(hermes_lsp::install_catalog::NodePm::Pnpm)
        );
        let doc: Value =
            serde_json::from_str(r#"{"lsp": {"package_manager": "bundled-typo"}}"#).unwrap();
        assert_eq!(lsp_install_env(home.path(), &doc).node_pm, None);
        assert_eq!(
            lsp_install_env(home.path(), &Value::Null).node_pm,
            Some(hermes_lsp::install_catalog::NodePm::Npm)
        );
    }

    #[test]
    fn lsp_restart_reports_no_persistent_clients() {
        let mut out = Vec::new();
        assert_eq!(lsp_restart(&mut out), ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(
            text.contains("No persistent LSP clients. Next edit starts a new client."),
            "{text}"
        );
    }

    #[test]
    fn lsp_which_finds_managed_binary() {
        let home = tempfile::TempDir::new().expect("home");
        let staged = home
            .path()
            .join("lsp")
            .join("bin")
            .join("pyright-langserver");
        write_lsp_executable(&staged, "#!/bin/sh\n");
        assert_eq!(
            run_lsp(&words(&["which", "pyright"]), home.path()),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_lsp(&words(&["which", "no-such-server-xyz"]), home.path()),
            ExitCode::FAILURE
        );
    }

    #[cfg(unix)]
    #[test]
    fn lsp_install_all_reports_partial_failure() {
        let home = tempfile::TempDir::new().expect("home");
        let tools = home.path().join("tools");
        let npm_bins = [
            "pyright-langserver",
            "tsrs",
            "typescript-language-server",
            "vue-language-server",
            "svelteserver",
            "astro-ls",
            "bash-language-server",
            "yaml-language-server",
            "intelephense",
            "docker-langserver",
        ];
        let mut npm = String::from(
            "#!/bin/sh\nstaging=\"\"\nprev=\"\"\nfor a in \"$@\"; do\n  if [ \"$prev\" = \"--prefix\" ]; then staging=\"$a\"; fi\n  prev=\"$a\"\ndone\nmkdir -p \"$staging/node_modules/.bin\"\n",
        );
        for bin in npm_bins {
            npm.push_str(&format!(
                "touch \"$staging/node_modules/.bin/{bin}\"\nchmod +x \"$staging/node_modules/.bin/{bin}\"\n"
            ));
        }
        write_lsp_executable(&tools.join("npm"), &npm);
        write_lsp_executable(
            &tools.join("go"),
            "#!/bin/sh\ntouch \"$GOBIN/gopls\"\nchmod +x \"$GOBIN/gopls\"\n",
        );
        write_lsp_executable(&tools.join("pip"), "#!/bin/sh\nexit 1\n");
        let env = lsp_hermetic_env(home.path(), vec![tools]);
        let mut out = Vec::new();
        assert_eq!(
            lsp_install_all_with_env(false, &env, &mut out),
            ExitCode::FAILURE
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("installing ty (pkg=ty) ... FAILED"), "{text}");
        assert!(text.contains("ok ("), "{text}");
        assert!(!text.contains("rust-analyzer"), "{text}");
        assert!(home.path().join("lsp").join("bin").join("gopls").is_file());
        assert!(
            home.path()
                .join("lsp")
                .join("bin")
                .join("pyright-langserver")
                .is_file()
        );
    }

    #[test]
    fn lsp_trailing_global_profile_applies_to_other_home() {
        // Hexe #7 raw-profile: `lsp enable pyright --profile=other`
        // (clap-global trailing form) must apply to the OTHER
        // profile's home, never the default the handler was
        // handed. Extraction returns the profile + cleaned args;
        // the dispatch resolves the other home (here: a second
        // TempDir standing in for it) and runs the handler there.
        let (profile, cleaned) =
            extract_global_profile("lsp", &words(&["enable", "pyright", "--profile=other"]))
                .expect("profile extract");
        assert_eq!(profile.as_deref(), Some("other"));
        assert_eq!(cleaned, words(&["enable", "pyright"]));

        let default_home = tempfile::TempDir::new().expect("default home");
        let other_home = tempfile::TempDir::new().expect("other home");
        assert_eq!(run_lsp(&cleaned, other_home.path()), ExitCode::SUCCESS);
        let other_doc = read_config(other_home.path()).expect("read other");
        assert_eq!(
            other_doc
                .pointer("/lsp/servers/pyright/disabled")
                .and_then(Value::as_bool),
            Some(false),
            "enable landed in the other profile: {other_doc}"
        );
        let default_doc = read_config(default_home.path()).expect("read default");
        assert_eq!(
            default_doc.pointer("/lsp/servers/pyright/disabled"),
            None,
            "default profile untouched: {default_doc}"
        );

        // Separate and attached forms extract identically; an
        // option value (`--file -pfoo`) and tokens after `--`
        // are never read as a profile selection.
        let (profile, cleaned) =
            extract_global_profile("lsp", &words(&["enable", "--profile", "other", "pyright"]))
                .expect("profile extract");
        assert_eq!(profile.as_deref(), Some("other"));
        assert_eq!(cleaned, words(&["enable", "pyright"]));
        let (profile, cleaned) =
            extract_global_profile("lsp", &words(&["enable", "pyright", "-pother"]))
                .expect("profile extract");
        assert_eq!(profile.as_deref(), Some("other"));
        assert_eq!(cleaned, words(&["enable", "pyright"]));
        let (profile, cleaned) = extract_global_profile("send", &words(&["--file", "-pfoo", "hi"]))
            .expect("profile extract");
        assert_eq!(profile, None);
        assert_eq!(cleaned, words(&["--file", "-pfoo", "hi"]));
        let (profile, cleaned) = extract_global_profile(
            "lsp",
            &words(&["enable", "pyright", "--", "--profile=other"]),
        )
        .expect("profile extract");
        assert_eq!(profile, None);
        assert_eq!(
            cleaned,
            words(&["enable", "pyright", "--", "--profile=other"])
        );

        // Dangling `--profile`/`-p` without a value must fail loudly, not
        // silently run against the default profile.
        let err = extract_global_profile("lsp", &words(&["enable", "pyright", "--profile"]))
            .expect_err("dangling --profile refused");
        assert!(err.contains("requires a profile name"), "{err}");
        let err = extract_global_profile("lsp", &words(&["enable", "pyright", "-p"]))
            .expect_err("dangling -p refused");
        assert!(err.contains("requires a profile name"), "{err}");

        // `send -q` is boolean `--quiet`, never consuming `--profile=other`
        // or `-p other` as a value.
        let (profile, cleaned) = extract_global_profile(
            "send",
            &words(&["-q", "--profile=other", "--to", "telegram", "hi"]),
        )
        .expect("send -q with =");
        assert_eq!(profile.as_deref(), Some("other"));
        assert_eq!(cleaned, words(&["-q", "--to", "telegram", "hi"]));
        let (profile, cleaned) =
            extract_global_profile("send", &words(&["-q", "-p", "other", "-t", "-pfoo", "hi"]))
                .expect("send -q with -p");
        assert_eq!(profile.as_deref(), Some("other"));
        assert_eq!(cleaned, words(&["-q", "-t", "-pfoo", "hi"]));
    }

    #[tokio::test]
    async fn dispatch_claims_only_owned_heads() {
        let home = seeded_home();
        let secrets = secrets_for(home.path(), &[]);
        assert!(
            run_tails_a_verb("bogus", &[], home.path(), &secrets)
                .await
                .is_none()
        );
        assert!(
            run_tails_a_verb("config", &words(&["show"]), home.path(), &secrets)
                .await
                .is_none(),
            "config non-migrate verbs fall through to main.rs"
        );
        assert_eq!(
            run_tails_a_verb("migrate", &[], home.path(), &secrets).await,
            Some(ExitCode::FAILURE),
            "bare migrate is a named refusal, not a fall-through"
        );
        assert_eq!(
            run_tails_a_verb(
                "config",
                &words(&["migrate", "--dry-run"]),
                home.path(),
                &secrets
            )
            .await,
            Some(ExitCode::SUCCESS)
        );
    }

    #[tokio::test]
    async fn whatsapp_mentions_first_chunk_validated() {
        use hermes_gateway::{OutboundMessage, sign_hmac_sha256_hex};
        use hermes_platforms::transport::{FakeTransport, HttpResponse};
        use hermes_platforms::whatsapp::{WhatsAppAdapter, WhatsAppConfig};
        use std::sync::Arc;

        const TOKEN: &str = "bridge-token-mentions";
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if req.url.ends_with("/auth-proof") {
                let challenge = req
                    .header_value("x-hermes-bridge-challenge")
                    .expect("challenge header");
                let proof = sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
                return HttpResponse::json(200, &json!({"authProof": proof}));
            }
            HttpResponse::json(200, &json!({"messageId": "BAE5M"}))
        }));
        let adapter = WhatsAppAdapter::new(
            fake.clone(),
            WhatsAppConfig {
                bridge_url: Some("http://127.0.0.1:3000".to_owned()),
                bridge_port: None,
                bridge_token: Some(TOKEN.to_owned()),
            },
        );
        let receipt = adapter
            .send_with_mentions(
                &OutboundMessage {
                    chat_id: "15550102030".to_owned(),
                    text: "x".repeat(5000),
                    reply_to: Some("wamid.1".to_owned()),
                },
                &[
                    "+1 555 010 2030".to_owned(),
                    "6012:47@s.whatsapp.net".to_owned(),
                    "120363@g.us".to_owned(),
                    "+15550102030".to_owned(),
                    "bogus!!".to_owned(),
                    "12345@lid".to_owned(),
                ],
            )
            .await
            .expect("send ok");
        assert_eq!(receipt, "BAE5M");
        let posts: Vec<_> = fake
            .requests()
            .into_iter()
            .filter(|req| req.url.ends_with("/send"))
            .collect();
        assert_eq!(posts.len(), 2, "two chunks posted");
        let first = posts[0].body_json().expect("json");
        assert_eq!(
            first["mentions"],
            json!([
                "15550102030@s.whatsapp.net",
                "6012@s.whatsapp.net",
                "12345@lid",
            ]),
            "validated, deduped, group refused: {first}"
        );
        assert_eq!(first["replyTo"], "wamid.1");
        let second = posts[1].body_json().expect("json");
        assert!(second.get("mentions").is_none(), "never repeats: {second}");
        assert!(second.get("replyTo").is_none(), "reply rides first only");
    }

    #[tokio::test]
    async fn send_whatsapp_mentions_dry_run_or_refuse() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "platforms:\n  whatsapp:\n    enabled: true\n",
        )
        .expect("seed config");
        let secrets = secrets_for(home, &[]);
        // Foreign platform + mentions: usage refusal.
        assert_eq!(
            run_send(
                &words(&["--to", "telegram:123", "--mention", "+15550102030", "hi"]),
                home,
                &secrets,
            )
            .await,
            ExitCode::from(2)
        );
        // Invalid mentions: usage refusal, including group JIDs.
        for bad in ["bogus!!", "120363@g.us", "not a jid"] {
            assert_eq!(
                run_send(
                    &words(&["--to", "whatsapp:15550102030", "--mention", bad, "hi"]),
                    home,
                    &secrets,
                )
                .await,
                ExitCode::from(2),
                "{bad} refuses"
            );
        }
        // Dry run resolves without posting: no bridge is configured
        // and none listens, so any post would fail.
        assert_eq!(
            run_send(
                &words(&[
                    "--to",
                    "whatsapp:15550102030",
                    "--mention",
                    "+15550102030",
                    "--dry-run",
                    "hi",
                ]),
                home,
                &secrets,
            )
            .await,
            ExitCode::SUCCESS
        );
        // Missing bridge: honest failure, never invented success.
        assert_eq!(
            run_send(
                &words(&[
                    "--to",
                    "whatsapp:15550102030",
                    "--mention",
                    "+15550102030",
                    "hi"
                ]),
                home,
                &secrets,
            )
            .await,
            ExitCode::FAILURE
        );
    }
}
