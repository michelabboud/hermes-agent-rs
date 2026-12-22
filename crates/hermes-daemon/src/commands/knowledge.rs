//! What the profile knows and how it is looked after: `/bundles`, `/memory`,
//! `/skills`, `/reload` and `/curator`, and the installed bundles and skills
//! that are commands themselves.
//!
//! **Bundles and skills.** A name the catalogue does not know may be an
//! installed bundle or, after that, an installed skill. It is looked up among
//! what the profile's own directories hold and never used as a path, a
//! program or a pattern. `None` means it is neither. Whoever dispatches asks
//! this module before [`builtin`](super::builtin) refuses an unknown name.
//! What is found becomes the text of one turn. A disabled skill is not
//! loaded, and neither is one whose `SKILL.md` is damaged; shell snippets in
//! it stay text.
//!
//! **Reviews.** With `write_approval` on, a change to the memory or the
//! skills waits in [`Requests`](crate::messaging::approvals::Requests) for
//! the person whose turn wants to make it. `/memory` and `/skills` show that
//! person their own waiting changes and answer them by id. Approving lets
//! the one call that waits go ahead and does nothing else: nothing here
//! writes a skill or a memory, so a review can change no other path. It takes
//! an operator. Looking and refusing do not.
//!
//! **Reloading.** Skills are read from disk by every turn and every lookup,
//! and a turn builds its own tools, MCP servers included. `/reload skills`
//! therefore reports what changed, and `/reload mcp` ends nothing that runs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, PoisonError};

use hermes_skills::discovery::entry_matches_key;
use hermes_skills::{
    Bundle, RootTier, SkillEntry, SkillRoot, discover_skills, load_bundles, parse_skill_file,
    resolve_bundle, slugify,
};
use serde_json::{Map, Value, json};

use super::{Command, Context, Effect, RESERVED, resolve, truthy};
use crate::cron_ticker::ProfileInfo;
use crate::curator_driver::{
    CuratorConfig, CuratorDriver, CuratorProfileOutcome, read_curator_state,
};
use crate::messaging::approvals::{
    Settled, Slash, SlashConfirmation, Snapshot, WriteArea, remember_slash, slash_remembered,
};

const LOG: &str = "hermes-daemon commands";

/// The directory of a profile's bundles.
const BUNDLES_DIR: &str = "skill-bundles";
const CONFIG_FILE: &str = "config.yaml";
/// The skill that can not be disabled (Python `ESSENTIAL_SKILLS`).
const ESSENTIAL_SKILL: &str = "hermes-agent";
/// The directories of a skill whose files a turn is told about.
const SUPPORT_DIRS: [&str; 4] = ["references", "templates", "scripts", "assets"];
/// Most of those files a turn is told about.
const SUPPORT_FILES_MAX: usize = 100;
/// Most of a name or an argument a reply repeats, in characters.
const ECHO_CHARS: usize = 64;
/// Most of a description or a summary a reply repeats, in characters.
const DETAIL_CHARS: usize = 300;
/// The name under which "do not ask again" for `/reload mcp` is kept.
const MCP_RELOAD: &str = "reload mcp";

/// What comes before the sender's own words behind a skill.
const SKILL_INSTRUCTION: &str =
    "The user has provided the following instruction alongside the skill invocation: ";

const SKILLS_GATE_OFF: &str = "Skill write approval is off (skills.write_approval). Enable it with /skills approval on, then \
     review staged writes here with /skills pending.";
const SKILLS_UNKNOWN: &str = "Unknown /skills subcommand on this platform. Use: pending, approve <id>, reject <id>, \
     diff <id>, approval <on|off>. (Search/install are CLI-only.)";
const MEMORY_UNKNOWN: &str = "Unknown /memory subcommand. Use: pending, approve <id>, reject <id>, diff <id>, \
     approval <on|off>.";
const SKILLS_NOT_OPERATOR: &str = "⛔ Only an operator of this bot can approve changes to its skills or switch their review on \
     or off. Nothing was changed.";
const MEMORY_NOT_OPERATOR: &str = "⛔ Only an operator of this bot can approve changes to its memory or switch their review on \
     or off. Nothing was changed.";

const RELOAD_USAGE: &str = "Usage: /reload <mcp|skills>\n/reload mcp — Reload MCP servers from config\n/reload skills — \
     Re-scan ~/.hermes/skills/ for newly installed or removed skills";
const RELOAD_NOT_OPERATOR: &str =
    "⛔ /reload is for operators of this bot only. Nothing was changed.";
const MCP_CONFIRM: &str = "⚠️ **Confirm /reload mcp**\n\nReloading MCP servers rebuilds the tool set for this session \
     and **invalidates the provider prompt cache** — the next message will re-send full input \
     tokens.  On long-context or high-reasoning models this can be expensive.\n\nChoose:\n• \
     **Approve Once** — reload now\n• **Always Approve** — reload now and silence this prompt \
     permanently\n• **Cancel** — leave MCP tools unchanged\n\n_Text fallback: reply `/approve`, \
     `/always`, or `/cancel`._";
const MCP_CANCELLED: &str = "🟡 /reload mcp cancelled. MCP tools unchanged.";
const MCP_EXPIRED: &str = "⌛ That confirmation of /reload mcp is out of date. Nothing was changed. Send /reload mcp \
     again.";

const CURATOR_USAGE: &str = "Usage: /curator [status|run]\nEverything else (pin, archive, pause, \
     …) is on the host: `hermes curator --help`";
const CURATOR_NOT_OPERATOR: &str =
    "⛔ Only an operator of this bot can run the curator. Nothing was changed.";
const CURATOR_HELD: &str = "⏳ The curator is already running: another run holds its claim. This one did not start and \
     nothing was changed by it. /curator shows the last run that finished.";

/// Run `cmd` if it belongs to this module, names an installed bundle or
/// skill, or answers a waiting `/reload mcp`; `None` otherwise.
///
/// `Err` means something could not be read or saved and the command did not
/// take effect.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let reply = match cmd.name.as_str() {
        "bundles" => bundles(cx).await?,
        "memory" => review(cx, WriteArea::Memory, &cmd.args).await?,
        "skills" => review(cx, WriteArea::Skills, &cmd.args).await?,
        "reload" => return reload(cx, cmd).await.map(Some),
        "curator" => curator(cx, &cmd.args).await?,
        name @ ("approve" | "deny" | "always" | "cancel") => {
            return Ok(answer(cx, name).await?.map(Effect::Reply));
        }
        // A built-in name is never an installed one, whoever answers it.
        name if resolve(name).is_some() || RESERVED.contains(&name) => return Ok(None),
        name => return invoke(cx, name, &cmd.args).await,
    };
    Ok(Some(Effect::Reply(reply)))
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

/// The sender and the moment a command or an answer belongs to.
fn snapshot(cx: &Context<'_>) -> Snapshot {
    Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    }
}

/// `raw` on one line of at most `max` characters, without what would make it
/// markup or hide a part of it.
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

// ------------------------------------------------------ what is installed

/// Whether `path` is where it seems to be: below `root`, with no link that
/// leads out of it.
fn contained(root: &Path, path: &Path) -> bool {
    match (root.canonicalize(), path.canonicalize()) {
        (Ok(root), Ok(path)) => path.starts_with(root),
        _ => false,
    }
}

/// The bundles installed in the profile, by slug.
fn installed_bundles(home: &Path) -> Result<Vec<Bundle>, String> {
    let dir = home.join(BUNDLES_DIR);
    match std::fs::read_dir(&dir) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(format!("the bundles cannot be read: {err}")),
    }
    let mut bundles = load_bundles(&dir);
    bundles.retain(|bundle| contained(&dir, &bundle.path));
    bundles.sort_by(|a, b| a.slug.cmp(&b.slug));
    Ok(bundles)
}

/// The names of the skills that are switched off, in general or on
/// `platform`.
fn disabled_skills(config: &Value, platform: &str) -> BTreeSet<String> {
    let skills = &config["skills"];
    let mut names = BTreeSet::new();
    for value in [&skills["disabled"], &skills["platform_disabled"][platform]] {
        // `hermes config set` stores a list as the text of one.
        let parsed = value
            .as_str()
            .filter(|text| text.trim_start().starts_with('['))
            .and_then(|text| hermes_yaml::parse_yaml_to_value(text).ok());
        match parsed.as_ref().unwrap_or(value) {
            Value::Array(items) => names.extend(
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|name| name.trim().to_owned()),
            ),
            Value::String(name) => {
                names.insert(name.trim().to_owned());
            }
            _ => {}
        }
    }
    names.remove(ESSENTIAL_SKILL);
    names
}

/// A skill as a turn gets it.
#[derive(Debug)]
struct Skill {
    name: String,
    dir: PathBuf,
    body: String,
    /// Its supporting files, relative to `dir`.
    files: Vec<String>,
}

/// What a name turned out to be among the discovered skills.
#[derive(Debug)]
enum Found {
    Ready(Skill),
    /// Installed, but switched off.
    Disabled(String),
    /// Installed, but its `SKILL.md` cannot be used.
    Damaged(String),
}

/// The skills discovered in a profile's roots.
struct Shelf {
    entries: Vec<SkillEntry>,
    disabled: BTreeSet<String>,
}

impl Shelf {
    fn open(profile: &ProfileInfo, disabled: BTreeSet<String>) -> Result<Self, String> {
        let roots: Vec<SkillRoot> = profile
            .skills_roots()
            .into_iter()
            .enumerate()
            .map(|(index, path)| {
                let tier = if index == 0 {
                    RootTier::Profile
                } else {
                    RootTier::Bundled
                };
                SkillRoot::new(path, tier)
            })
            .collect();
        let report =
            discover_skills(&roots).map_err(|err| format!("the skills cannot be read: {err}"))?;
        for (path, reason) in &report.skipped {
            eprintln!("{LOG}: skipped {}: {reason}", path.display());
        }
        Ok(Self {
            entries: report.entries,
            disabled,
        })
    }

    fn is_disabled(&self, entry: &SkillEntry) -> bool {
        let dir = entry.dir.file_name().map(|name| name.to_string_lossy());
        self.disabled.contains(&entry.name)
            || dir.is_some_and(|dir| self.disabled.contains(dir.as_ref()))
    }

    /// The instructions of `entry`, or `None` when its file is damaged,
    /// blank or not inside its root. Discovery is more forgiving than this.
    fn body(entry: &SkillEntry) -> Option<String> {
        if !contained(&entry.root, &entry.path) {
            return None;
        }
        match parse_skill_file(&entry.path) {
            Ok(skill) if !skill.body.trim().is_empty() => Some(skill.body),
            Ok(_) => None,
            Err(err) => {
                eprintln!("{LOG}: a skill cannot be used: {err}");
                None
            }
        }
    }

    /// The discovered skill that `key` names: its name or directory, or
    /// `category/name`. The first root that has one decides, also when that
    /// one is disabled or damaged: another by the same name is not what was
    /// asked for.
    fn find(&self, key: &str) -> Option<Found> {
        if hermes_skills::manage::skill_lookup_path_error(key).is_some() {
            return None;
        }
        let (category, name) = match key.rsplit_once('/') {
            Some((category, name)) => (Some(category), name),
            None => (None, key),
        };
        let entry = self
            .entries
            .iter()
            .filter(|entry| category.is_none_or(|category| entry.category == category))
            .filter(|entry| entry_matches_key(entry, name))
            .min_by_key(|entry| entry.root_index)?;
        if self.is_disabled(entry) {
            return Some(Found::Disabled(entry.name.clone()));
        }
        Some(match Self::body(entry) {
            Some(body) => Found::Ready(Skill {
                name: entry.name.clone(),
                dir: entry.dir.clone(),
                body,
                files: supporting_files(&entry.dir),
            }),
            None => Found::Damaged(entry.name.clone()),
        })
    }

    /// Every skill that could be used, with its description, and how many
    /// files are damaged.
    fn usable(&self) -> (BTreeMap<String, String>, usize) {
        let (mut usable, mut damaged) = (BTreeMap::new(), 0);
        for entry in self.entries.iter().filter(|entry| !self.is_disabled(entry)) {
            if Self::body(entry).is_some() {
                usable
                    .entry(entry.name.clone())
                    .or_insert_with(|| entry.description.clone());
            } else {
                damaged += 1;
            }
        }
        (usable, damaged)
    }
}

/// The files below a skill's support directories, sorted. Links are left out.
fn supporting_files(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut open: Vec<PathBuf> = SUPPORT_DIRS.iter().map(|sub| dir.join(sub)).collect();
    while let Some(next) = open.pop() {
        // A skill need not have the directory.
        let Ok(entries) = std::fs::read_dir(&next) else {
            continue;
        };
        for entry in entries.flatten() {
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => open.push(entry.path()),
                Ok(kind) if kind.is_file() => {
                    if let Ok(path) = entry.path().strip_prefix(dir) {
                        files.push(path.to_string_lossy().replace('\\', "/"));
                    }
                }
                _ => {}
            }
        }
    }
    files.sort();
    files
}

/// The skills each profile was last seen to have, for `/reload skills`.
static SEEN: LazyLock<Mutex<HashMap<PathBuf, BTreeMap<String, String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn seen() -> std::sync::MutexGuard<'static, HashMap<PathBuf, BTreeMap<String, String>>> {
    SEEN.lock().unwrap_or_else(PoisonError::into_inner)
}

// --------------------------------------------- /bundles, /<bundle>, /<skill>

async fn bundles(cx: &Context<'_>) -> Result<String, String> {
    let home = cx.profile.home.clone();
    let bundles = blocking(move || installed_bundles(&home)).await??;
    if bundles.is_empty() {
        return Ok(format!(
            "No skill bundles installed.\nCreate one on the host with:\n  `hermes bundles create \
             <name> --skill <s1> --skill <s2>`\nDirectory: `{}`",
            cx.profile.home.join(BUNDLES_DIR).display()
        ));
    }
    let mut lines = vec![
        format!("**Skill Bundles** ({} installed):", bundles.len()),
        String::new(),
    ];
    for bundle in &bundles {
        let count = bundle.skills.len();
        let about = match inline(&bundle.description, DETAIL_CHARS) {
            about if about.is_empty() => format!("Load {count} skills"),
            about => about,
        };
        lines.push(format!("• `/{}` — {about} _({count} skills)_", bundle.slug));
        lines.extend(
            bundle
                .skills
                .iter()
                .map(|skill| format!("    · {}", inline(skill, ECHO_CHARS))),
        );
    }
    lines.push(String::new());
    lines.push("Invoke a bundle with `/<slug>` to load all its skills.".to_owned());
    Ok(lines.join("\n"))
}

/// The turn or the refusal of an installed bundle or skill; `None` when
/// `name` is neither.
async fn invoke(cx: &Context<'_>, name: &str, args: &str) -> Result<Option<Effect>, String> {
    // A slug is nothing but lowercase letters, digits and single hyphens.
    if name.is_empty() || slugify(name) != name {
        return Ok(None);
    }
    let (profile, name, args) = (cx.profile.clone(), name.to_owned(), args.to_owned());
    let disabled = disabled_skills(cx.config, &cx.event.msg.platform);
    let vars = &cx.config["skills"]["template_vars"];
    let render = Render {
        vars: vars.is_null() || truthy(vars),
        sid: cx.sid.to_owned(),
    };
    blocking(move || {
        let bundles = installed_bundles(&profile.home)?;
        let shelf = Shelf::open(&profile, disabled)?;
        if !seen().contains_key(&profile.home) {
            let (usable, _) = shelf.usable();
            seen().entry(profile.home.clone()).or_insert(usable);
        }
        if let Some(bundle) = resolve_bundle(&bundles, &name) {
            return Ok(Some(render.bundle(bundle, &shelf, &args)));
        }
        Ok(shelf.find(&name).map(|found| match found {
            Found::Ready(skill) => turn(render.skill(&skill, &args)),
            Found::Disabled(name) => Effect::Reply(format!(
                "The **{}** skill is installed but disabled.\nEnable it with: `hermes skills \
                 config`",
                inline(&name, ECHO_CHARS)
            )),
            Found::Damaged(name) => Effect::Reply(format!(
                "The **{}** skill is installed, but its SKILL.md cannot be read. Nothing was run.",
                inline(&name, ECHO_CHARS)
            )),
        }))
    })
    .await?
}

/// A turn on `prompt` with the chat's own model.
fn turn(prompt: String) -> Effect {
    Effect::Turn {
        prompt,
        notice: None,
        model: None,
    }
}

/// How skills are put into words for the model. The texts are those of the
/// Python build.
struct Render {
    /// Whether the two variables a skill may use are filled in.
    vars: bool,
    sid: String,
}

impl Render {
    /// `skill` behind `note`, with where its files are.
    fn block(&self, skill: &Skill, note: &str) -> String {
        let dir = skill.dir.display().to_string();
        let mut body = skill.body.trim().to_owned();
        if self.vars {
            body = body
                .replace("${HERMES_SKILL_DIR}", &dir)
                .replace("${HERMES_SESSION_ID}", &self.sid);
        }
        let mut text = format!(
            "{note}\n\n{body}\n\n[Skill directory: {dir}]\nResolve any relative paths in this \
             skill (e.g. `scripts/foo.js`, `templates/config.yaml`) against that directory, then \
             run them with the terminal tool using the absolute path."
        );
        if !skill.files.is_empty() {
            text.push_str(
                "\n\n[This skill has supporting files (paths relative to the skill directory \
                 above):]",
            );
            for file in skill.files.iter().take(SUPPORT_FILES_MAX) {
                text.push_str(&format!("\n- {file}"));
            }
            if let Some(more) = skill.files.len().checked_sub(SUPPORT_FILES_MAX + 1) {
                text.push_str(&format!("\n- … and {} more", more + 1));
            }
            text.push_str(&format!(
                "\n\nLoad any of these with skill_view(name=\"{}\", file_path=\"<path>\"), or run \
                 scripts directly by absolute path.",
                skill.name
            ));
        }
        text
    }

    fn skill(&self, skill: &Skill, instruction: &str) -> String {
        let note = format!(
            "[IMPORTANT: The user has invoked the \"{}\" skill, indicating they want you to \
             follow its instructions. The full skill content is loaded below.]",
            skill.name
        );
        let mut text = self.block(skill, &note);
        if !instruction.is_empty() {
            text.push_str(&format!("\n\n{SKILL_INSTRUCTION}{instruction}"));
        }
        text
    }

    /// The skills of `bundle` in one turn, or why there is none.
    fn bundle(&self, bundle: &Bundle, shelf: &Shelf, instruction: &str) -> Effect {
        let (mut loaded, mut blocks) = (Vec::new(), Vec::new());
        let (mut missing, mut disabled) = (Vec::new(), Vec::new());
        let note = format!("[Loaded as part of the \"{}\" skill bundle.]", bundle.name);
        for member in &bundle.skills {
            match shelf.find(member) {
                Some(Found::Ready(skill)) if loaded.contains(&skill.name) => {}
                Some(Found::Ready(skill)) => {
                    blocks.push(self.block(&skill, &note));
                    loaded.push(skill.name);
                }
                Some(Found::Disabled(_)) => disabled.push(member.as_str()),
                Some(Found::Damaged(_)) | None => missing.push(member.as_str()),
            }
        }
        if blocks.is_empty() {
            return Effect::Reply(format!(
                "The **{}** bundle could not be started: none of its skills can be loaded ({}).",
                inline(&bundle.name, ECHO_CHARS),
                inline(&bundle.skills.join(", "), DETAIL_CHARS)
            ));
        }
        let mut text = format!(
            "[IMPORTANT: The user has invoked the \"{0}\" skill bundle, loading {1} skills \
             together. Treat every skill below as active guidance for this turn.]\n\nBundle: \
             {0}\nSkills loaded: {2}",
            bundle.name,
            loaded.len(),
            loaded.join(", ")
        );
        if !missing.is_empty() {
            text.push_str(&format!(
                "\nSkills missing (skipped): {}",
                missing.join(", ")
            ));
        }
        if !disabled.is_empty() {
            text.push_str(&format!(
                "\nSkills disabled for this platform (skipped): {}",
                disabled.join(", ")
            ));
        }
        if let Some(extra) = &bundle.instruction {
            text.push_str(&format!("\n\nBundle instruction: {extra}"));
        }
        if !instruction.is_empty() {
            text.push_str(&format!("\n\nUser instruction: {instruction}"));
        }
        text.push_str("\n\n");
        text.push_str(&blocks.join("\n\n"));
        turn(text)
    }
}

// ---------------------------------------------------- /memory and /skills

/// Whether changes to `area` wait for a review.
fn gate_on(config: &Value, area: WriteArea) -> bool {
    truthy(&config[area.name()]["write_approval"])
}

async fn review(cx: &Context<'_>, area: WriteArea, args: &str) -> Result<String, String> {
    let name = area.name();
    let (verb, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    let (verb, rest) = (verb.to_lowercase(), rest.trim());
    let at = snapshot(cx);
    let setting = matches!(verb.as_str(), "approval" | "mode");
    // What was held while the review was still on can be dealt with.
    if area == WriteArea::Skills
        && !setting
        && !gate_on(cx.config, area)
        && cx.requests.writes(&at, area).is_empty()
    {
        return Ok(SKILLS_GATE_OFF.to_owned());
    }
    let not_operator = match area {
        WriteArea::Memory => MEMORY_NOT_OPERATOR,
        WriteArea::Skills => SKILLS_NOT_OPERATOR,
    };
    Ok(match verb.as_str() {
        "" => format!(
            "{}\n{}",
            gate_state(cx.config, area),
            pending(cx, &at, area)
        ),
        "pending" => pending(cx, &at, area),
        "diff" if rest.is_empty() => format!("Usage: /{name} diff <id>"),
        "diff" => match cx
            .requests
            .writes(&at, area)
            .into_iter()
            .find(|write| write.id == rest)
        {
            Some(write) => format!(
                "Pending {name} write `{}`: {}\n```diff\n{}\n```",
                write.id, write.summary, write.diff
            ),
            None => format!(
                "No pending {} write with id '{}'.",
                match area {
                    WriteArea::Memory => "memory",
                    WriteArea::Skills => "skill",
                },
                inline(rest, ECHO_CHARS)
            ),
        },
        "approve" | "apply" if !cx.operator => not_operator.to_owned(),
        "approve" | "apply" => settle(cx, &at, area, rest, true),
        "reject" | "deny" | "drop" => settle(cx, &at, area, rest, false),
        _ if setting => {
            let on = match rest.to_lowercase().as_str() {
                "" => {
                    return Ok(format!(
                        "{}\nSet with: /{name} approval <on|off>",
                        gate_state(cx.config, area)
                    ));
                }
                "on" | "true" | "yes" | "1" | "enable" | "enabled" => true,
                "off" | "false" | "no" | "0" | "disable" | "disabled" => false,
                _ => {
                    return Ok(format!(
                        "Invalid value '{}'. Use: on or off.",
                        inline(rest, ECHO_CHARS)
                    ));
                }
            };
            if !cx.operator {
                return Ok(not_operator.to_owned());
            }
            let home = cx.profile.home.clone();
            match blocking(move || save_gate(&home, area, on)).await? {
                Ok(()) => format!(
                    "{name}.write_approval set to '{}'.",
                    if on { "on" } else { "off" }
                ),
                Err(reason) => {
                    format!("⚠️ {name}.write_approval: {reason}. Nothing was changed.")
                }
            }
        }
        _ => match area {
            WriteArea::Memory => MEMORY_UNKNOWN,
            WriteArea::Skills => SKILLS_UNKNOWN,
        }
        .to_owned(),
    })
}

fn gate_state(config: &Value, area: WriteArea) -> String {
    let state = if gate_on(config, area) { "on" } else { "off" };
    format!("{}.write_approval = {state}", area.name())
}

/// The sender's own waiting writes.
fn pending(cx: &Context<'_>, at: &Snapshot, area: WriteArea) -> String {
    let name = area.name();
    let writes = cx.requests.writes(at, area);
    if writes.is_empty() {
        return format!("No pending {name} writes.");
    }
    let mut lines = vec![format!("Pending {name} writes ({}):", writes.len())];
    lines.extend(
        writes
            .iter()
            .map(|write| format!("• `{}` {}", write.id, write.summary)),
    );
    lines.push(format!(
        "\nApply: /{name} approve <id>   Reject: /{name} reject <id>\nReview the change: /{name} \
         diff <id>"
    ));
    lines.join("\n")
}

/// Answer the write `id`, or all of the sender's.
fn settle(cx: &Context<'_>, at: &Snapshot, area: WriteArea, id: &str, approve: bool) -> String {
    let name = area.name();
    let all = id.eq_ignore_ascii_case("all");
    if id.is_empty() {
        let verb = if approve { "approve" } else { "reject" };
        return format!("Usage: /{name} {verb} <id>  (or 'all')");
    }
    let shown = inline(id, ECHO_CHARS);
    let Settled { count, stale } =
        cx.requests
            .settle_writes(at, area, (!all).then_some(id), approve);
    match (count, stale) {
        (0, 0) if all => format!("No pending {name} writes."),
        (0, 0) => format!("No pending {name} write with id '{shown}'."),
        (0, _) => format!(
            "⌛ Hermes is no longer waiting for that {name} write. It was not applied. Ask for it \
             again."
        ),
        _ if approve => format!("Approved {count} {name} write(s)."),
        _ if all => format!("Rejected {count} pending {name} write(s)."),
        _ => format!("Rejected pending {name} write '{shown}'."),
    }
}

/// Set `<area>.write_approval` in the profile's own settings, which are read
/// again under their lock so that a change made meanwhile is kept. The reason
/// of a failure names its kind only: a parser's message can quote the file.
fn save_gate(home: &Path, area: WriteArea, on: bool) -> Result<(), &'static str> {
    let failed = |cause: &dyn std::fmt::Display, reason: &'static str| {
        eprintln!("{LOG}: {}.write_approval: {reason}: {cause}", area.name());
        reason
    };
    const INVALID: &str = "config.yaml is invalid or holds something else where this belongs";
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|err| failed(&err, "the settings are busy"))?;
    let path = home.join(CONFIG_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(err) => return Err(failed(&err, "config.yaml cannot be read")),
    };
    let mut config = if text.trim().is_empty() {
        Value::Null
    } else {
        hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|_| failed(&"it does not parse", INVALID))?
    };
    if config.is_null() {
        config = Value::Object(Map::new());
    }
    let Value::Object(settings) = &mut config else {
        return Err(failed(&"it is not a mapping", INVALID));
    };
    let section = settings.entry(area.name()).or_insert(Value::Null);
    if section.is_null() {
        *section = Value::Object(Map::new());
    }
    let Value::Object(section) = section else {
        return Err(failed(&"the section is not a mapping", INVALID));
    };
    section.insert("write_approval".to_owned(), json!(on));
    let text = hermes_yaml::emit_yaml(&config)
        .map_err(|err| failed(&err, "config.yaml cannot be written"))?;
    hermes_config::atomic_write_config_file(&path, text.as_bytes())
        .map_err(|err| failed(&err, "config.yaml cannot be written"))
}

// ---------------------------------------------------------------- /reload

async fn reload(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    if !cx.operator {
        return Ok(Effect::Reply(RELOAD_NOT_OPERATOR.to_owned()));
    }
    match cmd.args.to_lowercase().as_str() {
        "skills" => reload_skills(cx).await.map(Effect::Reply),
        "mcp" if must_confirm(cx).await => {
            cx.requests.ask_slash(SlashConfirmation {
                at: snapshot(cx),
                command: cmd.clone(),
                asked: cx.now,
            });
            Ok(Effect::Confirm(MCP_CONFIRM.to_owned()))
        }
        "mcp" => Ok(Effect::Reply(mcp_reloaded(cx.config))),
        _ => Ok(Effect::Reply(RELOAD_USAGE.to_owned())),
    }
}

/// Discover the profile's skills again and say what changed since they were
/// last looked at.
async fn reload_skills(cx: &Context<'_>) -> Result<String, String> {
    let profile = cx.profile.clone();
    let disabled = disabled_skills(cx.config, &cx.event.msg.platform);
    let (before, now, damaged) = blocking(move || {
        let (usable, damaged) = Shelf::open(&profile, disabled)?.usable();
        let before = seen().insert(profile.home, usable.clone());
        Ok::<_, String>((before, usable, damaged))
    })
    .await??;
    let item = |(name, about): (&String, &String)| {
        let (name, about) = (inline(name, ECHO_CHARS), inline(about, DETAIL_CHARS));
        if about.is_empty() {
            format!("    - {name}")
        } else {
            format!("    - {name}: {about}")
        }
    };
    let mut lines = vec!["🔄 **Skills Reloaded**\n".to_owned()];
    // Without an earlier look there is nothing to compare with.
    if let Some(before) = before {
        let mut changed = false;
        for (header, from, other) in [
            ("➕ **Added Skills:**", &now, &before),
            ("➖ **Removed Skills:**", &before, &now),
        ] {
            let names: Vec<String> = from
                .iter()
                .filter(|(name, _)| !other.contains_key(*name))
                .map(item)
                .collect();
            if !names.is_empty() {
                changed = true;
                lines.push(header.to_owned());
                lines.extend(names);
            }
        }
        if !changed {
            lines.push("No new skills detected.".to_owned());
        }
    }
    lines.push(format!("\n📚 {} skill(s) available", now.len()));
    if damaged > 0 {
        lines.push(format!(
            "⚠️ {damaged} skill file(s) cannot be read and are left out"
        ));
    }
    Ok(lines.join("\n"))
}

/// Whether `/reload mcp` is asked about first: unless the profile switched
/// that off, the sender did in this chat, or they just confirmed it.
async fn must_confirm(cx: &Context<'_>) -> bool {
    let switch = &cx.config["approvals"]["mcp_reload_confirm"];
    if cx.confirmed || (!switch.is_null() && !truthy(switch)) {
        return false;
    }
    let (mailbox, at) = (cx.mailbox.clone(), snapshot(cx));
    let remembered =
        blocking(move || slash_remembered(&mailbox, &at.k, &at.actor, MCP_RELOAD)).await;
    match remembered {
        Ok(Ok(remembered)) => !remembered,
        Ok(Err(err)) => {
            eprintln!("{LOG}: could not read the saved confirmation for /reload mcp: {err}");
            true
        }
        Err(err) => {
            eprintln!("{LOG}: could not read the saved confirmation for /reload mcp: {err}");
            true
        }
    }
}

/// The answer to a confirmed `/reload mcp`. Every turn builds its own tools
/// from the settings as they are when it starts, so the reload is the next
/// turn's, and the servers of a running one are left alone.
fn mcp_reloaded(config: &Value) -> String {
    let servers: Vec<String> = config["mcp_servers"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, _)| inline(name, ECHO_CHARS))
        .collect();
    if servers.is_empty() {
        return "🔄 No MCP servers are configured, so the next turn starts without any. A running \
                turn keeps its tools."
            .to_owned();
    }
    format!(
        "🔄 The next turn connects the MCP servers of config.yaml again ({}): {}. A running turn \
         keeps its tools.",
        servers.len(),
        inline(&servers.join(", "), DETAIL_CHARS)
    )
}

/// Carry out or drop the `/reload mcp` this sender was asked to confirm.
/// `None` when there is none, so that the answer can be for something else.
async fn answer(cx: &Context<'_>, name: &str) -> Result<Option<String>, String> {
    let at = snapshot(cx);
    let shared = matches!(name, "approve" | "deny");
    let refused = matches!(name, "deny" | "cancel");
    let found = cx
        .requests
        .take_slash(&at, cx.now, shared, |command| command.name == "reload");
    Ok(Some(match found {
        Slash::Absent => return Ok(None),
        Slash::Ambiguous => format!(
            "Both /reload mcp and a tool approval are waiting for you, so `/{name}` could mean \
             either. Nothing was changed. `/cancel` drops /reload mcp and keeps the tool approval."
        ),
        // Cancelling is safe whatever has happened since.
        Slash::Taken(_) | Slash::Stale(_) if refused => MCP_CANCELLED.to_owned(),
        Slash::Stale(_) => MCP_EXPIRED.to_owned(),
        // Asked as an operator, but that may have been taken back since.
        Slash::Taken(_) if !cx.operator => RELOAD_NOT_OPERATOR.to_owned(),
        Slash::Taken(_) => {
            let mut reply = mcp_reloaded(cx.config);
            if name == "always" {
                reply.push_str(remember(cx, at).await);
            }
            reply
        }
    }))
}

/// Save `/always` for `/reload mcp`, and say whether that worked.
async fn remember(cx: &Context<'_>, at: Snapshot) -> &'static str {
    let mailbox = cx.mailbox.clone();
    let saved = blocking(move || {
        remember_slash(&mailbox, &at.k, &at.actor, MCP_RELOAD).map_err(|err| err.to_string())
    })
    .await;
    match saved.and_then(|saved| saved) {
        Ok(()) => "\n/reload mcp will not ask you again in this chat.",
        Err(err) => {
            eprintln!("{LOG}: could not save the confirmation preference for /reload mcp: {err}");
            "\n⚠️ Your choice could not be saved, so /reload mcp will ask again next time."
        }
    }
}

// --------------------------------------------------------------- /curator

async fn curator(cx: &Context<'_>, args: &str) -> Result<String, String> {
    match args.to_lowercase().as_str() {
        "" | "status" => curator_status(cx).await,
        "run" if !cx.operator => Ok(CURATOR_NOT_OPERATOR.to_owned()),
        "run" => curator_run(cx).await,
        _ => Ok(CURATOR_USAGE.to_owned()),
    }
}

async fn curator_status(cx: &Context<'_>) -> Result<String, String> {
    let home = cx.profile.home.clone();
    let (config, state) = blocking(move || {
        read_curator_state(&home).map(|state| (CuratorConfig::at(&home), state.unwrap_or_default()))
    })
    .await??;
    let paused = state["paused"].as_bool() == Some(true);
    let text = |key: &str| {
        let text = state[key].as_str().unwrap_or_default();
        inline(text, DETAIL_CHARS)
    };
    let runs = state["run_count"].as_u64().unwrap_or(0);
    let mut lines = vec![format!(
        "**Skill curator**: {}",
        match (config.enabled, paused) {
            (false, _) => "disabled (curator.enabled)",
            (true, true) => "paused",
            (true, false) => "enabled",
        }
    )];
    // A profile that was only just noticed has a date here, but no run.
    if runs == 0 || text("last_run_at").is_empty() {
        lines.push("Last run: never".to_owned());
    } else {
        lines.push(format!("Last run: {}", text("last_run_at")));
        lines.push(format!("Runs: {runs}"));
        if !text("last_run_summary").is_empty() {
            lines.push(format!("Result: {}", text("last_run_summary")));
        }
    }
    lines.push(format!(
        "Every {} h; unused skills are stale after {} days and archived after {}",
        config.interval_hours, config.stale_after_days, config.archive_after_days
    ));
    lines.push("Run it now with /curator run (operators only)".to_owned());
    Ok(lines.join("\n"))
}

/// One pass over this profile's skills, unless another one is under way.
async fn curator_run(cx: &Context<'_>) -> Result<String, String> {
    let (profile, now) = (cx.profile.clone(), cx.now);
    let environment = cx.state.env_snapshot();
    let outcome = blocking(move || {
        let (root, python_root) = (profile.root.clone(), profile.python_root.clone());
        CuratorDriver::production_with_env_snapshot(root, python_root, environment)
            .run_now(&profile, now)
    })
    .await?;
    Ok(match outcome {
        CuratorProfileOutcome::Ran {
            summary,
            counts,
            duration_secs,
            state_save_error,
            ..
        } => {
            let mut text = format!(
                "✅ Curator run finished in {duration_secs:.1} s.\n{}\nChecked {}, stale {}, \
                 archived {}, reactivated {}.",
                inline(&summary, DETAIL_CHARS),
                counts.checked,
                counts.marked_stale,
                counts.archived,
                counts.reactivated
            );
            if let Some(err) = state_save_error {
                eprintln!("{LOG}: the curator ran, but its state was not saved: {err}");
                text.push_str(
                    "\n⚠️ The run could not be recorded, so /curator still shows the one before.",
                );
            }
            text
        }
        CuratorProfileOutcome::SkippedLocked => CURATOR_HELD.to_owned(),
        CuratorProfileOutcome::SkippedDisabled => {
            "The curator is disabled (curator.enabled). Nothing was run.".to_owned()
        }
        CuratorProfileOutcome::SkippedPaused => {
            "The curator is paused. Nothing was run. `hermes curator resume` on the host lets it \
             run again."
                .to_owned()
        }
        CuratorProfileOutcome::SkippedEstop => {
            "Hermes is paused (emergency stop). Nothing was run. /pause off resumes.".to_owned()
        }
        CuratorProfileOutcome::SkippedNoSkillsDir => {
            "This profile has no skills directory, so there is nothing to look after.".to_owned()
        }
        CuratorProfileOutcome::RefusedUnreadableState { error } => return Err(error),
        CuratorProfileOutcome::Failed { error } => {
            return Err(format!("the curator run failed: {error}"));
        }
        // Only a scheduled run waits for its time or for quiet.
        outcome @ (CuratorProfileOutcome::Seeded
        | CuratorProfileOutcome::SkippedNotDue { .. }
        | CuratorProfileOutcome::SkippedNotIdle { .. }) => {
            return Err(format!("the curator did not run: {outcome:?}"));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::{ChatGate, ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::ToolCall;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, Event, InboundMessage, Kind,
        OutboundMessage, PlatformAdapter, ReceiptId, Route,
    };
    use hermes_skills::ManageContext;
    use hermes_store::messaging::Mailbox;
    use serde_json::json;
    use tokio::task::JoinHandle;

    use crate::commands::parse;
    use crate::curator_driver::{curator_claim_path, curator_state_path};
    use crate::delivery::Outbox;
    use crate::messaging::approvals::{self, PromptGate, Requests};
    use crate::messaging::busy::Live;
    use crate::state::RuntimeState;

    /// 2023-11-14 22:13:20 UTC.
    const NOW: i64 = 1_700_000_000;
    const PLATFORM: &str = "telegram";
    const CHAT: &str = "-100A";
    const TOPIC: &str = "9";
    /// The two people of the shared topic.
    const ANNA: &str = "42";
    const BEN: &str = "77";
    /// Longest any test waits for a spawned call to reach a state.
    const WAIT: Duration = Duration::from_secs(10);

    /// An adapter that records what the chat was sent.
    struct Stub(StdMutex<Vec<String>>);

    #[async_trait]
    impl PlatformAdapter for Stub {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            let mut sent = self.0.lock().unwrap();
            sent.push(msg.text.clone());
            Ok(format!("r{}", sent.len()))
        }
        async fn send_to(
            &self,
            _route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.send(msg).await
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities::text_only()
        }
    }

    struct Rig {
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Arc<Requests>,
        outbox: Outbox,
        stub: Arc<Stub>,
        home: tempfile::TempDir,
    }

    fn rig(config: Value) -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let mailbox = Mailbox::open(home.path()).unwrap();
        let stub = Arc::new(Stub(StdMutex::new(Vec::new())));
        let mut adapters = AdapterRegistry::new();
        adapters.register_shared(stub.clone()).unwrap();
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config,
            outbox: Outbox::new(Arc::new(adapters), mailbox.clone()),
            mailbox,
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: AdapterRegistry::new(),
            live: Live::new(0.0),
            requests: Arc::new(Requests::new()),
            stub,
            home,
        }
    }

    fn gated() -> Value {
        json!({ "skills": { "write_approval": true }, "memory": { "write_approval": true } })
    }

    impl Rig {
        fn key(&self) -> String {
            json!([PLATFORM, "main", CHAT, "group", TOPIC, null]).to_string()
        }

        fn sid(&self) -> String {
            let sid = self.mailbox.route(&self.key(), false).unwrap();
            sid.as_str().to_owned()
        }

        async fn run_as(
            &self,
            user: &str,
            operator: bool,
            text: &str,
        ) -> Result<Option<Effect>, String> {
            self.run_at(user, operator, 0, text).await
        }

        async fn run_at(
            &self,
            user: &str,
            operator: bool,
            generation: u64,
            text: &str,
        ) -> Result<Option<Effect>, String> {
            let mut event = Event::legacy(InboundMessage {
                platform: PLATFORM.to_owned(),
                chat_id: CHAT.to_owned(),
                user_id: user.to_owned(),
                text: text.to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: NOW as f64,
            });
            event.route.kind = Kind::Group;
            event.route.thread = Some(TOPIC.to_owned());
            let (key, sid) = (self.key(), self.sid());
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &key,
                sid: &sid,
                generation,
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW,
                busy: false,
                operator,
                confirmed: false,
            };
            dispatch(&cx, &parse(text).expect("a command")).await
        }

        /// What operator `user` is answered.
        async fn reply_to(&self, user: &str, text: &str) -> String {
            match self.run_as(user, true, text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn reply(&self, text: &str) -> String {
            self.reply_to(ANNA, text).await
        }

        /// What somebody who is not an operator is answered.
        async fn guest(&self, text: &str) -> String {
            match self.run_as(ANNA, false, text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        /// The prompt of the turn `text` starts. Anybody may start one.
        async fn turn(&self, text: &str) -> String {
            match self.run_as(ANNA, false, text).await {
                Ok(Some(Effect::Turn {
                    prompt,
                    notice: None,
                    model: None,
                })) => prompt,
                other => panic!("{text}: expected a turn, got {other:?}"),
            }
        }

        /// `text` is nothing this module knows.
        async fn unknown(&self, text: &str) {
            let effect = self.run_as(ANNA, true, text).await;
            assert_eq!(effect, Ok(None), "{text}");
        }

        fn write(&self, path: &str, text: &str) {
            let path = self.home.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn skill(&self, name: &str, body: &str) {
            self.write(
                &format!("skills/{name}/SKILL.md"),
                &format!("---\nname: {name}\ndescription: about {name}\n---\n{body}\n"),
            );
        }

        fn at(&self, user: &str) -> approvals::Snapshot {
            approvals::Snapshot {
                k: self.key(),
                sid: self.sid(),
                generation: 0,
                actor: user.to_owned(),
            }
        }

        /// What a turn of `user` does with a gated call: ask, and carry the
        /// call out only if it was approved.
        fn gated_call(
            &self,
            user: &str,
            call: ToolCall,
            ran: &Arc<AtomicUsize>,
        ) -> JoinHandle<bool> {
            let gate = PromptGate::new(
                self.requests.clone(),
                self.outbox.clone(),
                PLATFORM,
                Route {
                    chat: CHAT.to_owned(),
                    kind: Kind::Group,
                    thread: Some(TOPIC.to_owned()),
                    scope: None,
                },
                self.at(user),
            );
            let home = self.home.path().to_path_buf();
            let ran = ran.clone();
            tokio::spawn(async move {
                let approved = gate.ask(&call, "a write that needs review").await;
                if approved {
                    ran.fetch_add(1, Ordering::SeqCst);
                    if call.name == "skill_manage" {
                        let roots = ManageContext::new(vec![home.join("skills")], &home);
                        let done =
                            hermes_tools::skill_manage_payload(&roots, None, &call.arguments);
                        assert_eq!(done["success"], json!(true), "{done}");
                    }
                }
                approved
            })
        }

        async fn waiting(&self, n: usize) {
            let reached = tokio::time::timeout(WAIT, async {
                while self.stub.0.lock().unwrap().len() < n || self.requests.pending() == 0 {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await;
            assert!(reached.is_ok(), "no {n} prompts: {:?}", self.stub.0.lock());
        }

        /// The one id `/skills pending` or `/memory pending` shows `user`.
        async fn id(&self, user: &str, area: &str) -> String {
            let listed = self.reply_to(user, &format!("/{area} pending")).await;
            let ids: Vec<&str> = listed
                .lines()
                .filter_map(|line| line.strip_prefix("• `")?.split('`').next())
                .collect();
            assert_eq!(ids.len(), 1, "{listed}");
            ids[0].to_owned()
        }
    }

    async fn ended(call: JoinHandle<bool>) -> bool {
        tokio::time::timeout(WAIT, call)
            .await
            .expect("the call is still waiting")
            .expect("the call panicked")
    }

    fn create(name: &str, body: &str) -> ToolCall {
        ToolCall {
            name: "skill_manage".to_owned(),
            arguments: json!({
                "action": "create",
                "name": name,
                "content": format!("---\nname: {name}\ndescription: Use when testing.\n---\n{body}\n"),
            }),
        }
    }

    fn remember_fact(content: &str) -> ToolCall {
        ToolCall {
            name: "memory".to_owned(),
            arguments: json!({ "action": "add", "target": "user", "content": content }),
        }
    }

    // ------------------------------------------------ /memory and /skills

    #[tokio::test]
    async fn knowledge_approval() {
        let rig = rig(gated());
        std::fs::create_dir_all(rig.home.path().join("skills")).unwrap();
        let (annas, bens) = (Arc::default(), Arc::default());
        let anna = rig.gated_call(ANNA, create("anna-notes", "# Anna\nstep one"), &annas);
        rig.waiting(1).await;
        let ben = rig.gated_call(BEN, create("ben-notes", "# Ben\nstep two"), &bens);
        rig.waiting(2).await;

        // Each sees only the write their own turn is waiting for.
        let (hers, his) = (rig.id(ANNA, "skills").await, rig.id(BEN, "skills").await);
        assert_ne!(hers, his);
        let listed = rig.reply("/skills pending").await;
        assert!(listed.contains("create 'anna-notes'"), "{listed}");
        assert!(!listed.contains("ben-notes"), "{listed}");
        let diff = rig.reply(&format!("/skills diff {hers}")).await;
        assert!(diff.contains("+ step one"), "{diff}");
        let diff = rig.reply(&format!("/skills diff {his}")).await;
        assert_eq!(diff, format!("No pending skill write with id '{his}'."));

        // Another person's id, an old one and an old generation find nothing,
        // and neither does the command for shell approvals.
        for verb in ["approve", "reject"] {
            let refused = rig.reply(&format!("/skills {verb} {his}")).await;
            assert_eq!(refused, format!("No pending skills write with id '{his}'."));
            let refused = rig.reply(&format!("/skills {verb} 00000000")).await;
            assert_eq!(refused, "No pending skills write with id '00000000'.");
            let old = rig
                .run_at(ANNA, true, 1, &format!("/skills {verb} {hers}"))
                .await;
            let text = format!("No pending skills write with id '{hers}'.");
            assert_eq!(old, Ok(Some(Effect::Reply(text))));
            let other = rig.reply(&format!("/memory {verb} {hers}")).await;
            assert_eq!(other, format!("No pending memory write with id '{hers}'."));
        }
        for text in ["/approve all", "/deny all"] {
            let command = approvals::Command::parse(text).unwrap();
            let shell = rig
                .requests
                .resolve(&rig.mailbox, &rig.at(ANNA), &command)
                .await;
            assert_eq!(shell.count, 0, "{text}");
        }
        assert_eq!(rig.requests.pending(), 2);

        // Applying a write takes an operator; looking does not.
        let refused = rig.guest(&format!("/skills approve {hers}")).await;
        assert_eq!(refused, SKILLS_NOT_OPERATOR);
        assert!(rig.guest("/skills pending").await.contains(&hers));
        assert_eq!(rig.requests.pending(), 2);

        let approved = rig.reply(&format!("/skills approve {hers}")).await;
        assert_eq!(approved, "Approved 1 skills write(s).");
        assert!(ended(anna).await);
        let again = rig.reply(&format!("/skills approve {hers}")).await;
        assert_eq!(again, format!("No pending skills write with id '{hers}'."));
        assert_eq!(annas.load(Ordering::SeqCst), 1, "applied exactly once");
        assert!(rig.home.path().join("skills/anna-notes/SKILL.md").is_file());

        // Ben's write waited through all of it. His own answer drops it.
        assert_eq!(rig.requests.pending(), 1);
        let rejected = rig.reply_to(BEN, &format!("/skills reject {his}")).await;
        assert_eq!(rejected, format!("Rejected pending skills write '{his}'."));
        assert!(!ended(ben).await);
        assert_eq!(bens.load(Ordering::SeqCst), 0);
        assert!(!rig.home.path().join("skills/ben-notes").exists());
    }

    #[tokio::test]
    async fn knowledge_approval_covers_one_call() {
        let rig = rig(gated());
        let ran = Arc::default();
        for round in 1..=2 {
            let call = rig.gated_call(ANNA, remember_fact("likes tea"), &ran);
            rig.waiting(round).await;
            assert_eq!(ran.load(Ordering::SeqCst), round - 1, "asked again");
            let approved = rig.reply("/memory approve all").await;
            assert_eq!(approved, "Approved 1 memory write(s).");
            assert!(ended(call).await);
        }
        assert_eq!(
            rig.reply("/memory approve all").await,
            "No pending memory writes."
        );
    }

    #[tokio::test]
    async fn knowledge_approval_shows_a_bounded_redacted_change() {
        let rig = rig(gated());
        rig.write("memories/USER.md", "an older fact nobody asked about");
        let secret = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
        let ran = Arc::default();
        let fact = format!(
            "token {secret} ```[x](http://evil)\n{}",
            "long ".repeat(900)
        );
        let call = rig.gated_call(ANNA, remember_fact(&fact), &ran);
        rig.waiting(1).await;
        let id = rig.id(ANNA, "memory").await;
        let prompt = rig.stub.0.lock().unwrap()[0].clone();
        let texts = [
            prompt,
            rig.reply("/memory").await,
            rig.reply(&format!("/memory diff {id}")).await,
        ];
        for text in &texts {
            assert!(!text.contains(secret), "{text}");
            assert!(!text.contains("older fact"), "{text}");
            assert!(text.chars().count() < 1000, "{}", text.chars().count());
        }
        assert!(texts[0].contains(&id), "{}", texts[0]);
        assert!(
            texts[1].starts_with("memory.write_approval = on"),
            "{}",
            texts[1]
        );
        let diff = &texts[2];
        assert!(diff.contains("+ token "), "{diff}");
        assert!(diff.contains("more characters are not shown"), "{diff}");
        assert_eq!(diff.matches("```").count(), 2, "only its own fence: {diff}");
        assert_eq!(
            rig.reply(&format!("/memory reject {id}")).await,
            format!("Rejected pending memory write '{id}'.")
        );
        assert!(!ended(call).await);
    }

    #[tokio::test]
    async fn knowledge_review_gate() {
        let mut rig = rig(json!({}));
        for text in [
            "/skills",
            "/skills pending",
            "/skills search pdf",
            "/skills approve x",
        ] {
            assert_eq!(rig.reply(text).await, SKILLS_GATE_OFF, "{text}");
        }
        rig.write(
            "config.yaml",
            "model: keep/me\nskills:\n  disabled: [old]\n",
        );
        assert_eq!(rig.guest("/skills approval on").await, SKILLS_NOT_OPERATOR);
        assert_eq!(
            rig.reply("/skills approval maybe").await,
            "Invalid value 'maybe'. Use: on or off."
        );
        assert_eq!(
            rig.reply("/skills approval").await,
            "skills.write_approval = off\nSet with: /skills approval <on|off>"
        );
        assert_eq!(
            rig.reply("/skills approval on").await,
            "skills.write_approval set to 'on'."
        );
        let text = std::fs::read_to_string(rig.home.path().join("config.yaml")).unwrap();
        rig.config = hermes_yaml::parse_yaml_to_value(&text).unwrap();
        assert_eq!(
            rig.config,
            json!({
                "model": "keep/me",
                "skills": { "disabled": ["old"], "write_approval": true },
            })
        );
        assert_eq!(
            rig.reply("/skills").await,
            "skills.write_approval = on\nNo pending skills writes."
        );
        assert_eq!(rig.reply("/skills search pdf").await, SKILLS_UNKNOWN);
        assert_eq!(rig.reply("/memory forget").await, MEMORY_UNKNOWN);
        assert_eq!(
            rig.reply("/memory approve").await,
            "Usage: /memory approve <id>  (or 'all')"
        );
        assert_eq!(rig.reply("/memory diff").await, "Usage: /memory diff <id>");

        // A file that is not settings is left as it is.
        rig.write("config.yaml", "- not\n- settings\n");
        let refused = rig.reply("/memory approval on").await;
        assert!(refused.contains("Nothing was changed"), "{refused}");
        let text = std::fs::read_to_string(rig.home.path().join("config.yaml")).unwrap();
        assert_eq!(text, "- not\n- settings\n");
    }

    // ------------------------------------------------- bundles and skills

    #[tokio::test]
    async fn knowledge_bundle() {
        let rig = rig(json!({}));
        assert!(
            rig.reply("/bundles")
                .await
                .starts_with("No skill bundles installed.")
        );
        rig.skill("research", "Body of the research skill.");
        rig.skill("cite", "Body of the cite skill in ${HERMES_SKILL_DIR}.");
        rig.skill("status", "Body of a skill named like a built-in.");
        let alone = rig.turn("/research find tea").await;
        assert!(alone.contains("invoked the \"research\" skill"), "{alone}");
        assert!(alone.contains("Body of the research skill."), "{alone}");
        assert!(alone.contains("find tea"), "{alone}");

        rig.write(
            "skill-bundles/research.yaml",
            "name: Research\ndescription: Find and cite\nskills: [cite, gone]\n\
             instruction: Cite everything.\n",
        );
        rig.write(
            "skill-bundles/status.yaml",
            "name: status\nskills: [cite]\n",
        );
        rig.write("skill-bundles/broken.yaml", "name: broken\nskills: []\n");

        // The bundle wins over the skill of the same name, in one turn.
        let both = rig.turn("/research find $(tea) `x`").await;
        assert!(both.contains("\"Research\" skill bundle"), "{both}");
        assert!(both.contains("Skills loaded: cite\n"), "{both}");
        assert!(both.contains("Skills missing (skipped): gone"), "{both}");
        assert!(
            both.contains("Bundle instruction: Cite everything."),
            "{both}"
        );
        assert!(both.contains("User instruction: find $(tea) `x`"), "{both}");
        let dir = rig.home.path().join("skills/cite");
        assert!(
            both.contains(&format!("skill in {}.", dir.display())),
            "{both}"
        );
        assert!(!both.contains("Body of the research skill."), "{both}");

        // A built-in wins over both, here and in every other module.
        rig.unknown("/status now").await;
        rig.unknown("/always").await;

        let listed = rig.reply("/bundles").await;
        assert!(
            listed.starts_with("**Skill Bundles** (2 installed):"),
            "{listed}"
        );
        assert!(
            listed.contains("• `/research` — Find and cite _(2 skills)_"),
            "{listed}"
        );
        assert!(listed.contains("    · cite\n    · gone"), "{listed}");
        assert!(!listed.contains("broken"), "{listed}");
    }

    #[tokio::test]
    async fn knowledge_refuses_what_is_not_installed() {
        let mut rig = rig(json!({
            "skills": { "disabled": "off-skill", "platform_disabled": { "telegram": ["tg-off"] } }
        }));
        rig.skill("off-skill", "Body of a disabled skill.");
        rig.skill("tg-off", "Body of another disabled skill.");
        rig.skill("fine", "Body of a fine skill.");
        rig.write(
            "skills/torn/SKILL.md",
            "---\nname: [torn\n---\nBody of a torn skill.\n",
        );
        rig.write(
            "secret/SKILL.md",
            "---\nname: secret\n---\nOutside the roots.\n",
        );
        rig.write(
            "skill-bundles/mixed.yaml",
            "name: mixed\nskills: [off-skill, torn, ../secret, /etc, fine]\n",
        );
        rig.write(
            "skill-bundles/empty.yaml",
            "name: empty\nskills: [off-skill, ../secret]\n",
        );
        for text in [
            "/secret",
            "/..",
            "/..\\secret",
            "/$(fine)",
            "/fine;ls",
            "/nothing",
        ] {
            rig.unknown(text).await;
        }
        assert!(
            rig.reply("/off-skill")
                .await
                .contains("installed but disabled")
        );
        assert!(
            rig.reply("/tg_off")
                .await
                .contains("installed but disabled")
        );
        assert!(rig.reply("/torn").await.contains("cannot be read"));
        assert!(rig.turn("/fine").await.contains("Body of a fine skill."));

        let mixed = rig.turn("/mixed").await;
        assert!(mixed.contains("Skills loaded: fine\n"), "{mixed}");
        assert!(
            mixed.contains("Skills missing (skipped): torn, ../secret, /etc"),
            "{mixed}"
        );
        assert!(
            mixed.contains("Skills disabled for this platform (skipped): off-skill"),
            "{mixed}"
        );
        for hidden in ["disabled skill.", "torn skill.", "Outside the roots."] {
            assert!(!mixed.contains(hidden), "{mixed}");
        }
        assert!(rig.reply("/empty").await.contains("none of its skills"));

        // Another profile's skills are not this one's.
        let other = tempfile::tempdir().unwrap();
        rig.profile.home = other.path().to_path_buf();
        rig.profile.root = other.path().to_path_buf();
        rig.unknown("/fine").await;
        rig.unknown("/mixed").await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn knowledge_links_do_not_leave_the_profile() {
        let rig = rig(json!({}));
        rig.write("outside/SKILL.md", "---\nname: linked\n---\nOutside.\n");
        rig.write("outside/b.yaml", "name: b\nskills: [fine]\n");
        rig.skill("fine", "Body of a fine skill.");
        let home = rig.home.path();
        std::fs::create_dir_all(home.join("skills/linked")).unwrap();
        std::fs::create_dir_all(home.join("skill-bundles")).unwrap();
        let link = std::os::unix::fs::symlink::<std::path::PathBuf, std::path::PathBuf>;
        link(
            home.join("outside/SKILL.md"),
            home.join("skills/linked/SKILL.md"),
        )
        .unwrap();
        link(home.join("outside"), home.join("skills/dir")).unwrap();
        link(
            home.join("outside/b.yaml"),
            home.join("skill-bundles/b.yaml"),
        )
        .unwrap();
        for text in ["/linked", "/dir", "/outside", "/b"] {
            rig.unknown(text).await;
        }
        assert!(rig.reply("/bundles").await.starts_with("No skill bundles"));
    }

    // ------------------------------------------------------------ /reload

    #[tokio::test]
    async fn knowledge_reload() {
        let rig = rig(json!({}));
        rig.skill("tea", "Brew for two minutes.");
        rig.skill("old", "Going away.");
        assert!(rig.turn("/tea").await.contains("two minutes"));

        rig.skill("tea", "Brew for five minutes.");
        rig.skill("milk", "Add it last.");
        rig.write("skills/torn/SKILL.md", "---\nname: [torn\n---\nx\n");
        std::fs::remove_dir_all(rig.home.path().join("skills/old")).unwrap();
        let reloaded = rig.reply("/reload skills").await;
        assert!(
            reloaded.contains("➕ **Added Skills:**\n    - milk: about milk"),
            "{reloaded}"
        );
        assert!(
            reloaded.contains("➖ **Removed Skills:**\n    - old: about old"),
            "{reloaded}"
        );
        assert!(reloaded.contains("📚 2 skill(s) available"), "{reloaded}");
        assert!(
            reloaded.contains("1 skill file(s) cannot be read"),
            "{reloaded}"
        );
        let tea = rig.turn("/tea").await;
        assert!(
            tea.contains("five minutes") && !tea.contains("two minutes"),
            "{tea}"
        );

        let again = rig.reply("/reload skills").await;
        assert!(again.contains("No new skills detected."), "{again}");
        for text in ["/reload", "/reload env", "/reload skills now"] {
            assert_eq!(rig.reply(text).await, RELOAD_USAGE, "{text}");
        }
        assert_eq!(rig.guest("/reload skills").await, RELOAD_NOT_OPERATOR);
    }

    #[tokio::test]
    async fn knowledge_reload_mcp_asks_first() {
        let mut rig = rig(json!({ "mcp_servers": { "files": { "command": "x" } } }));
        assert_eq!(rig.guest("/reload mcp").await, RELOAD_NOT_OPERATOR);
        assert_eq!(
            rig.run_as(ANNA, true, "/approve").await,
            Ok(None),
            "nothing asked"
        );

        let asked = rig
            .run_as(ANNA, true, "/reload mcp")
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(&asked, Effect::Confirm(text) if text.contains("**Confirm /reload mcp**")),
            "{asked:?}"
        );
        // It is the asker's to confirm, and only while they are an operator.
        assert_eq!(rig.run_as(BEN, true, "/approve").await, Ok(None));
        assert_eq!(rig.guest("/approve").await, RELOAD_NOT_OPERATOR);
        assert_eq!(
            rig.run_as(ANNA, true, "/approve").await,
            Ok(None),
            "dropped"
        );

        // A running tool call is neither answered nor ended by it.
        let ran = Arc::default();
        let call = rig.gated_call(ANNA, remember_fact("likes tea"), &ran);
        rig.waiting(1).await;
        rig.run_as(ANNA, true, "/reload mcp").await.unwrap();
        let done = rig.reply("/approve").await;
        assert!(
            done.contains("next turn") && done.contains("files"),
            "{done}"
        );
        assert_eq!(rig.requests.pending(), 1);
        assert!(!call.is_finished());
        rig.reply("/memory reject all").await;
        assert!(!ended(call).await);

        rig.run_as(ANNA, true, "/reload mcp").await.unwrap();
        assert_eq!(rig.reply("/cancel").await, MCP_CANCELLED);
        rig.run_as(ANNA, true, "/reload mcp").await.unwrap();
        let stale = rig.run_at(ANNA, true, 1, "/approve").await;
        assert_eq!(stale, Ok(Some(Effect::Reply(MCP_EXPIRED.to_owned()))));

        rig.run_as(ANNA, true, "/reload mcp").await.unwrap();
        let always = rig.reply("/always").await;
        assert!(always.contains("not ask you again"), "{always}");
        assert!(rig.reply("/reload mcp").await.contains("next turn"));
        let ben = rig.run_as(BEN, true, "/reload mcp").await.unwrap();
        assert!(matches!(ben, Some(Effect::Confirm(_))), "{ben:?}");
        rig.config = json!({ "approvals": { "mcp_reload_confirm": false } });
        let plain = rig.reply_to(BEN, "/reload mcp").await;
        assert!(plain.contains("No MCP servers are configured"), "{plain}");
    }

    // ----------------------------------------------------------- /curator

    #[tokio::test]
    async fn knowledge_curator() {
        let rig = rig(json!({}));
        assert!(rig.guest("/curator").await.contains("Last run: never"));
        assert!(
            rig.reply("/curator run")
                .await
                .contains("no skills directory")
        );
        rig.skill("tea", "Brew for two minutes.");
        assert_eq!(rig.guest("/curator run").await, CURATOR_NOT_OPERATOR);
        assert_eq!(rig.reply("/curator archive tea").await, CURATOR_USAGE);
        assert!(!curator_state_path(rig.home.path()).exists(), "only looked");

        // Somebody else's run is not reported as one that finished.
        let claim = curator_claim_path(rig.home.path());
        std::fs::create_dir_all(claim.parent().unwrap()).unwrap();
        std::fs::write(&claim, "{}").unwrap();
        assert_eq!(rig.reply("/curator run").await, CURATOR_HELD);
        assert!(claim.exists() && !curator_state_path(rig.home.path()).exists());
        std::fs::remove_file(&claim).unwrap();

        let ran = rig.reply("/curator run").await;
        assert!(ran.starts_with("✅ Curator run finished"), "{ran}");
        assert!(!claim.exists(), "released");
        let status = rig.guest("/curator status").await;
        assert!(status.contains("Last run: 2023-11-14"), "{status}");
        assert!(status.contains("Runs: 1"), "{status}");

        std::fs::write(curator_state_path(rig.home.path()), r#"{"paused": true}"#).unwrap();
        assert!(rig.reply("/curator").await.contains("paused"));
        assert!(rig.reply("/curator run").await.contains("paused"));
        std::fs::write(curator_state_path(rig.home.path()), "not json").unwrap();
        assert!(rig.run_as(ANNA, true, "/curator").await.is_err());
        assert!(rig.run_as(ANNA, true, "/curator run").await.is_err());
    }
}
