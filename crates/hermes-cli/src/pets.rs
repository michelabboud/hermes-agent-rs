//! Local pet settings and selection (upstream `hermes_cli/pets.py`
//! `_cmd_list --installed`, `_cmd_select`, `_cmd_off`, `_cmd_scale`
//! and `agent/pet/store.py` installed layout).
//!
//! Only already-installed pets under the confined profile `pets/`
//! directory are read here: `<home>/pets/<slug>/pet.json`
//! (`id`, `displayName`, `description`, `spritesheetPath`) plus a
//! spritesheet file. The petdex gallery (`pets list`, `pets install`)
//! fetches the public manifest and petdex-hosted assets with the
//! browser SSRF guard on every hop; rendering stays refused by name
//! in `cli_tails_c::run_pets` (F21 scope).
//!
//! Config surface: `display.pet.slug` (empty/unset = upstream
//! implicit first-installed selection, resolved by later renderer
//! tasks), `display.pet.enabled` (false until selected), and
//! `display.pet.scale` (default 0.33 upstream; here clamped
//! inclusive to 0.1..=3.0). `select` persists slug+enabled
//! together under the shared config write lock; `off` clears
//! `enabled` only; `scale` writes `scale` only.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::tui::{ConfigEdit, try_update_profile_config};

/// Inclusive `display.pet.scale` bounds (upstream
/// `agent/pet/constants.py` `MIN_SCALE`/`MAX_SCALE`).
pub(crate) const MIN_SCALE: f64 = 0.1;
pub(crate) const MAX_SCALE: f64 = 3.0;

/// Conventional spritesheet names probed when `pet.json` declares
/// none (upstream `store.py::_resolve_spritesheet`).
const SPRITESHEET_NAMES: [&str; 4] = [
    "spritesheet.webp",
    "spritesheet.png",
    "sprite.webp",
    "sprite.png",
];

/// One installed pet: metadata from `<pets-dir>/<slug>/pet.json`
/// plus its resolved spritesheet path (upstream `InstalledPet`).
#[derive(Clone, Debug)]
pub(crate) struct InstalledPet {
    pub(crate) slug: String,
    pub(crate) display_name: String,
    pub(crate) directory: PathBuf,
    pub(crate) spritesheet: PathBuf,
}

/// The profile-scoped pets directory (`<home>/pets`, upstream
/// `store.pets_dir()`).
pub(crate) fn pets_dir(home: &Path) -> PathBuf {
    home.join("pets")
}

/// Validate a slug (or bare filename) as one confined path segment.
///
/// Rejects empty, `.`/`..`, leading-dot (covers `.thumbs`),
/// separators, control/whitespace, and characters outside
/// `[A-Za-z0-9._-]` so `<pets-dir>/<slug>` can never escape the
/// pets directory.
pub(crate) fn valid_bare_name(raw: &str) -> Option<String> {
    let name = raw.trim();
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || name.ends_with('.')
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return None;
    }
    Some(name.to_owned())
}

/// The confined pet directory for a validated slug: it must be a
/// direct, non-symlink child of the canonical pets directory.
fn confined_pet_dir(home: &Path, slug: &str) -> Option<PathBuf> {
    let root = pets_dir(home);
    let root_canon = std::fs::canonicalize(&root).ok()?;
    let dir = root.join(slug);
    let meta = std::fs::symlink_metadata(&dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let dir_canon = std::fs::canonicalize(&dir).ok()?;
    if dir_canon.parent() != Some(root_canon.as_path()) {
        return None;
    }
    Some(dir)
}

/// Whether `path` is a non-symlink regular file whose canonical
/// parent is the canonical pet directory.
fn is_confined_file(directory: &Path, path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    let (Ok(dir_canon), Ok(path_canon)) = (
        std::fs::canonicalize(directory),
        std::fs::canonicalize(path),
    ) else {
        return false;
    };
    path_canon.parent() == Some(dir_canon.as_path())
}

/// Read `<dir>/pet.json` as a JSON object; missing, unreadable, or
/// non-object content yields an empty object (upstream
/// `store.py::_read_pet_json`, including its UTF-8 BOM tolerance).
fn read_pet_json(directory: &Path) -> Value {
    let path = directory.join("pet.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Value::Object(Default::default());
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    match serde_json::from_str::<Value>(text) {
        Ok(v @ Value::Object(_)) => v,
        _ => Value::Object(Default::default()),
    }
}

/// Text form of a `pet.json` field: strings trimmed with
/// control characters (ANSI escapes, newlines) flattened to
/// spaces so bundle-supplied names cannot forge terminal
/// lines, other scalars stringified, missing/blank yields
/// `fallback`.
fn pet_json_text(meta: &Value, key: &str, fallback: &str) -> String {
    match meta.get(key) {
        Some(Value::String(s)) => {
            let cleaned: String = s
                .chars()
                .map(|ch| if ch.is_control() { ' ' } else { ch })
                .collect();
            let t = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
            if t.is_empty() { fallback.to_owned() } else { t }
        }
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        _ => fallback.to_owned(),
    }
}

/// Honor a validated `spritesheetPath`, else probe the conventional
/// names, else the stable `spritesheet.webp` default (which may not
/// exist; callers check `is_file()` — upstream `exists`).
fn resolve_spritesheet(directory: &Path, meta: &Value) -> PathBuf {
    let mut names: Vec<String> = Vec::new();
    if let Some(declared) = meta
        .get("spritesheetPath")
        .and_then(Value::as_str)
        .and_then(valid_bare_name)
    {
        names.push(declared);
    }
    names.extend(SPRITESHEET_NAMES.iter().map(|s| (*s).to_owned()));
    for name in names {
        let candidate = directory.join(&name);
        if is_confined_file(directory, &candidate) {
            return candidate;
        }
    }
    directory.join("spritesheet.webp")
}

/// Load the pet for `slug` from the confined profile pets
/// directory, or `None` if the slug is invalid or no such confined
/// directory exists. Mirrors upstream `store.load_pet`: the
/// spritesheet need not exist for a pet to load.
pub(crate) fn load_pet(home: &Path, slug: &str) -> Option<InstalledPet> {
    let slug = valid_bare_name(slug)?;
    let directory = confined_pet_dir(home, &slug)?;
    let meta = read_pet_json(&directory);
    let display_name = pet_json_text(&meta, "displayName", &slug);
    let spritesheet = resolve_spritesheet(&directory, &meta);
    Some(InstalledPet {
        slug,
        display_name,
        directory,
        spritesheet,
    })
}

/// Every installed pet (confined dirs whose spritesheet is on
/// disk), sorted by slug (upstream `store.installed_pets`).
pub(crate) fn installed_pets(home: &Path) -> Vec<InstalledPet> {
    let root = pets_dir(home);
    let Ok(entries) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut slugs: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|n| valid_bare_name(&n))
        .collect();
    slugs.sort();
    slugs.dedup();
    slugs
        .into_iter()
        .filter_map(|slug| load_pet(home, &slug))
        .filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
        .collect()
}

/// `pets list --installed` lines (upstream `_cmd_list` installed
/// branch, including the empty-list hint).
pub(crate) fn installed_pets_lines(home: &Path) -> Vec<String> {
    let pets = installed_pets(home);
    if pets.is_empty() {
        return vec!["No pets installed. Try: hermes pets install boba".to_owned()];
    }
    let mut lines = vec![format!("Installed pets ({}):", pets.len())];
    for pet in &pets {
        lines.push(format!("  {:<24} {}", pet.slug, pet.display_name));
    }
    lines
}

/// The mutable `display.pet` mapping, promoting `display` and
/// `pet` to mappings when missing or not mappings already.
fn ensure_pet_section(root: &mut Value) -> &mut serde_json::Map<String, Value> {
    if !root.is_object() {
        *root = Value::Object(Default::default());
    }
    let root_map = root.as_object_mut().expect("object ensured above");
    let display = root_map
        .entry("display".to_owned())
        .or_insert_with(|| Value::Object(Default::default()));
    if !display.is_object() {
        *display = Value::Object(Default::default());
    }
    let pet = display
        .as_object_mut()
        .expect("object ensured above")
        .entry("pet".to_owned())
        .or_insert_with(|| Value::Object(Default::default()));
    if !pet.is_object() {
        *pet = Value::Object(Default::default());
    }
    pet.as_object_mut().expect("object ensured above")
}

/// Persist any subset of `display.pet.{slug,enabled,scale}` under
/// the shared config write lock in one transaction (upstream
/// `_update_pet_config` + `save_config`).
fn update_pet_config(
    home: &Path,
    slug: Option<&str>,
    enabled: Option<bool>,
    scale: Option<f64>,
) -> Result<(), String> {
    try_update_profile_config(home, |root| {
        let pet = ensure_pet_section(root);
        if let Some(slug) = slug {
            pet.insert("slug".to_owned(), Value::String(slug.to_owned()));
        }
        if let Some(enabled) = enabled {
            pet.insert("enabled".to_owned(), Value::Bool(enabled));
        }
        if let Some(scale) = scale {
            let number = serde_json::Number::from_f64(scale)
                .ok_or_else(|| format!("invalid pet scale: {scale}"))?;
            pet.insert("scale".to_owned(), Value::Number(number));
        }
        Ok(ConfigEdit::Write(()))
    })
}

/// Persist `slug` as the active pet with `enabled=true` (upstream
/// `_set_active`). The slug must name an installed pet (confined
/// dir with a spritesheet on disk); any other slug refuses before
/// any write.
pub(crate) fn select_pet(home: &Path, slug: &str) -> Result<InstalledPet, String> {
    let shown = slug.trim();
    let pet = load_pet(home, shown)
        .filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
        .ok_or_else(|| format!("'{shown}' is not installed — run: hermes pets install {shown}"))?;
    update_pet_config(home, Some(&pet.slug), Some(true), None)?;
    Ok(pet)
}

/// `select_pet` plus the upstream success line.
pub(crate) fn select_pet_line(home: &Path, slug: &str) -> Result<String, String> {
    let pet = select_pet(home, slug)?;
    Ok(format!(
        "✓ active pet set to {} (display.pet.slug={}, enabled)",
        pet.display_name, pet.slug
    ))
}

/// Clear `display.pet.enabled` only; the slug is retained
/// (upstream `_cmd_off`).
pub(crate) fn disable_pet(home: &Path) -> Result<(), String> {
    update_pet_config(home, None, Some(false), None)
}

/// `disable_pet` plus the upstream success line.
pub(crate) fn off_pet_line(home: &Path) -> Result<String, String> {
    disable_pet(home)?;
    Ok("✓ pet disabled (display.pet.enabled=false)".to_owned())
}

/// Parse and persist `display.pet.scale` (upstream
/// `set_pet_scale`): the value must be a finite number, clamped
/// inclusive to `MIN_SCALE..=MAX_SCALE`. Non-numeric or
/// non-finite input refuses before any write, so a YAML/JSON
/// number is always persisted.
pub(crate) fn set_pet_scale(home: &Path, factor: &str) -> Result<f64, String> {
    let shown = factor.trim();
    let parsed = shown
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("not a number: '{shown}' — try a value like 0.5"))?;
    let scale = parsed.clamp(MIN_SCALE, MAX_SCALE);
    update_pet_config(home, None, None, Some(scale))?;
    Ok(scale)
}

/// Upstream `%g` scale text (6 significant digits, trailing
/// zeros dropped): `0.5`, `0.1`, `3`, `1.23456789` as `1.23457`.
/// The clamped range (0.1..=3.0) never needs exponent form.
fn format_scale(scale: f64) -> String {
    if scale == 0.0 {
        return "0".to_owned();
    }
    let sci = format!("{scale:.5e}");
    let (mantissa, exp_text) = sci.split_once('e').expect("scientific form");
    let exp: i32 = exp_text.parse().expect("exponent");
    let mut digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    if exp >= 0 {
        let int_len = (exp + 1) as usize;
        let mut out = String::new();
        for i in 0..int_len {
            out.push(digits.chars().nth(i).unwrap_or('0'));
        }
        if digits.len() > int_len {
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
        out
    } else {
        format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

/// `set_pet_scale` plus the upstream success line.
pub(crate) fn set_pet_scale_line(home: &Path, factor: &str) -> Result<String, String> {
    let scale = set_pet_scale(home, factor)?;
    Ok(format!(
        "✓ pet scale set to {} (display.pet.scale)",
        format_scale(scale)
    ))
}

/// Parse one numbered-picker answer (upstream `_interactive_pick`):
/// empty defaults to the first pet, non-numeric input is a
/// cancellation, and an out-of-range number is an invalid
/// selection. Errors are bare; the `✗ ` prefix is the caller's.
pub(crate) fn parse_pick(line: &str, len: usize) -> Result<usize, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return if len > 0 {
            Ok(0)
        } else {
            Err("invalid selection".to_owned())
        };
    }
    match trimmed.parse::<usize>() {
        Ok(n) if n >= 1 && n <= len => Ok(n - 1),
        Ok(_) => Err("invalid selection".to_owned()),
        Err(_) => Err("cancelled".to_owned()),
    }
}

/// Offer the existing numbered selection for `pets select` with no
/// slug (upstream `_interactive_pick`): print the numbered list,
/// prompt `Select a pet [1]: `, and read one line from stdin.
pub(crate) fn prompt_pet_selection(home: &Path) -> Result<InstalledPet, String> {
    let pets = installed_pets(home);
    if pets.is_empty() {
        return Err("no pets installed — run: hermes pets install boba".to_owned());
    }
    println!("Installed pets:");
    for (idx, pet) in pets.iter().enumerate() {
        println!("  {}. {:<24} {}", idx + 1, pet.slug, pet.display_name);
    }
    print!("Select a pet [1]: ");
    std::io::stdout()
        .flush()
        .map_err(|e| format!("cannot prompt for pet selection: {e}"))?;
    let stdin = std::io::stdin();
    let mut line = String::new();
    let n = stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("cannot read pet selection: {e}"))?;
    if n == 0 {
        return Err("cancelled".to_owned());
    }
    let idx = parse_pick(&line, pets.len())?;
    Ok(pets[idx].clone())
}

/// The public petdex manifest (upstream `manifest.MANIFEST_URL`).
/// It 307-redirects to a JSON document on R2, so the manifest leg
/// follows redirects off-host while assets stay host-pinned.
pub(crate) const PETDEX_MANIFEST_URL: &str = "https://petdex.dev/api/manifest";
/// Request UA for every petdex fetch (upstream `_HTTP_HEADERS`).
const PETDEX_USER_AGENT: &str = "hermes-agent-petdex";
/// Manifest fetch budget (upstream `_DEFAULT_TIMEOUT`).
const MANIFEST_TIMEOUT: Duration = Duration::from_secs(10);
/// Per-asset fetch budget (upstream `_DOWNLOAD_TIMEOUT`).
const ASSET_TIMEOUT: Duration = Duration::from_secs(60);
/// Per-response byte cap for every petdex fetch. The plan caps one
/// asset response at 16 MiB; the manifest and pet.json share the
/// same bound (a manifest is ~100 KiB, so this is pure headroom).
const FETCH_BYTE_CAP: u64 = 16 * 1024 * 1024;
/// Redirect hops followed before a fetch refuses.
const MAX_PETDEX_REDIRECTS: u8 = 5;
/// In-process manifest cache TTL (upstream `_MANIFEST_TTL`).
const GALLERY_CACHE_TTL: Duration = Duration::from_secs(300);
/// Largest spritesheet side the install accepts: an anti-OOM bound
/// (byte caps do not bound decoded pixels), far above real sheets.
const MAX_SPRITE_SIDE: u32 = 4096;
/// Largest accepted pixel count (4096 x 4096 RGBA = 64 MiB).
const MAX_SPRITE_PIXELS: u64 = 16_777_216;

/// One pet's row in the manifest (upstream `ManifestEntry`, minus
/// the never-fetched `zip_url`/`submitted_by`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PetGalleryEntry {
    pub slug: String,
    pub display_name: String,
    pub kind: String,
    pub spritesheet_url: String,
    pub pet_json_url: Option<String>,
}

/// Parse the gallery manifest: require the `pets` array, skip
/// non-object rows, invalid slugs, and blank sprite URLs.
pub(crate) fn parse_gallery(text: &str) -> Result<Vec<PetGalleryEntry>, String> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| format!("petdex manifest is not valid JSON: {e}"))?;
    let pets = root
        .get("pets")
        .and_then(Value::as_array)
        .ok_or_else(|| "petdex manifest had no 'pets' array".to_owned())?;
    let mut entries = Vec::new();
    for raw in pets {
        let Value::Object(obj) = raw else {
            continue;
        };
        let slug_raw = match obj.get("slug") {
            Some(Value::String(slug)) => slug.clone(),
            Some(Value::Number(n)) => n.to_string(),
            Some(Value::Bool(b)) => b.to_string(),
            _ => continue,
        };
        let Some(slug) = valid_bare_name(&slug_raw) else {
            continue;
        };
        let Some(sprite) = obj
            .get("spritesheetUrl")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
        else {
            continue;
        };
        entries.push(PetGalleryEntry {
            slug: slug.clone(),
            display_name: pet_json_text(raw, "displayName", &slug),
            kind: pet_json_text(raw, "kind", "pet"),
            spritesheet_url: sprite.to_owned(),
            pet_json_url: obj
                .get("petJsonUrl")
                .and_then(Value::as_str)
                .map(|url| url.trim().to_owned())
                .filter(|url| !url.is_empty()),
        });
    }
    Ok(entries)
}

/// One transport answer: a response body, or a redirect target to
/// resolve against the request URL. The redirect loop lives above
/// this seam so its policy is testable without the network.
pub(crate) enum FetchResult {
    Body(Vec<u8>),
    Redirect(String),
}

/// Host policy for one fetch: the manifest may follow its CDN
/// redirect off-host; assets stay pinned to petdex.
#[derive(Clone, Copy)]
enum HostPolicy {
    AnyHttps,
    PetdexOnly,
}

/// Whether a URL's host is petdex.dev exactly or a subdomain of it
/// (upstream `_is_petdex_host`, including its trailing-dot refusal).
fn is_petdex_host(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
    host == "petdex.dev" || host.ends_with(".petdex.dev")
}

/// Per-hop guard: the browser SSRF shape check, then https-only,
/// then the petdex pin for assets. Errors name at most the host,
/// never the URL (which may carry userinfo on the refused hop).
fn check_fetch_hop(hop: &str, policy: HostPolicy) -> Result<(), String> {
    let host_of = |hop: &str| {
        reqwest::Url::parse(hop.trim())
            .ok()
            .and_then(|parsed| parsed.host_str().map(str::to_owned))
            .unwrap_or_else(|| "?".to_owned())
    };
    let checked = hermes_browser::ssrf::check_url(
        hop,
        hermes_browser::ssrf::SsrfPolicy {
            allow_private: false,
        },
    )
    .map_err(|e| format!("petdex URL for host '{}' refused: {e}", host_of(hop)))?;
    if checked.scheme() != "https" {
        return Err(format!(
            "petdex URL for host '{}' must be https",
            checked.host_str().unwrap_or("?")
        ));
    }
    if matches!(policy, HostPolicy::PetdexOnly) {
        let host = checked.host_str().unwrap_or_default().to_ascii_lowercase();
        if host != "petdex.dev" && !host.ends_with(".petdex.dev") {
            return Err(format!(
                "petdex redirect to non-petdex host '{host}' refused"
            ));
        }
    }
    Ok(())
}

/// Fetch one document through `fetcher` with the manual redirect
/// loop: every hop re-runs the guard, bodies are byte-capped, and
/// the whole chain shares one budget.
fn fetch_with_redirects(
    fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
    start: &str,
    policy: HostPolicy,
    timeout: Duration,
    started: Instant,
) -> Result<Vec<u8>, String> {
    let mut current = start.trim().to_owned();
    for _hop in 0..=MAX_PETDEX_REDIRECTS {
        check_fetch_hop(&current, policy)?;
        if started.elapsed() >= timeout {
            return Err(format!(
                "petdex fetch timed out after {} seconds",
                timeout.as_secs()
            ));
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        match fetcher(&current, remaining)? {
            FetchResult::Body(bytes) => {
                if bytes.len() as u64 > FETCH_BYTE_CAP {
                    return Err("petdex response exceeds the 16 MiB size limit.".to_owned());
                }
                return Ok(bytes);
            }
            FetchResult::Redirect(location) => {
                if location.trim().is_empty() {
                    return Err("petdex redirect with no Location target".to_owned());
                }
                let next = reqwest::Url::parse(&current)
                    .map_err(|_| format!("petdex URL does not parse: {current}"))?
                    .join(location.trim())
                    .map_err(|e| format!("petdex redirect target does not parse: {e}"))?;
                current = next.to_string();
            }
        }
    }
    Err(format!(
        "petdex fetch refused: too many redirects (more than {MAX_PETDEX_REDIRECTS})"
    ))
}

/// Single-shot live fetch: one request, no auto-redirect, streamed
/// under the byte cap. Runs on a fresh thread because the sync CLI
/// verbs execute inside the async main runtime, where a nested
/// `block_on` would panic.
pub(crate) fn live_pet_fetch(url: &str, timeout: Duration) -> Result<FetchResult, String> {
    let owned = url.to_owned();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("petdex fetch failed: cannot start fetch runtime: {e}"))?;
        runtime.block_on(live_pet_fetch_async(&owned, timeout))
    })
    .join()
    .map_err(|_| "petdex fetch thread panicked".to_owned())?
}

async fn live_pet_fetch_async(url: &str, timeout: Duration) -> Result<FetchResult, String> {
    // `no_proxy`: a proxy would resolve the host itself and bypass
    // the per-hop guard, so petdex fetches go direct.
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .https_only(true)
        .no_proxy()
        .user_agent(PETDEX_USER_AGENT)
        .build()
        .map_err(|e| format!("petdex fetch failed: {e}"))?;
    // Every URL reaching this transport passed the hop guard, so it
    // carries no userinfo and is safe to name in errors.
    let mut response = client
        .get(url)
        .timeout(timeout)
        .send()
        .await
        .map_err(|e| format!("petdex fetch failed for {url}: {e}"))?;
    let status = response.status();
    if status.is_success() {
        let mut total = 0u64;
        let mut body = Vec::new();
        loop {
            let chunk = response
                .chunk()
                .await
                .map_err(|e| format!("petdex fetch failed for {url}: {e}"))?;
            match chunk {
                None => break,
                Some(bytes) => {
                    total += bytes.len() as u64;
                    if total > FETCH_BYTE_CAP {
                        return Err("petdex response exceeds the 16 MiB size limit.".to_owned());
                    }
                    body.extend_from_slice(&bytes);
                }
            }
        }
        return Ok(FetchResult::Body(body));
    }
    if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
        if let Some(target) = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|target| !target.is_empty())
        {
            return Ok(FetchResult::Redirect(target.to_owned()));
        }
        return Err(format!(
            "petdex fetch failed for {url}: HTTP {status} with no Location"
        ));
    }
    Err(format!("petdex fetch failed for {url}: HTTP {status}"))
}

/// The manifest with its TTL cache. The cache is an explicit value
/// (not a global) so tests inject fetchers without cross-talk and a
/// future long-lived caller can hold one across commands.
#[derive(Debug, Default)]
pub(crate) struct GalleryCache {
    stored: Option<(Instant, Vec<PetGalleryEntry>)>,
}

impl GalleryCache {
    pub(crate) fn new() -> Self {
        Self { stored: None }
    }

    pub(crate) fn entries(
        &mut self,
        fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
    ) -> Result<Vec<PetGalleryEntry>, String> {
        self.entries_with(fetcher, Instant::now())
    }

    /// `entries` against an injected clock, so TTL behaviour is
    /// deterministic under test.
    pub(crate) fn entries_with(
        &mut self,
        fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
        now: Instant,
    ) -> Result<Vec<PetGalleryEntry>, String> {
        if let Some((at, entries)) = &self.stored {
            let age = now.checked_duration_since(*at).unwrap_or(GALLERY_CACHE_TTL);
            if age < GALLERY_CACHE_TTL {
                return Ok(entries.clone());
            }
        }
        let bytes = fetch_with_redirects(
            fetcher,
            PETDEX_MANIFEST_URL,
            HostPolicy::AnyHttps,
            MANIFEST_TIMEOUT,
            now,
        )?;
        let text = String::from_utf8(bytes)
            .map_err(|e| format!("petdex manifest is not valid UTF-8: {e}"))?;
        let entries = parse_gallery(&text)?;
        self.stored = Some((now, entries.clone()));
        Ok(entries)
    }
}

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

enum SpriteKind {
    Png,
    Webp,
}

/// Sniff the spritesheet container by magic bytes. Anything else
/// (JPEG, GIF, HTML error pages) refuses: pets publish only PNG or
/// WebP.
fn sniff_sprite(bytes: &[u8]) -> Option<SpriteKind> {
    if bytes.starts_with(&PNG_MAGIC) {
        return Some(SpriteKind::Png);
    }
    if bytes.len() >= 12 && bytes[0..4] == *b"RIFF" && bytes[8..12] == *b"WEBP" {
        return Some(SpriteKind::Webp);
    }
    None
}

/// PNG dimensions from the IHDR alone, before the full decode, so an
/// absurd header refuses without materializing pixels.
fn png_ihdr_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 24 {
        return Err("truncated PNG header".to_owned());
    }
    let len = u32::from_be_bytes(bytes[8..12].try_into().expect("sliced above"));
    if len != 13 || bytes[12..16] != *b"IHDR" {
        return Err("PNG first chunk is not IHDR".to_owned());
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().expect("sliced above"));
    let height = u32::from_be_bytes(bytes[20..24].try_into().expect("sliced above"));
    Ok((width, height))
}

/// Refuse zero or absurd spritesheet dimensions.
fn check_sprite_bounds(slug: &str, width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!("spritesheet for '{slug}' has zero dimensions"));
    }
    if width > MAX_SPRITE_SIDE || height > MAX_SPRITE_SIDE {
        return Err(format!(
            "spritesheet for '{slug}' is {width}x{height}: sides above {MAX_SPRITE_SIDE}px are refused"
        ));
    }
    if u64::from(width) * u64::from(height) > MAX_SPRITE_PIXELS {
        return Err(format!(
            "spritesheet for '{slug}' is {width}x{height}: above the 16M-pixel limit"
        ));
    }
    Ok(())
}

/// WebP dimensions from the container header alone (the render task
/// owns pixel decode): walk chunks for the first VP8/VP8L/VP8X image
/// chunk and read its canvas size. Every read is bounds-checked;
/// truncated input is an error, never a panic.
fn webp_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    let mut cursor = 12usize;
    while cursor + 8 <= bytes.len() {
        let fourcc = &bytes[cursor..cursor + 4];
        let size =
            u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().expect("sliced")) as usize;
        let data_at = cursor + 8;
        let data_end = data_at.saturating_add(size);
        if data_end > bytes.len() {
            return Err("truncated WebP chunk".to_owned());
        }
        let data = &bytes[data_at..data_end];
        match fourcc {
            b"VP8X" => {
                if data.len() < 10 {
                    return Err("truncated VP8X header".to_owned());
                }
                let width = u32::from_le_bytes([data[4], data[5], data[6], 0]).saturating_add(1);
                let height = u32::from_le_bytes([data[7], data[8], data[9], 0]).saturating_add(1);
                return Ok((width, height));
            }
            b"VP8 " => {
                if data.len() < 10 {
                    return Err("truncated VP8 frame".to_owned());
                }
                if data[3..6] != [0x9D, 0x01, 0x2A] {
                    return Err("VP8 frame start code missing".to_owned());
                }
                let width = u32::from(u16::from_le_bytes([data[6], data[7]])) & 0x3FFF;
                let height = u32::from(u16::from_le_bytes([data[8], data[9]])) & 0x3FFF;
                return Ok((width, height));
            }
            b"VP8L" => {
                if data.len() < 5 {
                    return Err("truncated VP8L header".to_owned());
                }
                if data[0] != 0x2F {
                    return Err("VP8L signature missing".to_owned());
                }
                let packed = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
                return Ok(((packed & 0x3FFF) + 1, ((packed >> 14) & 0x3FFF) + 1));
            }
            _ => {}
        }
        cursor = data_end + (size % 2);
    }
    Err("WebP has no VP8/VP8L/VP8X image chunk".to_owned())
}

/// Validate a downloaded spritesheet and return its file extension:
/// PNG goes through the native decoder after an IHDR pre-check,
/// WebP through the bounded header parse. Both check dimensions.
fn validate_spritesheet(slug: &str, bytes: &[u8]) -> Result<&'static str, String> {
    match sniff_sprite(bytes) {
        Some(SpriteKind::Png) => {
            let (width, height) = png_ihdr_dimensions(bytes).map_err(|detail| {
                format!("spritesheet for '{slug}' is not a valid PNG: {detail}")
            })?;
            check_sprite_bounds(slug, width, height)?;
            let (decoded_w, decoded_h) = hermes_browser::image_meta::image_dimensions(bytes)
                .map_err(|e| format!("spritesheet for '{slug}' is not a valid PNG: {e}"))?;
            check_sprite_bounds(slug, decoded_w, decoded_h)?;
            Ok("png")
        }
        Some(SpriteKind::Webp) => {
            let (width, height) = webp_dimensions(bytes).map_err(|detail| {
                format!("spritesheet for '{slug}' is not a valid WebP: {detail}")
            })?;
            check_sprite_bounds(slug, width, height)?;
            Ok("webp")
        }
        None => Err(format!(
            "spritesheet for '{slug}' is not a PNG or WebP image"
        )),
    }
}

/// Fetch the upstream pet.json when the entry names a petdex-hosted
/// one. Anything short of a usable mapping (unhosted URL, fetch or
/// parse failure, non-dict) yields `None` and the install
/// synthesizes metadata instead (upstream `install_pet`).
fn fetch_upstream_meta(
    fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
    pet_json_url: Option<&str>,
) -> Option<serde_json::Map<String, Value>> {
    let url = pet_json_url?.trim();
    if url.is_empty() || !is_petdex_host(url) {
        return None;
    }
    let bytes = fetch_with_redirects(
        fetcher,
        url,
        HostPolicy::PetdexOnly,
        ASSET_TIMEOUT,
        Instant::now(),
    )
    .ok()?;
    let text = String::from_utf8(bytes).ok()?;
    serde_json::from_str::<Value>(&text)
        .ok()?
        .as_object()
        .cloned()
}

/// Whether the profile has an active pet: `display.pet.enabled`
/// truthy with a non-blank slug (upstream `_has_active_pet`).
/// Missing or unreadable config counts as no active pet.
fn pet_is_active(home: &Path) -> bool {
    let Ok(cfg) = crate::tui::read_profile_config(home) else {
        return false;
    };
    let pet = &cfg["display"]["pet"];
    let enabled = match &pet["enabled"] {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "true" | "1" | "yes" | "y" | "on"
            )
        }
        _ => false,
    };
    let slugged = match &pet["slug"] {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.trim().is_empty(),
        _ => true,
    };
    enabled && slugged
}

/// Success lines for an install: the installed line, then the F18
/// select line when asked or when no pet is active, else the
/// make-it-active hint.
fn installed_lines(home: &Path, pet: &InstalledPet, select: bool) -> Result<Vec<String>, String> {
    let mut lines = vec![format!(
        "\u{2713} installed {} \u{2192} {}",
        pet.display_name,
        pet.directory.display()
    )];
    if select || !pet_is_active(home) {
        lines.push(select_pet_line(home, &pet.slug)?);
    } else {
        lines.push(format!(
            "  Make it active with: hermes pets select {}",
            pet.slug
        ));
    }
    Ok(lines)
}

/// Remove a staging path the install owns (its fixed dot-name under
/// the pets dir), whether dir or stray file.
fn remove_owned(path: &Path, what: &str) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let is_dir = std::fs::symlink_metadata(path)
        .map(|meta| meta.is_dir())
        .unwrap_or(false);
    if is_dir {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
    .map_err(|e| format!("cannot clear {what} {}: {e}", path.display()))
}

/// Install one gallery pet: match the manifest slug (case-insensitive),
/// download and validate the spritesheet, merge pet.json, and swap a
/// private stage over the live directory. Idempotent unless `force`;
/// a failed force replacement keeps the old install byte-identical.
pub(crate) fn install_gallery_pet(
    home: &Path,
    gallery: &mut GalleryCache,
    slug: &str,
    force: bool,
    select: bool,
    fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
) -> Result<Vec<String>, String> {
    let slug = valid_bare_name(slug).ok_or_else(|| "invalid pet slug".to_owned())?;
    if !force
        && let Some(existing) =
            load_pet(home, &slug).filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
    {
        return installed_lines(home, &existing, select);
    }
    let entries = gallery.entries(fetcher)?;
    let entry = entries
        .iter()
        .find(|entry| entry.slug.eq_ignore_ascii_case(&slug))
        .ok_or_else(|| format!("pet '{slug}' is not in the petdex manifest"))?;
    let sprite_url = entry.spritesheet_url.trim();
    if !is_petdex_host(sprite_url) {
        return Err(format!("refusing non-petdex spritesheet host for '{slug}'"));
    }
    let sprite_bytes = fetch_with_redirects(
        fetcher,
        sprite_url,
        HostPolicy::PetdexOnly,
        ASSET_TIMEOUT,
        Instant::now(),
    )?;
    let ext = validate_spritesheet(&slug, &sprite_bytes)?;
    let sheet_name = format!("spritesheet.{ext}");

    let mut obj = fetch_upstream_meta(fetcher, entry.pet_json_url.as_deref())
        .filter(|meta| !meta.is_empty())
        .unwrap_or_default();
    if obj.is_empty() {
        obj.insert("id".to_owned(), Value::String(slug.clone()));
        obj.insert(
            "displayName".to_owned(),
            Value::String(entry.display_name.clone()),
        );
        obj.insert("description".to_owned(), Value::String(String::new()));
    }
    obj.insert(
        "spritesheetPath".to_owned(),
        Value::String(sheet_name.clone()),
    );
    obj.entry("id".to_owned())
        .or_insert_with(|| Value::String(slug.clone()));
    obj.entry("displayName".to_owned())
        .or_insert_with(|| Value::String(entry.display_name.clone()));
    obj.entry("description".to_owned())
        .or_insert_with(|| Value::String(String::new()));

    let pets_root = pets_dir(home);
    std::fs::create_dir_all(&pets_root)
        .map_err(|e| format!("cannot create {}: {e}", pets_root.display()))?;
    let stage = pets_root.join(format!(".stage-{slug}"));
    let live = pets_root.join(&slug);
    let backup = pets_root.join(format!(".{slug}.bak"));
    for path in [&stage, &live, &backup] {
        if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!(
                "refusing to install over a symlink: {}",
                path.display()
            ));
        }
    }
    if live.exists() && !live.is_dir() {
        return Err(format!(
            "cannot install '{slug}': a file blocks the pet directory"
        ));
    }
    remove_owned(&stage, "staging dir")?;
    std::fs::create_dir(&stage).map_err(|e| format!("cannot stage '{slug}': {e}"))?;
    let staged = |name: &str, bytes: &[u8]| {
        std::fs::write(stage.join(name), bytes).map_err(|e| format!("cannot stage '{slug}': {e}"))
    };
    let sheet_written = staged(&sheet_name, &sprite_bytes);
    let json_written = serde_json::to_string_pretty(&Value::Object(obj))
        .map_err(|e| format!("cannot encode pet.json for '{slug}': {e}"))
        .and_then(|text| staged("pet.json", text.as_bytes()));
    if let Err(e) = sheet_written.and(json_written) {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(e);
    }

    let had_live = live.is_dir();
    if had_live {
        remove_owned(&backup, "backup dir")?;
        if let Err(e) = std::fs::rename(&live, &backup) {
            let _ = std::fs::remove_dir_all(&stage);
            return Err(format!("cannot publish '{slug}': {e}"));
        }
    }
    if let Err(e) = std::fs::rename(&stage, &live) {
        if had_live {
            let _ = std::fs::rename(&backup, &live);
        } else {
            let _ = std::fs::remove_dir_all(&stage);
        }
        return Err(format!("cannot publish '{slug}': {e}"));
    }
    if had_live {
        let _ = std::fs::remove_dir_all(&backup);
    }
    let pet = load_pet(home, &slug)
        .filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
        .ok_or_else(|| format!("install of '{slug}' did not produce a spritesheet"))?;
    installed_lines(home, &pet, select)
}

/// Gallery list lines: case-insensitive query over slug and display
/// name, `limit` 0/negative as unlimited, installed rows marked.
/// Mirrors upstream `_cmd_list`, including its header/footer shape.
pub(crate) fn gallery_list_lines(
    home: &Path,
    gallery: &mut GalleryCache,
    query: Option<&str>,
    limit: i64,
    fetcher: &dyn Fn(&str, Duration) -> Result<FetchResult, String>,
) -> Result<Vec<String>, String> {
    let entries = gallery.entries(fetcher)?;
    let query = query.unwrap_or_default().trim().to_lowercase();
    let matched: Vec<&PetGalleryEntry> = entries
        .iter()
        .filter(|entry| {
            query.is_empty()
                || entry.slug.to_lowercase().contains(&query)
                || entry.display_name.to_lowercase().contains(&query)
        })
        .collect();
    let rows: &[&PetGalleryEntry] = if limit > 0 && matched.len() > limit as usize {
        &matched[..limit as usize]
    } else {
        &matched
    };
    let installed_list = installed_pets(home);
    let installed: std::collections::HashSet<&str> =
        installed_list.iter().map(|pet| pet.slug.as_str()).collect();
    let scope = if query.is_empty() {
        String::new()
    } else {
        format!(" matching '{query}'")
    };
    let mut lines = vec![format!(
        "petdex gallery \u{2014} {} pet(s){scope}:",
        matched.len()
    )];
    for entry in rows {
        let mark = if installed.contains(entry.slug.as_str()) {
            "\u{2713}"
        } else {
            " "
        };
        lines.push(format!(
            "  {mark} {:<28} {}  ({})",
            entry.slug, entry.display_name, entry.kind
        ));
    }
    if rows.len() < matched.len() {
        lines.push(format!(
            "  \u{2026} {} more (use --limit 0 or --query to filter)",
            matched.len() - rows.len()
        ));
    }
    lines.push(String::new());
    lines.push("Install one with: hermes pets install <slug>".to_owned());
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::ExitCode;

    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    use crate::cli_tails_c::{
        PetsArgs, PetsCommand, run_pets_at_home, run_pets_at_home_with_fetcher,
    };
    use crate::pets::{
        FetchResult, GalleryCache, HostPolicy, PETDEX_MANIFEST_URL, fetch_with_redirects,
        gallery_list_lines, install_gallery_pet, installed_pets, installed_pets_lines,
        is_petdex_host, off_pet_line, parse_gallery, parse_pick, png_ihdr_dimensions,
        select_pet_line, set_pet_scale, set_pet_scale_line, validate_spritesheet, webp_dimensions,
    };

    fn write_pet_fixture(home: &Path) {
        let dir = home.join("pets").join("boba");
        std::fs::create_dir_all(&dir).expect("pet dir");
        std::fs::write(
            dir.join("pet.json"),
            r#"{"id":"boba","displayName":"Boba","description":"A calm pet","spritesheetPath":"spritesheet.png"}"#,
        )
        .expect("pet.json");
        std::fs::write(dir.join("spritesheet.png"), b"\x89PNG\r\n\x1a\nfixture")
            .expect("spritesheet");
    }

    fn pet_config(home: &Path) -> serde_json::Value {
        let doc = crate::tui::read_profile_config(home).expect("read config");
        doc["display"]["pet"].clone()
    }

    #[test]
    fn pets_display_name_strips_control_characters() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_pet_fixture(home);
        std::fs::write(
            home.join("pets").join("boba").join("pet.json"),
            serde_json::json!({
                "id": "boba",
                "displayName": "Evil\u{1b}[31mPet\nForged line",
                "spritesheetPath": "spritesheet.png"
            })
            .to_string(),
        )
        .expect("rewrite pet.json with control chars");
        let pets = installed_pets(home);
        assert_eq!(pets.len(), 1);
        assert_eq!(pets[0].display_name, "Evil [31mPet Forged line");
        assert!(
            pets[0].display_name.chars().all(|c| !c.is_control()),
            "no control characters survive: {:?}",
            pets[0].display_name
        );
    }

    #[test]
    fn pets_select_off_scale_profile_only() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "display:\n  pet:\n    slug: \"\"\n    enabled: false\n    scale: 0.33\n",
        )
        .expect("seed config");

        // No pets installed yet: upstream empty-list line, nothing enabled.
        assert_eq!(
            installed_pets_lines(home),
            vec!["No pets installed. Try: hermes pets install boba".to_owned()]
        );
        assert_eq!(pet_config(home)["enabled"], serde_json::json!(false));

        write_pet_fixture(home);
        let pets = installed_pets(home);
        assert_eq!(pets.len(), 1, "one installed fixture");
        assert_eq!(pets[0].slug, "boba");
        assert_eq!(pets[0].display_name, "Boba");
        assert_eq!(pets[0].directory, home.join("pets").join("boba"));
        let lines = installed_pets_lines(home);
        assert_eq!(lines[0], "Installed pets (1):");
        assert!(lines[1].contains("boba"), "{lines:?}");
        assert!(lines[1].contains("Boba"), "{lines:?}");

        // Invalid / uninstalled slugs refuse and change nothing.
        for bad in ["missing", "../boba", "bad/slug", "..", ""] {
            let err =
                select_pet_line(home, bad).expect_err("invalid or uninstalled slug must refuse");
            assert!(err.contains("is not installed"), "{bad:?}: {err}");
            let cfg = pet_config(home);
            assert_eq!(cfg["slug"], serde_json::json!(""), "bad={bad:?} cfg={cfg}");
            assert_eq!(cfg["enabled"], serde_json::json!(false), "bad={bad:?}");
        }

        // Valid select persists slug + enabled together; scale untouched.
        let line = select_pet_line(home, "boba").expect("select boba");
        assert_eq!(
            line,
            "✓ active pet set to Boba (display.pet.slug=boba, enabled)"
        );
        let cfg = pet_config(home);
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(cfg["enabled"], serde_json::json!(true), "{cfg}");
        assert_eq!(cfg["scale"].as_f64(), Some(0.33), "{cfg}");

        // Exact scale bounds (inclusive clamp 0.1..=3.0).
        let cases = [
            ("0.01", 0.1, "0.1"),
            ("99", 3.0, "3"),
            ("0.1", 0.1, "0.1"),
            ("3.0", 3.0, "3"),
            ("0.5", 0.5, "0.5"),
            ("1.23456789", 1.23456789, "1.23457"),
            ("0.3333333333", 0.3333333333, "0.333333"),
        ];
        for (input, want, shown) in cases {
            let got = set_pet_scale(home, input).expect("scale parses");
            assert_eq!(got, want, "input={input}");
            assert_eq!(
                pet_config(home)["scale"].as_f64(),
                Some(want),
                "input={input}"
            );
            let line = set_pet_scale_line(home, input).expect("scale line");
            assert_eq!(
                line,
                format!("✓ pet scale set to {shown} (display.pet.scale)"),
                "input={input}"
            );
        }
        set_pet_scale(home, "0.5").expect("reset scale to 0.5");
        // Non-numeric and non-finite values refuse without writing.
        for bad in ["abc", "inf", "-inf", "NaN", ""] {
            let err = set_pet_scale(home, bad).expect_err("bad scale must refuse");
            assert!(err.contains("not a number"), "{bad:?}: {err}");
            assert_eq!(
                pet_config(home)["scale"].as_f64(),
                Some(0.5),
                "bad={bad:?} must not rewrite scale"
            );
        }

        // Numbered-picker parsing (upstream `_interactive_pick` rules).
        assert_eq!(parse_pick("", 1).expect("default pick"), 0);
        assert_eq!(parse_pick("1", 1).expect("first pick"), 0);
        assert!(
            parse_pick("x", 1)
                .expect_err("non-numeric")
                .contains("cancelled")
        );
        assert!(
            parse_pick("2", 1)
                .expect_err("out of range")
                .contains("invalid selection")
        );
        assert!(
            parse_pick("0", 1)
                .expect_err("zero")
                .contains("invalid selection")
        );

        // Off clears enabled only; slug and scale are retained.
        let line = off_pet_line(home).expect("off");
        assert_eq!(line, "✓ pet disabled (display.pet.enabled=false)");
        let cfg = pet_config(home);
        assert_eq!(cfg["enabled"], serde_json::json!(false), "{cfg}");
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(cfg["scale"].as_f64(), Some(0.5), "{cfg}");

        // CLI wiring over the same home: real verbs succeed, bad ones
        // fail, and gallery/render verbs still refuse by name.
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::List {
                        query: None,
                        installed: true,
                        limit: None,
                    })
                }
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Select {
                        slug: Some("boba".into())
                    })
                }
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(pet_config(home)["enabled"], serde_json::json!(true));
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Select {
                        slug: Some("missing".into())
                    })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Scale {
                        factor: "bogus".into()
                    })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Off)
                }
            ),
            ExitCode::SUCCESS
        );
        let cfg = pet_config(home);
        assert_eq!(cfg["enabled"], serde_json::json!(false), "{cfg}");
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Show {
                        slug: None,
                        state: None,
                        cycle: false,
                        once: false,
                        mode: None,
                        scale: None,
                    })
                }
            ),
            ExitCode::FAILURE,
            "rendering stays refused in F18"
        );
    }

    const TWO_ROW_MANIFEST: &str = r#"{"generatedAt":"2026-01-01","total":2,"pets":[
{"slug":"boba","displayName":"Boba","kind":"pet","spritesheetUrl":"https://cdn.petdex.dev/boba.png","petJsonUrl":"https://petdex.dev/pets/boba.json"},
{"slug":"mochi","displayName":"Mochi","kind":"critter","spritesheetUrl":"https://petdex.dev/s/mochi.webp"},
{"slug":"../evil","displayName":"Evil","kind":"pet","spritesheetUrl":"https://petdex.dev/s/evil.png"},
{"slug":"blank","displayName":"Blank","kind":"pet","spritesheetUrl":"   "},
"not-an-object"
]}"#;

    const BOBA_PET_JSON: &[u8] =
        br#"{"id":"boba-upstream","displayName":"Boba Upstream","extra":true}"#;

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in data {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn png_chunk(tag: &[u8; 4], data: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(tag);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32_ieee(&crc_input).to_be_bytes());
    }

    /// A decodable 8-bit RGBA PNG: zlib header, stored blocks, Adler.
    fn minimal_png(width: u32, height: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png_chunk(b"IHDR", &ihdr, &mut out);
        let stride = width as usize * 4 + 1;
        let mut raw = Vec::with_capacity(stride * height as usize);
        for _ in 0..height {
            raw.push(0);
            raw.extend(std::iter::repeat_n(0x7Fu8, width as usize * 4));
        }
        let mut zlib = vec![0x78, 0x01];
        let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (index, block) in blocks.iter().enumerate() {
            zlib.push(u8::from(index + 1 == blocks.len()));
            zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
            zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
            zlib.extend_from_slice(block);
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        png_chunk(b"IDAT", &zlib, &mut out);
        png_chunk(b"IEND", &[], &mut out);
        out
    }

    /// A header-only VP8X WebP: enough for dimension validation,
    /// which never decodes pixels.
    fn minimal_webp_vp8x(width: u32, height: u32) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&22u32.to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(b"VP8X");
        out.extend_from_slice(&10u32.to_le_bytes());
        out.push(0x00);
        out.extend_from_slice(&[0, 0, 0]);
        for edge in [width - 1, height - 1] {
            out.extend_from_slice(&[edge as u8, (edge >> 8) as u8, (edge >> 16) as u8]);
        }
        out
    }

    /// Every file under `pets/` plus the profile config, by relative
    /// path. A complete byte picture of the installed state.
    fn snapshot_tree(home: &Path) -> BTreeMap<String, Vec<u8>> {
        let mut snap = BTreeMap::new();
        let config = home.join("config.yaml");
        if config.is_file() {
            snap.insert(
                "config.yaml".to_owned(),
                std::fs::read(&config).expect("read config"),
            );
        }
        let root = home.join("pets");
        let Ok(entries) = std::fs::read_dir(&root) else {
            return snap;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().into_string().expect("utf8 name");
            if path.is_dir() {
                for inner in std::fs::read_dir(&path).expect("read pet dir").flatten() {
                    let inner_name = inner.file_name().into_string().expect("utf8 name");
                    snap.insert(
                        format!("pets/{name}/{inner_name}"),
                        std::fs::read(inner.path()).expect("read pet file"),
                    );
                }
            } else {
                snap.insert(
                    format!("pets/{name}"),
                    std::fs::read(&path).expect("read file"),
                );
            }
        }
        snap
    }

    fn assert_no_staging_leftovers(home: &Path) {
        let root = home.join("pets");
        let Ok(entries) = std::fs::read_dir(&root) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().into_string().expect("utf8 name");
            assert!(!name.starts_with('.'), "staging leftover in pets/: {name}");
        }
    }

    fn install_boba_fixture(home: &Path) {
        let png = minimal_png(8, 4);
        let fake = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => Ok(FetchResult::Body(png.clone())),
                "https://petdex.dev/pets/boba.json" => {
                    Ok(FetchResult::Body(BOBA_PET_JSON.to_vec()))
                }
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        install_gallery_pet(home, &mut GalleryCache::new(), "boba", false, false, &fake)
            .expect("install boba fixture");
    }

    #[test]
    fn pet_gallery_list_and_install_confined() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let boba_png = minimal_png(8, 4);
        let mochi_webp = minimal_webp_vp8x(16, 16);
        let fake = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => Ok(FetchResult::Body(boba_png.clone())),
                "https://petdex.dev/s/mochi.webp" => Ok(FetchResult::Body(mochi_webp.clone())),
                "https://petdex.dev/pets/boba.json" => {
                    Ok(FetchResult::Body(BOBA_PET_JSON.to_vec()))
                }
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        let mut gallery = GalleryCache::new();

        let lines = gallery_list_lines(home, &mut gallery, None, 0, &fake).expect("list");
        let text = lines.join("\n");
        assert!(text.contains("petdex gallery \u{2014} 2 pet(s):"), "{text}");
        assert!(text.contains("boba"), "{text}");
        assert!(text.contains("mochi"), "{text}");
        assert!(!text.contains("evil"), "{text}");
        assert!(!text.contains("blank"), "{text}");
        assert!(!text.contains("\u{2713}"), "{text}");
        assert!(
            text.contains("Install one with: hermes pets install <slug>"),
            "{text}"
        );

        let lines = gallery_list_lines(home, &mut gallery, Some("MOCH"), 0, &fake).expect("query");
        let text = lines.join("\n");
        assert!(text.contains("1 pet(s) matching 'moch'"), "{text}");
        assert!(!text.contains("boba"), "{text}");

        let lines = gallery_list_lines(home, &mut gallery, None, 1, &fake).expect("limit");
        let text = lines.join("\n");
        assert!(text.contains("boba"), "{text}");
        assert!(!text.contains("mochi"), "{text}");
        assert!(
            text.contains("\u{2026} 1 more (use --limit 0 or --query to filter)"),
            "{text}"
        );

        let out =
            install_gallery_pet(home, &mut gallery, "boba", false, false, &fake).expect("install");
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(
            out[0].starts_with("\u{2713} installed Boba Upstream \u{2192} "),
            "{out:?}"
        );
        assert!(out[0].contains("boba"), "{out:?}");
        assert_eq!(
            out[1],
            "\u{2713} active pet set to Boba Upstream (display.pet.slug=boba, enabled)"
        );
        let boba_dir = home.join("pets").join("boba");
        let mut names: Vec<String> = std::fs::read_dir(&boba_dir)
            .expect("read boba dir")
            .flatten()
            .map(|e| e.file_name().into_string().expect("utf8"))
            .collect();
        names.sort();
        assert_eq!(names, ["pet.json", "spritesheet.png"]);
        assert_eq!(
            std::fs::read(boba_dir.join("spritesheet.png")).expect("read sheet"),
            boba_png
        );
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(boba_dir.join("pet.json")).expect("read json"),
        )
        .expect("parse json");
        assert_eq!(meta["id"], serde_json::json!("boba-upstream"));
        assert_eq!(meta["displayName"], serde_json::json!("Boba Upstream"));
        assert_eq!(meta["description"], serde_json::json!(""));
        assert_eq!(
            meta["spritesheetPath"],
            serde_json::json!("spritesheet.png")
        );
        assert_eq!(pet_config(home)["slug"], serde_json::json!("boba"));
        assert_eq!(pet_config(home)["enabled"], serde_json::json!(true));

        let lines = gallery_list_lines(home, &mut gallery, None, 0, &fake).expect("relist");
        let text = lines.join("\n");
        assert!(text.contains("\u{2713} boba"), "{text}");
        assert!(!text.contains("\u{2713} mochi"), "{text}");

        let out = install_gallery_pet(home, &mut gallery, "mochi", false, true, &fake)
            .expect("install mochi");
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(
            out[0].starts_with("\u{2713} installed Mochi \u{2192} "),
            "{out:?}"
        );
        let mochi_meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(home.join("pets").join("mochi").join("pet.json"))
                .expect("read mochi json"),
        )
        .expect("parse mochi json");
        assert_eq!(mochi_meta["id"], serde_json::json!("mochi"));
        assert_eq!(mochi_meta["displayName"], serde_json::json!("Mochi"));
        assert_eq!(mochi_meta["description"], serde_json::json!(""));
        assert_eq!(
            mochi_meta["spritesheetPath"],
            serde_json::json!("spritesheet.webp")
        );
        assert_eq!(
            std::fs::read(home.join("pets").join("mochi").join("spritesheet.webp"))
                .expect("read mochi sheet"),
            mochi_webp
        );
        assert_eq!(pet_config(home)["slug"], serde_json::json!("mochi"));

        // Idempotent reinstall without force changes nothing.
        let before = snapshot_tree(home);
        let out = install_gallery_pet(home, &mut gallery, "boba", false, false, &fake)
            .expect("reinstall");
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(out[0].contains("Boba Upstream"), "{out:?}");
        assert_eq!(out[1], "  Make it active with: hermes pets select boba");
        assert_eq!(snapshot_tree(home), before);
    }

    #[test]
    fn pet_gallery_rejects_redirect_and_preserves_old() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        install_boba_fixture(home);
        let before = snapshot_tree(home);
        assert!(before.keys().any(|key| key == "pets/boba/pet.json"));

        let foreign = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => Ok(FetchResult::Redirect(
                    "https://evil.example/sprite.png".to_owned(),
                )),
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        let error = install_gallery_pet(
            home,
            &mut GalleryCache::new(),
            "boba",
            true,
            false,
            &foreign,
        )
        .expect_err("foreign redirect refuses");
        assert!(error.contains("petdex"), "{error}");
        assert_eq!(snapshot_tree(home), before, "old install survives");
        assert_no_staging_leftovers(home);

        let malformed = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => {
                    Ok(FetchResult::Body(b"not an image at all".to_vec()))
                }
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        let error = install_gallery_pet(
            home,
            &mut GalleryCache::new(),
            "boba",
            true,
            false,
            &malformed,
        )
        .expect_err("malformed payload refuses");
        assert!(error.contains("not a PNG or WebP"), "{error}");
        assert_eq!(snapshot_tree(home), before, "old install survives");
        assert_no_staging_leftovers(home);
    }

    #[test]
    fn pet_gallery_parse_edges() {
        assert!(
            parse_gallery("not json")
                .unwrap_err()
                .contains("not valid JSON")
        );
        assert!(
            parse_gallery(r#"{"pets":[]}"#)
                .expect("empty array")
                .is_empty()
        );
        for bad in [r#"[]"#, r#"{"pets":{}}"#, r#"{"pets":null}"#, r#"{}"#] {
            assert!(
                parse_gallery(bad).unwrap_err().contains("no 'pets' array"),
                "{bad}"
            );
        }
        let entries = parse_gallery(
            r#"{"pets":[
{"slug":"ok","displayName":"O\u001b[31mK\nX","kind":"","spritesheetUrl":"https://petdex.dev/s.png","petJsonUrl":"  "},
{"slug":5,"spritesheetUrl":"https://petdex.dev/5.png"},
{"slug":"a/b","spritesheetUrl":"https://petdex.dev/x.png"},
{"slug":"..","spritesheetUrl":"https://petdex.dev/x.png"},
{"slug":".hidden","spritesheetUrl":"https://petdex.dev/x.png"},
{"slug":"","spritesheetUrl":"https://petdex.dev/x.png"},
{"slug":null,"spritesheetUrl":"https://petdex.dev/x.png"},
{"slug":"nosprite","spritesheetUrl":42},
{"slug":"blank","spritesheetUrl":"   "}
]}"#,
        )
        .expect("parse");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].slug, "ok");
        assert_eq!(entries[0].display_name, "O [31mK X");
        assert!(entries[0].display_name.chars().all(|c| !c.is_control()));
        assert_eq!(entries[0].kind, "pet");
        assert_eq!(entries[0].pet_json_url, None);
        assert_eq!(entries[1].slug, "5");
        assert_eq!(entries[1].display_name, "5");
    }

    #[test]
    fn pet_gallery_pin_rule() {
        for url in [
            "https://petdex.dev/api/manifest",
            "https://cdn.petdex.dev/boba.png",
            "https://a.b.petdex.dev/x",
            "https://PETDEX.DEV/x",
            "https://petdex.dev:8443/x",
        ] {
            assert!(is_petdex_host(url), "{url}");
        }
        // The pin is host-only; the loop enforces https separately.
        assert!(is_petdex_host("http://petdex.dev/x"));
        for url in [
            "https://evilpetdex.dev/x",
            "https://petdex.dev.evil.example/x",
            "https://petdex.dev./x",
            "https://evil.example/x",
            "https://127.0.0.1/x",
            "not a url",
            "",
        ] {
            assert!(!is_petdex_host(url), "{url}");
        }
    }

    #[test]
    fn pet_gallery_redirect_loop_policy() {
        let ok = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                "https://petdex.dev/start" => Ok(FetchResult::Redirect("/next".to_owned())),
                "https://petdex.dev/next" => Ok(FetchResult::Body(b"here".to_vec())),
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        assert_eq!(
            fetch_with_redirects(
                &ok,
                "https://petdex.dev/start",
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now()
            )
            .expect("relative redirect"),
            b"here"
        );
        // The manifest leg may leave petdex (its R2 redirect).
        let r2 = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Redirect(
                    "https://files.example/manifest.json".to_owned(),
                )),
                "https://files.example/manifest.json" => Ok(FetchResult::Body(b"{}".to_vec())),
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        assert!(
            fetch_with_redirects(
                &r2,
                PETDEX_MANIFEST_URL,
                HostPolicy::AnyHttps,
                Duration::from_secs(10),
                Instant::now()
            )
            .is_ok()
        );
        for (start, target, needle) in [
            (
                "https://petdex.dev/s.png",
                "https://evil.example/x.png",
                "non-petdex",
            ),
            (
                "https://petdex.dev/s.png",
                "http://petdex.dev/x.png",
                "must be https",
            ),
            (
                "https://petdex.dev/s.png",
                "https://user@petdex.dev/x.png",
                "refused",
            ),
            (
                "https://petdex.dev/s.png",
                "https://127.0.0.1/x.png",
                "refused",
            ),
            (
                "https://petdex.dev/s.png",
                "https://169.254.169.254/x.png",
                "refused",
            ),
            (
                "https://evil.example/s.png",
                "https://petdex.dev/x.png",
                "non-petdex",
            ),
        ] {
            let redir = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
                if url == start {
                    return Ok(FetchResult::Redirect(target.to_owned()));
                }
                Err(format!("must not contact {url}"))
            };
            let error = fetch_with_redirects(
                &redir,
                start,
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now(),
            )
            .expect_err(format!("{target} refuses").as_str());
            assert!(error.contains(needle), "{target}: {error}");
        }
        // Self-redirect exhausts the hop budget.
        let looping = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            Ok(FetchResult::Redirect(url.to_owned()))
        };
        assert!(
            fetch_with_redirects(
                &looping,
                "https://petdex.dev/s.png",
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now()
            )
            .unwrap_err()
            .contains("too many redirects")
        );
        // Empty Location refuses instead of spinning.
        let empty = |_: &str, _: Duration| -> Result<FetchResult, String> {
            Ok(FetchResult::Redirect("  ".to_owned()))
        };
        assert!(
            fetch_with_redirects(
                &empty,
                "https://petdex.dev/s.png",
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now()
            )
            .unwrap_err()
            .contains("no Location target")
        );
        // Bodies are capped even from an injected transport.
        let huge = |_: &str, _: Duration| -> Result<FetchResult, String> {
            Ok(FetchResult::Body(vec![0u8; 17 * 1024 * 1024]))
        };
        assert!(
            fetch_with_redirects(
                &huge,
                "https://petdex.dev/s.png",
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now()
            )
            .unwrap_err()
            .contains("16 MiB")
        );
        // An expired budget refuses before contact.
        let never = |_: &str, _: Duration| -> Result<FetchResult, String> {
            panic!("must not fetch on an expired budget")
        };
        assert!(
            fetch_with_redirects(
                &never,
                "https://petdex.dev/s.png",
                HostPolicy::PetdexOnly,
                Duration::from_secs(60),
                Instant::now() - Duration::from_secs(61)
            )
            .unwrap_err()
            .contains("timed out")
        );
    }

    #[test]
    fn pet_gallery_cache_ttl() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = AtomicUsize::new(0);
        let fake = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(url, PETDEX_MANIFEST_URL);
            Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec()))
        };
        let mut gallery = GalleryCache::new();
        let start = Instant::now();
        assert_eq!(gallery.entries_with(&fake, start).expect("fetch").len(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        gallery
            .entries_with(&fake, start + Duration::from_secs(299))
            .expect("warm");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        gallery
            .entries_with(&fake, start + Duration::from_secs(300))
            .expect("expired refetch");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    fn webp_wrap(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    #[test]
    fn pet_gallery_webp_variants() {
        assert_eq!(
            webp_dimensions(&minimal_webp_vp8x(16, 16)).expect("vp8x"),
            (16, 16)
        );
        // Lossy VP8 frame.
        let vp8 = webp_wrap(b"VP8 ", &[0, 0, 0, 0x9D, 0x01, 0x2A, 10, 0, 6, 0, 0, 0]);
        assert_eq!(webp_dimensions(&vp8).expect("vp8"), (10, 6));
        // Lossless VP8L: 9 | (5 << 14).
        let vp8l = webp_wrap(b"VP8L", &[0x2F, 0x09, 0x40, 0x01, 0x00, 0, 0]);
        assert_eq!(webp_dimensions(&vp8l).expect("vp8l"), (10, 6));
        // Ancillary chunks first are skipped to the image chunk.
        let mut exif_first = webp_wrap(b"EXIF", &[1, 2, 3, 4]);
        exif_first
            .extend_from_slice(&webp_wrap(b"VP8 ", &[0, 0, 0, 0x9D, 0x01, 0x2A, 3, 0, 2, 0])[12..]);
        assert_eq!(webp_dimensions(&exif_first).expect("skip exif"), (3, 2));
        for bad in [
            webp_wrap(b"VP8X", &[0, 0]),
            webp_wrap(b"VP8 ", &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            webp_wrap(b"VP8L", &[0x00, 0, 0, 0, 0]),
            webp_wrap(b"EXIF", &[1, 2, 3, 4]),
            b"RIFF\x00\x00\x00\x00WEBP".to_vec(),
            b"RIFF\x00\x00\x00\x00WEBPVP8X\xff\x00\x00\x00".to_vec(),
        ] {
            assert!(webp_dimensions(&bad).is_err(), "{bad:?}");
        }
        // Absurd canvas refuses at validation.
        let huge = minimal_webp_vp8x(5000, 10);
        assert!(
            validate_spritesheet("big", &huge)
                .unwrap_err()
                .contains("sides above 4096px")
        );
        let zero = minimal_webp_vp8x(1, 1);
        assert!(validate_spritesheet("tiny", &zero).is_ok());
    }

    #[test]
    fn pet_gallery_png_edges() {
        let png = minimal_png(8, 4);
        assert_eq!(png_ihdr_dimensions(&png).expect("ihdr"), (8, 4));
        assert_eq!(validate_spritesheet("boba", &png).expect("valid"), "png");
        // JPEG magic is a refusal, not a decode attempt.
        assert!(
            validate_spritesheet("x", &[0xFF, 0xD8, 0xFF, 0xE0, 0, 0])
                .unwrap_err()
                .contains("not a PNG or WebP")
        );
        assert!(
            validate_spritesheet("x", b"\x89PNG\r\n\x1a\nshort")
                .unwrap_err()
                .contains("not a valid PNG")
        );
        // Corrupt the IDAT so the native decode fails.
        let mut corrupt = png.clone();
        let pos = corrupt.len() - 20;
        corrupt[pos] ^= 0xFF;
        assert!(
            validate_spritesheet("x", &corrupt)
                .unwrap_err()
                .contains("not a valid PNG")
        );
        // A lying IHDR refuses on bounds before any decode: patch the
        // dimensions and repair the chunk CRC so only the pre-check
        // can catch it.
        let mut lying = png.clone();
        lying[16..20].copy_from_slice(&99_999u32.to_be_bytes());
        lying[20..24].copy_from_slice(&99_999u32.to_be_bytes());
        let mut crc_input = Vec::new();
        crc_input.extend_from_slice(b"IHDR");
        crc_input.extend_from_slice(&lying[16..24]);
        let crc = crc32_ieee(&crc_input).to_be_bytes();
        lying[24..28].copy_from_slice(&crc);
        assert!(
            validate_spritesheet("x", &lying)
                .unwrap_err()
                .contains("sides above 4096px")
        );
    }

    #[test]
    fn pet_gallery_install_edges() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let png = minimal_png(4, 4);
        let fake = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => Ok(FetchResult::Body(png.clone())),
                "https://petdex.dev/pets/boba.json" => Ok(FetchResult::Body(b"not json".to_vec())),
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        let mut gallery = GalleryCache::new();
        assert_eq!(
            install_gallery_pet(home, &mut gallery, "../x", false, false, &fake).unwrap_err(),
            "invalid pet slug"
        );
        assert!(
            install_gallery_pet(home, &mut gallery, "missing", false, false, &fake)
                .unwrap_err()
                .contains("not in the petdex manifest")
        );
        // Garbage upstream pet.json synthesizes instead of failing.
        install_gallery_pet(home, &mut gallery, "boba", false, false, &fake).expect("install");
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(home.join("pets").join("boba").join("pet.json"))
                .expect("json"),
        )
        .expect("parse");
        assert_eq!(meta["id"], serde_json::json!("boba"));
        assert_eq!(meta["displayName"], serde_json::json!("Boba"));
        // A file blocking the pet directory refuses a force install.
        let dir2 = tempfile::TempDir::new().unwrap();
        let home2 = dir2.path();
        std::fs::create_dir_all(home2.join("pets")).expect("pets dir");
        std::fs::write(home2.join("pets").join("boba"), b"blocker").expect("blocker");
        assert!(
            install_gallery_pet(home2, &mut GalleryCache::new(), "boba", true, false, &fake)
                .unwrap_err()
                .contains("blocks the pet directory")
        );
        // A non-petdex sprite host refuses with the slug named.
        let evil_manifest = TWO_ROW_MANIFEST.replace(
            "https://cdn.petdex.dev/boba.png",
            "https://evil.example/b.png",
        );
        let evil = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            if url == PETDEX_MANIFEST_URL {
                return Ok(FetchResult::Body(evil_manifest.as_bytes().to_vec()));
            }
            Err(format!("unexpected fetch: {url}"))
        };
        assert_eq!(
            install_gallery_pet(home2, &mut GalleryCache::new(), "boba", true, false, &evil)
                .unwrap_err(),
            "refusing non-petdex spritesheet host for 'boba'"
        );
    }

    #[test]
    fn pet_gallery_routes_through_run_pets() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let png = minimal_png(8, 4);
        let fake = |url: &str, _timeout: Duration| -> Result<FetchResult, String> {
            match url {
                PETDEX_MANIFEST_URL => Ok(FetchResult::Body(TWO_ROW_MANIFEST.as_bytes().to_vec())),
                "https://cdn.petdex.dev/boba.png" => Ok(FetchResult::Body(png.clone())),
                "https://petdex.dev/pets/boba.json" => {
                    Ok(FetchResult::Body(BOBA_PET_JSON.to_vec()))
                }
                _ => Err(format!("unexpected fetch: {url}")),
            }
        };
        assert_eq!(
            run_pets_at_home_with_fetcher(
                home,
                PetsArgs {
                    command: Some(PetsCommand::List {
                        query: None,
                        installed: false,
                        limit: None,
                    })
                },
                &fake
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_pets_at_home_with_fetcher(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Install {
                        slug: "boba".into(),
                        force: false,
                        select: false,
                    })
                },
                &fake
            ),
            ExitCode::SUCCESS
        );
        assert!(home.join("pets").join("boba").join("pet.json").is_file());
        assert_eq!(
            run_pets_at_home_with_fetcher(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Install {
                        slug: "missing".into(),
                        force: false,
                        select: false,
                    })
                },
                &fake
            ),
            ExitCode::FAILURE
        );
    }
}
