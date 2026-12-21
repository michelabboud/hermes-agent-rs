//! `hermes plugins pack show` — read-only plugin-pack preview.
//!
//! Rust port of Python `hermes_cli/plugin_packs.py` (`parse_pack`,
//! `_parse_pack_entry`, `validate_config_seed`, `load_pack`,
//! `render_pack_review`). Field shapes and error wording mirror the
//! Python; the plan tightens five behaviours: entries set exactly one
//! of `name`/`repo`, subdirs stay confined, refs print in full (never
//! shortened), seed display shows key names only (never values), and
//! any executable `hooks` key refuses. The HTTPS leg adds the SSRF
//! guard Python lacks: https-only, no userinfo, every resolved
//! address must be globally routable (checked before contact on every
//! hop, redirects included), DNS pinned to the checked address so a
//! rebinding answer cannot slip past, 1 MiB streaming cap, 15 s total
//! timeout. Catalog references resolve to an honest unavailable note;
//! the preview never claims provenance it cannot check.

use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant};

/// A pack is a small manifest, not a payload (mirrors Python).
const MAX_PACK_BYTES: u64 = 1024 * 1024;
/// Total fetch budget across every redirect hop (mirrors Python).
const PACK_FETCH_TIMEOUT: Duration = Duration::from_secs(15);
/// Redirect hops followed before the fetch refuses.
const MAX_PACK_REDIRECTS: u8 = 5;
/// Consent keys a pack may never pre-set (mirrors Python).
const RESERVED_SEED_KEYS: [&str; 2] = ["granted_capabilities", "capabilities_consent"];
/// Capability column while the plugin catalog port has not landed.
const CAPABILITIES_DEFERRED: &str = "(shown at install)";

/// One pinned plugin in a pack (mirrors `PackPluginEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackPluginEntry {
    /// Exact 40-char commit SHA, lowercased.
    pub ref_sha: String,
    /// Bare community-index name (catalog resolution unavailable).
    pub name: Option<String>,
    /// `owner/repo` shorthand or git URL (`source:` is an alias).
    pub repo: Option<String>,
    /// Confined path within the repo.
    pub subdir: Option<String>,
}

impl PackPluginEntry {
    /// Display name: the bare name, or the repo with its subdir.
    pub fn display(&self) -> String {
        let base = self.name.as_deref().or(self.repo.as_deref()).unwrap_or("?");
        match (&self.repo, &self.subdir) {
            (Some(_), Some(subdir)) => format!("{base}/{subdir}"),
            _ => base.to_owned(),
        }
    }

    /// Identifier for the install path; `None` for bare names, which
    /// resolve via the plugin catalog (unavailable in this build).
    pub fn install_identifier(&self) -> Option<String> {
        self.repo.as_ref().map(|repo| match &self.subdir {
            Some(subdir) => format!("{repo}/{subdir}"),
            None => repo.clone(),
        })
    }
}

/// A parsed, validated pack manifest (mirrors `PluginPack`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginPack {
    pub name: String,
    pub description: String,
    pub author: String,
    pub version: String,
    pub plugins: Vec<PackPluginEntry>,
    /// Plugin id → seed mapping; validated non-secret, non-reserved.
    /// Sorted by key (no `preserve_order`); Python keeps document order.
    pub config: std::collections::BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    /// Skill-hub ids. Parsed + displayed, NOT installed.
    pub skills: Vec<String>,
}

/// `Some("reserved" | "secret")` when a config key may never travel
/// in a pack. The secret markers mirror Python's `_SECRET_KEY_RE`
/// exactly (case-insensitive substring): `token`, `secret`,
/// `passwd`/`password`, `api[_-]?key`, `private[_-]?key`,
/// `credential`, `auth`. There is deliberately no bare `key`: Python
/// accepts `keyboard_layout` and refuses `author`, and so do we.
fn forbidden_key_reason(key: &str) -> Option<&'static str> {
    if RESERVED_SEED_KEYS.contains(&key) || key.starts_with("allow_") {
        return Some("reserved");
    }
    let lower = key.to_lowercase();
    let secret = lower.contains("token")
        || lower.contains("secret")
        || lower.contains("passwd")
        || lower.contains("password")
        || lower.contains("credential")
        || lower.contains("auth")
        || lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("api-key")
        || lower.contains("privatekey")
        || lower.contains("private_key")
        || lower.contains("private-key");
    if secret { Some("secret") } else { None }
}

/// `(dotted key, reason)` of the first forbidden key at any depth,
/// else `None`. Mappings inside lists share the enclosing path: lists
/// never extend it, exactly like Python's `_first_forbidden_key`.
fn first_forbidden_key(value: &serde_json::Value, prefix: &str) -> Option<(String, &'static str)> {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if let Some(reason) = forbidden_key_reason(key) {
                    return Some((format!("{prefix}{key}"), reason));
                }
                let nested = format!("{prefix}{key}.");
                if let Some(found) = first_forbidden_key(child, &nested) {
                    return Some(found);
                }
            }
            None
        }
        serde_json::Value::Array(items) => {
            for child in items {
                if let Some(found) = first_forbidden_key(child, prefix) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Error label for one `plugins:` item: the raw `'name'`/`'repo'`, or
/// `#N` when neither names it (mirrors Python's `_entry_label`).
fn entry_label(item: &serde_json::Value, index: usize) -> String {
    if let serde_json::Value::Object(map) = item {
        for key in ["name", "repo"] {
            if let Some(label) = map.get(key).and_then(serde_json::Value::as_str) {
                let trimmed = label.trim();
                if !trimmed.is_empty() {
                    return format!("'{trimmed}'");
                }
            }
        }
    }
    format!("#{}", index + 1)
}

/// Opaque metadata text (`description`/`author`/`version`): strings
/// pass through, null/blank is empty, other scalars stringify.
fn meta_text(meta: &serde_json::Map<String, serde_json::Value>, key: &str) -> String {
    match meta.get(key) {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

/// First non-blank string under either key (YAML null and blank count
/// as absent, mirroring Python's `or` fallback).
fn first_nonblank_str<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    first: &str,
    second: &str,
) -> Option<&'a str> {
    for key in [first, second] {
        if let Some(text) = map.get(key).and_then(serde_json::Value::as_str)
            && !text.trim().is_empty()
        {
            return Some(text);
        }
    }
    None
}

/// Whether a `subdir` stays inside its repo: no `..` segment and no
/// NUL byte. Leading/trailing slashes are stripped before the check,
/// exactly like Python's `subdir.strip("/")`.
fn subdir_confined(stripped: &str) -> bool {
    !stripped.contains('\0') && stripped.split('/').all(|segment| segment != "..")
}

/// Validate one plugin's config seed mapping. Rejects non-mapping
/// seeds, blank keys, reserved consent/`allow_*` keys and
/// secret-shaped keys at any depth; errors name the key path only and
/// never echo a value.
fn validate_config_seed(
    plugin_id: &str,
    seed: &serde_json::Value,
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let map = seed.as_object().ok_or_else(|| {
        format!("Pack config for plugin '{plugin_id}' must be a mapping of plugins.entries.{plugin_id} keys.")
    })?;
    for key in map.keys() {
        if key.trim().is_empty() {
            return Err(format!(
                "Pack config for plugin '{plugin_id}' has an invalid key: {key:?}."
            ));
        }
    }
    if let Some((key, reason)) = first_forbidden_key(seed, "") {
        if reason == "reserved" {
            return Err(format!(
                "Pack config for plugin '{plugin_id}' sets reserved key '{key}': packs cannot \
                 pre-grant capabilities or trust gates. Capability consent happens interactively \
                 at install time."
            ));
        }
        return Err(format!(
            "Pack config for plugin '{plugin_id}' sets secret-shaped key '{key}': secrets never \
             travel in packs. Declare the secret in the plugin's requires_env instead \u{2014} it \
             is prompted at install."
        ));
    }
    Ok(map.clone())
}

/// Validate one `plugins:` item: exactly one of `name`/`repo`, an
/// exact 40-hex `ref` (`version:` is an alias), an optional confined
/// `subdir`. `source:` is an alias for `repo` with an optional
/// `github:` prefix.
fn parse_pack_entry(item: &serde_json::Value, label: &str) -> Result<PackPluginEntry, String> {
    let map = item
        .as_object()
        .ok_or_else(|| format!("Pack plugin entry {label} must be a mapping."))?;
    if map.get("hooks").is_some_and(|hooks| !hooks.is_null()) {
        return Err(format!(
            "Pack plugin entry {label} declares executable hooks: a pack is plain data and \
             cannot declare hooks."
        ));
    }
    let name = match map.get("name") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(text)) if !text.trim().is_empty() => {
            Some(text.trim().to_owned())
        }
        _ => {
            return Err(format!("Pack plugin entry {label} has an invalid 'name'."));
        }
    };
    if let Some(raw) = map.get("repo").or_else(|| map.get("source"))
        && !(raw.is_null() || raw.as_str().is_some_and(|text| text.trim().is_empty()))
        && raw.as_str().is_none()
    {
        return Err(format!("Pack plugin entry {label} has an invalid 'repo'."));
    }
    let repo = first_nonblank_str(map, "repo", "source")
        .map(|raw| raw.trim_start_matches("github:").trim().to_owned());
    let repo = repo.filter(|text| !text.is_empty());
    match (name.is_some(), repo.is_some()) {
        (true, true) => {
            return Err(format!(
                "Pack plugin entry {label} sets both 'name' and 'repo': set exactly one."
            ));
        }
        (false, false) => {
            return Err(format!(
                "Pack plugin entry {label} needs either 'name' (community index) or 'repo' \
                 (owner/repo or git URL)."
            ));
        }
        _ => {}
    }
    // Null and blank count as absent for the alias fallback, the
    // same leniency `first_nonblank_str` applies to repo/source.
    let raw_ref = match map.get("ref") {
        None => map.get("version"),
        Some(value) if value.is_null() => map.get("version"),
        Some(serde_json::Value::String(text)) if text.trim().is_empty() => map.get("version"),
        present => present,
    };
    let ref_sha = match raw_ref.and_then(serde_json::Value::as_str) {
        Some(text)
            if text.trim().len() == 40
                && text.trim().bytes().all(|byte| byte.is_ascii_hexdigit()) =>
        {
            text.trim().to_lowercase()
        }
        _ => {
            let shown = raw_ref
                .map(serde_json::Value::to_string)
                .unwrap_or_else(|| "null".to_owned());
            let mut shown: String = shown.chars().take(120).collect();
            if raw_ref.is_some_and(|value| value.to_string().len() > 120) {
                shown.push_str("\u{2026}[truncated]");
            }
            return Err(format!(
                "Pack plugin entry {label} has ref {shown}: refs must be exact 40-character \
                 commit SHAs (tags and branch names are rejected \u{2014} pin the commit for \
                 reproducible installs)."
            ));
        }
    };
    let subdir = match map.get("subdir") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(text)) => {
            let stripped = text.trim_matches('/').to_owned();
            if stripped.is_empty() || !subdir_confined(&stripped) {
                if stripped.is_empty() || stripped.contains('\0') {
                    return Err(format!(
                        "Pack plugin entry {label} has an invalid 'subdir'."
                    ));
                }
                return Err(format!(
                    "Pack plugin entry {label} subdir escapes its repo: {stripped:?}."
                ));
            }
            Some(stripped)
        }
        _ => {
            return Err(format!(
                "Pack plugin entry {label} has an invalid 'subdir'."
            ));
        }
    };
    Ok(PackPluginEntry {
        ref_sha,
        name,
        repo,
        subdir,
    })
}

/// Parse and validate a pack YAML document. Accepts the nested
/// `pack: {name: ...}` sugar for the name and opaque metadata; the
/// `plugins` list always lives at root.
pub(crate) fn parse_pack(text: &str) -> Result<PluginPack, String> {
    let root_value = hermes_yaml::parse_yaml_to_value(text)
        .map_err(|e| format!("Pack is not valid YAML: {e}"))?;
    let root = root_value
        .as_object()
        .ok_or_else(|| "Pack must be a YAML mapping.".to_owned())?;
    if root.get("hooks").is_some_and(|hooks| !hooks.is_null()) {
        return Err(
            "Pack declares executable hooks: a pack is plain data and cannot declare hooks."
                .to_owned(),
        );
    }
    // Accept the nested form (pack: {name: ...}) as sugar.
    let meta = root
        .get("pack")
        .and_then(serde_json::Value::as_object)
        .unwrap_or(root);
    let name = meta
        .get("name")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| "Pack is missing a 'name'.".to_owned())?;
    let plugins_raw = root.get("plugins").and_then(serde_json::Value::as_array);
    let plugins_raw = match plugins_raw {
        Some(items) if !items.is_empty() => items,
        _ => {
            return Err("Pack must declare a non-empty 'plugins' list.".to_owned());
        }
    };
    let mut plugins = Vec::with_capacity(plugins_raw.len());
    for (index, item) in plugins_raw.iter().enumerate() {
        plugins.push(parse_pack_entry(item, &entry_label(item, index))?);
    }
    let config = match root.get("config") {
        None | Some(serde_json::Value::Null) => std::collections::BTreeMap::new(),
        Some(serde_json::Value::Object(map)) => {
            let mut seeds = std::collections::BTreeMap::new();
            for (pid, seed) in map {
                seeds.insert(pid.clone(), validate_config_seed(pid, seed)?);
            }
            seeds
        }
        _ => {
            return Err(
                "Pack 'config' must be a mapping of plugin id \u{2192} settings.".to_owned(),
            );
        }
    };
    let skills = match root.get("skills") {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::Array(items)) => {
            let mut ids = Vec::new();
            for item in items {
                let text = match item {
                    serde_json::Value::String(text) => text.clone(),
                    serde_json::Value::Null => continue,
                    other => other.to_string(),
                };
                let trimmed = text.trim().to_owned();
                if !trimmed.is_empty() {
                    ids.push(trimmed);
                }
            }
            ids
        }
        _ => {
            return Err("Pack 'skills' must be a list of skill ids.".to_owned());
        }
    };
    Ok(PluginPack {
        name: name.to_owned(),
        description: meta_text(meta, "description"),
        author: meta_text(meta, "author"),
        version: meta_text(meta, "version"),
        plugins,
        config,
        skills,
    })
}

/// Whether the first `bits` of an IPv4 address match `prefix`.
fn v4_in_prefix(addr: &std::net::Ipv4Addr, prefix: [u8; 4], bits: u32) -> bool {
    let mask = if bits == 0 {
        0
    } else {
        u32::MAX << (32 - bits)
    };
    (u32::from(*addr) & mask) == (u32::from(std::net::Ipv4Addr::from(prefix)) & mask)
}

/// Whether an address is safe to contact for a pack fetch: globally
/// routable, never loopback, link-local, private, reserved, or
/// documentation space. Anything doubtful refuses.
fn ip_is_public_global(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            !(v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4_in_prefix(&v4, [0, 0, 0, 0], 8)
                || v4_in_prefix(&v4, [100, 64, 0, 0], 10)
                || v4_in_prefix(&v4, [192, 0, 0, 0], 24)
                || v4_in_prefix(&v4, [198, 18, 0, 0], 15)
                || v4.octets()[0] >= 240)
        }
        IpAddr::V6(v6) => v6_is_public_global(&v6),
    }
}

/// Manual IPv6 global check (`is_unicast_global` is still unstable):
/// refuse unspecified, loopback, multicast, unique-local, link-local
/// (`fe80::/10`), documentation (`2001:db8::/32`), and the deprecated
/// v4-embedding transitions (`2002::/16`, Teredo `2001::/32`,
/// `64:ff9b::/96`). IPv4-mapped addresses unwrap to the v4 rule, so
/// `::ffff:127.0.0.1` cannot smuggle loopback past the guard.
fn v6_is_public_global(v6: &std::net::Ipv6Addr) -> bool {
    if v6.is_unspecified() || v6.is_loopback() || v6.is_multicast() {
        return false;
    }
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return ip_is_public_global(IpAddr::V4(mapped));
    }
    let seg = v6.segments();
    let unique_local = seg[0] & 0xfe00 == 0xfc00;
    let link_local = seg[0] & 0xffc0 == 0xfe80;
    let documentation = seg[0] == 0x2001 && seg[1] == 0x0db8;
    let six_to_four = seg[0] == 0x2002;
    let teredo = seg[0] == 0x2001 && seg[1] == 0x0000;
    let nat64 = seg[0] == 0x0064
        && seg[1] == 0xff9b
        && seg[2] == 0
        && seg[3] == 0
        && seg[4] == 0
        && seg[5] == 0;
    !(unique_local || link_local || documentation || six_to_four || teredo || nat64)
}

/// Per-hop fetch guard: the URL must be https without userinfo, and
/// every address it resolves to must be globally routable. Returns
/// the host plus the address to pin DNS to (`None` for IP literals,
/// which need no pinning).
fn check_url_for_fetch(url_str: &str) -> Result<(String, Option<SocketAddr>), String> {
    let url = reqwest::Url::parse(url_str).map_err(|e| format!("Pack URL does not parse: {e}"))?;
    if url.scheme() != "https" {
        return Err("Pack URLs must use https:// (or pass a local file path).".to_owned());
    }
    let host = url.host_str().unwrap_or_default().to_owned();
    if host.is_empty() {
        return Err("Pack URL has no host.".to_owned());
    }
    // Names the host only: echoing the URL would leak the password.
    if !url.username().is_empty() || url.password().is_some() {
        return Err(format!("Pack URL for {host} must not carry userinfo."));
    }
    let port = url.port_or_known_default().unwrap_or(443);
    let refusal = format!(
        "Pack URL target is not a public address: {host} (loopback, link-local and private \
         targets are refused)"
    );
    let literal = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        .ok();
    if let Some(ip) = literal {
        if !ip_is_public_global(ip) {
            return Err(refusal);
        }
        return Ok((host, None));
    }
    // Blocking resolve on our own fetch thread: nothing else runs
    // there. EVERY answer must be public, or the host refuses.
    let addrs: Vec<SocketAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("Pack URL host does not resolve: {host}: {e}"))?
        .collect();
    let Some(first) = addrs.first() else {
        return Err(format!("Pack URL host does not resolve: {host}"));
    };
    for addr in &addrs {
        if !ip_is_public_global(addr.ip()) {
            return Err(refusal);
        }
    }
    Ok((host, Some(*first)))
}

/// Pure redirect step: resolve `location` against the current URL,
/// then require https without userinfo. Cross-origin hops are
/// allowed (a pack host may redirect to its file host); the loop
/// re-runs the address guard before contacting each hop.
fn join_pack_redirect(current: &str, location: &str) -> Result<String, String> {
    let base = reqwest::Url::parse(current).map_err(|e| format!("Pack URL does not parse: {e}"))?;
    let next = base
        .join(location)
        .map_err(|e| format!("Pack redirect target does not parse: {e}"))?;
    if next.scheme() != "https" {
        return Err("Pack redirect refused: the target must be https.".to_owned());
    }
    if !next.username().is_empty() || next.password().is_some() {
        return Err("Pack redirect refused: the target must not carry userinfo.".to_owned());
    }
    Ok(next.to_string())
}

/// Fetch one pack document over HTTPS with the manual redirect loop.
/// The client pins DNS to the guard-checked address, so a rebinding
/// answer between the check and the connect cannot slip past.
async fn fetch_pack_async(start: &str) -> Result<String, String> {
    let started = Instant::now();
    let mut current = start.to_owned();
    for _hop in 0..=MAX_PACK_REDIRECTS {
        let (host, pin) = check_url_for_fetch(&current)?;
        if started.elapsed() >= PACK_FETCH_TIMEOUT {
            return Err(format!(
                "Could not fetch pack from {start}: the fetch timed out after 15 seconds"
            ));
        }
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .https_only(true)
            .no_proxy();
        if let Some(addr) = pin {
            builder = builder.resolve(&host, addr);
        }
        let client = builder
            .build()
            .map_err(|e| format!("Could not fetch pack from {current}: {e}"))?;
        let remaining = PACK_FETCH_TIMEOUT.saturating_sub(started.elapsed());
        let mut response = client
            .get(&current)
            .timeout(remaining)
            .send()
            .await
            .map_err(|e| format!("Could not fetch pack from {current}: {e}"))?;
        let status = response.status();
        if status.is_success() {
            let mut total = 0u64;
            let mut body = Vec::new();
            loop {
                if started.elapsed() >= PACK_FETCH_TIMEOUT {
                    return Err(format!(
                        "Could not fetch pack from {start}: the fetch timed out after 15 seconds"
                    ));
                }
                let chunk = response
                    .chunk()
                    .await
                    .map_err(|e| format!("Could not fetch pack from {current}: {e}"))?;
                match chunk {
                    None => break,
                    Some(bytes) => {
                        total += bytes.len() as u64;
                        if total > MAX_PACK_BYTES {
                            return Err("Pack payload exceeds the 1 MiB size limit.".to_owned());
                        }
                        body.extend_from_slice(&bytes);
                    }
                }
            }
            let text = String::from_utf8(body).map_err(|e| {
                format!("Could not fetch pack from {current}: the response is not UTF-8: {e}")
            })?;
            return Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned());
        }
        if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|target| !target.is_empty())
                .ok_or_else(|| {
                    format!("Could not fetch pack from {current}: HTTP {status} with no Location")
                })?;
            current = join_pack_redirect(&current, location)?;
            continue;
        }
        return Err(format!(
            "Could not fetch pack from {current}: HTTP {status}"
        ));
    }
    Err(format!(
        "Could not fetch pack from {start}: too many redirects (more than {MAX_PACK_REDIRECTS})"
    ))
}

/// Blocking HTTPS fetch for the sync CLI verb. The CLI main runs
/// inside a tokio runtime, where a nested `block_on` would panic, so
/// the fetch runs on a fresh thread (which never carries an entered
/// runtime context) with its own current-thread runtime.
fn fetch_pack_https(start: &str) -> Result<String, String> {
    // Fail fast without spawning work for an unfetchable URL.
    check_url_for_fetch(start).map(|_| ())?;
    let owned = start.to_owned();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("Could not fetch pack from {owned}: {e}"))?;
        runtime.block_on(fetch_pack_async(&owned))
    })
    .join()
    .map_err(|_| "pack fetch thread panicked".to_owned())?
}

/// Whether a non-URL source reads as a file path (missing files
/// report not-found); anything else is a catalog id, which reports
/// the unavailable registry instead of a misleading not-found.
fn looks_like_path(source: &str) -> bool {
    source.contains('/')
        || source.contains('\\')
        || source.starts_with('.')
        || source.ends_with(".yaml")
        || source.ends_with(".yml")
        || source.ends_with(".json")
}

/// Load a pack document from a local file or an https URL.
fn load_pack_text(source: &str) -> Result<String, String> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err("Pack source must be a file path or an https:// URL.".to_owned());
    }
    if trimmed.contains("://") {
        if !trimmed.starts_with("https://") {
            return Err("Pack URLs must use https:// (or pass a local file path).".to_owned());
        }
        return fetch_pack_https(trimmed);
    }
    let path = Path::new(trimmed);
    if path.is_file() {
        if path
            .metadata()
            .is_ok_and(|meta| meta.len() > MAX_PACK_BYTES)
        {
            return Err("Pack file exceeds the 1 MiB size limit.".to_owned());
        }
        let bytes =
            std::fs::read(path).map_err(|e| format!("Pack file {trimmed} cannot be read: {e}"))?;
        if bytes.len() as u64 > MAX_PACK_BYTES {
            return Err("Pack file exceeds the 1 MiB size limit.".to_owned());
        }
        let text = String::from_utf8(bytes)
            .map_err(|e| format!("Pack file {trimmed} is not valid UTF-8: {e}"))?;
        return Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned());
    }
    if looks_like_path(trimmed) {
        return Err(format!("Pack file not found: {trimmed}"));
    }
    Err(format!(
        "pack '{trimmed}' is not a local file, and pack catalog resolution is not available in \
         this build"
    ))
}

/// Render the review screen: name, plugin origin, full version/ref,
/// requested capabilities, and seed key names (never values). Bare
/// catalog names report resolution as unavailable without claiming
/// provenance.
fn render_pack_review(pack: &PluginPack) -> Vec<String> {
    let mut lines = Vec::new();
    let mut header = pack.name.clone();
    if !pack.version.is_empty() {
        header.push_str(&format!(" v{}", pack.version));
    }
    if !pack.author.is_empty() {
        header.push_str(&format!(" \u{2014} by {}", pack.author));
    }
    lines.push(header);
    if !pack.description.is_empty() {
        lines.push(pack.description.clone());
    }
    lines.push(String::new());
    let mut unresolved = 0usize;
    for entry in &pack.plugins {
        lines.push(format!("Plugin: {}", entry.display()));
        match entry.install_identifier() {
            Some(identifier) => lines.push(format!("  Source: {identifier}")),
            None => {
                unresolved += 1;
                lines.push(
                    "  Source: unresolved: plugin catalog unavailable in this build".to_owned(),
                );
            }
        }
        lines.push(format!("  Pinned ref: {}", entry.ref_sha));
        lines.push(format!(
            "  Capabilities (declared): {CAPABILITIES_DEFERRED}"
        ));
        lines.push(String::new());
    }
    if !pack.config.is_empty() {
        lines.push("Config seeds (plugins.entries.<id>, non-secret):".to_owned());
        for (pid, seed) in &pack.config {
            for key in seed.keys() {
                lines.push(format!("  {pid}.{key}"));
            }
        }
        lines.push(String::new());
    }
    if !pack.skills.is_empty() {
        lines.push(format!(
            "Pack lists skills (NOT auto-installed yet): {}",
            pack.skills.join(", ")
        ));
        lines.push("Install them manually, e.g. `hermes skills install <id>`.".to_owned());
        lines.push(String::new());
    }
    if unresolved > 0 {
        let noun = if unresolved == 1 { "entry" } else { "entries" };
        lines.push(format!(
            "{unresolved} {noun} could not be resolved \u{2014} install would skip them and exit \
             non-zero."
        ));
        lines.push(String::new());
    }
    lines.push(format!(
        "Installing a pack runs third-party code \u{d7} {} plugins. Each plugin's declared \
         capabilities still require individual consent after install \u{2014} a pack never \
         bulk-grants.",
        pack.plugins.len()
    ));
    lines.push(String::new());
    lines.push("Dry run only. Install with `hermes plugins pack install ...`.".to_owned());
    lines
}

/// Load `source` (local file or https URL) and render the read-only
/// preview. Never installs, enables, admits, or persists anything.
pub(crate) fn plugins_pack_show_lines(source: &str) -> Result<Vec<String>, String> {
    let text = load_pack_text(source)?;
    let pack = parse_pack(&text)?;
    Ok(render_pack_review(&pack))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "abcdef0123456789abcdef0123456789abcdef01";

    fn pack_with(entry: &str) -> String {
        format!("name: t\nplugins:\n{entry}\n")
    }

    #[test]
    fn pack_parse_aliases_and_normalization() {
        // `source:` aliases `repo` (with `github:` strip) and
        // `version:` aliases `ref`; refs lowercase.
        let pack = parse_pack(&pack_with(&format!(
            "- source: github:owner/repo\n  version: {}\n  subdir: /plugins/cool/\n",
            SHA.to_uppercase()
        )))
        .expect("parse");
        assert_eq!(pack.plugins.len(), 1);
        let entry = &pack.plugins[0];
        assert_eq!(entry.repo.as_deref(), Some("owner/repo"));
        assert_eq!(entry.ref_sha, SHA);
        assert_eq!(entry.subdir.as_deref(), Some("plugins/cool"));
        assert_eq!(
            entry.install_identifier().as_deref(),
            Some("owner/repo/plugins/cool")
        );
        assert_eq!(entry.display(), "owner/repo/plugins/cool");
    }

    #[test]
    fn pack_parse_nested_meta_and_bare_name() {
        let pack = parse_pack(
            "pack:\n  name: nested\n  version: 2.0\n  author: Jo\n  description: hi\n\
             plugins:\n- name: cool-plugin\n  ref: abcdef0123456789abcdef0123456789abcdef01\n",
        )
        .expect("parse");
        assert_eq!(pack.name, "nested");
        assert_eq!(pack.version, "2.0");
        assert_eq!(pack.author, "Jo");
        assert_eq!(pack.description, "hi");
        assert_eq!(pack.plugins[0].display(), "cool-plugin");
        assert_eq!(pack.plugins[0].install_identifier(), None);
    }

    #[test]
    fn pack_parse_edges_reject() {
        let bad = [
            ("- just\n- a\n- list\n", "mapping"),
            ("name: t\n", "non-empty 'plugins'"),
            ("name: t\nplugins: []\n", "non-empty 'plugins'"),
            (
                "plugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n",
                "missing a 'name'",
            ),
            (
                "name: '  '\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n",
                "missing a 'name'",
            ),
            (&pack_with("- just-a-string"), "must be a mapping"),
            (
                &pack_with("- ref: abcdef0123456789abcdef0123456789abcdef01"),
                "needs either 'name'",
            ),
            (
                &pack_with(
                    "- name: a\n  repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01",
                ),
                "sets both 'name' and 'repo'",
            ),
            (&pack_with("- repo: o/r"), "exact 40-character"),
            (&pack_with("- repo: o/r\n  ref: main"), "exact 40-character"),
            (
                &pack_with("- repo: o/r\n  ref: abcdef"),
                "exact 40-character",
            ),
            (
                &pack_with("- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef0g"),
                "exact 40-character",
            ),
            (
                &pack_with("- repo: 5\n  ref: abcdef0123456789abcdef0123456789abcdef01"),
                "invalid 'repo'",
            ),
            (
                &pack_with(
                    "- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n  subdir: a/../../x",
                ),
                "escapes its repo",
            ),
            (
                &pack_with(
                    "- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n  subdir: '..'",
                ),
                "escapes its repo",
            ),
            (
                "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\nconfig: []\n",
                "must be a mapping of plugin id",
            ),
            (
                "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\nconfig:\n  o/r: []\n",
                "must be a mapping of plugins.entries",
            ),
            (
                "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\nskills: {}\n",
                "must be a list of skill ids",
            ),
            (
                "name: t\nhooks: [x]\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n",
                "executable hooks",
            ),
            (
                &pack_with(
                    "- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n  hooks: {run: x}",
                ),
                "executable hooks",
            ),
        ];
        for (index, (doc, needle)) in bad.iter().enumerate() {
            let error = parse_pack(doc).expect_err(format!("case {index} refuses").as_str());
            assert!(error.contains(needle), "case {index}: {error}");
        }
    }

    #[test]
    fn pack_secret_markers_mirror_python() {
        // Accepted: no bare `key` marker (Python accepts these too).
        for key in [
            "keyboard_layout",
            "monkey",
            "session_key",
            "retries",
            "writer_name",
        ] {
            assert_eq!(forbidden_key_reason(key), None, "{key} is not forbidden");
        }
        // Both hold `auth`, so Python refuses both too.
        assert_eq!(forbidden_key_reason("author"), Some("secret"));
        assert_eq!(forbidden_key_reason("author_name"), Some("secret"));
        for key in [
            "api_token",
            "apiToken",
            "API_KEY",
            "api-key",
            "apikey",
            "private_key",
            "private-key",
            "oauth_secret",
            "SECRET",
            "passwd",
            "db_password",
            "credentials",
            "auth",
            "Authorization",
            "granted_capabilities",
            "capabilities_consent",
            "allow_network",
        ] {
            assert!(forbidden_key_reason(key).is_some(), "{key} is forbidden");
        }
        assert_eq!(forbidden_key_reason("allow_network"), Some("reserved"));
    }

    #[test]
    fn pack_seed_errors_name_paths_not_values() {
        let error = parse_pack(
            "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n\
             config:\n  o/r:\n    nested:\n      deep_token: hunter42\n",
        )
        .expect_err("secret seed refuses");
        assert!(error.contains("nested.deep_token"), "{error}");
        assert!(error.contains("secret-shaped"), "{error}");
        assert!(!error.contains("hunter42"), "{error}");
        // Mappings inside lists share the enclosing path.
        let error = parse_pack(
            "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n\
             config:\n  o/r:\n    items:\n    - bearer_auth: hunter42\n",
        )
        .expect_err("list-nested secret refuses");
        assert!(error.contains("items.bearer_auth"), "{error}");
        assert!(!error.contains("hunter42"), "{error}");
        // Reserved keys refuse at any depth too.
        let error = parse_pack(
            "name: t\nplugins:\n- repo: o/r\n  ref: abcdef0123456789abcdef0123456789abcdef01\n\
             config:\n  o/r:\n    nested:\n      allow_all: true\n",
        )
        .expect_err("reserved seed refuses");
        assert!(error.contains("reserved key 'nested.allow_all'"), "{error}");
    }

    #[test]
    fn pack_address_guard_covers_special_ranges() {
        for public in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
        ] {
            assert!(
                ip_is_public_global(public.parse().unwrap()),
                "{public} is public"
            );
        }
        for refused in [
            "127.0.0.1",
            "10.0.0.9",
            "172.16.4.4",
            "192.168.0.2",
            "169.254.169.254",
            "0.0.0.0",
            "0.9.9.9",
            "100.64.0.1",
            "100.127.255.255",
            "192.0.0.170",
            "192.0.2.1",
            "198.51.100.7",
            "203.0.113.9",
            "198.18.0.1",
            "224.0.0.9",
            "240.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "2002:c000:0201::",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "64:ff9b::808:808",
        ] {
            assert!(
                !ip_is_public_global(refused.parse().unwrap()),
                "{refused} refuses"
            );
        }
    }

    #[test]
    fn pack_fetch_guard_rejects_before_contact() {
        for (url, needle) in [
            ("http://example.com/pack.yaml", "must use https"),
            ("ftp://example.com/pack.yaml", "must use https"),
            ("file:///etc/pack.yaml", "must use https"),
            (
                "https://user@example.com/pack.yaml",
                "must not carry userinfo",
            ),
            (
                "https://user:pass@example.com/pack.yaml",
                "must not carry userinfo",
            ),
            ("https://127.0.0.1/pack.yaml", "not a public address"),
            ("https://10.1.2.3:8443/pack.yaml", "not a public address"),
            ("https://[::1]/pack.yaml", "not a public address"),
            ("https://localhost/pack.yaml", "not a public address"),
            ("not a url", "does not parse"),
        ] {
            let error = check_url_for_fetch(url).expect_err(format!("{url} refuses").as_str());
            assert!(error.contains(needle), "{url}: {error}");
        }
        // A public literal passes the guard (no contact is made here).
        let (host, pin) = check_url_for_fetch("https://8.8.8.8/pack.yaml").expect("public passes");
        assert_eq!(host, "8.8.8.8");
        assert_eq!(pin, None);
    }

    #[test]
    fn pack_fetch_loopback_refuses_without_contact() {
        // Nothing listens on TEST-NET-1; the refusal must come from
        // the guard, not from a failed connection.
        let error =
            fetch_pack_https("https://192.0.2.1:9/pack.yaml").expect_err("loopback-class refuses");
        assert!(error.contains("not a public address"), "{error}");
    }

    #[test]
    fn pack_redirect_policy() {
        assert_eq!(
            join_pack_redirect("https://a.example/x", "/y").as_deref(),
            Ok("https://a.example/y")
        );
        assert_eq!(
            join_pack_redirect("https://a.example/x", "https://b.example/y?q=1").as_deref(),
            Ok("https://b.example/y?q=1")
        );
        // Scheme-relative inherits https; the loop re-guards the hop.
        assert_eq!(
            join_pack_redirect("https://a.example/x", "//b.example/y").as_deref(),
            Ok("https://b.example/y")
        );
        for (current, location) in [
            ("https://a.example/x", "http://a.example/y"),
            ("https://a.example/x", "http://b.example/y"),
            ("https://a.example/x", "https://user@b.example/y"),
            ("https://a.example/x", "ftp://b.example/y"),
        ] {
            assert!(
                join_pack_redirect(current, location).is_err(),
                "{location} refuses"
            );
        }
    }

    #[test]
    fn pack_render_shows_names_never_values() {
        let pack = parse_pack(
            "name: demo\nversion: '1.2'\nplugins:\n- repo: owner/repo\n  ref: ABCDEF0123456789ABCDEF0123456789ABCDEF01\n  subdir: plugins/cool\nconfig:\n  owner/repo:\n    retries: 3\n    endpoint: opaque-value-9Z\nskills: [skill-alpha]\n",
        )
        .expect("parse");
        let text = render_pack_review(&pack).join("\n");
        assert!(text.contains("demo v1.2"), "{text}");
        assert!(text.contains("Plugin: owner/repo/plugins/cool"), "{text}");
        assert!(text.contains("Source: owner/repo/plugins/cool"), "{text}");
        assert!(text.contains(SHA), "{text}");
        assert!(text.contains("(shown at install)"), "{text}");
        assert!(text.contains("owner/repo.retries"), "{text}");
        assert!(text.contains("owner/repo.endpoint"), "{text}");
        assert!(!text.contains("opaque-value-9Z"), "{text}");
        assert!(text.contains("NOT auto-installed yet"), "{text}");
        assert!(text.contains("skill-alpha"), "{text}");
        assert!(text.contains("Dry run only"), "{text}");
    }

    #[test]
    fn pack_render_marks_catalog_names_unresolved() {
        let pack = parse_pack(
            "name: t\nplugins:\n- name: cool-plugin\n  ref: abcdef0123456789abcdef0123456789abcdef01\n",
        )
        .expect("parse");
        let text = render_pack_review(&pack).join("\n");
        assert!(text.contains("Plugin: cool-plugin"), "{text}");
        assert!(
            text.contains("Source: unresolved: plugin catalog unavailable in this build"),
            "{text}"
        );
        assert!(text.contains("1 entry could not be resolved"), "{text}");
        assert!(!text.contains("owner/"), "{text}");
    }

    #[test]
    fn pack_source_routing() {
        assert!(
            load_pack_text("")
                .unwrap_err()
                .contains("must be a file path")
        );
        assert!(
            load_pack_text("http://example.com/p.yaml")
                .unwrap_err()
                .contains("must use https")
        );
        assert!(
            load_pack_text("definitely-missing-pack.yaml")
                .unwrap_err()
                .contains("not found")
        );
        assert!(
            load_pack_text("./definitely-missing/p.yaml")
                .unwrap_err()
                .contains("not found")
        );
        // A bare word is a catalog id, not a misleading not-found.
        let error = load_pack_text("my-catalog-pack").unwrap_err();
        assert!(error.contains("my-catalog-pack"), "{error}");
        assert!(
            error.contains("catalog resolution is not available"),
            "{error}"
        );
    }
}
