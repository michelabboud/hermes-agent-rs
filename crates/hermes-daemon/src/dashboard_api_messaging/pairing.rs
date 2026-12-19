//! DM pairing transactions over the Python `gateway/pairing.py` store
//! (`<home>/platforms/pairing/`): `{platform}-pending.json`,
//! `{platform}-approved.json` and `_rate_limits.json`.
//!
//! Every read-modify-write section — issuing, approving, revoking,
//! declining, listing with expiry and clearing — runs under ONE
//! exclusive `flock` on the private `_pairing.lock` file in that
//! directory; pure reads (`allowed`, approved listing) take it shared.
//! Each public function acquires the lock exactly once and never calls
//! another locking function, so acquisition is never nested. The
//! functions are synchronous and block on the lock: async callers run
//! them through `spawn_blocking`.
//!
//! Every file a section will write is loaded strictly before the first
//! write: a symlinked path or bytes that are not a JSON object refuse
//! the whole operation and leave the files byte-identical. Codes are
//! never persisted — only a 16-byte salt and `sha256(salt || code)`.
//! Errors are the fixed `ERR_*` strings below; they never carry paths,
//! user input or secrets.

use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use fd_lock::RwLock;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_contracts::SessionId;
use hermes_gateway::admission::parse_allowlist;
use hermes_platforms::whatsapp;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{
    atomic_write_mode, now_unix_s, pairing_approved_path, pairing_dir, pairing_limits_path,
    pairing_pending_path, platform_def, secrets_eq,
};
use crate::cron_ticker::ProfileInfo;
use crate::platforms::isolated_secrets;
use crate::serve::read_profile_doc_checked;

/// Python `CODE_TTL_SECONDS`: pending requests live one hour.
pub const CODE_TTL_SECONDS: u64 = 3600;
/// Python `MAX_PENDING_PER_PLATFORM`: live requests per platform.
pub const MAX_PENDING_PER_PLATFORM: usize = 3;
/// Python `RATE_LIMIT_SECONDS`: one issue attempt per user per window.
pub const RATE_LIMIT_SECONDS: u64 = 600;
/// Window in which a declined user is not sent another notice.
pub const DECLINE_SECONDS: u64 = 86_400;
/// Python `MAX_FAILED_ATTEMPTS` before lockout on the code path.
pub const MAX_FAILED_ATTEMPTS: i64 = 5;
/// Python `LOCKOUT_SECONDS`.
pub const LOCKOUT_SECONDS: u64 = 3600;
/// Python `ALPHABET`: 32 symbols, no 0/O/1/I ambiguity, so the low
/// five bits of a uniform byte index it without bias.
pub const CODE_ALPHABET: &[u8; 32] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
/// Python `CODE_LENGTH`.
pub const CODE_LENGTH: usize = 8;
/// Salt length persisted beside each code hash.
pub const SALT_BYTES: usize = 16;
/// Request ids are this many random bytes, hex-encoded (16 chars).
const REQUEST_ID_BYTES: usize = 8;
/// Fresh request-id draws before a (2^-64) collision streak is
/// reported as a storage error rather than looping.
const REQUEST_ID_ATTEMPTS: usize = 4;
/// Upper bound on a platform user id accepted by this store.
const MAX_USER_ID_LEN: usize = 256;
/// The one lock file serializing every pairing transaction.
const LOCK_FILE: &str = "_pairing.lock";
/// Users admitted on every platform, and the switch that admits everybody.
const GLOBAL_USERS_KEY: &str = "GATEWAY_ALLOWED_USERS";
const GLOBAL_SWITCH_KEY: &str = "GATEWAY_ALLOW_ALL_USERS";

/// The platform is not a registered lowercase platform id.
pub const ERR_PLATFORM: &str = "pairing: unknown platform";
/// The user id is empty, too long, or holds control characters.
pub const ERR_USER: &str = "pairing: invalid user id";
/// No live request matches the request id or code.
pub const ERR_NOT_FOUND: &str = "pairing: request or code not found or expired";
/// Too many failed code approvals on this platform.
pub const ERR_LOCKED: &str = "pairing: platform locked out after failed approvals";
/// A store file holds bytes that are not a JSON object (or an entry
/// lacks its user id); nothing was written.
pub const ERR_CORRUPT: &str = "pairing: store file is malformed; nothing was changed";
/// A store path is a symlink or not a regular file; nothing was written.
pub const ERR_SYMLINK: &str = "pairing: store path is a symlink or special file; refused";
/// Reading, writing or locking the store failed.
pub const ERR_STORAGE: &str = "pairing: storage error";
/// The profile's `.env` or `config.yaml` cannot be read or parsed.
pub const ERR_SETTINGS: &str = "pairing: profile settings could not be read";

/// What [`issue`] tells the caller to send to the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Offer {
    /// A fresh one-time code to show the user (never persisted).
    Code(String),
    /// The platform is full or locked out; the attempt was stamped.
    Limited,
    /// The user was answered under [`RATE_LIMIT_SECONDS`] ago: say nothing.
    Silent,
}

fn fail<T>(msg: &str) -> Result<T, String> {
    Err(msg.to_owned())
}

fn checked_platform(p: &str) -> Result<&'static str, String> {
    platform_def(p)
        .map(|def| def.id)
        .ok_or_else(|| ERR_PLATFORM.to_owned())
}

fn checked_user(u: &str) -> Result<&str, String> {
    if u.is_empty() || u.len() > MAX_USER_ID_LEN || u.chars().any(char::is_control) {
        return fail(ERR_USER);
    }
    Ok(u)
}

// ---- lock + strict file access ---------------------------------------------

/// `Ok(true)` = regular file, `Ok(false)` = absent; a symlink or any
/// other file type is refused.
fn regular_file(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => Ok(true),
        Ok(_) => fail(ERR_SYMLINK),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(_) => fail(ERR_STORAGE),
    }
}

/// Open the lock file, refusing a symlinked `platforms/` or
/// `platforms/pairing/`. `None` when the pairing directory is absent
/// and `create` is false (nothing to read or change).
fn open_lock(home: &Path, create: bool) -> Result<Option<File>, String> {
    let dir = pairing_dir(home);
    for path in [home.join("platforms"), dir.clone()] {
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_dir() => {}
            Ok(_) => return fail(ERR_SYMLINK),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if !create {
                    return Ok(None);
                }
            }
            Err(_) => return fail(ERR_STORAGE),
        }
    }
    if create {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }
        builder.create(&dir).map_err(|_| ERR_STORAGE.to_owned())?;
    }
    let lock_path = dir.join(LOCK_FILE);
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(not(unix))]
    if regular_file(&lock_path).is_err() {
        return fail(ERR_SYMLINK);
    }
    match options.open(&lock_path) {
        Ok(file) => Ok(Some(file)),
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => fail(ERR_SYMLINK),
        Err(_) => fail(ERR_STORAGE),
    }
}

/// Run `f` under the exclusive pairing lock; `absent` when there is
/// no pairing directory and `create` is false.
fn exclusive<T>(
    home: &Path,
    create: bool,
    absent: impl FnOnce() -> Result<T, String>,
    f: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let Some(file) = open_lock(home, create)? else {
        return absent();
    };
    let mut lock = RwLock::new(file);
    let _guard = lock.write().map_err(|_| ERR_STORAGE.to_owned())?;
    f()
}

/// Run `f` under the shared pairing lock (pure reads); `T::default()`
/// when there is no pairing directory. Never creates anything.
fn shared<T: Default>(home: &Path, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let Some(file) = open_lock(home, false)? else {
        return Ok(T::default());
    };
    let lock = RwLock::new(file);
    let _guard = lock.read().map_err(|_| ERR_STORAGE.to_owned())?;
    f()
}

/// Strict load: absent = empty; symlink, unreadable, or anything but a
/// JSON object is refused so the caller writes nothing.
fn load_strict(path: &Path) -> Result<Map<String, Value>, String> {
    if !regular_file(path)? {
        return Ok(Map::new());
    }
    let bytes = std::fs::read(path).map_err(|_| ERR_STORAGE.to_owned())?;
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(Value::Object(map)) => Ok(map),
        _ => fail(ERR_CORRUPT),
    }
}

/// Atomic 0600 write; the path was vetted by [`load_strict`] under the
/// same lock and is re-checked so a symlink is never replaced blindly.
fn store(path: &Path, map: &Map<String, Value>) -> Result<(), String> {
    regular_file(path)?;
    let text = serde_json::to_string_pretty(map).map_err(|_| ERR_STORAGE.to_owned())?;
    atomic_write_mode(path, text.as_bytes(), Some(0o600)).map_err(|_| ERR_STORAGE.to_owned())
}

// ---- store semantics (Python gateway/pairing.py) ---------------------------

fn entry_created_at(entry: &Value) -> Option<f64> {
    entry.get("created_at").and_then(Value::as_f64)
}

/// Drop expired and malformed pending entries (Python
/// `_cleanup_expired`); the caller persists the result if it shrank.
fn cleanup_expired(pending: &Map<String, Value>, now: u64) -> Map<String, Value> {
    let now = now as f64;
    pending
        .iter()
        .filter(|(_, entry)| {
            entry_created_at(entry).is_some_and(|created| now - created <= CODE_TTL_SECONDS as f64)
        })
        .map(|(id, entry)| (id.clone(), entry.clone()))
        .collect()
}

fn stamp(limits: &Map<String, Value>, key: &str) -> Option<f64> {
    limits.get(key).and_then(Value::as_f64)
}

fn is_locked_out(limits: &Map<String, Value>, platform: &str, now: u64) -> bool {
    stamp(limits, &format!("_lockout:{platform}")).is_some_and(|until| (now as f64) < until)
}

fn record_failed_attempt(limits: &mut Map<String, Value>, platform: &str, now: u64) {
    let key = format!("_failures:{platform}");
    let fails = limits.get(&key).and_then(Value::as_i64).unwrap_or(0) + 1;
    if fails >= MAX_FAILED_ATTEMPTS {
        limits.insert(
            format!("_lockout:{platform}"),
            json!((now + LOCKOUT_SECONDS) as f64),
        );
        limits.insert(key, json!(0));
    } else {
        limits.insert(key, json!(fails));
    }
}

/// Zero the failure counter; `true` when it changed.
fn reset_failed_attempts(limits: &mut Map<String, Value>, platform: &str) -> bool {
    let key = format!("_failures:{platform}");
    if limits
        .get(&key)
        .and_then(Value::as_i64)
        .is_some_and(|n| n != 0)
    {
        limits.insert(key, json!(0));
        return true;
    }
    false
}

/// Drop this platform's issue and decline stamps whose window has
/// passed, so `_rate_limits.json` stays bounded.
fn prune_stamps(limits: &mut Map<String, Value>, platform: &str, now: u64) {
    let issue_prefix = format!("{platform}:");
    let decline_prefix = format!("_decline:{platform}:");
    let now = now as f64;
    limits.retain(|key, value| {
        let window = if key.starts_with(&issue_prefix) {
            RATE_LIMIT_SECONDS
        } else if key.starts_with(&decline_prefix) {
            DECLINE_SECONDS
        } else {
            return true;
        };
        value.as_f64().is_none_or(|at| now - at < window as f64)
    });
}

pub(super) fn looks_like_request_id(value: &str) -> bool {
    value.len() == 2 * REQUEST_ID_BYTES && value.chars().all(|c| c.is_ascii_hexdigit())
}

pub(super) fn hash_pairing_code(code: &str, salt: &[u8]) -> String {
    hex(&Sha256::new()
        .chain_update(salt)
        .chain_update(code.as_bytes())
        .finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    Some(out)
}

/// 32 independent random bytes: SHA-256 of a fresh v4 UUID
/// ([`SessionId::fresh`], OS randomness). One draw per use, so salt,
/// request id and code never share entropy.
fn fresh_bytes() -> [u8; 32] {
    Sha256::digest(SessionId::fresh().as_str().as_bytes()).into()
}

fn fresh_code() -> String {
    fresh_bytes()[..CODE_LENGTH]
        .iter()
        .map(|b| CODE_ALPHABET[usize::from(b & 0x1F)] as char)
        .collect()
}

/// Python approve normalization: drop all whitespace, uppercase.
fn normalize_code(code: &str) -> String {
    code.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_uppercase()
}

// ---- public transactions -------------------------------------------------

/// Offer a pairing code to user `u` on platform `p` at time `now`.
///
/// Silent when this user was stamped under [`RATE_LIMIT_SECONDS`] ago
/// (no restamp, nothing written). Otherwise the attempt is stamped in
/// `_rate_limits.json` first; a locked-out platform or one already
/// holding [`MAX_PENDING_PER_PLATFORM`] live requests yields
/// [`Offer::Limited`], else a fresh code whose salt and hash are stored.
/// A storage failure is an error: the caller must deny and send nothing.
pub fn issue(home: &Path, p: &str, u: &str, now: u64) -> Result<Offer, String> {
    let platform = checked_platform(p)?;
    let user = checked_user(u)?;
    exclusive(
        home,
        true,
        || fail(ERR_STORAGE),
        || {
            let pending_path = pairing_pending_path(home, platform);
            let limits_path = pairing_limits_path(home);
            let raw = load_strict(&pending_path)?;
            let mut limits = load_strict(&limits_path)?;
            let user_key = format!("{platform}:{user}");
            if stamp(&limits, &user_key)
                .is_some_and(|at| (now as f64) - at < RATE_LIMIT_SECONDS as f64)
            {
                return Ok(Offer::Silent);
            }
            let mut live = cleanup_expired(&raw, now);
            let expired = live.len() != raw.len();
            prune_stamps(&mut limits, platform, now);
            limits.insert(user_key, json!(now as f64));
            if is_locked_out(&limits, platform, now) || live.len() >= MAX_PENDING_PER_PLATFORM {
                store(&limits_path, &limits)?;
                if expired {
                    store(&pending_path, &live)?;
                }
                return Ok(Offer::Limited);
            }
            let request_id = (0..REQUEST_ID_ATTEMPTS)
                .map(|_| hex(&fresh_bytes()[..REQUEST_ID_BYTES]))
                .find(|id| !live.contains_key(id))
                .ok_or_else(|| ERR_STORAGE.to_owned())?;
            let salt_draw = fresh_bytes();
            let salt = &salt_draw[..SALT_BYTES];
            let code = fresh_code();
            live.insert(
                request_id,
                json!({
                    "hash": hash_pairing_code(&code, salt),
                    "salt": hex(salt),
                    "user_id": user,
                    "user_name": "",
                    "created_at": now as f64,
                }),
            );
            // Stamp before the request exists: a failed pending write
            // still counts the attempt, and no code is ever returned
            // unless both writes landed.
            store(&limits_path, &limits)?;
            store(&pending_path, &live)?;
            Ok(Offer::Code(code))
        },
    )
}

/// Whether user `u` holds a pairing grant on platform `p`.
pub fn allowed(home: &Path, p: &str, u: &str) -> Result<bool, String> {
    let platform = checked_platform(p)?;
    let user = checked_user(u)?;
    shared(home, || {
        Ok(load_strict(&pairing_approved_path(home, platform))?.contains_key(user))
    })
}

/// Approve the live request matching `target` — a 16-hex request id or
/// a one-time code (whitespace stripped, case-insensitive) — and
/// return the approved user id.
pub fn approve(home: &Path, p: &str, target: &str) -> Result<String, String> {
    let by_request_id = looks_like_request_id(target.trim());
    approve_target(home, p, target, by_request_id, now_unix_s()).map(|(user_id, _)| user_id)
}

/// [`approve`] with an explicit lookup mode and clock, returning
/// `(user_id, user_name)` for the dashboard response. The code path
/// honours the lockout, records failures (five lock the platform for
/// [`LOCKOUT_SECONDS`]) and compares hashes with `secrets_eq`; any
/// approval resets the failure counter.
pub(super) fn approve_target(
    home: &Path,
    p: &str,
    target: &str,
    by_request_id: bool,
    now: u64,
) -> Result<(String, String), String> {
    let platform = checked_platform(p)?;
    let target = target.trim();
    if target.is_empty() {
        return fail(ERR_NOT_FOUND);
    }
    exclusive(
        home,
        false,
        || fail(ERR_NOT_FOUND),
        || {
            let pending_path = pairing_pending_path(home, platform);
            let approved_path = pairing_approved_path(home, platform);
            let limits_path = pairing_limits_path(home);
            let raw = load_strict(&pending_path)?;
            let mut approved = load_strict(&approved_path)?;
            let mut limits = load_strict(&limits_path)?;
            let mut live = cleanup_expired(&raw, now);
            let expired = live.len() != raw.len();
            let matched = if by_request_id {
                let wanted = target.to_ascii_lowercase();
                live.keys()
                    .find(|id| id.to_ascii_lowercase() == wanted)
                    .cloned()
            } else {
                if is_locked_out(&limits, platform, now) {
                    if expired {
                        store(&pending_path, &live)?;
                    }
                    return fail(ERR_LOCKED);
                }
                let normalized = normalize_code(target);
                live.iter().find_map(|(entry_id, entry)| {
                    let hash = entry.get("hash").and_then(Value::as_str)?;
                    let salt = decode_hex(entry.get("salt").and_then(Value::as_str)?)?;
                    secrets_eq(&hash_pairing_code(&normalized, &salt), hash)
                        .then(|| entry_id.clone())
                })
            };
            let Some(key) = matched else {
                if !by_request_id {
                    record_failed_attempt(&mut limits, platform, now);
                    store(&limits_path, &limits)?;
                }
                if expired {
                    store(&pending_path, &live)?;
                }
                return if !by_request_id && is_locked_out(&limits, platform, now) {
                    fail(ERR_LOCKED)
                } else {
                    fail(ERR_NOT_FOUND)
                };
            };
            let entry = live.remove(&key).unwrap_or(Value::Null);
            let user_id = match entry.get("user_id").and_then(Value::as_str) {
                Some(id) if checked_user(id).is_ok() => id.to_owned(),
                _ => return fail(ERR_CORRUPT),
            };
            let user_name = entry
                .get("user_name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            approved.insert(
                user_id.clone(),
                json!({ "user_name": user_name, "approved_at": now as f64 }),
            );
            // Grant first: a later failure leaves a consumed-but-live
            // request at worst (it expires), never a lost approval.
            store(&approved_path, &approved)?;
            store(&pending_path, &live)?;
            if reset_failed_attempts(&mut limits, platform) {
                store(&limits_path, &limits)?;
            }
            Ok((user_id, user_name))
        },
    )
}

/// Remove user `u`'s grant and invalidate their pending requests.
/// `false` when the user held no grant (nothing is written).
pub fn revoke(home: &Path, p: &str, u: &str) -> Result<bool, String> {
    let platform = checked_platform(p)?;
    let user = checked_user(u)?;
    exclusive(
        home,
        false,
        || Ok(false),
        || {
            let approved_path = pairing_approved_path(home, platform);
            let pending_path = pairing_pending_path(home, platform);
            let mut approved = load_strict(&approved_path)?;
            let mut pending = load_strict(&pending_path)?;
            if approved.remove(user).is_none() {
                return Ok(false);
            }
            let before = pending.len();
            pending.retain(|_, entry| entry.get("user_id").and_then(Value::as_str) != Some(user));
            // Deny first: the grant is gone before anything else.
            store(&approved_path, &approved)?;
            if pending.len() != before {
                store(&pending_path, &pending)?;
            }
            Ok(true)
        },
    )
}

/// Live pending requests on every platform, oldest first per platform
/// (dashboard row shape), persisting expiry. A malformed or symlinked
/// pending file is skipped and left untouched.
pub fn pending(home: &Path) -> Result<Vec<Value>, String> {
    list_pending_rows(home, now_unix_s())
}

/// Whether to send user `u` a decline notice now. The decline is
/// stamped before this returns `true`, so a crash after it cannot
/// re-send; within [`DECLINE_SECONDS`] of the stamp it returns `false`.
pub fn decline(home: &Path, p: &str, u: &str, now: u64) -> Result<bool, String> {
    let platform = checked_platform(p)?;
    let user = checked_user(u)?;
    exclusive(
        home,
        true,
        || fail(ERR_STORAGE),
        || {
            let limits_path = pairing_limits_path(home);
            let mut limits = load_strict(&limits_path)?;
            let key = format!("_decline:{platform}:{user}");
            if stamp(&limits, &key).is_some_and(|at| (now as f64) - at < DECLINE_SECONDS as f64) {
                return Ok(false);
            }
            prune_stamps(&mut limits, platform, now);
            limits.insert(key, json!(now as f64));
            store(&limits_path, &limits)?;
            Ok(true)
        },
    )
}

/// Empty every platform's pending file; returns how many entries were
/// removed. Refused before any write when one file is malformed.
pub fn clear_pending(home: &Path) -> Result<usize, String> {
    exclusive(
        home,
        false,
        || Ok(0),
        || {
            let mut paths = Vec::new();
            let mut cleared = 0usize;
            for platform in pairing_platforms(home, "pending") {
                let path = pairing_pending_path(home, &platform);
                cleared += load_strict(&path)?.len();
                paths.push(path);
            }
            for path in &paths {
                store(path, &Map::new())?;
            }
            Ok(cleared)
        },
    )
}

/// Approved grants on every platform (dashboard row shape). A
/// malformed or symlinked approved file is skipped.
pub fn approved_rows(home: &Path) -> Result<Vec<Value>, String> {
    shared(home, || {
        let mut rows = Vec::new();
        for platform in pairing_platforms(home, "approved") {
            let approved = match load_strict(&pairing_approved_path(home, &platform)) {
                Ok(map) => map,
                Err(e) if skippable(&e) => continue,
                Err(e) => return Err(e),
            };
            let mut ids: Vec<&String> = approved.keys().collect();
            ids.sort();
            for uid in ids {
                let mut row = json!({ "platform": platform, "user_id": uid });
                if let Some(Value::Object(info)) = approved.get(uid) {
                    for (k, v) in info {
                        row[k] = v.clone();
                    }
                }
                rows.push(row);
            }
        }
        Ok(rows)
    })
}

/// Both halves of the store, and what had to be left out of them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Listing {
    /// [`pending`] rows.
    pub pending: Vec<Value>,
    /// [`approved_rows`] rows.
    pub approved: Vec<Value>,
    /// Platforms whose pending file is malformed or not a regular file.
    pub unreadable_pending: Vec<String>,
    /// Platforms whose approved file is malformed or not a regular file.
    pub unreadable_approved: Vec<String>,
}

/// [`pending`] and [`approved_rows`] together, naming the platforms they
/// skipped, so that "nobody is waiting" can be told from "the file cannot
/// be read".
pub fn list(home: &Path) -> Result<Listing, String> {
    let pending = pending(home)?;
    let approved = approved_rows(home)?;
    let (unreadable_pending, unreadable_approved) = shared(home, || {
        Ok((unreadable(home, "pending")?, unreadable(home, "approved")?))
    })?;
    Ok(Listing {
        pending,
        approved,
        unreadable_pending,
        unreadable_approved,
    })
}

/// Platforms whose `{platform}-{suffix}.json` the listings skip. The
/// caller holds the lock.
fn unreadable(home: &Path, suffix: &str) -> Result<Vec<String>, String> {
    let mut skipped = Vec::new();
    for platform in pairing_platforms(home, suffix) {
        let path = pairing_dir(home).join(format!("{platform}-{suffix}.json"));
        match load_strict(&path) {
            Ok(_) => {}
            Err(e) if skippable(&e) => skipped.push(platform),
            Err(e) => return Err(e),
        }
    }
    Ok(skipped)
}

/// Every platform id this store accepts, in registry order.
pub fn registered_platforms() -> impl Iterator<Item = &'static str> {
    super::registry_platform_ids()
}

/// The registered id `name` stands for, ignoring case and outer
/// whitespace as the dashboard does.
pub fn registered_platform(name: &str) -> Result<&'static str, String> {
    checked_platform(&name.trim().to_ascii_lowercase())
}

/// Settings of `profile` that may admit user `u` on platform `p` whether
/// or not they hold a pairing grant, by setting name and never by value.
///
/// Reads what the gateway reads: the profile's [`isolated_secrets`] under
/// `env`, and the `allow_from` list its other adapters take from
/// `config.yaml`. A setting is named even where a second one would
/// override it, so the answer may be too long but not too short. Settings
/// that cannot be read are [`ERR_SETTINGS`], never "no grant".
pub fn configured_grants(
    profile: &ProfileInfo,
    env: &ProcessEnvSnapshot,
    p: &str,
    u: &str,
) -> Result<Vec<String>, String> {
    let platform = checked_platform(p)?;
    let user = checked_user(u)?;
    // The secrets loader treats an unreadable file as an absent one.
    let python_root = profile
        .python_root
        .as_deref()
        .filter(|_| profile.name == hermes_home::DEFAULT_PROFILE);
    for home in std::iter::once(profile.home.as_path()).chain(python_root) {
        match std::fs::read_to_string(home.join(".env")) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return fail(ERR_SETTINGS),
        }
    }
    let secrets = isolated_secrets(profile, env);
    let config = read_profile_doc_checked(&profile.home).map_err(|_| ERR_SETTINGS.to_owned())?;

    let names_user = |ids: &HashSet<String>| {
        ids.contains("*")
            || ids.contains(user)
            // Settings name a phone number, the bridge its address.
            || (platform == whatsapp::PLATFORM
                && ids
                    .iter()
                    .any(|id| whatsapp::to_whatsapp_jid(id) == whatsapp::to_whatsapp_jid(user)))
    };
    let listed = |key: &str| secrets.get(key).map(parse_allowlist).unwrap_or_default();
    let switched_on = |key: &str| {
        secrets.get(key).is_some_and(|raw| {
            let raw = raw.trim().to_ascii_lowercase();
            matches!(raw.as_str(), "1" | "true" | "yes" | "on")
        })
    };
    let prefix = platform.to_ascii_uppercase();

    let mut grants = Vec::new();
    let mut any_user_list = false;
    for (key, everywhere) in [
        (format!("{prefix}_ALLOWED_USERS"), true),
        (format!("{prefix}_ALLOW_FROM"), true),
        (format!("{prefix}_GROUP_ALLOWED_USERS"), false),
        (GLOBAL_USERS_KEY.to_owned(), true),
    ] {
        let ids = listed(&key);
        any_user_list |= everywhere && !ids.is_empty();
        if names_user(&ids) {
            grants.push(key);
        }
    }
    // The Telegram factory takes its lists from the environment only.
    if platform != hermes_telegram::config::PLATFORM {
        let extra = &config["platforms"][platform]["extra"];
        for key in ["allow_from", "allowFrom"] {
            let ids = authored_ids(&extra[key]);
            any_user_list |= !ids.is_empty();
            if names_user(&ids) {
                grants.push(format!("platforms.{platform}.extra.{key} in config.yaml"));
            }
        }
    }
    let platform_switch = format!("{prefix}_ALLOW_ALL_USERS");
    if switched_on(&platform_switch) {
        grants.push(platform_switch);
    }
    // The global switch loses against any user list (see `chat_access`).
    if !any_user_list && switched_on(GLOBAL_SWITCH_KEY) {
        grants.push(GLOBAL_SWITCH_KEY.to_owned());
    }
    let chats = format!("{prefix}_GROUP_ALLOWED_CHATS");
    if !listed(&chats).is_empty() {
        grants.push(format!("{chats} (anyone in the listed chats)"));
    }
    Ok(grants)
}

/// Sender ids of an authored `allow_from`: a list, text or one number.
fn authored_ids(value: &Value) -> HashSet<String> {
    match value {
        Value::Array(ids) => ids
            .iter()
            .filter_map(|id| match id {
                Value::String(id) => Some(id.trim().to_owned()),
                Value::Number(id) => Some(id.to_string()),
                _ => None,
            })
            .filter(|id| !id.is_empty())
            .collect(),
        Value::String(ids) => parse_allowlist(ids),
        Value::Number(id) => HashSet::from([id.to_string()]),
        _ => HashSet::new(),
    }
}

/// Grant count for the platform-test posture message. Lock-free (the
/// store is only ever replaced by atomic rename, so a read sees one
/// whole version) because its caller runs on the reactor. Anything
/// unreadable counts as zero grants: the posture then reports
/// deny-all, which is the fail-closed reading.
pub(super) fn approved_count(home: &Path, platform: &str) -> usize {
    checked_platform(platform)
        .and_then(|p| load_strict(&pairing_approved_path(home, p)))
        .map_or(0, |map| map.len())
}

fn skippable(e: &str) -> bool {
    e == ERR_CORRUPT || e == ERR_SYMLINK
}

/// Platform names with a `{name}-{suffix}.json` file, sorted;
/// `_`-prefixed system files are excluded.
fn pairing_platforms(home: &Path, suffix: &str) -> Vec<String> {
    let tail = format!("-{suffix}.json");
    let Ok(entries) = std::fs::read_dir(pairing_dir(home)) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(&tail).map(ToOwned::to_owned))
        .filter(|p| !p.starts_with('_'))
        .collect();
    names.sort();
    names
}

/// Dashboard pending rows at `now`, persisting expiry under the lock.
fn list_pending_rows(home: &Path, now: u64) -> Result<Vec<Value>, String> {
    exclusive(
        home,
        false,
        || Ok(Vec::new()),
        || {
            let mut rows = Vec::new();
            for platform in pairing_platforms(home, "pending") {
                let path = pairing_pending_path(home, &platform);
                let raw = match load_strict(&path) {
                    Ok(map) => map,
                    Err(e) if skippable(&e) => continue,
                    Err(e) => return Err(e),
                };
                let live = cleanup_expired(&raw, now);
                if live.len() != raw.len() {
                    store(&path, &live)?;
                }
                let mut entries: Vec<(&String, &Value)> = live.iter().collect();
                entries.sort_by(|a, b| {
                    entry_created_at(a.1)
                        .unwrap_or(0.0)
                        .total_cmp(&entry_created_at(b.1).unwrap_or(0.0))
                });
                for (entry_id, info) in entries {
                    let Some(created) = entry_created_at(info) else {
                        continue;
                    };
                    let modern = info.get("hash").is_some_and(Value::is_string)
                        && info.get("salt").is_some_and(Value::is_string);
                    rows.push(json!({
                        "platform": platform,
                        "request_id": if modern { entry_id.clone() } else { String::new() },
                        "user_id": info.get("user_id").and_then(Value::as_str).unwrap_or(""),
                        "user_name": info.get("user_name").and_then(Value::as_str).unwrap_or(""),
                        "age_minutes": ((now as f64 - created) / 60.0) as i64,
                    }));
                }
            }
            Ok(rows)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    use axum::Json;
    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::response::Response;
    use serde_json::json;

    const P: &str = "telegram";

    fn read_map(path: &Path) -> Map<String, Value> {
        let bytes = std::fs::read(path).expect("store file");
        match serde_json::from_slice(&bytes).expect("store json") {
            Value::Object(map) => map,
            other => panic!("store file is not an object: {other}"),
        }
    }

    fn created_ats(home: &Path) -> Vec<u64> {
        let mut out: Vec<u64> = read_map(&super::super::pairing_pending_path(home, P))
            .values()
            .map(|entry| entry["created_at"].as_f64().expect("created_at") as u64)
            .collect();
        out.sort_unstable();
        out
    }

    fn test_state(home: &Path) -> crate::dashboard_api::DashboardState {
        Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn status_json(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    #[test]
    fn pairing_issue_limit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();

        let Offer::Code(code) = issue(home, P, "u1", 0).expect("issue at 0") else {
            panic!("t=0 must issue a code");
        };
        assert_eq!(code.len(), CODE_LENGTH);
        assert!(code.bytes().all(|b| CODE_ALPHABET.contains(&b)));

        // Under 600 s since the last issue: silence, and no new row.
        assert_eq!(
            issue(home, P, "u1", 599).expect("issue at 599"),
            Offer::Silent
        );
        assert_eq!(created_ats(home), vec![0]);

        // At 600 s the user may be issued a second live code.
        let Offer::Code(second) = issue(home, P, "u1", 600).expect("issue at 600") else {
            panic!("t=600 must issue a code");
        };
        assert_ne!(code, second);
        assert_eq!(created_ats(home), vec![0, 600]);

        // At 3601 s the first request (created at 0) has expired.
        assert!(matches!(
            issue(home, P, "u1", 3601).expect("issue at 3601"),
            Offer::Code(_)
        ));
        assert_eq!(created_ats(home), vec![600, 3601]);

        // Salt and hash only: the code itself is never persisted, and
        // request ids are 16 lowercase hex characters.
        let pending_path = super::super::pairing_pending_path(home, P);
        let text = std::fs::read_to_string(&pending_path).expect("pending text");
        assert!(!text.contains(&code) && !text.contains(&second));
        for (id, entry) in read_map(&pending_path) {
            assert!(looks_like_request_id(&id) && id == id.to_ascii_lowercase());
            let salt = decode_hex(entry["salt"].as_str().expect("salt")).expect("salt hex");
            assert_eq!(salt.len(), SALT_BYTES);
            assert_eq!(entry["hash"].as_str().expect("hash").len(), 64);
            assert_eq!(entry["user_id"], "u1");
            assert_eq!(entry["user_name"], "");
        }
        // The attempt stamp lives in _rate_limits.json.
        let limits = read_map(&super::super::pairing_limits_path(home));
        assert_eq!(limits["telegram:u1"].as_f64(), Some(3601.0));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for path in [pending_path, super::super::pairing_limits_path(home)] {
                let mode = std::fs::metadata(&path).expect("meta").permissions().mode();
                assert_eq!(mode & 0o777, 0o600);
            }
        }
    }

    #[test]
    fn pairing_parallel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|i| {
                let home = home.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    (i, issue(&home, P, &format!("user-{i}"), 1_000))
                })
            })
            .collect();
        let mut codes = Vec::new();
        let mut limited = Vec::new();
        for handle in handles {
            let (i, offer) = handle.join().expect("thread");
            match offer.expect("issue result") {
                Offer::Code(code) => codes.push(code),
                Offer::Limited => limited.push(i),
                Offer::Silent => panic!("a first request is never silent"),
            }
        }
        assert_eq!(codes.len(), 3);
        assert_eq!(limited.len(), 1);
        codes.sort();
        codes.dedup();
        assert_eq!(codes.len(), 3, "codes are distinct");
        assert_eq!(
            read_map(&super::super::pairing_pending_path(&home, P)).len(),
            3,
            "no fourth live row"
        );
        // A Limited outcome is stamped: the same user is now silenced.
        let user = format!("user-{}", limited[0]);
        assert_eq!(
            issue(&home, P, &user, 1_001).expect("re-issue"),
            Offer::Silent
        );
        // The platform is full for anyone new.
        assert_eq!(
            issue(&home, P, "user-9", 1_001).expect("full"),
            Offer::Limited
        );
    }

    #[tokio::test]
    async fn pairing_interop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);
        let now = super::super::now_unix_s();

        let Offer::Code(code) = issue(home, P, "user-9", now).expect("issue") else {
            panic!("first request must issue a code");
        };
        assert!(!allowed(home, P, "user-9").expect("allowed before"));
        let spaced = format!(
            " {} {} ",
            code[..4].to_ascii_lowercase(),
            code[4..].to_ascii_lowercase()
        );
        let (status, body) = status_json(
            super::super::approve_pairing(
                State(state.clone()),
                Json(json!({ "platform": "Telegram", "code": spaced })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["user"]["user_id"], "user-9");
        assert_eq!(body["user"]["user_name"], "");
        assert!(allowed(home, P, "user-9").expect("allowed after"));
        assert!(pending(home).expect("pending").is_empty());

        // Dashboard revoke denies immediately.
        let (status, body) = status_json(
            super::super::revoke_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram", "user_id": "user-9" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({ "ok": true }));
        assert!(!allowed(home, P, "user-9").expect("allowed after revoke"));
        assert!(!revoke(home, P, "user-9").expect("second revoke"));

        // The public approve accepts a request id from pending().
        assert!(matches!(
            issue(home, P, "user-10", now).expect("issue 10"),
            Offer::Code(_)
        ));
        let rows = pending(home).expect("rows");
        assert_eq!(rows.len(), 1);
        let rid = rows[0]["request_id"].as_str().expect("rid").to_owned();
        assert_eq!(approve(home, P, &rid).expect("approve by id"), "user-10");
        assert!(allowed(home, P, "user-10").expect("allowed 10"));

        // A platform must be a registered lowercase id, never a path.
        for bad in ["../telegram", "Telegram", "nope", ""] {
            assert_eq!(issue(home, bad, "u", now), Err(ERR_PLATFORM.to_owned()));
            assert_eq!(allowed(home, bad, "u"), Err(ERR_PLATFORM.to_owned()));
        }
    }

    #[test]
    fn pairing_corrupt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = super::super::now_unix_s();
        let home_text = home.to_string_lossy().into_owned();
        std::fs::create_dir_all(super::super::pairing_dir(home)).expect("pairing dir");

        for garbage in ["not json{", "[1,2,3]", ""] {
            let pending_path = super::super::pairing_pending_path(home, P);
            std::fs::write(&pending_path, garbage).expect("garbage");
            let errors = [
                issue(home, P, "u1", now).expect_err("issue refuses"),
                approve(home, P, "ABCD2345").expect_err("code approve refuses"),
                approve(home, P, "0123456789abcdef").expect_err("id approve refuses"),
                clear_pending(home).expect_err("clear refuses"),
            ];
            for e in &errors {
                assert!(!e.contains(&home_text), "error leaks a path: {e}");
            }
            // Listing skips the malformed file without rewriting it.
            assert!(pending(home).expect("listing").is_empty());
            assert_eq!(
                std::fs::read(&pending_path).expect("bytes"),
                garbage.as_bytes()
            );
        }

        // Malformed approved and rate-limit files are refused too.
        let approved_path = super::super::pairing_approved_path(home, P);
        std::fs::write(&approved_path, "{oops").expect("approved garbage");
        assert_eq!(allowed(home, P, "u1"), Err(ERR_CORRUPT.to_owned()));
        assert!(revoke(home, P, "u1").is_err());
        assert_eq!(std::fs::read(&approved_path).expect("bytes"), b"{oops");

        let limits_path = super::super::pairing_limits_path(home);
        std::fs::write(&limits_path, "nope").expect("limits garbage");
        assert!(issue(home, "discord", "u1", now).is_err());
        assert!(decline(home, "discord", "u1", now).is_err());
        assert_eq!(std::fs::read(&limits_path).expect("bytes"), b"nope");
        assert!(
            !super::super::pairing_pending_path(home, "discord").exists(),
            "no write happened"
        );
    }

    #[test]
    fn pairing_lockout_and_reset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = super::super::now_unix_s();
        let Offer::Code(code) = issue(home, P, "u1", now).expect("issue") else {
            panic!("code");
        };
        // Two bad codes, then the good one resets the failure counter.
        for _ in 0..2 {
            assert_eq!(approve(home, P, "ZZZZZZZZ"), Err(ERR_NOT_FOUND.to_owned()));
        }
        let limits_path = super::super::pairing_limits_path(home);
        assert_eq!(read_map(&limits_path)["_failures:telegram"], 2);
        assert_eq!(approve(home, P, &code).expect("good code"), "u1");
        assert_eq!(read_map(&limits_path)["_failures:telegram"], 0);

        // Five bad codes lock the platform for an hour.
        let Offer::Code(code2) = issue(home, "discord", "u2", now).expect("issue 2") else {
            panic!("code2");
        };
        for _ in 0..4 {
            assert_eq!(
                approve(home, "discord", "ZZZZZZZZ"),
                Err(ERR_NOT_FOUND.to_owned())
            );
        }
        assert_eq!(
            approve(home, "discord", "ZZZZZZZZ"),
            Err(ERR_LOCKED.to_owned())
        );
        let until = read_map(&limits_path)["_lockout:discord"]
            .as_f64()
            .expect("lockout");
        assert!(until >= (now + LOCKOUT_SECONDS) as f64);
        // Even the right code is refused while locked; the admin path
        // (request id) still works.
        assert_eq!(approve(home, "discord", &code2), Err(ERR_LOCKED.to_owned()));
        let rid = pending(home).expect("rows")[0]["request_id"]
            .as_str()
            .expect("rid")
            .to_owned();
        assert_eq!(approve(home, "discord", &rid).expect("by id"), "u2");
        // Issuing while locked out is Limited and stamped.
        assert_eq!(
            issue(home, "discord", "u3", now).expect("locked"),
            Offer::Limited
        );
        assert_eq!(
            issue(home, "discord", "u3", now).expect("stamped"),
            Offer::Silent
        );
    }

    #[test]
    fn pairing_decline_window() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        assert!(decline(home, P, "stranger", 10).expect("first decline"));
        // Stamped before the caller sends anything.
        let limits = read_map(&super::super::pairing_limits_path(home));
        assert_eq!(limits["_decline:telegram:stranger"].as_f64(), Some(10.0));
        assert!(!decline(home, P, "stranger", 10 + DECLINE_SECONDS - 1).expect("quiet"));
        assert!(decline(home, P, "stranger", 10 + DECLINE_SECONDS).expect("again"));
        assert_eq!(decline(home, P, "", 10), Err(ERR_USER.to_owned()));
    }

    #[cfg(unix)]
    #[test]
    fn pairing_symlink_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(home.join("platforms")).expect("platforms");
        std::fs::create_dir_all(&elsewhere).expect("elsewhere");
        std::os::unix::fs::symlink(&elsewhere, super::super::pairing_dir(&home)).expect("link");
        assert_eq!(issue(&home, P, "u1", 0), Err(ERR_SYMLINK.to_owned()));
        assert_eq!(
            std::fs::read_dir(&elsewhere).expect("list").count(),
            0,
            "nothing written through the link"
        );

        // A symlinked store file is refused before any write.
        let home2 = dir.path().join("home2");
        std::fs::create_dir_all(super::super::pairing_dir(&home2)).expect("dir");
        let target = dir.path().join("target.json");
        std::fs::write(&target, "{}").expect("target");
        std::os::unix::fs::symlink(&target, super::super::pairing_pending_path(&home2, P))
            .expect("file link");
        assert_eq!(issue(&home2, P, "u1", 0), Err(ERR_SYMLINK.to_owned()));
        assert_eq!(std::fs::read(&target).expect("target bytes"), b"{}");
        assert!(
            !super::super::pairing_limits_path(&home2).exists(),
            "refused before stamping"
        );
    }

    #[test]
    fn pairing_registered_platform_normalizes_and_refuses() {
        assert_eq!(registered_platform("  TeleGram "), Ok("telegram"));
        for bad in ["", "nope", "../telegram", "telegram/..", "ABCD2345"] {
            assert_eq!(registered_platform(bad), Err(ERR_PLATFORM.to_owned()));
        }
        assert!(registered_platforms().any(|id| id == "telegram"));
        assert!(registered_platforms().all(|id| registered_platform(id) == Ok(id)));
    }

    #[test]
    fn pairing_list_names_files_it_had_to_skip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        assert_eq!(list(home).expect("empty home"), Listing::default());
        assert_eq!(
            std::fs::read_dir(home).expect("home").count(),
            0,
            "listing an empty home creates nothing"
        );

        let now = super::super::now_unix_s();
        assert!(matches!(issue(home, P, "u1", now), Ok(Offer::Code(_))));
        let rid = pending(home).expect("rows")[0]["request_id"]
            .as_str()
            .expect("rid")
            .to_owned();
        approve(home, P, &rid).expect("approve");
        assert!(matches!(
            issue(home, "discord", "u2", now),
            Ok(Offer::Code(_))
        ));
        let whole = list(home).expect("list");
        assert_eq!(whole.pending[0]["user_id"], "u2");
        assert_eq!(whole.approved[0]["user_id"], "u1");
        assert!(whole.unreadable_pending.is_empty() && whole.unreadable_approved.is_empty());

        let pending_path = super::super::pairing_pending_path(home, "discord");
        let approved_path = super::super::pairing_approved_path(home, P);
        std::fs::write(&pending_path, "{oops").expect("pending garbage");
        std::fs::write(&approved_path, "[]").expect("approved garbage");
        let partial = list(home).expect("partial list");
        assert!(partial.pending.is_empty() && partial.approved.is_empty());
        assert_eq!(partial.unreadable_pending, ["discord"]);
        assert_eq!(partial.unreadable_approved, ["telegram"]);
        assert_eq!(std::fs::read(&pending_path).expect("bytes"), b"{oops");
        assert_eq!(std::fs::read(&approved_path).expect("bytes"), b"[]");
    }

    #[test]
    fn pairing_configured_grants_follow_the_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let profile = |name: &str| ProfileInfo {
            name: name.to_owned(),
            home: home.clone(),
            root: home.clone(),
            python_root: None,
        };
        let none = ProcessEnvSnapshot::default();
        let grants = |dotenv: &str, p: &str, u: &str| {
            std::fs::write(home.join(".env"), dotenv).expect("env fixture");
            configured_grants(&profile("default"), &none, p, u).expect("grants")
        };

        assert!(grants("", P, "7").is_empty());
        assert!(grants("TELEGRAM_ALLOWED_USERS=8\n", P, "7").is_empty());
        assert_eq!(
            grants("TELEGRAM_ALLOWED_USERS='8, 7'\n", P, "7"),
            ["TELEGRAM_ALLOWED_USERS"]
        );
        // Another platform's list is not this platform's grant.
        assert!(grants("TELEGRAM_ALLOWED_USERS=7\n", "discord", "7").is_empty());
        assert_eq!(
            grants(
                "GATEWAY_ALLOWED_USERS=*\nTELEGRAM_GROUP_ALLOWED_USERS=7\n\
                 TELEGRAM_ALLOW_ALL_USERS=on\nTELEGRAM_GROUP_ALLOWED_CHATS=-5\n",
                P,
                "7"
            ),
            [
                "TELEGRAM_GROUP_ALLOWED_USERS",
                "GATEWAY_ALLOWED_USERS",
                "TELEGRAM_ALLOW_ALL_USERS",
                "TELEGRAM_GROUP_ALLOWED_CHATS (anyone in the listed chats)",
            ]
        );
        // The global switch loses against any user list, as at admission.
        assert_eq!(
            grants("GATEWAY_ALLOW_ALL_USERS=true\n", P, "7"),
            ["GATEWAY_ALLOW_ALL_USERS"]
        );
        assert!(
            grants(
                "GATEWAY_ALLOW_ALL_USERS=true\nTELEGRAM_ALLOWED_USERS=8\n",
                P,
                "7"
            )
            .is_empty()
        );
        // WhatsApp settings name a phone, the store the bridge address.
        assert_eq!(
            grants(
                "WHATSAPP_ALLOWED_USERS=+15551234\n",
                "whatsapp",
                "15551234@s.whatsapp.net"
            ),
            ["WHATSAPP_ALLOWED_USERS"]
        );
        // The settings file names senders for the other adapters.
        std::fs::write(
            home.join("config.yaml"),
            "platforms:\n  signal:\n    extra:\n      allow_from: [\"7\", 9]\n",
        )
        .expect("config fixture");
        for user in ["7", "9"] {
            assert_eq!(
                grants("", "signal", user),
                ["platforms.signal.extra.allow_from in config.yaml"]
            );
        }

        // Process env reaches the default profile only.
        let shell = ProcessEnvSnapshot::from_vars([("TELEGRAM_ALLOWED_USERS", "7")]);
        assert_eq!(
            configured_grants(&profile("default"), &shell, P, "7").expect("default"),
            ["TELEGRAM_ALLOWED_USERS"]
        );
        assert!(
            configured_grants(&profile("coder"), &shell, P, "7")
                .expect("named")
                .is_empty()
        );

        // Settings that cannot be read are an error, never "no grant".
        std::fs::write(home.join("config.yaml"), "a: [unclosed\n").expect("bad config");
        assert_eq!(
            configured_grants(&profile("default"), &none, P, "7"),
            Err(ERR_SETTINGS.to_owned())
        );
        std::fs::remove_file(home.join("config.yaml")).expect("drop config");
        std::fs::write(home.join(".env"), [0xff, 0xfe]).expect("bad env");
        assert_eq!(
            configured_grants(&profile("default"), &none, P, "7"),
            Err(ERR_SETTINGS.to_owned())
        );
        assert_eq!(
            configured_grants(&profile("default"), &none, "../x", "7"),
            Err(ERR_PLATFORM.to_owned())
        );
    }
}
