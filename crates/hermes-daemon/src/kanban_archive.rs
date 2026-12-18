//! Kanban board archive framing (K16): the gzip tar a board export
//! travels in, as a pure codec — bytes in, [`BoardArchive`] out, and
//! back. Nothing here touches the filesystem; the transfer routes
//! (K17) stage and write what this module has already validated.
//!
//! Mirrors the archive shape of upstream Python
//! `kanban_transfer.export_board` / `_read_manifest` and the checks
//! of `archive_safe.safe_extract_targz`. The upstream error strings
//! are not available to this port; the details here are this port's
//! own, prefixed `invalid board archive:` for every 400.
//!
//! # Layout
//!
//! A gzip-compressed tar with exactly **one** top-level directory
//! `<root>/`, holding only:
//!
//! - `manifest.json` — required. A JSON object whose `format` is
//!   `hermes-kanban-board` and whose `format_version` is an integer
//!   no greater than [`ARCHIVE_FORMAT_VERSION`]. Every other field
//!   (`board`, `board_name`, `exported_at`, `hermes_version`,
//!   `includes`, `counts`, …) is carried through unchanged.
//! - `board.json` — optional board display metadata, a JSON object;
//!   absent means `{}`.
//! - `kanban.db` — required: the board's SQLite snapshot, as bytes.
//! - `attachments/<task>/<filename>` and `logs/<leaf>` — artifacts,
//!   returned in [`BoardArchive::files`] with names relative to the
//!   root (`attachments/t_1/a.png`), sorted by name.
//!
//! Directory entries are accepted only for the root, `attachments`,
//! `attachments/<task>` and `logs`. Anything else — another path,
//! a SQLite sidecar, a link, a device, a FIFO — refuses the archive.
//!
//! # Safety
//!
//! Decoding is all-or-nothing. The compressed size is checked before
//! inflating; inflation reads at most the expanded cap plus one byte
//! (`maybe_gunzip_limited`); the member count is checked before any
//! name; then **every** member name is validated — one root, relative,
//! no `..`/`.`/empty component, no backslash or control character, no
//! duplicate after normalization (a trailing `/` is the only form
//! normalization removes; every other variant is refused outright) —
//! before any content is parsed or returned. Archive permissions are
//! ignored: decoded files carry mode 0600, the mode they are written
//! with. Encoding writes the same layout with private modes in a
//! deterministic order and refuses anything decoding would refuse.
//!
//! # Rust differences
//!
//! The size caps ([`DEFAULT_LIMITS`]: 128 MiB compressed, 128 MiB
//! expanded, 10,000 members, 25 MiB per attachment) are this port's;
//! exceeding one is an explicit 413 naming the cap. A plain
//! (uncompressed) tar is refused: the format is gzip.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the board transfer routes (K17) are the callers of this codec"
    )
)]

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Display;

use axum::http::StatusCode;
use axum::response::Response;
use hermes_skills::tar::{
    BoundedGunzipError, TarEntrySpec, TarMember, build_archive, gzip_bytes, maybe_gunzip_limited,
    parse_archive, validate_member_name,
};
use serde_json::{Map, Value};

use crate::dashboard_api_kanban::{KResult, board_error, detail};
use crate::kanban_boards::{
    BoardError, DB_FILE, METADATA_FILE, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE,
};

/// `manifest.json` `format` value of a board archive.
pub(crate) const ARCHIVE_FORMAT: &str = "hermes-kanban-board";
/// Highest `manifest.json` `format_version` this build reads.
pub(crate) const ARCHIVE_FORMAT_VERSION: i64 = 1;

const MIB: usize = 1024 * 1024;
/// Cap on the compressed archive, checked before inflating.
pub(crate) const MAX_COMPRESSED_BYTES: usize = 128 * MIB;
/// Cap on the inflated tar stream.
pub(crate) const MAX_EXPANDED_BYTES: usize = 128 * MIB;
/// Cap on tar members (files and directories).
pub(crate) const MAX_MEMBERS: usize = 10_000;
/// Cap on one attachment file.
pub(crate) const MAX_ATTACHMENT_BYTES: usize = 25 * MIB;
/// Longest path component, in bytes (Linux `NAME_MAX`): a longer
/// name could never be written back, so it is refused up front.
const MAX_COMPONENT_BYTES: usize = 255;

/// The archive's manifest file, under the root.
const MANIFEST_FILE: &str = "manifest.json";
/// Directory of per-task attachment directories, under the root.
const ATTACHMENTS_DIR: &str = "attachments";
/// Directory of worker log files, under the root.
const LOGS_DIR: &str = "logs";
/// First two bytes of every gzip stream (RFC 1952 ID1/ID2).
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
/// UTF-8 byte order mark, tolerated before JSON (Python's
/// `json.loads` on bytes accepts it).
const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";
/// Prefix of every 400 detail from this codec.
const INVALID_PREFIX: &str = "invalid board archive";

/// A decoded (or to-be-encoded) board archive.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BoardArchive {
    /// The single top-level directory name.
    pub root: String,
    /// `manifest.json`, validated.
    pub manifest: Value,
    /// `board.json`, a JSON object (`{}` when absent).
    pub meta: Value,
    /// `kanban.db` bytes.
    pub db: Vec<u8>,
    /// Artifacts, names relative to the root, sorted by name. Only
    /// regular files; `mode` is 0600 on decode and ignored on encode.
    pub files: Vec<TarMember>,
}

/// Size caps applied by the codec; [`DEFAULT_LIMITS`] in production.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArchiveLimits {
    pub compressed: usize,
    pub expanded: usize,
    pub members: usize,
    pub attachment: usize,
}

/// The production caps.
pub(crate) const DEFAULT_LIMITS: ArchiveLimits = ArchiveLimits {
    compressed: MAX_COMPRESSED_BYTES,
    expanded: MAX_EXPANDED_BYTES,
    members: MAX_MEMBERS,
    attachment: MAX_ATTACHMENT_BYTES,
};

/// What an accepted member path is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    RootDir,
    Dir,
    Manifest,
    Meta,
    Db,
    Attachment,
    Log,
}

/// Decode a board archive under [`DEFAULT_LIMITS`].
pub(crate) fn decode_board_archive(bytes: &[u8]) -> KResult<BoardArchive> {
    decode_with_limits(bytes, &DEFAULT_LIMITS)
}

/// Encode a board archive under [`DEFAULT_LIMITS`].
pub(crate) fn encode_board_archive(value: &BoardArchive) -> KResult<Vec<u8>> {
    encode_with_limits(value, &DEFAULT_LIMITS)
}

/// 400 `invalid board archive: <message>`.
fn invalid(message: impl Display) -> Response {
    detail(
        StatusCode::BAD_REQUEST,
        format!("{INVALID_PREFIX}: {message}"),
    )
}

/// 413 with `message`.
fn too_large(message: impl Into<String>) -> Response {
    detail(StatusCode::PAYLOAD_TOO_LARGE, message)
}

/// Scrubbed 500 for a codec failure that is not the input's fault.
fn internal(action: &str, error: impl Display) -> Response {
    eprintln!("hermes-agent dashboard: kanban archive: {action} failed: {error}");
    board_error(BoardError::Storage)
}

/// `128 MiB` for whole mebibytes, `N-byte` otherwise (it reads as
/// "the 128 MiB … limit" / "the 599-byte … limit").
fn size_text(bytes: usize) -> String {
    if bytes >= MIB && bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else {
        format!("{bytes}-byte")
    }
}

/// One path component: non-empty, not `.`/`..`, no separator,
/// backslash or control character, at most [`MAX_COMPONENT_BYTES`].
fn check_component(component: &str) -> Result<(), &'static str> {
    if component.is_empty() {
        return Err("empty path component");
    }
    if component == "." || component == ".." {
        return Err("relative path component");
    }
    if component.contains('/') {
        return Err("path separator in a name");
    }
    if component.contains('\\') {
        return Err("backslash in a name");
    }
    if component.chars().any(char::is_control) {
        return Err("control character in a name");
    }
    if component.len() > MAX_COMPONENT_BYTES {
        return Err("path component longer than 255 bytes");
    }
    Ok(())
}

/// Split a validated `/` path into its components, refusing any
/// absolute, anchored, traversing or otherwise unsafe form.
fn safe_components(path: &str) -> Result<Vec<&str>, String> {
    validate_member_name(path)?;
    path.split('/')
        .map(|component| {
            check_component(component)
                .map(|()| component)
                .map_err(|why| format!("unsafe member name {path:?}: {why}"))
        })
        .collect()
}

/// What the components under the root name, if anything allowed.
fn classify(rest: &[&str], is_dir: bool) -> Option<Slot> {
    match (rest, is_dir) {
        ([], true) => Some(Slot::RootDir),
        ([name], false) if *name == MANIFEST_FILE => Some(Slot::Manifest),
        ([name], false) if *name == METADATA_FILE => Some(Slot::Meta),
        ([name], false) if *name == DB_FILE => Some(Slot::Db),
        ([dir], true) if *dir == ATTACHMENTS_DIR || *dir == LOGS_DIR => Some(Slot::Dir),
        ([dir, _task], true) if *dir == ATTACHMENTS_DIR => Some(Slot::Dir),
        ([dir, _task, _file], false) if *dir == ATTACHMENTS_DIR => Some(Slot::Attachment),
        ([dir, _leaf], false) if *dir == LOGS_DIR => Some(Slot::Log),
        _ => None,
    }
}

/// Check `manifest.json`: an object with the board format and an
/// integer `format_version` no greater than this build reads.
fn validate_manifest(manifest: &Value) -> Result<(), String> {
    let object = manifest
        .as_object()
        .ok_or_else(|| format!("{MANIFEST_FILE} is not a JSON object"))?;
    if object.get("format").and_then(Value::as_str) != Some(ARCHIVE_FORMAT) {
        return Err(format!("{MANIFEST_FILE} format must be {ARCHIVE_FORMAT:?}"));
    }
    match object.get("format_version") {
        Some(Value::Number(number)) if number.is_i64() || number.is_u64() => {
            match number.as_i64() {
                Some(version) if version <= ARCHIVE_FORMAT_VERSION => Ok(()),
                _ => Err(format!(
                    "unsupported {MANIFEST_FILE} format_version {number}; this build reads up to {ARCHIVE_FORMAT_VERSION}"
                )),
            }
        }
        _ => Err(format!("{MANIFEST_FILE} format_version must be an integer")),
    }
}

/// Parse a JSON member (optional UTF-8 BOM).
fn parse_json(bytes: &[u8], file: &str) -> KResult<Value> {
    let body = bytes.strip_prefix(UTF8_BOM).unwrap_or(bytes);
    serde_json::from_slice(body).map_err(|e| invalid(format!("{file} is not valid JSON: {e}")))
}

/// Decode `bytes` under `limits`. Pure and all-or-nothing: every cap
/// and every member name is checked before any content is parsed,
/// and an error returns nothing.
pub(crate) fn decode_with_limits(bytes: &[u8], limits: &ArchiveLimits) -> KResult<BoardArchive> {
    if bytes.len() > limits.compressed {
        return Err(too_large(format!(
            "board archive exceeds the {} compressed size limit",
            size_text(limits.compressed)
        )));
    }
    if bytes.len() < GZIP_MAGIC.len() || bytes[..GZIP_MAGIC.len()] != GZIP_MAGIC {
        return Err(invalid("not a gzip-compressed tar archive"));
    }
    let tar = maybe_gunzip_limited(bytes, limits.expanded).map_err(|error| match error {
        BoundedGunzipError::TooLarge { .. } => too_large(format!(
            "board archive exceeds the {} expanded size limit",
            size_text(limits.expanded)
        )),
        BoundedGunzipError::Corrupt(reason) => invalid(format!("gzip stream is corrupt: {reason}")),
    })?;
    let members = parse_archive(&tar).map_err(invalid)?;
    drop(tar);
    if members.len() > limits.members {
        return Err(too_large(format!(
            "board archive has more than {} members",
            limits.members
        )));
    }

    // Pass 1 — names only, every member, before any content.
    let mut roots: BTreeSet<&str> = BTreeSet::new();
    let mut seen: HashSet<&str> = HashSet::with_capacity(members.len());
    let mut slots: Vec<(Slot, String)> = Vec::with_capacity(members.len());
    for member in &members {
        let name = member.name.as_str();
        let normalized = if member.is_dir {
            name.strip_suffix('/').unwrap_or(name)
        } else {
            name
        };
        let components = safe_components(normalized).map_err(invalid)?;
        let (root, rest) = components
            .split_first()
            .ok_or_else(|| invalid(format!("unsafe member name {name:?}")))?;
        if rest.is_empty() && !member.is_dir {
            return Err(invalid(format!(
                "members must sit inside one top-level directory; found file {name:?}"
            )));
        }
        let slot = classify(rest, member.is_dir)
            .ok_or_else(|| invalid(format!("unexpected member {name:?}")))?;
        if !seen.insert(normalized) {
            return Err(invalid(format!("duplicate member {name:?}")));
        }
        roots.insert(root);
        slots.push((slot, rest.join("/")));
    }
    if roots.len() != 1 {
        return Err(invalid(format!(
            "expected exactly one top-level directory, found {}",
            roots.len()
        )));
    }
    let root = roots.into_iter().next().unwrap_or_default().to_owned();

    // Pass 2 — sizes.
    for (member, (slot, rel)) in members.iter().zip(&slots) {
        if *slot == Slot::Attachment && member.data.len() > limits.attachment {
            return Err(too_large(format!(
                "attachment {rel:?} exceeds the {} size limit",
                size_text(limits.attachment)
            )));
        }
    }

    // Pass 3 — content.
    let mut manifest_bytes = None;
    let mut meta_bytes = None;
    let mut db = None;
    let mut files = Vec::new();
    for (member, (slot, rel)) in members.into_iter().zip(slots) {
        match slot {
            Slot::RootDir | Slot::Dir => {}
            Slot::Manifest => manifest_bytes = Some(member.data),
            Slot::Meta => meta_bytes = Some(member.data),
            Slot::Db => db = Some(member.data),
            Slot::Attachment | Slot::Log => files.push(TarMember {
                name: rel,
                is_dir: false,
                mode: PRIVATE_FILE_MODE,
                mtime: member.mtime,
                data: member.data,
            }),
        }
    }
    let manifest_bytes =
        manifest_bytes.ok_or_else(|| invalid(format!("{MANIFEST_FILE} is missing")))?;
    let manifest = parse_json(&manifest_bytes, MANIFEST_FILE)?;
    validate_manifest(&manifest).map_err(invalid)?;
    let db = db.ok_or_else(|| invalid(format!("{DB_FILE} is missing")))?;
    let meta = match meta_bytes {
        None => Value::Object(Map::new()),
        Some(bytes) => {
            let meta = parse_json(&bytes, METADATA_FILE)?;
            if !meta.is_object() {
                return Err(invalid(format!("{METADATA_FILE} is not a JSON object")));
            }
            meta
        }
    };
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(BoardArchive {
        root,
        manifest,
        meta,
        db,
        files,
    })
}

/// Encode `value` under `limits`: the layout in the module docs,
/// directories 0700 and files 0600 whatever the members say, every
/// entry stamped with the manifest's `exported_at` except artifacts,
/// which keep their own `mtime`.
pub(crate) fn encode_with_limits(value: &BoardArchive, limits: &ArchiveLimits) -> KResult<Vec<u8>> {
    validate_member_name(&value.root).map_err(invalid)?;
    check_component(&value.root)
        .map_err(|why| invalid(format!("unsafe archive root {:?}: {why}", value.root)))?;
    validate_manifest(&value.manifest).map_err(invalid)?;
    if !value.meta.is_object() {
        return Err(invalid(format!("{METADATA_FILE} is not a JSON object")));
    }

    // Artifacts first: validate, size-check and place every one, and
    // collect the directories they need (`None` marks a directory).
    let mut tree: BTreeMap<String, Option<&TarMember>> = BTreeMap::new();
    for file in &value.files {
        if file.is_dir {
            return Err(invalid(format!("artifact {:?} is a directory", file.name)));
        }
        let components = safe_components(&file.name).map_err(invalid)?;
        match classify(&components, false) {
            Some(Slot::Attachment) => {
                if file.data.len() > limits.attachment {
                    return Err(too_large(format!(
                        "attachment {:?} exceeds the {} size limit",
                        file.name,
                        size_text(limits.attachment)
                    )));
                }
                tree.insert(ATTACHMENTS_DIR.to_owned(), None);
                tree.insert(format!("{ATTACHMENTS_DIR}/{}", components[1]), None);
            }
            Some(Slot::Log) => {
                tree.insert(LOGS_DIR.to_owned(), None);
            }
            _ => {
                return Err(invalid(format!(
                    "artifact {:?} is not under {ATTACHMENTS_DIR}/<task>/ or {LOGS_DIR}/",
                    file.name
                )));
            }
        }
        if tree.insert(file.name.clone(), Some(file)).is_some() {
            return Err(invalid(format!("duplicate member {:?}", file.name)));
        }
    }
    // Root, manifest, board.json and kanban.db, plus the tree.
    if tree.len() + 4 > limits.members {
        return Err(too_large(format!(
            "board archive has more than {} members",
            limits.members
        )));
    }

    let root = &value.root;
    let stamp = value
        .manifest
        .get("exported_at")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let file_entry = |name: String, mtime: i64, data: Vec<u8>| TarEntrySpec {
        name,
        mode: PRIVATE_FILE_MODE,
        mtime,
        is_dir: false,
        data,
    };
    let dir_entry = |name: String| TarEntrySpec {
        name: format!("{name}/"),
        mode: PRIVATE_DIR_MODE,
        mtime: stamp,
        is_dir: true,
        data: Vec::new(),
    };
    let json = |value: &Value| {
        serde_json::to_vec_pretty(value)
            .map(|mut bytes| {
                bytes.push(b'\n');
                bytes
            })
            .map_err(|e| internal("serialize archive JSON", e))
    };
    let mut entries = Vec::with_capacity(tree.len() + 4);
    entries.push(dir_entry(root.clone()));
    entries.push(file_entry(
        format!("{root}/{MANIFEST_FILE}"),
        stamp,
        json(&value.manifest)?,
    ));
    entries.push(file_entry(
        format!("{root}/{METADATA_FILE}"),
        stamp,
        json(&value.meta)?,
    ));
    entries.push(file_entry(
        format!("{root}/{DB_FILE}"),
        stamp,
        value.db.clone(),
    ));
    // BTreeMap order puts every directory before its children (a
    // parent path is a strict prefix of its children's paths).
    for (path, file) in &tree {
        entries.push(match file {
            None => dir_entry(format!("{root}/{path}")),
            Some(file) => file_entry(format!("{root}/{path}"), file.mtime, file.data.clone()),
        });
    }

    let tar = build_archive(&entries).map_err(|e| internal("build board archive", e))?;
    drop(entries);
    if tar.len() > limits.expanded {
        return Err(too_large(format!(
            "board archive exceeds the {} expanded size limit",
            size_text(limits.expanded)
        )));
    }
    let compressed = gzip_bytes(&tar).map_err(|e| internal("compress board archive", e))?;
    if compressed.len() > limits.compressed {
        return Err(too_large(format!(
            "board archive exceeds the {} compressed size limit",
            size_text(limits.compressed)
        )));
    }
    Ok(compressed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use hermes_skills::tar::{
        TarEntrySpec, TarMember, build_archive, gzip_bytes, maybe_gunzip, maybe_gunzip_bounded,
        parse_archive, ustar_checksum,
    };
    use serde_json::{Value, json};

    const BODY_LIMIT: usize = 64 * 1024;
    const EPOCH: i64 = 1_700_000_000;
    const DB: &[u8] = b"SQLite format 3\0\x00\x10\x01\x01\xff\xfe binary page";

    async fn failure<T: std::fmt::Debug>(result: KResult<T>) -> (u16, String) {
        let response = result.expect_err("operation must fail");
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), BODY_LIMIT)
            .await
            .expect("read body");
        let body: Value = serde_json::from_slice(&bytes).expect("json body");
        let text = body["detail"].as_str().expect("detail string").to_owned();
        (status, text)
    }

    fn manifest() -> Value {
        json!({
            "format": "hermes-kanban-board",
            "format_version": 1,
            "board": "ops",
            "board_name": "Ops board",
            "exported_at": EPOCH,
            "hermes_version": "0.19.178",
            "includes": {"attachments": true, "logs": true},
            "counts": {"tasks": 2, "task_runs": 1, "attachment_files": 3, "log_files": 1},
        })
    }

    fn member(name: &str, data: &[u8]) -> TarMember {
        TarMember {
            name: name.to_owned(),
            is_dir: false,
            mode: 0o600,
            mtime: EPOCH,
            data: data.to_vec(),
        }
    }

    /// A gzip tar built from raw names: a trailing `/` makes a
    /// directory entry. Names are written verbatim, unvalidated.
    fn raw(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let specs: Vec<TarEntrySpec> = entries
            .iter()
            .map(|(name, data)| {
                let is_dir = name.ends_with('/');
                TarEntrySpec {
                    name: (*name).to_owned(),
                    mode: if is_dir { 0o777 } else { 0o755 },
                    mtime: EPOCH,
                    is_dir,
                    data: data.to_vec(),
                }
            })
            .collect();
        gzip_bytes(&build_archive(&specs).expect("build")).expect("gzip")
    }

    fn manifest_bytes(value: &Value) -> Vec<u8> {
        serde_json::to_vec(value).expect("manifest json")
    }

    async fn refused(bytes: &[u8], limits: &ArchiveLimits) -> (u16, String) {
        failure(decode_with_limits(bytes, limits)).await
    }

    #[tokio::test]
    async fn board_archive_framing() {
        let m = manifest_bytes(&manifest());

        // --- Round trip: encode → decode preserves every field,
        // including a nested attachment whose multibyte filename is
        // too long for a ustar name or prefix split (GNU longname).
        let long_unicode = format!("{}.pdf", "é".repeat(70));
        assert!(long_unicode.len() > 100);
        let mut files = vec![
            member("attachments/t_1/report.pdf", b"%PDF-1.7 report"),
            member(&format!("attachments/t_2/{long_unicode}"), b"unicode bytes"),
            member("attachments/t_2/notes.txt", b""),
            member("logs/t_1.log", b"line 1\nline 2\n"),
        ];
        files.sort_by(|a, b| a.name.cmp(&b.name));
        let value = BoardArchive {
            root: "ops-20261218-100000".to_owned(),
            manifest: manifest(),
            meta: json!({"name": "Ops board", "icon": "rocket", "color": "#336699"}),
            db: DB.to_vec(),
            files,
        };
        let encoded = encode_board_archive(&value).expect("encode");
        assert_eq!(encoded[..2], [0x1f, 0x8b], "output is gzip");
        let tar = maybe_gunzip(&encoded).expect("gunzip");
        let members = parse_archive(&tar).expect("parse");
        assert!(
            members
                .iter()
                .all(|mem| mem.name.starts_with("ops-20261218-100000/")),
            "single top-level directory: {members:?}"
        );
        assert!(
            members
                .iter()
                .any(|mem| mem.is_dir && mem.name.trim_end_matches('/') == "ops-20261218-100000")
        );
        let decoded = decode_board_archive(&encoded).expect("decode");
        assert_eq!(decoded, value);

        // Missing board.json → meta is {}; archive permissions are
        // ignored (decoded files are 0600 whatever the header said).
        let minimal = raw(&[
            ("r/", b""),
            ("r/manifest.json", &m),
            ("r/kanban.db", DB),
            ("r/attachments/", b""),
            ("r/attachments/t_9/", b""),
            ("r/attachments/t_9/a.png", b"png"),
        ]);
        let decoded = decode_board_archive(&minimal).expect("decode minimal");
        assert_eq!(decoded.root, "r");
        assert_eq!(decoded.meta, json!({}));
        assert_eq!(decoded.db, DB);
        assert_eq!(decoded.files.len(), 1);
        assert_eq!(decoded.files[0].name, "attachments/t_9/a.png");
        assert_eq!(decoded.files[0].mode, 0o600);

        let limits = DEFAULT_LIMITS;

        // --- Multi-root and root-less archives are invalid.
        let (status, text) = refused(
            &raw(&[
                ("a/manifest.json", &m),
                ("a/kanban.db", DB),
                ("b/kanban.db", DB),
            ]),
            &limits,
        )
        .await;
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("one top-level directory"), "{text}");
        let (status, text) =
            refused(&raw(&[("manifest.json", &m), ("kanban.db", DB)]), &limits).await;
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("one top-level directory"), "{text}");

        // --- Duplicate entries, exact and after normalization.
        let (status, text) = refused(
            &raw(&[
                ("r/manifest.json", &m),
                ("r/kanban.db", DB),
                ("r/kanban.db", DB),
            ]),
            &limits,
        )
        .await;
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("duplicate"), "{text}");
        let mut dup_dirs = build_archive(&[
            TarEntrySpec {
                name: "r".to_owned(),
                mode: 0o755,
                mtime: EPOCH,
                is_dir: true,
                data: Vec::new(),
            },
            TarEntrySpec {
                name: "r/".to_owned(),
                mode: 0o755,
                mtime: EPOCH,
                is_dir: true,
                data: Vec::new(),
            },
        ])
        .expect("build dup dirs");
        dup_dirs = gzip_bytes(&dup_dirs).expect("gzip dup dirs");
        let (status, text) = refused(&dup_dirs, &limits).await;
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("duplicate"), "{text}");

        // --- Bounded decompression: the helper refuses gzip output
        // and plain input past the limit, and accepts exactly limit.
        let zeros = vec![0u8; 1000];
        let gz = gzip_bytes(&zeros).expect("gzip zeros");
        assert_eq!(maybe_gunzip_bounded(&gz, 1000).expect("at limit"), zeros);
        let err = maybe_gunzip_bounded(&gz, 999).expect_err("over limit");
        assert!(err.contains("999"), "{err}");
        assert_eq!(maybe_gunzip_bounded(&zeros, 1000).expect("plain ok"), zeros);
        let err = maybe_gunzip_bounded(&vec![7u8; 1001], 1000).expect_err("plain over");
        assert!(err.contains("1000"), "{err}");
        let err = maybe_gunzip_bounded(&gz[..gz.len() / 2], 10_000).expect_err("corrupt");
        assert!(err.contains("corrupt"), "{err}");

        // The decoder maps every cap to 413.
        let small = raw(&[
            ("r/manifest.json", &m),
            ("r/kanban.db", DB),
            ("r/attachments/t_1/big.bin", &[1u8; 600]),
            ("r/logs/t_1.log", b"log"),
        ]);
        let expanded = maybe_gunzip(&small).expect("gunzip small").len();
        for tight in [
            ArchiveLimits {
                compressed: small.len() - 1,
                ..limits
            },
            ArchiveLimits {
                expanded: expanded - 1,
                ..limits
            },
            ArchiveLimits {
                members: 3,
                ..limits
            },
            ArchiveLimits {
                attachment: 599,
                ..limits
            },
        ] {
            let (status, text) = refused(&small, &tight).await;
            assert_eq!(status, 413, "{tight:?}: {text}");
        }
        assert!(decode_with_limits(&small, &limits).is_ok());
        // Default caps are the documented ones.
        assert_eq!(limits.compressed, 128 * 1024 * 1024);
        assert_eq!(limits.expanded, 128 * 1024 * 1024);
        assert_eq!(limits.members, 10_000);
        assert_eq!(limits.attachment, 25 * 1024 * 1024);
        // A plain (non-gzip) tar is not a board archive.
        let plain = build_archive(&[TarEntrySpec {
            name: "r/kanban.db".to_owned(),
            mode: 0o600,
            mtime: EPOCH,
            is_dir: false,
            data: DB.to_vec(),
        }])
        .expect("plain tar");
        let (status, text) = refused(&plain, &limits).await;
        assert_eq!(status, 400, "{text}");

        // --- Nothing is produced on error: in each archive the bad
        // member comes LAST, after valid ones, so a streaming decoder
        // would already have emitted output. Decoding is pure and
        // all-or-nothing: it returns the error and no archive.
        let valid: [(&str, &[u8]); 3] = [
            ("r/manifest.json", &m),
            ("r/kanban.db", DB),
            ("r/attachments/t_1/a.png", b"png"),
        ];
        for bad in [
            "r/../evil.txt",
            "r/attachments/../../evil.txt",
            "/r/attachments/t_1/abs.png",
            "r/attachments/t_1\\x/a.png",
            "r/attachments/t_1/./a.png",
            "r//attachments/t_1/b.png",
            "r/kanban.db-wal",
            "r/attachments/t_1/deeper/a.png",
            "r/logs/t_1/nested.log",
            "r/workspaces/t_1/file",
            "C:/r/kanban.db",
        ] {
            let mut entries = valid.to_vec();
            entries.push((bad, b"x"));
            let (status, text) = refused(&raw(&entries), &limits).await;
            assert_eq!(status, 400, "{bad}: {text}");
        }
        // A symlink member (typeflag '2') after valid ones refuses.
        let mut tar = build_archive(&[
            TarEntrySpec {
                name: "r/manifest.json".to_owned(),
                mode: 0o600,
                mtime: EPOCH,
                is_dir: false,
                data: m.clone(),
            },
            TarEntrySpec {
                name: "r/kanban.db".to_owned(),
                mode: 0o600,
                mtime: EPOCH,
                is_dir: false,
                data: DB.to_vec(),
            },
            TarEntrySpec {
                name: "r/attachments/t_1/link".to_owned(),
                mode: 0o777,
                mtime: EPOCH,
                is_dir: false,
                data: Vec::new(),
            },
        ])
        .expect("build link");
        let link_header = tar
            .chunks(512)
            .position(|block| block.starts_with(b"r/attachments/t_1/link"))
            .expect("link header")
            * 512;
        tar[link_header + 156] = b'2';
        let sum = ustar_checksum(&tar[link_header..link_header + 512]);
        tar[link_header + 148..link_header + 154].copy_from_slice(format!("{sum:06o}").as_bytes());
        let (status, text) = refused(&gzip_bytes(&tar).expect("gzip link"), &limits).await;
        assert_eq!(status, 400, "{text}");

        // --- Manifest, database and metadata requirements.
        type Case<'a> = (Vec<(&'a str, Vec<u8>)>, &'a str);
        let cases: Vec<Case> = vec![
            (vec![("r/kanban.db", DB.to_vec())], "manifest.json"),
            (vec![("r/manifest.json", m.clone())], "kanban.db"),
            (
                vec![
                    ("r/manifest.json", b"{not json".to_vec()),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "manifest.json",
            ),
            (
                vec![
                    ("r/manifest.json", manifest_bytes(&json!(["list"]))),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "manifest.json",
            ),
            (
                vec![
                    (
                        "r/manifest.json",
                        manifest_bytes(&json!({"format": "other", "format_version": 1})),
                    ),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "hermes-kanban-board",
            ),
            (
                vec![
                    (
                        "r/manifest.json",
                        manifest_bytes(
                            &json!({"format": "hermes-kanban-board", "format_version": 2}),
                        ),
                    ),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "format_version",
            ),
            (
                vec![
                    (
                        "r/manifest.json",
                        manifest_bytes(
                            &json!({"format": "hermes-kanban-board", "format_version": "1"}),
                        ),
                    ),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "format_version",
            ),
            (
                vec![
                    (
                        "r/manifest.json",
                        manifest_bytes(
                            &json!({"format": "hermes-kanban-board", "format_version": 1.0}),
                        ),
                    ),
                    ("r/kanban.db", DB.to_vec()),
                ],
                "format_version",
            ),
            (
                vec![
                    ("r/manifest.json", m.clone()),
                    ("r/kanban.db", DB.to_vec()),
                    ("r/board.json", b"[1, 2]".to_vec()),
                ],
                "board.json",
            ),
        ];
        for (entries, needle) in cases {
            let borrowed: Vec<(&str, &[u8])> =
                entries.iter().map(|(n, d)| (*n, d.as_slice())).collect();
            let (status, text) = refused(&raw(&borrowed), &limits).await;
            assert_eq!(status, 400, "{needle}: {text}");
            assert!(text.contains(needle), "{needle}: {text}");
        }

        // --- Encode refuses what decode would refuse.
        for bad in [
            "../evil",
            "attachments/t_1/../x",
            "kanban.db",
            "attachments/t_1",
            "logs/a/b.log",
        ] {
            let mut copy = value.clone();
            copy.files = vec![member(bad, b"x")];
            let (status, text) = failure(encode_board_archive(&copy)).await;
            assert_eq!(status, 400, "{bad}: {text}");
        }
        let mut copy = value.clone();
        copy.root = "a/b".to_owned();
        assert_eq!(failure(encode_board_archive(&copy)).await.0, 400);
        let mut copy = value.clone();
        copy.files.push(copy.files[0].clone());
        assert_eq!(failure(encode_board_archive(&copy)).await.0, 400);
        let mut copy = value.clone();
        copy.manifest["format_version"] = json!(2);
        assert_eq!(failure(encode_board_archive(&copy)).await.0, 400);
        let mut copy = value.clone();
        copy.meta = json!("not an object");
        assert_eq!(failure(encode_board_archive(&copy)).await.0, 400);
        let (status, _) = failure(encode_with_limits(
            &value,
            &ArchiveLimits {
                attachment: 5,
                ..limits
            },
        ))
        .await;
        assert_eq!(status, 413);
    }
}
