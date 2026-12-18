//! Hand-rolled ustar tar writer/reader subset (no tar crate in this
//! tree — promoting one would need the CODE.md 1.5 vetting record,
//! and the subset needed here is small).
//!
//! Writer: regular files (`0`) and directories (`5`) only. Names up
//! to 100 bytes go in the name field; longer names split into the
//! ustar prefix field (<=155 bytes at a `/`) when possible, else a
//! GNU longname `L` entry (`././@LongLink`). Archives end with two
//! zero blocks and pad to a 10240-byte record (tarfile parity).
//! Files over 8 GiB-1 cannot be octal-encoded and are refused.
//!
//! Reader: verifies every header checksum, accepts octal and
//! base-256 sizes, pax extended headers (`x`, `path=` override —
//! Python's tarfile writes PAX by default) and GNU longnames (`L`).
//! Any other typeflag (hard/sparse links, devices, …) refuses the
//! whole archive, naming the member: a snapshot this build wrote
//! never contains them, and extracting links silently widens the
//! blast radius of a hostile archive.
//!
//! Extraction validates every member name before writing anything:
//! absolute paths, Windows anchors, and `..` components are refused.

use std::path::{Path, PathBuf};

/// Tar block size in bytes.
const BLOCK: usize = 512;
/// Record size archives pad to (tarfile parity).
const RECORD: usize = 10_240;
/// Largest size the 11-digit octal size field can hold (8 GiB-1).
const MAX_OCTAL_SIZE: u64 = 0o777_777_777_777;
/// GNU longname pseudo-entry name.
const GNU_LONGNAME: &str = "././@LongLink";

/// Standard ustar header checksum: byte sum with the checksum
/// field itself counted as spaces.
pub fn ustar_checksum(header: &[u8]) -> u32 {
    header
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if (148..156).contains(&i) {
                u32::from(b' ')
            } else {
                u32::from(*b)
            }
        })
        .sum()
}

fn put_octal(field: &mut [u8], value: u64) {
    let width = field.len();
    // Zero-padded octal, NUL-terminated (last byte stays NUL).
    let text = format!("{:0>width$o}", value, width = width - 1);
    let bytes = text.as_bytes();
    let take = bytes.len().min(width - 1);
    field[..take].copy_from_slice(&bytes[bytes.len() - take..]);
    field[width - 1] = 0;
}

fn get_octal(field: &[u8]) -> Option<u64> {
    if field.first().is_some_and(|b| b & 0x80 != 0) {
        // Base-256 (binary) encoding, big-endian.
        let mut value: u64 = u64::from(field[0] & 0x7f);
        for b in &field[1..] {
            value = value.checked_shl(8)?.checked_add(u64::from(*b))?;
        }
        return Some(value);
    }
    let text = std::str::from_utf8(field).ok()?.trim_matches(['\0', ' ']);
    if text.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(text, 8).ok()
}

fn header_block(
    name_field: &str,
    prefix: &str,
    mode: u32,
    size: u64,
    mtime: i64,
    typeflag: u8,
) -> [u8; BLOCK] {
    let mut h = [0u8; BLOCK];
    h[..name_field.len()].copy_from_slice(name_field.as_bytes());
    put_octal(&mut h[100..108], u64::from(mode & 0o7777));
    put_octal(&mut h[108..116], 0);
    put_octal(&mut h[116..124], 0);
    put_octal(&mut h[124..136], size);
    put_octal(&mut h[136..148], mtime.max(0) as u64);
    h[156] = typeflag;
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    if !prefix.is_empty() {
        h[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    }
    let sum = ustar_checksum(&h);
    let text = format!("{sum:06o}");
    h[148..154].copy_from_slice(text.as_bytes());
    h[154] = 0;
    h[155] = b' ';
    h
}

/// Split a long path into ustar `(prefix, name)` at a `/` boundary
/// (prefix <= 155 bytes, remainder <= 100 bytes). `None` when no
/// split fits — the caller falls back to a GNU longname entry.
fn split_prefix(name: &str) -> Option<(&str, &str)> {
    // Last fitting split wins (longer prefix, shorter remainder).
    let mut best: Option<(&str, &str)> = None;
    for (idx, _) in name.match_indices('/') {
        if idx <= 155 && name.len() - idx - 1 <= 100 && idx > 0 {
            best = Some((&name[..idx], &name[idx + 1..]));
        }
    }
    best
}

/// Width of the ustar name field in bytes.
const NAME_FIELD: usize = 100;

/// The longest prefix of `s` that fits in `max` bytes without
/// splitting a UTF-8 character (the header name field is measured in
/// bytes; truncating by characters overflows it on multibyte names).
fn truncate_to_bytes(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// One entry to write. `name` is `/`-separated, relative.
#[derive(Debug, Clone)]
pub struct TarEntrySpec {
    pub name: String,
    pub mode: u32,
    pub mtime: i64,
    pub is_dir: bool,
    pub data: Vec<u8>,
}

fn write_entry(out: &mut Vec<u8>, e: &TarEntrySpec) -> Result<(), String> {
    if !e.is_dir && e.data.len() as u64 > MAX_OCTAL_SIZE {
        return Err(format!(
            "tar member {} is {} bytes; the ustar size field caps at {MAX_OCTAL_SIZE}",
            e.name,
            e.data.len()
        ));
    }
    let size = if e.is_dir { 0 } else { e.data.len() as u64 };
    let typeflag = if e.is_dir { b'5' } else { b'0' };
    let (name_field, prefix) = if e.name.len() <= 100 {
        (e.name.clone(), String::new())
    } else if let Some((p, n)) = split_prefix(&e.name) {
        (n.to_owned(), p.to_owned())
    } else {
        // GNU longname: data carries the full name, NUL-terminated.
        let mut data = e.name.as_bytes().to_vec();
        data.push(0);
        let lh = header_block(GNU_LONGNAME, "", 0o644, data.len() as u64, e.mtime, b'L');
        out.extend_from_slice(&lh);
        out.extend_from_slice(&data);
        pad_data(out, data.len());
        (
            truncate_to_bytes(&e.name, NAME_FIELD).to_owned(),
            String::new(),
        )
    };
    let header = header_block(&name_field, &prefix, e.mode, size, e.mtime, typeflag);
    out.extend_from_slice(&header);
    if !e.is_dir {
        out.extend_from_slice(&e.data);
        pad_data(out, e.data.len());
    }
    Ok(())
}

fn pad_data(out: &mut Vec<u8>, len: usize) {
    let rem = len % BLOCK;
    if rem != 0 {
        out.resize(out.len() + (BLOCK - rem), 0);
    }
}

/// Build a complete archive (entries in order, two trailing zero
/// blocks, padded to a [`RECORD`] multiple).
pub fn build_archive(entries: &[TarEntrySpec]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for e in entries {
        write_entry(&mut out, e)?;
    }
    out.resize(out.len() + 2 * BLOCK, 0);
    let rem = out.len() % RECORD;
    if rem != 0 {
        out.resize(out.len() + (RECORD - rem), 0);
    }
    Ok(out)
}

/// Gzip header MTIME for deterministic snapshots: identical tar
/// bytes compress to identical gzip bytes (upstream Python writes
/// wall-clock mtimes; determinism here is a deliberate, harmless
/// deviation — readers ignore MTIME).
pub const GZIP_MTIME_EPOCH: u32 = 0;
/// First two bytes of every gzip stream (RFC 1952 ID1/ID2).
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Gzip-wrap `data` as a single-member gzip stream (flate2 default
/// compression = level 6, matching Python `compresslevel=6`).
pub fn gzip_bytes(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let mut encoder = flate2::GzBuilder::new()
        .mtime(GZIP_MTIME_EPOCH)
        .write(Vec::new(), flate2::Compression::default());
    encoder
        .write_all(data)
        .map_err(|e| format!("gzip compression failed: {e}"))?;
    encoder
        .finish()
        .map_err(|e| format!("gzip compression failed: {e}"))
}

/// Return the plain tar bytes for `data`: gunzipped when the gzip
/// magic is present, passed through otherwise (legacy plain
/// `.tar`). Corrupt gzip is an error naming the corruption — never
/// a silent fallback to plain parsing.
pub fn maybe_gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    if data.len() < GZIP_MAGIC.len() || data[..2] != GZIP_MAGIC {
        return Ok(data.to_vec());
    }
    let mut decoder = flate2::read::GzDecoder::new(data);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|e| format!("gzip snapshot corrupt: {e}"))?;
    Ok(out)
}

/// Why a bounded gunzip refused its input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundedGunzipError {
    /// The decompressed output (or the plain input passed through)
    /// would exceed `limit` bytes.
    TooLarge { limit: usize },
    /// The gzip stream is corrupt or truncated.
    Corrupt(String),
}

impl std::fmt::Display for BoundedGunzipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { limit } => {
                write!(f, "archive expands past the {limit}-byte limit")
            }
            Self::Corrupt(reason) => write!(f, "gzip archive corrupt: {reason}"),
        }
    }
}

impl std::error::Error for BoundedGunzipError {}

/// [`maybe_gunzip`] with an output cap, and a typed error so a caller
/// can tell an oversized archive from a corrupt one.
///
/// The decoder reads at most `limit + 1` bytes: one byte past the cap
/// proves the stream is too large without inflating the rest (a gzip
/// bomb never expands further than that). Plain (non-gzip) input
/// longer than `limit` is refused the same way, so the cap holds
/// whichever path the bytes take.
pub fn maybe_gunzip_limited(data: &[u8], limit: usize) -> Result<Vec<u8>, BoundedGunzipError> {
    use std::io::Read;
    if data.len() < GZIP_MAGIC.len() || data[..2] != GZIP_MAGIC {
        if data.len() > limit {
            return Err(BoundedGunzipError::TooLarge { limit });
        }
        return Ok(data.to_vec());
    }
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut decoder = flate2::read::GzDecoder::new(data).take(cap);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|e| BoundedGunzipError::Corrupt(e.to_string()))?;
    if out.len() > limit {
        return Err(BoundedGunzipError::TooLarge { limit });
    }
    Ok(out)
}

/// Bounded [`maybe_gunzip`]: at most `limit` output bytes, for gzip
/// and plain input alike; the error names the cause. Callers that
/// must distinguish "too large" from "corrupt" use
/// [`maybe_gunzip_limited`].
pub fn maybe_gunzip_bounded(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    maybe_gunzip_limited(data, limit).map_err(|e| e.to_string())
}

/// Walk `root` (sorted, relative `/` names) into an archive.
/// `skip` receives each relative path; skipped dirs are not
/// descended. Symlinks are skipped (documented divergence: a
/// snapshot must never smuggle link targets out of the tree).
pub fn archive_tree(root: &Path, skip: &dyn Fn(&Path) -> bool) -> Result<Vec<u8>, String> {
    // `path` is only consulted on Unix (mode/mtime lookup).
    #[cfg_attr(not(unix), allow(unused_variables))]
    fn meta_mode_mtime(path: &Path) -> (u32, i64) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(m) = std::fs::metadata(path) {
                let mtime = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                return (m.mode() & 0o777, mtime);
            }
        }
        (0o644, 0)
    }
    fn walk(
        root: &Path,
        dir: &Path,
        skip: &dyn Fn(&Path) -> bool,
        out: &mut Vec<TarEntrySpec>,
    ) -> Result<(), String> {
        let mut children: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read dir {}: {e}", dir.display()))?;
        for ent in rd {
            let ent = ent.map_err(|e| e.to_string())?;
            children.push(ent.path());
        }
        children.sort();
        for path in children {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| e.to_string())?
                .to_path_buf();
            if skip(&rel) {
                continue;
            }
            let md = std::fs::symlink_metadata(&path)
                .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
            let rel_name = rel.to_string_lossy().replace('\\', "/");
            let (mode, mtime) = meta_mode_mtime(&path);
            if md.file_type().is_symlink() {
                continue;
            } else if md.is_dir() {
                out.push(TarEntrySpec {
                    name: format!("{rel_name}/"),
                    mode: if mode == 0 { 0o755 } else { mode },
                    mtime,
                    is_dir: true,
                    data: Vec::new(),
                });
                walk(root, &path, skip, out)?;
            } else if md.is_file() {
                let data = std::fs::read(&path)
                    .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                out.push(TarEntrySpec {
                    name: rel_name,
                    mode: if mode == 0 { 0o644 } else { mode },
                    mtime,
                    is_dir: false,
                    data,
                });
            }
        }
        Ok(())
    }
    let mut entries = Vec::new();
    walk(root, root, skip, &mut entries)?;
    build_archive(&entries)
}

/// One parsed archive member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TarMember {
    pub name: String,
    pub is_dir: bool,
    pub mode: u32,
    pub mtime: i64,
    pub data: Vec<u8>,
}

fn field_str(field: &[u8]) -> String {
    let end = field.iter().position(|b| *b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// Pax `x` data: `len key=value\n` records; returns `path=` when set.
fn pax_path(data: &[u8]) -> Option<String> {
    let mut rest = data;
    while !rest.is_empty() {
        let sp = rest.iter().position(|b| *b == b' ')?;
        let len: usize = std::str::from_utf8(&rest[..sp]).ok()?.parse().ok()?;
        if len == 0 || len > rest.len() {
            return None;
        }
        let record = &rest[sp + 1..len];
        let record = record.strip_suffix(b"\n").unwrap_or(record);
        if let Some(value) = record.strip_prefix(b"path=") {
            return Some(String::from_utf8_lossy(value).into_owned());
        }
        rest = &rest[len..];
    }
    None
}

/// Parse and checksum-verify a whole archive. Refuses corrupt
/// headers and any member type outside files/dirs (after `x`/`g`/
/// `L` resolution), naming the member.
pub fn parse_archive(bytes: &[u8]) -> Result<Vec<TarMember>, String> {
    let mut members = Vec::new();
    let mut offset = 0usize;
    let mut pax_override: Option<String> = None;
    let mut longname: Option<String> = None;
    while offset + BLOCK <= bytes.len() {
        let header = &bytes[offset..offset + BLOCK];
        if header.iter().all(|b| *b == 0) {
            break;
        }
        let stored = get_octal(&header[148..156])
            .ok_or_else(|| format!("corrupt tar header at offset {offset}: bad checksum field"))?;
        if stored != u64::from(ustar_checksum(header)) {
            return Err(format!(
                "corrupt tar archive: header checksum mismatch at offset {offset}"
            ));
        }
        let size = get_octal(&header[124..136])
            .ok_or_else(|| format!("corrupt tar header at offset {offset}: bad size field"))?
            as usize;
        let mode = get_octal(&header[100..108]).unwrap_or(0) as u32;
        let mtime = get_octal(&header[136..148]).unwrap_or(0) as i64;
        let typeflag = header[156];
        let data_start = offset + BLOCK;
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| "tar member size overflow".to_string())?;
        if data_end > bytes.len() {
            return Err(format!(
                "truncated tar archive: member at offset {offset} needs {size} data bytes"
            ));
        }
        let data = &bytes[data_start..data_end];
        let raw_name = field_str(&header[0..100]);
        let prefix = field_str(&header[345..500]);
        let joined = if prefix.is_empty() {
            raw_name.clone()
        } else {
            format!("{prefix}/{raw_name}")
        };
        match typeflag {
            b'0' | 0 => {
                let name = longname
                    .take()
                    .or_else(|| pax_override.take())
                    .unwrap_or(joined);
                members.push(TarMember {
                    name,
                    is_dir: false,
                    mode,
                    mtime,
                    data: data.to_vec(),
                });
            }
            b'5' => {
                let name = longname
                    .take()
                    .or_else(|| pax_override.take())
                    .unwrap_or(joined);
                members.push(TarMember {
                    name,
                    is_dir: true,
                    mode,
                    mtime,
                    data: Vec::new(),
                });
            }
            b'x' => pax_override = pax_path(data),
            b'g' => {}
            b'L' => {
                let end = data.iter().position(|b| *b == 0).unwrap_or(data.len());
                longname = Some(String::from_utf8_lossy(&data[..end]).into_owned());
            }
            other => {
                return Err(format!(
                    "refusing tar member {joined:?} with typeflag {:?}: only regular files and directories are extracted",
                    (other as char).to_string()
                ));
            }
        }
        offset = data_start + size.div_ceil(BLOCK) * BLOCK;
    }
    Ok(members)
}

/// Safety gate for one member name (checked for every member
/// before any extraction write): non-empty, relative, no Windows
/// anchor, no `..` component.
pub fn validate_member_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("refusing tar member with an empty name".to_owned());
    }
    let bytes = name.as_bytes();
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return Err(format!("refusing absolute tar member name {name:?}"));
    }
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(format!(
            "refusing tar member name with a drive anchor {name:?}"
        ));
    }
    if name.split('/').any(|c| c == "..") {
        return Err(format!(
            "refusing tar member name with a '..' component {name:?}"
        ));
    }
    Ok(())
}

/// Parse, validate ALL member names, then extract under `dest`.
/// Returns the number of members written. A validation failure
/// writes nothing.
pub fn extract_archive(bytes: &[u8], dest: &Path) -> Result<usize, String> {
    let members = parse_archive(bytes)?;
    for m in &members {
        validate_member_name(&m.name)?;
    }
    std::fs::create_dir_all(dest).map_err(|e| format!("cannot create {}: {e}", dest.display()))?;
    let mut written = 0usize;
    for m in &members {
        let rel = m.name.trim_end_matches('/');
        if rel.is_empty() {
            continue;
        }
        let target = dest.join(rel);
        if m.is_dir {
            std::fs::create_dir_all(&target)
                .map_err(|e| format!("cannot create dir {}: {e}", target.display()))?;
        } else {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create dir {}: {e}", parent.display()))?;
            }
            std::fs::write(&target, &m.data)
                .map_err(|e| format!("cannot write {}: {e}", target.display()))?;
        }
        written += 1;
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, data: &[u8]) -> TarEntrySpec {
        TarEntrySpec {
            name: name.to_owned(),
            mode: 0o644,
            mtime: 1_700_000_000,
            is_dir: false,
            data: data.to_vec(),
        }
    }

    #[test]
    fn round_trip_nested_empty_and_long_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::create_dir_all(root.join("a/b/c")).expect("dirs");
        std::fs::write(root.join("a/b/c/deep.txt"), b"deep").expect("deep");
        std::fs::write(root.join("empty.txt"), b"").expect("empty");
        std::fs::write(root.join("a/top.md"), b"# top\n").expect("top");
        // 120-char path: fits the prefix split.
        let long120 = format!("{}/{}", "d".repeat(60), "f".repeat(59));
        assert_eq!(long120.len(), 120);
        std::fs::create_dir_all(root.join("d".repeat(60))).expect("long dir");
        std::fs::write(root.join(&long120), b"long120").expect("long120");
        // 313-char nested path (components filesystem-legal): no
        // ustar prefix split fits, so only GNU longname works.
        let long260 = format!(
            "{}/{}/{}/{}",
            "a".repeat(90),
            "b".repeat(90),
            "c".repeat(90),
            "f".repeat(40)
        );
        assert!(long260.len() > 260);
        std::fs::create_dir_all(root.join(format!(
            "{}/{}/{}",
            "a".repeat(90),
            "b".repeat(90),
            "c".repeat(90)
        )))
        .expect("long dirs");
        std::fs::write(root.join(&long260), b"long260").expect("long260");

        let bytes = archive_tree(root, &|_| false).expect("archive");
        let members = parse_archive(&bytes).expect("parse");
        let names: Vec<&str> = members
            .iter()
            .map(|m| m.name.trim_end_matches('/'))
            .collect();
        assert!(names.contains(&"a/b/c/deep.txt"), "{names:?}");
        assert!(names.contains(&"empty.txt"), "{names:?}");
        assert!(names.contains(&long120.as_str()), "{names:?}");
        assert!(names.contains(&long260.as_str()), "{names:?}");

        let out = dir.path().join("extracted");
        let n = extract_archive(&bytes, &out).expect("extract");
        assert_eq!(n, members.len());
        assert_eq!(
            std::fs::read(out.join("a/b/c/deep.txt")).expect("deep back"),
            b"deep"
        );
        assert_eq!(
            std::fs::read(out.join("empty.txt")).expect("empty back"),
            b""
        );
        assert_eq!(
            std::fs::read(out.join(&long120)).expect("long120 back"),
            b"long120"
        );
        assert_eq!(
            std::fs::read(out.join(&long260)).expect("long260 back"),
            b"long260"
        );
    }

    #[test]
    fn checksum_and_traversal_refusals() {
        // Corrupt a header byte: checksum verification refuses.
        let mut bytes = build_archive(&[spec("ok.txt", b"data")]).expect("build");
        bytes[10] ^= 0xFF;
        assert!(parse_archive(&bytes).is_err(), "corrupt header must refuse");

        // Traversal / absolute names: extract validates before writing.
        let dir = tempfile::tempdir().expect("tempdir");
        for evil in ["../evil.txt", "/abs.txt", "a/../../evil.txt", "C:/evil.txt"] {
            let arch = build_archive(&[spec(evil, b"x")]).expect("build evil");
            let dest = dir.path().join("out");
            let err = extract_archive(&arch, &dest).expect_err("must refuse");
            assert!(err.contains("refusing"), "{evil}: {err}");
            assert!(!dir.path().join("evil.txt").exists());
            assert!(!dest.join("evil.txt").exists());
        }
        // Checksum fn sanity: header with our checksum verifies.
        let good = build_archive(&[spec("ok.txt", b"data")]).expect("build");
        let stored = get_octal(&good[148..156]).expect("octal");
        assert_eq!(stored, u64::from(ustar_checksum(&good[..512])));
    }

    #[test]
    fn pax_path_override_reads() {
        // Hand-build a pax 'x' header + file (Python tarfile shape).
        let mut out = Vec::new();
        let pax_data = {
            let kv = format!("path={}\n", "p".repeat(130));
            let total = kv.len() + 2; // len digits + space
            let mut rec = format!("{total} {kv}");
            // Recompute with the real length prefix width.
            let len = rec.len();
            rec = format!("{len} {kv}");
            assert_eq!(rec.len(), len);
            rec.into_bytes()
        };
        let xh = header_block("paxhdr", "", 0o644, pax_data.len() as u64, 0, b'x');
        out.extend_from_slice(&xh);
        out.extend_from_slice(&pax_data);
        pad_data(&mut out, pax_data.len());
        let fh = header_block("truncated-name", "", 0o644, 3, 0, b'0');
        out.extend_from_slice(&fh);
        out.extend_from_slice(b"abc");
        pad_data(&mut out, 3);
        out.resize(out.len() + 2 * BLOCK, 0);
        let members = parse_archive(&out).expect("pax parse");
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name, "p".repeat(130));
        assert_eq!(members[0].data, b"abc");
    }

    #[test]
    fn long_multibyte_name_round_trips_through_gnu_longname() {
        // 150 two-byte characters: 300 bytes, no '/' so no ustar
        // prefix split fits, and the first 100 *characters* are 200
        // bytes — wider than the 100-byte header name field.
        let name = format!("dir/{}", "é".repeat(150));
        let bytes = build_archive(&[spec(&name, b"payload")]).expect("build");
        let members = parse_archive(&bytes).expect("parse");
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name, name);
        assert_eq!(members[0].data, b"payload");
        // The real header follows the `L` header and its one data
        // block. Its name field holds a whole-character prefix and
        // nothing spills into the fields after it (linkname, prefix).
        let header = &bytes[2 * BLOCK..3 * BLOCK];
        let field = field_str(&header[..NAME_FIELD]);
        assert!(name.starts_with(&field), "{field:?}");
        assert!(
            header[157..257].iter().all(|b| *b == 0),
            "linkname must stay empty"
        );
        assert!(
            header[345..500].iter().all(|b| *b == 0),
            "prefix must stay empty"
        );
        assert_eq!(truncate_to_bytes("aé", 2), "a");
        assert_eq!(truncate_to_bytes("abc", 100), "abc");
    }

    #[test]
    fn bounded_gunzip_caps_gzip_and_plain_input() {
        let data = vec![b'z'; 4096];
        let gz = gzip_bytes(&data).expect("gzip");
        assert_eq!(maybe_gunzip_limited(&gz, 4096).expect("at limit"), data);
        assert_eq!(
            maybe_gunzip_limited(&gz, 4095),
            Err(BoundedGunzipError::TooLarge { limit: 4095 })
        );
        assert_eq!(maybe_gunzip_limited(&data, 4096).expect("plain"), data);
        assert_eq!(
            maybe_gunzip_limited(&data, 10),
            Err(BoundedGunzipError::TooLarge { limit: 10 })
        );
        assert!(matches!(
            maybe_gunzip_limited(&gz[..gz.len() / 2], 1 << 20),
            Err(BoundedGunzipError::Corrupt(_))
        ));
        let err = maybe_gunzip_bounded(&gz, 100).expect_err("over limit");
        assert!(err.contains("100-byte limit"), "{err}");
        // usize::MAX must not overflow the limit+1 read.
        assert_eq!(maybe_gunzip_limited(&gz, usize::MAX).expect("max"), data);
    }

    #[test]
    fn gzip_round_trip_determinism_and_plain_passthrough() {
        let plain = build_archive(&[spec("a.txt", b"hello gzip world")]).expect("build");
        let gz1 = gzip_bytes(&plain).expect("gzip 1");
        let gz2 = gzip_bytes(&plain).expect("gzip 2");
        assert_eq!(gz1[..2], GZIP_MAGIC);
        assert_eq!(gz1, gz2, "mtime=0 must be deterministic");
        assert_eq!(maybe_gunzip(&gz1).expect("gunzip"), plain);
        // Legacy plain tar passes through untouched.
        assert_eq!(maybe_gunzip(&plain).expect("passthrough"), plain);
        // Truncated gzip refuses, never falls back to plain.
        let truncated = &gz1[..gz1.len() / 2];
        let err = maybe_gunzip(truncated).expect_err("truncated gzip must refuse");
        assert!(err.contains("gzip snapshot corrupt"), "{err}");
        // Empty input passes through (empty snapshot edge).
        assert_eq!(maybe_gunzip(&[]).expect("empty"), Vec::<u8>::new());
    }
}
