//! Repo guard scans, expressed as library functions over a
//! caller-provided directory so CI and tests share one
//! implementation (no shell scripts):
//!
//! - [`scan_port_literals`]: the troll-port guard. Permanent
//!   servers are named only by the `PORT_GATEWAY`,
//!   `PORT_DASHBOARD`, `PORT_TUI_WS`, and `PORT_A2A` environment
//!   variables, and tests bind port 0, so a literal nonzero port
//!   in source or config is a violation. The scan recognizes
//!   host-plus-port literals for the loopback/wildcard hosts and
//!   `port`-keyed numeric assignments; port 0 is allowed. Lines
//!   that are pure comments are skipped. This is a deliberately
//!   narrow lexical scan, not a parser: it flags the shapes
//!   that have actually carried ports in this repo's history.
//! - [`check_license_uniformity`]: every crate under a `crates/`
//!   directory must declare the one expected `license` string
//!   in its `Cargo.toml`.

use std::path::{Path, PathBuf};

use crate::error::CiResult;

/// The one license expression every workspace crate declares.
pub const EXPECTED_LICENSE: &str = "MIT OR Apache-2.0";

/// File extensions scanned for port literals.
pub const PORT_SCANNED_EXTENSIONS: &[&str] = &["rs", "toml", "yml", "yaml", "sh", "service"];

/// One hardcoded-port finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortFinding {
    pub path: PathBuf,
    /// 1-based line number.
    pub line: usize,
    pub literal: String,
    pub line_text: String,
}

/// One license-uniformity finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LicenseFinding {
    /// A crate whose `Cargo.toml` has no `license` key.
    MissingLicense { crate_dir: PathBuf },
    /// A crate declaring a different license than expected.
    Mismatch {
        crate_dir: PathBuf,
        found: String,
        expected: String,
    },
    /// A `Cargo.toml` that could not be read.
    Unreadable { crate_dir: PathBuf, message: String },
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>, violations: &mut Vec<String>) {
    let read_dir = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            violations.push(format!("{}: {}", dir.display(), e));
            return;
        }
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        match entry {
            Ok(e) => paths.push(e.path()),
            Err(e) => violations.push(format!("{}: {}", dir.display(), e)),
        }
    }
    paths.sort();
    for path in paths {
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                violations.push(format!("{}: {}", path.display(), e));
                continue;
            }
        };
        if metadata.file_type().is_symlink() {
            continue;
        }
        if metadata.is_dir() {
            collect_files(&path, out, violations);
        } else {
            out.push(path);
        }
    }
}

/// Parse the digit run starting at `start`, returning its value
/// and end offset when it is a plausible nonzero port.
fn port_value_at(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    let run = &bytes[start..end];
    if run.is_empty() || run.len() > 5 {
        return None;
    }
    let text = std::str::from_utf8(run).ok()?;
    let value: u32 = text.parse().ok()?;
    if value == 0 || value > 65535 {
        return None;
    }
    Some((value, end))
}

/// Find port literals on one line. Host-plus-port forms first,
/// then `port`-keyed assignments. Pure comment lines are
/// skipped by the caller.
fn line_port_literals(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut found: Vec<String> = Vec::new();
    // Host-plus-port: a known host immediately followed by ':' digits.
    for host in ["127.0.0.1:", "0.0.0.0:", "localhost:", "[::1]:"] {
        let mut from = 0usize;
        while let Some(pos) = line[from..].find(host) {
            let start = from + pos + host.len();
            if let Some((_, end)) = port_value_at(bytes, start) {
                found.push(line[start..end].to_owned());
                from = end;
            } else {
                from = start;
            }
        }
    }
    // port-keyed: identifier `port` (any case) then '=', ':', or '('.
    let lower = line.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut from = 0usize;
    while let Some(pos) = lower[from..].find("port") {
        let at = from + pos;
        // Must be a whole identifier, not a substring of a longer name
        // such as an environment-variable name (which carries no digits
        // after a separator anyway, but stay precise).
        let before_ok = at == 0
            || !(lower_bytes[at - 1].is_ascii_alphanumeric() || lower_bytes[at - 1] == b'_');
        let mut idx = at + 4;
        let after_ok = idx >= lower_bytes.len()
            || !(lower_bytes[idx].is_ascii_alphanumeric() || lower_bytes[idx] == b'_');
        if before_ok && after_ok {
            while idx < lower_bytes.len() && (lower_bytes[idx] == b' ' || lower_bytes[idx] == b'\t')
            {
                idx += 1;
            }
            if idx < lower_bytes.len() && matches!(lower_bytes[idx], b'=' | b':' | b'(') {
                let mut vstart = idx + 1;
                while vstart < lower_bytes.len()
                    && (lower_bytes[vstart] == b' ' || lower_bytes[vstart] == b'\t')
                {
                    vstart += 1;
                }
                // For the '(' form a leading '"' starts a port-name
                // string, never digits: port_value_at returns None.
                if let Some((_, end)) = port_value_at(bytes, vstart) {
                    found.push(line[vstart..end].to_owned());
                }
            }
        }
        from = at + 4;
    }
    found.dedup();
    found
}

/// Scan every scannable file under `root` for hardcoded nonzero
/// port literals. Returns findings sorted by path and line.
/// Read failures are returned as an error naming the path.
pub fn scan_port_literals(root: &Path) -> CiResult<Vec<PortFinding>> {
    if !root.is_dir() {
        return Err(crate::error::CiError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("scan root {} is not a directory", root.display()),
        )));
    }
    let mut files: Vec<PathBuf> = Vec::new();
    let mut walk_failures: Vec<String> = Vec::new();
    collect_files(root, &mut files, &mut walk_failures);
    if !walk_failures.is_empty() {
        return Err(crate::error::CiError::Io(std::io::Error::other(
            walk_failures.join("; "),
        )));
    }
    let mut findings: Vec<PortFinding> = Vec::new();
    for path in files {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if !PORT_SCANNED_EXTENSIONS.contains(&ext.as_str()) {
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") || trimmed.starts_with('#') {
                continue;
            }
            for literal in line_port_literals(line) {
                findings.push(PortFinding {
                    path: path.clone(),
                    line: index + 1,
                    literal,
                    line_text: line.trim().to_owned(),
                });
            }
        }
    }
    findings.sort_by(|a, b| a.path.cmp(&b.path).then(a.line.cmp(&b.line)));
    Ok(findings)
}

/// Extract the `license` value from a `Cargo.toml` text by line
/// scan. Returns `None` when no license key is present.
fn parse_license(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(stripped) = trimmed.strip_prefix("license") {
            let rest = stripped.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let value = rest.trim().split('#').next().unwrap_or("").trim();
                let unquoted = value
                    .strip_prefix('"')
                    .and_then(|v| v.strip_suffix('"'))
                    .unwrap_or(value);
                return Some(unquoted.trim().to_owned());
            }
        }
    }
    None
}

/// Check license uniformity over every crate directory under
/// `crates_dir` (each subdirectory holding a `Cargo.toml`).
/// An empty result means every crate declares `expected`.
pub fn check_license_uniformity(
    crates_dir: &Path,
    expected: &str,
) -> CiResult<Vec<LicenseFinding>> {
    if !crates_dir.is_dir() {
        return Err(crate::error::CiError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("crates dir {} is not a directory", crates_dir.display()),
        )));
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(crates_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.join("Cargo.toml").is_file() {
            dirs.push(path);
        }
    }
    dirs.sort();
    let mut findings: Vec<LicenseFinding> = Vec::new();
    for dir in dirs {
        let manifest = dir.join("Cargo.toml");
        match std::fs::read_to_string(&manifest) {
            Ok(text) => match parse_license(&text) {
                None => findings.push(LicenseFinding::MissingLicense { crate_dir: dir }),
                Some(found) => {
                    if found != expected {
                        findings.push(LicenseFinding::Mismatch {
                            crate_dir: dir,
                            found,
                            expected: expected.to_owned(),
                        });
                    }
                }
            },
            Err(e) => findings.push(LicenseFinding::Unreadable {
                crate_dir: dir,
                message: e.to_string(),
            }),
        }
    }
    Ok(findings)
}
