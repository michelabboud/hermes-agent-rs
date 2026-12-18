//! Native bundle verification: proves that a staged directory is
//! exactly one native Hermes release for one target, before
//! anything activates it.
//!
//! A native bundle holds exactly these files and nothing else:
//!
//! | Path | Notes |
//! |---|---|
//! | `bin/hermes-agent[.exe]` | executable on Unix targets |
//! | `bin/hermes-launcher[.exe]` | executable on Unix targets |
//! | `lib/.keep` | keeps `lib/` present |
//! | `share/LICENSE` | |
//! | `share/release.json` | `{"schema":1,"version":"0.19.37","target":"x86_64-unknown-linux-gnu"}` |
//! | `share/manifest.json` | a [`BundleManifest`] listing every file above except itself |
//!
//! Windows targets carry `.exe` on both binaries. The only
//! directories are `bin`, `lib` and `share`. Verification refuses
//! symlinks, hard links, sockets, devices and FIFOs; any extra or
//! missing file or directory; a manifest that names anything but the
//! expected set (itself included); size or sha256 drift; release
//! metadata of the wrong schema, version grammar, target or
//! requested version; and, on Unix targets verified on a Unix host,
//! a binary without its execute bit or a manifest whose execute flag
//! disagrees with the file's mode.
//!
//! Nothing here ever executes a staged binary: identity comes only
//! from `share/release.json`, and that file's bytes are bound to the
//! manifest's hash before the metadata is returned.

use crate::error::{InstallerError, InstallerResult};
use crate::extract::check_entry_size;
use crate::manifest::{BundleManifest, ManifestFile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::Path;

/// The only `share/release.json` schema this verifier accepts.
pub const RELEASE_SCHEMA: u32 = 1;
/// Bundle-relative path of the release metadata.
pub const RELEASE_METADATA_PATH: &str = "share/release.json";
/// Bundle-relative path of the file manifest.
pub const MANIFEST_PATH: &str = "share/manifest.json";
/// The only directories a native bundle may contain.
pub const NATIVE_DIRS: [&str; 3] = ["bin", "lib", "share"];
/// Binary stems; Windows targets append `.exe` to both.
pub const NATIVE_BINARIES: [&str; 2] = ["bin/hermes-agent", "bin/hermes-launcher"];
/// Non-binary files every native bundle carries.
pub const NATIVE_SUPPORT_FILES: [&str; 4] = [
    "lib/.keep",
    "share/LICENSE",
    RELEASE_METADATA_PATH,
    MANIFEST_PATH,
];

/// Release metadata is a three-field JSON object; anything near this
/// size is hostile, not metadata.
const MAX_RELEASE_METADATA_BYTES: u64 = 64 * 1024;
/// A six-file manifest renders to well under a kilobyte per entry.
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
/// Longest accepted target triple (real triples are under 64).
const MAX_TARGET_LEN: usize = 128;
/// Streaming hash buffer.
const HASH_BUF_BYTES: usize = 64 * 1024;

/// Parsed `share/release.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseMeta {
    /// Metadata schema; must equal [`RELEASE_SCHEMA`].
    pub schema: u32,
    /// Release version; see [`valid_release_version`].
    pub version: String,
    /// Rust target triple the binaries were built for.
    pub target: String,
}

/// True iff `version` is exactly three `.`-separated decimal `u64`
/// components with no sign, no whitespace, no prerelease or build
/// suffix, and no leading zero except a lone `0`.
pub fn valid_release_version(version: &str) -> bool {
    let mut count = 0usize;
    for part in version.split('.') {
        count += 1;
        let digits_only = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        let no_leading_zero = part.len() == 1 || !part.starts_with('0');
        if !(digits_only && no_leading_zero && part.parse::<u64>().is_ok()) {
            return false;
        }
    }
    count == 3
}

/// True iff `target` names a Windows triple (`*-windows-*`).
pub fn target_is_windows(target: &str) -> bool {
    target.split('-').any(|part| part == "windows")
}

/// The exact bundle-relative file set a native bundle for `target`
/// must contain, manifest included.
pub fn native_file_set(target: &str) -> BTreeSet<String> {
    let exe = if target_is_windows(target) {
        ".exe"
    } else {
        ""
    };
    NATIVE_BINARIES
        .iter()
        .map(|stem| format!("{stem}{exe}"))
        .chain(NATIVE_SUPPORT_FILES.iter().map(|p| (*p).to_owned()))
        .collect()
}

/// A target triple: ASCII alphanumerics, `_` and `.` in at least two
/// non-empty `-`-separated components.
fn valid_target(target: &str) -> bool {
    !target.is_empty()
        && target.len() <= MAX_TARGET_LEN
        && target
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        && target.split('-').count() >= 2
        && target.split('-').all(|part| !part.is_empty())
}

fn refuse(reason: impl Into<String>) -> InstallerError {
    InstallerError::InvalidBundle(format!("native bundle: {}", reason.into()))
}

/// Verify the staged native bundle at `root` for `target`, and, when
/// `expected_version` is given, for exactly that release. Returns the
/// verified release metadata. Never executes anything in the bundle.
///
/// Order: arguments, tree shape (exact file and directory set,
/// ordinary entries only), release metadata (schema, version,
/// target, requested version), manifest (exact listing), then every
/// listed file's type, size, hash and mode — so a wrong target or
/// version refuses before any file is hashed.
pub fn verify_native_bundle(
    root: &Path,
    expected_version: Option<&str>,
    target: &str,
) -> InstallerResult<ReleaseMeta> {
    if !valid_target(target) {
        return Err(InstallerError::InvalidPlan(format!(
            "target {target:?} is not a target triple"
        )));
    }
    if let Some(version) = expected_version
        && !valid_release_version(version)
    {
        return Err(InstallerError::InvalidPlan(format!(
            "requested version {version:?} is not MAJOR.MINOR.PATCH"
        )));
    }
    let expected = native_file_set(target);

    check_tree_shape(root, &expected)?;

    let release_bytes = read_capped(root, RELEASE_METADATA_PATH, MAX_RELEASE_METADATA_BYTES)?;
    let meta: ReleaseMeta = serde_json::from_slice(&release_bytes)
        .map_err(|e| refuse(format!("{RELEASE_METADATA_PATH} is malformed: {e}")))?;
    check_release_meta(&meta, expected_version, target)?;

    let manifest_bytes = read_capped(root, MANIFEST_PATH, MAX_MANIFEST_BYTES)?;
    let manifest_text = std::str::from_utf8(&manifest_bytes)
        .map_err(|e| InstallerError::Manifest(format!("{MANIFEST_PATH} is not UTF-8: {e}")))?;
    let manifest = BundleManifest::parse_json(manifest_text)?;
    check_manifest_listing(&manifest, &expected)?;

    let mut total = 0u64;
    for file in &manifest.files {
        verify_entry(root, file, target, &mut total)?;
    }

    // Bind the metadata actually parsed above to the manifest: the
    // on-disk check proves the file, this proves the bytes we read.
    let release_entry = manifest
        .files
        .iter()
        .find(|f| f.path == RELEASE_METADATA_PATH)
        .ok_or_else(|| {
            InstallerError::Manifest(format!("manifest does not list {RELEASE_METADATA_PATH}"))
        })?;
    if release_bytes.len() as u64 != release_entry.size
        || !hex_of(&Sha256::digest(&release_bytes)).eq_ignore_ascii_case(&release_entry.sha256)
    {
        return Err(refuse(format!(
            "{RELEASE_METADATA_PATH} changed while it was being verified"
        )));
    }
    Ok(meta)
}

/// Walk `root` without following links: only the native directories,
/// only regular files from `expected`, nothing missing. Stops at the
/// first unexpected entry, so a hostile tree cannot make the walk
/// long.
fn check_tree_shape(root: &Path, expected: &BTreeSet<String>) -> InstallerResult<()> {
    let root_meta = fs::symlink_metadata(root).map_err(InstallerError::Io)?;
    if !root_meta.file_type().is_dir() {
        return Err(refuse(format!(
            "root {root:?} is not a directory (symlinks are refused)"
        )));
    }
    let mut found: BTreeSet<String> = BTreeSet::new();
    let mut pending: Vec<(std::path::PathBuf, String)> = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, prefix)) = pending.pop() {
        for entry in fs::read_dir(&dir).map_err(InstallerError::Io)? {
            let entry = entry.map_err(InstallerError::Io)?;
            let os_name = entry.file_name();
            let name = os_name
                .to_str()
                .ok_or_else(|| refuse(format!("non-UTF-8 entry name {os_name:?}")))?;
            let rel = if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            };
            // `DirEntry::file_type` does not follow symlinks.
            let file_type = entry.file_type().map_err(InstallerError::Io)?;
            if file_type.is_dir() {
                if !prefix.is_empty() || !NATIVE_DIRS.contains(&name) {
                    return Err(refuse(format!("unexpected directory {rel:?}")));
                }
                pending.push((entry.path(), rel));
            } else if file_type.is_file() {
                if !expected.contains(&rel) {
                    return Err(refuse(format!("unexpected file {rel:?}")));
                }
                found.insert(rel);
            } else if file_type.is_symlink() {
                return Err(refuse(format!("symlink {rel:?} is not allowed")));
            } else {
                return Err(refuse(format!(
                    "{rel:?} is not a regular file or directory"
                )));
            }
        }
    }
    if let Some(missing) = expected.difference(&found).next() {
        return Err(refuse(format!("missing required file {missing:?}")));
    }
    Ok(())
}

fn check_release_meta(
    meta: &ReleaseMeta,
    expected_version: Option<&str>,
    target: &str,
) -> InstallerResult<()> {
    if meta.schema != RELEASE_SCHEMA {
        return Err(refuse(format!(
            "release schema {} is unsupported (expected {RELEASE_SCHEMA})",
            meta.schema
        )));
    }
    if !valid_release_version(&meta.version) {
        return Err(refuse(format!(
            "release version {:?} is not MAJOR.MINOR.PATCH",
            meta.version
        )));
    }
    if meta.target != target {
        return Err(refuse(format!(
            "release target {:?} does not match expected target {target:?}",
            meta.target
        )));
    }
    if let Some(version) = expected_version
        && meta.version != version
    {
        return Err(refuse(format!(
            "release version {:?} does not match requested version {version:?}",
            meta.version
        )));
    }
    Ok(())
}

/// The manifest lists every expected file except itself, and nothing
/// else. Compared against the explicit expected set, so the
/// manifest's own absence is the contract rather than a gap.
fn check_manifest_listing(
    manifest: &BundleManifest,
    expected: &BTreeSet<String>,
) -> InstallerResult<()> {
    let listed: BTreeSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    if listed.contains(MANIFEST_PATH) {
        return Err(InstallerError::Manifest(format!(
            "manifest must not list itself ({MANIFEST_PATH})"
        )));
    }
    let want: BTreeSet<&str> = expected
        .iter()
        .map(String::as_str)
        .filter(|p| *p != MANIFEST_PATH)
        .collect();
    if let Some(extra) = listed.difference(&want).next() {
        return Err(InstallerError::Manifest(format!(
            "manifest lists {extra:?}, which is not part of a native bundle"
        )));
    }
    if let Some(missing) = want.difference(&listed).next() {
        return Err(InstallerError::Manifest(format!(
            "manifest does not list required file {missing:?}"
        )));
    }
    Ok(())
}

/// One listed file: ordinary, unshared, the manifest's size and
/// hash, and the right execute mode.
fn verify_entry(
    root: &Path,
    file: &ManifestFile,
    target: &str,
    total: &mut u64,
) -> InstallerResult<()> {
    let path = root.join(&file.path);
    let link_meta = fs::symlink_metadata(&path).map_err(InstallerError::Io)?;
    if !link_meta.file_type().is_file() {
        return Err(refuse(format!("{} is not a regular file", file.path)));
    }
    *total = check_entry_size(&file.path, file.size, *total)?;
    if link_meta.len() != file.size {
        return Err(refuse(format!(
            "{} is {} bytes, manifest says {}",
            file.path,
            link_meta.len(),
            file.size
        )));
    }
    let mut handle = fs::File::open(&path).map_err(InstallerError::Io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let open_meta = handle.metadata().map_err(InstallerError::Io)?;
        if (open_meta.dev(), open_meta.ino()) != (link_meta.dev(), link_meta.ino()) {
            return Err(refuse(format!(
                "{} was replaced during verification",
                file.path
            )));
        }
        if link_meta.nlink() != 1 {
            return Err(refuse(format!(
                "{} has {} hard links; bundle files must not be shared",
                file.path,
                link_meta.nlink()
            )));
        }
        if !target_is_windows(target) {
            let mode = link_meta.mode();
            let is_binary = NATIVE_BINARIES.contains(&file.path.as_str());
            if is_binary && mode & 0o100 == 0 {
                return Err(refuse(format!(
                    "{} is not executable (mode {:o})",
                    file.path,
                    mode & 0o7777
                )));
            }
            if file.executable != (mode & 0o111 != 0) {
                return Err(refuse(format!(
                    "{} execute mode {:o} disagrees with the manifest",
                    file.path,
                    mode & 0o7777
                )));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = target;

    let (read, digest) = hash_capped(&mut handle, file.size)?;
    if read != file.size {
        return Err(refuse(format!(
            "{} yielded {read} bytes, manifest says {}",
            file.path, file.size
        )));
    }
    if !digest.eq_ignore_ascii_case(&file.sha256) {
        return Err(refuse(format!(
            "{} sha256 {digest} does not match manifest {}",
            file.path, file.sha256
        )));
    }
    Ok(())
}

/// Hash at most `expected + 1` bytes so a file that grows mid-read
/// cannot stall verification; returns (bytes read, lowercase hex).
fn hash_capped<R: Read>(reader: &mut R, expected: u64) -> InstallerResult<(u64, String)> {
    let mut limited = reader.take(expected.saturating_add(1));
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF_BYTES];
    let mut read = 0u64;
    loop {
        let n = limited.read(&mut buf).map_err(InstallerError::Io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read += n as u64;
    }
    Ok((read, hex_of(&hasher.finalize())))
}

/// Read a small bundle file whole, refusing anything over `cap`.
fn read_capped(root: &Path, rel: &str, cap: u64) -> InstallerResult<Vec<u8>> {
    let file = fs::File::open(root.join(rel)).map_err(InstallerError::Io)?;
    let mut bytes = Vec::new();
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(InstallerError::Io)?;
    if bytes.len() as u64 > cap {
        return Err(refuse(format!("{rel} exceeds {cap} bytes")));
    }
    Ok(bytes)
}

fn hex_of(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::InstallerError;
    use crate::manifest::build_manifest;
    use std::fs;
    use std::path::Path;

    const LINUX: &str = "x86_64-unknown-linux-gnu";
    const WINDOWS: &str = "x86_64-pc-windows-msvc";
    const VERSION: &str = "0.19.37";

    fn write(root: &Path, rel: &str, bytes: &[u8]) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(&path, bytes).expect("write");
    }

    #[cfg(unix)]
    fn chmod(root: &Path, rel: &str, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(root.join(rel), fs::Permissions::from_mode(mode)).expect("chmod");
    }

    fn release_json(schema: u32, version: &str, target: &str) -> String {
        format!("{{\"schema\":{schema},\"version\":\"{version}\",\"target\":\"{target}\"}}")
    }

    /// Write `share/manifest.json` over every file currently in the
    /// tree except the manifest itself.
    fn write_manifest(root: &Path) {
        let existing = root.join("share/manifest.json");
        if existing.exists() {
            fs::remove_file(&existing).expect("remove old manifest");
        }
        let manifest = build_manifest(root).expect("build manifest");
        write(
            root,
            "share/manifest.json",
            manifest.render_json().expect("render").as_bytes(),
        );
    }

    /// A complete, valid native bundle for `target`.
    fn good_bundle(root: &Path, target: &str, release: &str) {
        let exe = if target.contains("windows") {
            ".exe"
        } else {
            ""
        };
        write(
            root,
            &format!("bin/hermes-agent{exe}"),
            b"\x7fELF agent binary",
        );
        write(
            root,
            &format!("bin/hermes-launcher{exe}"),
            b"\x7fELF launcher binary",
        );
        #[cfg(unix)]
        {
            chmod(root, &format!("bin/hermes-agent{exe}"), 0o755);
            chmod(root, &format!("bin/hermes-launcher{exe}"), 0o755);
        }
        write(root, "lib/.keep", b"");
        write(root, "share/LICENSE", b"MIT OR Apache-2.0\n");
        write(root, "share/release.json", release.as_bytes());
        write_manifest(root);
    }

    fn linux_bundle() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        good_bundle(dir.path(), LINUX, &release_json(1, VERSION, LINUX));
        dir
    }

    /// Assert a refusal whose message carries `reason`, so each case
    /// proves the check it targets rather than any earlier one.
    fn refused(root: &Path, expected_version: Option<&str>, target: &str, reason: &str) {
        match verify_native_bundle(root, expected_version, target) {
            Err(err @ (InstallerError::InvalidBundle(_) | InstallerError::Manifest(_))) => {
                let text = err.to_string();
                assert!(text.contains(reason), "expected {reason:?} in {text:?}");
            }
            other => panic!("{reason}: expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn native_bundle_rejects_extra_or_foreign_payload() {
        // Baseline: the untouched bundle verifies.
        let dir = linux_bundle();
        verify_native_bundle(dir.path(), None, LINUX).expect("baseline verifies");

        // Extra regular file, even one the manifest is rebuilt to list.
        let dir = linux_bundle();
        write(dir.path(), "share/extra.txt", b"extra");
        refused(dir.path(), None, LINUX, "unexpected file");
        write_manifest(dir.path());
        refused(dir.path(), None, LINUX, "unexpected file");

        // Extra file at the root and an extra (empty) directory.
        let dir = linux_bundle();
        write(dir.path(), "README", b"hi");
        refused(dir.path(), None, LINUX, "unexpected file");
        let dir = linux_bundle();
        fs::create_dir(dir.path().join("etc")).expect("mkdir");
        refused(dir.path(), None, LINUX, "unexpected directory");
        let dir = linux_bundle();
        fs::create_dir(dir.path().join("lib/plugins")).expect("mkdir");
        refused(dir.path(), None, LINUX, "unexpected directory");

        // Foreign payload: a Windows binary name in a Linux bundle,
        // and a Linux binary name in a Windows bundle.
        let dir = linux_bundle();
        write(dir.path(), "bin/hermes-agent.exe", b"MZ");
        refused(dir.path(), None, LINUX, "unexpected file");
        let dir = tempfile::tempdir().expect("tempdir");
        good_bundle(dir.path(), WINDOWS, &release_json(1, VERSION, WINDOWS));
        verify_native_bundle(dir.path(), None, WINDOWS).expect("windows bundle verifies");
        write(dir.path(), "bin/hermes-agent", b"\x7fELF");
        refused(dir.path(), None, WINDOWS, "unexpected file");

        // A Windows bundle must carry .exe on BOTH binaries.
        let dir = tempfile::tempdir().expect("tempdir");
        good_bundle(dir.path(), WINDOWS, &release_json(1, VERSION, WINDOWS));
        fs::rename(
            dir.path().join("bin/hermes-launcher.exe"),
            dir.path().join("bin/hermes-launcher"),
        )
        .expect("rename");
        write_manifest(dir.path());
        refused(dir.path(), None, WINDOWS, "unexpected file");

        // A required file replaced by a directory.
        let dir = linux_bundle();
        fs::remove_file(dir.path().join("lib/.keep")).expect("rm");
        fs::create_dir(dir.path().join("lib/.keep")).expect("mkdir");
        refused(dir.path(), None, LINUX, "unexpected directory");

        // Manifest names a file that is not in the native set.
        let dir = linux_bundle();
        let text = fs::read_to_string(dir.path().join("share/manifest.json")).expect("read");
        let foreign = text.replace("\"lib/.keep\"", "\"lib/evil.so\"");
        write(dir.path(), "share/manifest.json", foreign.as_bytes());
        refused(dir.path(), None, LINUX, "not part of a native bundle");

        // The manifest listing itself is not the native contract.
        let dir = linux_bundle();
        let manifest = build_manifest(dir.path()).expect("build with self");
        write(
            dir.path(),
            "share/manifest.json",
            manifest.render_json().expect("render").as_bytes(),
        );
        refused(dir.path(), None, LINUX, "must not list itself");

        #[cfg(unix)]
        {
            // Symlink in place of a binary (target inside the bundle).
            let dir = linux_bundle();
            fs::remove_file(dir.path().join("bin/hermes-agent")).expect("rm");
            std::os::unix::fs::symlink("hermes-launcher", dir.path().join("bin/hermes-agent"))
                .expect("symlink");
            refused(dir.path(), None, LINUX, "symlink");

            // Symlinked directory.
            let dir = linux_bundle();
            let outside = tempfile::tempdir().expect("outside");
            fs::rename(dir.path().join("lib"), outside.path().join("lib")).expect("move lib");
            std::os::unix::fs::symlink(outside.path().join("lib"), dir.path().join("lib"))
                .expect("symlink dir");
            refused(dir.path(), None, LINUX, "symlink");

            // The bundle root itself a symlink.
            let dir = linux_bundle();
            let holder = tempfile::tempdir().expect("holder");
            let link = holder.path().join("root");
            std::os::unix::fs::symlink(dir.path(), &link).expect("symlink root");
            refused(&link, None, LINUX, "not a directory");

            // A socket (non-regular special file) in the tree.
            let dir = linux_bundle();
            let _listener =
                std::os::unix::net::UnixListener::bind(dir.path().join("lib/sock")).expect("bind");
            refused(dir.path(), None, LINUX, "not a regular file or directory");

            // A hard link shares its inode with a path outside the
            // bundle, so it is not an ordinary owned file.
            let dir = linux_bundle();
            let outside = tempfile::tempdir().expect("outside");
            fs::hard_link(
                dir.path().join("share/LICENSE"),
                outside.path().join("LICENSE"),
            )
            .expect("hard link");
            refused(dir.path(), None, LINUX, "hard links");
        }

        // A missing required file.
        let dir = linux_bundle();
        fs::remove_file(dir.path().join("share/LICENSE")).expect("rm");
        refused(dir.path(), None, LINUX, "missing required file");
        write_manifest(dir.path());
        refused(dir.path(), None, LINUX, "missing required file");
    }

    #[test]
    fn native_bundle_verifies_release_metadata() {
        let dir = linux_bundle();
        assert_eq!(
            verify_native_bundle(dir.path(), None, LINUX).expect("valid"),
            ReleaseMeta {
                schema: 1,
                version: VERSION.into(),
                target: LINUX.into(),
            }
        );
        assert_eq!(
            verify_native_bundle(dir.path(), Some(VERSION), LINUX)
                .expect("requested version matches")
                .version,
            VERSION
        );

        // Wrong target and wrong requested version refuse.
        refused(
            dir.path(),
            None,
            "aarch64-unknown-linux-gnu",
            "does not match expected target",
        );
        refused(
            dir.path(),
            Some("0.19.38"),
            LINUX,
            "does not match requested version",
        );
        // A malformed requested version or target refuses outright.
        assert!(matches!(
            verify_native_bundle(dir.path(), Some("0.19"), LINUX),
            Err(InstallerError::InvalidPlan(_))
        ));
        assert!(matches!(
            verify_native_bundle(dir.path(), None, "x86_64 linux"),
            Err(InstallerError::InvalidPlan(_))
        ));

        // Corrupt release.json in every field (manifest kept truthful,
        // so only the metadata check can catch these).
        for (bad, reason) in [
            (release_json(2, VERSION, LINUX), "release schema"),
            (release_json(0, VERSION, LINUX), "release schema"),
            (
                release_json(1, "0.19.037", LINUX),
                "is not MAJOR.MINOR.PATCH",
            ),
            (
                release_json(1, " 0.19.37", LINUX),
                "is not MAJOR.MINOR.PATCH",
            ),
            (
                release_json(1, "0.19.37-rc.1", LINUX),
                "is not MAJOR.MINOR.PATCH",
            ),
            (
                release_json(1, VERSION, "aarch64-apple-darwin"),
                "does not match expected target",
            ),
            (
                format!(
                    "{{\"schema\":1,\"version\":\"{VERSION}\",\"target\":\"{LINUX}\",\"extra\":1}}"
                ),
                "is malformed",
            ),
            (
                format!("{{\"schema\":1,\"version\":\"{VERSION}\"}}"),
                "is malformed",
            ),
            ("not json".to_owned(), "is malformed"),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            good_bundle(dir.path(), LINUX, &bad);
            refused(dir.path(), None, LINUX, reason);
        }

        // Hash mismatch with an unchanged size.
        let dir = linux_bundle();
        write(dir.path(), "share/LICENSE", b"MIT OR Apache-2.X\n");
        refused(dir.path(), None, LINUX, "sha256");

        // Size mismatch.
        let dir = linux_bundle();
        write(dir.path(), "share/LICENSE", b"MIT\n");
        refused(dir.path(), None, LINUX, "bytes, manifest says");

        // Release metadata edited after the manifest was written.
        let dir = linux_bundle();
        write(
            dir.path(),
            "share/release.json",
            release_json(1, "0.19.38", LINUX).as_bytes(),
        );
        refused(dir.path(), Some("0.19.38"), LINUX, "sha256");

        // Manifest missing an entry for a present file.
        let dir = linux_bundle();
        let text = fs::read_to_string(dir.path().join("share/manifest.json")).expect("read");
        let mut manifest = crate::manifest::BundleManifest::parse_json(&text).expect("parse");
        manifest.files.retain(|f| f.path != "lib/.keep");
        write(
            dir.path(),
            "share/manifest.json",
            manifest.render_json().expect("render").as_bytes(),
        );
        refused(dir.path(), None, LINUX, "does not list required file");

        // Malformed manifest.
        let dir = linux_bundle();
        write(dir.path(), "share/manifest.json", b"{}");
        refused(dir.path(), None, LINUX, "schema_version");

        #[cfg(unix)]
        {
            // Non-executable binary, with a truthful manifest.
            for bin in ["bin/hermes-agent", "bin/hermes-launcher"] {
                let dir = linux_bundle();
                chmod(dir.path(), bin, 0o644);
                write_manifest(dir.path());
                refused(dir.path(), None, LINUX, "is not executable");
            }
            // Mode changed after the manifest was written.
            let dir = linux_bundle();
            chmod(dir.path(), "share/LICENSE", 0o755);
            refused(dir.path(), None, LINUX, "disagrees with the manifest");
        }
    }

    #[test]
    fn release_version_grammar() {
        for good in [
            "0.0.0",
            "0.19.37",
            "1.2.3",
            "10.20.30",
            "18446744073709551615.0.0",
        ] {
            assert!(valid_release_version(good), "{good:?}");
        }
        for bad in [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "00.1.1",
            "1..3",
            ".1.2",
            "1.2.",
            " 1.2.3",
            "1.2.3 ",
            "1. 2.3",
            "1.2.3\n",
            "v1.2.3",
            "1.2.3-rc.1",
            "1.2.3+build",
            "+1.2.3",
            "1.-2.3",
            "18446744073709551616.0.0",
            "١.٢.٣",
        ] {
            assert!(!valid_release_version(bad), "{bad:?} must refuse");
        }
    }
}
