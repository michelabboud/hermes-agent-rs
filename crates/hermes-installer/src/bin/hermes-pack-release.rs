//! Pack one native Hermes release archive.
//!
//! ```text
//! hermes-pack-release VERSION TARGET AGENT_EXE LAUNCHER_EXE LICENSE OUTPUT_DIR
//! ```
//!
//! Produces `OUTPUT_DIR/hermes-agent-rs-<VERSION>-<TARGET>.zip` and
//! `OUTPUT_DIR/hermes-agent-rs-<VERSION>-<TARGET>.zip.sha256`, the
//! latter holding exactly `<lowercase sha256>  <zip basename>\n`, and
//! prints both paths to stdout, one per line.
//!
//! The archive is the layout `verify_native_bundle` accepts, nothing
//! more: `bin/hermes-agent[.exe]`, `bin/hermes-launcher[.exe]`,
//! `lib/.keep`, `share/LICENSE`, `share/release.json` and
//! `share/manifest.json`. The manifest lists every file except
//! itself, hashed from the very bytes written into the archive.
//! Windows targets carry `.exe` names and no execute flags.
//!
//! Safety properties:
//! - Inputs must be regular files and are read with the installer's
//!   single-file cap; the running total honors the bundle cap too.
//! - Version and target are validated before any file is read or
//!   created; the target must be one of `SUPPORTED_TARGETS`.
//! - Both outputs are created exclusively, so nothing that already
//!   exists is ever overwritten. If anything fails, every output this
//!   run created is removed again: no archive is published on error.
//! - The archive is byte-deterministic: `write_bundle_zip` sorts
//!   entries and stamps a fixed timestamp, and this tool adds no
//!   clock, host or environment data of its own.

use hermes_installer::InstallerError;
use hermes_installer::extract::{BundleEntry, MAX_FILE_BYTES, check_entry_size, write_bundle_zip};
use hermes_installer::manifest::{BundleManifest, ManifestFile};
use hermes_installer::native_bundle::{
    MANIFEST_PATH, NATIVE_BINARIES, RELEASE_METADATA_PATH, RELEASE_SCHEMA, ReleaseMeta,
    target_is_windows, valid_release_version,
};
use hermes_installer::release::SUPPORTED_TARGETS;
use hermes_installer::transport::sha256_hex;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Number of positional arguments the tool takes.
const ARG_COUNT: usize = 6;
/// Archive name prefix; the full name is `<prefix>-<version>-<target>.zip`.
const ARCHIVE_PREFIX: &str = "hermes-agent-rs";
/// Suffix of the checksum file, appended to the archive name.
const CHECKSUM_SUFFIX: &str = ".sha256";
/// Empty file that keeps `lib/` present in the bundle.
const LIB_KEEP_PATH: &str = "lib/.keep";
/// License file inside the bundle.
const LICENSE_PATH: &str = "share/LICENSE";
/// Usage line printed to stderr on a bad command line.
const USAGE: &str =
    "usage: hermes-pack-release VERSION TARGET AGENT_EXE LAUNCHER_EXE LICENSE OUTPUT_DIR";

/// Everything that can stop a pack run.
#[derive(Debug, thiserror::Error)]
enum PackError {
    /// The command line or release identity is wrong; exit status 2.
    #[error("{0}")]
    Usage(String),
    /// An input is not acceptable (not a regular file, over the cap).
    #[error("{0}")]
    Input(String),
    /// A filesystem operation failed.
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
    /// The bundle could not be built.
    #[error(transparent)]
    Installer(#[from] InstallerError),
    /// A run failed and removing what it had created also failed, so
    /// a partial output may remain and needs manual removal.
    #[error("{cause}; additionally could not remove {leftovers}")]
    Leftover { cause: String, leftovers: String },
}

impl PackError {
    fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

/// Parsed command line.
#[derive(Debug, Clone)]
struct PackArgs {
    version: String,
    target: String,
    agent: PathBuf,
    launcher: PathBuf,
    license: PathBuf,
    output_dir: PathBuf,
}

/// The two files a successful run published.
#[derive(Debug)]
struct Packed {
    archive: PathBuf,
    checksum: PathBuf,
}

impl Packed {
    /// Remove both published files; used when reporting them failed.
    fn withdraw(&self) -> Result<(), PackError> {
        remove_created(
            [self.archive.as_path(), self.checksum.as_path()],
            "could not report the published paths".to_owned(),
        )
    }
}

fn parse_args(args: Vec<OsString>) -> Result<PackArgs, PackError> {
    if args.len() != ARG_COUNT {
        return Err(PackError::Usage(format!(
            "expected {ARG_COUNT} arguments, got {}",
            args.len()
        )));
    }
    let mut it = args.into_iter();
    let mut next = || it.next().expect("argument count checked above");
    let text = |value: OsString, what: &str| {
        value
            .into_string()
            .map_err(|_| PackError::Usage(format!("{what} is not valid UTF-8")))
    };
    Ok(PackArgs {
        version: text(next(), "VERSION")?,
        target: text(next(), "TARGET")?,
        agent: next().into(),
        launcher: next().into(),
        license: next().into(),
        output_dir: next().into(),
    })
}

/// Refuse a release identity the installer would not accept, before
/// any file is touched.
fn validate_identity(version: &str, target: &str) -> Result<(), PackError> {
    if !valid_release_version(version) {
        return Err(PackError::Usage(format!(
            "version {version:?} is not MAJOR.MINOR.PATCH"
        )));
    }
    if !SUPPORTED_TARGETS.contains(&target) {
        return Err(PackError::Usage(format!(
            "target {target:?} is not supported (expected one of {})",
            SUPPORTED_TARGETS.join(", ")
        )));
    }
    Ok(())
}

/// Read a whole input file: a regular file no larger than `cap`.
/// The path is checked before opening so a FIFO cannot block the
/// open, and the handle is checked again so a swap cannot slip in.
fn read_input(path: &Path, cap: u64) -> Result<Vec<u8>, PackError> {
    let shown = path.display();
    let before =
        fs::metadata(path).map_err(|e| PackError::io(format!("cannot stat {shown}"), e))?;
    if !before.is_file() {
        return Err(PackError::Input(format!("{shown} is not a regular file")));
    }
    let file =
        fs::File::open(path).map_err(|e| PackError::io(format!("cannot open {shown}"), e))?;
    let opened = file
        .metadata()
        .map_err(|e| PackError::io(format!("cannot stat {shown}"), e))?;
    if !opened.is_file() {
        return Err(PackError::Input(format!("{shown} is not a regular file")));
    }
    if opened.len() > cap {
        return Err(PackError::Input(format!(
            "{shown} is {} bytes, which exceeds the {cap}-byte input cap",
            opened.len()
        )));
    }
    let mut bytes = Vec::new();
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| PackError::io(format!("cannot read {shown}"), e))?;
    if bytes.len() as u64 > cap {
        return Err(PackError::Input(format!(
            "{shown} grew past the {cap}-byte input cap while being read"
        )));
    }
    Ok(bytes)
}

/// Build every bundle entry, manifest included, in memory.
fn build_entries(
    version: &str,
    target: &str,
    agent: Vec<u8>,
    launcher: Vec<u8>,
    license: Vec<u8>,
) -> Result<Vec<BundleEntry>, PackError> {
    let windows = target_is_windows(target);
    let exe_suffix = if windows { ".exe" } else { "" };
    let executable = !windows;
    let [agent_stem, launcher_stem] = NATIVE_BINARIES;

    let release = serde_json::to_vec(&ReleaseMeta {
        schema: RELEASE_SCHEMA,
        version: version.to_owned(),
        target: target.to_owned(),
    })
    .map_err(|e| InstallerError::Manifest(format!("cannot render release metadata: {e}")))?;

    let mut entries = vec![
        BundleEntry {
            name: format!("{agent_stem}{exe_suffix}"),
            data: agent,
            executable,
        },
        BundleEntry {
            name: format!("{launcher_stem}{exe_suffix}"),
            data: launcher,
            executable,
        },
        BundleEntry {
            name: LIB_KEEP_PATH.to_owned(),
            data: Vec::new(),
            executable: false,
        },
        BundleEntry {
            name: LICENSE_PATH.to_owned(),
            data: license,
            executable: false,
        },
        BundleEntry {
            name: RELEASE_METADATA_PATH.to_owned(),
            data: release,
            executable: false,
        },
    ];

    // The manifest lists every entry above, sorted, and not itself.
    let mut listed: Vec<&BundleEntry> = entries.iter().collect();
    listed.sort_by(|a, b| a.name.cmp(&b.name));
    let mut manifest = BundleManifest::new();
    for entry in listed {
        manifest.files.push(ManifestFile {
            path: entry.name.clone(),
            sha256: sha256_hex(&entry.data),
            size: entry.data.len() as u64,
            executable: entry.executable,
        });
    }
    entries.push(BundleEntry {
        name: MANIFEST_PATH.to_owned(),
        data: manifest.render_json()?.into_bytes(),
        executable: false,
    });

    // Never write an archive the installer's extractor would refuse.
    let mut total = 0u64;
    for entry in &entries {
        total = check_entry_size(&entry.name, entry.data.len() as u64, total)?;
    }
    Ok(entries)
}

/// Delete files this run created. Best effort per file; any failure
/// is reported so a leftover is never silent.
fn remove_created<'a>(
    paths: impl IntoIterator<Item = &'a Path>,
    cause: String,
) -> Result<(), PackError> {
    let mut stuck = Vec::new();
    for path in paths {
        if let Err(e) = fs::remove_file(path)
            && e.kind() != io::ErrorKind::NotFound
        {
            stuck.push(format!("{} ({e})", path.display()));
        }
    }
    if stuck.is_empty() {
        Ok(())
    } else {
        Err(PackError::Leftover {
            cause,
            leftovers: stuck.join(", "),
        })
    }
}

/// Create `path` exclusively and write `bytes`; the path is pushed
/// on `created` as soon as it exists so a failure can undo it.
fn write_new<'a>(
    path: &'a Path,
    bytes: &[u8],
    created: &mut Vec<&'a Path>,
) -> Result<(), PackError> {
    let shown = path.display();
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| PackError::io(format!("cannot create {shown} (never overwritten)"), e))?;
    created.push(path);
    file.write_all(bytes)
        .map_err(|e| PackError::io(format!("cannot write {shown}"), e))?;
    file.sync_all()
        .map_err(|e| PackError::io(format!("cannot sync {shown}"), e))
}

/// Create both outputs, or neither. The checksum goes first so the
/// archive never appears without its checksum beside it.
fn publish(archive: &Path, zip: &[u8], checksum: &Path, line: &str) -> Result<(), PackError> {
    let mut created: Vec<&Path> = Vec::new();
    let result = write_new(checksum, line.as_bytes(), &mut created)
        .and_then(|()| write_new(archive, zip, &mut created));
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            remove_created(created, error.to_string())?;
            Err(error)
        }
    }
}

fn pack(args: &PackArgs) -> Result<Packed, PackError> {
    validate_identity(&args.version, &args.target)?;
    let out_meta = fs::metadata(&args.output_dir).map_err(|e| {
        PackError::io(
            format!("cannot use output directory {}", args.output_dir.display()),
            e,
        )
    })?;
    if !out_meta.is_dir() {
        return Err(PackError::Input(format!(
            "output {} is not a directory",
            args.output_dir.display()
        )));
    }

    let agent = read_input(&args.agent, MAX_FILE_BYTES)?;
    let launcher = read_input(&args.launcher, MAX_FILE_BYTES)?;
    let license = read_input(&args.license, MAX_FILE_BYTES)?;
    let entries = build_entries(&args.version, &args.target, agent, launcher, license)?;
    let zip = write_bundle_zip(&entries)?;

    let name = format!("{ARCHIVE_PREFIX}-{}-{}.zip", args.version, args.target);
    let line = format!("{}  {name}\n", sha256_hex(&zip));
    let archive = args.output_dir.join(&name);
    let checksum = args.output_dir.join(format!("{name}{CHECKSUM_SUFFIX}"));
    publish(&archive, &zip, &checksum, &line)?;
    Ok(Packed { archive, checksum })
}

fn run(argv: Vec<OsString>) -> Result<(), PackError> {
    let args = parse_args(argv)?;
    let packed = pack(&args)?;
    let mut out = io::stdout().lock();
    let reported = writeln!(out, "{}", packed.archive.display())
        .and_then(|()| writeln!(out, "{}", packed.checksum.display()))
        .and_then(|()| out.flush());
    if let Err(e) = reported {
        // Nobody learned where the archive is: do not leave it published.
        packed.withdraw()?;
        return Err(PackError::io("cannot report the output paths on stdout", e));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(std::env::args_os().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // stderr is the only channel for the failure; a closed
            // stderr still leaves the exit status.
            let mut err = io::stderr().lock();
            let _ = writeln!(err, "hermes-pack-release: {error}");
            if matches!(error, PackError::Usage(_)) {
                let _ = writeln!(err, "{USAGE}");
                ExitCode::from(2)
            } else {
                ExitCode::from(1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_installer::extract::extract_zip_safely;
    use hermes_installer::native_bundle::verify_native_bundle;
    use hermes_installer::transport::sha256_hex;
    use std::fs;
    use std::path::PathBuf;

    const VERSION: &str = "0.19.37";
    const LINUX: &str = "x86_64-unknown-linux-gnu";
    const WINDOWS: &str = "x86_64-pc-windows-msvc";
    const AGENT: &[u8] = b"\x7fELF fake agent image";
    const LAUNCHER: &[u8] = b"\x7fELF fake launcher image";
    const LICENSE: &[u8] = b"MIT OR Apache-2.0 fixed license text\n";

    struct Fixture {
        _inputs: tempfile::TempDir,
        agent: PathBuf,
        launcher: PathBuf,
        license: PathBuf,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().expect("inputs dir");
        let agent = dir.path().join("agent-input");
        let launcher = dir.path().join("launcher-input");
        let license = dir.path().join("LICENSE-input");
        fs::write(&agent, AGENT).expect("agent");
        fs::write(&launcher, LAUNCHER).expect("launcher");
        fs::write(&license, LICENSE).expect("license");
        Fixture {
            _inputs: dir,
            agent,
            launcher,
            license,
        }
    }

    fn args(fx: &Fixture, version: &str, target: &str, out: &std::path::Path) -> PackArgs {
        PackArgs {
            version: version.to_owned(),
            target: target.to_owned(),
            agent: fx.agent.clone(),
            launcher: fx.launcher.clone(),
            license: fx.license.clone(),
            output_dir: out.to_path_buf(),
        }
    }

    #[test]
    fn pack_native_zip_has_expected_manifest_and_is_deterministic() {
        let fx = fixture();
        let out_a = tempfile::tempdir().expect("out a");
        let out_b = tempfile::tempdir().expect("out b");
        let packed_a = pack(&args(&fx, VERSION, LINUX, out_a.path())).expect("pack a");
        let packed_b = pack(&args(&fx, VERSION, LINUX, out_b.path())).expect("pack b");

        let name = format!("hermes-agent-rs-{VERSION}-{LINUX}.zip");
        assert_eq!(packed_a.archive, out_a.path().join(&name));
        assert_eq!(
            packed_a.checksum,
            out_a.path().join(format!("{name}.sha256"))
        );

        let zip_a = fs::read(&packed_a.archive).expect("zip a");
        let zip_b = fs::read(&packed_b.archive).expect("zip b");
        assert_eq!(zip_a, zip_b, "identical inputs must yield identical bytes");

        let sum_a = fs::read_to_string(&packed_a.checksum).expect("sum a");
        let sum_b = fs::read_to_string(&packed_b.checksum).expect("sum b");
        assert_eq!(sum_a, sum_b);
        assert_eq!(sum_a, format!("{}  {name}\n", sha256_hex(&zip_a)));
        assert!(
            sum_a[..64]
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        );

        for packed in [&packed_a, &packed_b] {
            let root = tempfile::tempdir().expect("extract root");
            let bytes = fs::read(&packed.archive).expect("zip");
            let names = extract_zip_safely(&bytes, root.path()).expect("extract");
            assert_eq!(
                names,
                [
                    "bin/hermes-agent",
                    "bin/hermes-launcher",
                    "lib/.keep",
                    "share/LICENSE",
                    "share/manifest.json",
                    "share/release.json",
                ]
            );
            let meta = verify_native_bundle(root.path(), Some(VERSION), LINUX).expect("verify");
            assert_eq!(meta.version, VERSION);
            assert_eq!(meta.target, LINUX);
            assert_eq!(
                fs::read(root.path().join("bin/hermes-agent")).unwrap(),
                AGENT
            );
            assert_eq!(
                fs::read(root.path().join("bin/hermes-launcher")).unwrap(),
                LAUNCHER
            );
            assert_eq!(
                fs::read(root.path().join("share/LICENSE")).unwrap(),
                LICENSE
            );
            assert_eq!(fs::read(root.path().join("lib/.keep")).unwrap(), b"");
            assert_eq!(
                fs::read_to_string(root.path().join("share/release.json")).unwrap(),
                format!(r#"{{"schema":1,"version":"{VERSION}","target":"{LINUX}"}}"#)
            );
            let manifest = hermes_installer::manifest::BundleManifest::parse_json(
                &fs::read_to_string(root.path().join("share/manifest.json")).unwrap(),
            )
            .expect("manifest parses");
            let listed: Vec<(&str, bool)> = manifest
                .files
                .iter()
                .map(|f| (f.path.as_str(), f.executable))
                .collect();
            assert_eq!(
                listed,
                [
                    ("bin/hermes-agent", true),
                    ("bin/hermes-launcher", true),
                    ("lib/.keep", false),
                    ("share/LICENSE", false),
                    ("share/release.json", false),
                ]
            );
            let agent_entry = &manifest.files[0];
            assert_eq!(agent_entry.sha256, sha256_hex(AGENT));
            assert_eq!(agent_entry.size, AGENT.len() as u64);
        }
    }

    #[test]
    fn windows_target_uses_exe_names_and_clears_executable_flags() {
        let fx = fixture();
        let out = tempfile::tempdir().expect("out");
        let packed = pack(&args(&fx, VERSION, WINDOWS, out.path())).expect("pack");
        assert_eq!(
            packed.archive.file_name().unwrap().to_str().unwrap(),
            format!("hermes-agent-rs-{VERSION}-{WINDOWS}.zip")
        );
        let root = tempfile::tempdir().expect("root");
        let bytes = fs::read(&packed.archive).expect("zip");
        let names = extract_zip_safely(&bytes, root.path()).expect("extract");
        assert!(names.contains(&"bin/hermes-agent.exe".to_owned()));
        assert!(names.contains(&"bin/hermes-launcher.exe".to_owned()));
        verify_native_bundle(root.path(), Some(VERSION), WINDOWS).expect("verify");
        let manifest = hermes_installer::manifest::BundleManifest::parse_json(
            &fs::read_to_string(root.path().join("share/manifest.json")).unwrap(),
        )
        .expect("manifest");
        assert!(manifest.files.iter().all(|f| !f.executable));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(root.path().join("bin/hermes-agent.exe"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o111, 0, "windows binaries carry no execute bit");
        }
    }

    #[test]
    fn rejects_wrong_argument_count() {
        for count in [0usize, 1, 5, 7] {
            let argv: Vec<std::ffi::OsString> =
                (0..count).map(|i| format!("a{i}").into()).collect();
            let err = parse_args(argv).expect_err("wrong count must fail");
            assert!(matches!(err, PackError::Usage(_)), "{err}");
        }
    }

    #[test]
    fn rejects_bad_version_and_unsupported_target_before_touching_outputs() {
        let fx = fixture();
        let out = tempfile::tempdir().expect("out");
        for version in ["1.2", "1.2.3-rc1", "01.2.3", "", "1.2.3.4"] {
            let err = pack(&args(&fx, version, LINUX, out.path())).expect_err(version);
            assert!(matches!(err, PackError::Usage(_)), "{version}: {err}");
        }
        for target in [
            "x86_64-unknown-linux-musl",
            "X86_64-unknown-linux-gnu",
            "",
            "../x",
        ] {
            let err = pack(&args(&fx, VERSION, target, out.path())).expect_err(target);
            assert!(matches!(err, PackError::Usage(_)), "{target}: {err}");
        }
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);
    }

    #[test]
    fn oversized_input_is_refused() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("big");
        fs::write(&path, vec![7u8; 33]).expect("write");
        assert_eq!(read_input(&path, 33).expect("at cap").len(), 33);
        let err = read_input(&path, 32).expect_err("over cap");
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    #[test]
    fn non_regular_input_is_refused() {
        let dir = tempfile::tempdir().expect("dir");
        let err = read_input(dir.path(), 1024).expect_err("directory");
        assert!(err.to_string().contains("not a regular file"), "{err}");
    }

    #[test]
    fn existing_outputs_are_never_overwritten_and_leave_no_partial_publish() {
        let fx = fixture();
        let name = format!("hermes-agent-rs-{VERSION}-{LINUX}.zip");

        // Pre-existing checksum file: refuse, create nothing, keep it.
        let out = tempfile::tempdir().expect("out");
        let sum_path = out.path().join(format!("{name}.sha256"));
        fs::write(&sum_path, b"precious").expect("seed sum");
        pack(&args(&fx, VERSION, LINUX, out.path())).expect_err("sum exists");
        assert_eq!(fs::read(&sum_path).unwrap(), b"precious");
        assert!(!out.path().join(&name).exists());

        // Pre-existing archive: refuse, keep it, remove the checksum
        // file this run created.
        let out = tempfile::tempdir().expect("out");
        let zip_path = out.path().join(&name);
        fs::write(&zip_path, b"precious zip").expect("seed zip");
        pack(&args(&fx, VERSION, LINUX, out.path())).expect_err("zip exists");
        assert_eq!(fs::read(&zip_path).unwrap(), b"precious zip");
        assert!(!out.path().join(format!("{name}.sha256")).exists());
    }

    #[test]
    fn missing_input_or_output_dir_publishes_nothing() {
        let fx = fixture();
        let out = tempfile::tempdir().expect("out");
        let mut broken = args(&fx, VERSION, LINUX, out.path());
        broken.launcher = out.path().join("does-not-exist");
        pack(&broken).expect_err("missing launcher");
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);

        let missing_dir = out.path().join("nope");
        pack(&args(&fx, VERSION, LINUX, &missing_dir)).expect_err("missing output dir");
        assert!(!missing_dir.exists());
    }
}
