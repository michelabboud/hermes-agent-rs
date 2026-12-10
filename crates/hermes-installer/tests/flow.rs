//! Installer flow tests over fake transport/verifier seams.
//! Everything runs in tempdirs; no network, no ports, no DBs.

use hermes_installer::error::{InstallerError, InstallerResult};
use hermes_installer::extract::{BundleEntry, write_bundle_zip};
use hermes_installer::install::{InstallPlan, install, rollback};
use hermes_installer::transport::{HttpTransport, SignatureVerifier, sha256_hex};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const URL: &str = "https://example.invalid/hermes-bundle.zip";

struct FakeTransport {
    bodies: HashMap<String, Vec<u8>>,
    fail: bool,
    calls: RefCell<Vec<String>>,
}

impl FakeTransport {
    fn new(body: Vec<u8>) -> Self {
        let mut bodies = HashMap::new();
        bodies.insert(URL.to_owned(), body);
        Self {
            bodies,
            fail: false,
            calls: RefCell::new(Vec::new()),
        }
    }
}

impl HttpTransport for FakeTransport {
    fn get(&self, url: &str) -> InstallerResult<Vec<u8>> {
        self.calls.borrow_mut().push(url.to_owned());
        if self.fail {
            return Err(InstallerError::Transport {
                url: url.to_owned(),
                reason: "simulated network failure".into(),
            });
        }
        self.bodies
            .get(url)
            .cloned()
            .ok_or_else(|| InstallerError::Transport {
                url: url.to_owned(),
                reason: "404 (fake)".into(),
            })
    }
}

struct FakeVerifier {
    accept: bool,
    seen_lens: Mutex<Vec<usize>>,
}

impl FakeVerifier {
    fn new(accept: bool) -> Self {
        Self {
            accept,
            seen_lens: Mutex::new(Vec::new()),
        }
    }
    fn seen(&self) -> Vec<usize> {
        self.seen_lens.lock().expect("mutex").clone()
    }
}

impl SignatureVerifier for FakeVerifier {
    fn verify(&self, message: &[u8], _signature: &[u8]) -> InstallerResult<()> {
        self.seen_lens.lock().expect("mutex").push(message.len());
        if self.accept {
            Ok(())
        } else {
            Err(InstallerError::SignatureInvalid("fake rejects".into()))
        }
    }
}

fn bundle(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let entries: Vec<BundleEntry> = files
        .iter()
        .map(|(name, data, exec)| BundleEntry {
            name: (*name).to_owned(),
            data: data.to_vec(),
            executable: *exec,
        })
        .collect();
    write_bundle_zip(&entries).expect("build bundle")
}

fn good_bundle() -> Vec<u8> {
    bundle(&[
        ("bin/hermes-gateway", b"#!/bin/sh\necho v2\n", true),
        ("lib/libx.so", b"ELF-v2", false),
        ("share/doc.txt", b"docs v2", false),
    ])
}

struct Layout {
    target: PathBuf,
    backup: PathBuf,
    receipt: PathBuf,
}

fn layout(root: &Path) -> Layout {
    Layout {
        target: root.join("hermes"),
        backup: root.join("hermes.backup"),
        receipt: root.join("receipts/install-receipt.json"),
    }
}

fn plan_for(l: &Layout, bytes: &[u8]) -> InstallPlan {
    InstallPlan {
        bundle_url: URL.to_owned(),
        expected_sha256: sha256_hex(bytes),
        signature: None,
        target_dir: l.target.clone(),
        backup_dir: l.backup.clone(),
        receipt_path: l.receipt.clone(),
    }
}

fn write_marker(dir: &Path, rel: &str, bytes: &[u8]) {
    let path = dir.join(rel);
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    fs::write(&path, bytes).expect("write marker");
}

fn read(dir: &Path, rel: &str) -> Vec<u8> {
    fs::read(dir.join(rel)).expect("read")
}

#[test]
fn happy_path_installs_receipt_and_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let bytes = good_bundle();
    let transport = FakeTransport::new(bytes.clone());
    let plan = plan_for(&l, &bytes);

    let receipt = install(&plan, &transport, None, 1_700_000_000).expect("install ok");
    assert_eq!(receipt.file_count, 3);
    assert_eq!(receipt.sha256, sha256_hex(&bytes));
    assert_eq!(receipt.installed_at_unix, 1_700_000_000);
    assert_eq!(transport.calls.borrow().as_slice(), [URL]);

    assert_eq!(
        read(&l.target, "bin/hermes-gateway"),
        b"#!/bin/sh\necho v2\n"
    );
    assert_eq!(read(&l.target, "lib/libx.so"), b"ELF-v2");
    assert_eq!(read(&l.target, "share/doc.txt"), b"docs v2");
    assert!(!l.backup.exists(), "no backup on first install");
    assert!(
        !dir.path().join("hermes.staging").exists(),
        "staging dir consumed by swap"
    );

    let receipt_text = fs::read_to_string(&l.receipt).expect("receipt file");
    let parsed: hermes_installer::install::InstallReceipt =
        serde_json::from_str(&receipt_text).expect("receipt parses");
    assert_eq!(parsed, receipt);
}

#[test]
fn hash_mismatch_aborts_before_swap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    write_marker(&l.target, "bin/hermes-gateway", b"v1-binary");
    let bytes = good_bundle();
    let transport = FakeTransport::new(bytes.clone());
    let mut plan = plan_for(&l, &bytes);
    plan.expected_sha256 = "0".repeat(64);

    let err = install(&plan, &transport, None, 1).expect_err("must abort");
    assert!(
        matches!(err, InstallerError::HashMismatch { .. }),
        "{err:?}"
    );
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1-binary");
    assert!(!l.backup.exists());
    assert!(!l.receipt.exists());
    assert!(!dir.path().join("hermes.staging").exists());
}

#[test]
fn signature_seam_gates_and_missing_verifier_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    write_marker(&l.target, "bin/hermes-gateway", b"v1-binary");
    let bytes = good_bundle();
    let transport = FakeTransport::new(bytes.clone());
    let mut plan = plan_for(&l, &bytes);
    plan.signature = Some(b"fake-signature".to_vec());

    // Signature present, no verifier → MissingVerifier, untouched.
    let err = install(&plan, &transport, None, 1).expect_err("missing verifier");
    assert!(matches!(err, InstallerError::MissingVerifier), "{err:?}");

    // Rejecting verifier → abort before swap.
    let rejecting = FakeVerifier::new(false);
    let err = install(&plan, &transport, Some(&rejecting), 1).expect_err("rejecting verifier");
    assert!(
        matches!(err, InstallerError::SignatureInvalid(_)),
        "{err:?}"
    );
    assert_eq!(rejecting.seen().as_slice(), [bytes.len()]);
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1-binary");
    assert!(!l.backup.exists());

    // Accepting verifier → proceeds.
    let accepting = FakeVerifier::new(true);
    install(&plan, &transport, Some(&accepting), 1).expect("accepting verifier");
    assert_eq!(
        read(&l.target, "bin/hermes-gateway"),
        b"#!/bin/sh\necho v2\n"
    );
}

#[test]
fn transport_failure_leaves_everything_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    write_marker(&l.target, "bin/hermes-gateway", b"v1");
    let bytes = good_bundle();
    let mut transport = FakeTransport::new(bytes.clone());
    transport.fail = true;
    let plan = plan_for(&l, &bytes);
    let err = install(&plan, &transport, None, 1).expect_err("transport fails");
    assert!(matches!(err, InstallerError::Transport { .. }), "{err:?}");
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1");
    assert!(!l.backup.exists());
}

#[test]
fn invalid_layout_aborts_before_swap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    write_marker(&l.target, "bin/hermes-gateway", b"v1");
    // Missing share/ entirely.
    let bytes = bundle(&[
        ("bin/hermes-gateway", b"v2", true),
        ("lib/libx.so", b"ELF", false),
    ]);
    let transport = FakeTransport::new(bytes.clone());
    let plan = plan_for(&l, &bytes);
    let err = install(&plan, &transport, None, 1).expect_err("layout invalid");
    assert!(matches!(err, InstallerError::InvalidLayout(_)), "{err:?}");
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1");
    assert!(!l.backup.exists());
    assert!(!dir.path().join("hermes.staging").exists());
}

#[test]
fn replace_existing_keeps_backup_then_rollback_restores() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let v1 = bundle(&[
        ("bin/hermes-gateway", b"v1-binary", true),
        ("lib/libx.so", b"ELF-v1", false),
        ("share/doc.txt", b"docs v1", false),
    ]);
    let t1 = FakeTransport::new(v1.clone());
    install(&plan_for(&l, &v1), &t1, None, 1).expect("install v1");

    let v2 = good_bundle();
    let t2 = FakeTransport::new(v2.clone());
    install(&plan_for(&l, &v2), &t2, None, 2).expect("install v2");
    assert_eq!(
        read(&l.target, "bin/hermes-gateway"),
        b"#!/bin/sh\necho v2\n"
    );
    assert_eq!(read(&l.backup, "bin/hermes-gateway"), b"v1-binary");
    assert_eq!(read(&l.backup, "share/doc.txt"), b"docs v1");

    rollback(&l.target, &l.backup).expect("rollback");
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1-binary");
    assert!(!l.backup.exists(), "backup consumed by rollback");
}

#[test]
fn rollback_without_backup_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let err = rollback(&l.target, &l.backup).expect_err("no backup");
    assert!(matches!(err, InstallerError::NoBackup(_)), "{err:?}");
}

#[test]
fn receipt_failure_rolls_back_swap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let v1 = bundle(&[
        ("bin/hermes-gateway", b"v1-binary", true),
        ("lib/libx.so", b"ELF-v1", false),
        ("share/doc.txt", b"docs v1", false),
    ]);
    let t1 = FakeTransport::new(v1.clone());
    install(&plan_for(&l, &v1), &t1, None, 1).expect("install v1");

    // Make the receipt path unwritable: its parent is an existing
    // regular file, so create_dir_all must fail.
    fs::write(dir.path().join("blocker"), b"x").expect("blocker file");
    let v2 = good_bundle();
    let t2 = FakeTransport::new(v2.clone());
    let mut plan = plan_for(&l, &v2);
    plan.receipt_path = dir.path().join("blocker/receipt.json");
    let err = install(&plan, &t2, None, 2).expect_err("receipt fails");
    assert!(matches!(err, InstallerError::ReceiptWrite(_)), "{err:?}");
    // Previous layout restored.
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1-binary");
    assert!(!l.backup.exists(), "backup consumed by rollback");
}

#[test]
fn backup_exists_precheck_refuses() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    fs::create_dir_all(&l.backup).expect("mkdir backup");
    let bytes = good_bundle();
    let transport = FakeTransport::new(bytes.clone());
    let err = install(&plan_for(&l, &bytes), &transport, None, 1).expect_err("backup exists");
    assert!(matches!(err, InstallerError::BackupExists(_)), "{err:?}");
    assert!(transport.calls.borrow().is_empty(), "fails before download");
}

#[test]
fn traversal_bundle_rejected_target_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    write_marker(&l.target, "bin/hermes-gateway", b"v1");
    // Hostile bundle built by hand (writer would refuse the name).
    let cursor = std::io::Cursor::new(Vec::new());
    let mut writer = zip::ZipWriter::new(cursor);
    writer
        .start_file("../evil.txt", zip::write::SimpleFileOptions::default())
        .expect("start hostile");
    writer.write_all(b"pwned").expect("write hostile");
    let bytes = writer.finish().expect("finish").into_inner();

    let transport = FakeTransport::new(bytes.clone());
    let plan = plan_for(&l, &bytes);
    let err = install(&plan, &transport, None, 1).expect_err("traversal rejected");
    assert!(matches!(err, InstallerError::UnsafePath(_)), "{err:?}");
    assert_eq!(read(&l.target, "bin/hermes-gateway"), b"v1");
    assert!(!dir.path().join("evil.txt").exists());
    assert!(!dir.path().join("hermes.staging").exists());
}

#[test]
fn malformed_plan_rejected_before_download() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let bytes = good_bundle();
    let transport = FakeTransport::new(bytes.clone());

    let mut plan = plan_for(&l, &bytes);
    plan.expected_sha256 = "xyz".into();
    assert!(install(&plan, &transport, None, 1).is_err());

    let mut plan = plan_for(&l, &bytes);
    plan.bundle_url = String::new();
    assert!(install(&plan, &transport, None, 1).is_err());

    let mut plan = plan_for(&l, &bytes);
    plan.backup_dir = plan.target_dir.clone();
    assert!(install(&plan, &transport, None, 1).is_err());

    assert!(transport.calls.borrow().is_empty());
}

#[test]
fn garbage_bundle_bytes_error_not_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let l = layout(dir.path());
    let bytes = b"this is not a zip".to_vec();
    let transport = FakeTransport::new(bytes.clone());
    let plan = plan_for(&l, &bytes);
    assert!(install(&plan, &transport, None, 1).is_err());
    assert!(!l.target.exists());
}
