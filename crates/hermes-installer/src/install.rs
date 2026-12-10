//! The install flow over injected seams:
//! download → sha256 verify → signature verify → extract to a
//! staging sibling → layout check → rename swap with backup →
//! JSON receipt. Any failure before the swap leaves the target
//! untouched; failures during/after the swap roll back to the
//! previous layout.
//!
//! Database discipline (hard constraint 1): this module touches
//! only caller-provided paths (target, backup, receipt) and
//! writes one JSON receipt file. It never opens any database.

use crate::error::{InstallerError, InstallerResult};
use crate::extract::extract_zip_safely;
use crate::manifest::is_sha256_hex;
use crate::transport::{HttpTransport, SignatureVerifier, sha256_hex};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Directories every bundle layout must provide.
pub const REQUIRED_LAYOUT_DIRS: [&str; 3] = ["bin", "lib", "share"];

/// Everything one install run needs. All paths are
/// caller-provided; `target_dir`/`backup_dir`/`receipt_path` are
/// the only locations written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallPlan {
    /// URL handed to the injected transport.
    pub bundle_url: String,
    /// Expected lowercase/uppercase hex sha256 of the bundle bytes.
    pub expected_sha256: String,
    /// Detached signature over the bundle bytes, when the release
    /// channel signs bundles. `None` skips signature verification.
    pub signature: Option<Vec<u8>>,
    /// Install destination directory (the live layout).
    pub target_dir: PathBuf,
    /// Previous layout is renamed here during the swap.
    pub backup_dir: PathBuf,
    /// JSON receipt path (own JSON file; never a database).
    pub receipt_path: PathBuf,
}

impl InstallPlan {
    fn validate(&self) -> InstallerResult<()> {
        if self.bundle_url.is_empty() || self.bundle_url.chars().any(|c| c.is_control()) {
            return Err(InstallerError::InvalidPlan(
                "bundle_url must be non-empty without control characters".into(),
            ));
        }
        if !is_sha256_hex(&self.expected_sha256) {
            return Err(InstallerError::InvalidPlan(format!(
                "expected_sha256 {:?} is not 64 hex chars",
                self.expected_sha256
            )));
        }
        for (field, path) in [
            ("target_dir", &self.target_dir),
            ("backup_dir", &self.backup_dir),
            ("receipt_path", &self.receipt_path),
        ] {
            if path.as_os_str().is_empty() {
                return Err(InstallerError::InvalidPlan(format!(
                    "{field} must not be empty"
                )));
            }
        }
        if self.target_dir == self.backup_dir {
            return Err(InstallerError::InvalidPlan(
                "target_dir and backup_dir must differ".into(),
            ));
        }
        Ok(())
    }
}

/// What a successful install wrote. Also the receipt file shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReceipt {
    /// Receipt schema version (1).
    pub schema_version: u32,
    /// Bundle URL that was installed.
    pub bundle_url: String,
    /// Lowercase hex sha256 of the installed bundle bytes.
    pub sha256: String,
    /// Caller-supplied install time, unix seconds (the crate owns
    /// no clock so receipts stay deterministic in tests).
    pub installed_at_unix: i64,
    /// Number of files extracted into the layout.
    pub file_count: usize,
}

/// Run the full install flow. `verifier` is required iff
/// `plan.signature` is `Some`. `now_unix` is stamped into the
/// receipt verbatim.
pub fn install(
    plan: &InstallPlan,
    transport: &dyn HttpTransport,
    verifier: Option<&dyn SignatureVerifier>,
    now_unix: i64,
) -> InstallerResult<InstallReceipt> {
    plan.validate()?;
    let staging = staging_path(&plan.target_dir)?;
    if path_exists(&plan.backup_dir) {
        return Err(InstallerError::BackupExists(plan.backup_dir.clone()));
    }

    // Download + verify BEFORE any filesystem mutation.
    let bytes = transport.get(&plan.bundle_url)?;
    let actual = sha256_hex(&bytes);
    let expected = plan.expected_sha256.to_lowercase();
    if actual != expected {
        return Err(InstallerError::HashMismatch { expected, actual });
    }
    if plan.signature.is_some() {
        let verifier = verifier.ok_or(InstallerError::MissingVerifier)?;
        verifier.verify(&bytes, plan.signature.as_deref().expect("checked"))?;
    }

    // Stage + layout-check. Any failure cleans up staging and
    // leaves target/backup untouched.
    let staged = stage(&bytes, &staging);
    let extracted = match staged {
        Ok(names) => names,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    if let Err(e) = validate_layout(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }

    // Swap: target → backup, staging → target. On failure roll back.
    let had_target = path_exists(&plan.target_dir);
    if had_target {
        fs::rename(&plan.target_dir, &plan.backup_dir).map_err(|e| {
            let _ = fs::remove_dir_all(&staging);
            InstallerError::SwapFailed {
                reason: format!("moving current layout aside failed: {e}"),
            }
        })?;
    }
    if let Err(e) = fs::rename(&staging, &plan.target_dir) {
        let reason = format!("moving staged layout into place failed: {e}");
        if had_target {
            rollback_layout(&plan.target_dir, &plan.backup_dir).map_err(|rb| {
                InstallerError::RollbackFailed {
                    reason: format!("swap failed ({reason}); rollback also failed: {rb}"),
                }
            })?;
        }
        return Err(InstallerError::SwapFailed { reason });
    }

    let receipt = InstallReceipt {
        schema_version: 1,
        bundle_url: plan.bundle_url.clone(),
        sha256: actual,
        installed_at_unix: now_unix,
        file_count: extracted.len(),
    };
    if let Err(e) = write_receipt(&receipt, &plan.receipt_path) {
        // Receipt is part of the contract: roll the swap back.
        if had_target {
            rollback_layout(&plan.target_dir, &plan.backup_dir).map_err(|rb| {
                InstallerError::RollbackFailed {
                    reason: format!("receipt write failed ({e}); rollback also failed: {rb}"),
                }
            })?;
        } else {
            let _ = fs::remove_dir_all(&plan.target_dir);
        }
        return Err(InstallerError::ReceiptWrite(e.to_string()));
    }
    Ok(receipt)
}

/// Roll a target layout back to the backup: removes the current
/// target (if any) and renames `backup_dir` into place. Errors
/// with [`InstallerError::NoBackup`] when there is nothing to
/// restore.
pub fn rollback(target_dir: &Path, backup_dir: &Path) -> InstallerResult<()> {
    rollback_layout(target_dir, backup_dir)
}

fn rollback_layout(target_dir: &Path, backup_dir: &Path) -> InstallerResult<()> {
    if !path_exists(backup_dir) {
        return Err(InstallerError::NoBackup(backup_dir.to_path_buf()));
    }
    if path_exists(target_dir) {
        remove_tree(target_dir).map_err(|e| InstallerError::RollbackFailed {
            reason: format!("removing current layout {target_dir:?} failed: {e}"),
        })?;
    }
    fs::rename(backup_dir, target_dir).map_err(|e| InstallerError::RollbackFailed {
        reason: format!("restoring backup {backup_dir:?} failed: {e}"),
    })
}

fn remove_tree(path: &Path) -> std::io::Result<()> {
    if path.is_dir() && !path.is_symlink() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    }
}

fn path_exists(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

/// `<target>.staging` sibling (same filesystem ⇒ rename is atomic).
/// Refuses targets without a file name (e.g. `/`).
fn staging_path(target: &Path) -> InstallerResult<PathBuf> {
    let name = target.file_name().ok_or_else(|| {
        InstallerError::InvalidPlan(format!("target_dir {target:?} has no file name"))
    })?;
    let mut staging_name = name.to_os_string();
    staging_name.push(".staging");
    Ok(target.with_file_name(staging_name))
}

/// Clean any stale staging sibling, extract, return file names.
fn stage(bytes: &[u8], staging: &Path) -> InstallerResult<Vec<String>> {
    if path_exists(staging) {
        remove_tree(staging).map_err(InstallerError::Io)?;
    }
    extract_zip_safely(bytes, staging)
}

/// Every required layout dir must exist, and `bin/` must hold at
/// least one regular file (an installer bundle with an empty bin
/// is useless and almost certainly wrong).
pub fn validate_layout(root: &Path) -> InstallerResult<()> {
    for dir in REQUIRED_LAYOUT_DIRS {
        if !root.join(dir).is_dir() {
            return Err(InstallerError::InvalidLayout(dir.to_owned()));
        }
    }
    let bin = root.join("bin");
    let has_file = fs::read_dir(&bin)
        .map_err(InstallerError::Io)?
        .filter_map(|e| e.ok())
        .any(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false));
    if !has_file {
        return Err(InstallerError::InvalidLayout(
            "bin (no regular files)".into(),
        ));
    }
    Ok(())
}

/// Atomic receipt write: temp sibling + flush + rename. Parent
/// directories are created. Receipt is the installer's own JSON
/// file — no database is opened anywhere in this crate.
fn write_receipt(receipt: &InstallReceipt, receipt_path: &Path) -> InstallerResult<()> {
    let mut text = serde_json::to_string_pretty(receipt)
        .map_err(|e| InstallerError::ReceiptWrite(e.to_string()))?;
    text.push('\n');
    if let Some(parent) = receipt_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| InstallerError::ReceiptWrite(e.to_string()))?;
    }
    let tmp_path = {
        let mut name = receipt_path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default();
        name.push(".tmp");
        receipt_path.with_file_name(name)
    };
    let write_tmp = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()
    })();
    if let Err(e) = write_tmp {
        let _ = fs::remove_file(&tmp_path);
        return Err(InstallerError::ReceiptWrite(e.to_string()));
    }
    fs::rename(&tmp_path, receipt_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        InstallerError::ReceiptWrite(e.to_string())
    })
}
