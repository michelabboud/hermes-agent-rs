//! Recovery and publication for a journaled `.env` and `config.yaml` update.
//!
//! The config writer lock covers the whole transaction. A staging manifest
//! precedes creation of backups, and a prepared manifest precedes replacement
//! of either destination. Recovery can discard interrupted staging or restore
//! the previous pair. Committed and rolled-back generations can lose any subset
//! of their artifacts safely. Readers that need a consistent pair acquire
//! the exclusive config writer lock and read both files under that guard.

use std::path::Path;

use serde_json::{Value, json};

use crate::ConfigError;

fn aux_staged_name(file_name: &str) -> String {
    format!("{file_name}.hermes-staged")
}

fn aux_backup_name(file_name: &str) -> String {
    format!("{file_name}.hermes-bak")
}

fn aux_rollback_name(file_name: &str) -> String {
    format!("{file_name}.hermes-rollback")
}

/// Profile filename of the auxiliary pair journal.
pub const AUX_MANIFEST_NAME: &str = "aux-pair-generation.json";
/// Profile filename used when replacing the auxiliary pair journal.
pub const AUX_MANIFEST_TEMP: &str = ".aux-pair-generation.json.tmp";
const AUX_PAIR_NAMES: [&str; 2] = [".env", "config.yaml"];

fn remove_aux_artifact(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AuxPhase {
    Staging,
    Prepared,
    Committed,
    RolledBack,
}

struct AuxGeneration {
    generation: String,
    env_existed: bool,
    config_existed: bool,
    phase: AuxPhase,
}

fn aux_generation_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{nanos}-{}", std::process::id())
}

fn write_aux_manifest(home: &Path, generation: &AuxGeneration) -> std::io::Result<()> {
    let text = json!({
        "generation": generation.generation,
        "env_existed": generation.env_existed,
        "config_existed": generation.config_existed,
        "state": match generation.phase {
            AuxPhase::Staging => "staging",
            AuxPhase::Prepared => "prepared",
            AuxPhase::Committed => "committed",
            AuxPhase::RolledBack => "rolled_back",
        },
    })
    .to_string();
    let temp = home.join(AUX_MANIFEST_TEMP);
    // Only the flock owner uses this fixed staging name. Any existing
    // file came from a failed attempt and has never been authoritative.
    remove_aux_artifact(&temp)?;
    stage_aux_file(&temp, text.as_bytes(), 0o600, true)?;
    std::fs::rename(&temp, home.join(AUX_MANIFEST_NAME))?;
    sync_aux_dir(home)
}

/// `None` when no manifest exists. A present-but-invalid manifest
/// is an error: recovery must fail closed, never guess.
fn read_aux_manifest(home: &Path) -> Result<Option<AuxGeneration>, String> {
    let path = home.join(AUX_MANIFEST_NAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("read generation manifest: {e}")),
    };
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("parse generation manifest: {e}"))?;
    let generation = value
        .get("generation")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "generation manifest missing generation id".to_owned())?;
    let env_existed = value
        .get("env_existed")
        .and_then(Value::as_bool)
        .ok_or_else(|| "generation manifest missing env_existed".to_owned())?;
    let config_existed = value
        .get("config_existed")
        .and_then(Value::as_bool)
        .ok_or_else(|| "generation manifest missing config_existed".to_owned())?;
    let phase = match value.get("state").and_then(Value::as_str) {
        Some("staging") => AuxPhase::Staging,
        Some("prepared") => AuxPhase::Prepared,
        Some("committed") => AuxPhase::Committed,
        Some("rolled_back") => AuxPhase::RolledBack,
        _ => return Err("generation manifest has unknown state".to_owned()),
    };
    Ok(Some(AuxGeneration {
        generation,
        env_existed,
        config_existed,
        phase,
    }))
}

fn aux_recovery_err(home: &Path, detail: impl std::fmt::Display) -> ConfigError {
    ConfigError::Io {
        path: home.join(AUX_MANIFEST_NAME).display().to_string(),
        message: format!("auxiliary publish recovery failed (artifacts retained): {detail}"),
    }
}

#[cfg(unix)]
use std::os::unix::fs::symlink as aux_symlink;
#[cfg(windows)]
use std::os::windows::fs::symlink_file as aux_symlink;

#[cfg(not(any(unix, windows)))]
fn aux_symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "cannot stage an auxiliary symlink on this platform",
    ))
}

/// Restore one prior destination by renaming a rollback sibling over it.
/// Symlink backups record the link itself. Older backups are regular files.
/// The caller (`cleanup_aux_artifacts`) drops the backups only
/// after the full pair rollback succeeds, keeping recovery
/// retryable if the second file fails after the first restores.
/// Errors are IO failures only (no file contents).
fn restore_aux_backup(home: &Path, name: &str) -> Result<(), String> {
    let dest = home.join(name);
    let backup = home.join(aux_backup_name(name));
    let rollback = home.join(aux_rollback_name(name));
    let meta = std::fs::symlink_metadata(&backup)
        .map_err(|e| format!("inspect backup for {name}: {e}"))?;
    if meta.is_symlink() {
        let link =
            std::fs::read_link(&backup).map_err(|e| format!("read backup link for {name}: {e}"))?;
        if std::fs::read_link(&dest).is_ok_and(|current| current == link) {
            return Ok(());
        }
        remove_aux_artifact(&rollback)
            .map_err(|e| format!("clear rollback staging for {name}: {e}"))?;
        aux_symlink(&link, &rollback)
            .map_err(|e| format!("stage rollback link for {name}: {e}"))?;
        std::fs::rename(&rollback, &dest)
            .map_err(|e| format!("rollback rename for {name}: {e}"))?;
        let landed = std::fs::read_link(&dest)
            .map_err(|e| format!("verify rollback link for {name}: {e}"))?;
        return if landed == link {
            Ok(())
        } else {
            Err(format!("rollback link verification mismatch for {name}"))
        };
    }
    if !meta.is_file() {
        return Err(format!(
            "backup for {name} is not a regular file or symlink"
        ));
    }
    let bytes = std::fs::read(&backup).map_err(|e| format!("read backup for {name}: {e}"))?;
    let default_mode = if name == ".env" { 0o600 } else { 0o644 };
    let mode = aux_target_mode(&backup, default_mode);
    remove_aux_artifact(&rollback)
        .map_err(|e| format!("clear rollback staging for {name}: {e}"))?;
    stage_aux_file(&rollback, &bytes, mode, true)
        .map_err(|e| format!("stage rollback for {name}: {e}"))?;
    std::fs::rename(&rollback, &dest).map_err(|e| format!("rollback rename for {name}: {e}"))?;
    let landed = std::fs::read(&dest).map_err(|e| format!("verify rollback for {name}: {e}"))?;
    if landed != bytes {
        return Err(format!("rollback verification mismatch for {name}"));
    }
    Ok(())
}

/// Roll both destinations back to the recorded prior state:
/// backup contents where the file existed, deletion where it
/// did not. `existed` is `[env_existed, config_existed]`.
fn rollback_aux_pair(home: &Path, generation: &mut AuxGeneration) -> Result<(), String> {
    let existed = [generation.env_existed, generation.config_existed];
    for (name, existed) in AUX_PAIR_NAMES.into_iter().zip(existed) {
        // A remaining stage means this destination was never switched.
        // That also preserves links in older journals with byte-only backups.
        if std::fs::symlink_metadata(home.join(name)).is_ok_and(|meta| meta.is_symlink())
            && aux_artifact_exists(&home.join(aux_staged_name(name)))
                .map_err(|e| format!("inspect staging for {name}: {e}"))?
        {
            continue;
        }
        if existed {
            restore_aux_backup(home, name)?;
        } else {
            remove_aux_artifact(&home.join(name))
                .map_err(|e| format!("remove newly-created {name}: {e}"))?;
        }
    }
    sync_aux_dir(home).map_err(|e| format!("sync restored pair: {e}"))?;
    // Record a state that no longer needs backups before removing any of them.
    // A crash midway through cleanup must not leave a prepared manifest.
    generation.phase = AuxPhase::RolledBack;
    write_aux_manifest(home, generation).map_err(|e| format!("record restored pair: {e}"))
}

fn aux_artifact_names() -> impl Iterator<Item = String> {
    AUX_PAIR_NAMES
        .into_iter()
        .flat_map(|name| {
            [
                aux_staged_name(name),
                aux_backup_name(name),
                aux_rollback_name(name),
            ]
        })
        .chain([AUX_MANIFEST_TEMP.to_owned(), AUX_MANIFEST_NAME.to_owned()])
}

fn aux_artifact_exists(path: &Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

pub(super) fn recovery_pending(home: &Path) -> Result<bool, ConfigError> {
    for name in aux_artifact_names() {
        if aux_artifact_exists(&home.join(name)).map_err(|e| aux_recovery_err(home, e))? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn cleanup_aux_artifacts(
    home: &Path,
    mut sync_dir: impl FnMut(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    // In a no-manifest legacy generation, remove all staged files before
    // the backups so another crash cannot make a backup authoritative again.
    for name in AUX_PAIR_NAMES {
        remove_aux_artifact(&home.join(aux_staged_name(name)))?;
    }
    sync_dir(home)?;
    for name in AUX_PAIR_NAMES {
        remove_aux_artifact(&home.join(aux_backup_name(name)))?;
        remove_aux_artifact(&home.join(aux_rollback_name(name)))?;
    }
    remove_aux_artifact(&home.join(AUX_MANIFEST_TEMP))?;
    sync_dir(home)?;
    remove_aux_artifact(&home.join(AUX_MANIFEST_NAME))?;
    sync_dir(home)
}

/// Recover an interrupted publish under the exclusive config flock.
pub(super) fn recover_aux_pair_artifacts(home: &Path) -> Result<(), ConfigError> {
    recover_aux_pair_artifacts_with_sync_dir(home, sync_aux_dir)
}

fn recover_aux_pair_artifacts_with_sync_dir(
    home: &Path,
    sync_dir: impl FnMut(&Path) -> std::io::Result<()>,
) -> Result<(), ConfigError> {
    if !recovery_pending(home)? {
        return Ok(());
    }
    match read_aux_manifest(home).map_err(|e| aux_recovery_err(home, e))? {
        Some(mut generation) if generation.phase == AuxPhase::Prepared => {
            rollback_aux_pair(home, &mut generation).map_err(|e| aux_recovery_err(home, e))?;
        }
        Some(_) => {
            // Sync a visible terminal manifest before relying on it. The
            // process that installed it may have died before its own fsync.
            sync_aux_dir(home).map_err(|e| aux_recovery_err(home, e))?;
        }
        None => {
            // Legacy publication consumed the env staging file first.
            // If that staging file still exists, no switch started and
            // even a partially copied backup must be discarded. With only
            // config still staged, config is untouched and just env can
            // need restoration. Legacy generations did not record absence.
            let artifact_exists = |name: String| {
                aux_artifact_exists(&home.join(name)).map_err(|e| aux_recovery_err(home, e))
            };
            if artifact_exists(aux_staged_name("config.yaml"))?
                && !artifact_exists(aux_staged_name(".env"))?
                && artifact_exists(aux_backup_name(".env"))?
            {
                restore_aux_backup(home, ".env").map_err(|e| aux_recovery_err(home, e))?;
                sync_aux_dir(home).map_err(|e| aux_recovery_err(home, e))?;
            }
        }
    }
    cleanup_aux_artifacts(home, sync_dir)
        .map_err(|e| aux_recovery_err(home, format!("clean generation: {e}")))
}

/// Unix mode for a staged pair file: the destination's existing
/// mode when it exists, else `new_file_mode` (`.env` 0600,
/// config 0644 — the same choices the single-file writers make).
fn aux_target_mode(dest: &Path, new_file_mode: u32) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        match std::fs::metadata(dest) {
            Ok(meta) => meta.permissions().mode() & 0o777,
            Err(_) => new_file_mode,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dest;
        new_file_mode
    }
}

fn stage_aux_file(path: &Path, bytes: &[u8], mode: u32, exact_mode: bool) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = (mode, exact_mode);
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    if exact_mode {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    file.sync_all()
}

#[cfg(unix)]
fn sync_aux_dir(home: &Path) -> std::io::Result<()> {
    std::fs::File::open(home)?.sync_all()
}

#[cfg(not(unix))]
fn sync_aux_dir(_home: &Path) -> std::io::Result<()> {
    // Windows has no portable directory fsync. Synced file contents and
    // ordered renames still allow recovery after a writer process exits.
    Ok(())
}

/// Publish a pair after acquiring the writer guard and recovering its prior generation.
/// The fault flag exercises the recovery needed between the two destination renames.
pub(super) fn publish_aux_pair(
    home: &Path,
    env_bytes: &[u8],
    config_bytes: &[u8],
    modes: [Option<u32>; 2],
    fail_second_rename: bool,
) -> Result<(), ConfigError> {
    publish_aux_pair_with_sync_dir(
        home,
        env_bytes,
        config_bytes,
        modes,
        fail_second_rename,
        sync_aux_dir,
    )
}

fn publish_aux_pair_with_sync_dir(
    home: &Path,
    env_bytes: &[u8],
    config_bytes: &[u8],
    modes: [Option<u32>; 2],
    fail_second_rename: bool,
    sync_dir: impl FnMut(&Path) -> std::io::Result<()>,
) -> Result<(), ConfigError> {
    let mut generation = AuxGeneration {
        generation: aux_generation_id(),
        env_existed: false,
        config_existed: false,
        phase: AuxPhase::Staging,
    };
    let result = (|| -> std::io::Result<()> {
        write_aux_manifest(home, &generation)?;

        let mut existed = [false; 2];
        for (index, ((name, bytes), default_mode)) in AUX_PAIR_NAMES
            .into_iter()
            .zip([env_bytes, config_bytes])
            .zip([0o600, 0o644])
            .enumerate()
        {
            let dest = home.join(name);
            let original_mode = aux_target_mode(&dest, default_mode);
            let mode = modes[index];
            stage_aux_file(
                &home.join(aux_staged_name(name)),
                bytes,
                mode.unwrap_or(original_mode),
                mode.is_some(),
            )?;
            let backup = home.join(aux_backup_name(name));
            match std::fs::symlink_metadata(&dest) {
                Ok(meta) if meta.is_symlink() => {
                    aux_symlink(&std::fs::read_link(&dest)?, &backup)?;
                    existed[index] = true;
                }
                Ok(_) => {
                    let old = std::fs::read(&dest)?;
                    stage_aux_file(&backup, &old, original_mode, true)?;
                    existed[index] = true;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        generation.env_existed = existed[0];
        generation.config_existed = existed[1];
        generation.phase = AuxPhase::Prepared;
        write_aux_manifest(home, &generation)?;

        for (index, name) in AUX_PAIR_NAMES.into_iter().enumerate() {
            if fail_second_rename && index == 1 {
                return Err(std::io::Error::other(
                    "injected fault: second rename failed",
                ));
            }
            std::fs::rename(home.join(aux_staged_name(name)), home.join(name))?;
        }
        sync_aux_dir(home)?;
        generation.phase = AuxPhase::Committed;
        write_aux_manifest(home, &generation)
    })();
    if let Err(cause) = result {
        let recovery = (|| {
            if generation.phase == AuxPhase::Committed {
                // A failed directory sync may leave a visible committed
                // marker. Reestablish the rollback intent before restoring
                // either destination so a second interruption can retry it.
                generation.phase = AuxPhase::Prepared;
                write_aux_manifest(home, &generation).map_err(|e| aux_recovery_err(home, e))?;
            }
            recover_aux_pair_artifacts(home)
        })();
        let message = match recovery {
            Ok(()) => format!("auxiliary publish failed: {cause}; previous pair is intact"),
            Err(recovery) => format!("auxiliary publish failed: {cause}; {recovery}"),
        };
        return Err(ConfigError::Io {
            path: home.join(AUX_MANIFEST_NAME).display().to_string(),
            message,
        });
    }
    if let Err(error) = cleanup_aux_artifacts(home, sync_dir) {
        eprintln!(
            "warning: auxiliary configuration was published in {}, but generation cleanup failed: {error}. Cleanup will retry on the next config lock acquire.",
            home.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConfigWriteLock;

    #[test]
    fn committed_aux_publish_succeeds_when_cleanup_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let lock = ConfigWriteLock::acquire(home).expect("lock profile");
        // This path is unused by successful publication until cleanup tries
        // to remove it as a regular file.
        let blocked = home.join(aux_rollback_name(".env"));
        std::fs::create_dir(&blocked).expect("block cleanup");
        let env = b"TEST_PAIR_VALUE=new\n";
        let config = b"auxiliary:\n  curator:\n    provider: openai\n";

        lock.publish_aux_pair(env, config)
            .expect("committed publish");
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), env);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), config);
        assert!(
            read_aux_manifest(home)
                .unwrap()
                .is_some_and(|generation| { generation.phase == AuxPhase::Committed })
        );

        std::fs::rename(&blocked, home.join("cleanup-blocker")).expect("unblock cleanup");
        let _lock = ConfigWriteLock::acquire(home).expect("retry cleanup on acquire");
        assert_no_aux_artifacts(home);
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), env);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), config);
    }

    #[test]
    fn committed_aux_publish_succeeds_when_cleanup_dir_sync_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let old_env: &[u8] = b"HERMES_AUX_VISION_API_KEY=old-test-key-value\n";
        let old_config: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        std::fs::write(home.join(".env"), old_env).expect("seed env");
        std::fs::write(home.join("config.yaml"), old_config).expect("seed config");
        let lock = ConfigWriteLock::acquire(home).expect("lock profile");
        let new_env: &[u8] = b"HERMES_AUX_VISION_API_KEY=new-test-key-value\n";
        let new_config: &[u8] = b"auxiliary:\n  vision:\n    provider: google\n";
        let cleanup_syncs = std::cell::Cell::new(0_usize);
        publish_aux_pair_with_sync_dir(
            home,
            new_env,
            new_config,
            [None; 2],
            false,
            |path: &Path| {
                let call = cleanup_syncs.get() + 1;
                cleanup_syncs.set(call);
                if call == 1 {
                    Err(std::io::Error::other(
                        "injected cleanup directory sync failure",
                    ))
                } else {
                    sync_aux_dir(path)
                }
            },
        )
        .expect("committed publish");
        assert_eq!(cleanup_syncs.get(), 1);
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), new_env);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), new_config);
        assert!(
            read_aux_manifest(home)
                .unwrap()
                .is_some_and(|generation| { generation.phase == AuxPhase::Committed })
        );
        assert!(
            home.join(aux_backup_name(".env")).exists(),
            "committed debris retained"
        );
        assert!(
            home.join(aux_backup_name("config.yaml")).exists(),
            "committed debris retained"
        );
        drop(lock);
        let _recovered = ConfigWriteLock::acquire(home).expect("retry cleanup on fresh acquire");
        assert_no_aux_artifacts(home);
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), new_env);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), new_config);
    }

    /// Pair publish (G): a failure between the two renames (fault
    /// seam) restores BOTH files byte-identical, leaves no staged
    /// or backup artifacts, and the error body never carries
    /// either secret value.
    #[test]
    fn aux_pair_publish_failure_restores_both_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let env_before: &[u8] = b"HERMES_AUX_VISION_API_KEY=old-test-key-value\nEXISTING=keep-me\n";
        let config_before: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        std::fs::write(home.join(".env"), env_before).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_before).expect("seed config");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(home.join(".env"), std::fs::Permissions::from_mode(0o640))
                .expect("set original env mode");
            std::fs::set_permissions(
                home.join("config.yaml"),
                std::fs::Permissions::from_mode(0o644),
            )
            .expect("set original config mode");
        }
        let new_secret = "pair-publish-new-secret-value";
        let new_env = format!("HERMES_AUX_VISION_API_KEY={new_secret}\nEXISTING=keep-me\n");
        let _lock = ConfigWriteLock::acquire(home).expect("lock profile");
        let err = publish_aux_pair(
            home,
            new_env.as_bytes(),
            b"auxiliary:\n  vision:\n    provider: google\n",
            [Some(0o600), Some(0o600)],
            true,
        )
        .expect_err("injected second-rename fault must fail the publish");
        let text = err.to_string();
        assert!(text.contains("previous pair is intact"));
        assert!(
            !text.contains(new_secret),
            "error must never echo the new secret"
        );
        assert!(
            !text.contains("old-test-key-value"),
            "error must never echo the existing secret"
        );
        assert_eq!(
            std::fs::read(home.join(".env")).expect(".env after"),
            env_before,
            ".env restored byte-identical"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config after"),
            config_before,
            "config.yaml restored byte-identical"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |name| {
                std::fs::metadata(home.join(name))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777
            };
            assert_eq!(mode(".env"), 0o640);
            assert_eq!(mode("config.yaml"), 0o644);
        }
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn aux_pair_rollback_preserves_and_restores_relative_symlinks() {
        use std::os::unix::fs::MetadataExt as _;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let env_link = home.join(".env");
        let config_link = home.join("config.yaml");
        std::fs::write(home.join("original-env"), b"ORIGINAL=1\n").unwrap();
        std::fs::write(home.join("original-config"), b"model: prior\n").unwrap();
        aux_symlink(Path::new("original-env"), &env_link).unwrap();
        aux_symlink(Path::new("original-config"), &config_link).unwrap();
        let inode = std::fs::symlink_metadata(&config_link).unwrap().ino();
        let _lock = ConfigWriteLock::acquire(home).unwrap();

        let error = publish_aux_pair(home, b"NEXT=1\n", b"model: next\n", [None; 2], true)
            .expect_err("second rename fails after the first changed its destination");
        assert!(error.to_string().contains("previous pair is intact"));
        assert_eq!(
            std::fs::read_link(&env_link).unwrap(),
            Path::new("original-env")
        );
        assert_eq!(
            std::fs::read_link(&config_link).unwrap(),
            Path::new("original-config")
        );
        assert_eq!(
            std::fs::symlink_metadata(&config_link).unwrap().ino(),
            inode
        );
        assert_eq!(
            std::fs::read(home.join("original-env")).unwrap(),
            b"ORIGINAL=1\n"
        );
        assert_eq!(
            std::fs::read(home.join("original-config")).unwrap(),
            b"model: prior\n"
        );
        assert_no_aux_artifacts(home);
    }

    #[cfg(unix)]
    #[test]
    fn aux_legacy_journals_preserve_unpublished_links_and_never_write_through_new_links() {
        for has_manifest in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let home = dir.path();
            let env = home.join(".env");
            let config = home.join("config.yaml");
            std::fs::write(home.join("original-config"), b"model: prior\n").unwrap();
            std::fs::write(home.join("unrelated"), b"leave intact").unwrap();
            aux_symlink(Path::new("original-config"), &config).unwrap();
            aux_symlink(Path::new("unrelated"), &env).unwrap();
            std::fs::write(home.join(aux_backup_name(".env")), b"ORIGINAL=1\n").unwrap();
            std::fs::write(home.join(aux_backup_name("config.yaml")), b"model: prior\n").unwrap();
            std::fs::write(home.join(aux_staged_name("config.yaml")), b"model: next\n").unwrap();
            if has_manifest {
                seed_prepared_manifest(home, true, true);
            }
            let _lock = ConfigWriteLock::acquire(home).unwrap();
            assert_eq!(
                std::fs::read_link(config).unwrap(),
                Path::new("original-config")
            );
            assert!(std::fs::symlink_metadata(&env).unwrap().is_file());
            assert_eq!(std::fs::read(env).unwrap(), b"ORIGINAL=1\n");
            assert_eq!(
                std::fs::read(home.join("unrelated")).unwrap(),
                b"leave intact"
            );
            assert_no_aux_artifacts(home);
        }
    }

    /// Pair-publish recovery (G): artifacts from a publish that
    /// died mid-renames (new `.env` landed, config staged never
    /// renamed, both backups present) are rolled back to the
    /// backups at the start of the next publish, which then
    /// succeeds cleanly.
    #[test]
    fn aux_pair_publish_recovers_incomplete_previous_publish() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let env_before: &[u8] = b"HERMES_AUX_VISION_API_KEY=old-test-key-value\n";
        let config_before: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        // Half-switched state: `.env` already renamed, config not.
        std::fs::write(
            home.join(".env"),
            b"HERMES_AUX_VISION_API_KEY=half-switched\n",
        )
        .expect("half-switched env");
        std::fs::write(home.join("config.yaml"), config_before).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_before).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_before).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), b"partial-stage")
            .expect("config staged");
        let new_env: &[u8] = b"HERMES_AUX_VISION_API_KEY=recovered-test-key\n";
        let new_config: &[u8] = b"auxiliary:\n  vision:\n    provider: google\n";
        ConfigWriteLock::acquire(home)
            .expect("recover prior publish")
            .publish_aux_pair(new_env, new_config)
            .expect("next publish recovers then succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect(".env after"),
            new_env,
            "recovery publish lands the new .env"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config after"),
            new_config,
            "recovery publish lands the new config"
        );
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    fn assert_no_aux_artifacts(home: &Path) {
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    fn seed_prepared_manifest(home: &Path, env_existed: bool, config_existed: bool) {
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "test-generation".to_owned(),
                env_existed,
                config_existed,
                phase: AuxPhase::Prepared,
            },
        )
        .expect("seed manifest");
    }

    #[test]
    fn recovery_waits_until_the_current_writer_releases_the_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let held = ConfigWriteLock::acquire(home).expect("first writer");
        let path = home.join("config.yaml");
        let prior = b"model: prior\n";
        let uncommitted = b"model: interrupted\n";
        std::fs::write(home.join("config.yaml.hermes-bak"), prior).unwrap();
        std::fs::write(&path, uncommitted).unwrap();
        seed_prepared_manifest(home, false, true);

        let (tx, rx) = std::sync::mpsc::channel();
        let other_home = home.to_path_buf();
        let writer = std::thread::spawn(move || {
            let guard = ConfigWriteLock::acquire(&other_home);
            tx.send(guard).expect("report lock result");
        });
        assert!(matches!(
            rx.recv_timeout(std::time::Duration::from_millis(150)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        assert_eq!(std::fs::read(&path).unwrap(), uncommitted);
        assert!(ConfigWriteLock::recovery_pending(home).unwrap());
        drop(held);

        let _recovered = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("waiting writer finished")
            .expect("waiting writer recovered the journal");
        assert_eq!(std::fs::read(path).unwrap(), prior);
        assert_no_aux_artifacts(home);
        writer.join().expect("writer thread");
    }

    /// Generation recovery (H7): every crash-state combination
    /// rolls back to the exact prior pair, including recorded
    /// absence. Legacy no-manifest shapes keep their semantics:
    /// the remaining config stage identifies a partially published env,
    /// while staged-only and backup-only leave destinations authoritative.
    #[test]
    fn aux_recovery_crash_state_combinations() {
        let env_prior: &[u8] = b"HERMES_AUX_VISION_API_KEY=prior-key\n";
        let config_prior: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        let env_new: &[u8] = b"HERMES_AUX_VISION_API_KEY=half-switched-key\n";
        let config_new: &[u8] = b"auxiliary:\n  vision:\n    provider: google\n";

        // Staged-only: crash before backups/manifest; the renames
        // never started, so destinations stay byte-identical.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_prior).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-staged"), env_new).expect("staged env");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        ConfigWriteLock::acquire(home).expect("staged-only recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Backup-only, legacy (no manifest): crash after backups,
        // before any rename; destinations are still the prior pair.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_prior).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        ConfigWriteLock::acquire(home).expect("backup-only recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Both artifacts, legacy (no manifest): `.env` renamed,
        // config staged; restore env and leave config authoritative.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("half-switched env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        ConfigWriteLock::acquire(home).expect("legacy both recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Prepared manifest, both renames landed, crash before
        // commit: the new pair is on disk but uncommitted, so
        // recovery restores the prior pair from backups.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_new).expect("new config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        seed_prepared_manifest(home, true, true);
        ConfigWriteLock::acquire(home).expect("prepared recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Prepared manifest with `.env` previously absent: the
        // half-published `.env` is deleted, prior config restored.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        seed_prepared_manifest(home, false, true);
        ConfigWriteLock::acquire(home).expect("prepared-absent recovery");
        assert!(
            !home.join(".env").exists(),
            "previously-absent .env removed by rollback"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Committed manifest: the new pair stands; leftover
        // backups are cleanup debris.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_new).expect("new config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "test-generation".to_owned(),
                env_existed: true,
                config_existed: true,
                phase: AuxPhase::Committed,
            },
        )
        .expect("seed committed manifest");
        ConfigWriteLock::acquire(home).expect("committed recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_new);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_new
        );
        assert_no_aux_artifacts(home);
    }

    /// Generation recovery (H7): a rollback rename that cannot
    /// land (destination replaced by a non-empty directory) fails
    /// closed — named error, every artifact retained for a later
    /// retry, and no secret in the error body.
    #[test]
    fn aux_recovery_failed_rollback_retains_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env.hermes-bak"),
            b"HERMES_AUX_VISION_API_KEY=backup-secret-value\n",
        )
        .expect("env backup");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n",
        )
        .expect("config backup");
        std::fs::write(
            home.join(".env.hermes-staged"),
            b"HERMES_AUX_VISION_API_KEY=staged-secret-value\n",
        )
        .expect("staged env");
        std::fs::write(
            home.join("config.yaml"),
            b"auxiliary:\n  vision:\n    provider: google\n",
        )
        .expect("seed config");
        // Fault: `.env` destination is now a non-empty directory,
        // so the rollback rename onto it must fail.
        std::fs::create_dir(home.join(".env")).expect("env dest dir");
        std::fs::write(home.join(".env").join("blocker"), b"x").expect("blocker file");
        seed_prepared_manifest(home, true, true);
        let err =
            ConfigWriteLock::acquire(home).expect_err("blocked rollback rename must fail recovery");
        let text = err.to_string();
        assert!(
            text.contains("auxiliary publish recovery failed (artifacts retained)"),
            "named recovery error: {text}"
        );
        assert!(
            !text.contains("backup-secret-value"),
            "error must never echo the backup secret"
        );
        assert!(
            !text.contains("staged-secret-value"),
            "error must never echo the staged secret"
        );
        for artifact in [
            ".env.hermes-bak",
            "config.yaml.hermes-bak",
            ".env.hermes-staged",
            "aux-pair-generation.json",
        ] {
            assert!(
                home.join(artifact).exists(),
                "artifact retained after failed rollback: {artifact}"
            );
        }
    }

    #[test]
    fn aux_recovery_second_file_rollback_failure_remains_retryable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env.hermes-bak"),
            b"HERMES_AUX_VISION_API_KEY=prior-env\n",
        )
        .expect("env backup");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n",
        )
        .expect("config backup");
        std::fs::write(home.join(".env"), b"HERMES_AUX_VISION_API_KEY=staged-env\n")
            .expect("new env");
        // Fault: `config.yaml` (second file) is blocked by a non-empty directory
        // after `.env` (first file) succeeds.
        std::fs::create_dir(home.join("config.yaml")).expect("config blocker dir");
        std::fs::write(home.join("config.yaml").join("blocker"), b"x").expect("blocker");
        seed_prepared_manifest(home, true, true);
        assert!(
            ConfigWriteLock::acquire(home).is_err(),
            "second file failure must fail closed"
        );
        assert!(
            home.join(".env.hermes-bak").exists(),
            "first backup must survive when second file fails"
        );
        // Clear the blocker and retry recovery: both files restore and clean up.
        std::fs::remove_dir_all(home.join("config.yaml")).expect("clear blocker");
        ConfigWriteLock::acquire(home).expect("retry recovery succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"HERMES_AUX_VISION_API_KEY=prior-env\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n"
        );
        assert_no_aux_artifacts(home);
    }

    #[test]
    fn aux_interrupted_staging_ignores_incomplete_backups() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let env_before = b"UNRELATED_SETTING=value\n";
        let config_before = b"auxiliary: {}\n";
        std::fs::write(home.join(".env"), env_before).unwrap();
        std::fs::write(home.join("config.yaml"), config_before).unwrap();
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "staging-crash".into(),
                env_existed: false,
                config_existed: false,
                phase: AuxPhase::Staging,
            },
        )
        .unwrap();
        std::fs::write(home.join(".env.hermes-bak"), b"partial").unwrap();
        std::fs::write(home.join("config.yaml.hermes-staged"), b"next").unwrap();

        ConfigWriteLock::acquire(home).expect("discard incomplete staging");
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), env_before);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            config_before
        );
        assert_no_aux_artifacts(home);
    }

    #[test]
    fn legacy_aux_recovery_keeps_destinations_when_neither_rename_started() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::write(home.join(".env"), b"PREVIOUS_SETTING=yes\n").unwrap();
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").unwrap();
        std::fs::write(home.join(".env.hermes-staged"), b"NEXT_SETTING=yes\n").unwrap();
        std::fs::write(
            home.join("config.yaml.hermes-staged"),
            b"auxiliary: {vision: {}}\n",
        )
        .unwrap();
        // Older writers could crash while copying the first backup.
        std::fs::write(home.join(".env.hermes-bak"), b"PREV").unwrap();

        ConfigWriteLock::acquire(home).expect("discard unstarted legacy generation");
        assert_eq!(
            std::fs::read(home.join(".env")).unwrap(),
            b"PREVIOUS_SETTING=yes\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            b"auxiliary: {}\n"
        );
        assert_no_aux_artifacts(home);
    }

    #[test]
    fn aux_failed_manifest_replacement_preserves_prepared_generation() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        seed_prepared_manifest(home, true, false);
        let authoritative = std::fs::read(home.join(AUX_MANIFEST_NAME)).unwrap();
        std::fs::create_dir(home.join(AUX_MANIFEST_TEMP)).unwrap();
        let mut generation = read_aux_manifest(home).unwrap().unwrap();
        generation.phase = AuxPhase::Committed;

        assert!(write_aux_manifest(home, &generation).is_err());
        assert_eq!(
            std::fs::read(home.join(AUX_MANIFEST_NAME)).unwrap(),
            authoritative
        );
        assert!(read_aux_manifest(home).unwrap().unwrap().phase == AuxPhase::Prepared);
    }

    #[test]
    fn aux_crash_during_rollback_cleanup_does_not_need_removed_backup() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let original = b"PRESERVED_SETTING=yes\n";
        std::fs::write(home.join(".env.hermes-bak"), original).unwrap();
        std::fs::write(home.join(".env"), b"SWITCHED_SETTING=yes\n").unwrap();
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").unwrap();
        seed_prepared_manifest(home, true, false);
        let mut interrupted = read_aux_manifest(home).unwrap().unwrap();
        rollback_aux_pair(home, &mut interrupted).unwrap();

        // A crash can leave the first backup gone and the manifest intact.
        std::fs::rename(
            home.join(".env.hermes-bak"),
            home.join("removed-during-cleanup"),
        )
        .unwrap();
        ConfigWriteLock::acquire(home).expect("finish cleanup without the dropped backup");
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), original);
        assert!(!home.join("config.yaml").exists());
        assert_no_aux_artifacts(home);
    }

    #[test]
    #[cfg(unix)]
    fn aux_retry_recreates_env_rollback_file_with_private_permissions() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let backup = home.join(".env.hermes-bak");
        std::fs::write(&backup, b"PRESERVED_SETTING=yes\n").unwrap();
        std::fs::set_permissions(&backup, std::fs::Permissions::from_mode(0o600)).unwrap();
        let leftover = home.join(".env.hermes-rollback");
        std::fs::write(&leftover, b"unrelated stale staging bytes").unwrap();
        std::fs::set_permissions(&leftover, std::fs::Permissions::from_mode(0o644)).unwrap();
        seed_prepared_manifest(home, true, false);

        ConfigWriteLock::acquire(home).unwrap();
        let env = home.join(".env");
        assert_eq!(std::fs::read(&env).unwrap(), b"PRESERVED_SETTING=yes\n");
        assert_eq!(
            std::fs::metadata(env).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    /// Generation recovery (H7): a normal publish lands both
    /// files and leaves no artifacts behind — the committed
    /// manifest is cleaned up with the backups.
    #[test]
    fn aux_normal_publish_leaves_no_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), b"EXISTING=keep-me\n").expect("seed env");
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").expect("seed config");
        ConfigWriteLock::acquire(home)
            .expect("lock profile")
            .publish_aux_pair(
                b"HERMES_AUX_VISION_API_KEY=published-secret\nEXISTING=keep-me\n",
                b"auxiliary:\n  vision:\n    provider: google\n",
            )
            .expect("publish succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"HERMES_AUX_VISION_API_KEY=published-secret\nEXISTING=keep-me\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            b"auxiliary:\n  vision:\n    provider: google\n"
        );
        assert_no_aux_artifacts(home);
    }
}
