//! Symlink-alias refusals at the store boundary (Constraint 1):
//! a symlinked `state.db` or symlinked profile directory resolving
//! onto the Python live DB — or outside its own directory — is
//! refused before any lock or DB file is touched. All targets are
//! throwaway files inside `TempDir`s shaped like the Python home;
//! the real Python live DB is never opened.

use std::path::Path;

use hermes_store::{ReadOnlyStore, StoreHolder};

/// Build `<base>/victim/.hermes/state.db` as a real (empty) file:
/// the Python-live-shaped target the lexical guard cannot see
/// through a symlink.
fn python_shaped_db(base: &Path) -> std::path::PathBuf {
    let db = base.join("victim").join(".hermes").join("state.db");
    std::fs::create_dir_all(db.parent().expect("parent")).expect("mkdir");
    std::fs::write(&db, b"").expect("seed empty target");
    db
}

fn symlink_unix(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).expect("symlink");
    #[cfg(not(unix))]
    {
        let _ = (target, link);
        panic!("symlink alias tests require unix");
    }
}

#[test]
fn symlinked_state_db_to_python_live_target_is_refused_before_touching_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = python_shaped_db(dir.path());
    let home = dir.path().join("profile");
    std::fs::create_dir_all(&home).expect("profile dir");
    let link = home.join("state.db");
    symlink_unix(&target, &link);

    let err = match StoreHolder::open_own_db(&link) {
        Ok(_) => panic!("symlinked alias to Python live DB must refuse"),
        Err(e) => e,
    };
    let message = err.to_string();
    assert!(message.contains("Python live database"), "{message}");
    assert!(message.contains("resolving to"), "{message}");
    // Nothing was created at the target: no lock sidecar, no WAL.
    let target_dir = target.parent().expect("target dir");
    assert!(
        !target_dir.join("state.db.writer.lock").exists(),
        "writer lock must not be created through the alias"
    );
    assert_eq!(
        std::fs::metadata(&target).expect("target metadata").len(),
        0,
        "target DB bytes untouched"
    );
}

#[test]
fn symlinked_profile_dir_to_python_live_home_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = python_shaped_db(dir.path());
    let python_home = target.parent().expect("python home");
    let profiles = dir.path().join("root").join("profiles");
    std::fs::create_dir_all(&profiles).expect("profiles dir");
    let alias_home = profiles.join("alias");
    symlink_unix(python_home, &alias_home);

    let err = match StoreHolder::open_own_db(&alias_home.join("state.db")) {
        Ok(_) => panic!("symlinked profile dir onto Python live home must refuse"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("Python live database"), "{err}");
}

#[test]
fn symlinked_state_db_outside_its_home_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Ordinary non-Python target in another directory: still an
    // escape from the expected profile home.
    let other = dir.path().join("other").join("state.db");
    std::fs::create_dir_all(other.parent().expect("parent")).expect("mkdir");
    std::fs::write(&other, b"").expect("seed");
    let home = dir.path().join("profile");
    std::fs::create_dir_all(&home).expect("profile dir");
    let link = home.join("state.db");
    symlink_unix(&other, &link);

    let err = match StoreHolder::open_own_db(&link) {
        Ok(_) => panic!("state.db aliasing a DB outside its home must refuse"),
        Err(e) => e,
    };
    let message = err.to_string();
    assert!(message.contains("outside its profile"), "{message}");
    assert!(
        !other.with_file_name("state.db.writer.lock").exists(),
        "no lock file created at the alias target"
    );
}

#[test]
fn dangling_symlink_state_db_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("profile");
    std::fs::create_dir_all(&home).expect("profile dir");
    let link = home.join("state.db");
    let missing = dir.path().join("nowhere").join("state.db");
    symlink_unix(&missing, &link);

    let err = match StoreHolder::open_own_db(&link) {
        Ok(_) => panic!("dangling state.db symlink must refuse, not create its target"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("refusing"), "{err}");
    assert!(
        !missing.exists(),
        "opening must not mint the dangling symlink's target"
    );
}

#[test]
fn read_only_door_refuses_symlink_to_python_live_target() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = python_shaped_db(dir.path());
    let home = dir.path().join("profile");
    std::fs::create_dir_all(&home).expect("profile dir");
    let link = home.join("state.db");
    symlink_unix(&target, &link);

    let err = ReadOnlyStore::open_read_only(&link).expect_err("reader door must refuse the alias");
    assert!(err.to_string().contains("Python live database"), "{err}");
}

#[cfg(unix)]
#[test]
fn hardlinked_state_db_is_refused_by_both_doors() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Owner profile with a real DB file.
    let home = dir.path().join("profile");
    std::fs::create_dir_all(&home).expect("profile dir");
    let db = home.join("state.db");
    let holder = StoreHolder::open_own_db(&db).expect("seed owned db");
    drop(holder);
    // A hardlink alias in another directory: canonical checks see
    // only the supplied pathname, whose directory is self-consistent,
    // so only the nlink policy can refuse this.
    let alias_dir = dir.path().join("elsewhere");
    std::fs::create_dir_all(&alias_dir).expect("alias dir");
    let alias = alias_dir.join("state.db");
    std::fs::hard_link(&db, &alias).expect("hardlink alias");

    let err = match StoreHolder::open_own_db(&alias) {
        Ok(_) => panic!("hardlinked alias must refuse at the writer door"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("hard links"), "{err}");

    let err = ReadOnlyStore::open_read_only(&alias).expect_err("reader door must refuse");
    assert!(err.to_string().contains("hard links"), "{err}");

    // The original single-path DB itself now also has nlink 2 (the
    // alias exists), so it refuses too until the alias is removed;
    // removing the alias restores normal opens.
    std::fs::remove_file(&alias).expect("remove alias");
    let _holder = StoreHolder::open_own_db(&db).expect("single-link db opens again");
}

#[test]
fn normal_tempdir_db_still_opens() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("profile").join("state.db");
    let holder = StoreHolder::open_own_db(&db).expect("normal TempDir DB opens");
    holder
        .with_connection(|conn| {
            let version: i64 =
                conn.query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
                    row.get(0)
                })?;
            Ok(version)
        })
        .expect("schema readable");
    drop(holder);
    // Reopen also passes the canonical guard (existing real file).
    let _holder = StoreHolder::open_own_db(&db).expect("reopen opens");
}
