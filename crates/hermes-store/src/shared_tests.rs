use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId};
use rusqlite::Connection;

use crate::holder::writer_lock_path;
use crate::portability::{
    PortabilityError, export_snapshot, open_backup_source, snapshot_db_readonly,
};
use crate::{
    MessageRepo, ReadOnlyStore, SessionRepo, StoreError, StoreHolder, StoreLockState,
    StoreMaintenanceGuard, WritePatience, probe_store_lock,
};

const ACTOR: &str = "HERMES_STORE_TEST_ACTOR";
const DB: &str = "HERMES_STORE_TEST_DB";
const PAUSE: &str = "HERMES_STORE_TEST_PAUSE";
const PAUSE_PATH: &str = "HERMES_STORE_TEST_PAUSE_PATH";
const SIGNAL: &str = "HERMES_STORE_EVENT ";
const WAIT: Duration = Duration::from_secs(15);
const SESSION: &str = "shared-session";

fn send_event(event: &str) {
    println!("{SIGNAL}{event}");
    std::io::stdout().flush().expect("flush child event");
}

fn child_barrier() {
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .expect("read parent command");
    assert_eq!(line.trim(), "go");
}

pub(crate) fn pause_at(event: &str, path: &Path) {
    static PAUSED: AtomicBool = AtomicBool::new(false);
    if std::env::var(PAUSE).as_deref() == Ok(event)
        && std::env::var_os(PAUSE_PATH).is_some_and(|expected| Path::new(&expected) == path)
        && !PAUSED.swap(true, Ordering::Relaxed)
    {
        send_event(event);
        child_barrier();
    }
}

struct Process {
    child: Child,
    control: ChildStdin,
    events: Receiver<String>,
}

impl Process {
    fn start(action: &str, db: &Path, pause: Option<(&str, &Path)>) -> Self {
        let mut command = Command::new(std::env::current_exe().expect("test binary"));
        command
            .args(["--exact", "shared_tests::child", "--nocapture"])
            .env(ACTOR, action)
            .env(DB, db)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        if let Some((point, path)) = pause {
            command.env(PAUSE, point).env(PAUSE_PATH, path);
        }
        let mut child = command.spawn().expect("start child");
        let control = child.stdin.take().expect("child stdin");
        let stdout = child.stdout.take().expect("child stdout");
        let (send, events) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let line = line.expect("child output");
                if let Some((_, event)) = line.split_once(SIGNAL) {
                    if send.send(event.to_owned()).is_err() {
                        break;
                    }
                } else if !line.is_empty() {
                    eprintln!("{line}");
                }
            }
        });
        let process = Self {
            child,
            control,
            events,
        };
        process.event("start");
        process
    }

    fn event(&self, expected: &str) {
        let actual = self.events.recv_timeout(WAIT).unwrap_or_else(|err| {
            panic!("child {} did not report {expected}: {err}", self.child.id())
        });
        assert_eq!(actual, expected, "child {}", self.child.id());
    }

    fn go(&mut self) {
        writeln!(self.control, "go").expect("release child");
    }

    fn finish(mut self) {
        self.event("done");
        assert!(self.child.wait().expect("reap child").success());
    }

    fn kill(mut self) {
        self.child.kill().expect("SIGKILL child");
        assert_eq!(
            self.child.wait().expect("reap child").signal(),
            Some(libc::SIGKILL)
        );
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[test]
fn child() {
    let Ok(action) = std::env::var(ACTOR) else {
        return;
    };
    let path = PathBuf::from(std::env::var_os(DB).expect("fixture path"));
    send_event("start");
    child_barrier();
    match action.as_str() {
        "shared" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            assert_eq!(
                holder.schema_version().unwrap(),
                crate::schema::SCHEMA_VERSION
            );
            send_event("opened");
            child_barrier();
            drop(holder);
        }
        "shared refuses" => match StoreHolder::open_shared_db(&path) {
            Err(StoreError::StoreInUse { detail, .. }) => {
                assert!(detail.contains("needs it to itself"), "{detail}");
            }
            Err(err) => panic!("expected store in use, got {err}"),
            Ok(_) => panic!("shared open should refuse"),
        },
        "replaced" => match StoreHolder::open_shared_db(&path) {
            Err(StoreError::FileReplaced { .. }) => {}
            Err(err) => panic!("expected identity refusal, got {err}"),
            Ok(_) => panic!("replaced path was accepted"),
        },
        "legacy" => {
            let holder = StoreHolder::open_own_db(&path).unwrap();
            send_event("opened");
            child_barrier();
            drop(holder);
        }
        "legacy refuses" => {
            assert!(matches!(
                StoreHolder::open_own_db_patience(&path, 0.15),
                Err(StoreError::WriterLockHeld { .. })
            ));
        }
        "append" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            send_event("opened");
            child_barrier();
            let sid = SessionId::new(SESSION);
            for idx in 0..20 {
                write_message(
                    &holder,
                    &sid,
                    &format!("needle {} {idx}", std::process::id()),
                );
            }
        }
        "retry" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            send_event("opened");
            child_barrier();
            holder
                .write_transaction(WritePatience::Routine, |conn| {
                    conn.execute(
                        "UPDATE state_meta SET value = value + 1 WHERE key = 'commits'",
                        [],
                    )?;
                    Ok(())
                })
                .unwrap();
        }
        "arrivals" => {
            for _ in 0..10 {
                let holder = StoreHolder::open_shared_db(&path).unwrap();
                send_event("opened");
                child_barrier();
                drop(holder);
            }
        }
        "export refuses overwrite" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            let output = path.with_file_name("export.db");
            assert!(matches!(
                export_snapshot(&holder, &output),
                Err(PortabilityError::OutputExists { .. })
            ));
        }
        "maintenance" => {
            let mut guard = StoreMaintenanceGuard::try_acquire(&path).unwrap();
            send_event("exclusive");
            child_barrier();
            guard
                .with_connection(|conn| {
                    conn.execute_batch("VACUUM")?;
                    Ok(())
                })
                .unwrap();
        }
        "maintenance refuses" => {
            let started = Instant::now();
            assert!(matches!(
                StoreMaintenanceGuard::try_acquire(&path),
                Err(StoreError::StoreInUse { .. })
            ));
            assert!(started.elapsed() < Duration::from_secs(2));
        }
        "claim" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            let claim = holder.claim_conversation(&SessionId::new(SESSION)).unwrap();
            send_event("claimed");
            child_barrier();
            write_message(&holder, claim.session_id(), "from the other process");
        }
        "titled" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            send_event("opened");
            child_barrier();
            let record = holder
                .find_or_create_titled_session(
                    &request(&format!("titled-{}", std::process::id())),
                    "Same title",
                    None,
                )
                .unwrap();
            holder.claim_conversation(&record.session_id).ok();
        }
        "claim cycles" => {
            let holder = StoreHolder::open_shared_db(&path).unwrap();
            send_event("opened");
            child_barrier();
            let sid = SessionId::new(SESSION);
            let mut held = 0;
            while held < 200 {
                match holder.claim_conversation(&sid) {
                    Ok(_claim) => {
                        held += 1;
                        // Not atomic on purpose: only the claim keeps
                        // the two processes' updates apart.
                        let counter = path.with_file_name("counter");
                        let value: u32 =
                            std::fs::read_to_string(&counter).unwrap().parse().unwrap();
                        std::fs::write(&counter, (value + 1).to_string()).unwrap();
                    }
                    Err(StoreError::ConversationBusy { .. }) => std::thread::yield_now(),
                    Err(err) => panic!("claim failed: {err}"),
                }
            }
        }
        #[cfg(target_os = "linux")]
        "sqlite locks present" => {
            for (path, start, len) in [
                (path.clone(), 0, 0),
                (path.with_file_name("state.db-shm"), 120, 9),
            ] {
                use std::os::fd::AsRawFd as _;
                let file = std::fs::File::open(path).unwrap();
                let mut lock = libc::flock {
                    l_type: libc::F_WRLCK as libc::c_short,
                    l_whence: libc::SEEK_SET as libc::c_short,
                    l_start: start,
                    l_len: len,
                    l_pid: 0,
                };
                // SAFETY: valid descriptor and writable flock structure.
                assert_eq!(
                    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETLK, &mut lock) },
                    0
                );
                assert_eq!(lock.l_type, libc::F_RDLCK as libc::c_short);
            }
        }
        other => panic!("unexpected action {other}"),
    }
    send_event("done");
}

fn fixture() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("state.db");
    (dir, path)
}

fn create(path: &Path) {
    drop(StoreHolder::open_own_db(path).expect("create store"));
}

fn request(id: &str) -> EnsureSessionRequest {
    EnsureSessionRequest {
        session_id: SessionId::new(id),
        source: "tui".to_owned(),
        parent_session_id: None,
        model: None,
        user_id: None,
        session_key: None,
    }
}

fn seed_session(holder: &StoreHolder) -> SessionId {
    holder.ensure_session(&request(SESSION)).unwrap();
    SessionId::new(SESSION)
}

fn write_message(holder: &StoreHolder, sid: &SessionId, text: &str) {
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: sid.clone(),
            messages: vec![MessageRecord {
                role: "user".to_owned(),
                content: Some(text.to_owned()),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 1_700_000_100.0,
                message_uid: None,
            }],
        })
        .unwrap();
}

#[test]
fn two_cold_starts_share_one_complete_initialization() {
    let (_dir, path) = fixture();
    let mut first = Process::start("shared", &path, Some(("before setup", &path)));
    first.go();
    first.event("before setup");
    let mut second = Process::start("shared", &path, Some(("admission busy", &path)));
    second.go();
    second.event("admission busy");
    first.go();
    first.event("opened");
    second.go();
    second.event("opened");
    assert_eq!(probe_store_lock(&path).unwrap(), StoreLockState::Shared);
    first.go();
    second.go();
    first.finish();
    second.finish();
    for lock in [
        writer_lock_path(&path),
        path.with_file_name("state.db.writer.lock.admission"),
    ] {
        assert_eq!(
            lock.symlink_metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}

#[test]
fn healthy_open_needs_no_sqlite_write_lock() {
    let (_dir, path) = fixture();
    create(&path);
    let raw = Connection::open(&path).unwrap();
    raw.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut second = Process::start("shared", &path, None);
    second.go();
    second.event("opened");
    raw.execute_batch("ROLLBACK").unwrap();
    second.go();
    second.finish();
}

#[test]
fn two_healthy_holders_keep_every_message() {
    let (_dir, path) = fixture();
    {
        let holder = StoreHolder::open_own_db(&path).unwrap();
        seed_session(&holder);
    }
    let mut a = Process::start("append", &path, Some(("write started", &path)));
    let mut b = Process::start("append", &path, Some(("write busy", &path)));
    a.go();
    b.go();
    a.event("opened");
    b.event("opened");
    a.go();
    a.event("write started");
    b.go();
    b.event("write busy");
    a.go();
    a.finish();
    b.go();
    b.finish();
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    holder.with_connection(|conn| {
        let (total, positions, uids): (i64, i64, i64) = conn.query_row(
            "SELECT COUNT(*), COUNT(DISTINCT display_order), COUNT(DISTINCT message_uid) FROM messages",
            [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        assert_eq!((total, positions, uids), (40, 40, 40));
        let counted: i64 = conn.query_row("SELECT message_count FROM sessions", [], |r| r.get(0))?;
        let indexed: i64 = conn.query_row("SELECT COUNT(*) FROM messages_fts WHERE messages_fts MATCH 'needle'", [], |r| r.get(0))?;
        assert_eq!((counted, indexed), (40, 40));
        Ok(())
    }).unwrap();
}

#[test]
fn legacy_writer_and_shared_holder_exclude_each_other_in_both_orders() {
    let (_dir, path) = fixture();
    let mut old = Process::start("legacy", &path, None);
    old.go();
    old.event("opened");
    assert_eq!(probe_store_lock(&path).unwrap(), StoreLockState::Exclusive);
    let mut new = Process::start("shared refuses", &path, None);
    new.go();
    new.finish();
    old.go();
    old.finish();

    let mut new = Process::start("shared", &path, None);
    new.go();
    new.event("opened");
    let mut old = Process::start("legacy refuses", &path, None);
    old.go();
    old.finish();
    new.go();
    new.finish();
    assert_eq!(probe_store_lock(&path).unwrap(), StoreLockState::Free);
}

#[test]
fn sigkill_releases_the_lifetime_flock() {
    let (_dir, path) = fixture();
    let mut holder = Process::start("shared", &path, None);
    holder.go();
    holder.event("opened");
    assert!(matches!(
        StoreMaintenanceGuard::try_acquire(&path),
        Err(StoreError::StoreInUse { .. })
    ));
    holder.kill();
    assert_eq!(probe_store_lock(&path).unwrap(), StoreLockState::Free);
    StoreMaintenanceGuard::try_acquire(&path).unwrap();
}

#[test]
fn killed_migration_rolls_back_data_and_next_open_finishes_it() {
    let (_dir, path) = fixture();
    {
        let holder = StoreHolder::open_own_db(&path).unwrap();
        seed_session(&holder);
        holder
            .with_connection(|conn| {
                conn.execute_batch(
                    "UPDATE schema_version SET version = 19;
                 DELETE FROM state_meta WHERE key = 'schema_repairs_applied';
                 UPDATE sessions SET input_tokens = 7;",
                )?;
                Ok(())
            })
            .unwrap();
    }
    let mut worker = Process::start("shared", &path, Some(("migration before marker", &path)));
    worker.go();
    worker.event("migration before marker");
    worker.kill();
    let raw = Connection::open(&path).unwrap();
    assert_eq!(
        raw.query_row("SELECT version FROM schema_version", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        19
    );
    assert_eq!(
        raw.query_row("SELECT COUNT(*) FROM session_model_usage", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    drop(raw);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    holder
        .with_connection(|conn| {
            let tokens: i64 =
                conn.query_row("SELECT input_tokens FROM session_model_usage", [], |r| {
                    r.get(0)
                })?;
            assert_eq!(tokens, 7);
            assert_eq!(
                conn.query_row("SELECT version FROM schema_version", [], |r| r
                    .get::<_, i64>(0))?,
                crate::schema::SCHEMA_VERSION
            );
            Ok(())
        })
        .unwrap();
}

#[test]
fn maintenance_is_bounded_during_arrivals_and_excludes_other_maintenance() {
    let (_dir, path) = fixture();
    create(&path);
    let mut arrivals = Process::start("arrivals", &path, None);
    arrivals.go();
    for _ in 0..10 {
        arrivals.event("opened");
        let started = Instant::now();
        assert!(matches!(
            StoreMaintenanceGuard::try_acquire(&path),
            Err(StoreError::StoreInUse { .. })
        ));
        assert!(started.elapsed() < Duration::from_secs(2));
        arrivals.go();
    }
    arrivals.finish();
    let mut operator = Process::start("maintenance", &path, None);
    operator.go();
    operator.event("exclusive");
    let mut other = Process::start("maintenance refuses", &path, None);
    other.go();
    other.finish();
    // A chat that starts now waits and then opens.
    let mut opener = Process::start("shared", &path, Some(("admission busy", &path)));
    opener.go();
    opener.event("admission busy");
    operator.go();
    operator.finish();
    opener.go();
    opener.event("opened");
    opener.go();
    opener.finish();
}

#[test]
fn raw_immediate_lock_forces_one_retry_and_one_commit() {
    let (_dir, path) = fixture();
    {
        let store = StoreHolder::open_own_db(&path).unwrap();
        store
            .with_connection(|conn| {
                conn.execute("INSERT INTO state_meta VALUES ('commits', '0')", [])?;
                Ok(())
            })
            .unwrap();
    }
    let raw = Connection::open(&path).unwrap();
    raw.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut worker = Process::start("retry", &path, Some(("write busy", &path)));
    worker.go();
    worker.event("opened");
    let started = Instant::now();
    worker.go();
    worker.event("write busy");
    assert!(started.elapsed() >= Duration::from_secs(1));
    raw.execute_batch("ROLLBACK").unwrap();
    worker.go();
    worker.finish();
    let commits: String = raw
        .query_row(
            "SELECT value FROM state_meta WHERE key = 'commits'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(commits, "1");
}

#[test]
fn replaced_lock_inode_is_refused_after_acquisition() {
    let (_dir, path) = fixture();
    create(&path);
    let lock = writer_lock_path(&path);
    let original = lock.symlink_metadata().unwrap().ino();
    let mut worker = Process::start("replaced", &path, Some(("writer descriptor", &lock)));
    worker.go();
    worker.event("writer descriptor");
    std::fs::rename(&lock, lock.with_extension("old")).unwrap();
    std::fs::write(&lock, "").unwrap();
    assert_ne!(lock.symlink_metadata().unwrap().ino(), original);
    worker.go();
    worker.finish();
}

#[test]
fn replaced_database_inode_is_refused_after_acquisition() {
    let (_dir, path) = fixture();
    create(&path);
    let other = path.with_file_name("other.db");
    create(&other);
    let lock = writer_lock_path(&path);
    let mut worker = Process::start("replaced", &path, Some(("writer descriptor", &lock)));
    worker.go();
    worker.event("writer descriptor");
    std::fs::rename(&path, path.with_extension("old")).unwrap();
    std::fs::rename(&other, &path).unwrap();
    worker.go();
    worker.finish();
}

#[test]
fn probes_create_nothing_and_lock_symlinks_are_refused() {
    let (_dir, path) = fixture();
    assert_eq!(probe_store_lock(&path).unwrap(), StoreLockState::Free);
    assert_eq!(path.parent().unwrap().read_dir().unwrap().count(), 0);
    let lock = writer_lock_path(&path);
    let other = path.with_file_name("unrelated");
    std::fs::write(&other, "keep").unwrap();
    symlink(&other, lock).unwrap();
    assert!(probe_store_lock(&path).is_err());
    assert!(StoreHolder::open_own_db(&path).is_err());
    assert!(StoreHolder::open_shared_db(&path).is_err());
    assert_eq!(std::fs::read_to_string(other).unwrap(), "keep");
    assert!(!path.exists());
}

#[test]
fn incomplete_schema_refuses_setup_during_shared_use_then_repairs() {
    let (_dir, path) = fixture();
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let raw = Connection::open(&path).unwrap();
    raw.execute_batch("UPDATE state_meta SET value = 'v16' WHERE key = 'schema_repairs_applied'")
        .unwrap();
    let started = Instant::now();
    assert!(matches!(
        StoreHolder::open_shared_db(&path),
        Err(StoreError::StoreInUse { detail, .. }) if detail.contains("must be prepared")
    ));
    assert!(started.elapsed() < Duration::from_secs(2));
    drop(holder);
    drop(raw);
    let opened = StoreHolder::open_shared_db(&path).unwrap();
    opened
        .with_connection(|conn| {
            let marker: String = conn.query_row(
                "SELECT value FROM state_meta WHERE key = 'schema_repairs_applied'",
                [],
                |r| r.get(0),
            )?;
            assert!(crate::holder::repairs_marker_complete(&marker));
            Ok(())
        })
        .unwrap();
}

#[test]
fn repairs_missing_objects_uid_cursor_and_interrupted_fts() {
    let (_dir, path) = fixture();
    {
        let store = StoreHolder::open_own_db(&path).unwrap();
        let sid = seed_session(&store);
        write_message(&store, &sid, "missing index needle");
        store.with_connection(|conn| {
            conn.execute_batch(
                "ALTER TABLE sessions DROP COLUMN prompt_cache_clock;
                 DROP INDEX idx_sessions_title_unique;
                 CREATE INDEX idx_sessions_title_unique ON sessions(title);
                 DROP TRIGGER messages_fts_insert;
                 INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
                 INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('delete-all');
                 INSERT INTO state_meta VALUES ('fts_rebuild_high_water', '1'), ('fts_rebuild_progress', '0');
                 DELETE FROM state_meta WHERE key = 'message_uid_backfill';
                 INSERT INTO state_meta VALUES ('message_uid_backfill_id', '0');
                 UPDATE messages SET message_uid = NULL;",
            )?;
            Ok(())
        }).unwrap();
    }
    let opened = StoreHolder::open_shared_db(&path).unwrap();
    opened.with_connection(|conn| {
        let indexed: i64 = conn.query_row("SELECT COUNT(*) FROM messages_fts WHERE messages_fts MATCH 'needle'", [], |r| r.get(0))?;
        let trigram: i64 = conn.query_row("SELECT COUNT(*) FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle'", [], |r| r.get(0))?;
        let markers: i64 = conn.query_row("SELECT COUNT(*) FROM state_meta WHERE key IN ('fts_rebuild_progress', 'fts_rebuild_high_water', 'message_uid_backfill_id')", [], |r| r.get(0))?;
        let uids: i64 = conn.query_row("SELECT COUNT(message_uid) FROM messages", [], |r| r.get(0))?;
        assert_eq!((indexed, trigram, markers, uids), (1, 1, 0, 1));
        Ok(())
    }).unwrap();
}

#[test]
fn shared_readers_fence_maintenance_and_whole_file_sql_needs_exclusive() {
    let (_dir, path) = fixture();
    let store = StoreHolder::open_shared_db(&path).unwrap();
    for sql in [
        "VACUUM",
        "PRAGMA journal_mode=DELETE",
        "PRAGMA incremental_vacuum",
        "PRAGMA wal_checkpoint(TRUNCATE)",
        "INSERT INTO state_meta VALUES ('unguarded_write','1')",
        "INSERT INTO messages_fts(messages_fts) VALUES('rebuild')",
        "INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')",
    ] {
        assert!(
            store
                .with_connection(|conn| Ok(conn.execute_batch(sql)?))
                .is_err(),
            "{sql} succeeded under shared access"
        );
    }
    assert!(
        store
            .write_transaction(WritePatience::Routine, |conn| {
                conn.execute(
                    "INSERT INTO messages_fts(messages_fts) VALUES('rebuild')",
                    [],
                )?;
                Ok(())
            })
            .is_err()
    );
    assert!(
        store
            .write_transaction(WritePatience::Routine, |conn| {
                conn.execute("ATTACH DATABASE ?1 AS scratch", [":memory:"])?;
                Ok(())
            })
            .is_err()
    );
    let reader = ReadOnlyStore::open_shared_read_only(&path).unwrap();
    assert_eq!(
        reader.schema_version().unwrap(),
        Some(crate::schema::SCHEMA_VERSION)
    );
    drop(store);
    assert!(matches!(
        StoreMaintenanceGuard::try_acquire(&path),
        Err(StoreError::StoreInUse { .. })
    ));
    drop(reader);
    {
        let mut guard = StoreMaintenanceGuard::try_acquire(&path).unwrap();
        guard
            .with_connection(|conn| {
                conn.execute_batch(
                    "INSERT INTO messages_fts(messages_fts) VALUES('rebuild'); VACUUM;",
                )?;
                let mode: String =
                    conn.query_row("PRAGMA journal_mode=DELETE", [], |r| r.get(0))?;
                assert_eq!(mode, "delete");
                Ok(())
            })
            .unwrap();
    }
    let opened = StoreHolder::open_shared_db(&path).unwrap();
    opened
        .with_connection(|conn| {
            let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
            assert_eq!(mode, "wal");
            Ok(())
        })
        .unwrap();
    let refused = opened
        .write_transaction(WritePatience::Routine, |conn| {
            conn.execute(
                "INSERT INTO messages(session_id,role,timestamp) VALUES ('missing','user',1)",
                [],
            )?;
            Ok(())
        })
        .unwrap_err();
    assert!(refused.to_string().contains("FOREIGN KEY"), "{refused}");
}

#[test]
fn raw_backup_stream_and_sqlite_cannot_overlap_in_either_order() {
    let (_dir, path) = fixture();
    create(&path);
    let stream = open_backup_source(&path).unwrap();
    assert!(
        matches!(StoreHolder::open_shared_db(&path), Err(StoreError::Io(err)) if err.kind() == std::io::ErrorKind::WouldBlock)
    );
    drop(stream);
    let opened = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&opened);
    write_message(&opened, &sid, "lock barrier");
    for member in [path.clone(), path.with_file_name("state.db-shm")] {
        assert_eq!(
            open_backup_source(&member).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
    let stage = path.with_file_name("staged.db");
    snapshot_db_readonly(path.parent().unwrap(), &path, &stage).unwrap();
    assert!(open_backup_source(&stage).is_ok());
}

#[cfg(target_os = "linux")]
#[test]
fn raw_refusal_and_readonly_snapshot_preserve_sqlite_posix_locks() {
    let (_dir, path) = fixture();
    create(&path);
    let raw = Connection::open(&path).unwrap();
    raw.execute_batch("BEGIN; SELECT * FROM sessions;").unwrap();
    for member in [path.clone(), path.with_file_name("state.db-shm")] {
        assert_eq!(
            open_backup_source(&member).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
    let stage = path.with_file_name("staged.db");
    snapshot_db_readonly(path.parent().unwrap(), &path, &stage).unwrap();
    let mut child = Process::start("sqlite locks present", &path, None);
    child.go();
    child.finish();
    raw.execute_batch("ROLLBACK").unwrap();
}

#[test]
fn a_legacy_writer_can_win_the_gap_after_setup_and_still_excludes_shared() {
    let (_dir, path) = fixture();
    let mut new = Process::start(
        "shared refuses",
        &path,
        Some(("setup released exclusive", &path)),
    );
    new.go();
    new.event("setup released exclusive");

    let mut old = Process::start("legacy", &path, None);
    old.go();
    old.event("opened");
    new.go();
    new.finish();
    old.go();
    old.finish();

    let _ready = StoreHolder::open_shared_db(&path).unwrap();
}

#[test]
fn legacy_nullable_active_is_healed_before_the_store_is_shared() {
    let (_dir, path) = fixture();
    let raw = Connection::open(&path).unwrap();
    raw.execute_batch(&crate::schema::SCHEMA_SQL.replacen(
        "active INTEGER NOT NULL DEFAULT 1",
        "active INTEGER",
        1,
    ))
    .unwrap();
    raw.execute_batch(
        "INSERT INTO schema_version VALUES (35);
         INSERT INTO sessions (id, source, started_at) VALUES ('old', 'cli', 1);
         INSERT INTO messages (session_id, role, timestamp) VALUES ('old', 'user', 1);",
    )
    .unwrap();
    drop(raw);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    assert_eq!(
        holder.load_messages(&SessionId::new("old")).unwrap().len(),
        1
    );
    let reader = StoreHolder::open_shared_db(&path).unwrap();
    assert_eq!(
        reader.load_messages(&SessionId::new("old")).unwrap().len(),
        1
    );
}

#[test]
fn backup_can_stream_an_open_ordinary_file() {
    use std::io::Read as _;
    let (_dir, path) = fixture();
    let log = path.with_file_name("ordinary.log");
    std::fs::write(&log, "ordinary file").unwrap();
    let _writer = std::fs::OpenOptions::new().append(true).open(&log).unwrap();
    let mut backup = open_backup_source(&log).unwrap();
    let mut bytes = String::new();
    backup.read_to_string(&mut bytes).unwrap();
    assert_eq!(bytes, "ordinary file");
}

#[test]
fn export_refuses_an_output_created_after_the_snapshot() {
    let (_dir, path) = fixture();
    create(&path);
    let output = path.with_file_name("export.db");
    let mut exporter = Process::start(
        "export refuses overwrite",
        &path,
        Some(("snapshot before publish", &output)),
    );
    exporter.go();
    exporter.event("snapshot before publish");
    std::fs::write(&output, "another producer's file").unwrap();
    exporter.go();
    exporter.finish();
    assert_eq!(
        std::fs::read_to_string(&output).unwrap(),
        "another producer's file"
    );
}

#[test]
fn one_conversation_takes_one_turn_at_a_time_and_others_go_on() {
    let (dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&holder);
    let mut other = Process::start("claim", &path, None);
    other.go();
    other.event("claimed");
    assert!(matches!(
        holder.claim_conversation(&sid),
        Err(StoreError::ConversationBusy { .. })
    ));
    let elsewhere = holder
        .claim_conversation(&SessionId::new("another"))
        .unwrap();
    // Reading and forking stay possible while the turn runs.
    holder.load_messages(&sid).unwrap();
    holder
        .fork_session(&sid, &SessionId::new("child"), None, None)
        .unwrap();
    other.go();
    other.finish();
    let claim = holder.claim_conversation(&sid).unwrap();
    drop((claim, elsewhere));
    let left = std::fs::read_dir(dir.path().join("state.db.turns")).unwrap();
    assert_eq!(left.count(), 0, "finished turns leave no claim file");
}

#[test]
fn a_killed_process_frees_its_conversation() {
    let (_dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&holder);
    let mut other = Process::start("claim", &path, None);
    other.go();
    other.event("claimed");
    other.kill();
    holder.claim_conversation(&sid).unwrap();
}

#[test]
fn claims_stay_exclusive_while_their_files_come_and_go() {
    let (dir, path) = fixture();
    create(&path);
    std::fs::write(dir.path().join("counter"), "0").unwrap();
    let mut workers: Vec<_> = (0..3)
        .map(|_| Process::start("claim cycles", &path, None))
        .collect();
    for worker in &mut workers {
        worker.go();
        worker.event("opened");
    }
    for worker in &mut workers {
        worker.go();
    }
    for worker in workers {
        worker.finish();
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("counter")).unwrap(),
        "600"
    );
}

#[test]
fn undo_and_rewind_refuse_history_this_process_has_not_seen() {
    let (_dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&holder);
    write_message(&holder, &sid, "mine");
    let mine: i64 = holder
        .with_connection(|conn| {
            Ok(conn.query_row("SELECT MAX(id) FROM messages", [], |row| row.get(0))?)
        })
        .unwrap();
    let before = holder.conversation_version(&sid).unwrap();
    let mut other = Process::start("claim", &path, None);
    other.go();
    other.event("claimed");
    other.go();
    other.finish();

    let claim = holder.claim_conversation(&sid).unwrap();
    for refused in [
        holder.undo_last_exchange(&claim),
        holder.undo_to_message(&claim, mine),
        holder.compress_middle(&claim, 1, "summary", Some(before)),
    ] {
        assert!(
            matches!(refused, Err(StoreError::ConversationChanged { .. })),
            "{refused:?}"
        );
    }
    assert_eq!(holder.load_messages(&sid).unwrap().len(), 2);
    holder.mark_conversation_seen(&sid).unwrap();
    assert_eq!(holder.undo_last_exchange(&claim).unwrap(), 1);
    assert_eq!(holder.undo_last_exchange(&claim).unwrap(), 1);
}

#[test]
fn an_own_write_does_not_mark_another_process_change_as_seen() {
    let (_dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&holder);
    write_message(&holder, &sid, "mine");
    let mine: i64 = holder
        .with_connection(|conn| {
            Ok(conn.query_row("SELECT MAX(id) FROM messages", [], |row| row.get(0))?)
        })
        .unwrap();
    let mut other = Process::start("claim", &path, None);
    other.go();
    other.event("claimed");
    other.go();
    other.finish();

    // This window's next turn lands on top of the exchange it never saw.
    write_message(&holder, &sid, "mine again");
    let claim = holder.claim_conversation(&sid).unwrap();
    for refused in [
        holder.undo_last_exchange(&claim),
        holder.undo_to_message(&claim, mine),
    ] {
        assert!(
            matches!(refused, Err(StoreError::ConversationChanged { .. })),
            "{refused:?}"
        );
    }
    assert_eq!(holder.load_messages(&sid).unwrap().len(), 3);
    holder.mark_conversation_seen(&sid).unwrap();
    assert_eq!(holder.undo_last_exchange(&claim).unwrap(), 1);
    assert_eq!(holder.load_messages(&sid).unwrap().len(), 2);
}

#[test]
fn one_title_asked_for_twice_is_one_session() {
    let (_dir, path) = fixture();
    create(&path);
    let mut workers: Vec<_> = (0..2)
        .map(|_| Process::start("titled", &path, None))
        .collect();
    for worker in &mut workers {
        worker.go();
        worker.event("opened");
    }
    for worker in &mut workers {
        worker.go();
    }
    for worker in workers {
        worker.finish();
    }
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let sessions: i64 = holder
        .with_connection(|conn| {
            Ok(conn.query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))?)
        })
        .unwrap();
    assert_eq!(sessions, 1);
}

#[test]
fn claim_files_are_not_followed_through_links() {
    let (dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    symlink(&elsewhere, dir.path().join("state.db.turns")).unwrap();
    holder
        .claim_conversation(&SessionId::new(SESSION))
        .unwrap_err();
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0);
}

#[test]
fn a_sweep_deletes_what_still_matches_and_keeps_what_is_in_use() {
    let (_dir, path) = fixture();
    create(&path);
    let holder = StoreHolder::open_shared_db(&path).unwrap();
    let busy = seed_session(&holder);
    for id in ["old", "resumed"] {
        holder.ensure_session(&request(id)).unwrap();
        write_message(&holder, &SessionId::new(id), "hello");
    }
    let mut child = request("child");
    child.parent_session_id = Some(SessionId::new("old"));
    holder.ensure_session(&child).unwrap();

    let mut other = Process::start("claim", &path, None);
    other.go();
    other.event("claimed");
    let looks = std::cell::Cell::new(0);
    let report = holder
        .delete_conversations_matching(true, |_| {
            looks.set(looks.get() + 1);
            let mut ids = vec![busy.to_string(), "old".to_owned()];
            if looks.get() == 1 {
                // Matches at first, but not once the claims are held.
                ids.push("resumed".to_owned());
            }
            Ok(ids)
        })
        .unwrap();
    other.go();
    other.finish();

    assert_eq!(report.deleted, ["old"]);
    assert_eq!(report.busy, [busy.to_string()]);
    assert!(
        holder
            .load_session(&SessionId::new("old"))
            .unwrap()
            .is_none()
    );
    assert!(holder.load_session(&busy).unwrap().is_some());
    assert_eq!(
        holder
            .load_messages(&SessionId::new("resumed"))
            .unwrap()
            .len(),
        1
    );
    let parent: Option<String> = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT parent_session_id FROM sessions WHERE id = 'child'",
                [],
                |row| row.get(0),
            )?)
        })
        .unwrap();
    assert_eq!(parent, None, "a branch outlives its parent");
    assert!(
        holder.ensure_session(&request("old")).is_err(),
        "a retired id cannot come back"
    );
}

#[test]
fn one_process_drives_a_goal_and_turns_still_run() {
    let (_dir, path) = fixture();
    create(&path);
    let chat = StoreHolder::open_shared_db(&path).unwrap();
    let gateway = StoreHolder::open_shared_db(&path).unwrap();
    let sid = seed_session(&chat);
    let driver = chat.claim_goal_driver(&sid).unwrap().expect("free");
    assert_eq!(driver.session_id(), &sid);
    assert!(gateway.claim_goal_driver(&sid).unwrap().is_none());
    assert!(
        gateway
            .claim_goal_driver(&SessionId::new("another"))
            .unwrap()
            .is_some()
    );
    drop(
        gateway
            .claim_conversation(&sid)
            .expect("turns are separate"),
    );
    drop(driver);
    assert!(gateway.claim_goal_driver(&sid).unwrap().is_some());
}

#[test]
fn everyday_opens_share_and_wait_out_a_short_exclusive_use() {
    let (_dir, path) = fixture();
    let first = StoreHolder::open(&path).expect("creates the store");
    let second = StoreHolder::open(&path).expect("joins at once");
    assert!(
        StoreMaintenanceGuard::try_acquire(&path).is_err(),
        "a chat keeps maintenance out"
    );
    drop((first, second));

    let guard = StoreMaintenanceGuard::try_acquire(&path).unwrap();
    let waiting: Vec<_> = (0..2)
        .map(|reader| {
            let path = path.clone();
            std::thread::spawn(move || {
                if reader == 0 {
                    ReadOnlyStore::open_read_only(&path).map(drop)
                } else {
                    StoreHolder::open(&path).map(drop)
                }
            })
        })
        .collect();
    // Replace the file the way a restore does, while both are waiting.
    let copy = path.with_file_name("restored.db");
    std::fs::copy(&path, &copy).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(waiting.iter().all(|thread| !thread.is_finished()));
    std::fs::rename(&copy, &path).unwrap();
    drop(guard);
    for thread in waiting {
        thread.join().unwrap().expect("opens the restored store");
    }
}

#[test]
fn a_store_held_by_an_older_version_can_still_be_read() {
    let (_dir, path) = fixture();
    let older = StoreHolder::open_own_db(&path).unwrap();
    let sid = seed_session(&older);
    let reader = ReadOnlyStore::open_read_only(&path).unwrap();
    assert!(reader.load_session(&sid).unwrap().is_some());
}

#[test]
fn a_backup_finishes_while_another_chat_keeps_writing() {
    let (dir, path) = fixture();
    let holder = StoreHolder::open(&path).unwrap();
    let sid = seed_session(&holder);
    // Larger than the steps a copy used to be taken in.
    write_message(&holder, &sid, &"x".repeat(4 << 20));
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let writer = {
        let (stop, path, sid) = (stop.clone(), path.clone(), sid.clone());
        std::thread::spawn(move || {
            let other = StoreHolder::open(&path).unwrap();
            while !stop.load(Ordering::SeqCst) {
                write_message(&other, &sid, "still here");
            }
        })
    };
    let (done, finished) = mpsc::channel();
    let output = dir.path().join("copy.db");
    std::thread::spawn(move || done.send(export_snapshot(&holder, &output).unwrap()));
    let report = finished.recv_timeout(Duration::from_secs(30));
    stop.store(true, Ordering::SeqCst);
    writer.join().unwrap();
    assert!(report.expect("the copy finishes").message_count >= 1);
}
