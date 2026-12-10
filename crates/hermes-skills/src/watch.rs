//! Filesystem watching behind the `watch` feature (notify 9 +
//! notify-debouncer-mini 0.8). FS-only: no ports are bound. Events are
//! debounced batches of changed paths under the watched skill roots,
//! mirroring Python's signature-poll watcher (`/reload skills` change
//! detection) as a push channel.

use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use notify::RecursiveMode;
use notify_debouncer_mini::{DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer};

use crate::SkillsError;

/// One debounced batch of filesystem changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillChange {
    pub paths: Vec<PathBuf>,
}

/// Watch `roots` recursively; returns the event channel plus the debouncer
/// handle (keep it alive for as long as events are wanted). Nonexistent
/// roots are skipped. `debounce` is the quiet period before a batch fires.
pub fn watch_skill_roots(
    roots: &[PathBuf],
    debounce: Duration,
) -> Result<(Receiver<SkillChange>, Debouncer<notify::RecommendedWatcher>), SkillsError> {
    let (tx, rx) = std::sync::mpsc::channel::<SkillChange>();
    let handler = move |res: DebounceEventResult| {
        if let Ok(batch) = res {
            let events = match batch {
                DebouncedEventBatch::Events(events) => events,
                _ => Vec::new(),
            };
            let mut paths: Vec<PathBuf> = events.into_iter().map(|e| e.path).collect();
            paths.sort();
            paths.dedup();
            if !paths.is_empty() {
                let _ = tx.send(SkillChange { paths });
            }
        }
    };
    let mut debouncer =
        new_debouncer(debounce, handler).map_err(|e| SkillsError::Watch(e.to_string()))?;
    for root in roots {
        if root.is_dir() {
            debouncer
                .watcher()
                .watch(root, RecursiveMode::Recursive)
                .map_err(|e| SkillsError::Watch(e.to_string()))?;
        }
    }
    Ok((rx, debouncer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watcher_reports_writes_under_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skill_dir = dir.path().join("alpha");
        std::fs::create_dir_all(&skill_dir).unwrap();
        let md = skill_dir.join("SKILL.md");
        std::fs::write(&md, "# alpha\n").unwrap();

        let (rx, _handle) =
            watch_skill_roots(&[dir.path().to_path_buf()], Duration::from_millis(200))
                .expect("watcher starts");
        std::fs::write(&md, "# alpha v2\n").unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let mut seen = false;
        while std::time::Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(change) => {
                    if change.paths.iter().any(|p| p == &md) {
                        seen = true;
                        break;
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        assert!(seen, "expected a change event for {md:?}");
    }
}
