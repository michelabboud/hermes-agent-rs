# Vetting record: libc edges for owned flock helpers (rule 1.5)

- Addition (wave 11 re-review fixes): `libc = "0.2.191"` dependency
  edges on `hermes-store`, `hermes-cron`, and `hermes-config`
  (crates/hermes-store/Cargo.toml, crates/hermes-cron/Cargo.toml,
  crates/hermes-config/Cargo.toml) for direct `flock(2)`
  exclusive-lock calls on owned lock files (`LOCK_EX`/`LOCK_NB`/
  `LOCK_UN` via `libc::flock` on the lock file's raw fd). These
  replace `fd-lock` borrowed-guard writer locks (holder.rs /
  cron store.rs transmute pattern, unsound) and the TUI token
  lockfile (unlink race) with sound owned locks: the guard owns
  the `File`, and `Drop` issues `LOCK_UN` before the fd closes.
- Lock evidence: libc 0.2.191 is already pinned in Cargo.lock
  (checksum present) before these edges, pulled in transitively
  workspace-wide and already a direct dependency of
  `hermes-browser` (`=0.2.191`), `hermes-daemon`, `hermes-pm`,
  and `hermes-update` (`0.2.191`). The edges add **no new
  external crate or version** — Cargo.lock changes are limited
  to the new dependency edges on the three crates above. This
  is the same already-locked, record-only shape as
  [flate2-edge-vetting.md](flate2-edge-vetting.md) and
  [regex-edge-vetting.md](regex-edge-vetting.md).
- Why libc directly instead of fd-lock: fd-lock's
  `RwLockWriteGuard<'_, File>` borrows the `RwLock`, so holding
  it for a store's lifetime needs a self-referential pair
  (guard + boxed lock), which Rust cannot express soundly
  without transmute/leak. Owning the `File` and calling
  `flock` on its fd is the same kernel lock (fd-lock uses
  flock on Unix too) with no borrowed guard. `hermes-store`
  and `hermes-cron` drop their `fd-lock` edges; they had no
  other fd-lock users.
- Non-Unix: `flock` is Unix-only. On non-Unix targets the
  acquire helpers fail honestly with an unsupported-platform
  I/O error rather than silently running unlocked — every
  config/store/cron writer refuses instead of racing. No
  Windows CI exists for this workspace today (no CI workflows
  in-tree; suites assume `/proc/self/fd` and the `flock`
  command), so this is a documented limitation, not a silent
  behavior change there.
