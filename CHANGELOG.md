# Changelog

Versions are checkpoints: each matches a `checkpoint/<version>` tag. Releases before 0.19.36 are summarised in the
[README](README.md) wave table and in git history.

## 0.19.36 — 2026-12-13

A hardening release. No new features.

### Credentials and settings
- A crash while changing a model endpoint and its key can no longer leave a mixed pair: the next settings writer finishes
  or undoes the change. Setup uses the same protection.
- Every CLI writer of `config.yaml`, `.env` and `auth.json` takes the profile's config lock.
- A corrupt `auth.json` is kept as a private copy before it is rebuilt. Malformed sections are preserved, not dropped.
- A token refresh checks that it can save before it spends the refresh token, and never replaces a newer login.
- A completed dashboard sign-in is saved even when the browser request is dropped.

### Backup and restore
- Restores check every database and destination before the first live file changes, and swap databases together with
  their write-ahead logs.
- Symlinked profiles, large profiles and user files with names like temporary files are handled correctly.
- `HERMES_BACKUP_IMPORT_LARGE=1` allows archives above the default limits (100,000 members, 8 GiB expanded).

### Scheduled jobs and delegated tasks
- Delegated tasks left running by a crash are marked failed only when their owner is provably gone, and can then be
  continued.
- Manual runs keep their result when another process is using the job database.

### Dashboard, platforms and tools
- The curator pause survives a running curator pass.
- Chat uploads are staged in their own directory, so the weekly cleanup never touches your files.
- Redirects are checked at every hop for downloaded media; exhausted redirects fail.
- Credential redaction no longer masks dotted file names.

### Documentation
- Added the architecture overview, decision records, `.env.example`, plan, progress, backlog and handoff files.
