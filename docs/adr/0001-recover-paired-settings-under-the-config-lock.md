# 0001 Recover paired settings updates when the config lock is acquired

Status: Accepted, 2026-12-13

## Context
Changing a model endpoint and its key updates `config.yaml` and `.env` together. Two renames cannot be atomic, so a crash
between them can pair a new key with an old endpoint. The first version recovered such an update only inside the dashboard
route that made it, so every other reader and writer could act on the mixed pair.

## Decision
`hermes-config` journals the update (staging, prepared, committed, rolled back). `ConfigWriteLock::acquire` finishes or
undoes an interrupted update before it returns. Code that needs a consistent pair reads both files under that lock.

## Alternatives rejected
- Recovery in each caller: every new caller is a chance to forget it.
- A single combined file: breaks compatibility with Python profiles.

## Consequences
Taking the lock can write to disk. Readers that take no lock may still see one file before the other for an instant.
