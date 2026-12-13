# 0003 Mark a delegated task dead only when its owner is provably gone

Status: Accepted, 2026-12-13

## Context
A crash leaves delegated tasks recorded as running, and a task recorded as running cannot be continued. Marking every
running task failed at startup would also fail tasks that are alive in another process.

## Decision
The process running a task holds the `cron.db` writer lock for the task's whole life, and the row records which lock file
that was. Opening the store for writing settles only rows whose recorded lock it now holds. Rows from older versions
carry no record; they are settled only when exclusive SQLite access also proves no other connection is open. Rows copied
from a backup are settled in the restored copy before it is published.

## Alternatives rejected
- A heartbeat or timeout: a suspended laptop would look dead.
- Process ids: they are reused and mean nothing in a restored backup.

## Consequences
A row whose owner cannot be proven gone stays running until a later start can prove it. Dashboard reads use a separate
read-only path, so looking at the list never settles anything.
