# 0004 Share the session store between processes, one turn at a time per conversation

Status: Accepted, 2026-12-13. Implementation planned for 0.19.38.

## Context
Opening `state.db` takes an exclusive lock on `state.db.writer.lock` for as long as the process lives. One open chat
therefore blocks a second chat, one-shot runs, dashboard session edits and the gateway's goal watcher. The original Hermes
lets several processes write and locks per transaction. An audit found that the long lock also hides hazards: two
processes in one conversation would interleave their turns, and several callers read, decide and write in separate steps.

## Decision
- A healthy open takes the existing lock file shared. Exclusive use is reserved for creating, migrating or repairing the
  store and for maintenance of the whole file. Every open tries shared first; none takes exclusive and then downgrades.
- Each write is one `BEGIN IMMEDIATE` transaction with the existing write patience.
- Each conversation has its own guard, released by the system if the process dies. It is held for a whole turn and for
  undo, rewind, compression and deletion. A second client can read that conversation; while a turn is running it is told
  the conversation is busy and may fork it.
- `cron.db` keeps its exclusive lock, as decision 0003 requires.

## Alternatives rejected
- Remove the lock only: turns in one conversation could interleave, and a restore could replace the file under a live chat.
- One background process that owns the database: every chat would depend on a service, and the original does not work so.
- Keep the limit and give each chat its own profile: conversations, settings and memory would be split.

## Consequences
Read-then-write callers must move into one transaction before shared opens are enabled. 0.19.36 and 0.19.37 exclude a newer
version on the same profile in both directions, so an upgrade needs every Hermes process to restart.
