# Several chats at once (0.19.38)

Approved by the owner on 2026-12-13. Decision: [0004](../adr/0004-share-the-session-store-between-processes.md). Dev mode: not set by the owner;
built to production rules. Tasks run back to back.

**Threat sketch.** One user on one machine; the store, lock files and settings are already private to that user. No new
listener, input or credential. The real risk is damage to saved conversations, so every step below is tested with
separate processes. Lock files are never followed through links and never deleted while in use.

Shared opens are switched on in step 5, after every step they depend on.

| # | Work | Main crates | Proof |
|---|---|---|---|
| 1 | Shared and exclusive guards, healthy open without schema writes, separate setup path, identity check after locking, retrying write helper | store | two cold starts give one complete schema; old and new binary in both orders; kill during migration |
| 2 | Conversation guard around a whole turn; atomic titled creation, fork and seed; checked compression, undo and rewind; unique ids | store, contracts, agent, cli, acp | same conversation: one turn runs, the other is told busy; different conversations progress together |
| 3 | Deletion, pruning and goal continuation claim before they act | daemon, goals, cli | delete against a running turn; two goal drivers |
| 4 | Own locks for the skill ledger and the memory files | skills, context, cli | two additions both survive; a pin survives a counter update |
| 5 | Maintenance: restore, export, import and backup use snapshots and the maintenance guard; doctor and messages describe shared use; switch on shared opens | store, cli, daemon | restore refuses while any chat is open; counts match the copy |
| 6 | Independent deep review, full gates, live check with three terminals, release | all | review record |

Steps 1 and 4 can run side by side; 2, 3 and 5 follow step 1 in order because they share files.
