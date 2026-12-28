# Architecture decisions

| # | Decision | Status |
|---|---|---|
| [0001](0001-recover-paired-settings-under-the-config-lock.md) | Recover paired settings updates when the config lock is acquired | Accepted 2026-12-13 |
| [0002](0002-preserve-corrupt-credential-stores.md) | Preserve a corrupt credential store, then rebuild it | Accepted 2026-12-13 |
| [0003](0003-settle-delegations-only-with-proof.md) | Mark a delegated task dead only when its owner is provably gone | Accepted 2026-12-13 |
| [0004](0004-share-the-session-store-between-processes.md) | Share the session store between processes, one turn at a time per conversation | Accepted 2026-12-13 |
| [0005](0005-choose-the-model-wire-from-the-endpoint.md) | Choose the model wire format from the endpoint, and convert history when sending | Accepted 2026-12-13 |
| [0006](0006-bind-bridge-proof-to-the-connection.md) | Bind WhatsApp proof and authentication to one connection | Accepted 2026-12-27 |
| [0007](0007-persistent-reasoning.md) | Resolve persistent reasoning at the Responses endpoint | Accepted 2026-12-27 |
| [0008](0008-usage-window-and-voice.md) | Keep billing choices with the profile and voice credential | Accepted 2026-12-28 |
| [0009](0009-profile-provider-health.md) | Bind provider health to the served profile | Accepted 2026-12-28 |
| [0010](0010-tool-approval-scope.md) | Bind tool approvals to the dispatched arguments | Accepted 2026-12-28 |

Numbered, never edited after acceptance; a later decision supersedes an earlier one.
