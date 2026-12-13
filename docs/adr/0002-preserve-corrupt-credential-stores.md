# 0002 Preserve a corrupt credential store, then rebuild it

Status: Accepted, 2026-12-13

## Context
When `auth.json` is not valid JSON, a login or token refresh has to choose between refusing, which leaves the user unable
to sign in, and overwriting, which destroys credentials that may be recoverable by hand. Two lanes chose differently.

## Decision
Follow upstream Python. An unreadable file fails and is left alone. An unparseable or non-object file is copied to
`auth.json.corrupt`, then `.1` to `.7`, each mode 0600, created exclusively and synced; then the store is rebuilt. If the
copy cannot be written, nothing is changed. A valid object with a malformed credentials section is refused, because its
other sections are still usable. Status-only updates never rebuild a store.

## Alternatives rejected
- Always refuse: locks the user out of signing in.
- One fixed copy: a second corruption would either block every save or overwrite the first copy.

## Consequences
The copies hold credentials, so file browsing, backup, import, export and file-reading tools treat them as secret. At
eight copies, saving is refused with an explanation; copies are never deleted automatically.
