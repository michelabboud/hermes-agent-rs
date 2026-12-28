# Check a tool approval before running it

Add rules under `approvals.tools` in the selected profile's `config.yaml`.
For example, this policy asks before reading a file and refuses reads
when the supplied path ends in a particular filename.

```yaml
approvals:
  tools:
    read_file: ask
    "read_file(path=*private.txt)": deny
    "read_*": allow
```

Use canonical tool names. The legacy alias `file_read` resolves to
`read_file`. Patterns match a whole tool name, ignoring case. Use `*` for
any sequence, `?` for one character and `[abc]` for a character set.
Quote YAML keys that begin with special characters. An argument rule
has the form `tool(argument=pattern)`. Argument names are case sensitive.
Patterns match values without regard to case. They can also match a
nested value, a list item or an address within a recipient list.

A path rule checks the supplied text. Use filesystem permissions to
protect the underlying file across symlinks or other tools.

All matching rules count. Deny wins over ask, and ask wins over allow.
A missing policy or no match leaves the usual guards in force. Allow
also preserves those guards. An invalid rule anywhere in the map blocks
calls until you fix it. A read or parse failure blocks calls as well.

## Preview a decision

Run these examples with the Rust executable, using the same profile
as the intended conversation. Place `-p NAME` before `approvals` to
select another profile.

```sh
hermes-agent approvals test --tool read_file --args '{"path":"private.txt"}'
hermes-agent approvals test --json --tool read_file --args '{"path":"notes.txt"}'
hermes-agent approvals test -- echo hello
```

The command returns 0 for allow, 2 for ask and 3 for deny. A usage
error can also produce a nonzero exit, so read the verdict in JSON
when automating checks. The preview does not run the command, contact
a provider, prompt anyone or save a grant. Avoid secrets in command
arguments because your shell may retain them.

The tool preview checks the per-tool policy. Supply the final JSON argument
types the handler receives. The dry run does not load the tool registry or
coerce values against live schemas. The shell preview uses Rust's command
classifier. It has no backend isolation exemption and exposes only the
original command trace. Session grants and other independent guards can
affect the actual run.

## Respond to a prompt

An ask requires a person, including in smart mode and with `--yolo`.
Unattended calls cannot answer a new prompt. A session or permanent
answer applies to the same tool and arguments. Changing the destination,
content or any other argument requires a fresh decision. A later deny
overrides the saved answer. The terminal or a protected write may still
require a separate approval.
