# Upgrading a Rust profile to schema 61

## Usage limits

When Nous says both included usage and credits are exhausted, Hermes stops by
default. Wait for the next window or choose another model. To allow automatic
use of your configured fallback providers, set this in the profile’s config.yaml.

```yaml
fallback:
  on_usage_window: true
```

A fallback can cost money. Use a YAML boolean. A quoted string leaves automatic
switching off. This setting applies to the specific usage-window refusal.
Other billing errors and ordinary rate limits keep their existing handling.

## Voice and language servers

Upgrades from schema 57 keep chained speech when no mode was chosen. Fresh
profiles use `auto`. Migrations 59 and 61 remove the exact saved defaults
`gpt-live-1` and `gpt-live-1.1` respectively. Reapply a deliberate pin after
migration. The default voice is Cedar. Saved voice choices stay in place.

The Rust voice library defaults to GPT-Live 1.1 for an OpenAI key and 1.2 for
Nous credits. Both accept an explicit model. A ChatGPT subscription resolves to
`gpt-live-1.1-codex`, but this library cannot open the subscription Calls
transport. No credential is silently exchanged for another.

Migration 60 switches the old enabled and automatic LSP settings to disabled
and manual installation. Review `lsp.enabled` and `lsp.install_strategy` if
you used automatic language server installation.

## Retired xAI models

Preview with `hermes-agent migrate xai`. Review the listed paths before running
`hermes-agent migrate xai --apply`. Keep the default backup. Main model routing
prefixes and global reasoning settings stay intact. Review custom endpoints
manually when Hermes cannot identify the provider.
