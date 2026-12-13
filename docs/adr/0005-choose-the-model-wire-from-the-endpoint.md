# 0005 Choose the model wire format from the endpoint, and convert history when sending

Status: Accepted, 2026-12-13.

## Context
Each provider has its own format for tool calls, reasoning and model names. Conversations can move between providers, so
stored history cannot be in any one provider's format. 0.19.36 sent stored tool calls as they were, and it sent
`openai/gpt-6-luna` to OpenAI's chat endpoint. OpenAI rejected both.

## Decision
- History is stored in one neutral form. `hermes-llm/src/tool_history.rs` converts it for the provider when a request is built.
- The host of the endpoint selects the format: `api.openai.com` gets the Responses API, as in the original Hermes. Other
  OpenAI-compatible endpoints get Chat Completions.
- Model names keep the user's spelling until the request is built, then follow the rules of that endpoint. A custom
  endpoint gets its configured name.
- Reasoning data is stored with its origin and returned only to the provider that issued it.

## Alternatives rejected
- Store each provider's own format: changing the model in a conversation would break its history.
- Select the format by model name: relays serve the same names over other formats.
- Keep Chat Completions for OpenAI: its current models do not accept tools with reasoning there.

## Consequences
A new provider format needs a converter and a routing rule, and no change to stored data. Old conversations work without a
migration. Histories without reasoning data are still accepted.
