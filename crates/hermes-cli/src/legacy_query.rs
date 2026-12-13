//! Legacy `hermes-agent` runner argument semantics for the
//! query/model flags (package P1).
//!
//! Python source of truth: `agent/legacy_cli.py` in the Python
//! Hermes repo, read in full for this port:
//!
//! - Positional `prompt` (`nargs="*"`) at `legacy_cli.py:37`,
//!   `--query`/`-q` at `:38`, `--model` at `:39` (default `""`,
//!   help text says `provider/model`), `--api-key`/`--api_key`
//!   at `:40`, `--base-url`/`--base_url` at `:41` (default `""`),
//!   `--max-turns`/`--max_turns` at `:42-43` (`type=int`, default
//!   10), `--verbose` at `:54` (store-true), and
//!   `--log-prefix-chars`/`--log_prefix_chars` at `:55-56`
//!   (`type=int`, default 20). The underscore spellings are
//!   argparse aliases for the same destinations; on the Rust
//!   side they are clap `alias` attributes on the integrator's
//!   fields, so both spellings deliver identical values here.
//! - `main()` at `:60-94`: positional words are joined with
//!   single spaces and stripped (`:68`); a non-empty `--query`
//!   together with a non-empty joined positional is a hard
//!   error (`:69-70`, argparse `parser.error`, exit code 2);
//!   the effective query is `--query` verbatim, else the joined
//!   positional, else `None` (`:71`); when there is no query
//!   and `--list-tools` was not passed, help is printed and
//!   the process exits 0 without running anything (`:72-75`).
//! - `run_agent.main` forwards `max_turns` as the agent's
//!   `max_iterations` and `log_prefix_chars` as the character
//!   budget for tool-call log previews. The preview helper is
//!   `_preview` in `agent/tool_executor.py:1254-1255`:
//!   `text[:limit] + "..."` when longer than the limit, else
//!   the text verbatim.
//!
//! # Wiring contract (integrator, `main.rs`)
//!
//! 1. Declare `pub mod legacy_query;` alongside the other
//!    modules in `crates/hermes-cli/src/main.rs`.
//! 2. Add these top-level clap fields to `Cli` (no subcommand
//!    needed, mirroring the Python runner): `prompt: Vec<String>`
//!    positional with `num_args = 0..` (`legacy_cli.py:37`);
//!    `query: Option<String>` with `-q`/`--query` (`:38`);
//!    `model: Option<String>` with `--model` (`:39`);
//!    `api_key: Option<String>` with `--api-key` and alias
//!    `--api_key` (`:40`); `base_url: Option<String>` with
//!    `--base-url` and alias `--base_url` (`:41`);
//!    `max_turns: u64` with `--max-turns` and alias
//!    `--max_turns`, clap default 10 (`:42-43`);
//!    `verbose: bool` store-true with `--verbose` (`:54`);
//!    `log_prefix_chars: usize` with `--log-prefix-chars` and
//!    alias `--log_prefix_chars`, clap default 20 (`:55-56`).
//!    The positional field must not swallow subcommand names:
//!    disambiguating a leading positional token from a
//!    subcommand (and gating the legacy path on no subcommand
//!    being selected) is the integrator's call.
//! 3. In the legacy path, build
//!    `LegacyRunOptions::from_clap_fields(LegacyClapFields { ... })`
//!    from those clap values. On `Err(e)`, print `error: {e}`
//!    to stderr and exit 2 (mirrors `parser.error`,
//!    `legacy_cli.py:70`).
//! 4. Empty prompt: when `opts.effective_prompt()` is `None`
//!    (and `--list-tools` from the sibling package is absent),
//!    print help plus `No query given: pass one with --query
//!    (or run \`hermes\` for the interactive CLI).` and exit 0
//!    (`legacy_cli.py:72-75`). Never start a turn.
//! 5. Logging: call
//!    `legacy_query::init_tracing(opts.verbose, &logs_dir, &profile)`
//!    where `logs_dir` is the profile's logs directory
//!    (`HomeResolver::logs_dir`). On `Err`, warn on stderr and
//!    continue: logging setup must never block the run.
//! 6. Build the `hermes_providers::ProviderRegistry` the
//!    integrator already owns (bundled + per-home profiles).
//!    With an empty registry every `provider/model` string is
//!    kept whole, which is the safe fallback.
//! 7. Transport/agent config: build `OpenAiChatConfig` as
//!    today, then pass the model returned by
//!    `opts.apply_to_transport_config(&mut cfg, &registry)` to
//!    `opts.apply_to_agent_config(&mut agent_cfg, model)`.
//!    Choosing the Anthropic/Codex/OpenAI wire from
//!    `split_provider_model(...).provider` is integrator
//!    dispatch and is intentionally not done here.
//! 8. Tool-call log previews:
//!    `legacy_query::preview(text, opts.log_prefix_chars)`
//!    (or `opts.preview(text)`).
//!
//! # Deliberate divergences from Python
//!
//! - Python `int` flags accept negative values; the Rust
//!   `u64`/`usize` clap values reject them at parse time.
//!   Malformed input errors in clap and never panics here.
//! - Python forwards `""` for `--model`/`--base-url` and
//!   `""`/`None` for `--api-key`; this module normalizes
//!   empty or whitespace-only override values to `None` at
//!   the boundary so `None` reliably means "no override".
//!   Non-empty values are kept byte-for-byte (no trimming);
//!   provider splitting trims its own parts.
//! - `--query` is kept verbatim, including surrounding
//!   whitespace, exactly like Python (`args.query or
//!   positional`, `legacy_cli.py:71`): a whitespace-only
//!   query is a real (if useless) prompt, and only the
//!   exactly-empty `--query ""` counts as absent. The
//!   positional side is joined then end-stripped (`:68`).

use std::fmt;
use std::path::Path;

use hermes_agent::AgentConfig;
use hermes_llm::OpenAiChatConfig;
use hermes_providers::{ProviderRegistry, ResolvedRoute};
use secrecy::SecretString;

/// `--max-turns` default (`agent/legacy_cli.py:42-43`).
pub const DEFAULT_MAX_TURNS: u64 = 10;

/// `--log-prefix-chars` default (`agent/legacy_cli.py:55-56`).
pub const DEFAULT_LOG_PREFIX_CHARS: usize = 20;

/// Errors from resolving legacy query/model arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyQueryError {
    /// Both a positional prompt and `--query` were given
    /// (`agent/legacy_cli.py:69-70`).
    BothPromptAndQuery,
}

impl fmt::Display for LegacyQueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Exact Python wording (legacy_cli.py:70); the
            // integrator maps this to exit code 2.
            LegacyQueryError::BothPromptAndQuery => {
                f.write_str("pass the query either positionally or via --query, not both")
            }
        }
    }
}

impl std::error::Error for LegacyQueryError {}

/// Raw clap values for the legacy query/model flags, exactly
/// as the integrator's `Cli` fields deliver them. Construct
/// this struct from the clap fields listed in the module
/// wiring contract and pass it to
/// [`LegacyRunOptions::from_clap_fields`]. The underscore
/// flag spellings (`--api_key`, `--base_url`, `--max_turns`,
/// `--log_prefix_chars`) are clap aliases on the integrator's
/// fields; they deliver the same field values, so this struct
/// needs no spelling variants.
#[derive(Clone, PartialEq, Eq)]
pub struct LegacyClapFields {
    /// Positional prompt words (`legacy_cli.py:37`, `nargs="*"`).
    pub prompt: Vec<String>,
    /// `--query`/`-q` value (`legacy_cli.py:38`).
    pub query: Option<String>,
    /// `--model` value, `provider/model` form (`legacy_cli.py:39`).
    pub model: Option<String>,
    /// `--api-key`/`--api_key` value (`legacy_cli.py:40`).
    pub api_key: Option<String>,
    /// `--base-url`/`--base_url` value (`legacy_cli.py:41`).
    pub base_url: Option<String>,
    /// `--max-turns`/`--max_turns` value (`legacy_cli.py:42-43`).
    pub max_turns: u64,
    /// `--verbose` flag (`legacy_cli.py:54`).
    pub verbose: bool,
    /// `--log-prefix-chars`/`--log_prefix_chars` value
    /// (`legacy_cli.py:55-56`).
    pub log_prefix_chars: usize,
}

impl Default for LegacyClapFields {
    /// Python parser defaults: no prompt/query/model/key/url,
    /// 10 max turns, not verbose, 20 preview chars.
    fn default() -> Self {
        LegacyClapFields {
            prompt: Vec::new(),
            query: None,
            model: None,
            api_key: None,
            base_url: None,
            max_turns: DEFAULT_MAX_TURNS,
            verbose: false,
            log_prefix_chars: DEFAULT_LOG_PREFIX_CHARS,
        }
    }
}

impl fmt::Debug for LegacyClapFields {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LegacyClapFields")
            .field("prompt", &self.prompt)
            .field("query", &self.query)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &self.base_url)
            .field("max_turns", &self.max_turns)
            .field("verbose", &self.verbose)
            .field("log_prefix_chars", &self.log_prefix_chars)
            .finish()
    }
}

/// Resolved legacy-run options for the query/model flags.
///
/// `prompt` is the *effective* prompt after positional
/// joining and `--query` precedence (see [`resolve_prompt`]);
/// `None` means no query was given anywhere. `model`,
/// `api_key`, and `base_url` are optional overrides: `None`
/// always means "no override" (empty/whitespace-only clap
/// values are normalized away by
/// [`LegacyRunOptions::from_clap_fields`]).
#[derive(Clone, PartialEq, Eq)]
pub struct LegacyRunOptions {
    /// Effective prompt (`legacy_cli.py:68-71` resolution).
    pub prompt: Option<String>,
    /// Model override, possibly `provider/model` form
    /// (`legacy_cli.py:39`); split with
    /// [`split_provider_model`] before use on the wire.
    pub model: Option<String>,
    /// API key override (`legacy_cli.py:40`); never rendered
    /// by `Debug`.
    pub api_key: Option<String>,
    /// Base URL override (`legacy_cli.py:41`).
    pub base_url: Option<String>,
    /// Maximum API-call iterations (`legacy_cli.py:42-43`),
    /// mapped onto `AgentConfig::max_iterations`.
    pub max_turns: u64,
    /// Verbose logging requested (`legacy_cli.py:54`).
    pub verbose: bool,
    /// Characters shown in tool-call log previews
    /// (`legacy_cli.py:55-56`).
    pub log_prefix_chars: usize,
}

impl Default for LegacyRunOptions {
    /// Python defaults: no prompt or overrides, 10 turns,
    /// not verbose, 20 preview chars.
    fn default() -> Self {
        LegacyRunOptions {
            prompt: None,
            model: None,
            api_key: None,
            base_url: None,
            max_turns: DEFAULT_MAX_TURNS,
            verbose: false,
            log_prefix_chars: DEFAULT_LOG_PREFIX_CHARS,
        }
    }
}

impl fmt::Debug for LegacyRunOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LegacyRunOptions")
            .field("prompt", &self.prompt)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &self.base_url)
            .field("max_turns", &self.max_turns)
            .field("verbose", &self.verbose)
            .field("log_prefix_chars", &self.log_prefix_chars)
            .finish()
    }
}

/// Normalize an optional override: `None`, empty, and
/// whitespace-only all become `None`; anything else is kept
/// verbatim (no trimming).
fn normalize_override(value: Option<String>) -> Option<String> {
    match value {
        Some(v) if !v.trim().is_empty() => Some(v),
        _ => None,
    }
}

/// Resolve the effective prompt from positional words and
/// `--query`, mirroring `legacy_cli.py:68-71` exactly:
///
/// - the positional side is `" ".join(prompt).strip()`;
/// - a non-empty (exactly, i.e. not `""`) query plus a
///   non-empty joined positional is
///   [`LegacyQueryError::BothPromptAndQuery`];
/// - otherwise the query verbatim when non-empty, else the
///   joined positional when non-empty, else `None`.
///
/// Python truthiness note: only the empty string is falsy,
/// so a whitespace-only `--query " "` counts as present
/// (and conflicts with a positional), while `--query ""`
/// counts as absent.
pub fn resolve_prompt(
    positional: &[String],
    query: Option<&str>,
) -> Result<Option<String>, LegacyQueryError> {
    let joined = positional.join(" ").trim().to_owned();
    let present_query = query.filter(|q| !q.is_empty());
    if present_query.is_some() && !joined.is_empty() {
        return Err(LegacyQueryError::BothPromptAndQuery);
    }
    if let Some(q) = present_query {
        return Ok(Some(q.to_owned()));
    }
    if joined.is_empty() {
        Ok(None)
    } else {
        Ok(Some(joined))
    }
}

impl LegacyRunOptions {
    /// Build resolved options from raw clap field values.
    ///
    /// Fails only on the positional-plus-query conflict
    /// ([`LegacyQueryError::BothPromptAndQuery`]); all other
    /// malformed values are normalized (see module docs).
    pub fn from_clap_fields(fields: LegacyClapFields) -> Result<Self, LegacyQueryError> {
        let prompt = resolve_prompt(&fields.prompt, fields.query.as_deref())?;
        Ok(LegacyRunOptions {
            prompt,
            model: normalize_override(fields.model),
            api_key: normalize_override(fields.api_key),
            base_url: normalize_override(fields.base_url),
            max_turns: fields.max_turns,
            verbose: fields.verbose,
            log_prefix_chars: fields.log_prefix_chars,
        })
    }

    /// The effective prompt: the `--query` value verbatim, or
    /// the joined positional words, or `None` when neither
    /// was given (`legacy_cli.py:71`). `None` plus no
    /// `--list-tools` (sibling package) means "print help,
    /// exit 0" (`legacy_cli.py:72-75`).
    pub fn effective_prompt(&self) -> Option<String> {
        self.prompt.clone()
    }

    /// Tool-call log preview of `text` at this run's
    /// `log_prefix_chars` budget; see [`preview`].
    pub fn preview(&self, text: &str) -> String {
        preview(text, self.log_prefix_chars)
    }
}

/// Result of splitting a `--model` selector through a
/// [`ProviderRegistry`]: the matched provider's canonical
/// name (when the prefix or bare name resolved, alias heads
/// included) and the model id to put on the wire.
///
/// - `provider: Some(p), model: Some(m)`: `p/m` form with a
///   known prefix; `m` is already resolved through the
///   profile's model aliases by the registry.
/// - `provider: Some(p), model: None`: bare provider name
///   (or `p/` with an empty tail); no model id was named, so
///   callers keep their configured default model.
/// - `provider: None, model: Some(m)`: bare model id, or an
///   unknown `prefix/model` kept whole verbatim.
/// - both `None`: empty/whitespace-only selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderSplit {
    /// Canonical provider name, when the selector named a
    /// known provider (or alias).
    pub provider: Option<String>,
    /// Wire model id, when the selector named one.
    pub model: Option<String>,
}

/// Split a `--model` selector (`provider/model` form,
/// `legacy_cli.py:39`) through the provider registry.
///
/// Delegates entirely to [`ProviderRegistry::resolve`]: the
/// head before the first `/` is a provider prefix only when
/// it resolves (canonical name or alias, case-insensitive,
/// `custom:` forms included); a resolved model tail goes
/// through the profile's model aliases. When the head does
/// not resolve, the whole selector is kept as the model id.
/// Empty/whitespace-only selectors yield both fields `None`.
pub fn split_provider_model(model: &str, registry: &ProviderRegistry) -> ProviderSplit {
    if model.trim().is_empty() {
        return ProviderSplit {
            provider: None,
            model: None,
        };
    }
    let ResolvedRoute { profile, model } = registry.resolve(model);
    match profile {
        Some(profile) => ProviderSplit {
            provider: Some(profile.name),
            model: if model.is_empty() { None } else { Some(model) },
        },
        None => ProviderSplit {
            provider: None,
            model: Some(model),
        },
    }
}

impl LegacyRunOptions {
    /// Split this run's `--model` override (if any) through
    /// `registry`; see [`split_provider_model`].
    pub fn model_route(&self, registry: &ProviderRegistry) -> ProviderSplit {
        match &self.model {
            Some(model) => split_provider_model(model, registry),
            None => ProviderSplit {
                provider: None,
                model: None,
            },
        }
    }

    /// Apply the model/api-key/base-url overrides onto an
    /// OpenAI-chat transport config (`legacy_cli.py:39-41`):
    ///
    /// - `base_url`, when set, replaces `cfg.base_url`;
    /// - `api_key`, when set, replaces `cfg.api_key`
    ///   (wrapped as a `SecretString`);
    /// - a model override becomes `cfg.default_model` and is also
    ///   returned for the agent's explicit request model.
    ///
    /// Unset overrides leave the corresponding field
    /// untouched. Selecting a non-OpenAI wire transport from
    /// the split provider is the integrator's dispatch.
    pub fn apply_to_transport_config(
        &self,
        cfg: &mut OpenAiChatConfig,
        registry: &ProviderRegistry,
    ) -> Option<String> {
        if let Some(base_url) = &self.base_url {
            cfg.base_url = base_url.clone();
        }
        if let Some(api_key) = &self.api_key {
            cfg.api_key = Some(SecretString::from(api_key.clone()));
        }
        let selector = self.model.as_ref()?;
        let resolved = self.model_route(registry).model?;
        let url = reqwest::Url::parse(cfg.base_url.trim()).ok();
        let host = url
            .as_ref()
            .and_then(reqwest::Url::host_str)
            .unwrap_or_default()
            .trim_end_matches('.');
        // These wire routes already normalize their own model namespaces.
        // Custom endpoints use the registry-resolved ID (legacy CLI parity).
        let model = if matches!(
            host,
            "api.openai.com"
                | "openrouter.ai"
                | "inference-api.nousresearch.com"
                | "ai-gateway.vercel.sh"
                | "api.kilo.ai"
        ) || host.ends_with(".api.openai.com")
        {
            selector.clone()
        } else {
            resolved
        };
        cfg.default_model = Some(model.clone());
        Some(model)
    }

    /// Apply the turn cap and model onto an agent config.
    ///
    /// `--max-turns` maps onto `AgentConfig::max_iterations`
    /// (the cap field exists: `hermes-agent` `agent.rs`,
    /// mirroring Python `max_iterations`, which
    /// `run_agent.main` sets from `max_turns`). The agent
    /// loop enforces it through its iteration-budget gate,
    /// so no wrapper counter is needed in the integrator's
    /// run loop. `max_turns` values above `usize::MAX`
    /// saturate to `usize::MAX`; `0` stays `0` (immediate
    /// budget exhaustion on the first call). `budget_total`
    /// is left untouched: the legacy flags carry no value
    /// for it. The model override comes from [`Self::apply_to_transport_config`].
    pub fn apply_to_agent_config(&self, cfg: &mut AgentConfig, model_override: Option<String>) {
        cfg.max_iterations = usize::try_from(self.max_turns).unwrap_or(usize::MAX);
        if let Some(model) = model_override {
            cfg.model = model;
        }
    }
}

/// Env-filter directive for a legacy run: `debug` when
/// `--verbose` was passed, else `info`. Pure mapping so the
/// choice is testable without installing the process-global
/// tracing subscriber.
pub fn tracing_filter(verbose: bool) -> &'static str {
    if verbose { "debug" } else { "info" }
}

/// Install the `hermes-observe` tracing subscriber for a
/// legacy run: env filter from [`tracing_filter`], redacting
/// fmt layer over `<logs_dir>/<profile>/agent.log`.
///
/// Returns `Ok(true)` when this call installed the
/// subscriber, `Ok(false)` when one was already installed
/// (the global slot is set-once). On `Err` (bad filter,
/// unwritable log directory), the integrator should warn on
/// stderr and continue: logging setup must never block the
/// run.
pub fn init_tracing(verbose: bool, logs_dir: &Path, profile: &str) -> Result<bool, String> {
    let cfg = hermes_observe::TracingConfig::new(logs_dir.to_path_buf(), profile)
        .with_env_filter(tracing_filter(verbose));
    hermes_observe::init_tracing(&cfg).map_err(|e| e.to_string())
}

impl LegacyRunOptions {
    /// [`init_tracing`] with this run's `verbose` flag.
    pub fn init_tracing_for(&self, logs_dir: &Path, profile: &str) -> Result<bool, String> {
        init_tracing(self.verbose, logs_dir, profile)
    }
}

/// Tool-call log preview truncation, porting `_preview` in
/// Python `agent/tool_executor.py:1254-1255`:
///
/// ```text
/// text[:limit] + "..." if len(text) > limit else text
/// ```
///
/// Counts Unicode scalar values (Rust `chars`), matching
/// Python code-point slicing for valid UTF-8 text: a text
/// with exactly `prefix_chars` characters is returned
/// verbatim, a longer text yields its first `prefix_chars`
/// characters plus `"..."`, and a limit of `0` yields `""`
/// for empty text and `"..."` for any non-empty text.
pub fn preview(text: &str, prefix_chars: usize) -> String {
    if text.chars().count() > prefix_chars {
        let mut out: String = text.chars().take(prefix_chars).collect();
        out.push_str("...");
        out
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_providers::ProviderProfile;
    use secrecy::ExposeSecret;

    fn fields(prompt: &[&str], query: Option<&str>) -> LegacyClapFields {
        LegacyClapFields {
            prompt: prompt.iter().map(|s| s.to_string()).collect(),
            query: query.map(str::to_string),
            ..LegacyClapFields::default()
        }
    }

    fn opts(fields: LegacyClapFields) -> LegacyRunOptions {
        LegacyRunOptions::from_clap_fields(fields).expect("valid fields")
    }

    fn anthropic_registry() -> ProviderRegistry {
        let mut profile = ProviderProfile::new("anthropic");
        profile.aliases = vec!["claude".to_owned()];
        profile
            .model_aliases
            .insert("opus".to_owned(), "claude-opus-4".to_owned());
        let mut registry = ProviderRegistry::new();
        registry.register(profile);
        registry
    }

    #[test]
    fn positional_only_and_multiword_join() {
        // legacy_cli.py:68: " ".join(prompt).strip()
        assert_eq!(
            opts(fields(&["hello"], None)).effective_prompt(),
            Some("hello".to_owned())
        );
        assert_eq!(
            opts(fields(&["hello", "wide", "world"], None)).effective_prompt(),
            Some("hello wide world".to_owned())
        );
        // Only the ends are stripped; inner spacing survives.
        assert_eq!(
            opts(fields(&["  a ", " b  "], None)).effective_prompt(),
            Some("a   b".to_owned())
        );
    }

    #[test]
    fn query_only_is_verbatim() {
        // legacy_cli.py:71: args.query is used as-is.
        assert_eq!(
            opts(fields(&[], Some("ask me"))).effective_prompt(),
            Some("ask me".to_owned())
        );
        assert_eq!(
            opts(fields(&[], Some("  padded  "))).effective_prompt(),
            Some("  padded  ".to_owned())
        );
        // Python truthiness: " " is truthy, so it is a prompt.
        assert_eq!(
            opts(fields(&[], Some(" "))).effective_prompt(),
            Some(" ".to_owned())
        );
    }

    #[test]
    fn both_positional_and_query_is_error() {
        // legacy_cli.py:69-70.
        let err = LegacyRunOptions::from_clap_fields(fields(&["hi"], Some("there"))).unwrap_err();
        assert_eq!(err, LegacyQueryError::BothPromptAndQuery);
        assert_eq!(
            err.to_string(),
            "pass the query either positionally or via --query, not both"
        );
        // A whitespace-only query still conflicts (truthy in
        // Python) when the positional side is non-empty.
        assert_eq!(
            LegacyRunOptions::from_clap_fields(fields(&["hi"], Some(" "))),
            Err(LegacyQueryError::BothPromptAndQuery)
        );
        // resolve_prompt exposes the same rule directly.
        assert_eq!(
            resolve_prompt(&["a".to_owned()], Some("b")),
            Err(LegacyQueryError::BothPromptAndQuery)
        );
    }

    #[test]
    fn empty_query_counts_as_absent() {
        // --query "" is falsy in Python: no conflict, and the
        // positional side wins (legacy_cli.py:69-71).
        assert_eq!(
            opts(fields(&["hi"], Some(""))).effective_prompt(),
            Some("hi".to_owned())
        );
        assert_eq!(opts(fields(&[], Some(""))).effective_prompt(), None);
    }

    #[test]
    fn neither_prompt_nor_query_is_none() {
        // legacy_cli.py:71-75: None here means the caller
        // prints help and exits 0 (unless --list-tools).
        assert_eq!(opts(fields(&[], None)).effective_prompt(), None);
        assert_eq!(opts(fields(&[""], None)).effective_prompt(), None);
        assert_eq!(opts(fields(&["", " "], None)).effective_prompt(), None);
        assert_eq!(resolve_prompt(&[], None), Ok(None));
    }

    #[test]
    fn defaults_match_python_parser() {
        // legacy_cli.py:42-43 (10) and :55-56 (20).
        assert_eq!(DEFAULT_MAX_TURNS, 10);
        assert_eq!(DEFAULT_LOG_PREFIX_CHARS, 20);
        let d = LegacyRunOptions::default();
        assert_eq!(d.prompt, None);
        assert_eq!(d.model, None);
        assert_eq!(d.api_key, None);
        assert_eq!(d.base_url, None);
        assert_eq!(d.max_turns, 10);
        assert!(!d.verbose);
        assert_eq!(d.log_prefix_chars, 20);
        let f = LegacyClapFields::default();
        assert_eq!(f.max_turns, 10);
        assert_eq!(f.log_prefix_chars, 20);
    }

    #[test]
    fn alias_spellings_deliver_identical_options() {
        // The underscore spellings (--api_key, --base_url,
        // --max_turns, --log_prefix_chars) are clap aliases
        // for the same fields (legacy_cli.py:40-43,55-56), so
        // both spellings arrive here as identical values and
        // must produce identical options.
        let hyphen = opts(LegacyClapFields {
            prompt: vec!["hi".to_owned()],
            model: Some("anthropic/claude-sonnet".to_owned()),
            api_key: Some("sk-test".to_owned()),
            base_url: Some("https://example.invalid/v1".to_owned()),
            max_turns: 7,
            verbose: true,
            log_prefix_chars: 42,
            ..LegacyClapFields::default()
        });
        let underscore = opts(LegacyClapFields {
            prompt: vec!["hi".to_owned()],
            model: Some("anthropic/claude-sonnet".to_owned()),
            api_key: Some("sk-test".to_owned()),
            base_url: Some("https://example.invalid/v1".to_owned()),
            max_turns: 7,
            verbose: true,
            log_prefix_chars: 42,
            ..LegacyClapFields::default()
        });
        assert_eq!(hyphen, underscore);
        assert_eq!(hyphen.max_turns, 7);
        assert_eq!(hyphen.log_prefix_chars, 42);
        assert!(hyphen.verbose);
    }

    #[test]
    fn empty_overrides_normalize_to_none() {
        let o = opts(LegacyClapFields {
            model: Some(String::new()),
            api_key: Some(String::new()),
            base_url: Some("   ".to_owned()),
            ..fields(&["hi"], None)
        });
        assert_eq!(o.model, None);
        assert_eq!(o.api_key, None);
        assert_eq!(o.base_url, None);
        // Non-empty values are kept verbatim (no trimming);
        // provider splitting trims its own parts later.
        let o = opts(LegacyClapFields {
            model: Some(" anthropic/claude ".to_owned()),
            ..fields(&["hi"], None)
        });
        assert_eq!(o.model.as_deref(), Some(" anthropic/claude "));
    }

    #[test]
    fn debug_never_shows_api_key() {
        let o = opts(LegacyClapFields {
            api_key: Some("sk-super-secret".to_owned()),
            ..fields(&["hi"], None)
        });
        let rendered = format!("{o:?}");
        assert!(!rendered.contains("sk-super-secret"), "{rendered}");
        assert!(rendered.contains("redacted"), "{rendered}");
        let rendered_fields = format!("{:?}", o);
        assert!(!rendered_fields.contains("sk-super-secret"));
    }

    #[test]
    fn split_known_provider_prefix() {
        let registry = anthropic_registry();
        assert_eq!(
            split_provider_model("anthropic/claude-sonnet", &registry),
            ProviderSplit {
                provider: Some("anthropic".to_owned()),
                model: Some("claude-sonnet".to_owned()),
            }
        );
        // Alias head resolves to the canonical name; head
        // matching is case-insensitive, and the tail goes
        // through the profile's model aliases.
        assert_eq!(
            split_provider_model("CLAUDE/opus", &registry).model,
            Some("claude-opus-4".to_owned())
        );
        assert_eq!(
            split_provider_model("claude/Opus", &registry).provider,
            Some("anthropic".to_owned())
        );
    }

    #[test]
    fn split_unknown_prefix_and_bare_model_kept_whole() {
        let empty = ProviderRegistry::new();
        assert_eq!(
            split_provider_model("foo/bar-baz", &empty),
            ProviderSplit {
                provider: None,
                model: Some("foo/bar-baz".to_owned()),
            }
        );
        assert_eq!(
            split_provider_model("some-bare-model", &empty),
            ProviderSplit {
                provider: None,
                model: Some("some-bare-model".to_owned()),
            }
        );
        // Registry special case: accounts/ ids are model ids.
        let accounts = "accounts/fireworks/models/llama";
        assert_eq!(
            split_provider_model(accounts, &anthropic_registry()),
            ProviderSplit {
                provider: None,
                model: Some(accounts.to_owned()),
            }
        );
    }

    #[test]
    fn split_provider_only_and_empty() {
        let registry = anthropic_registry();
        assert_eq!(
            split_provider_model("anthropic", &registry),
            ProviderSplit {
                provider: Some("anthropic".to_owned()),
                model: None,
            }
        );
        assert_eq!(
            split_provider_model("anthropic/", &registry),
            ProviderSplit {
                provider: Some("anthropic".to_owned()),
                model: None,
            }
        );
        for blank in ["", "   "] {
            assert_eq!(
                split_provider_model(blank, &registry),
                ProviderSplit {
                    provider: None,
                    model: None,
                }
            );
        }
        // No --model override at all.
        assert_eq!(
            LegacyRunOptions::default().model_route(&registry),
            ProviderSplit {
                provider: None,
                model: None,
            }
        );
    }

    #[test]
    fn apply_to_transport_config_overrides() {
        let registry = anthropic_registry();
        let o = opts(LegacyClapFields {
            model: Some("anthropic/claude-sonnet".to_owned()),
            api_key: Some("key-value-distinctive-98765".to_owned()),
            base_url: Some("https://example.invalid/v1".to_owned()),
            ..fields(&["hi"], None)
        });
        let mut cfg = OpenAiChatConfig::new(
            "https://api.openai.com/v1",
            Some(SecretString::from("old-key")),
            Some("gpt-4o-mini".to_owned()),
        );
        let model_override = o.apply_to_transport_config(&mut cfg, &registry);
        assert_eq!(cfg.base_url, "https://example.invalid/v1");
        assert_eq!(
            cfg.api_key.as_ref().expect("key set").expose_secret(),
            "key-value-distinctive-98765"
        );
        assert_eq!(cfg.default_model.as_deref(), Some("claude-sonnet"));
        assert_eq!(model_override.as_deref(), Some("claude-sonnet"));

        // Unknown prefix: whole selector becomes the model.
        let o = opts(LegacyClapFields {
            model: Some("foo/bar".to_owned()),
            ..fields(&["hi"], None)
        });
        let mut cfg = OpenAiChatConfig::new("https://api.openai.com/v1", None, None);
        o.apply_to_transport_config(&mut cfg, &registry);
        assert_eq!(cfg.default_model.as_deref(), Some("foo/bar"));
    }

    #[test]
    fn apply_to_transport_config_no_overrides_untouched() {
        let registry = anthropic_registry();
        let o = LegacyRunOptions::default();
        let mut cfg = OpenAiChatConfig::new(
            "https://api.openai.com/v1",
            Some(SecretString::from("keepme")),
            Some("gpt-4o-mini".to_owned()),
        );
        o.apply_to_transport_config(&mut cfg, &registry);
        assert_eq!(cfg.base_url, "https://api.openai.com/v1");
        assert_eq!(
            cfg.api_key.as_ref().expect("key kept").expose_secret(),
            "keepme"
        );
        assert_eq!(cfg.default_model.as_deref(), Some("gpt-4o-mini"));
        // Provider-only selector keeps the configured model.
        let o = opts(LegacyClapFields {
            model: Some("anthropic".to_owned()),
            ..fields(&["hi"], None)
        });
        o.apply_to_transport_config(&mut cfg, &registry);
        assert_eq!(cfg.default_model.as_deref(), Some("gpt-4o-mini"));
    }

    #[test]
    fn apply_to_agent_config_caps_turns_and_model() {
        // --max-turns -> max_iterations (run_agent.main maps
        // max_turns onto max_iterations the same way).
        let mut agent_cfg = AgentConfig::new("gpt-4o-mini");
        let budget_before = agent_cfg.budget_total;
        LegacyRunOptions {
            max_turns: 7,
            ..LegacyRunOptions::default()
        }
        .apply_to_agent_config(&mut agent_cfg, Some("claude-sonnet".to_owned()));
        assert_eq!(agent_cfg.max_iterations, 7);
        assert_eq!(agent_cfg.model, "claude-sonnet");
        assert_eq!(agent_cfg.budget_total, budget_before);

        // Zero stays zero; huge values saturate.
        let mut agent_cfg = AgentConfig::new("gpt-4o-mini");
        LegacyRunOptions {
            max_turns: 0,
            ..LegacyRunOptions::default()
        }
        .apply_to_agent_config(&mut agent_cfg, None);
        assert_eq!(agent_cfg.max_iterations, 0);
        assert_eq!(agent_cfg.model, "gpt-4o-mini");
        LegacyRunOptions {
            max_turns: u64::MAX,
            ..LegacyRunOptions::default()
        }
        .apply_to_agent_config(&mut agent_cfg, None);
        assert_eq!(agent_cfg.max_iterations, usize::MAX);
        assert_eq!(agent_cfg.model, "gpt-4o-mini");
    }

    #[test]
    fn preview_boundaries() {
        // tool_executor.py:1254-1255 semantics.
        assert_eq!(preview("hello", 20), "hello");
        assert_eq!(preview("hello", 5), "hello");
        assert_eq!(preview("hello!", 5), "hello...");
        assert_eq!(preview("", 0), "");
        assert_eq!(preview("hi", 0), "...");
        assert_eq!(preview("", 20), "");
    }

    #[test]
    fn preview_unicode_counts_scalars() {
        // Each emoji/accent is one char in both Python and
        // Rust; a combining mark counts separately in both.
        assert_eq!(preview("héllo🔥x", 5), "héllo...");
        assert_eq!(preview("héllo🔥", 6), "héllo🔥");
        assert_eq!(preview("e\u{301}x", 2), "e\u{301}...");
        assert_eq!(preview("🔥🔥🔥", 2), "🔥🔥...");
    }

    #[test]
    fn preview_method_uses_run_budget() {
        let mut o = LegacyRunOptions::default();
        assert_eq!(
            o.preview("abcdefghijklmnopqrstu"),
            "abcdefghijklmnopqrst..."
        );
        o.log_prefix_chars = 3;
        assert_eq!(o.preview("abcdef"), "abc...");
        assert_eq!(o.preview("abc"), "abc");
    }

    #[test]
    fn tracing_filter_mapping() {
        assert_eq!(tracing_filter(true), "debug");
        assert_eq!(tracing_filter(false), "info");
        let o = LegacyRunOptions {
            verbose: true,
            ..LegacyRunOptions::default()
        };
        assert!(o.verbose);
    }
}
