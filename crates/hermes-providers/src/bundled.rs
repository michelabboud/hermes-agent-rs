//! Bundled provider profiles (upstream `plugins/model-providers/*`).
//!
//! Data-faithful port of the static `ProviderProfile(...)` rows each
//! upstream plugin registers at import: identity, aliases, display
//! metadata, auth kind, env vars, base/models URLs, aux/fallback
//! models, vision flags, and fixed-temperature policy. Upstream-only
//! fields with no Rust analogue (`models_dev_id`,
//! `prompt_cache_markers_from_catalog`, `relay_aware_catalog`,
//! `supports_health_check`, `supports_model_listing`,
//! `unsupported_response_formats`, callable hooks) are not ported;
//! `LazyHeaders` callable entries (e.g. `User-Agent` lambdas) are
//! dropped, leaving the static string entries. Registration order
//! within the registry does not matter (names are unique); a later
//! integrator registration still wins on collision.

use std::collections::BTreeMap;

use crate::profile::{ApiMode, AuthType, FixedTemperature, PkceProfileConfig, ProviderProfile};
use crate::prompt_cache::PromptCacheTtl;

/// The 46 bundled provider profiles, in name order.
pub fn bundled_profiles() -> Vec<ProviderProfile> {
    vec![
        {
            let mut p = ProviderProfile::new("actual");
            p.api_mode = ApiMode::ChatCompletions;
            p.aliases = vec![
                "actual-computer".to_owned(),
                "actualcomputer".to_owned(),
                "aci".to_owned(),
            ];
            p.display_name = "Actual Computer".to_owned();
            p.description = "Actual Computer - hosted inference via api.actual.inc, or local offline inference via model.base_url in config.yaml".to_owned();
            p.signup_url = "https://actual.inc".to_owned();
            p.base_url = "https://api.actual.inc/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["ACTUAL_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("ai-gateway");
            p.aliases = vec![
                "vercel".to_owned(),
                "vercel-ai-gateway".to_owned(),
                "ai_gateway".to_owned(),
                "aigateway".to_owned(),
            ];
            p.base_url = "https://ai-gateway.vercel.sh/v1".to_owned();
            p.default_aux_model = "google/gemini-3-flash".to_owned();
            p.env_vars = vec!["AI_GATEWAY_API_KEY".to_owned()];
            p.default_headers = BTreeMap::from([
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba");
            p.aliases = vec![
                "dashscope".to_owned(),
                "alibaba-cloud".to_owned(),
                "qwen-dashscope".to_owned(),
                "aliyun".to_owned(),
            ];
            p.base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1".to_owned();
            p.env_vars = vec!["DASHSCOPE_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba-cn");
            p.aliases = vec!["dashscope-cn".to_owned(), "alibaba-cloud-cn".to_owned()];
            p.display_name = "Alibaba Cloud DashScope (China)".to_owned();
            p.description = "Alibaba Cloud DashScope, mainland-China endpoint".to_owned();
            p.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1".to_owned();
            p.env_vars = vec![
                "DASHSCOPE_API_KEY".to_owned(),
                "DASHSCOPE_CN_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba-coding-plan");
            p.aliases = vec![
                "alibaba_coding".to_owned(),
                "alibaba-coding".to_owned(),
                "dashscope-coding".to_owned(),
            ];
            p.display_name = "Alibaba Cloud (Coding Plan)".to_owned();
            p.description = "Alibaba Cloud Coding Plan (Dedicated coding tier)".to_owned();
            p.signup_url = "https://help.aliyun.com/zh/model-studio/".to_owned();
            p.base_url = "https://coding-intl.dashscope.aliyuncs.com/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "ALIBABA_CODING_PLAN_API_KEY".to_owned(),
                "DASHSCOPE_API_KEY".to_owned(),
                "ALIBABA_CODING_PLAN_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba-coding-plan-cn");
            p.aliases = vec![
                "alibaba-coding-cn".to_owned(),
                "dashscope-coding-cn".to_owned(),
            ];
            p.display_name = "Alibaba Cloud (Coding Plan, China)".to_owned();
            p.description = "Alibaba Cloud Coding Plan, mainland-China endpoint".to_owned();
            p.signup_url = "https://help.aliyun.com/zh/model-studio/".to_owned();
            p.base_url = "https://coding.dashscope.aliyuncs.com/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "ALIBABA_CODING_PLAN_CN_API_KEY".to_owned(),
                "ALIBABA_CODING_PLAN_API_KEY".to_owned(),
                "DASHSCOPE_API_KEY".to_owned(),
                "ALIBABA_CODING_PLAN_CN_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba-token-plan");
            p.aliases = vec!["dashscope-token-plan".to_owned()];
            p.display_name = "Alibaba Cloud (Token Plan)".to_owned();
            p.description = "Alibaba Cloud Model Studio Token Plan (flat-token tier)".to_owned();
            p.signup_url = "https://help.aliyun.com/zh/model-studio/".to_owned();
            p.base_url =
                "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "ALIBABA_TOKEN_PLAN_API_KEY".to_owned(),
                "ALIBABA_TOKEN_PLAN_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("alibaba-token-plan-cn");
            p.aliases = vec!["dashscope-token-plan-cn".to_owned()];
            p.display_name = "Alibaba Cloud (Token Plan, China)".to_owned();
            p.description =
                "Alibaba Cloud Model Studio Token Plan, mainland-China endpoint".to_owned();
            p.signup_url = "https://help.aliyun.com/zh/model-studio/".to_owned();
            p.base_url =
                "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "ALIBABA_TOKEN_PLAN_CN_API_KEY".to_owned(),
                "ALIBABA_TOKEN_PLAN_API_KEY".to_owned(),
                "ALIBABA_TOKEN_PLAN_CN_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("anthropic");
            p.api_mode = ApiMode::AnthropicMessages;
            p.aliases = vec![
                "claude".to_owned(),
                "claude-oauth".to_owned(),
                "claude-code".to_owned(),
            ];
            p.base_url = "https://api.anthropic.com".to_owned();
            p.default_aux_model = "claude-haiku-4-5-20251001".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "ANTHROPIC_API_KEY".to_owned(),
                "ANTHROPIC_TOKEN".to_owned(),
                "CLAUDE_CODE_OAUTH_TOKEN".to_owned(),
            ];
            // Hermes-native PKCE login (Python
            // `agent/anthropic_credentials.py:36-45,951`): public
            // client, fixed console redirect with `code=true`
            // (manual `code#state` paste — Anthropic registers no
            // loopback redirect for this client), JSON token
            // exchange to platform.claude.com with the console
            // endpoint as fallback. `auth_type` stays `api_key`
            // exactly as upstream; the PKCE config is additive.
            p.pkce = Some(PkceProfileConfig {
                client_id: "9d1c250a-e61b-44d9-88ed-5944d1962f5e".to_owned(),
                auth_url: "https://claude.ai/oauth/authorize".to_owned(),
                token_url: "https://platform.claude.com/v1/oauth/token".to_owned(),
                scopes: vec![
                    "org:create_api_key".to_owned(),
                    "user:profile".to_owned(),
                    "user:inference".to_owned(),
                ],
                // Authorize host is claude.ai but the token host is
                // platform.claude.com (not a subdomain of claude.ai),
                // so the token allowlist names claude.com explicitly.
                allowed_hosts: vec!["claude.com".to_owned()],
                manual_redirect_uri: Some(
                    "https://console.anthropic.com/oauth/code/callback".to_owned(),
                ),
                authorize_extra_params: BTreeMap::from([("code".to_owned(), "true".to_owned())]),
                fallback_token_urls: vec![
                    "https://console.anthropic.com/v1/oauth/token".to_owned(),
                ],
                ..PkceProfileConfig::default()
            });
            p
        },
        {
            let mut p = ProviderProfile::new("arcee");
            p.aliases = vec!["arcee-ai".to_owned(), "arceeai".to_owned()];
            p.base_url = "https://api.arcee.ai/api/v1".to_owned();
            p.env_vars = vec!["ARCEEAI_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("azure-foundry");
            p.aliases = vec![
                "azure".to_owned(),
                "azure-ai-foundry".to_owned(),
                "azure-ai".to_owned(),
            ];
            p.display_name = "Azure Foundry".to_owned();
            p.description =
                "Microsoft Foundry - OpenAI-compatible endpoint (user-supplied base URL)"
                    .to_owned();
            p.signup_url = "https://ai.azure.com/".to_owned();
            p.base_url = "".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "AZURE_FOUNDRY_API_KEY".to_owned(),
                "AZURE_FOUNDRY_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("bedrock");
            p.api_mode = ApiMode::BedrockConverse;
            p.aliases = vec![
                "aws".to_owned(),
                "aws-bedrock".to_owned(),
                "amazon-bedrock".to_owned(),
                "amazon".to_owned(),
            ];
            p.base_url = "https://bedrock-runtime.us-east-1.amazonaws.com".to_owned();
            p.auth_type = AuthType::from_python("aws_sdk");
            p
        },
        {
            let mut p = ProviderProfile::new("commandcode");
            p.api_mode = ApiMode::ChatCompletions;
            p.aliases = vec!["commandcode-chat".to_owned()];
            p.display_name = "CommandCode".to_owned();
            p.description = "CommandCode — 20+ models via OpenAI-compatible API".to_owned();
            p.signup_url = "https://commandcode.ai/".to_owned();
            p.base_url = "https://api.commandcode.ai/provider/v1".to_owned();
            p.models_url = "https://api.commandcode.ai/provider/v1/models".to_owned();
            p.default_aux_model = "deepseek/deepseek-v4-flash".to_owned();
            p.env_vars = vec![
                "COMMANDCODE_API_KEY".to_owned(),
                "COMMANDCODE_BASE_URL".to_owned(),
            ];
            p.fallback_models = vec![
                "deepseek/deepseek-v4-pro".to_owned(),
                "deepseek/deepseek-v4-flash".to_owned(),
                "Qwen/Qwen3.7-Max".to_owned(),
                "Qwen/Qwen3.6-Plus".to_owned(),
                "moonshotai/Kimi-K2.6".to_owned(),
                "zai-org/GLM-5.1".to_owned(),
                "MiniMaxAI/MiniMax-M2.7".to_owned(),
                "stepfun/Step-3.5-Flash".to_owned(),
                "xiaomi/mimo-v2.5-pro".to_owned(),
                "google/gemini-3.5-flash".to_owned(),
                "gpt-5.5".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("commandcode-anthropic");
            p.api_mode = ApiMode::AnthropicMessages;
            p.aliases = vec!["commandcode-claude".to_owned()];
            p.display_name = "CommandCode (Anthropic)".to_owned();
            p.description = "CommandCode — Claude models via Anthropic Messages API".to_owned();
            p.signup_url = "https://commandcode.ai/".to_owned();
            p.base_url = "https://api.commandcode.ai/provider/v1".to_owned();
            p.models_url = "https://api.commandcode.ai/provider/v1/models".to_owned();
            p.default_aux_model = "claude-haiku-4-5-20251001".to_owned();
            p.env_vars = vec![
                "COMMANDCODE_API_KEY".to_owned(),
                "COMMANDCODE_ANTHROPIC_BASE_URL".to_owned(),
            ];
            p.fallback_models = vec![
                "claude-sonnet-4-6".to_owned(),
                "claude-opus-4-7".to_owned(),
                "claude-haiku-4-5-20251001".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("custom");
            p.aliases = vec![
                "ollama".to_owned(),
                "local".to_owned(),
                "vllm".to_owned(),
                "llamacpp".to_owned(),
                "llama.cpp".to_owned(),
                "llama-cpp".to_owned(),
            ];
            p.base_url = "".to_owned();
            p
        },
        {
            let mut p = ProviderProfile::new("deepinfra");
            p.aliases = vec!["deep-infra".to_owned(), "deepinfra-ai".to_owned()];
            p.display_name = "DeepInfra".to_owned();
            p.description = "DeepInfra — 100+ open models, pay-per-use".to_owned();
            p.signup_url = "https://deepinfra.com/dash/api_keys".to_owned();
            p.base_url = "https://api.deepinfra.com/v1/openai".to_owned();
            p.default_aux_model = "deepseek-ai/DeepSeek-V4-Flash".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "DEEPINFRA_API_KEY".to_owned(),
                "DEEPINFRA_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("deepseek");
            p.aliases = vec!["deepseek-chat".to_owned(), "deep-seek".to_owned()];
            p.display_name = "DeepSeek".to_owned();
            p.description = "DeepSeek — native DeepSeek API".to_owned();
            p.signup_url = "https://platform.deepseek.com/".to_owned();
            p.base_url = "https://api.deepseek.com/v1".to_owned();
            p.default_aux_model = "deepseek-flash".to_owned();
            p.env_vars = vec!["DEEPSEEK_API_KEY".to_owned()];
            p.fallback_models = vec!["deepseek-v4-pro".to_owned(), "deepseek-flash".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("fireworks");
            p.aliases = vec!["fireworks-ai".to_owned(), "fw".to_owned()];
            p.display_name = "Fireworks AI".to_owned();
            p.description = "Fireworks AI — OpenAI-compatible direct model API".to_owned();
            p.signup_url = "https://app.fireworks.ai/settings/users/api-keys".to_owned();
            p.base_url = "https://api.fireworks.ai/inference/v1".to_owned();
            p.default_aux_model = "accounts/fireworks/models/glm-5p2".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["FIREWORKS_API_KEY".to_owned()];
            p.fallback_models = vec![
                "accounts/fireworks/models/kimi-k2p6".to_owned(),
                "accounts/fireworks/models/glm-5p2".to_owned(),
                "accounts/fireworks/models/kimi-k2p7-code".to_owned(),
            ];
            p.default_headers = BTreeMap::from([
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p
        },
        {
            let mut p = ProviderProfile::new("gmi");
            p.aliases = vec!["gmi-cloud".to_owned(), "gmicloud".to_owned()];
            p.display_name = "GMI Cloud".to_owned();
            p.description = "GMI Cloud — multi-model direct API (slash-form model IDs)".to_owned();
            p.signup_url = "https://www.gmicloud.ai/".to_owned();
            p.base_url = "https://api.gmi-serving.com/v1".to_owned();
            p.default_aux_model = "google/gemini-3.1-flash-lite-preview".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["GMI_API_KEY".to_owned(), "GMI_BASE_URL".to_owned()];
            p.fallback_models = vec![
                "zai-org/GLM-5.1-FP8".to_owned(),
                "deepseek-ai/DeepSeek-V3.2".to_owned(),
                "moonshotai/Kimi-K2.5".to_owned(),
                "google/gemini-3.1-flash-lite-preview".to_owned(),
                "anthropic/claude-sonnet-5".to_owned(),
                "anthropic/claude-sonnet-4.6".to_owned(),
                "openai/gpt-5.4".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("huggingface");
            p.aliases = vec![
                "hf".to_owned(),
                "hugging-face".to_owned(),
                "huggingface-hub".to_owned(),
            ];
            p.display_name = "HuggingFace".to_owned();
            p.description = "HuggingFace Inference API".to_owned();
            p.signup_url = "https://huggingface.co/settings/tokens".to_owned();
            p.base_url = "https://router.huggingface.co/v1".to_owned();
            p.env_vars = vec!["HF_TOKEN".to_owned()];
            p.fallback_models = vec![
                "Qwen/Qwen3.5-72B-Instruct".to_owned(),
                "deepseek-ai/DeepSeek-V3.2".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("kilocode");
            p.aliases = vec![
                "kilo-code".to_owned(),
                "kilo".to_owned(),
                "kilo-gateway".to_owned(),
            ];
            p.base_url = "https://api.kilo.ai/api/gateway".to_owned();
            p.default_aux_model = "google/gemini-3.6-flash".to_owned();
            p.env_vars = vec!["KILOCODE_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("kimi-coding");
            p.aliases = vec![
                "kimi".to_owned(),
                "moonshot".to_owned(),
                "kimi-for-coding".to_owned(),
            ];
            p.base_url = "https://api.moonshot.ai/v1".to_owned();
            p.default_aux_model = "kimi-k2-turbo-preview".to_owned();
            p.env_vars = vec!["KIMI_API_KEY".to_owned(), "KIMI_CODING_API_KEY".to_owned()];
            p.default_headers = BTreeMap::from([
                ("Accept-Encoding".to_owned(), "gzip".to_owned()),
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p.fixed_temperature = FixedTemperature::Omit;
            p.default_max_tokens = Some(32000);
            p
        },
        {
            let mut p = ProviderProfile::new("kimi-coding-cn");
            p.aliases = vec!["kimi-cn".to_owned(), "moonshot-cn".to_owned()];
            p.base_url = "https://api.moonshot.cn/v1".to_owned();
            p.default_aux_model = "kimi-k2-turbo-preview".to_owned();
            p.env_vars = vec!["KIMI_CN_API_KEY".to_owned()];
            p.default_headers = BTreeMap::from([
                ("Accept-Encoding".to_owned(), "gzip".to_owned()),
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p.fixed_temperature = FixedTemperature::Omit;
            p.default_max_tokens = Some(32000);
            p
        },
        {
            let mut p = ProviderProfile::new("lmstudio");
            p.display_name = "LM Studio".to_owned();
            p.env_vars = vec!["LM_API_KEY".to_owned(), "LM_BASE_URL".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("meta-ai");
            p.api_mode = ApiMode::CodexResponses;
            p.aliases = vec![
                "meta".to_owned(),
                "muse".to_owned(),
                "muse-spark".to_owned(),
                "model-api".to_owned(),
                "msl".to_owned(),
            ];
            p.display_name = "Meta Model API".to_owned();
            p.description = "Meta Muse Spark family (Meta Superintelligence Labs)".to_owned();
            p.signup_url = "https://developer.meta.com/ai/".to_owned();
            p.base_url = "https://api.meta.ai/v1".to_owned();
            p.default_aux_model = "muse-spark-1.2-contributor".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "MODEL_API_KEY".to_owned(),
                "META_API_KEY".to_owned(),
                "META_MODEL_API_KEY".to_owned(),
                "META_BASE_URL".to_owned(),
            ];
            p.fallback_models = vec!["muse-spark-1.2".to_owned()];
            p.supports_vision = true;
            p.supports_vision_tool_messages = false;
            p.default_max_tokens = Some(16384);
            p
        },
        {
            let mut p = ProviderProfile::new("minimax");
            p.api_mode = ApiMode::AnthropicMessages;
            p.aliases = vec!["mini-max".to_owned()];
            p.base_url = "https://api.minimax.io/anthropic".to_owned();
            p.fallback_models = hermes_llm::models::curated_model_ids(&p.name, "");
            p.default_aux_model = "MiniMax-M3".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["MINIMAX_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("minimax-cn");
            p.api_mode = ApiMode::AnthropicMessages;
            p.aliases = vec!["minimax-china".to_owned(), "minimax_cn".to_owned()];
            p.base_url = "https://api.minimaxi.com/anthropic".to_owned();
            p.fallback_models = hermes_llm::models::curated_model_ids(&p.name, "");
            p.default_aux_model = "MiniMax-M3".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["MINIMAX_CN_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("minimax-oauth");
            p.api_mode = ApiMode::AnthropicMessages;
            p.aliases = vec![
                "minimax_oauth".to_owned(),
                "minimax-portal".to_owned(),
                "minimax-global".to_owned(),
                "minimax-oauth-io".to_owned(),
            ];
            p.display_name = "MiniMax (OAuth)".to_owned();
            p.description = "MiniMax via OAuth browser flow — no API key required".to_owned();
            p.signup_url = "https://api.minimax.io/".to_owned();
            p.base_url = "https://api.minimax.io/anthropic".to_owned();
            p.fallback_models = hermes_llm::models::curated_model_ids(&p.name, "");
            p.default_aux_model = "MiniMax-M2.7".to_owned();
            p.auth_type = AuthType::from_python("oauth_external");
            p
        },
        {
            let mut p = ProviderProfile::new("nebius-token-factory");
            p.aliases = vec![
                "nebius".to_owned(),
                "nebius-tokenfactory".to_owned(),
                "nebius-tf".to_owned(),
                "token-factory".to_owned(),
                "tokenfactory".to_owned(),
            ];
            p.display_name = "Nebius Token Factory".to_owned();
            p.description = "Nebius Token Factory — OpenAI-compatible inference".to_owned();
            p.signup_url = "https://tokenfactory.nebius.com/".to_owned();
            p.base_url = "https://api.tokenfactory.nebius.com/v1".to_owned();
            p.models_url = "https://api.tokenfactory.nebius.com/v1/models?verbose=true".to_owned();
            p.default_aux_model = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "NEBIUS_API_KEY".to_owned(),
                "NEBIUS_TOKEN_FACTORY_API_KEY".to_owned(),
                "NEBIUS_BASE_URL".to_owned(),
            ];
            p.fallback_models = vec![
                "Qwen/Qwen3.5-397B-A17B-fast".to_owned(),
                "deepseek-ai/DeepSeek-V4-Pro".to_owned(),
                "zai-org/GLM-5.1".to_owned(),
                "moonshotai/Kimi-K2.5-fast".to_owned(),
                "MiniMaxAI/MiniMax-M2.5-fast".to_owned(),
                "deepseek-ai/DeepSeek-V3.2-fast".to_owned(),
                "NousResearch/Hermes-4-70B".to_owned(),
                "openai/gpt-oss-120b-fast".to_owned(),
                "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("nous");
            p.aliases = vec!["nous-portal".to_owned(), "nousresearch".to_owned()];
            p.display_name = "Nous Research".to_owned();
            p.description = "Nous Research — Hermes model family".to_owned();
            p.signup_url = "https://nousresearch.com/".to_owned();
            p.base_url = "https://inference-api.nousresearch.com/v1".to_owned();
            p.auth_type = AuthType::from_python("oauth_device_code");
            p.env_vars = vec!["NOUS_API_KEY".to_owned()];
            p.fallback_models = vec!["hermes-3-405b".to_owned(), "hermes-3-70b".to_owned()];
            p.prompt_cache_max_ttl = Some(PromptCacheTtl::OneHour);
            p
        },
        {
            let mut p = ProviderProfile::new("novita");
            p.aliases = vec!["novita-ai".to_owned(), "novitaai".to_owned()];
            p.display_name = "NovitaAI".to_owned();
            p.description = "NovitaAI — AI-native cloud for builders and agents".to_owned();
            p.signup_url = "https://novita.ai/settings/key-management".to_owned();
            p.base_url = "https://api.novita.ai/openai/v1".to_owned();
            p.default_aux_model = "deepseek/deepseek-v3-0324".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["NOVITA_API_KEY".to_owned(), "NOVITA_BASE_URL".to_owned()];
            p.fallback_models = vec![
                "moonshotai/kimi-k2.5".to_owned(),
                "minimax/minimax-m2.7".to_owned(),
                "zai-org/glm-5".to_owned(),
                "deepseek/deepseek-v3-0324".to_owned(),
                "deepseek/deepseek-r1-0528".to_owned(),
                "qwen/qwen3-235b-a22b-fp8".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("nvidia");
            p.aliases = vec![
                "nvidia-nim".to_owned(),
                "nim".to_owned(),
                "build-nvidia".to_owned(),
                "nemotron".to_owned(),
            ];
            p.display_name = "NVIDIA NIM".to_owned();
            p.description = "NVIDIA NIM — accelerated inference".to_owned();
            p.signup_url = "https://build.nvidia.com/".to_owned();
            p.base_url = "https://integrate.api.nvidia.com/v1".to_owned();
            p.env_vars = vec!["NVIDIA_API_KEY".to_owned()];
            p.fallback_models = vec![
                "nvidia/llama-3.1-nemotron-70b-instruct".to_owned(),
                "nvidia/llama-3.3-70b-instruct".to_owned(),
            ];
            p.default_max_tokens = Some(16384);
            p
        },
        {
            let mut p = ProviderProfile::new("ollama-cloud");
            p.aliases = vec!["ollama_cloud".to_owned()];
            p.base_url = "https://ollama.com/v1".to_owned();
            p.default_aux_model = "nemotron-3-nano:30b".to_owned();
            p.env_vars = vec!["OLLAMA_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("openai-codex");
            p.api_mode = ApiMode::CodexResponses;
            p.aliases = vec!["codex".to_owned(), "openai_codex".to_owned()];
            p.base_url = "https://chatgpt.com/backend-api/codex".to_owned();
            p.auth_type = AuthType::from_python("oauth_external");
            p
        },
        {
            let mut p = ProviderProfile::new("opencode-go");
            p.aliases = vec![
                "opencode_go".to_owned(),
                "go".to_owned(),
                "opencode-go-sub".to_owned(),
            ];
            p.base_url = "https://opencode.ai/zen/go/v1".to_owned();
            p.default_aux_model = "glm-5".to_owned();
            p.env_vars = vec!["OPENCODE_GO_API_KEY".to_owned()];
            p.supports_vision_tool_messages = false;
            p.default_headers = BTreeMap::from([
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p
        },
        {
            let mut p = ProviderProfile::new("opencode-zen");
            p.aliases = vec![
                "opencode".to_owned(),
                "opencode_zen".to_owned(),
                "zen".to_owned(),
            ];
            p.base_url = "https://opencode.ai/zen/v1".to_owned();
            p.default_aux_model = "gemini-3-flash".to_owned();
            p.env_vars = vec!["OPENCODE_ZEN_API_KEY".to_owned()];
            p.default_headers = BTreeMap::from([
                (
                    "HTTP-Referer".to_owned(),
                    "https://hermes-agent.nousresearch.com".to_owned(),
                ),
                ("X-Title".to_owned(), "Hermes Agent".to_owned()),
            ]);
            p
        },
        {
            let mut p = ProviderProfile::new("openrouter");
            p.aliases = vec!["or".to_owned()];
            p.display_name = "OpenRouter".to_owned();
            p.description = "OpenRouter — unified API for 200+ models".to_owned();
            p.signup_url = "https://openrouter.ai/keys".to_owned();
            p.base_url = "https://openrouter.ai/api/v1".to_owned();
            p.models_url = "https://openrouter.ai/api/v1/models".to_owned();
            p.env_vars = vec!["OPENROUTER_API_KEY".to_owned()];
            p.fallback_models = vec![
                "anthropic/claude-sonnet-4.6".to_owned(),
                "openai/gpt-5.4".to_owned(),
                "deepseek/deepseek-chat".to_owned(),
                "google/gemini-helium".to_owned(),
                "google/gemini-3.8-flash".to_owned(),
                "google/gemini-3.7-flash".to_owned(),
                "qwen/qwen3-plus".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("qwen-oauth");
            p.aliases = vec![
                "qwen".to_owned(),
                "qwen-portal".to_owned(),
                "qwen-cli".to_owned(),
            ];
            p.base_url = "https://portal.qwen.ai/v1".to_owned();
            p.auth_type = AuthType::from_python("oauth_external");
            p.env_vars = vec!["QWEN_API_KEY".to_owned()];
            p.default_max_tokens = Some(65536);
            p
        },
        {
            let mut p = ProviderProfile::new("router");
            p.api_mode = ApiMode::CodexResponses;
            p.aliases = vec![
                "ramp-router".to_owned(),
                "ramp".to_owned(),
                "router.com".to_owned(),
            ];
            p.display_name = "Ramp Router".to_owned();
            p.description = "Ramp Router (router.com) — routes each request to the cheapest model that clears your quality bar".to_owned();
            p.signup_url = "https://app.router.com/keys".to_owned();
            p.base_url = "https://api.router.com/v1".to_owned();
            p.default_aux_model = "gpt-5.4-mini".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec![
                "RAMP_ROUTER_API_KEY".to_owned(),
                "ROUTER_API_KEY".to_owned(),
                "RAMP_ROUTER_BASE_URL".to_owned(),
            ];
            p.supports_vision = true;
            p
        },
        {
            let mut p = ProviderProfile::new("stepfun");
            p.aliases = vec!["step".to_owned(), "stepfun-coding-plan".to_owned()];
            p.base_url = "https://api.stepfun.ai/step_plan/v1".to_owned();
            p.default_aux_model = "step-3.5-flash".to_owned();
            p.env_vars = vec!["STEPFUN_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("tencent-tokenhub");
            p.display_name = "Tencent TokenHub".to_owned();
            p.env_vars = vec![
                "TOKENHUB_API_KEY".to_owned(),
                "TOKENHUB_BASE_URL".to_owned(),
            ];
            p
        },
        {
            let mut p = ProviderProfile::new("upstage");
            p.aliases = vec!["solar".to_owned()];
            p.display_name = "Upstage Solar".to_owned();
            p.description = "Upstage (Solar API)".to_owned();
            p.signup_url = "https://console.upstage.ai/api-keys".to_owned();
            p.base_url = "https://api.upstage.ai/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["UPSTAGE_API_KEY".to_owned(), "UPSTAGE_BASE_URL".to_owned()];
            p.fallback_models = vec!["solar-pro3".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("vertex");
            p.api_mode = ApiMode::ChatCompletions;
            p.aliases = vec![
                "google-vertex".to_owned(),
                "vertex-ai".to_owned(),
                "gcp-vertex".to_owned(),
                "vertexai".to_owned(),
            ];
            p.base_url = "https://aiplatform.googleapis.com".to_owned();
            p.default_aux_model = "google/gemini-3.6-flash".to_owned();
            p.auth_type = AuthType::from_python("vertex");
            p
        },
        {
            let mut p = ProviderProfile::new("xai");
            p.api_mode = ApiMode::CodexResponses;
            p.aliases = vec!["grok".to_owned(), "x-ai".to_owned(), "x.ai".to_owned()];
            p.base_url = "https://api.x.ai/v1".to_owned();
            p.auth_type = AuthType::from_python("api_key");
            p.env_vars = vec!["XAI_API_KEY".to_owned()];
            p
        },
        {
            let mut p = ProviderProfile::new("xiaomi");
            p.aliases = vec!["mimo".to_owned(), "xiaomi-mimo".to_owned()];
            p.base_url = "https://api.xiaomimimo.com/v1".to_owned();
            p.env_vars = vec!["XIAOMI_API_KEY".to_owned()];
            p.supports_vision = true;
            p.supports_vision_tool_messages = false;
            p
        },
        {
            let mut p = ProviderProfile::new("zai");
            p.aliases = vec![
                "glm".to_owned(),
                "z-ai".to_owned(),
                "z.ai".to_owned(),
                "zhipu".to_owned(),
            ];
            p.display_name = "Z.AI (GLM)".to_owned();
            p.description = "Z.AI / GLM — Zhipu AI models".to_owned();
            p.signup_url = "https://z.ai/".to_owned();
            p.base_url = "https://api.z.ai/api/paas/v4".to_owned();
            p.default_aux_model = "glm-4.5-flash".to_owned();
            p.env_vars = vec![
                "GLM_API_KEY".to_owned(),
                "ZAI_API_KEY".to_owned(),
                "Z_AI_API_KEY".to_owned(),
            ];
            p.fallback_models = vec![
                "glm-5.2".to_owned(),
                "glm-5".to_owned(),
                "glm-4-9b".to_owned(),
            ];
            p
        },
    ]
}

/// Type-level PKCE registration capability: the profiles in
/// `profiles` that carry a PKCE configuration
/// ([`ProviderProfile::pkce_config`] is `Some`), in input order.
///
/// Registration surface only — this registers no provider by
/// itself. Zero in-tree Python *plugin* providers register
/// `start_pkce_login`; the one bundled carrier is Anthropic,
/// whose Hermes-native manual-paste PKCE config mirrors Python
/// `agent/anthropic_credentials.py` (not a plugin hook).
pub fn pkce_capable_profiles(profiles: &[ProviderProfile]) -> Vec<&ProviderProfile> {
    profiles
        .iter()
        .filter(|profile| profile.pkce_config().is_some())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::PkceProfileConfig;

    #[test]
    fn helium_openrouter_fallback_catalog_keeps_existing_models_available() {
        let profiles = bundled_profiles();
        let openrouter = profiles
            .iter()
            .find(|profile| profile.name == "openrouter")
            .unwrap();
        for model in [
            "google/gemini-helium",
            "google/gemini-3.8-flash",
            "google/gemini-3.7-flash",
            "anthropic/claude-sonnet-4.6",
            "openai/gpt-5.4",
            "deepseek/deepseek-chat",
            "qwen/qwen3-plus",
        ] {
            assert!(
                openrouter.fallback_models.iter().any(|id| id == model),
                "{model}"
            );
        }
        assert_eq!(
            openrouter
                .fallback_models
                .iter()
                .filter(|model| model.as_str() == "google/gemini-helium")
                .count(),
            1
        );
    }

    #[test]
    fn anthropic_is_the_only_bundled_pkce_profile() {
        let profiles = bundled_profiles();
        assert_eq!(profiles.len(), 46);
        // No in-tree Python *plugin* provider registers
        // start_pkce_login; Anthropic's Hermes-native PKCE config
        // (anthropic_credentials.py constants) is the only
        // bundled carrier.
        let capable = pkce_capable_profiles(&profiles);
        assert_eq!(capable.len(), 1);
        assert_eq!(capable[0].name, "anthropic");
        let cfg = capable[0].pkce_config().expect("anthropic pkce");
        assert_eq!(cfg.client_id, "9d1c250a-e61b-44d9-88ed-5944d1962f5e");
        assert_eq!(cfg.auth_url, "https://claude.ai/oauth/authorize");
        assert_eq!(
            cfg.all_token_urls(),
            [
                "https://platform.claude.com/v1/oauth/token",
                "https://console.anthropic.com/v1/oauth/token"
            ]
        );
        assert_eq!(
            cfg.scopes,
            ["org:create_api_key", "user:profile", "user:inference"]
        );
        assert!(cfg.is_manual_paste());
        assert_eq!(
            cfg.manual_redirect_uri.as_deref(),
            Some("https://console.anthropic.com/oauth/code/callback")
        );
        assert_eq!(
            cfg.authorize_extra_params.get("code").map(String::as_str),
            Some("true")
        );
        // Upstream auth_type is untouched by the additive config.
        assert_eq!(capable[0].auth_type, AuthType::from_python("api_key"));
    }

    #[test]
    fn pkce_capable_profiles_selects_only_configured_profiles() {
        let mut plain = ProviderProfile::new("plain");
        plain.pkce = None;
        let mut capable = ProviderProfile::new("capable");
        capable.pkce = Some(PkceProfileConfig {
            client_id: "cid".to_owned(),
            auth_url: "https://auth.example.com/authorize".to_owned(),
            token_url: "https://auth.example.com/token".to_owned(),
            ..PkceProfileConfig::default()
        });
        let profiles = vec![plain, capable];
        let selected = pkce_capable_profiles(&profiles);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].name, "capable");
    }
}
