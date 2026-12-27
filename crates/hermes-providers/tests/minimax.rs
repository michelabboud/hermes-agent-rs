//! The selected provider owns the Messages replay contract even when it hosts
//! another vendor's model.
use hermes_llm::{
    AnthropicConfig, AnthropicTransport, NormalizedRequest, models::curated_model_ids,
};
use hermes_providers::bundled_profiles;
use serde_json::{Value, json};

#[test]
fn minimax_catalogs_include_flash_without_changing_the_selected_model() {
    let profiles = bundled_profiles();
    for name in ["minimax", "minimax-cn", "minimax-oauth"] {
        let profile = profiles.iter().find(|p| p.name == name).expect("profile");
        let models = curated_model_ids(name, "custom-current");
        assert!(models.iter().any(|id| id == "custom-current"));
        assert!(models.iter().any(|id| id == "DeepSeek-Flash"), "{name}");
        assert!(models.contains(&profile.default_aux_model));
        assert!(
            profile
                .fallback_models
                .iter()
                .any(|id| id == "DeepSeek-Flash")
        );
        for alias in &profile.aliases {
            assert_eq!(
                curated_model_ids(alias, "custom-current"),
                models,
                "{alias}"
            );
        }
        assert_eq!(
            models.iter().any(|id| id == "MiniMax-M2.7-highspeed"),
            name == "minimax-oauth"
        );
    }
}

fn replay(host: &str, issuer: &str) -> Value {
    let client = AnthropicTransport::new(AnthropicConfig::new(
        format!("https://{host}/anthropic"),
        None,
        None,
    ));
    let model = "DeepSeek-Flash";
    let request = NormalizedRequest::new(
        model,
        vec![
            json!({"role":"user","content":"first"}),
            json!({"role":"assistant","content":"answer","reasoning_details":[{
                "type":"anthropic.native_assistant","_issuer_kind":issuer,"_issuer_model":model,
                "content":[{"type":"thinking","thinking":"prior","signature":"fixture-signature"},
                           {"type":"text","text":"answer"}]
            }]}),
            json!({"role":"user","content":"next"}),
        ],
    );
    client.build_body(&request, false).expect("wire request")["messages"][1]["content"].clone()
}

#[test]
fn minimax_replays_signed_flash_history_only_for_its_issuing_route() {
    for host in ["api.minimax.io", "api.minimaxi.com"] {
        let blocks = replay(host, host);
        assert_eq!(
            blocks[0]["signature"], "fixture-signature",
            "{host}: {blocks}"
        );
        assert_eq!(blocks[1]["text"], "answer");
        assert!(
            !replay(host, "api.deepseek.com")
                .to_string()
                .contains("fixture-signature")
        );
    }
    assert!(
        !replay("api.deepseek.com", "api.deepseek.com")
            .to_string()
            .contains("fixture-signature")
    );
}
