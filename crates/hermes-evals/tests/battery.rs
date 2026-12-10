//! Integration tests: default battery, per-scenario behaviour
//! (including through the compression seam with a fake), and the
//! orchestrator/protocol exit-code wiring.

use std::sync::Arc;

use hermes_contracts::MessageRecord;
use hermes_evals::{
    BatteryConfig, CompactionScenario, CompressionOutcome, CompressionSeam, FnScenario,
    IncidentRecord, PostmortemScenario, Scenario, ScenarioOutcome, ScenarioStatus,
    WireCanaryScenario, canned_incidents, diagnose_incident, normalize_canned_payload,
    parse_worker_output, run_battery, wire_canary_failures,
};

#[test]
fn default_battery_all_pass_sequential_and_parallel() {
    let battery = hermes_evals::default_battery().unwrap();
    assert_eq!(battery.len(), 3);
    for config in [BatteryConfig::sequential(), BatteryConfig::parallel(2)] {
        let summary = run_battery(&battery, config);
        let report: Vec<String> = summary
            .results
            .iter()
            .map(|r| format!("{}={} ({})", r.scenario, r.status, r.detail))
            .collect();
        assert_eq!(summary.counts().pass, 3, "{}", report.join("; "));
        assert_eq!(summary.exit_code(), 0);
    }
}

#[test]
fn postmortem_diagnoses_each_canned_category() {
    for incident in canned_incidents() {
        let diagnosis = diagnose_incident(&incident);
        assert_eq!(
            diagnosis.category, incident.expected_category,
            "incident {}",
            incident.id
        );
        assert!(!diagnosis.signals.is_empty(), "incident {}", incident.id);
    }
}

#[test]
fn postmortem_mismatch_is_a_fail_with_detail() {
    let wrong = vec![IncidentRecord {
        id: "pm-wrong".into(),
        symptom: "delegate never returned".into(),
        error_text: "tool execution timeout after 120s".into(),
        expected_category: "crash".into(),
    }];
    let scenario = PostmortemScenario::new(wrong);
    let outcome = scenario.run();
    assert_eq!(outcome.status, ScenarioStatus::Fail);
    assert!(outcome.detail.contains("pm-wrong"));
    assert!(outcome.detail.contains("timeout"));
}

#[test]
fn postmortem_empty_set_is_error_not_panic() {
    let outcome = PostmortemScenario::new(Vec::new()).run();
    assert_eq!(outcome.status, ScenarioStatus::Error);
}

/// Fake seam: keeps head+tail, drops the middle. Proves the
/// scenario logic independent of the real compressor.
struct MiddleDropFake;

fn rough_tokens(messages: &[MessageRecord]) -> usize {
    messages.iter().fold(0usize, |acc, m| {
        acc + m.content.as_deref().map_or(0, |c| c.len() / 4)
    })
}

impl CompressionSeam for MiddleDropFake {
    fn compress(&self, messages: &[MessageRecord]) -> Result<CompressionOutcome, String> {
        let mut kept: Vec<MessageRecord> = Vec::new();
        kept.extend(messages.iter().take(2).cloned());
        if messages.len() > 4 {
            kept.extend(messages.iter().skip(messages.len() - 2).cloned());
        }
        Ok(CompressionOutcome {
            tokens_before: rough_tokens(messages),
            tokens_after: rough_tokens(&kept),
            messages: kept,
            layer: "FakeMiddleDrop".into(),
            pruned_tool_results: 0,
            elided_messages: messages.len().saturating_sub(4),
            truncated_messages: 0,
        })
    }
}

struct ErrFake;
impl CompressionSeam for ErrFake {
    fn compress(&self, _messages: &[MessageRecord]) -> Result<CompressionOutcome, String> {
        Err("fake compressor exploded".into())
    }
}

struct HeadDropFake;
impl CompressionSeam for HeadDropFake {
    fn compress(&self, messages: &[MessageRecord]) -> Result<CompressionOutcome, String> {
        // Drops everything except the tail: head checks must fail.
        let kept: Vec<MessageRecord> = messages.iter().skip(2).cloned().collect();
        Ok(CompressionOutcome {
            tokens_before: rough_tokens(messages),
            tokens_after: rough_tokens(&kept),
            messages: kept,
            layer: "FakeHeadDrop".into(),
            pruned_tool_results: 0,
            elided_messages: 2,
            truncated_messages: 0,
        })
    }
}

#[test]
fn compaction_scenario_passes_through_fake_seam() {
    let scenario =
        CompactionScenario::new(Arc::new(MiddleDropFake), hermes_evals::canned_transcript());
    let outcome = scenario.run();
    assert_eq!(outcome.status, ScenarioStatus::Pass, "{}", outcome.detail);
    assert!(outcome.detail.contains("tokens"));
}

#[test]
fn compaction_seam_error_is_error_outcome() {
    let scenario = CompactionScenario::new(Arc::new(ErrFake), hermes_evals::canned_transcript());
    let outcome = scenario.run();
    assert_eq!(outcome.status, ScenarioStatus::Error);
    assert!(outcome.detail.contains("fake compressor exploded"));
}

#[test]
fn compaction_head_drop_is_fail_outcome() {
    let scenario =
        CompactionScenario::new(Arc::new(HeadDropFake), hermes_evals::canned_transcript());
    let outcome = scenario.run();
    assert_eq!(outcome.status, ScenarioStatus::Fail, "{}", outcome.detail);
    assert!(outcome.detail.contains("head-not-preserved"));
}

#[test]
fn wire_canary_checks_all_pass() {
    assert!(wire_canary_failures().is_empty());
    let scenario = WireCanaryScenario;
    assert_eq!(scenario.run().status, ScenarioStatus::Pass);
}

#[test]
fn normalize_canned_payload_extracts_fields() {
    let response = normalize_canned_payload(hermes_evals::CANNED_PROVIDER_PAYLOAD).unwrap();
    assert_eq!(response.text, "canary ok");
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "shell");
    assert_eq!(
        response.tool_calls[0].arguments,
        serde_json::json!({"command": "echo canary"})
    );
    assert!(normalize_canned_payload("not json").is_err());
    assert!(normalize_canned_payload("{}").is_err());
}

#[test]
fn parsed_worker_output_drives_exit_codes() {
    let clean = parse_worker_output(
        "worker boot log\n\
         RESULT_JSON:{\"scenario\":\"a\",\"status\":\"pass\",\"duration_ms\":1,\"detail\":\"ok\"}\n\
         RESULT_JSON:{\"scenario\":\"b\",\"status\":\"skip\",\"duration_ms\":0,\"detail\":\"gated\"}\n",
    );
    let mut summary = hermes_evals::BatterySummary::from_parse_outcome(clean);
    assert_eq!(summary.exit_code(), 0);
    assert_eq!(summary.log_lines_skipped, 1);

    summary.merge_parse_outcome(parse_worker_output(
        "RESULT_JSON:{\"scenario\":\"c\",\"status\":\"fail\",\"duration_ms\":1,\"detail\":\"bad\"}\n",
    ));
    assert_eq!(summary.exit_code(), 1);

    summary.merge_parse_outcome(parse_worker_output("RESULT_JSON:{broken}\n"));
    assert_eq!(summary.exit_code(), 2);
    assert_eq!(summary.protocol_errors.len(), 1);
}

#[test]
fn skip_only_battery_exits_zero() {
    let scenario: Arc<dyn Scenario> = Arc::new(FnScenario::new("gated", || {
        ScenarioOutcome::skip("needs live provider")
    }));
    let summary = run_battery(&[scenario], BatteryConfig::sequential());
    assert_eq!(summary.counts().skip, 1);
    assert_eq!(summary.exit_code(), 0);
}
