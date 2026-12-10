//! Wave 2-F acceptance tests: emitter append, metrics
//! insert+aggregate with a fake pricing oracle, redaction hook in
//! the formatting helper, and status snapshot on a TempDir.
//! All DBs/files live in TempDirs owned by this crate's tests.

use hermes_observe::{
    ClosureRedactor, Decimal, Emitter, IdentityRedactor, JsonlEmitter, MetricsStore,
    ObservationEvent, StatusInputs, TracingConfig, collect_status, decimal_to_microusd,
    doctor_checks, format_log_record, init_tracing, microusd_to_decimal,
};
use serde_json::json;

struct FakeOracle;

impl hermes_observe::PricingOracle for FakeOracle {
    fn cost_microusd(
        &self,
        model: &str,
        in_tok: u64,
        out_tok: u64,
        cache_read: u64,
        cache_write: u64,
    ) -> Option<i64> {
        // Rates (USD per million): input 3, output 15,
        // cache_read 0.30, cache_write 3.75. One token at $R/M
        // costs R micro-USD, so cost = in*3 + out*15 + cr*0.3 + cw*3.75.
        if model == "unpriced-model" {
            return None;
        }
        // Per-token dollar rates: $3/M = 3e-6, $15/M = 15e-6,
        // $0.30/M = 3e-7, $3.75/M = 375e-8.
        let dollars = Decimal::from(in_tok) * Decimal::new(3, 6)
            + Decimal::from(out_tok) * Decimal::new(15, 6)
            + Decimal::from(cache_read) * Decimal::new(3, 7)
            + Decimal::from(cache_write) * Decimal::new(375, 8);
        Some(decimal_to_microusd(dollars))
    }
}

fn usage(
    session: &str,
    model: &str,
    provider: &str,
    inp: u64,
    out: u64,
    cr: u64,
    cw: u64,
) -> hermes_observe::UsageInput {
    hermes_observe::UsageInput {
        session_id: session.to_owned(),
        model: model.to_owned(),
        provider: provider.to_owned(),
        input_tokens: inp,
        output_tokens: out,
        cache_read_tokens: cr,
        cache_write_tokens: cw,
        ts: 1_700_000_000,
    }
}

#[test]
fn emitter_appends_jsonl_lines() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let emitter = JsonlEmitter::new(&path).unwrap();
    emitter
        .emit(&ObservationEvent::gateway_health(
            "snapshot",
            json!({"gateway_state": "running", "active_agents": 2}),
        ))
        .unwrap();
    emitter
        .emit(&ObservationEvent::cron_execution(
            "completed",
            "job:abc123",
            json!({"duration_ms": 42}),
        ))
        .unwrap();

    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first["event"], "gateway_health");
    assert_eq!(first["name"], "snapshot");
    assert_eq!(first["gateway_state"], "running");
    assert!(first["ts_ns"].as_i64().unwrap() > 0);
    let second: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(second["event"], "cron_execution");
    assert_eq!(second["status"], "completed");
    assert_eq!(second["job_key"], "job:abc123");
    assert_eq!(second["duration_ms"], 42);
}

#[test]
fn noop_emitter_drops_events() {
    let emitter = hermes_observe::NoopEmitter;
    emitter
        .emit(&ObservationEvent::new("gateway_health", json!({})))
        .unwrap();
}

#[test]
fn metrics_insert_and_aggregate_with_fake_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("metrics.db");
    let store = MetricsStore::open(&db).unwrap();
    let oracle = FakeOracle;

    // 1000 in ($0.003) + 500 out ($0.0075) + 10000 cache_read ($0.003)
    // + 2000 cache_write ($0.0075) = $0.021 = 21000 microUSD.
    let out1 = store
        .record_usage(
            &oracle,
            &usage("s1", "model-a", "prov-x", 1000, 500, 10_000, 2_000),
        )
        .unwrap();
    assert_eq!(out1.cost_microusd, Some(21_000));
    assert!(out1.row_id > 0);

    let out2 = store
        .record_usage(&oracle, &usage("s2", "model-a", "prov-x", 1000, 0, 0, 0))
        .unwrap();
    assert_eq!(out2.cost_microusd, Some(3_000));

    let out3 = store
        .record_usage(&oracle, &usage("s1", "model-b", "prov-y", 0, 100, 0, 0))
        .unwrap();
    assert_eq!(out3.cost_microusd, Some(1_500));

    assert_eq!(store.event_count().unwrap(), 3);

    let by_model = store.totals_by_model().unwrap();
    assert_eq!(by_model.len(), 2);
    let a = by_model.iter().find(|t| t.model == "model-a").unwrap();
    assert_eq!(a.provider, "prov-x");
    assert_eq!(a.input_tokens, 2_000);
    assert_eq!(a.output_tokens, 500);
    assert_eq!(a.cache_read_tokens, 10_000);
    assert_eq!(a.cache_write_tokens, 2_000);
    assert_eq!(a.cost_microusd, 24_000);
    assert_eq!(a.event_count, 2);
    assert_eq!(a.prompt_tokens(), 14_000);
    assert_eq!(a.total_tokens(), 14_500);
    assert_eq!(a.cost_decimal(), microusd_to_decimal(24_000));

    let s1 = store.totals_by_session("s1").unwrap();
    assert_eq!(s1.event_count, 2);
    assert_eq!(s1.cost_microusd, 22_500);
    assert_eq!(s1.total_tokens(), 13_600);

    let empty = store.totals_by_session("nope").unwrap();
    assert_eq!(empty.event_count, 0);
    assert_eq!(empty.cost_microusd, 0);
}

#[test]
fn metrics_unpriced_model_stores_zero_and_reports_none() {
    let dir = tempfile::tempdir().unwrap();
    let store = MetricsStore::open(dir.path().join("metrics.db")).unwrap();
    let out = store
        .record_usage(
            &FakeOracle,
            &usage("s1", "unpriced-model", "prov-x", 10, 10, 0, 0),
        )
        .unwrap();
    assert_eq!(out.cost_microusd, None);
    let totals = store.totals_by_model().unwrap();
    assert_eq!(totals[0].cost_microusd, 0);
    assert_eq!(totals[0].input_tokens, 10);
}

#[test]
fn decimal_microusd_round_trip() {
    assert_eq!(microusd_to_decimal(1_500_000).to_string(), "1.500000");
    assert_eq!(decimal_to_microusd(Decimal::new(1500000, 6)), 1_500_000);
    assert_eq!(decimal_to_microusd(Decimal::new(1, 0)), 1_000_000);
    // Half micro rounds to even: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2.
    assert_eq!(decimal_to_microusd(Decimal::new(5, 7)), 0);
    assert_eq!(decimal_to_microusd(Decimal::new(15, 7)), 2);
    assert_eq!(decimal_to_microusd(Decimal::new(25, 7)), 2);
}

#[test]
fn redaction_hook_applied_in_formatting_helper() {
    let redactor = ClosureRedactor::new(|s: &str| s.replace("SECRET123", "[REDACTED]"));
    let line = format_log_record("INFO", "hermes_agent", "token is SECRET123 ok", &redactor);
    assert_eq!(line, "INFO hermes_agent: token is [REDACTED] ok");

    let identity = IdentityRedactor;
    let raw = format_log_record("INFO", "hermes_agent", "token is SECRET123 ok", &identity);
    assert_eq!(raw, "INFO hermes_agent: token is SECRET123 ok");
}

#[test]
fn status_snapshot_on_tempdir() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("profile-home");
    let logs = home.join("logs");
    std::fs::create_dir_all(&logs).unwrap();
    // state.db: plain bytes; status measures metadata only and must
    // never open the store-owned file.
    let state_db = home.join("state.db");
    std::fs::write(&state_db, b"not-a-real-sqlite-header").unwrap();
    let metrics_db = home.join("metrics.db");
    {
        let store = MetricsStore::open(&metrics_db).unwrap();
        store
            .record_usage(
                &FakeOracle,
                &usage("s1", "model-a", "prov-x", 1000, 500, 0, 0),
            )
            .unwrap();
    }

    let inputs = StatusInputs {
        profile: "default".to_owned(),
        profile_home: home.clone(),
        logs_dir: logs.clone(),
        state_db_path: state_db.clone(),
        metrics_db_path: metrics_db.clone(),
    };
    let snap = collect_status(&inputs).unwrap();
    assert_eq!(snap.profile, "default");
    assert!(snap.profile_home_exists);
    assert!(snap.logs_dir_exists);
    assert_eq!(snap.state_db_size_bytes, Some(24));
    assert!(snap.metrics_db_size_bytes.unwrap() > 0);
    assert_eq!(snap.usage_event_count, Some(1));
    assert_eq!(snap.model_totals.len(), 1);
    assert_eq!(snap.total_cost_microusd, 10_500);

    let checks = doctor_checks(&snap);
    assert!(checks.iter().all(|c| c.ok), "checks: {checks:?}");
}

#[test]
fn status_snapshot_without_metrics_db_creates_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().to_path_buf();
    let metrics_db = home.join("metrics.db");
    let inputs = StatusInputs {
        profile: "default".to_owned(),
        profile_home: home.clone(),
        logs_dir: home.join("logs"),
        state_db_path: home.join("state.db"),
        metrics_db_path: metrics_db.clone(),
    };
    let snap = collect_status(&inputs).unwrap();
    assert_eq!(snap.usage_event_count, Some(0));
    assert!(snap.model_totals.is_empty());
    assert_eq!(snap.metrics_db_size_bytes, None);
    assert_eq!(snap.state_db_size_bytes, None);
    assert!(!metrics_db.exists(), "status must not create metrics.db");
}

#[test]
fn invalid_profile_and_filter_rejected() {
    let dir = tempfile::tempdir().unwrap();
    assert!(hermes_observe::resolve_profile_log_dir(dir.path(), "../evil").is_err());
    assert!(hermes_observe::resolve_profile_log_dir(dir.path(), "Bad Name").is_err());
    assert_eq!(
        hermes_observe::resolve_profile_log_dir(dir.path(), "coder").unwrap(),
        dir.path().join("coder")
    );
    assert!(hermes_observe::build_env_filter("info,,hermes=debug").is_ok());
    assert!(hermes_observe::build_env_filter("===not a filter===").is_err());
}

#[test]
fn init_tracing_is_idempotent_and_writes_profile_file() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = TracingConfig::new(dir.path().join("logs"), "default").with_env_filter("info");
    let first = init_tracing(&cfg).unwrap();
    assert!(first, "first init installs");
    let second = init_tracing(&cfg).unwrap();
    assert!(!second, "second init is a no-op");

    tracing::info!(target: "hermes_observe_test", "hello from init test");
    let log_path = dir.path().join("logs").join("default").join("agent.log");
    let text = std::fs::read_to_string(&log_path).unwrap();
    assert!(text.contains("hello from init test"), "log was: {text}");
}
