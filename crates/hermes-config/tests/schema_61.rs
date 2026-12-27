use hermes_config::{
    ConfigError, MigrationOptions, MigrationReport, check_migration_supported,
    default_migration_steps, merge_with_defaults_under, migrate_config_file, run_migrations,
};
use serde_json::{Value, json};

fn migrate(document: &Value) -> MigrationReport {
    let options = MigrationOptions::default();
    run_migrations(document, &default_migration_steps(&options), &options).unwrap()
}

#[test]
fn schema61_upgrade_keeps_chained_voice_while_fresh_installs_pick_auto() {
    let old = json!({"_config_version": 57, "keep": {"value": 7}});
    let upgraded = migrate(&old);
    assert_eq!(upgraded.document["voice"]["voice_chat_mode"], "chained");
    assert_eq!(upgraded.document["keep"], old["keep"]);
    assert!(
        old.get("voice").is_none(),
        "the pure runner must preserve its input"
    );
    assert_eq!(upgraded.document["_config_version"], 61);
    assert_eq!(
        upgraded
            .applied_steps
            .into_iter()
            .filter(|step| *step >= 58)
            .collect::<Vec<_>>(),
        vec![58, 59, 60, 61]
    );
    let fresh = merge_with_defaults_under(&json!({}));
    assert_eq!(fresh["voice"]["voice_chat_mode"], "auto");
    assert_eq!(fresh["voice"]["gpt_live"]["model"], "");
    assert_eq!(fresh["voice"]["gpt_live"]["auth"], "auto");
    assert_eq!(fresh["voice"]["gpt_live"]["voice"], "cedar");
    assert_eq!(fresh["lsp"]["enabled"], false);
    assert_eq!(fresh["lsp"]["install_strategy"], "manual");
    assert_eq!(fresh["fallback"]["on_usage_window"], false);
    assert_eq!(
        merge_with_defaults_under(&upgraded.document)["voice"]["voice_chat_mode"],
        "chained"
    );
}

#[test]
fn schema61_voice_upgrade_respects_modes_and_python_falsey_values() {
    for unset in [
        Value::Null,
        json!(""),
        json!(" \t\n "),
        json!(false),
        json!(0),
        json!(0.0),
        json!([]),
        json!({}),
    ] {
        let old = json!({"_config_version": 57, "voice": {"voice_chat_mode": unset, "keep": 1}});
        let migrated = migrate(&old).document;
        assert_eq!(migrated["voice"]["voice_chat_mode"], "chained", "{unset}");
        assert_eq!(migrated["voice"]["keep"], 1);
    }
    for explicit in [
        json!("auto"),
        json!("chained"),
        json!("gpt-live"),
        json!("groK-live"),
        json!(" custom "),
        json!(true),
        json!(3),
        json!(["custom"]),
        json!({"custom": true}),
    ] {
        let old = json!({"_config_version": 57, "voice": {"voice_chat_mode": explicit}});
        assert_eq!(migrate(&old).document["voice"]["voice_chat_mode"], explicit);
    }
    for voice in [Value::Null, json!("invalid"), json!([])] {
        assert_eq!(
            migrate(&json!({"_config_version": 57, "voice": voice})).document["voice"]["voice_chat_mode"],
            "chained"
        );
    }
}

#[test]
fn schema61_live_model_steps_remove_only_exact_due_defaults() {
    for (stamp, old, removed) in [
        (57, "gpt-live-1", true),
        (58, "gpt-live-1", true),
        (59, "gpt-live-1", false),
        (60, "gpt-live-1", false),
        (60, "gpt-live-1.1", true),
        (61, "gpt-live-1.1", false),
        (57, "gpt-live-1.2", false),
        (57, "gpt-live-1.1-codex", false),
        (57, " gpt-live-1", false),
        (57, "GPT-LIVE-1", false),
        (60, "gpt-live-1.1 ", false),
        (60, "", false),
    ] {
        let old_doc = json!({"_config_version": stamp, "voice": {"voice_chat_mode": "auto", "gpt_live": {"model": old, "auth": "api_key", "voice": "marin", "instructions": "Keep my persona."}}});
        let migrated = migrate(&old_doc).document;
        assert_eq!(
            migrated["voice"]["gpt_live"].get("model").is_none(),
            removed,
            "v{stamp}: {old}"
        );
        assert_eq!(migrated["voice"]["gpt_live"]["auth"], "api_key");
        assert_eq!(migrated["voice"]["gpt_live"]["voice"], "marin");
        assert_eq!(
            migrated["voice"]["gpt_live"]["instructions"],
            "Keep my persona."
        );
        if !removed {
            assert_eq!(migrated["voice"]["gpt_live"]["model"], old);
        }
    }
    for live in [Value::Null, json!("custom"), json!(false), json!([])] {
        let old = json!({"_config_version": 58, "voice": {"gpt_live": live}});
        assert_eq!(migrate(&old).document["voice"]["gpt_live"], live);
    }
}

#[test]
fn schema61_lsp_rewrites_only_previous_defaults_and_only_before_v60() {
    for stamp in [57, 58, 59] {
        for enabled in [json!(true), json!(1), json!(1.0)] {
            let old = json!({"_config_version": stamp, "lsp": {"enabled": enabled, "install_strategy": "auto", "servers": {"rust": {"command": "my-server"}}, "wait_timeout": 19}});
            let migrated = migrate(&old).document;
            assert_eq!(migrated["lsp"]["enabled"], false);
            assert_eq!(migrated["lsp"]["install_strategy"], "manual");
            assert_eq!(migrated["lsp"]["servers"], old["lsp"]["servers"]);
            assert_eq!(migrated["lsp"]["wait_timeout"], 19);
        }
    }
    for lsp in [
        json!({}),
        json!({"enabled": false, "install_strategy": "off"}),
        json!({"enabled": "true", "install_strategy": "AUTO"}),
        json!({"enabled": 2, "install_strategy": "custom"}),
        json!("custom"),
    ] {
        let old = json!({"_config_version": 59, "lsp": lsp});
        assert_eq!(migrate(&old).document["lsp"], lsp);
    }
    for stamp in [60, 61] {
        let explicit =
            json!({"_config_version": stamp, "lsp": {"enabled": true, "install_strategy": "auto"}});
        assert_eq!(migrate(&explicit).document["lsp"], explicit["lsp"]);
    }
}

#[test]
fn schema61_unstamped_files_keep_voice_safety_and_only_legacy_steps() {
    let old = json!({"voice": {"gpt_live": {"model": "gpt-live-1.1"}}, "lsp": {"enabled": true, "install_strategy": "auto"}});
    let result = migrate(&old);
    assert_eq!(result.document["_config_version"], 61);
    assert_eq!(result.document["voice"]["voice_chat_mode"], "chained");
    assert_eq!(
        result.document["voice"]["gpt_live"]["model"],
        "gpt-live-1.1"
    );
    assert_eq!(result.document["lsp"]["enabled"], false);
    assert_eq!(result.document["lsp"]["install_strategy"], "manual");
    assert!(result.applied_steps.contains(&58));
    assert!(result.applied_steps.contains(&60));
    assert!(!result.applied_steps.contains(&59));
    assert!(!result.applied_steps.contains(&61));
}

#[test]
fn schema61_version_guards_and_current_stamp_do_not_reapply_choices() {
    assert_eq!(
        check_migration_supported(&json!({"_config_version": 61})).unwrap(),
        61
    );
    assert!(matches!(
        check_migration_supported(&json!({"_config_version": 62})),
        Err(ConfigError::UnsupportedVersion { found: 62, .. })
    ));
    let current = json!({"_config_version": 61, "voice": {"voice_chat_mode": "", "gpt_live": {"model": "gpt-live-1.1"}}, "lsp": {"enabled": true, "install_strategy": "auto"}});
    let result = migrate(&current);
    assert_eq!(result.document, current);
    assert!(!result.applied_steps.iter().any(|step| *step >= 58));
}

#[test]
fn schema61_fixture_upgrade_preserves_backup_collisions_and_is_idempotent() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("config.yaml");
    let original = include_bytes!("fixtures/config_v57.yaml");
    std::fs::write(&path, original).unwrap();
    let occupied = home.path().join("config.yaml.bak-v57");
    std::fs::write(&occupied, "earlier backup").unwrap();
    let outcome = migrate_config_file(&path).unwrap();
    assert!(outcome.wrote);
    assert_eq!((outcome.from_version, outcome.to_version), (57, 61));
    let backup = home.path().join("config.yaml.bak-v57.1");
    assert_eq!(outcome.backup_path.as_deref(), Some(backup.as_path()));
    assert_eq!(std::fs::read(&backup).unwrap(), original);
    assert_eq!(std::fs::read_to_string(occupied).unwrap(), "earlier backup");
    let result =
        hermes_yaml::parse_yaml_to_value(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(result["voice"]["voice_chat_mode"], "chained");
    assert!(result["voice"]["gpt_live"].get("model").is_none());
    assert_eq!(
        result["voice"]["gpt_live"]["instructions"],
        "Keep my persona."
    );
    assert_eq!(result["lsp"]["enabled"], false);
    assert_eq!(result["lsp"]["install_strategy"], "manual");
    assert_eq!(result["lsp"]["wait_timeout"], 19);
    let once = std::fs::read(&path).unwrap();
    let again = migrate_config_file(&path).unwrap();
    assert!(!again.wrote);
    assert!(again.backup_path.is_none());
    assert_eq!(std::fs::read(&path).unwrap(), once);
}
