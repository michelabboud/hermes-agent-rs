//! Classifier tests: root manifests select everything, docs-only
//! selects nothing, crate files select the crate plus transitive
//! dependents and their shards, unknown paths fail open.

use hermes_ci::{Classification, ClassifierConfig, CrateInfo, classify};

fn files(paths: &[&str]) -> Vec<String> {
    paths.iter().map(|p| (*p).to_owned()).collect()
}

fn small_config() -> ClassifierConfig {
    ClassifierConfig {
        crates: vec![
            CrateInfo {
                name: "aaa".to_owned(),
                shard: "foundation".to_owned(),
            },
            CrateInfo {
                name: "bbb".to_owned(),
                shard: "core".to_owned(),
            },
            CrateInfo {
                name: "ccc".to_owned(),
                shard: "core".to_owned(),
            },
        ],
        dependents: vec![
            ("bbb".to_owned(), "aaa".to_owned()),
            ("ccc".to_owned(), "bbb".to_owned()),
        ],
        root_manifests: vec!["Cargo.toml".to_owned()],
        everything_prefixes: vec![".github/".to_owned()],
        docs_prefixes: vec!["docs/".to_owned()],
    }
}

#[test]
fn root_manifest_change_selects_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["Cargo.toml"]));
    assert!(out.run_everything);
    assert!(out.affected_crates.is_empty());
    assert!(out.affected_shards.contains(&"foundation".to_owned()));
    assert!(out.affected_shards.contains(&"ci".to_owned()));
    assert!(out.run_guards);
}

#[test]
fn root_lockfile_change_selects_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["Cargo.lock"]));
    assert!(out.run_everything);
}

#[test]
fn docs_only_diff_selects_nothing() {
    let config = ClassifierConfig::default_config();
    let out = classify(
        &config,
        &files(&["docs/11-wave4-integration.md", "README.md"]),
    );
    assert!(!out.run_everything);
    assert!(out.affected_crates.is_empty());
    assert!(out.affected_shards.is_empty());
    assert!(!out.run_guards);
}

#[test]
fn markdown_inside_a_crate_selects_nothing() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["crates/hermes-store/README.md"]));
    assert!(!out.run_everything);
    assert!(out.affected_crates.is_empty());
}

#[test]
fn empty_diff_fails_open_to_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&[]));
    assert!(out.run_everything);
    assert!(out.run_guards);
}

#[test]
fn github_change_selects_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&[".github/workflows/ci.yaml"]));
    assert!(out.run_everything);
}

#[test]
fn unknown_path_fails_open_to_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["assets/logo.svg"]));
    assert!(out.run_everything);
}

#[test]
fn unknown_crate_dir_fails_open_to_everything() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["crates/hermes-nope/src/lib.rs"]));
    assert!(out.run_everything);
}

#[test]
fn dependent_closure_is_transitive() {
    let config = small_config();
    let out = classify(&config, &files(&["crates/aaa/src/lib.rs"]));
    assert_eq!(
        out.affected_crates,
        vec!["aaa".to_owned(), "bbb".to_owned(), "ccc".to_owned()]
    );
    assert_eq!(
        out.affected_shards,
        vec!["core".to_owned(), "foundation".to_owned()]
    );
    assert_eq!(out.changed_crates, vec!["aaa".to_owned()]);
    assert!(out.run_guards);
}

#[test]
fn leaf_crate_selects_only_itself() {
    let config = small_config();
    let out = classify(&config, &files(&["crates/ccc/tests/x.rs"]));
    assert_eq!(out.affected_crates, vec!["ccc".to_owned()]);
    assert_eq!(out.affected_shards, vec!["core".to_owned()]);
}

#[test]
fn store_change_pulls_in_its_dependents_in_default_config() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["crates/hermes-store/src/lib.rs"]));
    assert!(!out.run_everything);
    for expected in [
        "hermes-store",
        "hermes-cli",
        "hermes-gateway",
        "hermes-matrix",
    ] {
        assert!(
            out.affected_crates.contains(&expected.to_owned()),
            "affected crates missing {expected}: {:?}",
            out.affected_crates
        );
    }
    assert!(out.affected_shards.contains(&"core".to_owned()));
    assert!(out.affected_shards.contains(&"gateway".to_owned()));
}

#[test]
fn ci_crate_change_selects_ci_shard() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["crates/hermes-ci/src/lib.rs"]));
    assert_eq!(out.affected_crates, vec!["hermes-ci".to_owned()]);
    assert_eq!(out.affected_shards, vec!["ci".to_owned()]);
}

#[test]
fn root_tool_configs_select_ci_shard() {
    let config = ClassifierConfig::default_config();
    for path in ["deny.toml", "audit.toml", ".config/nextest.toml"] {
        let out = classify(&config, &files(&[path]));
        assert_eq!(
            out.affected_crates,
            vec!["hermes-ci".to_owned()],
            "path {path}"
        );
    }
}

#[test]
fn paths_are_normalized() {
    let config = ClassifierConfig::default_config();
    let out = classify(&config, &files(&["./crates\\hermes-ci\\src\\lib.rs"]));
    assert_eq!(out.changed_crates, vec!["hermes-ci".to_owned()]);
}

#[test]
fn classification_serializes_to_json() {
    let config = small_config();
    let out: Classification = classify(&config, &files(&["crates/aaa/src/lib.rs"]));
    let text = serde_json::to_string(&out).expect("serialize");
    let back: Classification = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, out);
}
