//! Integration tests over TempDir fixtures (own dirs only; never ~/.hermes).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_skills::{
    Manifest, RootTier, ScanFinding, SecretScanner, SkillRoot, SkillsError, SkillsManager,
    UsageLedger, dir_hash, file_md5_hex, parse_frontmatter, parse_skill_file, verify_dir_hash,
    verify_file_md5,
};

/// Fake scanner for tests: flags the literal token below (stands in for the
/// real hermes-security implementation of the frozen F2a trait).
struct FakeScanner;

const TOKEN: &str = "SECRET_TOKEN";

impl SecretScanner for FakeScanner {
    fn scan_text(&self, text: &str) -> Vec<ScanFinding> {
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(pos) = text[from..].find(TOKEN) {
            let start = from + pos;
            out.push(ScanFinding {
                kind: "fake-secret".to_string(),
                start,
                end: start + TOKEN.len(),
            });
            from = start + TOKEN.len();
        }
        out
    }

    fn redact_text(&self, text: &str) -> String {
        text.replace(TOKEN, "[REDACTED]")
    }
}

fn write_skill(dir: &Path, rel: &str, frontmatter: &str, body: &str) -> PathBuf {
    let skill_dir = dir.join(rel);
    std::fs::create_dir_all(&skill_dir).unwrap();
    let md = skill_dir.join("SKILL.md");
    std::fs::write(&md, format!("---\n{frontmatter}---\n{body}")).unwrap();
    md
}

/// Fixture: profile root (alpha in a category, beta at top level with a
/// secret in its body, gamma without frontmatter) + bundled root (delta),
/// plus a bundle ordering beta before alpha.
struct Fixture {
    _tmp: tempfile::TempDir,
    profile: PathBuf,
    bundled: PathBuf,
    bundles_dir: PathBuf,
    ledger_path: PathBuf,
    beta_md: PathBuf,
}

fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let profile = tmp.path().join("profile-skills");
    let bundled = tmp.path().join("bundled-skills");
    let bundles_dir = tmp.path().join("skill-bundles");

    write_skill(
        &profile,
        "cat-a/alpha",
        "name: alpha\ndescription: Alpha skill.\n",
        "# Alpha\n\nDo alpha things.\n",
    );
    let beta_md = write_skill(
        &profile,
        "beta",
        "name: beta\ndescription: Beta skill.\n",
        "# Beta\n\nUse SECRET_TOKEN here.\n",
    );
    // No frontmatter at all: name from dir, description from first body line.
    let gamma_dir = profile.join("gamma");
    std::fs::create_dir_all(&gamma_dir).unwrap();
    std::fs::write(
        gamma_dir.join("SKILL.md"),
        "# Gamma\n\nGamma does gamma things.\n",
    )
    .unwrap();
    // Support-dir content must not be discovered as a skill.
    write_skill(
        &profile,
        "beta/references/inner",
        "name: inner\n",
        "# Inner\n",
    );
    // Excluded dir must not be discovered.
    write_skill(&profile, ".archive/old", "name: old\n", "# Old\n");

    write_skill(
        &bundled,
        "delta",
        "name: delta\ndescription: Bundled delta.\n",
        "# Delta\n\nBundled body.\n",
    );

    std::fs::create_dir_all(&bundles_dir).unwrap();
    std::fs::write(
        bundles_dir.join("combo.yaml"),
        "name: combo\ndescription: Alpha and beta.\nskills: [beta, alpha]\n",
    )
    .unwrap();

    Fixture {
        ledger_path: profile.join(".usage.json"),
        _tmp: tmp,
        profile,
        bundled,
        bundles_dir,
        beta_md,
    }
}

fn roots(f: &Fixture) -> Vec<SkillRoot> {
    vec![
        SkillRoot::new(&f.profile, RootTier::Profile),
        SkillRoot::new(&f.bundled, RootTier::Bundled),
    ]
}

#[test]
fn discovery_sorted_index_and_exclusions() {
    let f = fixture();
    let (mgr, report) =
        SkillsManager::discover(&roots(&f), &f.bundles_dir, None, Some(&f.ledger_path)).unwrap();
    let names: Vec<&str> = mgr.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["alpha", "beta", "delta", "gamma"]);
    assert!(report.skipped.is_empty(), "skipped: {:?}", report.skipped);

    let by_name = |n: &str| mgr.entries().iter().find(|e| e.name == n).unwrap();
    assert_eq!(by_name("alpha").description, "Alpha skill.");
    assert_eq!(by_name("alpha").category, "cat-a");
    assert_eq!(by_name("alpha").tier, RootTier::Profile);
    assert_eq!(by_name("delta").tier, RootTier::Bundled);
    // Gamma: dir-name fallback + first-body-line description.
    assert_eq!(by_name("gamma").description, "Gamma does gamma things.");
    assert_eq!(by_name("gamma").category, "");
}

#[test]
fn frontmatter_parse_and_malformed_errors() {
    let (fm, body) = parse_frontmatter("---\nname: x\ndescription: \"hi\"\n---\n# Body\n").unwrap();
    assert_eq!(fm["name"], "x");
    assert_eq!(fm["description"], "hi");
    assert_eq!(body, "# Body\n");

    // BOM-tolerant, Python parity.
    let (fm2, _) = parse_frontmatter("\u{feff}---\nname: yy\n---\nB\n").unwrap();
    assert_eq!(fm2["name"], "yy");

    // No fence: empty mapping, whole content as body.
    let (fm3, body3) = parse_frontmatter("# just markdown\n").unwrap();
    assert!(fm3.as_object().unwrap().is_empty());
    assert_eq!(body3, "# just markdown\n");

    // Malformed YAML (unclosed flow seq): error, never panic.
    let err = parse_frontmatter("---\nname: [unclosed\n---\nbody\n").unwrap_err();
    assert!(
        matches!(err, SkillsError::MalformedFrontmatter { .. }),
        "{err:?}"
    );

    // Non-mapping fence block: error.
    let err = parse_frontmatter("---\n- just\n- a\n- list\n---\nbody\n").unwrap_err();
    assert!(
        matches!(err, SkillsError::MalformedFrontmatter { .. }),
        "{err:?}"
    );

    // parse_skill_file surfaces the same error with the path attached.
    let f = fixture();
    let bad = f.profile.join("beta").join("SKILL.md");
    std::fs::write(&bad, "---\nname: [unclosed\n---\nbody\n").unwrap();
    match parse_skill_file(&f.beta_md).unwrap_err() {
        SkillsError::MalformedFrontmatter { path, .. } => assert_eq!(path, f.beta_md),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn slash_resolution_and_bundle_order() {
    let f = fixture();
    let (mgr, _) =
        SkillsManager::discover(&roots(&f), &f.bundles_dir, None, Some(&f.ledger_path)).unwrap();

    // Bundle wins over skills; body order follows the bundle declaration.
    let target = mgr.resolve_slash("/combo").expect("combo resolves");
    assert!(matches!(target, hermes_skills::SlashTarget::Bundle(_)));

    let load = mgr.load_bundle("combo").unwrap();
    assert_eq!(load.loaded, ["beta", "alpha"]);
    assert!(load.missing.is_empty());
    let beta_pos = load.text.find("Use SECRET_TOKEN").unwrap();
    let alpha_pos = load.text.find("Do alpha things.").unwrap();
    assert!(
        beta_pos < alpha_pos,
        "bundle members must keep declared order"
    );

    // Skill resolution by slug with `-`/`_` equivalence and leading slash.
    let target = mgr.resolve_slash("/alpha").expect("alpha resolves");
    assert!(matches!(target, hermes_skills::SlashTarget::Skill(e) if e.name == "alpha"));
    assert!(mgr.resolve_slash("no-such-skill").is_none());
}

#[test]
fn scanner_guard_blocks_secret_skill() {
    let f = fixture();
    let scanner: Arc<dyn SecretScanner> = Arc::new(FakeScanner);
    let (mgr, _) = SkillsManager::discover(
        &roots(&f),
        &f.bundles_dir,
        Some(scanner.clone()),
        Some(&f.ledger_path),
    )
    .unwrap();

    // Clean skill loads; secret-laden skill is blocked (fail closed).
    assert!(
        mgr.load_skill_body("alpha")
            .unwrap()
            .contains("Do alpha things.")
    );
    match mgr.load_skill_body("beta").unwrap_err() {
        SkillsError::BlockedByScanner { name, count, kinds } => {
            assert_eq!(name, "beta");
            assert_eq!(count, 1);
            assert_eq!(kinds, ["fake-secret"]);
        }
        other => panic!("unexpected error: {other:?}"),
    }

    // Findings are exposed for reporting, and bundle load skips the blocked
    // member (reported missing) instead of failing wholesale.
    let beta = mgr.entries().iter().find(|e| e.name == "beta").unwrap();
    let findings = mgr.scan_skill_body(beta).unwrap();
    assert_eq!(findings.len(), 1);
    let load = mgr.load_bundle("combo").unwrap();
    assert_eq!(load.loaded, ["alpha"]);
    assert_eq!(load.missing, ["beta"]);

    // Without a scanner the same skill loads verbatim (guard is opt-in
    // injection, matching the trait-object design).
    let (plain, _) =
        SkillsManager::discover(&roots(&f), &f.bundles_dir, None, Some(&f.ledger_path)).unwrap();
    assert!(plain.load_skill_body("beta").unwrap().contains(TOKEN));

    // Fake scanner redact sanity (trait contract shape).
    assert_eq!(scanner.redact_text("a SECRET_TOKEN b"), "a [REDACTED] b");
}

#[test]
fn ledger_roundtrip_persists_counts() {
    let f = fixture();
    let mut ledger = UsageLedger::load(&f.ledger_path).unwrap();
    assert!(ledger.get("alpha").is_none());
    ledger.bump_view("alpha").unwrap();
    ledger.bump_use("alpha").unwrap();
    let reused = ledger.bump_use("alpha").unwrap();
    assert!(reused, "second use is a reuse");
    ledger.bump_patch("alpha").unwrap();
    ledger.record_created("beta", Some("agent")).unwrap();

    // Reload from disk: counts survive (atomic tempfile writes).
    let reloaded = UsageLedger::load(&f.ledger_path).unwrap();
    let rec = reloaded.get("alpha").expect("alpha persisted");
    assert_eq!(rec.view_count, 1);
    assert_eq!(rec.use_count, 2);
    assert_eq!(rec.patch_count, 1);
    assert_eq!(rec.activity_count(), 4);
    assert!(rec.last_used_at.is_some());
    assert_eq!(
        reloaded.get("beta").unwrap().created_by.as_deref(),
        Some("agent")
    );

    // Corrupt ledger errors instead of silently discarding (documented
    // deviation from Python's silent-empty load).
    std::fs::write(&f.ledger_path, "{not json").unwrap();
    assert!(matches!(
        UsageLedger::load(&f.ledger_path),
        Err(SkillsError::CorruptLedger { .. })
    ));
}

#[test]
fn manifest_dual_read_and_md5_verify() {
    let f = fixture();

    // Dual-read: legacy v1 bare name + v2 name:hash.
    let manifest_path = f.profile.join(".bundled_manifest");
    std::fs::write(&manifest_path, "\u{feff}alpha\nbeta:deadbeef\n\n").unwrap();
    let manifest = Manifest::read(&manifest_path).unwrap();
    assert_eq!(manifest.get("alpha"), Some(""));
    assert_eq!(manifest.get("beta"), Some("deadbeef"));

    // Write always emits sorted v2 and round-trips.
    let mut out = Manifest::new();
    out.insert("beta", "bbb");
    out.insert("alpha", "aaa");
    out.write(&manifest_path).unwrap();
    assert_eq!(
        std::fs::read_to_string(&manifest_path).unwrap(),
        "alpha:aaa\nbeta:bbb\n"
    );

    // Single-file md5: verify passes, tampering is detected.
    let md = f.profile.join("cat-a/alpha/SKILL.md");
    let hex = file_md5_hex(&md).unwrap();
    assert_eq!(hex.len(), 32);
    assert!(verify_file_md5(&md, &hex));
    assert!(!verify_file_md5(&md, "deadbeefdeadbeefdeadbeefdeadbeef"));

    // Directory hash (Python dir_hash parity): matches, then a content
    // edit is detected as a mismatch.
    let skill_dir = md.parent().unwrap();
    let dir_hex = dir_hash(skill_dir).unwrap();
    assert!(verify_dir_hash(skill_dir, &dir_hex));
    let mut text = std::fs::read_to_string(&md).unwrap();
    text.push_str("tampered\n");
    std::fs::write(&md, text).unwrap();
    assert!(
        !verify_dir_hash(skill_dir, &dir_hex),
        "edit must break the manifest hash"
    );
    assert!(!verify_file_md5(&md, &hex));
}
