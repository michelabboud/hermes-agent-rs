//! plan-09 F15: migrate legacy `HERMES_NEMO_RELAY_ATIF_*` /
//! `ATOF_*` exporter variables into a per-profile
//! `relay-plugins.toml` selected from `.env`.
//!
//! The Relay cutover stopped honouring the legacy variables; this
//! turns them into the observability-component TOML Relay
//! validates (shape from the `nemo-relay` integration doc: the
//! `nemo_relay` package itself is not vendored here), points
//! `HERMES_NEMO_RELAY_PLUGINS_TOML` at it, and comments the legacy
//! lines out. Validation stays unavailable until the native Relay
//! owner provides the contract, so migration requires explicit
//! `--no-validate` for independently checked output.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hermes_config::managed_scope::ManagedScope;

/// Generated file name beside `.env`.
pub const RELAY_PLUGINS_TOML_NAME: &str = "relay-plugins.toml";
/// Selector variable pointing at the generated file.
pub const RELAY_PLUGINS_CONFIG_ENV: &str = "HERMES_NEMO_RELAY_PLUGINS_TOML";
/// Exact legacy exporter variables (Python
/// `relay_plugin_cutover.LEGACY_RELAY_EXPORT_ENV_VARS`).
pub const LEGACY_RELAY_EXPORT_ENV_VARS: &[&str] = &[
    "HERMES_NEMO_RELAY_ATOF_ENABLED",
    "HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY",
    "HERMES_NEMO_RELAY_ATOF_FILENAME",
    "HERMES_NEMO_RELAY_ATOF_MODE",
    "HERMES_NEMO_RELAY_ATIF_ENABLED",
    "HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY",
    "HERMES_NEMO_RELAY_ATIF_FILENAME_TEMPLATE",
    "HERMES_NEMO_RELAY_ATIF_AGENT_NAME",
    "HERMES_NEMO_RELAY_ATIF_AGENT_VERSION",
    "HERMES_NEMO_RELAY_ATIF_EXPORT_TIMEOUT_S",
    "HERMES_NEMO_RELAY_ATIF_MODEL_NAME",
    "HERMES_NEMO_RELAY_ATIF_SUBAGENT_EXPORT_MODE",
];

const TRUTHY: &[&str] = &["1", "true", "yes", "on"];

/// One profile home's migration outcome (Python
/// `RelayMigrationResult` shape).
/// Optional TOML validator: `None` skips validation
/// (`--no-validate`); `Some` must approve before any write.
type RelayValidator<'a> = Option<&'a dyn Fn(&str) -> Result<(), String>>;

#[derive(Debug)]
pub struct RelayMigrationResult {
    pub home: PathBuf,
    pub toml_path: Option<PathBuf>,
    /// Sorted legacy variables retired by a migration. Recorded
    /// for API parity with the upstream result (asserted in
    /// tests); the report names the TOML, not each variable.
    #[allow(dead_code)]
    pub migrated_vars: Vec<String>,
    pub skipped_reason: Option<String>,
    pub validation_error: Option<String>,
}

impl RelayMigrationResult {
    pub fn migrated(&self) -> bool {
        self.toml_path.is_some() && self.skipped_reason.is_none()
    }

    fn skipped(home: &Path, reason: &str) -> Self {
        Self {
            home: home.to_owned(),
            toml_path: None,
            migrated_vars: Vec::new(),
            skipped_reason: Some(reason.to_owned()),
            validation_error: None,
        }
    }

    fn failed(home: &Path, error: String) -> Self {
        Self {
            home: home.to_owned(),
            toml_path: None,
            migrated_vars: Vec::new(),
            skipped_reason: None,
            validation_error: Some(error),
        }
    }
}

/// Native validation: unavailable until the Relay owner provides
/// the contract. The message names the explicit opt-out.
pub fn relay_unavailable_validator(_toml: &str) -> Result<(), String> {
    Err(
        "Relay validation is not available in this build (native Relay owner pending); \
         re-run with --no-validate only for independently checked TOML"
            .to_owned(),
    )
}

fn truthy(value: Option<&str>) -> bool {
    value
        .map(|v| TRUTHY.contains(&v.trim().to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn s_or(env: &HashMap<String, String>, name: &str, default: &str) -> String {
    let value = env.get(name).map(|v| v.trim()).unwrap_or("");
    if value.is_empty() {
        default.to_owned()
    } else {
        value.to_owned()
    }
}

/// Case policy for env key comparison (Python
/// `_env_var_policy_name`): Windows names are case-insensitive.
fn env_key_matches(assigned: &str, key: &str) -> bool {
    #[cfg(windows)]
    {
        assigned.to_ascii_uppercase() == key.to_ascii_uppercase()
    }
    #[cfg(not(windows))]
    {
        assigned == key
    }
}

/// True when a `.env` line assigns `key`: plain,
/// `export`-prefixed, or spaced. Comments never define.
pub(crate) fn env_line_defines_key(line: &str, key: &str) -> bool {
    let stripped = line.trim();
    let stripped = stripped
        .strip_prefix("export ")
        .map(str::trim_start)
        .unwrap_or(stripped);
    let Some((assigned, _)) = stripped.split_once('=') else {
        return false;
    };
    env_key_matches(assigned.trim(), key)
}

/// Parse `.env` bytes the way the migration reads them: skip
/// blanks, comments, and `=`-less lines; one `export ` prefix;
/// last assignment wins; surrounding quotes stripped.
fn parse_env_map(bytes: &[u8]) -> HashMap<String, String> {
    let mut env = HashMap::new();
    for chunk in bytes.split_inclusive(|b| *b == b'\n') {
        let text = String::from_utf8_lossy(chunk);
        let text: &str = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let stripped = text.trim();
        if stripped.is_empty() || stripped.starts_with('#') || !stripped.contains('=') {
            continue;
        }
        let no_export = stripped.strip_prefix("export ").unwrap_or(stripped);
        if let Some((key, value)) = no_export.split_once('=') {
            let value = value.trim().trim_matches(['\'', '"']);
            env.insert(key.trim().to_owned(), value.to_owned());
        }
    }
    env
}

/// Sorted non-empty legacy variables in the parsed env.
fn configured_legacy_vars(env: &HashMap<String, String>) -> Vec<String> {
    let mut legacy: Vec<String> = LEGACY_RELAY_EXPORT_ENV_VARS
        .iter()
        .filter(|name| env.get(**name).is_some_and(|v| !v.trim().is_empty()))
        .map(|name| name.to_string())
        .collect();
    legacy.sort();
    legacy
}

/// TOML basic-string escaping for interpolated values.
fn toml_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn toml_string(value: &str) -> String {
    format!("\"{}\"", toml_escape(value))
}

/// The `relay-plugins.toml` document for the parsed legacy env.
/// Shape mirrors the validated observability component from the
/// `nemo-relay` integration doc (the package itself is not
/// vendored here): version 1, one observability component,
/// ATIF/ATOF only when truthy, OpenTelemetry always off so
/// migration cannot introduce telemetry export.
fn relay_toml_text(env: &HashMap<String, String>) -> String {
    let mut text = String::from(
        "# NeMo Relay plugin configuration for Hermes (selected via HERMES_NEMO_RELAY_PLUGINS_TOML in .env).\n\
         # Generated by `hermes migrate relay` from the legacy HERMES_NEMO_RELAY_ATIF_*/ATOF_* variables,\n\
         # which Relay no longer reads. Edit this file to change exporters.\n\
         version = 1\n\
         \n\
         [[components]]\n\
         kind = \"observability\"\n\
         enabled = true\n\
         \n\
         [components.config]\n\
         version = 4\n\
         enable_full_payloads = false\n",
    );
    if truthy(
        env.get("HERMES_NEMO_RELAY_ATIF_ENABLED")
            .map(String::as_str),
    ) {
        text.push_str("\n[components.config.atif]\nenabled = true\n");
        text.push_str(&format!(
            "agent_name = {}\n",
            toml_string(&s_or(
                env,
                "HERMES_NEMO_RELAY_ATIF_AGENT_NAME",
                "Hermes Agent"
            ))
        ));
        text.push_str(&format!(
            "model_name = {}\n",
            toml_string(&s_or(env, "HERMES_NEMO_RELAY_ATIF_MODEL_NAME", "unknown"))
        ));
        text.push_str(&format!(
            "filename_template = {}\n",
            toml_string(&s_or(
                env,
                "HERMES_NEMO_RELAY_ATIF_FILENAME_TEMPLATE",
                "hermes-atif-{session_id}.json"
            ))
        ));
        let output = s_or(env, "HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY", "");
        if !output.is_empty() {
            text.push_str(&format!("output_directory = {}\n", toml_string(&output)));
        }
        let version = s_or(env, "HERMES_NEMO_RELAY_ATIF_AGENT_VERSION", "");
        if !version.is_empty() {
            text.push_str(&format!("agent_version = {}\n", toml_string(&version)));
        }
    }
    if truthy(
        env.get("HERMES_NEMO_RELAY_ATOF_ENABLED")
            .map(String::as_str),
    ) {
        let mode = s_or(env, "HERMES_NEMO_RELAY_ATOF_MODE", "append").to_ascii_lowercase();
        let mode = if mode == "overwrite" {
            "overwrite"
        } else {
            "append"
        };
        text.push_str("\n[components.config.atof]\nenabled = true\n");
        text.push_str("\n[[components.config.atof.sinks]]\ntype = \"file\"\n");
        let output = s_or(env, "HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY", "");
        if !output.is_empty() {
            text.push_str(&format!("output_directory = {}\n", toml_string(&output)));
        }
        text.push_str(&format!(
            "filename = {}\n",
            toml_string(&s_or(
                env,
                "HERMES_NEMO_RELAY_ATOF_FILENAME",
                "hermes-atof.jsonl"
            ))
        ));
        text.push_str(&format!("mode = \"{mode}\"\n"));
    }
    text.push_str("\n[components.config.opentelemetry]\nenabled = false\n");
    text
}

/// Quote a `.env` value the way the migration writes the
/// selector (Python `_quote_env_value`): bare unless it carries
/// `#`, a quote, or whitespace.
pub(crate) fn quote_env_value(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let needs_quotes = value
        .chars()
        .any(|c| c == '#' || c == '"' || c == '\'' || c.is_whitespace());
    if !needs_quotes {
        return value.to_owned();
    }
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// Rewrite `.env` bytes: comment every legacy-defining line,
/// then set the selector (replace every defining line so
/// shadowed duplicates cannot resurrect an empty value, else
/// append). Untouched lines keep their exact bytes.
fn rewrite_env_bytes(original: &[u8], toml_path: &Path) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(original.len() + 128);
    let mut selector_defined = false;
    for chunk in original.split_inclusive(|b| *b == b'\n') {
        let text = String::from_utf8_lossy(chunk);
        let content = text.strip_suffix('\n').unwrap_or(&text);
        let content = content.strip_suffix('\r').unwrap_or(content);
        if env_line_defines_key(content, RELAY_PLUGINS_CONFIG_ENV) {
            selector_defined = true;
            out.extend_from_slice(
                format!(
                    "{RELAY_PLUGINS_CONFIG_ENV}={}\n",
                    quote_env_value(&toml_path.display().to_string())
                )
                .as_bytes(),
            );
        } else if LEGACY_RELAY_EXPORT_ENV_VARS
            .iter()
            .any(|name| env_line_defines_key(content, name))
        {
            out.extend_from_slice(
                format!(
                    "# migrated to {RELAY_PLUGINS_TOML_NAME}: {}\n",
                    content.trim_end()
                )
                .as_bytes(),
            );
        } else {
            out.extend_from_slice(chunk);
        }
    }
    if !selector_defined {
        if !out.is_empty() && !out.ends_with(b"\n") {
            out.push(b'\n');
        }
        out.extend_from_slice(
            format!(
                "{RELAY_PLUGINS_CONFIG_ENV}={}\n",
                quote_env_value(&toml_path.display().to_string())
            )
            .as_bytes(),
        );
    }
    out
}

/// Migrate one profile home's `.env`. Never raises for a no-op;
/// refusal and failure paths leave `.env` (and any pre-existing
/// TOML) untouched. `validator=None` skips validation
/// (`--no-validate`); `Some` runs before any write.
pub fn migrate_profile_relay_env(
    home: &Path,
    managed: &ManagedScope,
    validator: RelayValidator<'_>,
) -> RelayMigrationResult {
    let env_path = home.join(".env");
    if !env_path.is_file() {
        return RelayMigrationResult::skipped(home, "no .env");
    }
    // Writers hold the profile lock from before the read through
    // publication; the existence probe above only avoids creating
    // homes for no-op profiles.
    let guard = match hermes_config::write_lock::ConfigWriteLock::acquire(home) {
        Ok(guard) => guard,
        Err(e) => {
            return RelayMigrationResult::failed(home, format!("cannot acquire profile lock: {e}"));
        }
    };
    let original = match std::fs::read(&env_path) {
        Ok(original) => original,
        Err(_) => return RelayMigrationResult::skipped(home, "no .env"),
    };
    let env = parse_env_map(&original);
    let legacy = configured_legacy_vars(&env);
    if legacy.is_empty() {
        return RelayMigrationResult::skipped(home, "no legacy exporter variables");
    }
    if env
        .get(RELAY_PLUGINS_CONFIG_ENV)
        .is_some_and(|v| !v.trim().is_empty())
    {
        return RelayMigrationResult::skipped(
            home,
            &format!("{RELAY_PLUGINS_CONFIG_ENV} already set"),
        );
    }
    if !(truthy(
        env.get("HERMES_NEMO_RELAY_ATIF_ENABLED")
            .map(String::as_str),
    ) || truthy(
        env.get("HERMES_NEMO_RELAY_ATOF_ENABLED")
            .map(String::as_str),
    )) {
        return RelayMigrationResult::skipped(home, "no exporter enabled by the legacy variables");
    }
    // E1: refuse before any write when the migration would touch
    // an administrator-managed key.
    let mut touched: Vec<&str> = legacy.iter().map(String::as_str).collect();
    touched.push(RELAY_PLUGINS_CONFIG_ENV);
    touched.sort_unstable();
    for key in &touched {
        if managed.env().contains_key(*key) {
            return RelayMigrationResult::failed(
                home,
                format!(
                    "refusing to modify administrator-managed key {key} (managed by {})",
                    managed.dir().display()
                ),
            );
        }
    }
    let toml_text = relay_toml_text(&env);
    if let Some(validate) = validator
        && let Err(message) = validate(&toml_text)
    {
        return RelayMigrationResult::failed(home, message);
    }
    let toml_path = home.join(RELAY_PLUGINS_TOML_NAME);
    match std::fs::read(&toml_path) {
        Ok(existing) if existing == toml_text.as_bytes() => {}
        Ok(_) => {
            return RelayMigrationResult::failed(
                home,
                format!(
                    "refusing: existing {} differs from the generated output; move it aside or reconcile by hand",
                    toml_path.display()
                ),
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Err(e) = hermes_config::write_lock::atomic_write_preserving_mode(
                &toml_path,
                toml_text.as_bytes(),
                0o644,
            ) {
                return RelayMigrationResult::failed(
                    home,
                    format!("could not write {}: {e}", toml_path.display()),
                );
            }
        }
        Err(e) => {
            return RelayMigrationResult::failed(
                home,
                format!("could not read {}: {e}", toml_path.display()),
            );
        }
    }
    // The selector publishes under the held lock only now that
    // the TOML exists; a crash before this leaves a
    // generated-but-unselected TOML that retry reuses above.
    let rewritten = rewrite_env_bytes(&original, &toml_path);
    if let Err(e) =
        hermes_config::write_lock::atomic_write_preserving_mode(&env_path, &rewritten, 0o600)
    {
        return RelayMigrationResult::failed(
            home,
            format!(
                "{} was written but .env publication failed ({e}); retry to complete",
                toml_path.display()
            ),
        );
    }
    drop(guard);
    RelayMigrationResult {
        home: home.to_owned(),
        toml_path: Some(toml_path),
        migrated_vars: legacy,
        skipped_reason: None,
        validation_error: None,
    }
}

/// Report label for a migrated home (Python `cmd_migrate_relay`
/// parity): the profile name under `profiles/`, else `default`.
fn migration_label(home: &Path) -> String {
    let under_profiles = home
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        == Some("profiles");
    if under_profiles {
        home.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("default")
            .to_owned()
    } else {
        "default".to_owned()
    }
}

/// Plain-text migration report (Python
/// `print_relay_migration_report` shape, without ANSI styling).
pub fn relay_migration_report(results: &[RelayMigrationResult]) -> Vec<String> {
    let mut lines = Vec::new();
    let migrated: Vec<&RelayMigrationResult> = results.iter().filter(|r| r.migrated()).collect();
    let failed: Vec<&RelayMigrationResult> = results
        .iter()
        .filter(|r| !r.migrated() && r.skipped_reason.is_none())
        .collect();
    if !migrated.is_empty() || !failed.is_empty() {
        lines.push("NeMo Relay exporter configuration migrated".to_owned());
        lines.push(
            "Relay no longer reads the legacy HERMES_NEMO_RELAY_ATIF_*/ATOF_* variables."
                .to_owned(),
        );
        lines.push(
            "Each profile below now has a generated relay-plugins.toml selected by".to_owned(),
        );
        lines.push(
            "HERMES_NEMO_RELAY_PLUGINS_TOML in its .env (legacy lines commented out, not deleted):"
                .to_owned(),
        );
        for result in &migrated {
            let toml = result
                .toml_path
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            lines.push(format!("  - {}: {toml}", migration_label(&result.home)));
        }
        lines.push(
            "Restart the gateway to apply the migrated exporter settings. Review the file and adjust paths if needed."
                .to_owned(),
        );
    }
    for result in &failed {
        let error = result
            .validation_error
            .as_deref()
            .unwrap_or("unknown error");
        lines.push(format!(
            "  {}: could not migrate Relay exporter vars — {error}",
            result.home.display()
        ));
        lines.push(format!(
            "    Write {RELAY_PLUGINS_TOML_NAME} by hand and set {RELAY_PLUGINS_CONFIG_ENV}."
        ));
    }
    for result in results {
        if let Some(reason) = result.skipped_reason.as_deref() {
            lines.push(format!(
                "  {}: nothing to migrate ({reason}).",
                result.home.display()
            ));
        }
    }
    lines
}

/// Daemon enumeration root for `--all-profiles`: the profiles
/// parent when the active home is named, else the home itself.
fn migration_root(home: &Path) -> PathBuf {
    if home
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        == Some("profiles")
    {
        home.parent()
            .and_then(|parent| parent.parent())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| home.to_path_buf())
    } else {
        home.to_path_buf()
    }
}

/// `migrate relay` command core: one profile home, or every owned
/// profile. `validate=true` runs native validation (unavailable
/// until the Relay owner lands it); `false` is `--no-validate`.
/// Exit 1 when any profile failed, else 0 (report stays
/// Python-shaped; the code follows the Rust migrate family).
pub fn run_relay_migrate(
    home: &Path,
    all_profiles: bool,
    validate: bool,
    managed: &ManagedScope,
) -> (std::process::ExitCode, Vec<String>) {
    let homes: Vec<PathBuf> = if all_profiles {
        hermes_daemon::enumerate_profiles(&migration_root(home), None)
            .into_iter()
            .map(|profile| profile.home)
            .collect()
    } else {
        vec![home.to_path_buf()]
    };
    let native = relay_unavailable_validator;
    let validator: RelayValidator<'_> = if validate { Some(&native) } else { None };
    let mut results = Vec::with_capacity(homes.len());
    for home in &homes {
        results.push(migrate_profile_relay_env(home, managed, validator));
    }
    let failed = results
        .iter()
        .any(|r| !r.migrated() && r.skipped_reason.is_none());
    let code = if failed {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    };
    (code, relay_migration_report(&results))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEGACY_ENV: &str = "OPENAI_API_KEY=sk-test\n\
         export HERMES_NEMO_RELAY_ATOF_ENABLED=1\n\
         HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY=/tmp/x/telemetry/atof\n\
         HERMES_NEMO_RELAY_ATOF_FILENAME=hermes-atof.jsonl\n\
         HERMES_NEMO_RELAY_ATOF_MODE=append\n\
         HERMES_NEMO_RELAY_ATIF_ENABLED=yes\n\
         HERMES_NEMO_RELAY_ATIF_AGENT_NAME=Agent \"X\" Trajectories\n\
         HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY=/tmp/My Drive/atif\n\
         # a comment stays\n\
         UNRELATED=keep me\n";

    fn empty_scope(dir: &tempfile::TempDir) -> hermes_config::managed_scope::ManagedScope {
        hermes_config::managed_scope::ManagedScope::load(dir.path(), true).expect("empty scope")
    }

    fn seed_env(home: &Path, text: &str) {
        std::fs::create_dir_all(home).expect("home");
        std::fs::write(home.join(".env"), text).expect("seed .env");
    }

    fn expected_toml() -> String {
        "# NeMo Relay plugin configuration for Hermes (selected via HERMES_NEMO_RELAY_PLUGINS_TOML in .env).\n\
         # Generated by `hermes migrate relay` from the legacy HERMES_NEMO_RELAY_ATIF_*/ATOF_* variables,\n\
         # which Relay no longer reads. Edit this file to change exporters.\n\
         version = 1\n\
         \n\
         [[components]]\n\
         kind = \"observability\"\n\
         enabled = true\n\
         \n\
         [components.config]\n\
         version = 4\n\
         enable_full_payloads = false\n\
         \n\
         [components.config.atif]\n\
         enabled = true\n\
         agent_name = \"Agent \\\"X\\\" Trajectories\"\n\
         model_name = \"unknown\"\n\
         filename_template = \"hermes-atif-{session_id}.json\"\n\
         output_directory = \"/tmp/My Drive/atif\"\n\
         \n\
         [components.config.atof]\n\
         enabled = true\n\
         \n\
         [[components.config.atof.sinks]]\n\
         type = \"file\"\n\
         output_directory = \"/tmp/x/telemetry/atof\"\n\
         filename = \"hermes-atof.jsonl\"\n\
         mode = \"append\"\n\
         \n\
         [components.config.opentelemetry]\n\
         enabled = false\n"
            .to_owned()
    }

    #[test]
    fn relay_migrate_legacy_defaults_and_retry() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        seed_env(&home, LEGACY_ENV);
        let scope_dir = tempfile::TempDir::new().unwrap();
        let scope = empty_scope(&scope_dir);
        let ok_validator = |_: &str| Ok(());

        let result = migrate_profile_relay_env(&home, &scope, Some(&ok_validator));
        assert!(result.migrated(), "{result:?}");
        assert_eq!(
            result.migrated_vars,
            vec![
                "HERMES_NEMO_RELAY_ATIF_AGENT_NAME",
                "HERMES_NEMO_RELAY_ATIF_ENABLED",
                "HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY",
                "HERMES_NEMO_RELAY_ATOF_ENABLED",
                "HERMES_NEMO_RELAY_ATOF_FILENAME",
                "HERMES_NEMO_RELAY_ATOF_MODE",
                "HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY",
            ]
        );
        let toml_path = home.join("relay-plugins.toml");
        assert_eq!(result.toml_path.as_deref(), Some(toml_path.as_path()));
        assert_eq!(
            std::fs::read_to_string(&toml_path).expect("read toml"),
            expected_toml()
        );

        let toml_display = toml_path.display().to_string();
        let expected_env = format!(
            "OPENAI_API_KEY=sk-test\n\
             # migrated to relay-plugins.toml: export HERMES_NEMO_RELAY_ATOF_ENABLED=1\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY=/tmp/x/telemetry/atof\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATOF_FILENAME=hermes-atof.jsonl\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATOF_MODE=append\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATIF_ENABLED=yes\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATIF_AGENT_NAME=Agent \"X\" Trajectories\n\
             # migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY=/tmp/My Drive/atif\n\
             # a comment stays\n\
             UNRELATED=keep me\n\
             HERMES_NEMO_RELAY_PLUGINS_TOML={toml_display}\n"
        );
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("read env"),
            expected_env
        );

        // Second run is a no-op; rerun after restoring the legacy
        // .env reuses the byte-identical TOML (crash recovery).
        let again = migrate_profile_relay_env(&home, &scope, Some(&ok_validator));
        assert_eq!(
            again.skipped_reason.as_deref(),
            Some("no legacy exporter variables")
        );
        assert!(!again.migrated());
        seed_env(&home, LEGACY_ENV);
        let retry = migrate_profile_relay_env(&home, &scope, Some(&ok_validator));
        assert!(retry.migrated());
        assert_eq!(
            std::fs::read_to_string(&toml_path).expect("read toml"),
            expected_toml()
        );
    }

    #[test]
    fn relay_migrate_validator_failure_is_byte_preserving() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        seed_env(&home, LEGACY_ENV);
        let scope_dir = tempfile::TempDir::new().unwrap();
        let scope = empty_scope(&scope_dir);

        // Injected refusal: .env bytes identical, no TOML written.
        let refusing = |_: &str| Err("rejected: bad payload".to_owned());
        let result = migrate_profile_relay_env(&home, &scope, Some(&refusing));
        assert!(!result.migrated());
        assert!(
            result
                .validation_error
                .as_deref()
                .unwrap_or_default()
                .contains("rejected"),
            "{result:?}"
        );
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("read env"),
            LEGACY_ENV
        );
        assert!(!home.join("relay-plugins.toml").exists());

        // Native path stays unavailable until the Relay owner lands
        // it; the message names the explicit opt-out.
        let result = migrate_profile_relay_env(&home, &scope, Some(&relay_unavailable_validator));
        assert!(!result.migrated());
        let error = result.validation_error.expect("unavailable error");
        assert!(error.contains("not available"), "{error}");
        assert!(error.contains("--no-validate"), "{error}");
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("read env"),
            LEGACY_ENV
        );
        assert!(!home.join("relay-plugins.toml").exists());
    }

    #[test]
    fn relay_migrate_conflicting_toml_refuses() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        seed_env(&home, LEGACY_ENV);
        std::fs::write(home.join("relay-plugins.toml"), "version = 1\n# stranger\n")
            .expect("seed conflict");
        let scope_dir = tempfile::TempDir::new().unwrap();
        let scope = empty_scope(&scope_dir);

        let result = migrate_profile_relay_env(&home, &scope, None);
        assert!(!result.migrated());
        assert!(
            result
                .validation_error
                .as_deref()
                .unwrap_or_default()
                .contains("differs"),
            "{result:?}"
        );
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("read env"),
            LEGACY_ENV
        );
        assert_eq!(
            std::fs::read_to_string(home.join("relay-plugins.toml")).expect("read toml"),
            "version = 1\n# stranger\n"
        );
    }

    #[test]
    fn relay_migrate_managed_key_refuses() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        seed_env(&home, LEGACY_ENV);
        let managed_dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            managed_dir.path().join(".env"),
            "HERMES_NEMO_RELAY_ATOF_ENABLED=1\n",
        )
        .expect("seed managed");
        let scope = hermes_config::managed_scope::ManagedScope::load(managed_dir.path(), true)
            .expect("managed scope");

        let result = migrate_profile_relay_env(&home, &scope, None);
        assert!(!result.migrated());
        let error = result.validation_error.expect("managed error");
        assert!(error.contains("HERMES_NEMO_RELAY_ATOF_ENABLED"), "{error}");
        assert!(error.contains("managed"), "{error}");
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("read env"),
            LEGACY_ENV
        );
        assert!(!home.join("relay-plugins.toml").exists());
    }

    #[test]
    fn relay_migrate_noop_skips() {
        let dir = tempfile::TempDir::new().unwrap();
        let scope_dir = tempfile::TempDir::new().unwrap();
        let scope = empty_scope(&scope_dir);

        // Missing .env: skip without creating the home.
        let missing = dir.path().join("missing");
        let result = migrate_profile_relay_env(&missing, &scope, None);
        assert_eq!(result.skipped_reason.as_deref(), Some("no .env"));
        assert!(!missing.exists());

        // Selector already set: skip.
        let home = dir.path().join("home");
        seed_env(
            &home,
            "HERMES_NEMO_RELAY_ATOF_ENABLED=1\nHERMES_NEMO_RELAY_PLUGINS_TOML=/tmp/relay-plugins.toml\n",
        );
        let result = migrate_profile_relay_env(&home, &scope, None);
        assert_eq!(
            result.skipped_reason.as_deref(),
            Some("HERMES_NEMO_RELAY_PLUGINS_TOML already set")
        );

        // No legacy variables: skip.
        seed_env(&home, "OPENAI_API_KEY=x\n");
        let result = migrate_profile_relay_env(&home, &scope, None);
        assert_eq!(
            result.skipped_reason.as_deref(),
            Some("no legacy exporter variables")
        );

        // Legacy present but nothing enabled: skip.
        seed_env(&home, "HERMES_NEMO_RELAY_ATOF_FILENAME=x.jsonl\n");
        let result = migrate_profile_relay_env(&home, &scope, None);
        assert_eq!(
            result.skipped_reason.as_deref(),
            Some("no exporter enabled by the legacy variables")
        );

        // Line semantics: export/spacing define, comments and
        // lookalikes do not.
        assert!(env_line_defines_key("HERMES_X=1", "HERMES_X"));
        assert!(env_line_defines_key("export HERMES_X=1", "HERMES_X"));
        assert!(env_line_defines_key("  HERMES_X = 1  ", "HERMES_X"));
        assert!(!env_line_defines_key("# HERMES_X=1", "HERMES_X"));
        assert!(!env_line_defines_key("HERMES_XY=1", "HERMES_X"));
        assert!(!env_line_defines_key("HERMES_X", "HERMES_X"));
        // Selector quoting: bare paths stay bare, spaces quote.
        assert_eq!(
            quote_env_value("/tmp/relay-plugins.toml"),
            "/tmp/relay-plugins.toml"
        );
        assert_eq!(
            quote_env_value("/tmp/My Drive/r.toml"),
            "\"/tmp/My Drive/r.toml\""
        );
    }
}
