//! Builder and renderer for cargo-nextest configuration
//! (`.config/nextest.toml` content).
//!
//! The renderer emits a stable shape: a `default` profile with
//! fail-fast off and slow-test timeouts, a `ci` profile that
//! inherits it, and one override granting the WAL-layout tests
//! a longer slow timeout. Tool pin from the Wave 5 plan:
//! cargo-nextest 0.9.152 (config renderers target that pin;
//! nextest itself is a tool, not a library dependency).
//!
//! The integrator places the rendered text at
//! `.config/nextest.toml`; the golden copy lives in this
//! crate's `fixtures/nextest.toml`.

use crate::error::{CiError, CiResult};
use crate::toml_util::quoted;

/// Tunable fields of the rendered nextest config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NextestConfig {
    /// `fail-fast` for the default and ci profiles.
    pub fail_fast: bool,
    /// Slow-test timeout period for ordinary tests, e.g. `"60s"`.
    pub slow_period: String,
    /// Terminations allowed before a test is killed as slow.
    pub terminate_after: u32,
    /// Leak timeout period, e.g. `"30s"`.
    pub leak_timeout: String,
    /// Slow-test timeout period for WAL-layout tests.
    pub wal_slow_period: String,
}

impl Default for NextestConfig {
    fn default() -> Self {
        Self {
            fail_fast: false,
            slow_period: "60s".to_owned(),
            terminate_after: 3,
            leak_timeout: "30s".to_owned(),
            wal_slow_period: "180s".to_owned(),
        }
    }
}

impl NextestConfig {
    /// Reject empty duration strings, which would render a
    /// config nextest refuses to load.
    pub fn validate(&self) -> CiResult<()> {
        if self.slow_period.is_empty() {
            return Err(CiError::EmptyConfigField {
                field: "slow_period",
            });
        }
        if self.leak_timeout.is_empty() {
            return Err(CiError::EmptyConfigField {
                field: "leak_timeout",
            });
        }
        if self.wal_slow_period.is_empty() {
            return Err(CiError::EmptyConfigField {
                field: "wal_slow_period",
            });
        }
        Ok(())
    }
}

/// Render `.config/nextest.toml` content for `config`.
pub fn render_nextest_config(config: &NextestConfig) -> CiResult<String> {
    config.validate()?;
    let term = config.terminate_after;
    let mut out = String::new();
    out.push_str(
        "# cargo-nextest configuration for the hermes Rust workspace.\n\
         # Rendered by hermes-ci (Wave 5 W5-E); tool pin: cargo-nextest 0.9.152.\n\
         # The integrator copies this file to .config/nextest.toml.\n",
    );
    out.push_str("\n[profile.default]\n");
    out.push_str(&format!("fail-fast = {}\n", config.fail_fast));
    out.push_str("retries = 0\n");
    out.push_str(&format!(
        "slow-timeout = {{ period = {}, terminate-after = {} }}\n",
        quoted(&config.slow_period),
        term
    ));
    out.push_str(&format!(
        "leak-timeout = {}\n",
        quoted(&config.leak_timeout)
    ));
    out.push_str("status-level = \"slow\"\n");
    out.push_str("final-status-level = \"slow\"\n");
    out.push_str("\n[profile.ci]\n");
    out.push_str("inherits = \"default\"\n");
    out.push_str(&format!("fail-fast = {}\n", config.fail_fast));
    out.push_str("\n[[profile.default.overrides]]\n");
    out.push_str("filter = 'test(wal)'\n");
    out.push_str(&format!(
        "slow-timeout = {{ period = {}, terminate-after = 2 }}\n",
        quoted(&config.wal_slow_period)
    ));
    Ok(out)
}

/// The default rendered nextest config.
pub fn default_nextest_config() -> String {
    render_nextest_config(&NextestConfig::default())
        .expect("default nextest config is valid by construction")
}
