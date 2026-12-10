//! Builder and renderer for cargo-audit configuration
//! (`audit.toml` content).
//!
//! The default ignores nothing: every RustSec advisory fails
//! the audit. Acknowledged advisories are added as typed
//! RustSec ids through [`AuditConfig::ignores`]; malformed ids
//! are rejected before rendering. Tool pin from the Wave 5
//! plan: cargo-audit 0.23.0 (a tool, not a library dependency).
//!
//! The integrator copies the rendered text to `audit.toml` at
//! the repo root; the golden copy lives in this crate's
//! `fixtures/audit.toml`.

use crate::error::{CiError, CiResult};
use crate::toml_util::{is_advisory_id, quoted_list};

/// Tunable fields of the rendered cargo-audit config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditConfig {
    /// RustSec ids acknowledged in `[advisories] ignore`.
    pub ignores: Vec<String>,
    /// Advisory database URL.
    pub database_url: String,
    /// Whether the audit fails on warnings (`[output] deny`).
    pub deny_warnings: bool,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            ignores: Vec::new(),
            database_url: "https://github.com/rustsec/advisory-db.git".to_owned(),
            deny_warnings: true,
        }
    }
}

impl AuditConfig {
    /// Reject empty database URLs and malformed advisory ids.
    pub fn validate(&self) -> CiResult<()> {
        if self.database_url.is_empty() {
            return Err(CiError::EmptyConfigField {
                field: "database_url",
            });
        }
        for id in &self.ignores {
            if !is_advisory_id(id) {
                return Err(CiError::InvalidAdvisoryId { id: id.clone() });
            }
        }
        Ok(())
    }
}

/// Render `audit.toml` content for `config`.
pub fn render_audit_config(config: &AuditConfig) -> CiResult<String> {
    config.validate()?;
    let mut out = String::new();
    out.push_str(
        "# cargo-audit configuration for the hermes Rust workspace.\n\
         # Rendered by hermes-ci (Wave 5 W5-E); tool pin: cargo-audit 0.23.0.\n\
         # The integrator copies this file to audit.toml at the repo root.\n",
    );
    out.push_str("\n[advisories]\n");
    out.push_str(&format!("ignore = {}\n", quoted_list(&config.ignores)));
    out.push_str("\n[database]\n");
    let url = crate::toml_util::quoted(&config.database_url);
    out.push_str(&format!("url = {url}\n"));
    out.push_str("fetch = true\n");
    out.push_str("\n[output]\n");
    out.push_str("quiet = false\n");
    if config.deny_warnings {
        out.push_str("deny = [\"warnings\"]\n");
    } else {
        out.push_str("deny = []\n");
    }
    Ok(out)
}

/// The default rendered cargo-audit config.
pub fn default_audit_config() -> String {
    render_audit_config(&AuditConfig::default())
        .expect("default cargo-audit config is valid by construction")
}
