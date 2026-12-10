//! Builder and renderer for cargo-deny configuration
//! (`deny.toml` content).
//!
//! Policy encoded by the default, in cargo-deny's `version = 2`
//! config shape (per-section `version = 2` keys): only the
//! project licenses (MIT and Apache-2.0) are allowed and every
//! other license is denied by construction; advisories deny
//! vulnerabilities and notices by construction, unmaintained
//! and unsound crates are reported at workspace scope (the v2
//! scope enum), and yanked crates are denied; duplicate
//! versions and wildcard
//! requirements warn. Individual advisories can be ignored
//! through typed [`AdvisoryIgnore`] entries, each carrying the
//! RustSec id and a human reason. Tool pin from the Wave 5
//! plan: cargo-deny 0.22.3 (a tool, not a library dependency).
//!
//! The integrator copies the rendered text to `deny.toml` at
//! the repo root; the golden copy lives in this crate's
//! `fixtures/deny.toml`.

use crate::error::{CiError, CiResult};
use crate::toml_util::{is_advisory_id, quoted, quoted_list};

/// One acknowledged advisory: RustSec id plus recorded reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdvisoryIgnore {
    pub id: String,
    pub reason: String,
}

/// Tunable fields of the rendered cargo-deny config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenyConfig {
    /// License identifiers allowed by `[licenses] allow`.
    pub allowed_licenses: Vec<String>,
    /// Acknowledged advisories rendered into `[advisories] ignore`.
    pub advisory_ignores: Vec<AdvisoryIgnore>,
    /// Policy for yanked crates: `"deny"` or `"warn"`.
    pub yanked: String,
}

impl Default for DenyConfig {
    fn default() -> Self {
        Self {
            allowed_licenses: vec!["MIT".to_owned(), "Apache-2.0".to_owned()],
            advisory_ignores: Vec::new(),
            yanked: "deny".to_owned(),
        }
    }
}

impl DenyConfig {
    /// Reject empty license lists, empty policy strings, and
    /// malformed advisory ids.
    pub fn validate(&self) -> CiResult<()> {
        if self.allowed_licenses.is_empty() {
            return Err(CiError::EmptyConfigField {
                field: "allowed_licenses",
            });
        }
        if self.yanked.is_empty() {
            return Err(CiError::EmptyConfigField { field: "yanked" });
        }
        for ignore in &self.advisory_ignores {
            if !is_advisory_id(&ignore.id) {
                return Err(CiError::InvalidAdvisoryId {
                    id: ignore.id.clone(),
                });
            }
        }
        Ok(())
    }
}

/// Render `deny.toml` content for `config`.
pub fn render_deny_config(config: &DenyConfig) -> CiResult<String> {
    config.validate()?;
    let mut out = String::new();
    out.push_str(
        "# cargo-deny configuration for the hermes Rust workspace.\n\
         # Rendered by hermes-ci (Wave 5 W5-E); tool pin: cargo-deny 0.22.3.\n\
         # The integrator copies this file to deny.toml at the repo root.\n",
    );
    out.push_str("\n[advisories]\n");
    out.push_str("version = 2\n");
    out.push_str("unmaintained = \"workspace\"\n");
    out.push_str(&format!("yanked = {}\n", quoted(&config.yanked)));
    out.push_str("unsound = \"workspace\"\n");
    if config.advisory_ignores.is_empty() {
        out.push_str("ignore = []\n");
    } else {
        out.push_str("ignore = [\n");
        for ignore in &config.advisory_ignores {
            out.push_str(&format!(
                "    {{ id = {}, reason = {} }},\n",
                quoted(&ignore.id),
                quoted(&ignore.reason)
            ));
        }
        out.push_str("]\n");
    }
    out.push_str("\n[licenses]\n");
    out.push_str("version = 2\n");
    out.push_str(&format!(
        "allow = {}\n",
        quoted_list(&config.allowed_licenses)
    ));
    out.push_str("confidence-threshold = 0.8\n");
    out.push_str("unused-allowed-license = \"deny\"\n");
    out.push_str("\n[bans]\n");
    out.push_str("multiple-versions = \"warn\"\n");
    out.push_str("wildcards = \"warn\"\n");
    out.push_str("highlight = \"all\"\n");
    out.push_str("\n[sources]\n");
    out.push_str("unknown-registry = \"deny\"\n");
    out.push_str("unknown-git = \"deny\"\n");
    out.push_str("allow-git = []\n");
    Ok(out)
}

/// The default rendered cargo-deny config.
pub fn default_deny_config() -> String {
    render_deny_config(&DenyConfig::default())
        .expect("default cargo-deny config is valid by construction")
}
