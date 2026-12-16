//! Profile-aware Hermes home resolution, ported from
//! `hermes_constants.py` (`get_hermes_home`, `get_process_hermes_home`,
//! `get_default_hermes_root`, `PROFILE_ID_RE`).
//!
//! Pure path computation: nothing here opens a database or creates a
//! directory except the explicit [`HomeResolver::ensure_profile_home`].
//! The environment is injectable via [`EnvSource`] so tests never mutate
//! process state.

use std::path::{Path, PathBuf};

/// The profile id of the root home itself.
pub const DEFAULT_PROFILE: &str = "default";

/// Errors from home/profile resolution.
#[derive(Debug, thiserror::Error)]
pub enum HomeError {
    #[error("invalid profile name {name:?}: {reason}")]
    InvalidProfileName { name: String, reason: String },
    #[error("no user home directory is available")]
    MissingUserHome,
    #[error("creating profile home {path}: {source}")]
    CreateProfileHome {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Source of environment values and the OS user home, injectable for tests.
pub trait EnvSource {
    fn var(&self, key: &str) -> Option<String>;
    fn home_dir(&self) -> Option<PathBuf>;
}

/// [`EnvSource`] backed by the real process environment.
#[derive(Debug, Default)]
pub struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn var(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
    fn home_dir(&self) -> Option<PathBuf> {
        dirs::home_dir()
    }
}

/// A validated named-profile id (`^[a-z0-9][a-z0-9_-]{0,63}$`, mirroring
/// Python's `PROFILE_ID_RE`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProfileName(String);

impl ProfileName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
    pub fn is_default(&self) -> bool {
        self.0 == DEFAULT_PROFILE
    }
}

impl std::fmt::Display for ProfileName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validate a profile name. Rejects empty names, absolute paths, path
/// traversal (`..`, `/`, `\`), leading dots, uppercase, and names over
/// 64 characters.
pub fn validate_profile_name(name: &str) -> Result<ProfileName, HomeError> {
    let invalid = |reason: &str| HomeError::InvalidProfileName {
        name: name.to_owned(),
        reason: reason.to_owned(),
    };
    if name.is_empty() {
        return Err(invalid("profile name must not be empty"));
    }
    if name.len() > 64 {
        return Err(invalid("profile name exceeds 64 characters"));
    }
    if name.contains('/') || name.contains('\\') {
        return Err(invalid("profile name must not contain path separators"));
    }
    if name == ".." || name == "." {
        return Err(invalid("profile name must not be a traversal segment"));
    }
    if Path::new(name).is_absolute() {
        return Err(invalid("profile name must not be absolute"));
    }
    let mut chars = name.chars();
    let first = chars.next().expect("non-empty checked above");
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(invalid("profile name must start with [a-z0-9]"));
    }
    if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') {
        return Err(invalid("profile name must match [a-z0-9_-]"));
    }
    Ok(ProfileName(name.to_owned()))
}

/// Resolves the Hermes home for one process/profile context.
#[derive(Debug)]
pub struct HomeResolver<E: EnvSource = ProcessEnv> {
    env: E,
    /// Context-local override (Python: `set_hermes_home_override`), already
    /// expanded at the input boundary.
    override_home: Option<PathBuf>,
}

impl HomeResolver<ProcessEnv> {
    pub fn process() -> Self {
        Self {
            env: ProcessEnv,
            override_home: None,
        }
    }
}

impl<E: EnvSource> HomeResolver<E> {
    pub fn new(env: E) -> Self {
        Self {
            env,
            override_home: None,
        }
    }

    /// Set a context-local home override. `None` clears it (follows
    /// `HERMES_HOME` / the platform default). The path is expanded once
    /// here, at the input boundary, matching Python.
    pub fn set_override(&mut self, path: Option<&str>) {
        self.override_home = path.filter(|p| !p.is_empty()).map(|p| self.expand(p));
    }

    pub fn override_home(&self) -> Option<&Path> {
        self.override_home.as_deref()
    }

    /// Expand `$VAR` / `${VAR}` (and `%VAR%` on Windows) from this
    /// resolver's environment, then a leading `~` once (`~` alone or
    /// `~/...`). Undefined variables are left as-is, like Python's
    /// `os.path.expandvars`. `~user` forms are not expanded.
    pub fn expand(&self, input: &str) -> PathBuf {
        let expanded = expand_vars(input, |key| self.env.var(key));
        expand_tilde(&expanded, self.env.home_dir().as_deref())
    }

    fn trimmed_var(&self, key: &str) -> String {
        self.env.var(key).unwrap_or_default().trim().to_owned()
    }

    /// The platform default home: `~/.hermes` (POSIX) or
    /// `%LOCALAPPDATA%\hermes` (Windows), each with the literal
    /// `HERMES_DATA_DIR_SUFFIX` appended, like Python's
    /// `_platform_default_hermes_home`.
    pub fn platform_default_home(&self) -> Result<PathBuf, HomeError> {
        let suffix = self.env.var("HERMES_DATA_DIR_SUFFIX").unwrap_or_default();
        #[cfg(windows)]
        {
            let local = self.trimmed_var("LOCALAPPDATA");
            let base = if local.is_empty() {
                let home = self.env.home_dir().ok_or(HomeError::MissingUserHome)?;
                home.join("AppData").join("Local")
            } else {
                PathBuf::from(local)
            };
            Ok(base.join(format!("hermes{suffix}")))
        }
        #[cfg(not(windows))]
        {
            let home = self.env.home_dir().ok_or(HomeError::MissingUserHome)?;
            Ok(home.join(format!(".hermes{suffix}")))
        }
    }

    /// Process home ignoring overrides: `HERMES_HOME` when set and
    /// non-blank after trimming, else the platform default (Python:
    /// `get_process_hermes_home`).
    pub fn process_home(&self) -> Result<PathBuf, HomeError> {
        let raw = self.trimmed_var("HERMES_HOME");
        if raw.is_empty() {
            self.platform_default_home()
        } else {
            Ok(self.expand(&raw))
        }
    }

    /// Effective home: override, then [`Self::process_home`].
    pub fn hermes_home(&self) -> Result<PathBuf, HomeError> {
        match &self.override_home {
            Some(path) => Ok(path.clone()),
            None => self.process_home(),
        }
    }

    /// The root holding all profiles: the platform default when the
    /// effective home is under it, else the parent of a
    /// `<root>/profiles/<name>` home, else the home itself (Python:
    /// `_hermes_root_of`, lexical approximation without resolving
    /// symlinks).
    pub fn hermes_root(&self) -> Result<PathBuf, HomeError> {
        let native = self.platform_default_home()?;
        let home = self.hermes_home()?;
        Ok(root_of(&native, Some(&home)))
    }

    /// Home directory of one profile: `default` is the root itself;
    /// named profiles live at `<root>/profiles/<name>`.
    pub fn profile_home(&self, name: &str) -> Result<PathBuf, HomeError> {
        let profile = validate_profile_name(name)?;
        let root = self.hermes_root()?;
        if profile.is_default() {
            Ok(root)
        } else {
            Ok(root.join("profiles").join(profile.as_str()))
        }
    }

    /// `<profile_home>/state.db`. Path only — never created or opened here;
    /// `hermes-store` owns that file.
    pub fn profile_state_db(&self, name: &str) -> Result<PathBuf, HomeError> {
        Ok(self.profile_home(name)?.join("state.db"))
    }

    /// `<profile_home>/logs`.
    pub fn logs_dir(&self, name: &str) -> Result<PathBuf, HomeError> {
        Ok(self.profile_home(name)?.join("logs"))
    }

    /// `<profile_home>/config.yaml`.
    pub fn config_path(&self, name: &str) -> Result<PathBuf, HomeError> {
        Ok(self.profile_home(name)?.join("config.yaml"))
    }

    /// `<profile_home>/.env`.
    pub fn env_path(&self, name: &str) -> Result<PathBuf, HomeError> {
        Ok(self.profile_home(name)?.join(".env"))
    }

    /// Create the profile home directory (with parents). This is the one
    /// creating operation in this crate; callers must not use it on a
    /// real profile home except at explicit setup time.
    pub fn ensure_profile_home(&self, name: &str) -> Result<PathBuf, HomeError> {
        let path = self.profile_home(name)?;
        std::fs::create_dir_all(&path).map_err(|source| HomeError::CreateProfileHome {
            path: path.clone(),
            source,
        })?;
        Ok(path)
    }
}

/// Lexical `_hermes_root_of`: `env_path` under `native` (or unset) roots
/// at `native`; `<root>/profiles/<name>` roots at `<root>`; anything else
/// is its own root.
pub fn root_of(native: &Path, env_path: Option<&Path>) -> PathBuf {
    let Some(env_path) = env_path else {
        return native.to_path_buf();
    };
    if env_path.starts_with(native) {
        return native.to_path_buf();
    }
    match (
        env_path.parent(),
        env_path.parent().and_then(|p| p.parent()),
    ) {
        (Some(parent), Some(grandparent))
            if parent.file_name().is_some_and(|n| n == "profiles") =>
        {
            grandparent.to_path_buf()
        }
        _ => env_path.to_path_buf(),
    }
}

fn expand_vars(input: &str, get: impl Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' => {
                let (name, consumed) = parse_var_ref(&input[i + 1..]);
                match name.and_then(&get) {
                    Some(value) => {
                        out.push_str(&value);
                        i += 1 + consumed;
                    }
                    None => {
                        out.push('$');
                        i += 1;
                    }
                }
            }
            #[cfg(windows)]
            b'%' => match input[i + 1..].find('%') {
                Some(end) if end > 0 => {
                    let name = &input[i + 1..i + 1 + end];
                    match get(name) {
                        Some(value) => {
                            out.push_str(&value);
                            i += end + 2;
                        }
                        None => {
                            out.push('%');
                            i += 1;
                        }
                    }
                }
                _ => {
                    out.push('%');
                    i += 1;
                }
            },
            _ => {
                // Copy one UTF-8 char.
                let ch_len = utf8_len(bytes[i]);
                out.push_str(&input[i..i + ch_len]);
                i += ch_len;
            }
        }
    }
    out
}

fn utf8_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead >> 5 == 0b110 {
        2
    } else if lead >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

/// Parse `$NAME` or `${NAME}` at the start of `rest`.
fn parse_var_ref(rest: &str) -> (Option<&str>, usize) {
    if let Some(stripped) = rest.strip_prefix('{') {
        match stripped.find('}') {
            Some(end) if end > 0 => (Some(&stripped[..end]), end + 2),
            _ => (None, 0),
        }
    } else {
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .unwrap_or(rest.len());
        if end == 0 {
            (None, 0)
        } else {
            (Some(&rest[..end]), end)
        }
    }
}

fn expand_tilde(input: &str, home: Option<&Path>) -> PathBuf {
    let Some(home) = home else {
        return PathBuf::from(input);
    };
    if input == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = input
        .strip_prefix("~/")
        .or_else(|| input.strip_prefix("~\\"))
    {
        return home.join(rest);
    }
    PathBuf::from(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Debug)]
    struct FakeEnv {
        vars: HashMap<String, String>,
        home: Option<PathBuf>,
    }

    impl FakeEnv {
        fn new(home: &str, pairs: &[(&str, &str)]) -> Self {
            Self {
                vars: pairs
                    .iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                    .collect(),
                home: Some(PathBuf::from(home)),
            }
        }
    }

    impl EnvSource for FakeEnv {
        fn var(&self, key: &str) -> Option<String> {
            self.vars.get(key).cloned()
        }
        fn home_dir(&self) -> Option<PathBuf> {
            self.home.clone()
        }
    }

    fn resolver(pairs: &[(&str, &str)]) -> HomeResolver<FakeEnv> {
        HomeResolver::new(FakeEnv::new("/home/tester", pairs))
    }

    #[test]
    fn default_home_is_dot_hermes_under_user_home() {
        let r = resolver(&[]);
        #[cfg(not(windows))]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/.hermes")
        );
        #[cfg(windows)]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/AppData/Local/hermes")
        );
    }

    #[test]
    fn data_dir_suffix_is_appended_literally() {
        let r = resolver(&[("HERMES_DATA_DIR_SUFFIX", "-dev")]);
        #[cfg(not(windows))]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/.hermes-dev")
        );
        #[cfg(windows)]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/AppData/Local/hermes-dev")
        );
    }

    #[test]
    fn hermes_home_env_override_wins_and_is_trimmed() {
        let r = resolver(&[("HERMES_HOME", "  /custom/root  ")]);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/custom/root"));
        assert_eq!(r.hermes_root().unwrap(), PathBuf::from("/custom/root"));
    }

    #[test]
    fn blank_hermes_home_falls_back_to_default() {
        let r = resolver(&[("HERMES_HOME", "   ")]);
        #[cfg(not(windows))]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/.hermes")
        );
        #[cfg(windows)]
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/AppData/Local/hermes")
        );
    }

    #[test]
    fn tilde_expands_once() {
        let r = resolver(&[("HERMES_HOME", "~/myhermes")]);
        assert_eq!(
            r.hermes_home().unwrap(),
            PathBuf::from("/home/tester/myhermes")
        );
        let r = resolver(&[("HERMES_HOME", "~")]);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/home/tester"));
        // A second ~ is data, not expanded again.
        assert_eq!(r.expand("~/~/x"), PathBuf::from("/home/tester/~/x"));
    }

    #[test]
    fn var_refs_expand_from_injected_env() {
        let r = resolver(&[("HERMES_HOME", "$BASE/hermes"), ("BASE", "/srv")]);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/srv/hermes"));
        let r = resolver(&[("HERMES_HOME", "${BASE}/hermes"), ("BASE", "/srv")]);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/srv/hermes"));
        // Undefined variables stay literal, like os.path.expandvars.
        let r = resolver(&[("HERMES_HOME", "$NOPE/hermes")]);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("$NOPE/hermes"));
    }

    #[test]
    fn override_beats_env_and_clears() {
        let mut r = resolver(&[("HERMES_HOME", "/from-env")]);
        r.set_override(Some("/from-override"));
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/from-override"));
        r.set_override(None);
        assert_eq!(r.hermes_home().unwrap(), PathBuf::from("/from-env"));
    }

    #[test]
    fn named_profile_under_custom_root() {
        let r = resolver(&[("HERMES_HOME", "/srv/hermes")]);
        assert_eq!(
            r.profile_home("coder").unwrap(),
            PathBuf::from("/srv/hermes/profiles/coder")
        );
        assert_eq!(
            r.profile_home("default").unwrap(),
            PathBuf::from("/srv/hermes")
        );
    }

    #[test]
    fn named_profile_resolves_root_from_profile_env() {
        // HERMES_HOME=<root>/profiles/x roots at <root>.
        let r = resolver(&[("HERMES_HOME", "/srv/hermes/profiles/x")]);
        assert_eq!(r.hermes_root().unwrap(), PathBuf::from("/srv/hermes"));
        assert_eq!(
            r.profile_home("y").unwrap(),
            PathBuf::from("/srv/hermes/profiles/y")
        );
    }

    #[test]
    fn owned_path_helpers() {
        let r = resolver(&[("HERMES_HOME", "/srv/hermes")]);
        assert_eq!(
            r.profile_state_db("coder").unwrap(),
            PathBuf::from("/srv/hermes/profiles/coder/state.db")
        );
        assert_eq!(
            r.profile_state_db("default").unwrap(),
            PathBuf::from("/srv/hermes/state.db")
        );
        assert_eq!(
            r.logs_dir("coder").unwrap(),
            PathBuf::from("/srv/hermes/profiles/coder/logs")
        );
        assert_eq!(
            r.config_path("coder").unwrap(),
            PathBuf::from("/srv/hermes/profiles/coder/config.yaml")
        );
        assert_eq!(
            r.env_path("coder").unwrap(),
            PathBuf::from("/srv/hermes/profiles/coder/.env")
        );
    }

    #[test]
    fn profile_validation_accepts_and_rejects() {
        for ok in [
            "default",
            "coder",
            "a",
            "9lives",
            "my-profile_2",
            "x".repeat(64).as_str(),
        ] {
            assert!(validate_profile_name(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            ".hidden",
            "..",
            "../evil",
            "a/b",
            "a\\b",
            "/abs",
            "Coder",
            "has space",
            "dot.name",
            "-lead",
            "_lead",
            "x".repeat(65).as_str(),
        ] {
            assert!(validate_profile_name(bad).is_err(), "{bad}");
        }
        let r = resolver(&[]);
        assert!(r.profile_home("../evil").is_err());
    }

    #[test]
    fn ensure_profile_home_creates_only_on_temp_path() {
        let uniq = format!(
            "hermes-home-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(uniq);
        let root_s = root.to_string_lossy().into_owned();
        let r = resolver(&[("HERMES_HOME", root_s.as_str())]);
        let made = r.ensure_profile_home("coder").unwrap();
        assert!(made.is_dir());
        assert_eq!(made, root.join("profiles").join("coder"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
