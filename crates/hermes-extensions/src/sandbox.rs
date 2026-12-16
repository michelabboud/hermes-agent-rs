//! Wasm plugin sandbox over wasmtime 51 (latest stable; the 52 line is a
//! prerelease and is not used).
//!
//! A plugin is caller-supplied wasm bytes (module or component bytes are
//! accepted verbatim; this wave instantiates core modules — component
//! support is recorded as a gap). Guarantees:
//!
//! - **Fuel**: every instantiation gets a fuel budget
//!   ([`SandboxConfig::fuel`]); exhaustion is a typed
//!   [`TrapKind::OutOfFuel`] trap, never a hang.
//! - **Memory**: a store limiter caps total linear-memory bytes
//!   ([`SandboxConfig::max_memory_bytes`]); growth past it traps as
//!   [`TrapKind::MemoryLimit`].
//! - **Host allowlist**: the linker defines only host functions named in
//!   [`SandboxConfig::host_functions`]. The one host function this crate
//!   ships is `hermes::log(i32)`. There are no filesystem or network host
//!   functions at all, so nothing to allowlist beyond that. A module whose
//!   imports are not covered fails with [`ExtensionError::HostDenied`]
//!   before instantiation.
//! - **Manifest containment**: [`parse_manifest`] resolves the plugin
//!   entry strictly inside the plugin root (lexical `..` rejection plus
//!   canonical-path containment, so symlinks escaping the root fail too).
//!
//! Python plugins keep working during migration through the sidecar seam
//! in [`crate::sidecar`]; this sandbox is the Rust-native path.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use wasmtime::{
    Config, Engine, Instance, Linker, Module, Store, StoreLimits, StoreLimitsBuilder, Val,
};

use crate::error::{ExtensionError, Result, TrapKind};

/// The single host function namespace this crate provides.
pub const HOST_MODULE: &str = "hermes";
/// The single provided host function: `log(value: i32)`, recorded in order.
pub const HOST_LOG: &str = "hermes::log";

/// Limits and allowlist for one sandbox load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxConfig {
    /// Instruction fuel per instantiation.
    pub fuel: u64,
    /// Maximum total linear-memory bytes (all memories combined).
    pub max_memory_bytes: usize,
    /// Host functions the linker may define, as `"module::name"` pairs.
    /// Empty (default) means the plugin gets no host functions at all.
    pub host_functions: HashSet<String>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            fuel: 1_000_000,
            max_memory_bytes: 16 * 1024 * 1024,
            host_functions: HashSet::new(),
        }
    }
}

/// Mutable host-visible state handed to host functions.
#[derive(Debug, Default)]
pub struct SandboxState {
    /// Values passed to `hermes::log`, in call order.
    pub logs: Vec<i32>,
    /// Resource limits applied through `Store::limiter`.
    limits: StoreLimits,
}

/// A compiled plugin module plus its limits, ready to instantiate.
pub struct Sandbox {
    engine: Engine,
    module: Module,
    config: SandboxConfig,
}

impl Sandbox {
    /// Compile wasm `bytes` (or wat text, via wasmtime's `wat` feature)
    /// under `config`. Compile failures are typed
    /// [`ExtensionError::SandboxLoad`]s; malformed bytes never panic.
    pub fn load(wasm_bytes: &[u8], config: SandboxConfig) -> Result<Self> {
        let mut engine_config = Config::new();
        engine_config.consume_fuel(true);
        let engine = Engine::new(&engine_config)
            .map_err(|e| ExtensionError::SandboxLoad(format!("engine: {e}")))?;
        let module = Module::new(&engine, wasm_bytes)
            .map_err(|e| ExtensionError::SandboxLoad(format!("compile: {e}")))?;
        // Host-allowlist pre-check: every import must be covered.
        for import in module.imports() {
            let key = format!("{}::{}", import.module(), import.name());
            if import.ty().func().is_none() {
                return Err(ExtensionError::HostDenied(format!(
                    "plugin imports non-function {key}; only allowlisted functions are provided"
                )));
            }
            if !config.host_functions.contains(&key) {
                return Err(ExtensionError::HostDenied(format!(
                    "plugin imports {key} which is not in the host allowlist"
                )));
            }
        }
        Ok(Self {
            engine,
            module,
            config,
        })
    }

    /// Load a plugin from a caller-owned path (bytes are read, the path
    /// itself is the caller's responsibility — see [`parse_manifest`] for
    /// containment-checked resolution).
    pub fn load_from_path(path: &Path, config: SandboxConfig) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| ExtensionError::SandboxLoad(format!("read {}: {e}", path.display())))?;
        Self::load(&bytes, config)
    }

    /// Instantiate with a fresh store (fuel + memory limit applied) and a
    /// linker exposing only allowlisted host functions.
    pub fn instantiate(&self) -> Result<RunningSandbox> {
        let mut linker = Linker::new(&self.engine);
        if self.config.host_functions.contains(HOST_LOG) {
            linker
                .func_wrap(
                    HOST_MODULE,
                    "log",
                    |mut caller: wasmtime::Caller<'_, SandboxState>, value: i32| {
                        caller.data_mut().logs.push(value);
                    },
                )
                .map_err(|e| ExtensionError::SandboxLoad(format!("linker: {e}")))?;
        }
        let mut store = Store::new(&self.engine, SandboxState::default());
        store.data_mut().limits = StoreLimitsBuilder::new()
            .memory_size(self.config.max_memory_bytes)
            .trap_on_grow_failure(true)
            .build();
        store.limiter(|state: &mut SandboxState| &mut state.limits);
        store
            .set_fuel(self.config.fuel)
            .map_err(|e| ExtensionError::SandboxLoad(format!("fuel: {e}")))?;
        let instance = linker
            .instantiate(&mut store, &self.module)
            .map_err(|e| classify_error(&e))?;
        Ok(RunningSandbox { store, instance })
    }
}

/// A live plugin instance. Calls are synchronous CPU work under fuel.
pub struct RunningSandbox {
    store: Store<SandboxState>,
    instance: Instance,
}

impl RunningSandbox {
    /// Host state (e.g. recorded `hermes::log` values).
    pub fn state(&self) -> &SandboxState {
        self.store.data()
    }

    /// Call an `(i32) -> i32` export.
    pub fn call_i32(&mut self, export: &str, arg: i32) -> Result<i32> {
        let results = self.call(export, &[Val::I32(arg)])?;
        match results.first() {
            Some(Val::I32(v)) => Ok(*v),
            other => Err(ExtensionError::SandboxLoad(format!(
                "export {export} returned {other:?}, expected i32"
            ))),
        }
    }

    /// Call an `(i32) -> ()` export.
    pub fn call_i32_unit(&mut self, export: &str, arg: i32) -> Result<()> {
        self.call(export, &[Val::I32(arg)])?;
        Ok(())
    }

    /// Call a `() -> ()` export.
    pub fn call_unit(&mut self, export: &str) -> Result<()> {
        self.call(export, &[])?;
        Ok(())
    }

    fn call(&mut self, export: &str, args: &[Val]) -> Result<Vec<Val>> {
        let func = self
            .instance
            .get_func(&mut self.store, export)
            .ok_or_else(|| ExtensionError::NotFound {
                kind: "export",
                id: export.to_string(),
            })?;
        let mut results = vec![Val::I32(0); func.ty(&self.store).results().len()];
        func.call(&mut self.store, args, &mut results)
            .map_err(|e| classify_error(&e))?;
        Ok(results)
    }
}

/// Classify a wasmtime failure into a typed trap (or host denial for
/// import errors) by the runtime's message wording. wasmtime 51's own
/// `Error` type carries the trap text in its Display/Debug chain.
fn classify_error(err: &wasmtime::Error) -> ExtensionError {
    let display = format!("{err}");
    let debug = format!("{err:?}");
    let haystack = format!("{display} {debug}").to_lowercase();
    if haystack.contains("unknown import") {
        return ExtensionError::HostDenied(display);
    }
    let message = if display.trim().is_empty() {
        debug
    } else {
        display
    };
    ExtensionError::SandboxTrap {
        kind: trap_kind_from_text(&haystack),
        message,
    }
}

fn trap_kind_from_text(text: &str) -> TrapKind {
    let lower = text.to_lowercase();
    if lower.contains("fuel") {
        TrapKind::OutOfFuel
    } else if lower.contains("out of bounds memory")
        || lower.contains("memory")
        || lower.contains("allocation")
    {
        TrapKind::MemoryLimit
    } else if lower.contains("unreachable") {
        TrapKind::Unreachable
    } else if lower.contains("stack") {
        TrapKind::StackOverflow
    } else {
        TrapKind::Other
    }
}

/// Raw manifest JSON shape (subset of Python `plugin.yaml`/`plugin.json`
/// v2 fields this host needs; unknown fields are ignored, matching
/// Python's forward-compatible stance).
#[derive(Debug, Deserialize)]
struct RawManifest {
    name: String,
    #[serde(default = "default_version")]
    version: String,
    entry: String,
    #[serde(default)]
    description: String,
}

fn default_version() -> String {
    "0.0.0".to_string()
}

/// A validated plugin manifest with its contained entry path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginManifest {
    /// Plugin slug name.
    pub name: String,
    /// Declared version string (validated shape only).
    pub version: String,
    /// Human description (may be empty).
    pub description: String,
    /// Resolved entry path, guaranteed inside the plugin root.
    pub entry_path: PathBuf,
}

/// Parse and validate a plugin manifest against a plugin root directory.
///
/// Rejects (typed errors, never panics): malformed JSON, bad slugs,
/// absolute entries, `..` traversal, and entries whose canonical path
/// escapes the canonical root (symlink escape). Python parity:
/// `plugins/plugin_loader.py` containment + manifest v2 validation
/// (warn-and-skip there; fail-closed here because this host loads code).
pub fn parse_manifest(manifest_json: &[u8], plugin_root: &Path) -> Result<PluginManifest> {
    let raw: RawManifest = serde_json::from_slice(manifest_json)
        .map_err(|e| ExtensionError::InvalidSpec(format!("malformed plugin manifest: {e}")))?;
    validate_slug(&raw.name)?;
    validate_version(&raw.version)?;
    let entry = resolve_contained(plugin_root, &raw.entry)?;
    Ok(PluginManifest {
        name: raw.name,
        version: raw.version,
        description: raw.description,
        entry_path: entry,
    })
}

fn validate_slug(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_' | '.'))
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    if !ok {
        return Err(ExtensionError::InvalidSpec(format!(
            "plugin name {name:?} is not a valid slug"
        )));
    }
    Ok(())
}

fn validate_version(version: &str) -> Result<()> {
    let ok = !version.is_empty()
        && version.len() <= 64
        && version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+'));
    if !ok {
        return Err(ExtensionError::InvalidSpec(format!(
            "plugin version {version:?} is not a valid version string"
        )));
    }
    Ok(())
}

fn resolve_contained(root: &Path, entry: &str) -> Result<PathBuf> {
    let entry_path = Path::new(entry);
    if entry_path.is_absolute() {
        return Err(ExtensionError::ManifestEscape(format!(
            "plugin entry {entry:?} must be relative to the plugin root"
        )));
    }
    for component in entry_path.components() {
        match component {
            Component::Normal(_) => {}
            Component::CurDir => {}
            other => {
                return Err(ExtensionError::ManifestEscape(format!(
                    "plugin entry {entry:?} contains forbidden component {other:?}"
                )));
            }
        }
    }
    let joined = root.join(entry_path);
    // Canonical containment when both sides exist (symlink escape check);
    // lexical containment otherwise (root itself may be a tempdir).
    if let (Ok(canon_root), Ok(canon_entry)) = (root.canonicalize(), joined.canonicalize()) {
        if !canon_entry.starts_with(&canon_root) {
            return Err(ExtensionError::ManifestEscape(format!(
                "plugin entry {entry:?} resolves outside the plugin root"
            )));
        }
        return Ok(canon_entry);
    }
    Ok(joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wat_bytes(text: &str) -> Vec<u8> {
        wat::parse_str(text).expect("test wat must parse")
    }

    const INC_MODULE: &str = r#"
        (module
          (func (export "inc") (param i32) (result i32)
            local.get 0
            i32.const 1
            i32.add))"#;

    const LOG_MODULE: &str = r#"
        (module
          (import "hermes" "log" (func $log (param i32)))
          (func (export "twice") (param i32)
            local.get 0
            call $log
            local.get 0
            call $log))"#;

    const SPIN_MODULE: &str = r#"
        (module
          (func (export "spin")
            (loop (br 0))))"#;

    const GROW_MODULE: &str = r#"
        (module
          (memory (export "mem") 1)
          (func (export "grow")
            (loop
              (memory.grow (i32.const 1))
              drop
              (br 0))))"#;

    const TRAP_MODULE: &str = r#"
        (module
          (func (export "boom")
            unreachable))"#;

    const FS_IMPORT_MODULE: &str = r#"
        (module
          (import "env" "fs_write" (func $write (param i32 i32)))
          (func (export "run") (param i32)
            local.get 0
            i32.const 0
            call $write))"#;

    #[test]
    fn runs_pure_module_and_unknown_export_is_typed() {
        let sandbox =
            Sandbox::load(&wat_bytes(INC_MODULE), SandboxConfig::default()).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        assert_eq!(running.call_i32("inc", 41).expect("call"), 42);
        let err = running.call_i32("missing", 1).expect_err("no such export");
        assert!(matches!(
            err,
            ExtensionError::NotFound { kind: "export", .. }
        ));
    }

    #[test]
    fn host_log_allowed_only_when_allowlisted() {
        // Without allowlist: load must deny the hermes::log import.
        let denied = Sandbox::load(&wat_bytes(LOG_MODULE), SandboxConfig::default());
        assert!(matches!(denied, Err(ExtensionError::HostDenied(_))));

        let mut config = SandboxConfig::default();
        config.host_functions.insert(HOST_LOG.to_string());
        let sandbox = Sandbox::load(&wat_bytes(LOG_MODULE), config).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        running.call_i32_unit("twice", 7).expect("call");
        assert_eq!(running.state().logs, vec![7, 7]);
    }

    #[test]
    fn filesystem_import_is_denied_even_when_other_hosts_allowed() {
        let mut config = SandboxConfig::default();
        config.host_functions.insert(HOST_LOG.to_string());
        let err = Sandbox::load(&wat_bytes(FS_IMPORT_MODULE), config)
            .err()
            .expect("fs import must be denied");
        match err {
            ExtensionError::HostDenied(msg) => {
                assert!(msg.contains("env::fs_write"), "msg: {msg}");
            }
            other => panic!("expected HostDenied, got {other:?}"),
        }
    }

    #[test]
    fn fuel_exhaustion_is_typed_out_of_fuel() {
        let config = SandboxConfig {
            fuel: 1_000,
            ..Default::default()
        };
        let sandbox = Sandbox::load(&wat_bytes(SPIN_MODULE), config).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        let err = running
            .call_unit("spin")
            .expect_err("spin must run out of fuel");
        match err {
            ExtensionError::SandboxTrap {
                kind: TrapKind::OutOfFuel,
                ..
            } => {}
            other => panic!("expected OutOfFuel trap, got {other:?}"),
        }
    }

    #[test]
    fn memory_limit_traps_on_growth() {
        let config = SandboxConfig {
            fuel: 10_000_000,
            max_memory_bytes: 2 * 64 * 1024, // two pages
            ..Default::default()
        };
        let sandbox = Sandbox::load(&wat_bytes(GROW_MODULE), config).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        let err = running.call_unit("grow").expect_err("grow must hit limit");
        match err {
            ExtensionError::SandboxTrap {
                kind: TrapKind::MemoryLimit,
                ..
            } => {}
            other => panic!("expected MemoryLimit trap, got {other:?}"),
        }
    }

    #[test]
    fn unreachable_is_typed_trap() {
        let sandbox =
            Sandbox::load(&wat_bytes(TRAP_MODULE), SandboxConfig::default()).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        let err = running.call_unit("boom").expect_err("boom must trap");
        match err {
            ExtensionError::SandboxTrap {
                kind: TrapKind::Unreachable,
                ..
            } => {}
            other => panic!("expected Unreachable trap, got {other:?}"),
        }
    }

    #[test]
    fn malformed_bytes_are_typed_load_errors_not_panics() {
        let err = Sandbox::load(b"this is not wasm", SandboxConfig::default())
            .err()
            .expect("must fail");
        assert!(matches!(err, ExtensionError::SandboxLoad(_)));
        let err = Sandbox::load(&[], SandboxConfig::default())
            .err()
            .expect("empty must fail");
        assert!(matches!(err, ExtensionError::SandboxLoad(_)));
    }

    #[test]
    fn load_from_path_reads_caller_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("plugin.wasm");
        std::fs::write(&path, wat_bytes(INC_MODULE)).expect("write fixture");
        let sandbox = Sandbox::load_from_path(&path, SandboxConfig::default()).expect("load");
        let mut running = sandbox.instantiate().expect("instantiate");
        assert_eq!(running.call_i32("inc", 1).expect("call"), 2);
        let missing =
            Sandbox::load_from_path(&dir.path().join("nope.wasm"), SandboxConfig::default());
        assert!(matches!(missing, Err(ExtensionError::SandboxLoad(_))));
    }

    fn manifest_json(name: &str, entry: &str) -> Vec<u8> {
        format!(r#"{{"name": "{name}", "version": "1.2.3", "entry": "{entry}"}}"#).into_bytes()
    }

    #[test]
    fn manifest_happy_path_inside_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("plugin.wasm"), b"wasm").expect("write");
        let manifest = parse_manifest(&manifest_json("demo-plugin", "plugin.wasm"), dir.path())
            .expect("valid manifest");
        assert_eq!(manifest.name, "demo-plugin");
        assert!(manifest.entry_path.ends_with("plugin.wasm"));
        assert!(
            manifest
                .entry_path
                .starts_with(dir.path().canonicalize().expect("canon root"))
        );
    }

    #[test]
    fn manifest_rejects_traversal_absolute_and_bad_slugs() {
        let dir = tempfile::tempdir().expect("tempdir");
        for entry in [
            "../escape.wasm",
            "sub/../../escape.wasm",
            "/etc/passwd",
            "a/../../b",
        ] {
            let err = parse_manifest(&manifest_json("demo", entry), dir.path())
                .expect_err("escape must fail");
            assert!(
                matches!(err, ExtensionError::ManifestEscape(_)),
                "entry {entry}: {err:?}"
            );
        }
        let bad_slug = parse_manifest(&manifest_json("Bad Name!", "plugin.wasm"), dir.path());
        assert!(matches!(bad_slug, Err(ExtensionError::InvalidSpec(_))));
        let malformed = parse_manifest(b"{not json", dir.path());
        assert!(matches!(malformed, Err(ExtensionError::InvalidSpec(_))));
        let missing_entry = parse_manifest(
            r#"{"name": "demo", "version": "1.0.0"}"#.as_bytes(),
            dir.path(),
        );
        assert!(matches!(missing_entry, Err(ExtensionError::InvalidSpec(_))));
    }

    #[cfg(unix)]
    #[test]
    fn manifest_rejects_symlink_escape() {
        let root = tempfile::tempdir().expect("root");
        let outside = tempfile::tempdir().expect("outside");
        let secret = outside.path().join("secret.wasm");
        std::fs::write(&secret, b"secret").expect("write secret");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret, root.path().join("link.wasm")).expect("symlink");
        #[cfg(unix)]
        {
            let err = parse_manifest(&manifest_json("demo", "link.wasm"), root.path())
                .expect_err("symlink escape must fail");
            assert!(matches!(err, ExtensionError::ManifestEscape(_)), "{err:?}");
        }
    }
}
