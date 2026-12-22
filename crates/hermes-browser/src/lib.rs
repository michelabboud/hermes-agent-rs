//! Hermes browser + computer-use (Wave 4, W4-A).
//!
//! Browser side: a CDP supervisor that launches Chromium with
//! `--remote-debugging-port=0` and discovers the endpoint from the
//! `DevToolsActivePort` file inside a vault-confined user-data dir,
//! an in-process janitor for owned children, and a pure IMDS/SSRF
//! navigation guard. Computer-use side: a line-delimited JSON
//! (JSONL) request/response channel for screenshot / click / type /
//! key over generic `Read + Write` streams.
//!
//! Hard constraints honoured here:
//!
//! * **No database.** This crate opens no DB file. The [`vault`]
//!   refuses profile paths naming another component's database
//!   (`state.db`, `credentials.db`, `cron.db`, `metrics.db`) and any
//!   path outside the caller-provided home. Home resolution itself
//!   stays with the caller (`hermes-home` in the merged tree); tests
//!   use throwaway tempdirs.
//! * **No ports.** Nothing in this crate binds a socket. Chromium's
//!   debugging port comes from the kernel/Chromium assignment under
//!   port `0`, reported via DevToolsActivePort; permanent
//!   `PORT_GATEWAY`-style ports belong to other components.
//! * **Fixed argv.** Launch arguments are built from typed spec
//!   fields only — there is no raw-cmdline passthrough.
//! * **Owned pids only.** Children are signalled exclusively through
//!   owned [`ChildHandle`]s (SIGTERM → grace → SIGKILL → reap);
//!   never by name pattern.
//!
//! Dependencies: `chromiumoxide` 0.9.1 (pre-1.0, plan-flagged) behind
//! the `live` feature (default off — see [`live`]); `image` 0.25.10
//! (PNG/JPEG only) for screenshot thumbnails. Both pinned to the
//! latest stable verified on the crates.io index at implementation
//! time (matching `docs/06-rust-swarm-port-plan.md` Wave 4).
//!
//! Honest seams / subsets (also listed in the package report's
//! unresolved): the live CDP session surface beyond
//! [`live::connect`] is partially ported — the raw-CDP client
//! ([`cdp_client`], feature `cdp`) drives navigation/evaluate/text/
//! screenshot/click/fill over an existing endpoint, but dialogs,
//! console streaming, cookies and tab management are not; the
//! supervisor stops at endpoint discovery + lifecycle; the
//! janitor is in-process only (no cross-process launch-record reap);
//! the SSRF guard is DNS-free (rebinding/pinning is connect-side
//! future work) and does not include Python's secret-in-URL check;
//! the CUA channel covers screenshot/click/type/key of the wider
//! Python computer-use schema; screenshot annotation (SOM grid
//! overlay) and dedupe live driver-side and are not ported.

#[cfg(feature = "cdp")]
pub mod cdp_client;
#[cfg(feature = "cdp")]
pub mod cdp_session;
pub mod credential_vault;
pub mod cua;
pub mod error;
pub mod image_meta;
pub mod janitor;
#[cfg(feature = "live")]
pub mod live;
pub mod ssrf;
pub mod supervisor;
pub mod vault;

#[cfg(feature = "cdp")]
pub use cdp_client::{CdpClient, CdpClientError};
#[cfg(feature = "cdp")]
pub use cdp_session::{CdpEvent, CdpEventReceiver, CdpSession};
pub use credential_vault::{
    CredentialVaultBackend, CredentialVaultError, LoginIdentifier, VaultItemMeta, VaultKind,
    VaultSecret, normalize_origin,
};
pub use cua::{
    ALLOWED_MODIFIERS, ActionResult, CaptureMode, ClickParams, CuaAction, CuaChannel, CuaError,
    CuaErrorBody, CuaRequest, CuaResult, ElementInfo, KeyParams, MAX_LINE_BYTES, MouseButton,
    ScreenshotParams, ScreenshotResult, TypeParams, serve, validate_action,
};
pub use error::{ReapOutcome, SupervisorError};
pub use image_meta::{ImageMetaError, decode_rgba, image_dimensions, thumbnail_png};
pub use janitor::{Janitor, ReapReport};
pub use ssrf::{SsrfError, SsrfPolicy, check_url, is_allowed};
pub use supervisor::{
    BASE_FLAGS, CdpEndpoint, ChildHandle, DEFAULT_GRACE, DEFAULT_LAUNCH_TIMEOUT, LaunchSpec,
    Launcher, POLL_INTERVAL, StdChildHandle, StdLauncher, Supervisor, build_argv,
    parse_devtools_active_port, read_devtools_port,
};
pub use vault::{
    CHROMIUM_LOG, DEVTOOLS_FILE, FOREIGN_DB_NAMES, ProfileVault, VaultError, normalize_lexical,
    validate_segment,
};
