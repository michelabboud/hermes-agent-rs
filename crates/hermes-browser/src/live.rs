//! Live chromiumoxide path (feature `live`, default off).
//!
//! Two seams:
//!
//! * [`ChromiumoxideLauncher`] implements [`Launcher`] by building a
//!   chromiumoxide `BrowserConfig` from the typed [`LaunchSpec`]
//!   (executable, user-data dir, port **0**, headless mode,
//!   incognito) and spawning through `BrowserConfig::launch()`,
//!   wrapping the inner tokio child in a local [`ChildHandle`]. The
//!   supervisor's DevToolsActivePort discovery, timeout and reap
//!   logic are identical to the std path — only the spawn differs.
//!   Note chromiumoxide merges its own fixed `DEFAULT_ARGS` (still a
//!   fixed list; no caller passthrough exists on either path).
//! * [`connect`] attaches a chromiumoxide `Browser` to a discovered
//!   [`CdpEndpoint`] over its websocket URL — the actual CDP session
//!   the rest of a future browser tool would drive.
//!
//! chromiumoxide 0.9.1 is pre-1.0 (plan-flagged): its `Browser` /
//! `Handler` types may churn. Nothing outside this module names them.
//! The default build links no chromiumoxide at all; tests for this
//! module only construct configs (no live Chromium required).

use chromiumoxide::error::CdpError;
use chromiumoxide::{Browser, BrowserConfig, Handler};

use crate::error::SupervisorError;
use crate::supervisor::{CdpEndpoint, ChildHandle, LaunchSpec, Launcher};

/// Build the chromiumoxide config for `spec`. Pure mapping; the
/// remote-debugging port is pinned to 0 (Chromium assigns, the
/// DevTools file reports).
pub fn build_browser_config(spec: &LaunchSpec) -> Result<BrowserConfig, SupervisorError> {
    let mut builder = BrowserConfig::builder()
        .chrome_executable(spec.executable.clone())
        .user_data_dir(spec.user_data_dir.clone())
        .port(0);
    builder = if spec.headed {
        builder.with_head()
    } else {
        builder.new_headless_mode()
    };
    if spec.incognito {
        builder = builder.incognito();
    }
    builder
        .build()
        .map_err(|e| SupervisorError::InvalidSpec(format!("chromiumoxide config: {e}")))
}

/// [`Launcher`] spawning through chromiumoxide's config launch.
#[derive(Debug, Default)]
pub struct ChromiumoxideLauncher;

/// [`ChildHandle`] over chromiumoxide's tokio-process child.
/// `try_wait`/`start_kill` are synchronous in tokio; `wait` polls
/// `try_wait` (the child is always already terminating when reap
/// paths call it, exactly as with `std::process::Child::wait`).
struct TokioChildHandle {
    child: tokio::process::Child,
    pid: u32,
}

impl TokioChildHandle {
    fn new(child: tokio::process::Child) -> Self {
        let pid = child.id().unwrap_or(0);
        Self { child, pid }
    }
}

impl ChildHandle for TokioChildHandle {
    fn pid(&self) -> u32 {
        self.pid
    }

    fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError> {
        self.child
            .try_wait()
            .map(|opt| opt.map(|s| s.code().unwrap_or(-1)))
            .map_err(|e| SupervisorError::Wait(format!("try_wait failed: {e}")))
    }

    fn terminate(&mut self) -> Result<(), SupervisorError> {
        #[cfg(unix)]
        {
            crate::supervisor::signal_owned_pid(self.pid, true)
        }
        #[cfg(not(unix))]
        {
            self.child
                .start_kill()
                .map_err(|e| SupervisorError::Wait(format!("start_kill failed: {e}")))
        }
    }

    fn kill(&mut self) -> Result<(), SupervisorError> {
        #[cfg(unix)]
        {
            crate::supervisor::signal_owned_pid(self.pid, false)
        }
        #[cfg(not(unix))]
        {
            self.child
                .start_kill()
                .map_err(|e| SupervisorError::Wait(format!("start_kill failed: {e}")))
        }
    }

    fn wait(&mut self) -> Result<i32, SupervisorError> {
        loop {
            if let Some(code) = self.try_wait()? {
                return Ok(code);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

impl Launcher for ChromiumoxideLauncher {
    fn spawn(
        &self,
        spec: &LaunchSpec,
        _argv: &[String],
    ) -> Result<Box<dyn ChildHandle>, SupervisorError> {
        let config = build_browser_config(spec)?;
        let child = config
            .launch()
            .map_err(|e| SupervisorError::Spawn(format!("chromiumoxide launch failed: {e}")))?;
        Ok(Box::new(TokioChildHandle::new(child.into_inner())))
    }
}

/// Attach to a running Chromium at `endpoint` (spawned earlier by a
/// supervisor, std or chromiumoxide path). The caller drives the
/// returned [`Handler`] stream (tokio task) as with any
/// chromiumoxide browser.
pub async fn connect(endpoint: &CdpEndpoint) -> Result<(Browser, Handler), CdpError> {
    Browser::connect(endpoint.ws_url()).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_builds_for_headless_and_headed_specs() {
        let tmp = tempfile::tempdir().unwrap();
        let headless = LaunchSpec::new("/fake/chromium", tmp.path()).unwrap();
        assert!(build_browser_config(&headless).is_ok());
        let headed = LaunchSpec::new("/fake/chromium", tmp.path())
            .unwrap()
            .headed(true)
            .incognito(true);
        assert!(build_browser_config(&headed).is_ok());
    }
}
