//! Windows Service Control Manager registration — the only
//! module in this crate that is `cfg(windows)`-gated and the only
//! consumer of the `windows` crate (target-gated dependency, so
//! Linux builds never compile it).
//!
//! The pure part of the Windows surface (definition struct and
//! launcher renderer) lives in [`crate::units`] and is tested on
//! every platform. This module only performs the SCM calls.
//!
//! Note: this module is not compiled on the Linux development
//! host; it is written against the long-stable `windows` 0.101
//! `Win32::System::Services` surface (`OpenSCManagerW`,
//! `CreateServiceW`, `CloseServiceHandle`).

use crate::error::{InstallerError, InstallerResult};
use crate::units::{WindowsServiceDefinition, WindowsStartMode};
use windows::Win32::System::Services::{
    CloseServiceHandle, CreateServiceW, OpenSCManagerW, SC_MANAGER_CREATE_SERVICE,
    SERVICE_ALL_ACCESS, SERVICE_AUTO_START, SERVICE_DEMAND_START, SERVICE_DISABLED,
    SERVICE_ERROR_NORMAL, SERVICE_START_TYPE, SERVICE_WIN32_OWN_PROCESS,
};
use windows::core::{HSTRING, PCWSTR};

fn wide(s: &str) -> (HSTRING, PCWSTR) {
    let h = HSTRING::from(s);
    let p = PCWSTR::from_raw(h.as_ptr());
    (h, p)
}

fn start_type(mode: WindowsStartMode) -> SERVICE_START_TYPE {
    match mode {
        WindowsStartMode::Auto => SERVICE_AUTO_START,
        WindowsStartMode::Manual => SERVICE_DEMAND_START,
        WindowsStartMode::Disabled => SERVICE_DISABLED,
    }
}

/// Create the Windows service described by `def`, pointing
/// ImagePath at the launcher `.cmd`. Requires administrator
/// rights in practice (SCM open with create rights); failures
/// surface as [`InstallerError::Windows`]. If the service already
/// exists, `CreateServiceW` fails and the caller sees that error
/// (delete-then-recreate or update config is the caller's flow).
pub fn create_service(def: &WindowsServiceDefinition) -> InstallerResult<()> {
    def.validate()?;
    let err = |e: windows::core::Error| {
        InstallerError::Windows(format!("service {}: {e}", def.service_name))
    };
    unsafe {
        let scm = OpenSCManagerW(PCWSTR::null(), PCWSTR::null(), SC_MANAGER_CREATE_SERVICE)
            .map_err(err)?;
        let (_name_h, name) = wide(&def.service_name);
        let (_display_h, display) = wide(&def.display_name);
        // ImagePath: quoted launcher path (keeps spaces intact).
        let binary = format!("\"{}\"", def.launcher_path.display());
        let (_binary_h, binary_pc) = wide(&binary);
        // Dependencies: double-null-terminated wide list.
        let (_deps_h, deps_pc) = if def.depends_on.is_empty() {
            (HSTRING::new(), PCWSTR::null())
        } else {
            let mut flat = String::new();
            for dep in &def.depends_on {
                flat.push_str(dep);
                flat.push('\0');
            }
            flat.push('\0');
            wide(&flat)
        };
        let result = CreateServiceW(
            scm,
            name,
            display,
            SERVICE_ALL_ACCESS,
            SERVICE_WIN32_OWN_PROCESS,
            start_type(def.start_mode),
            SERVICE_ERROR_NORMAL,
            binary_pc,
            PCWSTR::null(),
            None,
            deps_pc,
            PCWSTR::null(),
            PCWSTR::null(),
        );
        let _ = CloseServiceHandle(scm);
        match result {
            Ok(handle) => {
                let _ = CloseServiceHandle(handle);
                Ok(())
            }
            Err(e) => Err(err(e)),
        }
    }
}
