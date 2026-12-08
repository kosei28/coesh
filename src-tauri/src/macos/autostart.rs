use serde::Serialize;
use std::path::Path;

/// macOS `SMAppService.mainAppService` registration status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchAtLoginStatus {
    Disabled,
    Enabled,
    RequiresApproval,
}

#[cfg(any(target_os = "macos", test))]
fn status_from_raw(raw: isize) -> LaunchAtLoginStatus {
    match raw {
        1 => LaunchAtLoginStatus::Enabled,
        2 => LaunchAtLoginStatus::RequiresApproval,
        _ => LaunchAtLoginStatus::Disabled,
    }
}

#[cfg(any(target_os = "macos", test))]
fn path_is_in_app_bundle(path: &Path) -> bool {
    let s = path.to_string_lossy();
    s.contains(".app/Contents/MacOS/")
}

#[cfg(target_os = "macos")]
fn is_running_from_app_bundle() -> bool {
    std::env::current_exe()
        .map(|p| path_is_in_app_bundle(&p))
        .unwrap_or(false)
}

pub fn get_launch_at_login_status() -> LaunchAtLoginStatus {
    #[cfg(target_os = "macos")]
    {
        imp::get_status()
    }
    #[cfg(not(target_os = "macos"))]
    {
        LaunchAtLoginStatus::Disabled
    }
}

pub fn set_launch_at_login(enabled: bool) -> Result<LaunchAtLoginStatus, String> {
    #[cfg(target_os = "macos")]
    {
        if enabled && !is_running_from_app_bundle() {
            return Err(
                "自動起動は、インストール済みの coesh.app から起動した場合に設定できます。"
                    .to_string(),
            );
        }
        imp::set_enabled(enabled)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = enabled;
        Ok(LaunchAtLoginStatus::Disabled)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{status_from_raw, LaunchAtLoginStatus};
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::NSError;
    use std::ptr::NonNull;
    use tracing::{info, warn};

    fn main_app_service() -> Option<NonNull<AnyObject>> {
        unsafe {
            let cls = class!(SMAppService);
            let svc: *mut AnyObject = msg_send![cls, mainAppService];
            NonNull::new(svc)
        }
    }

    pub fn get_status() -> LaunchAtLoginStatus {
        let Some(svc) = main_app_service() else {
            return LaunchAtLoginStatus::Disabled;
        };
        let raw: isize = unsafe { msg_send![svc.as_ptr(), status] };
        status_from_raw(raw)
    }

    pub fn set_enabled(enabled: bool) -> Result<LaunchAtLoginStatus, String> {
        let svc = main_app_service()
            .ok_or_else(|| "macOS のログイン項目サービスを取得できませんでした。".to_string())?;

        let current = get_status();
        if enabled && current == LaunchAtLoginStatus::Enabled {
            return Ok(current);
        }
        if !enabled && current == LaunchAtLoginStatus::Disabled {
            return Ok(current);
        }

        let res: Result<(), Retained<NSError>> = unsafe {
            if enabled {
                msg_send![svc.as_ptr(), registerAndReturnError: _]
            } else {
                msg_send![svc.as_ptr(), unregisterAndReturnError: _]
            }
        };

        match res {
            Ok(()) => {
                let next = get_status();
                info!(enabled, ?next, "Updated macOS launch-at-login registration");
                Ok(next)
            }
            Err(err) => {
                let msg = err.localizedDescription().to_string();
                warn!(enabled, error = %msg, "Failed to update launch-at-login registration");
                Err(msg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_sm_app_service_raw_status_codes() {
        assert_eq!(status_from_raw(0), LaunchAtLoginStatus::Disabled);
        assert_eq!(status_from_raw(1), LaunchAtLoginStatus::Enabled);
        assert_eq!(status_from_raw(2), LaunchAtLoginStatus::RequiresApproval);
        assert_eq!(status_from_raw(3), LaunchAtLoginStatus::Disabled);
        assert_eq!(status_from_raw(99), LaunchAtLoginStatus::Disabled);
    }

    #[test]
    fn detects_app_bundle_executable_paths() {
        assert!(path_is_in_app_bundle(Path::new(
            "/Applications/coesh.app/Contents/MacOS/coesh"
        )));
        assert!(!path_is_in_app_bundle(Path::new(
            "/Users/dev/coesh/src-tauri/target/debug/coesh"
        )));
    }
}
