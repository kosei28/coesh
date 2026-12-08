use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct PermissionStatus {
    pub accessibility: bool,
    pub input_monitoring: bool,
    pub microphone: bool,
}

impl PermissionStatus {
    pub fn all_granted(&self) -> bool {
        self.accessibility && self.input_monitoring && self.microphone
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use block2::RcBlock;
    use objc2::msg_send;
    use objc2::runtime::{AnyClass, Bool};
    use objc2_foundation::NSString;
    use std::ffi::c_void;

    type CFStringRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFIndex = isize;

    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        static kCFBooleanTrue: *const c_void;
        fn CFDictionaryCreate(
            allocator: CFAllocatorRef,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: CFIndex,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CGPreflightListenEventAccess() -> bool;
        fn CGRequestListenEventAccess() -> bool;
    }

    use crate::macos::CFRelease;

    pub fn is_accessibility_trusted() -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    pub fn request_accessibility_prompt() -> bool {
        unsafe {
            let keys = [kAXTrustedCheckOptionPrompt];
            let values = [kCFBooleanTrue];
            let dict = CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                1,
                std::ptr::null(),
                std::ptr::null(),
            );
            let trusted = AXIsProcessTrustedWithOptions(dict);
            if !dict.is_null() {
                CFRelease(dict);
            }
            trusted
        }
    }

    pub fn is_input_monitoring_granted() -> bool {
        unsafe { CGPreflightListenEventAccess() }
    }

    pub fn request_input_monitoring() -> bool {
        unsafe { CGRequestListenEventAccess() }
    }

    fn microphone_auth_status() -> isize {
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            return 0;
        };
        let media_type = NSString::from_str("soun"); // AVMediaTypeAudio
        unsafe { msg_send![cls, authorizationStatusForMediaType: &*media_type] }
    }

    /// `AVAuthorizationStatusAuthorized` == 3.
    pub fn is_microphone_authorized() -> bool {
        microphone_auth_status() == 3
    }

    /// Trigger the native macOS microphone permission dialog only when status is
    /// `NotDetermined (0)`, registering coesh in Privacy & Security → Microphone.
    pub fn request_microphone_if_not_determined() {
        if microphone_auth_status() != 0 {
            return;
        }
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            return;
        };
        let media_type = NSString::from_str("soun");
        let handler = RcBlock::new(|_granted: Bool| {});
        let _: () = unsafe {
            msg_send![cls, requestAccessForMediaType: &*media_type, completionHandler: &*handler]
        };
    }
}

pub fn check_permissions() -> PermissionStatus {
    #[cfg(target_os = "macos")]
    {
        PermissionStatus {
            accessibility: imp::is_accessibility_trusted(),
            input_monitoring: imp::is_input_monitoring_granted(),
            microphone: imp::is_microphone_authorized(),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        PermissionStatus {
            accessibility: true,
            input_monitoring: true,
            microphone: true,
        }
    }
}

/// Request only missing macOS permissions so coesh is automatically registered in
/// System Settings → Privacy & Security lists on startup without opening System Settings windows.
pub fn request_permissions() -> PermissionStatus {
    #[cfg(target_os = "macos")]
    {
        let accessibility = if imp::is_accessibility_trusted() {
            true
        } else {
            imp::request_accessibility_prompt()
        };
        let input_monitoring = if imp::is_input_monitoring_granted() {
            true
        } else {
            imp::request_input_monitoring()
        };
        imp::request_microphone_if_not_determined();
        let microphone = imp::is_microphone_authorized();
        PermissionStatus {
            accessibility,
            input_monitoring,
            microphone,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        PermissionStatus {
            accessibility: true,
            input_monitoring: true,
            microphone: true,
        }
    }
}

/// Open macOS System Settings directly to the requested Privacy & Security pane
/// without triggering additional OS permission popups.
pub fn open_permission_settings(section: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let url = match section {
            "accessibility" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            "input_monitoring" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
            }
            "microphone" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            _ => "x-apple.systempreferences:com.apple.preference.security?Privacy",
        };
        std::process::Command::new("open")
            .arg(url)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = section;
        Ok(())
    }
}
