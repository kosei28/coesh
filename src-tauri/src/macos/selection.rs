use crate::config::InputConfig;

/// Detect currently selected text in the active macOS input field.
///
/// Strategy:
/// 1. Fast, zero-flicker Accessibility query (`kAXFocusedUIElementAttribute` -> `kAXSelectedTextAttribute`).
/// 2. Optional safe clipboard fallback (`Cmd+C` with `changeCount` verification + immediate restore)
///    for apps like Chrome/Electron/WebViews that don't expose `AXSelectedText` cleanly.
pub fn get_selected_text(input_cfg: &InputConfig) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        if let Some(ax_text) = imp::get_selected_text_via_ax() {
            if !ax_text.trim().is_empty() {
                return Some(ax_text);
            }
        }
        if input_cfg.clipboard_fallback_for_selection {
            return imp::get_selected_text_via_clipboard();
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = input_cfg;
        None
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use crate::macos::paste::{
        get_pasteboard_change_count, read_pasteboard_string, send_cmd_key, write_pasteboard_string,
    };
    use std::ffi::c_void;
    use std::time::Duration;

    type AXUIElementRef = *mut c_void;
    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFIndex = isize;
    type AXError = i32;

    const K_AX_ERROR_SUCCESS: AXError = 0;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    // macOS virtual keycode for ANSI 'C'
    const KEYCODE_C: u16 = 8;

    unsafe extern "C" {
        fn AXUIElementCreateSystemWide() -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn CFStringCreateWithCString(
            alloc: CFAllocatorRef,
            c_str: *const i8,
            encoding: u32,
        ) -> CFStringRef;
        fn CFStringGetTypeID() -> usize;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
        fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: u32) -> CFIndex;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut i8,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> bool;
        fn CFRelease(cf: CFTypeRef);
    }

    fn make_cf_string(s: &str) -> CFStringRef {
        let cstr = std::ffi::CString::new(s).unwrap();
        unsafe { CFStringCreateWithCString(std::ptr::null(), cstr.as_ptr(), K_CF_STRING_ENCODING_UTF8) }
    }

    fn cf_string_to_rust(cf_str: CFStringRef) -> Option<String> {
        if cf_str.is_null() {
            return None;
        }
        unsafe {
            if CFGetTypeID(cf_str) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(cf_str);
            if len == 0 {
                return Some(String::new());
            }
            let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
            let mut buf = vec![0u8; max_size as usize];
            let ok = CFStringGetCString(
                cf_str,
                buf.as_mut_ptr() as *mut i8,
                max_size,
                K_CF_STRING_ENCODING_UTF8,
            );
            if !ok {
                return None;
            }
            let cstr = std::ffi::CStr::from_ptr(buf.as_ptr() as *const i8);
            cstr.to_str().ok().map(|s| s.to_string())
        }
    }

    pub fn get_selected_text_via_ax() -> Option<String> {
        unsafe {
            let system_wide = AXUIElementCreateSystemWide();
            if system_wide.is_null() {
                return None;
            }

            let attr_focused = make_cf_string("AXFocusedUIElement");
            let mut focused_ref: CFTypeRef = std::ptr::null();
            let err = AXUIElementCopyAttributeValue(system_wide, attr_focused, &mut focused_ref);
            CFRelease(attr_focused);
            CFRelease(system_wide);

            if err != K_AX_ERROR_SUCCESS || focused_ref.is_null() {
                return None;
            }

            let attr_selected = make_cf_string("AXSelectedText");
            let mut selected_ref: CFTypeRef = std::ptr::null();
            let err2 = AXUIElementCopyAttributeValue(
                focused_ref as AXUIElementRef,
                attr_selected,
                &mut selected_ref,
            );
            CFRelease(attr_selected);
            CFRelease(focused_ref);

            if err2 != K_AX_ERROR_SUCCESS || selected_ref.is_null() {
                return None;
            }

            let result = cf_string_to_rust(selected_ref);
            CFRelease(selected_ref);
            result
        }
    }

    pub fn get_selected_text_via_clipboard() -> Option<String> {
        let prev_text = read_pasteboard_string();
        let before_count = get_pasteboard_change_count();

        if send_cmd_key(KEYCODE_C).is_err() {
            return None;
        }

        // Wait briefly for the focused app to handle Cmd+C
        let mut copied: Option<String> = None;
        for _ in 0..8 {
            std::thread::sleep(Duration::from_millis(12));
            if get_pasteboard_change_count() != before_count {
                copied = read_pasteboard_string();
                break;
            }
        }

        // Immediately restore previous clipboard contents if changed
        if get_pasteboard_change_count() != before_count {
            if let Some(prev) = prev_text {
                write_pasteboard_string(&prev);
            }
        }

        copied.filter(|s| !s.trim().is_empty())
    }
}
