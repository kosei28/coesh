use crate::config::InputConfig;

/// Text immediately preceding and following the active caret or selection inside the
/// focused macOS input field (never collected from password / secure text fields).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SurroundingContext {
    pub before: String,
    pub after: String,
}

impl SurroundingContext {
    pub fn is_empty(&self) -> bool {
        self.before.trim().is_empty() && self.after.trim().is_empty()
    }

    pub fn non_empty_parts(&self) -> (Option<String>, Option<String>) {
        (
            (!self.before.trim().is_empty()).then(|| self.before.clone()),
            (!self.after.trim().is_empty()).then(|| self.after.clone()),
        )
    }
}

/// Detect currently selected text in the active macOS input field.
///
/// Strategy:
/// 1. Fast, zero-flicker Accessibility query (`kAXFocusedUIElementAttribute` -> `kAXSelectedTextAttribute`).
/// 2. Optional safe clipboard fallback (`Cmd+C` with `changeCount` verification + immediate restore)
///    for apps like Chrome/Electron/WebViews that don't expose `AXSelectedText` cleanly.
pub fn get_selected_text(input_cfg: &InputConfig) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        if let Some(ax_text) = imp::get_selected_text_via_ax()
            && !ax_text.trim().is_empty()
        {
            return Some(ax_text);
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

/// Read up to `max_before_chars` before and `max_after_chars` after the current caret or
/// selection in the focused macOS input field via Accessibility (`AXValue` + `AXSelectedTextRange`).
///
/// Always returns `None` for secure/password fields (`AXSecureTextField`) or apps that do not
/// expose both `AXValue` and `AXSelectedTextRange`. Never touches the clipboard.
pub fn get_surrounding_context(
    max_before_chars: usize,
    max_after_chars: usize,
) -> Option<SurroundingContext> {
    #[cfg(target_os = "macos")]
    {
        imp::get_surrounding_context_via_ax(max_before_chars, max_after_chars)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (max_before_chars, max_after_chars);
        None
    }
}

/// Convert a UTF-16 `(location, length)` range (as returned by macOS `AXSelectedTextRange`)
/// into safe UTF-8 byte slices before and after the range, capped by character counts.
fn slice_surrounding_utf16(
    text: &str,
    location: usize,
    length: usize,
    max_before_chars: usize,
    max_after_chars: usize,
) -> Option<SurroundingContext> {
    if text.is_empty() {
        return None;
    }

    let mut utf16_pos: usize = 0;
    let mut start_byte: Option<usize> = None;
    let mut end_byte: Option<usize> = None;
    let end_utf16 = location.saturating_add(length);

    for (byte_idx, ch) in text.char_indices() {
        if start_byte.is_none() && utf16_pos >= location {
            start_byte = Some(byte_idx);
        }
        if end_byte.is_none() && utf16_pos >= end_utf16 {
            end_byte = Some(byte_idx);
            break;
        }
        utf16_pos += ch.len_utf16();
    }

    let start_b = start_byte.unwrap_or(text.len());
    let end_b = end_byte.unwrap_or(text.len()).max(start_b);

    let before_full = &text[..start_b];
    let after_full = &text[end_b..];

    let before = if max_before_chars == 0 {
        String::new()
    } else {
        let mut chars: Vec<char> = before_full.chars().rev().take(max_before_chars).collect();
        chars.reverse();
        chars.into_iter().collect()
    };

    let after = if max_after_chars == 0 {
        String::new()
    } else {
        after_full.chars().take(max_after_chars).collect()
    };

    let ctx = SurroundingContext { before, after };
    if ctx.is_empty() {
        None
    } else {
        Some(ctx)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{slice_surrounding_utf16, SurroundingContext};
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
    const K_AX_VALUE_TYPE_CF_RANGE: u32 = 4;
    // macOS virtual keycode for ANSI 'C'
    const KEYCODE_C: u16 = 8;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct CFRange {
        location: CFIndex,
        length: CFIndex,
    }

    unsafe extern "C" {
        fn AXUIElementCreateSystemWide() -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn AXValueGetValue(value: CFTypeRef, the_type: u32, value_ptr: *mut c_void) -> bool;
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
    }

    use crate::macos::CFRelease;

    fn make_cf_string(s: &std::ffi::CStr) -> CFStringRef {
        unsafe { CFStringCreateWithCString(std::ptr::null(), s.as_ptr(), K_CF_STRING_ENCODING_UTF8) }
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

    unsafe fn copy_focused_element() -> Option<AXUIElementRef> {
        unsafe {
            let system_wide = AXUIElementCreateSystemWide();
            if system_wide.is_null() {
                return None;
            }

            let attr_focused = make_cf_string(c"AXFocusedUIElement");
            let mut focused_ref: CFTypeRef = std::ptr::null();
            let err = AXUIElementCopyAttributeValue(system_wide, attr_focused, &mut focused_ref);
            CFRelease(attr_focused);
            CFRelease(system_wide);

            if err != K_AX_ERROR_SUCCESS || focused_ref.is_null() {
                return None;
            }
            Some(focused_ref as AXUIElementRef)
        }
    }

    unsafe fn copy_string_attr(el: AXUIElementRef, name: &std::ffi::CStr) -> Option<String> {
        unsafe {
            let attr = make_cf_string(name);
            let mut value_ref: CFTypeRef = std::ptr::null();
            let err = AXUIElementCopyAttributeValue(el, attr, &mut value_ref);
            CFRelease(attr);
            if err != K_AX_ERROR_SUCCESS || value_ref.is_null() {
                return None;
            }
            let result = cf_string_to_rust(value_ref);
            CFRelease(value_ref);
            result
        }
    }

    unsafe fn is_secure_field(el: AXUIElementRef) -> bool {
        unsafe {
            if let Some(role) = copy_string_attr(el, c"AXRole")
                && role == "AXSecureTextField"
            {
                return true;
            }
            if let Some(subrole) = copy_string_attr(el, c"AXSubrole")
                && subrole == "AXSecureTextField"
            {
                return true;
            }
            false
        }
    }

    pub fn get_selected_text_via_ax() -> Option<String> {
        unsafe {
            let focused = copy_focused_element()?;
            let result = if is_secure_field(focused) {
                None
            } else {
                copy_string_attr(focused, c"AXSelectedText")
            };
            CFRelease(focused as CFTypeRef);
            result
        }
    }

    pub fn get_surrounding_context_via_ax(
        max_before_chars: usize,
        max_after_chars: usize,
    ) -> Option<SurroundingContext> {
        unsafe {
            let focused = copy_focused_element()?;
            if is_secure_field(focused) {
                CFRelease(focused as CFTypeRef);
                return None;
            }

            let full_text = copy_string_attr(focused, c"AXValue");

            let attr_range = make_cf_string(c"AXSelectedTextRange");
            let mut range_ref: CFTypeRef = std::ptr::null();
            let err_range = AXUIElementCopyAttributeValue(focused, attr_range, &mut range_ref);
            CFRelease(attr_range);
            CFRelease(focused as CFTypeRef);

            let Some(text) = full_text else {
                if !range_ref.is_null() {
                    CFRelease(range_ref);
                }
                return None;
            };

            if err_range != K_AX_ERROR_SUCCESS || range_ref.is_null() {
                return None;
            }

            let mut range = CFRange::default();
            let ok = AXValueGetValue(
                range_ref,
                K_AX_VALUE_TYPE_CF_RANGE,
                (&mut range as *mut CFRange) as *mut c_void,
            );
            CFRelease(range_ref);

            if !ok || range.location < 0 || range.length < 0 {
                return None;
            }

            slice_surrounding_utf16(
                &text,
                range.location as usize,
                range.length as usize,
                max_before_chars,
                max_after_chars,
            )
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

        // Always restore previous clipboard if we changed it
        if get_pasteboard_change_count() != before_count
            && let Some(prev) = prev_text
        {
            write_pasteboard_string(&prev);
        }

        copied.filter(|s| !s.trim().is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_surrounding_text_across_japanese_and_surrogate_pair_emojis() {
        // "あ😀い" has UTF-16 lengths: 'あ'=1, '😀'=2, 'い'=1 -> total 4
        let text = "前文です。あ😀い選択箇所です。後文です。";
        // UTF-16 offset of "選択箇所です。" starts after "前文です。あ😀い" (5 + 1 + 2 + 1 = 9), length 7
        let ctx = slice_surrounding_utf16(text, 9, 7, 100, 100).expect("context");
        assert_eq!(ctx.before, "前文です。あ😀い");
        assert_eq!(ctx.after, "後文です。");

        // Truncates before from the left (keeping closest text) and after from the right
        let capped = slice_surrounding_utf16(text, 9, 7, 3, 2).expect("capped");
        assert_eq!(capped.before, "あ😀い");
        assert_eq!(capped.after, "後文");

        // Caret at end of text (length 0)
        let at_end = slice_surrounding_utf16("こんにちは", 5, 0, 100, 100).expect("end");
        assert_eq!(at_end.before, "こんにちは");
        assert_eq!(at_end.after, "");

        // Entire text selected -> no surrounding context
        assert!(slice_surrounding_utf16("こんにちは", 0, 5, 100, 100).is_none());

        // Out-of-bounds UTF-16 offset clamps safely without panicking
        let oob = slice_surrounding_utf16("abc", 999, 50, 10, 10).expect("oob clamps to end");
        assert_eq!(oob.before, "abc");
        assert_eq!(oob.after, "");

        // Mid-surrogate offset lands safely on UTF-8 boundary without panicking
        let mid_surrogate = slice_surrounding_utf16("a😀b", 2, 0, 10, 10).expect("mid surrogate");
        assert_eq!(mid_surrogate.before, "a😀");
        assert_eq!(mid_surrogate.after, "b");

        let parts = SurroundingContext {
            before: "   ".to_string(),
            after: "後文".to_string(),
        };
        assert_eq!(parts.non_empty_parts(), (None, Some("後文".to_string())));
    }
}
