use crate::config::InputConfig;
use std::time::Duration;

/// Insert text into the currently focused macOS input field (replacing any active selection)
/// via `NSPasteboard` + synthesized `Cmd+V`, optionally restoring the user's previous clipboard.
pub async fn insert_text_into_active_field(text: &str, cfg: &InputConfig) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        if text.is_empty() {
            return Ok(());
        }
        let prev = if cfg.restore_clipboard {
            read_pasteboard_string()
        } else {
            None
        };

        write_pasteboard_string(text);
        let written_change_count = get_pasteboard_change_count();

        // Small beat so pasteboard update is visible to target app before Cmd+V
        tokio::time::sleep(Duration::from_millis(18)).await;
        // ANSI 'V' keycode on macOS is 9
        send_cmd_key(9)?;

        if let Some(previous_text) = prev {
            let delay = cfg.paste_delay_ms;
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(delay)).await;
                // Only restore if nothing else touched the clipboard in the meantime
                if get_pasteboard_change_count() == written_change_count {
                    write_pasteboard_string(&previous_text);
                }
            });
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (text, cfg);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
pub(super) fn get_pasteboard_change_count() -> isize {
    use objc2_app_kit::NSPasteboard;
    let pb = NSPasteboard::generalPasteboard();
    pb.changeCount()
}

#[cfg(target_os = "macos")]
pub(super) fn read_pasteboard_string() -> Option<String> {
    use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
    let pb = NSPasteboard::generalPasteboard();
    unsafe { pb.stringForType(NSPasteboardTypeString) }.map(|s| s.to_string())
}

#[cfg(target_os = "macos")]
pub(super) fn write_pasteboard_string(text: &str) {
    use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
    use objc2_foundation::NSString;
    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let ns_str = NSString::from_str(text);
    unsafe {
        pb.setString_forType(&ns_str, NSPasteboardTypeString);
    }
}

#[cfg(target_os = "macos")]
pub(super) fn send_cmd_key(keycode: u16) -> anyhow::Result<()> {
    use std::ffi::c_void;

    type CGEventSourceRef = *mut c_void;
    type CGEventRef = *mut c_void;

    const K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE: i32 = 1;
    const K_CG_HID_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;

    unsafe extern "C" {
        fn CGEventSourceCreate(state_id: i32) -> CGEventSourceRef;
        fn CGEventCreateKeyboardEvent(
            source: CGEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CGEventRef;
        fn CGEventSetFlags(event: CGEventRef, flags: u64);
        fn CGEventPost(tap: u32, event: CGEventRef);
    }

    use crate::macos::CFRelease;

    unsafe {
        let source = CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE);
        let key_down = CGEventCreateKeyboardEvent(source, keycode, true);
        let key_up = CGEventCreateKeyboardEvent(source, keycode, false);

        if key_down.is_null() || key_up.is_null() {
            if !key_down.is_null() {
                CFRelease(key_down);
            }
            if !key_up.is_null() {
                CFRelease(key_up);
            }
            if !source.is_null() {
                CFRelease(source);
            }
            anyhow::bail!("Failed to create synthetic Cmd+key CGEvent (keycode {keycode})");
        }

        CGEventSetFlags(key_down, K_CG_EVENT_FLAG_MASK_COMMAND);
        CGEventSetFlags(key_up, K_CG_EVENT_FLAG_MASK_COMMAND);

        CGEventPost(K_CG_HID_EVENT_TAP, key_down);
        CGEventPost(K_CG_HID_EVENT_TAP, key_up);

        CFRelease(key_down);
        CFRelease(key_up);
        if !source.is_null() {
            CFRelease(source);
        }
    }
    Ok(())
}
