use crate::config::ShortcutConfig;
use parking_lot::RwLock;
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    Pressed,
    Released,
}

/// Start a global macOS `CGEventTap` listener on a dedicated background thread.
/// Supports dynamic shortcut updates via `shortcut` without restarting the tap.
pub fn spawn_hotkey_listener(
    shortcut: Arc<RwLock<ShortcutConfig>>,
    tx: mpsc::UnboundedSender<HotkeyEvent>,
) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        imp::spawn(shortcut, tx)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (shortcut, tx);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::HotkeyEvent;
    use crate::config::ShortcutConfig;
    use parking_lot::RwLock;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::sync::mpsc;
    use tracing::{error, info, warn};

    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;
    type CFMachPortRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFStringRef = *const c_void;
    type CGEventMask = u64;

    const K_CG_HID_EVENT_TAP: u32 = 0;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;

    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_KEY_UP: u32 = 11;
    const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

    // CGEventField::kCGKeyboardEventKeycode = 9
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;

    type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    unsafe extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: CGEventMask,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
        fn CFMachPortCreateRunLoopSource(
            allocator: *const c_void,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
        static kCFRunLoopCommonModes: CFStringRef;
    }

    struct TapContext {
        shortcut: Arc<RwLock<ShortcutConfig>>,
        tx: mpsc::UnboundedSender<HotkeyEvent>,
        is_pressed: AtomicBool,
        tap_port: std::sync::atomic::AtomicPtr<c_void>,
    }

    unsafe extern "C" fn tap_callback(
        _proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if user_info.is_null() {
            return event;
        }
        let ctx = unsafe { &*(user_info as *const TapContext) };

        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            warn!("CGEventTap disabled by system ({event_type:#x}); re-enabling");
            let port = ctx.tap_port.load(Ordering::Acquire);
            if !port.is_null() {
                unsafe { CGEventTapEnable(port, true) };
            }
            return event;
        }

        let shortcut = ctx.shortcut.read().clone();
        let flags = unsafe { CGEventGetFlags(event) };
        let keycode =
            unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) } as u16;

        match shortcut {
            ShortcutConfig::ModifierOnly { modifier } => {
                if event_type == K_CG_EVENT_FLAGS_CHANGED && keycode == modifier.keycode() {
                    let device_down = (flags & modifier.device_flag_mask()) != 0;
                    let generic_down = (flags & modifier.generic_flag_mask()) != 0;
                    let now_down = device_down || generic_down;
                    let was_down = ctx.is_pressed.swap(now_down, Ordering::SeqCst);

                    if now_down && !was_down {
                        let _ = ctx.tx.send(HotkeyEvent::Pressed);
                    } else if !now_down && was_down {
                        let _ = ctx.tx.send(HotkeyEvent::Released);
                    }
                }
            }
            ShortcutConfig::KeyCombo {
                keycode: target_key,
                modifiers,
            } => {
                let mods_satisfied = modifiers.iter().all(|m| {
                    (flags & m.device_flag_mask()) != 0 || (flags & m.generic_flag_mask()) != 0
                });

                if event_type == K_CG_EVENT_KEY_DOWN && keycode == target_key && mods_satisfied {
                    if !ctx.is_pressed.swap(true, Ordering::SeqCst) {
                        let _ = ctx.tx.send(HotkeyEvent::Pressed);
                    }
                } else if (event_type == K_CG_EVENT_KEY_UP && keycode == target_key)
                    || (event_type == K_CG_EVENT_FLAGS_CHANGED && !mods_satisfied)
                {
                    if ctx.is_pressed.swap(false, Ordering::SeqCst) {
                        let _ = ctx.tx.send(HotkeyEvent::Released);
                    }
                }
            }
        }

        event
    }

    pub fn spawn(
        shortcut: Arc<RwLock<ShortcutConfig>>,
        tx: mpsc::UnboundedSender<HotkeyEvent>,
    ) -> anyhow::Result<()> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        std::thread::Builder::new()
            .name("koe-hotkey-tap".to_string())
            .spawn(move || {
                let ctx = Box::new(TapContext {
                    shortcut,
                    tx,
                    is_pressed: AtomicBool::new(false),
                    tap_port: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
                });
                let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

                let mask: CGEventMask = (1u64 << K_CG_EVENT_FLAGS_CHANGED)
                    | (1u64 << K_CG_EVENT_KEY_DOWN)
                    | (1u64 << K_CG_EVENT_KEY_UP);

                unsafe {
                    let port = CGEventTapCreate(
                        K_CG_HID_EVENT_TAP,
                        K_CG_HEAD_INSERT_EVENT_TAP,
                        K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                        mask,
                        tap_callback,
                        ctx_ptr,
                    );

                    if port.is_null() {
                        let msg = "Failed to create CGEventTap. Grant Input Monitoring & Accessibility permissions in System Settings > Privacy & Security.".to_string();
                        error!("{msg}");
                        let _ = ready_tx.send(Err(msg));
                        let _ = Box::from_raw(ctx_ptr as *mut TapContext);
                        return;
                    }

                    (*(ctx_ptr as *const TapContext))
                        .tap_port
                        .store(port, Ordering::Release);

                    let source = CFMachPortCreateRunLoopSource(std::ptr::null(), port, 0);
                    if source.is_null() {
                        let msg = "Failed to create CFRunLoopSource for CGEventTap".to_string();
                        error!("{msg}");
                        let _ = ready_tx.send(Err(msg));
                        return;
                    }

                    let run_loop = CFRunLoopGetCurrent();
                    CFRunLoopAddSource(run_loop, source, kCFRunLoopCommonModes);
                    CGEventTapEnable(port, true);

                    info!("Global macOS CGEventTap hotkey listener active");
                    let _ = ready_tx.send(Ok(()));
                    CFRunLoopRun();
                }
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(msg)) => anyhow::bail!(msg),
            Err(err) => anyhow::bail!("Hotkey thread terminated unexpectedly: {err}"),
        }
    }
}
