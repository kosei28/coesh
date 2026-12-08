use crate::config::{ActiveShortcuts, ModifierKey, ShortcutConfig};
use parking_lot::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU8};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Do not intercept keys (normal pass-through).
pub const INTERCEPT_NONE: u8 = 0;
/// Capture keyboard input during active voice input / polishing / AI generation:
/// fires `CancelEdit` on the cancel shortcut and absorbs other non-shortcut keys so
/// foreground focus and selection are never disturbed.
pub const INTERCEPT_CANCEL_ONLY: u8 = 1;
/// Capture keyboard input during AI edit review: fires `ConfirmEdit` / `CancelEdit`
/// on the configured shortcuts and absorbs other non-shortcut keys.
pub const INTERCEPT_REVIEW: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotkeyEvent {
    Pressed,
    Released,
    ConfirmEdit,
    CancelEdit,
    Captured(ShortcutConfig),
}

// Modifier generic masks in CGEventFlags
const MASK_SHIFT: u64 = 0x0002_0000;
const MASK_CONTROL: u64 = 0x0004_0000;
const MASK_OPTION: u64 = 0x0008_0000;
const MASK_COMMAND: u64 = 0x0010_0000;

const KEYCODE_RETURN: u16 = 36;
const KEYCODE_KP_ENTER: u16 = 76;

/// Check whether `(keycode, flags)` matches a `ShortcutConfig::KeyCombo`.
fn matches_key_combo(
    target_key: u16,
    target_mods: &[ModifierKey],
    keycode: u16,
    flags: u64,
) -> bool {
    let key_matches =
        keycode == target_key || (target_key == KEYCODE_RETURN && keycode == KEYCODE_KP_ENTER);
    if !key_matches {
        return false;
    }

    let mut want_cmd = false;
    let mut want_opt = false;
    let mut want_ctrl = false;
    let mut want_shift = false;
    let mut want_fn = false;

    for m in target_mods {
        match m {
            ModifierKey::LeftCommand | ModifierKey::RightCommand => want_cmd = true,
            ModifierKey::LeftOption | ModifierKey::RightOption => want_opt = true,
            ModifierKey::LeftControl | ModifierKey::RightControl => want_ctrl = true,
            ModifierKey::LeftShift | ModifierKey::RightShift => want_shift = true,
            ModifierKey::Fn => want_fn = true,
        }
    }

    let has_cmd = (flags & MASK_COMMAND) != 0;
    let has_opt = (flags & MASK_OPTION) != 0;
    let has_ctrl = (flags & MASK_CONTROL) != 0;
    let has_shift = (flags & MASK_SHIFT) != 0;
    let has_fn = (flags & ModifierKey::Fn.generic_flag_mask()) != 0;

    has_cmd == want_cmd
        && has_opt == want_opt
        && has_ctrl == want_ctrl
        && has_shift == want_shift
        && (!want_fn || has_fn)
}

/// Extract standard combo modifiers (`⌃`, `⌥`, `⇧`, `⌘`) from macOS `CGEventFlags`.
#[cfg(target_os = "macos")]
fn extract_combo_modifiers(flags: u64) -> Vec<ModifierKey> {
    let mut mods = Vec::new();
    if (flags & MASK_CONTROL) != 0 {
        if (flags & ModifierKey::RightControl.device_flag_mask()) != 0 {
            mods.push(ModifierKey::RightControl);
        } else {
            mods.push(ModifierKey::LeftControl);
        }
    }
    if (flags & MASK_OPTION) != 0 {
        if (flags & ModifierKey::RightOption.device_flag_mask()) != 0 {
            mods.push(ModifierKey::RightOption);
        } else {
            mods.push(ModifierKey::LeftOption);
        }
    }
    if (flags & MASK_SHIFT) != 0 {
        if (flags & ModifierKey::RightShift.device_flag_mask()) != 0 {
            mods.push(ModifierKey::RightShift);
        } else {
            mods.push(ModifierKey::LeftShift);
        }
    }
    if (flags & MASK_COMMAND) != 0 {
        if (flags & ModifierKey::RightCommand.device_flag_mask()) != 0 {
            mods.push(ModifierKey::RightCommand);
        } else {
            mods.push(ModifierKey::LeftCommand);
        }
    }
    mods
}

/// Start a global macOS `CGEventTap` listener on a dedicated background thread.
/// Supports dynamic shortcut updates via `shortcuts` without restarting the tap,
/// intercepts confirm/cancel shortcuts according to `intercept_mode`, and supports
/// interactive shortcut recording via `capture_active`.
pub fn spawn_hotkey_listener(
    shortcuts: Arc<RwLock<ActiveShortcuts>>,
    intercept_mode: Arc<AtomicU8>,
    capture_active: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<HotkeyEvent>,
) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        imp::spawn(shortcuts, intercept_mode, capture_active, tx)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (shortcuts, intercept_mode, capture_active, tx);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{
        extract_combo_modifiers, matches_key_combo, HotkeyEvent, INTERCEPT_NONE, INTERCEPT_REVIEW,
    };
    use crate::config::{ActiveShortcuts, ModifierKey, ShortcutConfig};
    use parking_lot::{Mutex, RwLock};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU8, Ordering};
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
    const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;

    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_KEY_UP: u32 = 11;
    const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

    // CGEventField::kCGKeyboardEventKeycode = 9
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
    const NO_SWALLOW_KEYCODE: u16 = u16::MAX;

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

    struct CaptureScratch {
        pending_modifier: Option<ModifierKey>,
    }

    struct TapContext {
        shortcuts: Arc<RwLock<ActiveShortcuts>>,
        intercept_mode: Arc<AtomicU8>,
        capture_active: Arc<AtomicBool>,
        has_pending_modifier: AtomicBool,
        capture_scratch: Mutex<CaptureScratch>,
        tx: mpsc::UnboundedSender<HotkeyEvent>,
        is_pressed: AtomicBool,
        swallow_key_up: AtomicU16,
        tap_port: std::sync::atomic::AtomicPtr<c_void>,
    }

    fn modifier_is_down(modifier: ModifierKey, flags: u64) -> bool {
        (flags & modifier.device_flag_mask()) != 0 || (flags & modifier.generic_flag_mask()) != 0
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

        let flags = unsafe { CGEventGetFlags(event) };
        let keycode =
            unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) } as u16;

        // Swallow matching KEY_UP for a previously consumed action/capture key.
        if event_type == K_CG_EVENT_KEY_UP {
            let swallow = ctx.swallow_key_up.load(Ordering::Acquire);
            if swallow != NO_SWALLOW_KEYCODE && keycode == swallow {
                ctx.swallow_key_up
                    .store(NO_SWALLOW_KEYCODE, Ordering::Release);
                return std::ptr::null_mut();
            }
        }

        // Interactive shortcut recording mode (Settings window)
        if ctx.capture_active.load(Ordering::Acquire) {
            if event_type == K_CG_EVENT_FLAGS_CHANGED {
                if let Some(modifier) = ModifierKey::from_keycode(keycode) {
                    let now_down = modifier_is_down(modifier, flags);
                    let mut scratch = ctx.capture_scratch.lock();
                    if now_down {
                        scratch.pending_modifier = Some(modifier);
                        ctx.has_pending_modifier.store(true, Ordering::Release);
                    } else if scratch.pending_modifier == Some(modifier) {
                        scratch.pending_modifier = None;
                        ctx.has_pending_modifier.store(false, Ordering::Release);
                        if ctx.capture_active.swap(false, Ordering::AcqRel) {
                            let _ = ctx
                                .tx
                                .send(HotkeyEvent::Captured(ShortcutConfig::ModifierOnly {
                                    modifier,
                                }));
                        }
                    }
                }
                return event;
            }
            if event_type == K_CG_EVENT_KEY_DOWN {
                let mut scratch = ctx.capture_scratch.lock();
                scratch.pending_modifier = None;
                ctx.has_pending_modifier.store(false, Ordering::Release);
                let modifiers = extract_combo_modifiers(flags);
                if ctx.capture_active.swap(false, Ordering::AcqRel) {
                    ctx.swallow_key_up.store(keycode, Ordering::Release);
                    let _ = ctx
                        .tx
                        .send(HotkeyEvent::Captured(ShortcutConfig::KeyCombo {
                            keycode,
                            modifiers,
                        }));
                }
                return std::ptr::null_mut();
            }
            if event_type == K_CG_EVENT_KEY_UP {
                return std::ptr::null_mut();
            }
            return event;
        } else if ctx.has_pending_modifier.swap(false, Ordering::AcqRel) {
            // Clear any stale pending modifier once when capture is cancelled externally.
            ctx.capture_scratch.lock().pending_modifier = None;
        }

        let shortcuts = ctx.shortcuts.read();

        // 1. Process push-to-talk shortcut state transitions so it always works.
        let mut is_ptt_key = false;
        match &shortcuts.push_to_talk {
            ShortcutConfig::ModifierOnly { modifier } => {
                if event_type == K_CG_EVENT_FLAGS_CHANGED && keycode == modifier.keycode() {
                    is_ptt_key = true;
                    let now_down = modifier_is_down(*modifier, flags);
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
                let mods_satisfied = modifiers.iter().all(|m| modifier_is_down(*m, flags));

                if event_type == K_CG_EVENT_KEY_DOWN
                    && matches_key_combo(*target_key, modifiers, keycode, flags)
                {
                    if !ctx.is_pressed.swap(true, Ordering::SeqCst) {
                        let _ = ctx.tx.send(HotkeyEvent::Pressed);
                    }
                    // Swallow push-to-talk key combo so typing a key combo doesn't insert characters
                    return std::ptr::null_mut();
                } else if (event_type == K_CG_EVENT_KEY_UP && keycode == *target_key)
                    || (event_type == K_CG_EVENT_FLAGS_CHANGED && !mods_satisfied)
                {
                    if keycode == *target_key {
                        is_ptt_key = true;
                    }
                    if ctx.is_pressed.swap(false, Ordering::SeqCst) {
                        let _ = ctx.tx.send(HotkeyEvent::Released);
                        if event_type == K_CG_EVENT_KEY_UP {
                            return std::ptr::null_mut();
                        }
                    }
                }
            }
        }

        // 2. Intercept keyboard input while the floating HUD is active (`mode != INTERCEPT_NONE`)
        // so configured confirm / cancel shortcuts and all stray non-shortcut keys are captured by
        // coesh without reaching the foreground app or disturbing focus/selection.
        let mode = ctx.intercept_mode.load(Ordering::Acquire);
        if mode != INTERCEPT_NONE && !is_ptt_key {
            // Check modifier-only confirm/cancel bindings on FLAGS_CHANGED key-down
            if event_type == K_CG_EVENT_FLAGS_CHANGED {
                if mode == INTERCEPT_REVIEW
                    && let ShortcutConfig::ModifierOnly { modifier } = shortcuts.confirm
                    && keycode == modifier.keycode()
                    && modifier_is_down(modifier, flags)
                {
                    ctx.intercept_mode.store(INTERCEPT_NONE, Ordering::SeqCst);
                    let _ = ctx.tx.send(HotkeyEvent::ConfirmEdit);
                    return event;
                }
                if let ShortcutConfig::ModifierOnly { modifier } = shortcuts.cancel
                    && keycode == modifier.keycode()
                    && modifier_is_down(modifier, flags)
                {
                    ctx.intercept_mode.store(INTERCEPT_NONE, Ordering::SeqCst);
                    let _ = ctx.tx.send(HotkeyEvent::CancelEdit);
                    return event;
                }
                return event;
            }

            if event_type == K_CG_EVENT_KEY_DOWN || event_type == K_CG_EVENT_KEY_UP {
                if event_type == K_CG_EVENT_KEY_DOWN {
                    let matched_confirm = mode == INTERCEPT_REVIEW
                        && matches!(
                            &shortcuts.confirm,
                            ShortcutConfig::KeyCombo {
                                keycode: tk,
                                modifiers: tm,
                            } if matches_key_combo(*tk, tm, keycode, flags)
                        );
                    let matched_cancel = matches!(
                        &shortcuts.cancel,
                        ShortcutConfig::KeyCombo {
                            keycode: tk,
                            modifiers: tm,
                        } if matches_key_combo(*tk, tm, keycode, flags)
                    );

                    if matched_confirm {
                        ctx.intercept_mode.store(INTERCEPT_NONE, Ordering::SeqCst);
                        ctx.swallow_key_up.store(keycode, Ordering::Release);
                        let _ = ctx.tx.send(HotkeyEvent::ConfirmEdit);
                    } else if matched_cancel {
                        ctx.intercept_mode.store(INTERCEPT_NONE, Ordering::SeqCst);
                        ctx.swallow_key_up.store(keycode, Ordering::Release);
                        let _ = ctx.tx.send(HotkeyEvent::CancelEdit);
                    }
                }
                return std::ptr::null_mut();
            }
        }

        event
    }

    pub fn spawn(
        shortcuts: Arc<RwLock<ActiveShortcuts>>,
        intercept_mode: Arc<AtomicU8>,
        capture_active: Arc<AtomicBool>,
        tx: mpsc::UnboundedSender<HotkeyEvent>,
    ) -> anyhow::Result<()> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        std::thread::Builder::new()
            .name("coesh-hotkey-tap".to_string())
            .spawn(move || {
                let ctx = Box::new(TapContext {
                    shortcuts,
                    intercept_mode,
                    capture_active,
                    has_pending_modifier: AtomicBool::new(false),
                    capture_scratch: Mutex::new(CaptureScratch {
                        pending_modifier: None,
                    }),
                    tx,
                    is_pressed: AtomicBool::new(false),
                    swallow_key_up: AtomicU16::new(NO_SWALLOW_KEYCODE),
                    tap_port: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
                });
                let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

                let mask: CGEventMask = (1u64 << K_CG_EVENT_FLAGS_CHANGED)
                    | (1u64 << K_CG_EVENT_KEY_DOWN)
                    | (1u64 << K_CG_EVENT_KEY_UP);

                unsafe {
                    let mut port = CGEventTapCreate(
                        K_CG_HID_EVENT_TAP,
                        K_CG_HEAD_INSERT_EVENT_TAP,
                        K_CG_EVENT_TAP_OPTION_DEFAULT,
                        mask,
                        tap_callback,
                        ctx_ptr,
                    );
                    if port.is_null() {
                        warn!("Active CGEventTap unavailable; falling back to ListenOnly tap");
                        port = CGEventTapCreate(
                            K_CG_HID_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                            mask,
                            tap_callback,
                            ctx_ptr,
                        );
                    }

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
                        crate::macos::CFRelease(port);
                        let _ = Box::from_raw(ctx_ptr as *mut TapContext);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_combo_matching_respects_modifiers_and_numpad_enter() {
        // Plain Return matches both Return (36) and Keypad Enter (76) without modifiers
        assert!(matches_key_combo(36, &[], 36, 0));
        assert!(matches_key_combo(36, &[], 76, 0));
        // Plain Return does NOT match Cmd+Return
        assert!(!matches_key_combo(36, &[], 36, MASK_COMMAND));
        // Cmd+Return matches Cmd+Return and does NOT match plain Return or Cmd+Opt+Return
        assert!(matches_key_combo(
            36,
            &[ModifierKey::LeftCommand],
            36,
            MASK_COMMAND
        ));
        assert!(!matches_key_combo(36, &[ModifierKey::LeftCommand], 36, 0));
        assert!(!matches_key_combo(
            36,
            &[ModifierKey::LeftCommand],
            36,
            MASK_COMMAND | MASK_OPTION
        ));

        // Fn is required when bound, but harmlessly ignored when unbound (macOS sets mask 0x0080_0000 on arrow/function keys).
        const MASK_FN: u64 = 0x0080_0000;
        assert!(matches_key_combo(122, &[], 122, MASK_FN));
        assert!(matches_key_combo(122, &[ModifierKey::Fn], 122, MASK_FN));
        assert!(!matches_key_combo(122, &[ModifierKey::Fn], 122, 0));

        // Canonical macOS modifier order: Control -> Option -> Shift -> Command (Fn excluded from combos).
        assert_eq!(
            extract_combo_modifiers(MASK_COMMAND | MASK_SHIFT | MASK_FN),
            vec![ModifierKey::LeftShift, ModifierKey::LeftCommand]
        );
        // Right-side device flags preserve exact left/right handedness.
        let right_flags = MASK_CONTROL
            | ModifierKey::RightControl.device_flag_mask()
            | MASK_OPTION
            | ModifierKey::RightOption.device_flag_mask()
            | MASK_SHIFT
            | ModifierKey::RightShift.device_flag_mask()
            | MASK_COMMAND
            | ModifierKey::RightCommand.device_flag_mask();
        assert_eq!(
            extract_combo_modifiers(right_flags),
            vec![
                ModifierKey::RightControl,
                ModifierKey::RightOption,
                ModifierKey::RightShift,
                ModifierKey::RightCommand,
            ]
        );
    }
}
