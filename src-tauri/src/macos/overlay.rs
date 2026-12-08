use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tauri::WebviewWindow;
use tokio::sync::Notify;

/// Fixed transparent overlay window dimensions:
/// 512px HUD card + 36px horizontal shadow padding each side = 584px wide;
/// 32px top padding + up to ~364px card height + 44px bottom shadow padding = 440px tall.
/// Never resizing the native NSWindow eliminates all line-wrap resize flicker on macOS.
const OVERLAY_WIDTH: f64 = 584.0;
const OVERLAY_HEIGHT: f64 = 440.0;
/// Since the card sits 44px above the window's bottom edge, placing the window bottom at
/// `visible.origin.y + 8.0` keeps the visible card 52px above the Dock with full room for its shadow.
const OVERLAY_BOTTOM_MARGIN: f64 = 8.0;
const CARD_CORNER_RADIUS: f64 = 18.0;

#[derive(Debug, Clone, Copy)]
struct CardRect {
    left: f64,
    top: f64,
    width: f64,
    height: f64,
}

struct HitState {
    visible: bool,
    /// Native NSWindow frame in macOS Cocoa screen coordinates (origin bottom-left): (x, y, w, h).
    win_frame: (f64, f64, f64, f64),
    /// Rendered HUD card rect in webview top-left CSS points.
    card_rect: Option<CardRect>,
    /// Last applied value of `ns_win.setIgnoresMouseEvents(...)`.
    ignores_mouse: bool,
}

struct OverlayHitController {
    state: Mutex<HitState>,
    notify: Notify,
}

impl OverlayHitController {
    fn new() -> Self {
        Self {
            state: Mutex::new(HitState {
                visible: false,
                win_frame: (0.0, 0.0, OVERLAY_WIDTH, OVERLAY_HEIGHT),
                card_rect: None,
                ignores_mouse: true,
            }),
            notify: Notify::new(),
        }
    }
}

static HIT_CONTROLLER: OnceLock<Arc<OverlayHitController>> = OnceLock::new();
static HIT_LOOP_STARTED: OnceLock<()> = OnceLock::new();

fn hit_controller() -> &'static Arc<OverlayHitController> {
    HIT_CONTROLLER.get_or_init(|| Arc::new(OverlayHitController::new()))
}

/// Check whether a Cocoa screen-space point `(cx, cy)` lies inside the rounded HUD card rect.
fn point_in_card_screen_rect(
    cx: f64,
    cy: f64,
    win_frame: (f64, f64, f64, f64),
    card: CardRect,
    corner_radius: f64,
) -> bool {
    if card.width <= 0.0 || card.height <= 0.0 {
        return false;
    }
    let (wx, wy, _ww, wh) = win_frame;
    let min_x = wx + card.left;
    let max_x = min_x + card.width;
    let max_y = wy + wh - card.top;
    let min_y = max_y - card.height;

    if cx < min_x || cx > max_x || cy < min_y || cy > max_y {
        return false;
    }

    let r = corner_radius
        .min(card.width * 0.5)
        .min(card.height * 0.5)
        .max(0.0);
    if r == 0.0 {
        return true;
    }

    let inner_min_x = min_x + r;
    let inner_max_x = max_x - r;
    let inner_min_y = min_y + r;
    let inner_max_y = max_y - r;

    let dx = if cx < inner_min_x {
        inner_min_x - cx
    } else if cx > inner_max_x {
        cx - inner_max_x
    } else {
        return true;
    };

    let dy = if cy < inner_min_y {
        inner_min_y - cy
    } else if cy > inner_max_y {
        cy - inner_max_y
    } else {
        return true;
    };

    dx * dx + dy * dy <= r * r
}

#[cfg(target_os = "macos")]
fn current_mouse_cocoa_location() -> Option<(f64, f64)> {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    unsafe extern "C" {
        fn CGEventCreate(source: *const c_void) -> *mut c_void;
        fn CGEventGetLocation(event: *const c_void) -> CGPoint;
        fn CFRelease(cf: *const c_void);
        fn CGMainDisplayID() -> u32;
        fn CGDisplayBounds(display: u32) -> CGRect;
    }

    unsafe {
        let ev = CGEventCreate(std::ptr::null());
        if ev.is_null() {
            return None;
        }
        let cg_pt = CGEventGetLocation(ev);
        CFRelease(ev);
        let primary_h = CGDisplayBounds(CGMainDisplayID()).size.height;
        Some((cg_pt.x, primary_h - cg_pt.y))
    }
}

#[cfg(target_os = "macos")]
fn compute_should_ignore_mouse(state: &HitState) -> bool {
    if !state.visible {
        return true;
    }
    let Some(card) = state.card_rect else {
        return true;
    };
    let Some((mx, my)) = current_mouse_cocoa_location() else {
        return true;
    };
    !point_in_card_screen_rect(mx, my, state.win_frame, card, CARD_CORNER_RADIUS)
}

#[cfg(target_os = "macos")]
fn sync_mouse_passthrough(window: &WebviewWindow, controller: &OverlayHitController, force: bool) {
    use objc2_app_kit::NSWindow;

    let desired = {
        let mut st = controller.state.lock();
        let ignores = compute_should_ignore_mouse(&st);
        if !force && ignores == st.ignores_mouse {
            return;
        }
        st.ignores_mouse = ignores;
        ignores
    };

    let win = window.clone();
    let _ = window.run_on_main_thread(move || {
        if let Ok(raw) = win.ns_window() {
            unsafe {
                let ns_win = &*(raw as *const NSWindow);
                ns_win.setIgnoresMouseEvents(desired);
            }
        }
    });
}

/// Configure the Tauri overlay window on macOS so it floats above all Spaces
/// and full-screen apps without stealing keyboard focus, at a fixed maximum size.
/// Mouse events pass through all transparent shadow/background areas and are captured
/// strictly within the visible HUD card bounds.
pub fn configure_non_activating_overlay(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSColor, NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask};
        use objc2_foundation::{NSPoint, NSRect, NSSize};

        if let Ok(raw) = window.ns_window() {
            unsafe {
                let ns_win = &*(raw as *const NSWindow);
                let mask = ns_win.styleMask();
                ns_win.setStyleMask(mask | NSWindowStyleMask::NonactivatingPanel);
                ns_win.setLevel(101);
                ns_win.setOpaque(false);
                ns_win.setBackgroundColor(Some(&NSColor::clearColor()));
                ns_win.setHasShadow(false);
                ns_win.setHidesOnDeactivate(false);
                // Start pass-through; dynamic hit-testing enables capture strictly over the card.
                ns_win.setIgnoresMouseEvents(true);
                ns_win.setCollectionBehavior(
                    NSWindowCollectionBehavior::CanJoinAllSpaces
                        | NSWindowCollectionBehavior::FullScreenAuxiliary
                        | NSWindowCollectionBehavior::Stationary
                        | NSWindowCollectionBehavior::IgnoresCycle,
                );
                let origin = ns_win.frame().origin;
                ns_win.setFrame_display(
                    NSRect::new(
                        NSPoint::new(origin.x, origin.y),
                        NSSize::new(OVERLAY_WIDTH, OVERLAY_HEIGHT),
                    ),
                    false,
                );
            }
        }

        let controller = Arc::clone(hit_controller());
        if HIT_LOOP_STARTED.set(()).is_ok() {
            let win = window.clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    let visible = controller.state.lock().visible;
                    if !visible {
                        controller.notify.notified().await;
                        continue;
                    }
                    sync_mouse_passthrough(&win, &controller, false);
                    tokio::time::sleep(Duration::from_millis(16)).await;
                }
            });
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
    }
}

/// Update the rendered HUD card bounds (in webview top-left CSS points) for exact
/// card-only mouse capture without ever resizing the native NSWindow.
pub fn set_overlay_card_rect(
    window: &WebviewWindow,
    left: f64,
    top: f64,
    width: f64,
    height: f64,
) {
    #[cfg(target_os = "macos")]
    {
        let controller = hit_controller();
        {
            let mut st = controller.state.lock();
            st.card_rect = Some(CardRect {
                left,
                top,
                width,
                height,
            });
        }
        sync_mouse_passthrough(window, controller, false);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (window, left, top, width, height);
    }
}

/// Show the overlay window positioned at bottom-center of the active screen WITHOUT
/// activating Koe or stealing focus from the foreground application.
pub fn show_overlay_without_focus(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSScreen, NSWindow};
        use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize};

        let win = window.clone();
        let controller = Arc::clone(hit_controller());
        let _ = window.run_on_main_thread(move || {
            if let Ok(raw) = win.ns_window() {
                unsafe {
                    let ns_win = &*(raw as *const NSWindow);
                    let mut positioned = false;
                    let current = ns_win.frame();
                    let (x, y) = if let Some(mtm) = MainThreadMarker::new() {
                        if let Some(screen) = NSScreen::mainScreen(mtm) {
                            let visible = screen.visibleFrame();
                            positioned = true;
                            (
                                visible.origin.x + (visible.size.width - OVERLAY_WIDTH) * 0.5,
                                visible.origin.y + OVERLAY_BOTTOM_MARGIN,
                            )
                        } else {
                            (current.origin.x, current.origin.y)
                        }
                    } else {
                        (current.origin.x, current.origin.y)
                    };

                    if (current.origin.x - x).abs() >= 1.0
                        || (current.origin.y - y).abs() >= 1.0
                        || (current.size.width - OVERLAY_WIDTH).abs() >= 1.0
                        || (current.size.height - OVERLAY_HEIGHT).abs() >= 1.0
                    {
                        ns_win.setFrame_display(
                            NSRect::new(
                                NSPoint::new(x, y),
                                NSSize::new(OVERLAY_WIDTH, OVERLAY_HEIGHT),
                            ),
                            false,
                        );
                    }

                    let f = ns_win.frame();
                    let initial_ignores = {
                        let mut st = controller.state.lock();
                        st.visible = true;
                        st.win_frame = (f.origin.x, f.origin.y, f.size.width, f.size.height);
                        let ignores = compute_should_ignore_mouse(&st);
                        st.ignores_mouse = ignores;
                        ignores
                    };
                    ns_win.setIgnoresMouseEvents(initial_ignores);
                    ns_win.orderFrontRegardless();
                    controller.notify.notify_one();

                    tracing::info!(
                        positioned,
                        visible = ns_win.isVisible(),
                        x = f.origin.x,
                        y = f.origin.y,
                        w = f.size.width,
                        h = f.size.height,
                        "Overlay ordered front"
                    );
                }
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window.show();
    }
}

/// Hide the overlay window cleanly on the main thread and pause hit-testing.
pub fn hide_overlay(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::NSWindow;

        let controller = hit_controller();
        {
            let mut st = controller.state.lock();
            st.visible = false;
            st.ignores_mouse = true;
        }

        let win = window.clone();
        let _ = window.run_on_main_thread(move || {
            if let Ok(raw) = win.ns_window() {
                unsafe {
                    let ns_win = &*(raw as *const NSWindow);
                    ns_win.setIgnoresMouseEvents(true);
                    ns_win.orderOut(None);
                }
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window.hide();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_hit_test_maps_top_left_css_rect_to_cocoa_screen_coords_with_rounded_corners() {
        // Window at Cocoa (100, 50), size 584 x 440.
        // Card sits 36px from left, 512px wide, 100px tall, 44px above bottom:
        // top in CSS = 440 - 44 - 100 = 296.
        // In Cocoa screen coords:
        // x in [136, 648], y in [94, 194].
        let win = (100.0, 50.0, 584.0, 440.0);
        let card = CardRect {
            left: 36.0,
            top: 296.0,
            width: 512.0,
            height: 100.0,
        };

        // Inside center of card
        assert!(point_in_card_screen_rect(392.0, 144.0, win, card, 18.0));
        // Inside shadow area below card (y = 70 is below card bottom 94)
        assert!(!point_in_card_screen_rect(392.0, 70.0, win, card, 18.0));
        // Inside transparent area above card (y = 250 is above card top 194)
        assert!(!point_in_card_screen_rect(392.0, 250.0, win, card, 18.0));
        // Inside left shadow margin (x = 120 < 136)
        assert!(!point_in_card_screen_rect(120.0, 144.0, win, card, 18.0));
        // Sharp outer tip of top-left rounded corner (136.5, 193.5) is outside radius 18
        assert!(!point_in_card_screen_rect(136.5, 193.5, win, card, 18.0));
        // Just inside the rounded corner arc (136 + 18, 194 - 18) is inside
        assert!(point_in_card_screen_rect(154.0, 176.0, win, card, 18.0));
    }
}
