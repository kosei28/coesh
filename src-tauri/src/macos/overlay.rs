use tauri::WebviewWindow;

const OVERLAY_WIDTH: f64 = 512.0;
const OVERLAY_BOTTOM_MARGIN: f64 = 52.0;

/// Configure the Tauri overlay window on macOS so it floats above all Spaces
/// and full-screen apps without stealing keyboard focus, with an exact card-sized frame
/// that blocks mouse click-through over the visible HUD.
pub fn configure_non_activating_overlay(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSColor, NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask};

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
                ns_win.setIgnoresMouseEvents(false);
                ns_win.setCollectionBehavior(
                    NSWindowCollectionBehavior::CanJoinAllSpaces
                        | NSWindowCollectionBehavior::FullScreenAuxiliary
                        | NSWindowCollectionBehavior::Stationary
                        | NSWindowCollectionBehavior::IgnoresCycle,
                );
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
    }
}

/// Resize the overlay window tightly to the HUD card's rendered height while keeping the
/// bottom edge anchored at `OVERLAY_BOTTOM_MARGIN` above the Dock.
pub fn resize_overlay_height(window: &WebviewWindow, height: f64) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSScreen, NSWindow};
        use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize};

        let clamped_h = height.clamp(60.0, 320.0).ceil();
        let win = window.clone();
        let _ = window.run_on_main_thread(move || {
            if let Ok(raw) = win.ns_window() {
                unsafe {
                    let ns_win = &*(raw as *const NSWindow);
                    let current = ns_win.frame();
                    let (x, y) = if let Some(mtm) = MainThreadMarker::new() {
                        if let Some(screen) = NSScreen::mainScreen(mtm) {
                            let visible = screen.visibleFrame();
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

                    if (current.size.height - clamped_h).abs() >= 1.0
                        || (current.size.width - OVERLAY_WIDTH).abs() >= 1.0
                        || (current.origin.x - x).abs() >= 1.0
                        || (current.origin.y - y).abs() >= 1.0
                    {
                        let rect = NSRect::new(
                            NSPoint::new(x, y),
                            NSSize::new(OVERLAY_WIDTH, clamped_h),
                        );
                        ns_win.setFrame_display(rect, true);
                    }
                }
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (window, height);
    }
}

/// Show the overlay window positioned at bottom-center of the active screen WITHOUT
/// activating Koe or stealing focus from the foreground application.
pub fn show_overlay_without_focus(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSScreen, NSWindow};
        use objc2_foundation::{MainThreadMarker, NSPoint};

        let win = window.clone();
        let _ = window.run_on_main_thread(move || {
            if let Ok(raw) = win.ns_window() {
                unsafe {
                    let ns_win = &*(raw as *const NSWindow);
                    let mut positioned = false;
                    if let Some(mtm) = MainThreadMarker::new() {
                        if let Some(screen) = NSScreen::mainScreen(mtm) {
                            let visible = screen.visibleFrame();
                            let win_frame = ns_win.frame();
                            let x = visible.origin.x
                                + (visible.size.width - win_frame.size.width) * 0.5;
                            let y = visible.origin.y + OVERLAY_BOTTOM_MARGIN;
                            ns_win.setFrameOrigin(NSPoint::new(x, y));
                            positioned = true;
                        }
                    }
                    ns_win.orderFrontRegardless();
                    let f = ns_win.frame();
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

/// Hide the overlay window cleanly on the main thread.
pub fn hide_overlay(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::NSWindow;

        let win = window.clone();
        let _ = window.run_on_main_thread(move || {
            if let Ok(raw) = win.ns_window() {
                unsafe {
                    let ns_win = &*(raw as *const NSWindow);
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
