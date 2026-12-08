use tauri::WebviewWindow;

/// Configure the Tauri overlay window on macOS so it floats above all Spaces
/// and full-screen apps without ever stealing keyboard focus from the active input field.
pub fn configure_non_activating_overlay(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSColor, NSWindow, NSWindowCollectionBehavior};

        if let Ok(raw) = window.ns_window() {
            unsafe {
                let ns_win = &*(raw as *const NSWindow);
                ns_win.setLevel(101);
                ns_win.setOpaque(false);
                ns_win.setBackgroundColor(Some(&NSColor::clearColor()));
                ns_win.setHasShadow(false);
                ns_win.setHidesOnDeactivate(false);
                ns_win.setIgnoresMouseEvents(true);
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
                            let y = visible.origin.y + 44.0;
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
