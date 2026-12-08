use crate::orchestrator::AppOrchestrator;
use std::sync::Arc;
use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::App;

pub fn setup_tray(app: &App, orch: Arc<AppOrchestrator>) -> tauri::Result<()> {
    let settings_item = MenuItem::with_id(
        app,
        "open_settings",
        "設定...",
        true,
        Some("CmdOrCtrl+,"),
    )?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, "quit", "Koe を終了", true, Some("CmdOrCtrl+Q"))?;

    let menu = Menu::with_items(app, &[&settings_item, &sep, &quit_item])?;

    let icon = Image::from_bytes(include_bytes!("../icons/tray-icon.png"))
        .unwrap_or_else(|_| app.default_window_icon().unwrap().clone());

    let orch_menu = Arc::clone(&orch);
    TrayIconBuilder::with_id("koe-tray")
        .icon_templated(icon)
        .tooltip("Koe")
        .menu(&menu)
        .on_menu_event(move |app_handle, event| match event.id.as_ref() {
            "open_settings" => {
                orch_menu.open_settings_window(None);
            }
            "quit" => {
                app_handle.exit(0);
            }
            _ => {}
        })
        .build(app)?;

    Ok(())
}
