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
    let quit_item = MenuItem::with_id(app, "quit", "coesh を終了", true, Some("CmdOrCtrl+Q"))?;

    let menu = Menu::with_items(app, &[&settings_item, &sep, &quit_item])?;

    let orch_menu = Arc::clone(&orch);
    let mut builder = TrayIconBuilder::with_id("coesh-tray")
        .tooltip("coesh")
        .menu(&menu)
        .on_menu_event(move |app_handle, event| match event.id.as_ref() {
            "open_settings" => {
                orch_menu.open_settings_window(None);
            }
            "quit" => {
                app_handle.exit(0);
            }
            _ => {}
        });
    if let Some(icon) = Image::from_bytes(include_bytes!("../icons/tray-icon.png"))
        .ok()
        .or_else(|| app.default_window_icon().cloned())
    {
        builder = builder.icon_templated(icon);
    }
    builder.build(app)?;

    Ok(())
}
