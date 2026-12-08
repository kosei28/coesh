use crate::config::{config_path, load_or_create_config};
use crate::macos::permissions::request_permissions;
use crate::orchestrator::AppOrchestrator;
use std::sync::Arc;
use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::App;
use tracing::{info, warn};

pub fn setup_tray(app: &App, orch: Arc<AppOrchestrator>) -> tauri::Result<()> {
    let cfg = orch.current_config();

    let status_item = MenuItem::with_id(
        app,
        "status",
        format!("Hold {} to Dictate / Edit", cfg.shortcut.display_label()),
        false,
        None::<&str>,
    )?;
    let models_item = MenuItem::with_id(
        app,
        "models",
        format!("ASR: {}  •  LLM: {}", cfg.asr.model, cfg.llm.model),
        false,
        None::<&str>,
    )?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let download_item = MenuItem::with_id(
        app,
        "download_models",
        "Models / Download...",
        true,
        None::<&str>,
    )?;
    let perms_item = MenuItem::with_id(
        app,
        "permissions",
        "Check / Request macOS Permissions...",
        true,
        None::<&str>,
    )?;
    let open_cfg_item = MenuItem::with_id(
        app,
        "open_config",
        "Open Config File (config.json)",
        true,
        None::<&str>,
    )?;
    let reload_cfg_item = MenuItem::with_id(
        app,
        "reload_config",
        "Reload Config",
        true,
        None::<&str>,
    )?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Koe", true, Some("CmdOrCtrl+Q"))?;

    let menu = Menu::with_items(
        app,
        &[
            &status_item,
            &models_item,
            &sep1,
            &download_item,
            &perms_item,
            &open_cfg_item,
            &reload_cfg_item,
            &sep2,
            &quit_item,
        ],
    )?;

    let icon = Image::from_bytes(include_bytes!("../icons/tray-icon.png"))
        .unwrap_or_else(|_| app.default_window_icon().unwrap().clone());

    let orch_menu = Arc::clone(&orch);
    TrayIconBuilder::with_id("koe-tray")
        .icon_templated(icon)
        .tooltip("Koe — Voice Input & AI Edit")
        .menu(&menu)
        .on_menu_event(move |app_handle, event| match event.id.as_ref() {
            "download_models" => {
                orch_menu.open_setup_window();
            }
            "permissions" => {
                let status = request_permissions();
                info!(?status, "Checked macOS permissions from tray");
            }
            "open_config" => {
                let path = config_path();
                if let Err(err) = std::process::Command::new("open").arg(&path).spawn() {
                    warn!("Failed to open {}: {err}", path.display());
                }
            }
            "reload_config" => {
                let reloaded = load_or_create_config();
                if let Err(err) = orch_menu.update_config(reloaded) {
                    warn!("Failed to reload config: {err}");
                } else {
                    info!("Reloaded config from disk");
                }
            }
            "quit" => {
                app_handle.exit(0);
            }
            _ => {}
        })
        .build(app)?;

    Ok(())
}
