pub mod asr;
pub mod audio;
pub mod config;
pub mod llm;
pub mod macos;
pub mod models;
pub mod orchestrator;
pub mod tray;

use crate::config::{config_path, load_or_create_config, ActiveShortcuts, AppConfig};
use crate::macos::hotkey::{spawn_hotkey_listener, HotkeyEvent};
use crate::macos::overlay::{configure_non_activating_overlay, set_overlay_card_rect};
use crate::macos::permissions::{
    check_permissions, open_permission_settings, request_permissions, PermissionStatus,
};
use crate::models::SetupState;
use crate::orchestrator::{AppOrchestrator, HudState, SystemStatus};
use parking_lot::RwLock;
use std::sync::Arc;
use tauri::{Manager, State};
use tokio::sync::mpsc;
use tracing::{info, warn};

struct AppState {
    orchestrator: Arc<AppOrchestrator>,
}

#[tauri::command]
fn log_frontend(message: String) {
    info!(target: "koe_frontend", "{message}");
}

#[tauri::command]
fn get_hud_state(state: State<'_, AppState>) -> HudState {
    info!("Frontend connected (get_hud_state)");
    state.orchestrator.current_hud()
}

#[tauri::command]
fn get_setup_state(state: State<'_, AppState>) -> SetupState {
    state.orchestrator.current_setup_state()
}

#[tauri::command]
fn start_model_download(state: State<'_, AppState>) -> Result<SetupState, String> {
    state.orchestrator.start_model_download()
}

#[tauri::command]
fn download_model(state: State<'_, AppState>, model_id: String) -> Result<SetupState, String> {
    state.orchestrator.download_model(model_id)
}

#[tauri::command]
fn cancel_model_download(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<SetupState, String> {
    state.orchestrator.cancel_model_download(&model_id)
}

#[tauri::command]
async fn delete_model(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<SetupState, String> {
    state.orchestrator.delete_model(model_id).await
}

#[tauri::command]
fn activate_model(state: State<'_, AppState>, model_id: String) -> Result<AppConfig, String> {
    state.orchestrator.activate_model(model_id)
}

#[tauri::command]
fn dismiss_setup(state: State<'_, AppState>) {
    state.orchestrator.dismiss_setup_window();
}

#[tauri::command]
fn open_settings_window(state: State<'_, AppState>, tab: Option<String>) {
    state.orchestrator.open_settings_window(tab.as_deref());
}

#[tauri::command]
fn settings_window_ready(state: State<'_, AppState>) {
    state.orchestrator.on_settings_frontend_ready();
}

#[tauri::command]
fn get_default_config() -> AppConfig {
    AppConfig::default()
}

#[tauri::command]
fn start_shortcut_capture(state: State<'_, AppState>, target: String) {
    state.orchestrator.start_shortcut_capture(target);
}

#[tauri::command]
fn cancel_shortcut_capture(state: State<'_, AppState>) {
    state.orchestrator.cancel_shortcut_capture();
}

#[tauri::command]
async fn confirm_edit(state: State<'_, AppState>) -> Result<(), String> {
    state.orchestrator.confirm_edit().await;
    Ok(())
}

#[tauri::command]
async fn cancel_edit(state: State<'_, AppState>) -> Result<(), String> {
    state.orchestrator.cancel_edit().await;
    Ok(())
}

#[tauri::command]
fn update_overlay_card_rect(
    app: tauri::AppHandle,
    left: f64,
    top: f64,
    width: f64,
    height: f64,
) {
    if let Some(win) = app.get_webview_window("overlay") {
        set_overlay_card_rect(&win, left, top, width, height);
    }
}

#[tauri::command]
fn get_config(state: State<'_, AppState>) -> AppConfig {
    state.orchestrator.current_config()
}

#[tauri::command]
fn update_config(state: State<'_, AppState>, config: AppConfig) -> Result<AppConfig, String> {
    state
        .orchestrator
        .update_config(config)
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_system_status(state: State<'_, AppState>) -> Result<SystemStatus, String> {
    Ok(state.orchestrator.system_status().await)
}

#[tauri::command]
fn check_macos_permissions() -> PermissionStatus {
    check_permissions()
}

#[tauri::command]
fn request_macos_permissions() -> PermissionStatus {
    request_permissions()
}

#[tauri::command]
fn open_macos_permission_settings(section: String) -> Result<(), String> {
    open_permission_settings(&section)
}

#[tauri::command]
fn open_config_file() -> Result<String, String> {
    let path = config_path();
    std::process::Command::new("open")
        .arg(&path)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
fn open_models_dir() -> Result<String, String> {
    let dir = crate::config::models_base_dir();
    let _ = std::fs::create_dir_all(&dir);
    std::process::Command::new("open")
        .arg(&dir)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(dir.to_string_lossy().to_string())
}

struct TeeWriter {
    file: Option<std::sync::Arc<std::sync::Mutex<std::fs::File>>>,
}

impl std::io::Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let _ = std::io::stderr().write_all(buf);
        if let Some(f) = &self.file {
            if let Ok(mut guard) = f.lock() {
                let _ = guard.write_all(buf);
                let _ = guard.flush();
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let _ = std::io::stderr().flush();
        if let Some(f) = &self.file {
            if let Ok(mut guard) = f.lock() {
                let _ = guard.flush();
            }
        }
        Ok(())
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let log_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join("koe.log"));
    let log_file = log_path
        .as_ref()
        .and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
        })
        .map(|f| std::sync::Arc::new(std::sync::Mutex::new(f)));

    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || TeeWriter {
            file: log_file.clone(),
        })
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = load_or_create_config();
    let shortcuts = Arc::new(RwLock::new(ActiveShortcuts::from_config(&cfg)));

    let app = tauri::Builder::default()
        .setup(move |app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);

            if let Some(overlay) = app.get_webview_window("overlay") {
                configure_non_activating_overlay(&overlay);
            }

            let orchestrator =
                AppOrchestrator::new(app.handle().clone(), cfg.clone(), Arc::clone(&shortcuts));

            // Hide instead of destroying the Settings window when user clicks the close button
            if let Some(settings_win) = app.get_webview_window("settings") {
                let win_clone = settings_win.clone();
                let orch_close = Arc::clone(&orchestrator);
                settings_win.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        orch_close.cancel_shortcut_capture();
                        let _ = win_clone.hide();
                    }
                });
            }

            tray::setup_tray(app, Arc::clone(&orchestrator))?;

            let (hotkey_tx, hotkey_rx) = mpsc::unbounded_channel::<HotkeyEvent>();
            if let Err(err) = spawn_hotkey_listener(
                Arc::clone(&shortcuts),
                orchestrator.key_intercept_mode(),
                orchestrator.capture_active_flag(),
                hotkey_tx,
            ) {
                warn!("Global hotkey listener could not start yet: {err}");
                let _ = request_permissions();
            }

            orchestrator.spawn_background_loops(hotkey_rx);

            app.manage(AppState { orchestrator });

            info!(
                shortcut = %cfg.shortcut.display_label(),
                asr_provider = %cfg.asr.provider,
                asr_model = %cfg.asr.model,
                llm_provider = %cfg.llm.provider,
                llm_model = %cfg.llm.model,
                "Koe initialized (embedded runtimes)"
            );
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            log_frontend,
            get_hud_state,
            get_setup_state,
            start_model_download,
            download_model,
            cancel_model_download,
            delete_model,
            activate_model,
            dismiss_setup,
            open_settings_window,
            settings_window_ready,
            confirm_edit,
            cancel_edit,
            update_overlay_card_rect,
            get_config,
            get_default_config,
            update_config,
            start_shortcut_capture,
            cancel_shortcut_capture,
            get_system_status,
            check_macos_permissions,
            request_macos_permissions,
            open_macos_permission_settings,
            open_config_file,
            open_models_dir,
        ])
        .build(tauri::generate_context!())
        .expect("Failed to build Koe Tauri application");

    app.run(|_app_handle, _event| {});
}
