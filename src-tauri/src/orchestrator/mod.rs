mod llm_flow;
mod model_manager;
mod session;
pub mod state;

pub use state::{
    CapturedShortcutPayload, HudPhase, HudState, SessionMode, SystemStatus, HUD_EVENT_NAME,
    SETTINGS_TAB_EVENT_NAME, SHORTCUT_CAPTURED_EVENT_NAME,
};

use self::state::PendingEditSession;
use crate::asr::{build_asr_provider, AsrProvider};
use crate::audio::capture::AudioCapture;
use crate::config::{save_config, ActiveShortcuts, AppConfig, AsrConfig, LlmConfig};
use crate::llm::{build_llm_provider, LlmProvider};
use crate::macos::hotkey::{HotkeyEvent, INTERCEPT_NONE};
use crate::macos::overlay::{hide_overlay, show_overlay_without_focus};
use crate::macos::permissions::{check_permissions, request_permissions};
use crate::macos::selection::SurroundingContext;
use crate::models::{
    build_setup_state, is_asr_model_ready, is_llm_model_ready, is_llm_spec_ready, llm_model_spec,
    needs_embedded_llm, short_asr_label, short_llm_label, uses_embedded_asr, uses_embedded_llm,
    ModelRuntimeInfo, SetupState, LLM_MODEL_SPECS, SETUP_EVENT_NAME,
};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::info;

pub(crate) struct ActiveSession {
    capture: AudioCapture,
    stop_tx: oneshot::Sender<()>,
}

impl ActiveSession {
    pub fn new(capture: AudioCapture, stop_tx: oneshot::Sender<()>) -> Self {
        Self { capture, stop_tx }
    }

    pub fn stop(self) {
        drop(self.capture);
        let _ = self.stop_tx.send(());
    }
}

pub(crate) fn asr_runtime_changed(prev: &AsrConfig, next: &AsrConfig) -> bool {
    prev.provider != next.provider
        || prev.model != next.model
        || prev.local_model_dir != next.local_model_dir
        || prev.endpoint != next.endpoint
        || prev.api_key != next.api_key
}

pub(crate) fn llm_runtime_changed(prev: &LlmConfig, next: &LlmConfig) -> bool {
    prev.provider != next.provider
        || prev.model != next.model
        || prev.local_model_path != next.local_model_path
        || prev.endpoint != next.endpoint
        || prev.api_key != next.api_key
}

fn build_llm_pair(cfg: &LlmConfig) -> (Arc<dyn LlmProvider>, Arc<dyn LlmProvider>) {
    let polish_cfg = cfg.resolved_polish_config();
    let edit_cfg = cfg.resolved_edit_config();
    let polish = build_llm_provider(&polish_cfg);
    let edit = if !llm_runtime_changed(&polish_cfg, &edit_cfg) {
        Arc::clone(&polish)
    } else {
        build_llm_provider(&edit_cfg)
    };
    (polish, edit)
}

pub struct AppOrchestrator {
    pub(crate) app: AppHandle,
    pub(crate) config: RwLock<AppConfig>,
    pub(crate) shortcuts: Arc<RwLock<ActiveShortcuts>>,
    pub(crate) asr: RwLock<Arc<dyn AsrProvider>>,
    pub(crate) polish_llm: RwLock<Arc<dyn LlmProvider>>,
    pub(crate) edit_llm: RwLock<Arc<dyn LlmProvider>>,
    pub(crate) hud: RwLock<HudState>,
    pub(crate) model_runtime: parking_lot::Mutex<HashMap<String, ModelRuntimeInfo>>,
    pub(crate) model_downloads: parking_lot::Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub(crate) active_session: Mutex<Option<ActiveSession>>,
    pub(crate) active_llm_cancel: parking_lot::Mutex<Option<Arc<AtomicBool>>>,
    pub(crate) pending_edit: parking_lot::Mutex<Option<PendingEditSession>>,
    pub(crate) in_flight_polish_source:
        parking_lot::Mutex<Option<(String, Option<SurroundingContext>)>>,
    pub(crate) key_intercept: Arc<AtomicU8>,
    pub(crate) capture_active: Arc<AtomicBool>,
    pub(crate) capture_target: parking_lot::Mutex<Option<String>>,
    settings_frontend_ready: AtomicBool,
    pending_settings_open: parking_lot::Mutex<Option<Option<String>>>,
    pub(crate) session_seq: AtomicU64,
}

impl AppOrchestrator {
    pub fn new(
        app: AppHandle,
        cfg: AppConfig,
        shortcuts: Arc<RwLock<ActiveShortcuts>>,
    ) -> Arc<Self> {
        let asr = build_asr_provider(&cfg.asr);
        let (polish_llm, edit_llm) = build_llm_pair(&cfg.llm);
        let polish_cfg = cfg.llm.resolved_polish_config();
        let edit_cfg = cfg.llm.resolved_edit_config();
        let perms = check_permissions();

        let hud = HudState {
            visible: false,
            phase: HudPhase::Idle,
            mode: SessionMode::Dictate,
            shortcut_label: cfg.shortcut.display_label(),
            asr_model_label: short_asr_label(&cfg.asr),
            llm_model_label: if cfg.llm.polish_dictation {
                short_llm_label(&polish_cfg)
            } else {
                short_llm_label(&edit_cfg)
            },
            audio_level: 0.0,
            committed_text: String::new(),
            provisional_text: String::new(),
            selected_text: None,
            llm_output: String::new(),
            is_thinking: false,
            error_message: None,
            asr_ready: is_asr_model_ready(&cfg.asr),
            llm_ready: is_llm_model_ready(&polish_cfg) || is_llm_model_ready(&edit_cfg),
            permissions_ok: perms.all_granted(),
        };

        Arc::new(Self {
            app,
            config: RwLock::new(cfg),
            shortcuts,
            asr: RwLock::new(asr),
            polish_llm: RwLock::new(polish_llm),
            edit_llm: RwLock::new(edit_llm),
            hud: RwLock::new(hud),
            model_runtime: parking_lot::Mutex::new(HashMap::new()),
            model_downloads: parking_lot::Mutex::new(HashMap::new()),
            active_session: Mutex::new(None),
            active_llm_cancel: parking_lot::Mutex::new(None),
            pending_edit: parking_lot::Mutex::new(None),
            in_flight_polish_source: parking_lot::Mutex::new(None),
            key_intercept: Arc::new(AtomicU8::new(INTERCEPT_NONE)),
            capture_active: Arc::new(AtomicBool::new(false)),
            capture_target: parking_lot::Mutex::new(None),
            settings_frontend_ready: AtomicBool::new(false),
            pending_settings_open: parking_lot::Mutex::new(None),
            session_seq: AtomicU64::new(0),
        })
    }

    pub fn key_intercept_mode(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.key_intercept)
    }

    pub fn capture_active_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.capture_active)
    }

    pub fn start_shortcut_capture(&self, target: String) {
        *self.capture_target.lock() = Some(target);
        self.capture_active.store(true, Ordering::Release);
    }

    pub fn cancel_shortcut_capture(&self) {
        self.capture_active.store(false, Ordering::Release);
        *self.capture_target.lock() = None;
    }

    pub fn current_config(&self) -> AppConfig {
        self.config.read().clone()
    }

    pub fn current_hud(&self) -> HudState {
        self.hud.read().clone()
    }

    pub fn current_setup_state(&self) -> SetupState {
        let cfg = self.config.read().clone();
        let rt = self.model_runtime.lock().clone();
        build_setup_state(&cfg.asr, &cfg.llm, &rt)
    }

    pub fn open_settings_window(&self, tab: Option<&str>) {
        if !self.settings_frontend_ready.load(Ordering::Acquire) {
            *self.pending_settings_open.lock() = Some(tab.map(str::to_string));
            return;
        }
        self.present_settings_window(tab);
    }

    /// Signaled by the Settings webview after initial CSS/data paint to avoid startup flash.
    pub fn on_settings_frontend_ready(&self) {
        self.settings_frontend_ready.store(true, Ordering::Release);
        if let Some(tab) = self.pending_settings_open.lock().take() {
            self.present_settings_window(tab.as_deref());
        }
    }

    fn present_settings_window(&self, tab: Option<&str>) {
        let _ = self.app.emit(SETUP_EVENT_NAME, self.current_setup_state());
        if let Some(target_tab) = tab {
            let _ = self.app.emit(SETTINGS_TAB_EVENT_NAME, target_tab);
        }
        if let Some(win) = self.app.get_webview_window("settings") {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }

    /// Hot-swap configuration and persist `config.json`.
    /// Only rebuilds ASR/LLM runtimes when provider/model/path/endpoint/key actually change,
    /// keeping loaded GPU weights warm across UI, prompt, and shortcut edits.
    pub fn update_config(self: &Arc<Self>, new_cfg: AppConfig) -> anyhow::Result<AppConfig> {
        let prev_cfg = self.config.read().clone();

        let asr_changed = asr_runtime_changed(&prev_cfg.asr, &new_cfg.asr);
        if asr_changed
            && uses_embedded_asr(&prev_cfg.asr)
            && uses_embedded_asr(&new_cfg.asr)
            && !is_asr_model_ready(&new_cfg.asr)
            && is_asr_model_ready(&prev_cfg.asr)
        {
            anyhow::bail!(
                "選択した音声認識モデルは未ダウンロードです。先にモデルタブからダウンロードしてください。"
            );
        }

        let prev_polish = prev_cfg.llm.resolved_polish_config();
        let next_polish = new_cfg.llm.resolved_polish_config();
        let prev_edit = prev_cfg.llm.resolved_edit_config();
        let next_edit = new_cfg.llm.resolved_edit_config();

        let polish_changed = llm_runtime_changed(&prev_polish, &next_polish);
        let edit_changed = llm_runtime_changed(&prev_edit, &next_edit);

        for (changed, prev_slot, next_slot) in [
            (polish_changed, &prev_polish, &next_polish),
            (edit_changed, &prev_edit, &next_edit),
        ] {
            if changed
                && uses_embedded_llm(prev_slot)
                && uses_embedded_llm(next_slot)
                && !is_llm_model_ready(next_slot)
                && is_llm_model_ready(prev_slot)
            {
                anyhow::bail!(
                    "選択した LLM モデルは未ダウンロードです。先にモデルタブからダウンロードしてください。"
                );
            }
        }

        let prev_embedded_needed = needs_embedded_llm(&prev_cfg.llm);
        let next_embedded_needed = needs_embedded_llm(&new_cfg.llm);

        save_config(&new_cfg)?;
        *self.shortcuts.write() = ActiveShortcuts::from_config(&new_cfg);
        *self.config.write() = new_cfg.clone();

        if asr_changed {
            *self.asr.write() = build_asr_provider(&new_cfg.asr);
            if uses_embedded_asr(&new_cfg.asr) && is_asr_model_ready(&new_cfg.asr) {
                let orch_warm = Arc::clone(self);
                tauri::async_runtime::spawn(async move {
                    orch_warm.preload_active_asr().await;
                });
            }
        }

        if !next_embedded_needed && prev_embedded_needed {
            let (new_polish, new_edit) = build_llm_pair(&new_cfg.llm);
            *self.polish_llm.write() = new_polish;
            *self.edit_llm.write() = new_edit;
            let mut rt = self.model_runtime.lock();
            for spec in LLM_MODEL_SPECS {
                if let Some(entry) = rt.get_mut(spec.id) {
                    entry.is_loaded = false;
                    entry.is_loading = false;
                }
            }
        } else if polish_changed || edit_changed {
            let cur_polish = self.polish_llm.read().clone();
            let cur_edit = self.edit_llm.read().clone();
            let new_polish = if !polish_changed {
                Arc::clone(&cur_polish)
            } else if !llm_runtime_changed(&prev_edit, &next_polish) {
                Arc::clone(&cur_edit)
            } else {
                build_llm_provider(&next_polish)
            };
            let new_edit = if !edit_changed {
                cur_edit
            } else if !llm_runtime_changed(&next_polish, &next_edit) {
                Arc::clone(&new_polish)
            } else if !llm_runtime_changed(&prev_polish, &next_edit) {
                cur_polish
            } else {
                build_llm_provider(&next_edit)
            };
            *self.polish_llm.write() = new_polish;
            *self.edit_llm.write() = new_edit;
            if !next_embedded_needed {
                let mut rt = self.model_runtime.lock();
                for spec in LLM_MODEL_SPECS {
                    if let Some(entry) = rt.get_mut(spec.id) {
                        entry.is_loaded = false;
                        entry.is_loading = false;
                    }
                }
            }
        }

        if next_embedded_needed
            && is_llm_spec_ready(llm_model_spec(&new_cfg.llm), &new_cfg.llm)
            && (!prev_embedded_needed
                || (polish_changed && uses_embedded_llm(&next_polish))
                || (edit_changed && uses_embedded_llm(&next_edit)))
        {
            let orch_warm = Arc::clone(self);
            tauri::async_runtime::spawn(async move {
                orch_warm.preload_active_llm().await;
            });
        }

        {
            let mut hud = self.hud.write();
            hud.shortcut_label = new_cfg.shortcut.display_label();
            hud.asr_model_label = short_asr_label(&new_cfg.asr);
            hud.llm_model_label = if new_cfg.llm.polish_dictation {
                short_llm_label(&next_polish)
            } else {
                short_llm_label(&next_edit)
            };
            hud.asr_ready = is_asr_model_ready(&new_cfg.asr);
            hud.llm_ready = is_llm_model_ready(&next_polish) || is_llm_model_ready(&next_edit);
        }
        self.emit_hud();
        self.emit_setup();
        Ok(new_cfg)
    }

    pub async fn system_status(&self) -> SystemStatus {
        let perms = check_permissions();
        let cfg = self.config.read().clone();
        let asr = self.asr.read().clone();
        let llm = if cfg.llm.polish_dictation {
            self.polish_llm.read().clone()
        } else {
            self.edit_llm.read().clone()
        };
        let (asr_health, llm_health) = tokio::join!(asr.health_check(), llm.health_check());

        {
            let mut hud = self.hud.write();
            hud.asr_ready = asr_health.ready;
            hud.llm_ready = llm_health.ready;
            hud.permissions_ok = perms.all_granted();
        }
        self.emit_hud();

        SystemStatus {
            permissions: perms,
            asr: asr_health,
            llm: llm_health,
            config_path: crate::config::config_path().to_string_lossy().to_string(),
        }
    }

    pub fn spawn_background_loops(
        self: &Arc<Self>,
        mut hotkey_rx: mpsc::UnboundedReceiver<HotkeyEvent>,
    ) {
        let orch = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            while let Some(ev) = hotkey_rx.recv().await {
                match ev {
                    HotkeyEvent::Pressed => orch.on_hotkey_pressed().await,
                    HotkeyEvent::Released => orch.on_hotkey_released().await,
                    HotkeyEvent::ConfirmEdit => orch.on_confirm_edit().await,
                    HotkeyEvent::CancelEdit => orch.on_cancel_edit().await,
                    HotkeyEvent::Captured(shortcut) => {
                        if let Some(target) = orch.capture_target.lock().take() {
                            let _ = orch.app.emit(
                                SHORTCUT_CAPTURED_EVENT_NAME,
                                CapturedShortcutPayload { target, shortcut },
                            );
                        }
                    }
                }
            }
        });

        let orch_boot = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            let perms = request_permissions();
            let cfg = orch_boot.current_config();
            let st = orch_boot.current_setup_state();
            if st.needs_download {
                info!("Embedded models missing; queuing Settings window on Models tab");
                orch_boot.open_settings_window(Some("models"));
            } else if cfg.open_settings_on_startup {
                let initial_tab = if !perms.all_granted() {
                    "permissions"
                } else {
                    "general"
                };
                info!(initial_tab, "Queuing Settings window on startup");
                orch_boot.open_settings_window(Some(initial_tab));
            }
            orch_boot.preload_active_asr().await;
            orch_boot.preload_active_llm().await;
        });

        let orch_health = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            loop {
                let _ = orch_health.system_status().await;
                tokio::time::sleep(Duration::from_secs(12)).await;
            }
        });
    }

    pub(crate) fn show_error(self: &Arc<Self>, seq: u64, msg: String) {
        {
            let mut hud = self.hud.write();
            hud.visible = true;
            hud.phase = HudPhase::Error;
            hud.audio_level = 0.0;
            hud.is_thinking = false;
            hud.error_message = Some(msg);
        }
        self.show_overlay();
        self.emit_hud();
        self.schedule_hide(seq, Duration::from_millis(3_500));
    }

    pub(crate) fn hide_overlay_now(&self) {
        {
            let mut hud = self.hud.write();
            hud.visible = false;
            hud.phase = HudPhase::Idle;
            hud.audio_level = 0.0;
            hud.is_thinking = false;
        }
        self.emit_hud();
        if let Some(win) = self.app.get_webview_window("overlay") {
            hide_overlay(&win);
        }
    }

    fn schedule_hide(self: &Arc<Self>, seq: u64, delay: Duration) {
        let orch = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(delay).await;
            if orch.session_seq.load(Ordering::SeqCst) == seq {
                orch.hide_overlay_now();
            }
        });
    }

    pub(crate) fn show_overlay(&self) {
        if let Some(win) = self.app.get_webview_window("overlay") {
            show_overlay_without_focus(&win);
        }
    }

    pub(crate) fn emit_hud(&self) {
        let snapshot = self.hud.read().clone();
        let _ = self.app.emit(HUD_EVENT_NAME, snapshot);
    }

    pub(crate) fn emit_setup(&self) {
        let snapshot = self.current_setup_state();
        let _ = self.app.emit(SETUP_EVENT_NAME, snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_runtime_changed_ignores_non_runtime_fields() {
        let base = AsrConfig::default();
        let mut ui_only = base.clone();
        ui_only.language = Some("en".to_string());
        ui_only.output_mode = "verbatim".to_string();
        assert!(!asr_runtime_changed(&base, &ui_only));

        let mut model_changed = base.clone();
        model_changed.model = "cohere_2b".to_string();
        assert!(asr_runtime_changed(&base, &model_changed));

        let mut provider_changed = base.clone();
        provider_changed.provider = "openai_compatible".to_string();
        assert!(asr_runtime_changed(&base, &provider_changed));

        let mut key_changed = base.clone();
        key_changed.api_key = Some("sk-test".to_string());
        assert!(asr_runtime_changed(&base, &key_changed));
    }

    #[test]
    fn llm_runtime_changed_ignores_prompt_and_decoding_fields() {
        let base = LlmConfig::default();
        let mut prompt_only = base.clone();
        prompt_only.edit_temperature = 0.7;
        prompt_only.polish_temperature = 0.3;
        prompt_only.edit_reasoning = !base.edit_reasoning;
        prompt_only.edit_enabled = !base.edit_enabled;
        prompt_only.polish_system_prompt = "custom".to_string();
        assert!(!llm_runtime_changed(&base, &prompt_only));

        let mut endpoint_changed = base.clone();
        endpoint_changed.endpoint = "http://localhost:9000".to_string();
        assert!(llm_runtime_changed(&base, &endpoint_changed));

        let mut path_changed = base.clone();
        path_changed.local_model_path = Some("/tmp/model.gguf".to_string());
        assert!(llm_runtime_changed(&base, &path_changed));
    }
}
