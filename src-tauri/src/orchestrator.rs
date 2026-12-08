use crate::asr::{
    build_asr_provider, join_transcript_segments, AsrProvider, ProviderHealth, TranscribeOptions,
};
use crate::audio::capture::AudioCapture;
use crate::audio::vad::{NaturalSegmenter, SegmentEvent};
use crate::config::{save_config, ActiveShortcuts, AppConfig, InputConfig, ShortcutConfig};
use crate::llm::{build_llm_provider, EditRequest, EditTurn, LlmProvider, StreamEvent};
use crate::macos::hotkey::{
    HotkeyEvent, INTERCEPT_ESC_ONLY, INTERCEPT_NONE, INTERCEPT_REVIEW, INTERCEPT_VOICE_INPUT,
};
use crate::macos::overlay::{hide_overlay, show_overlay_without_focus};
use crate::macos::paste::insert_text_into_active_field;
use crate::macos::permissions::{check_permissions, request_permissions, PermissionStatus};
use crate::macos::selection::get_selected_text;
use crate::models::{
    build_setup_state, download_asr_model, download_llm_model, is_asr_model_ready,
    is_llm_model_ready, uses_embedded_asr, uses_embedded_llm, ModelItemStatus, SetupPhase,
    SetupState, SETUP_EVENT_NAME,
};
use parking_lot::RwLock;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{error, info, warn};

pub const HUD_EVENT_NAME: &str = "koe:hud-state";
pub const SETTINGS_TAB_EVENT_NAME: &str = "koe:settings-tab";
pub const SHORTCUT_CAPTURED_EVENT_NAME: &str = "koe:shortcut-captured";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CapturedShortcutPayload {
    pub target: String,
    pub shortcut: ShortcutConfig,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HudPhase {
    Idle,
    Listening,
    Polishing,
    Editing,
    Reviewing,
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    Dictate,
    Edit,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HudState {
    pub visible: bool,
    pub phase: HudPhase,
    pub mode: SessionMode,
    pub shortcut_label: String,
    pub asr_model_label: String,
    pub llm_model_label: String,
    pub audio_level: f32,
    pub committed_text: String,
    pub provisional_text: String,
    pub selected_text: Option<String>,
    pub llm_output: String,
    pub is_thinking: bool,
    pub error_message: Option<String>,
    pub asr_ready: bool,
    pub llm_ready: bool,
    pub permissions_ok: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemStatus {
    pub permissions: PermissionStatus,
    pub asr: ProviderHealth,
    pub llm: ProviderHealth,
    pub config_path: String,
}

struct ActiveSession {
    _capture: AudioCapture,
    stop_tx: oneshot::Sender<()>,
}

#[derive(Debug, Clone)]
struct PendingEditSession {
    original_text: String,
    current_draft: String,
    /// Ordered history of edits while the floating HUD stays open (cleared on Enter/Esc).
    turns: Vec<EditTurn>,
    /// Instruction currently streaming when interrupted mid-edit.
    in_flight_instruction: Option<String>,
    input_cfg: InputConfig,
}

pub struct AppOrchestrator {
    app: AppHandle,
    config: RwLock<AppConfig>,
    shortcuts: Arc<RwLock<ActiveShortcuts>>,
    asr: RwLock<Arc<dyn AsrProvider>>,
    llm: RwLock<Arc<dyn LlmProvider>>,
    hud: RwLock<HudState>,
    setup: RwLock<SetupState>,
    download_running: AtomicBool,
    active_session: Mutex<Option<ActiveSession>>,
    active_llm_cancel: parking_lot::Mutex<Option<Arc<AtomicBool>>>,
    pending_edit: parking_lot::Mutex<Option<PendingEditSession>>,
    /// Unpolished dictation transcript held while `HudPhase::Polishing` is running, so pressing
    /// the shortcut again during polishing preserves the pre-polish text and appends new speech.
    in_flight_polish_source: parking_lot::Mutex<Option<String>>,
    key_intercept: Arc<AtomicU8>,
    capture_active: Arc<AtomicBool>,
    capture_target: parking_lot::Mutex<Option<String>>,
    session_seq: AtomicU64,
}

impl AppOrchestrator {
    pub fn new(
        app: AppHandle,
        cfg: AppConfig,
        shortcuts: Arc<RwLock<ActiveShortcuts>>,
    ) -> Arc<Self> {
        let asr = build_asr_provider(&cfg.asr);
        let llm = build_llm_provider(&cfg.llm);
        let perms = check_permissions();
        let setup_state = build_setup_state(&cfg.asr, &cfg.llm);

        let hud = HudState {
            visible: false,
            phase: HudPhase::Idle,
            mode: SessionMode::Dictate,
            shortcut_label: cfg.shortcut.display_label(),
            asr_model_label: short_asr_label(&cfg.asr.model),
            llm_model_label: short_llm_label(&cfg.llm.model),
            audio_level: 0.0,
            committed_text: String::new(),
            provisional_text: String::new(),
            selected_text: None,
            llm_output: String::new(),
            is_thinking: false,
            error_message: None,
            asr_ready: is_asr_model_ready(&cfg.asr),
            llm_ready: is_llm_model_ready(&cfg.llm),
            permissions_ok: perms.accessibility && perms.input_monitoring && perms.microphone,
        };

        Arc::new(Self {
            app,
            config: RwLock::new(cfg),
            shortcuts,
            asr: RwLock::new(asr),
            llm: RwLock::new(llm),
            hud: RwLock::new(hud),
            setup: RwLock::new(setup_state),
            download_running: AtomicBool::new(false),
            active_session: Mutex::new(None),
            active_llm_cancel: parking_lot::Mutex::new(None),
            pending_edit: parking_lot::Mutex::new(None),
            in_flight_polish_source: parking_lot::Mutex::new(None),
            key_intercept: Arc::new(AtomicU8::new(INTERCEPT_NONE)),
            capture_active: Arc::new(AtomicBool::new(false)),
            capture_target: parking_lot::Mutex::new(None),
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
        if !self.download_running.load(Ordering::Acquire) {
            let cfg = self.config.read();
            *self.setup.write() = build_setup_state(&cfg.asr, &cfg.llm);
        }
        self.setup.read().clone()
    }

    pub fn open_settings_window(&self, tab: Option<&str>) {
        let state = self.current_setup_state();
        let _ = self.app.emit(SETUP_EVENT_NAME, state);
        if let Some(target_tab) = tab {
            let _ = self.app.emit(SETTINGS_TAB_EVENT_NAME, target_tab);
        }
        if let Some(win) = self.app.get_webview_window("settings") {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }

    pub fn open_setup_window(&self) {
        self.open_settings_window(Some("models"));
    }

    pub fn dismiss_setup_window(&self) {
        if let Some(win) = self.app.get_webview_window("settings") {
            let _ = win.hide();
        }
    }

    pub async fn confirm_edit(self: &Arc<Self>) {
        self.on_confirm_edit().await;
    }

    pub async fn cancel_edit(self: &Arc<Self>) {
        self.on_cancel_edit().await;
    }

    /// Start downloading all missing embedded models after explicit user confirmation.
    pub fn start_model_download(self: &Arc<Self>) -> Result<SetupState, String> {
        if self.download_running.swap(true, Ordering::AcqRel) {
            return Ok(self.setup.read().clone());
        }

        let cfg = self.config.read().clone();
        {
            let mut st = self.setup.write();
            *st = build_setup_state(&cfg.asr, &cfg.llm);
            st.phase = SetupPhase::Downloading;
            st.error_message = None;
        }
        self.emit_setup();

        let orch = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            let res = orch.run_model_downloads(cfg).await;
            orch.download_running.store(false, Ordering::Release);
            match res {
                Ok(()) => {
                    {
                        let mut st = orch.setup.write();
                        st.phase = SetupPhase::Loading;
                        st.needs_download = false;
                    }
                    orch.emit_setup();

                    // Preload ASR immediately, then warm up LLM in the background
                    let asr = orch.asr.read().clone();
                    if let Err(err) = asr.preload().await {
                        warn!("ASR preload warning after download: {err}");
                    }
                    let llm = orch.llm.read().clone();
                    let orch_llm = Arc::clone(&orch);
                    tauri::async_runtime::spawn(async move {
                        if let Err(err) = llm.preload().await {
                            warn!("LLM preload warning after download: {err}");
                        }
                        let _ = orch_llm.system_status().await;
                    });

                    let _ = orch.system_status().await;
                    {
                        let mut st = orch.setup.write();
                        st.phase = SetupPhase::Ready;
                        st.needs_download = false;
                    }
                    orch.emit_setup();
                    // Keep the setup window open in Ready state so the user can review completion
                    // and dismiss it explicitly.
                }
                Err(err) => {
                    error!("Model download failed: {err:#}");
                    {
                        let mut st = orch.setup.write();
                        st.phase = SetupPhase::Error;
                        st.error_message = Some(format!("{err:#}"));
                    }
                    orch.emit_setup();
                }
            }
        });

        Ok(self.setup.read().clone())
    }

    async fn run_model_downloads(self: &Arc<Self>, cfg: AppConfig) -> anyhow::Result<()> {
        let client = reqwest::Client::builder()
            .user_agent("Koe/0.1 (macOS)")
            .build()?;

        // 1. Cohere Transcribe 2 Nano ONNX (~459 MiB)
        if uses_embedded_asr(&cfg.asr) && !is_asr_model_ready(&cfg.asr) {
            let orch_p = Arc::clone(self);
            download_asr_model(&client, &cfg.asr, move |status, done, total, speed| {
                orch_p.update_model_progress("asr", status, done, total, speed);
            })
            .await?;
        }

        // 2. Gemma 4 E4B GGUF (~4.64 GiB)
        if uses_embedded_llm(&cfg.llm) && !is_llm_model_ready(&cfg.llm) {
            let orch_p = Arc::clone(self);
            download_llm_model(&client, &cfg.llm, move |status, done, total, speed| {
                orch_p.update_model_progress("llm", status, done, total, speed);
            })
            .await?;
        }

        Ok(())
    }

    fn update_model_progress(
        &self,
        model_id: &str,
        status: ModelItemStatus,
        done: u64,
        total: u64,
        speed: u64,
    ) {
        {
            let mut st = self.setup.write();
            if let Some(item) = st.models.iter_mut().find(|m| m.id == model_id) {
                item.status = status;
                item.downloaded_bytes = done;
                item.total_bytes = total;
                item.speed_bps = speed;
            }
        }
        self.emit_setup();
    }

    /// Hot-swap shortcut, ASR provider, and/or LLM provider and persist `config.json`.
    /// Only rebuilds ASR/LLM runtime instances when provider/model/path/endpoint/key actually change,
    /// so tweaking UI, reasoning, prompts, or shortcut settings never drops loaded Metal GPU models.
    pub fn update_config(&self, new_cfg: AppConfig) -> anyhow::Result<AppConfig> {
        let prev_cfg = self.config.read().clone();
        save_config(&new_cfg)?;
        *self.shortcuts.write() = ActiveShortcuts::from_config(&new_cfg);

        let asr_runtime_changed = prev_cfg.asr.provider != new_cfg.asr.provider
            || prev_cfg.asr.model != new_cfg.asr.model
            || prev_cfg.asr.local_model_dir != new_cfg.asr.local_model_dir
            || prev_cfg.asr.endpoint != new_cfg.asr.endpoint
            || prev_cfg.asr.api_key != new_cfg.asr.api_key;
        if asr_runtime_changed {
            *self.asr.write() = build_asr_provider(&new_cfg.asr);
        }

        let llm_runtime_changed = prev_cfg.llm.provider != new_cfg.llm.provider
            || prev_cfg.llm.model != new_cfg.llm.model
            || prev_cfg.llm.local_model_path != new_cfg.llm.local_model_path
            || prev_cfg.llm.endpoint != new_cfg.llm.endpoint
            || prev_cfg.llm.api_key != new_cfg.llm.api_key;
        if llm_runtime_changed {
            *self.llm.write() = build_llm_provider(&new_cfg.llm);
        }

        {
            let mut hud = self.hud.write();
            hud.shortcut_label = new_cfg.shortcut.display_label();
            hud.asr_model_label = short_asr_label(&new_cfg.asr.model);
            hud.llm_model_label = short_llm_label(&new_cfg.llm.model);
        }
        if !self.download_running.load(Ordering::Acquire) {
            *self.setup.write() = build_setup_state(&new_cfg.asr, &new_cfg.llm);
        }
        *self.config.write() = new_cfg.clone();
        self.emit_hud();
        self.emit_setup();
        Ok(new_cfg)
    }

    pub async fn system_status(&self) -> SystemStatus {
        let perms = check_permissions();
        let asr = self.asr.read().clone();
        let llm = self.llm.read().clone();
        let (asr_health, llm_health) = tokio::join!(asr.health_check(), llm.health_check());

        {
            let mut hud = self.hud.write();
            hud.asr_ready = asr_health.ready;
            hud.llm_ready = llm_health.ready;
            hud.permissions_ok = perms.accessibility && perms.input_monitoring && perms.microphone;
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
        // 1. Hotkey event loop (non-blocking during LLM streaming so Esc / shortcut interruption works immediately)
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

        // 2. Startup check: register any missing macOS permissions automatically, open the
        // unified Settings window when configured (or when embedded models are missing),
        // and preload ready embedded models in the background.
        let orch_boot = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            let perms = request_permissions();
            let cfg = orch_boot.current_config();
            let st = orch_boot.current_setup_state();
            if st.needs_download {
                info!("Embedded models missing; opening Settings window on Models tab");
                orch_boot.open_settings_window(Some("models"));
            } else {
                if cfg.open_settings_on_startup {
                    let initial_tab =
                        if !perms.accessibility || !perms.input_monitoring || !perms.microphone {
                            "permissions"
                        } else {
                            "general"
                        };
                    info!(
                        initial_tab,
                        "Opening Settings window on startup (open_settings_on_startup = true)"
                    );
                    orch_boot.open_settings_window(Some(initial_tab));
                }
                let asr = orch_boot.asr.read().clone();
                if let Err(err) = asr.preload().await {
                    warn!("Background ASR preload failed: {err}");
                }
                let llm = orch_boot.llm.read().clone();
                if let Err(err) = llm.preload().await {
                    warn!("Background LLM preload failed: {err}");
                }
                let _ = orch_boot.system_status().await;
            }
        });

        // 3. Periodic provider health polling
        let orch_health = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            loop {
                let _ = orch_health.system_status().await;
                tokio::time::sleep(Duration::from_secs(12)).await;
            }
        });
    }

    async fn on_hotkey_pressed(self: &Arc<Self>) {
        let mut session_guard = self.active_session.lock().await;
        if session_guard.is_some() {
            return;
        }

        let seq = self.session_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let cfg = self.config.read().clone();

        // If embedded ASR model isn't downloaded yet, open setup confirmation dialog instead
        if uses_embedded_asr(&cfg.asr) && !is_asr_model_ready(&cfg.asr) {
            self.open_setup_window();
            return;
        }

        // Cancel any in-flight LLM generation immediately (enables interruption during Editing or Polishing).
        if let Some(cancel) = self.active_llm_cancel.lock().take() {
            cancel.store(true, Ordering::SeqCst);
        }

        // If the user starts holding the shortcut again while post-dictation polishing is running,
        // preserve the unpolished transcript and continue dictating on top of it.
        let carried_dictation = self.in_flight_polish_source.lock().take();

        // If we already have an AI edit session open (either in Reviewing OR interrupted mid-Editing),
        // pressing the shortcut again starts a follow-up edit preserving the in-HUD history.
        let mut existing_edit = if carried_dictation.is_some() {
            None
        } else {
            self.pending_edit.lock().take()
        };
        if let Some(ref mut pending) = existing_edit {
            if let Some(interrupted_inst) = pending.in_flight_instruction.take() {
                let partial = self.hud.read().llm_output.trim().to_string();
                if !partial.is_empty() {
                    pending.turns.push(EditTurn {
                        instruction: interrupted_inst,
                        result: format!("{partial}（途中で中断）"),
                    });
                }
            }
        }

        let (mode, selected_text, hud_preview_selection) = if carried_dictation.is_some() {
            (SessionMode::Dictate, None, None)
        } else if let Some(ref pending) = existing_edit {
            let preview = if pending.current_draft.is_empty() {
                pending.original_text.clone()
            } else {
                pending.current_draft.clone()
            };
            (
                SessionMode::Edit,
                Some(pending.original_text.clone()),
                Some(preview),
            )
        } else {
            let input_cfg = cfg.input.clone();
            let sel = tokio::task::spawn_blocking(move || get_selected_text(&input_cfg))
                .await
                .ok()
                .flatten();
            let m = if sel.is_some() {
                SessionMode::Edit
            } else {
                SessionMode::Dictate
            };
            (m, sel.clone(), sel)
        };

        // Capture keyboard input (including Escape to cancel) while voice input is active so
        // stray keys or Escape never reach the foreground app or disturb focus.
        self.key_intercept
            .store(INTERCEPT_VOICE_INPUT, Ordering::Release);

        info!(
            seq,
            ?mode,
            has_selection = selected_text.is_some(),
            is_followup = existing_edit.is_some(),
            carried_dictation = carried_dictation.is_some(),
            "Push-to-talk started"
        );

        let (audio_tx, audio_rx) = mpsc::unbounded_channel::<Vec<f32>>();
        let capture = match AudioCapture::start(audio_tx) {
            Ok(cap) => cap,
            Err(err) => {
                self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                if let Some(pending) = existing_edit {
                    *self.pending_edit.lock() = Some(pending);
                }
                error!("Failed to start microphone capture: {err}");
                self.show_error(seq, format!("Microphone error: {err}"));
                return;
            }
        };

        {
            let mut hud = self.hud.write();
            hud.visible = true;
            hud.phase = HudPhase::Listening;
            hud.mode = mode;
            hud.audio_level = 0.0;
            hud.committed_text = carried_dictation.clone().unwrap_or_default();
            hud.provisional_text.clear();
            hud.selected_text = hud_preview_selection;
            hud.llm_output.clear();
            hud.is_thinking = false;
            hud.error_message = None;
        }
        self.show_overlay();
        self.emit_hud();

        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let orch = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            orch.run_session(
                seq,
                mode,
                selected_text,
                existing_edit,
                carried_dictation,
                cfg,
                audio_rx,
                stop_rx,
            )
            .await;
        });

        *session_guard = Some(ActiveSession {
            _capture: capture,
            stop_tx,
        });
    }

    async fn on_confirm_edit(self: &Arc<Self>) {
        self.key_intercept.store(INTERCEPT_NONE, Ordering::SeqCst);
        let pending = self.pending_edit.lock().take();
        let Some(session) = pending else {
            return;
        };
        let seq = self.session_seq.load(Ordering::SeqCst);
        info!(
            draft_len = session.current_draft.len(),
            turns = session.turns.len(),
            "Confirming AI edit (Enter)"
        );
        self.hide_overlay_now();
        if let Err(err) =
            insert_text_into_active_field(&session.current_draft, &session.input_cfg).await
        {
            error!("Failed to replace selected text on confirm: {err}");
            self.show_error(seq, format!("Replace failed: {err}"));
        }
    }

    async fn on_cancel_edit(self: &Arc<Self>) {
        self.session_seq.fetch_add(1, Ordering::SeqCst);
        self.key_intercept.store(INTERCEPT_NONE, Ordering::SeqCst);
        if let Some(cancel) = self.active_llm_cancel.lock().take() {
            cancel.store(true, Ordering::SeqCst);
        }
        self.in_flight_polish_source.lock().take();
        let active = self.active_session.lock().await.take();
        if let Some(ActiveSession { _capture, stop_tx }) = active {
            drop(_capture);
            let _ = stop_tx.send(());
        }
        let had_pending = self.pending_edit.lock().take().is_some();
        info!(had_pending, "Cancelled session (Escape)");
        self.hide_overlay_now();
    }

    async fn on_hotkey_released(self: &Arc<Self>) {
        let active = {
            let mut guard = self.active_session.lock().await;
            guard.take()
        };
        let Some(ActiveSession { _capture, stop_tx }) = active else {
            return;
        };

        drop(_capture);
        info!("Push-to-talk released");
        // Signal `run_session` to finalize without blocking the hotkey loop so Esc / interruption
        // remains immediately responsive during LLM generation.
        let _ = stop_tx.send(());
    }

    async fn run_session(
        self: Arc<Self>,
        seq: u64,
        mode: SessionMode,
        selected_text: Option<String>,
        existing_edit: Option<PendingEditSession>,
        carried_dictation: Option<String>,
        cfg: AppConfig,
        mut audio_rx: mpsc::UnboundedReceiver<Vec<f32>>,
        mut stop_rx: oneshot::Receiver<()>,
    ) {
        let asr = self.asr.read().clone();
        let llm = self.llm.read().clone();

        let mut segmenter = NaturalSegmenter::new(cfg.vad.clone());
        let initial_segments = match carried_dictation {
            Some(prev) if !prev.trim().is_empty() => vec![prev],
            _ => Vec::new(),
        };
        let committed_segments = Arc::new(Mutex::new(initial_segments));
        let segment_epoch = Arc::new(AtomicU64::new(0));
        let last_provisional_samples = Arc::new(AtomicUsize::new(0));
        let provisional_busy = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(false));
        let latest_provisional_audio = Arc::new(parking_lot::Mutex::new(None::<Vec<f32>>));

        let (commit_tx, mut commit_rx) = mpsc::unbounded_channel::<(usize, Vec<f32>)>();

        let commit_worker = {
            let orch = Arc::clone(&self);
            let asr = Arc::clone(&asr);
            let committed_segments = Arc::clone(&committed_segments);
            let released_ref = Arc::clone(&released);
            let opts = TranscribeOptions {
                language: cfg.asr.language.clone(),
                output_mode: cfg.asr.output_mode.clone(),
                is_provisional: false,
            };
            tauri::async_runtime::spawn(async move {
                let mut first_error: Option<String> = None;
                while let Some((chunk_idx, samples)) = commit_rx.recv().await {
                    info!(chunk_idx, samples = samples.len(), "Transcribing checkpoint segment");
                    match asr.transcribe_samples(&samples, &opts).await {
                        Ok(res) => {
                            info!(chunk_idx, text = %res.text, "ASR checkpoint result");
                            if !res.text.is_empty() {
                                let merged = {
                                    let mut segs = committed_segments.lock().await;
                                    if chunk_idx < segs.len() {
                                        segs[chunk_idx] = res.text;
                                    } else {
                                        segs.push(res.text);
                                    }
                                    join_transcript_segments(&segs)
                                };
                                if !released_ref.load(Ordering::Acquire) {
                                    {
                                        let mut hud = orch.hud.write();
                                        hud.committed_text = merged;
                                    }
                                    orch.emit_hud();
                                }
                            }
                        }
                        Err(err) => {
                            warn!("Checkpoint segment transcription error: {err}");
                            if first_error.is_none() {
                                first_error = Some(err.to_string());
                            }
                        }
                    }
                }
                first_error
            })
        };

        let mut last_level_emit = Instant::now();
        let mut received_samples: usize = 0;
        let mut peak_level: f32 = 0.0;
        let mut voiced_frames: usize = 0;
        let mut total_frames: usize = 0;

        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    released.store(true, Ordering::Release);
                    latest_provisional_audio.lock().take();
                    while let Ok(samples) = audio_rx.try_recv() {
                        received_samples += samples.len();
                        for ev in segmenter.push_samples(&samples) {
                            if let SegmentEvent::Committed(seg) = ev {
                                segment_epoch.fetch_add(1, Ordering::SeqCst);
                                let optimistic = {
                                    let mut hud = self.hud.write();
                                    std::mem::take(&mut hud.provisional_text)
                                };
                                let chunk_idx = {
                                    let mut segs = committed_segments.lock().await;
                                    let idx = segs.len();
                                    segs.push(optimistic);
                                    idx
                                };
                                let _ = commit_tx.send((chunk_idx, seg));
                            }
                        }
                    }
                    break;
                }
                maybe_samples = audio_rx.recv() => {
                    let Some(samples) = maybe_samples else {
                        released.store(true, Ordering::Release);
                        latest_provisional_audio.lock().take();
                        break;
                    };
                    received_samples += samples.len();
                    for ev in segmenter.push_samples(&samples) {
                        match ev {
                            SegmentEvent::AudioLevel(level) => {
                                total_frames += 1;
                                if level >= ((cfg.vad.speech_rms_threshold / 0.12).sqrt()) {
                                    voiced_frames += 1;
                                }
                                if level > peak_level {
                                    peak_level = level;
                                }
                                if last_level_emit.elapsed() >= Duration::from_millis(33) {
                                    last_level_emit = Instant::now();
                                    self.hud.write().audio_level = level;
                                    self.emit_hud();
                                }
                            }
                            SegmentEvent::Provisional(seg_samples) => {
                                *latest_provisional_audio.lock() = Some(seg_samples);
                                if !provisional_busy.swap(true, Ordering::AcqRel) {
                                    let orch = Arc::clone(&self);
                                    let asr = Arc::clone(&asr);
                                    let busy = Arc::clone(&provisional_busy);
                                    let epoch_ref = Arc::clone(&segment_epoch);
                                    let prov_samples_ref = Arc::clone(&last_provisional_samples);
                                    let released_ref = Arc::clone(&released);
                                    let latest_audio = Arc::clone(&latest_provisional_audio);
                                    let opts = TranscribeOptions {
                                        language: cfg.asr.language.clone(),
                                        output_mode: cfg.asr.output_mode.clone(),
                                        is_provisional: true,
                                    };
                                    tauri::async_runtime::spawn(async move {
                                        loop {
                                            if released_ref.load(Ordering::Acquire) {
                                                break;
                                            }
                                            let next_samples = latest_audio.lock().take();
                                            let Some(seg_samples) = next_samples else {
                                                break;
                                            };
                                            let sample_len = seg_samples.len();
                                            let epoch_at_start = epoch_ref.load(Ordering::SeqCst);
                                            match asr.transcribe_samples(&seg_samples, &opts).await {
                                                Ok(res) => {
                                                    if !released_ref.load(Ordering::Acquire)
                                                        && epoch_ref.load(Ordering::SeqCst) == epoch_at_start
                                                        && !res.text.is_empty()
                                                    {
                                                        prov_samples_ref.store(sample_len, Ordering::SeqCst);
                                                        orch.hud.write().provisional_text = res.text;
                                                        orch.emit_hud();
                                                    }
                                                }
                                                Err(err) => {
                                                    warn!("Live ASR transcription error: {err}");
                                                }
                                            }
                                        }
                                        busy.store(false, Ordering::Release);
                                    });
                                }
                            }
                            SegmentEvent::Committed(seg_samples) => {
                                // Optimistically promote current live text into `committed_text`
                                // BEFORE clearing `provisional_text`, so the checkpoint never
                                // flashes blank. If the last live preview already covered all
                                // voiced audio in `seg_samples`, commit in 0ms without locking ASR.
                                segment_epoch.fetch_add(1, Ordering::SeqCst);
                                latest_provisional_audio.lock().take();
                                let covered_samples = last_provisional_samples.swap(0, Ordering::SeqCst);
                                let optimistic = self.hud.read().provisional_text.clone();
                                let already_covered = !optimistic.is_empty()
                                    && covered_samples > 0
                                    && covered_samples <= seg_samples.len()
                                    && !slice_has_speech(
                                        &seg_samples[covered_samples..],
                                        cfg.vad.speech_rms_threshold,
                                    );
                                let (chunk_idx, merged) = {
                                    let mut segs = committed_segments.lock().await;
                                    let idx = segs.len();
                                    segs.push(optimistic);
                                    (idx, join_transcript_segments(&segs))
                                };
                                {
                                    let mut hud = self.hud.write();
                                    hud.committed_text = merged;
                                    hud.provisional_text.clear();
                                }
                                self.emit_hud();
                                if already_covered {
                                    info!(
                                        chunk_idx,
                                        samples = seg_samples.len(),
                                        "Seamless 0ms checkpoint commit (live preview already up to date)"
                                    );
                                } else {
                                    let _ = commit_tx.send((chunk_idx, seg_samples));
                                }
                            }
                            SegmentEvent::Final(seg_samples) => {
                                segment_epoch.fetch_add(1, Ordering::SeqCst);
                                let chunk_idx = {
                                    let mut segs = committed_segments.lock().await;
                                    let idx = segs.len();
                                    segs.push(String::new());
                                    idx
                                };
                                let _ = commit_tx.send((chunk_idx, seg_samples));
                            }
                        }
                    }
                }
            }
        }

        // Snapshot already-recognized live text immediately upon shortcut release.
        let live_provisional = self.hud.read().provisional_text.clone();
        let will_polish_dictation = mode == SessionMode::Dictate
            && cfg.llm.polish_dictation
            && (!uses_embedded_llm(&cfg.llm) || is_llm_model_ready(&cfg.llm));

        // In normal dictation mode (no LLM polish), release key capture and close HUD immediately.
        // In Edit / Polishing modes, avoid an intermediate emit_hud() that flickers the waveform
        // right before the atomic transition into Editing / Polishing.
        if mode == SessionMode::Dictate && !will_polish_dictation {
            self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
            self.hide_overlay_now();
        } else {
            self.hud.write().audio_level = 0.0;
        }

        drop(commit_tx);
        let mut asr_error = commit_worker.await.ok().flatten();

        let mut all_segments = committed_segments.lock().await.clone();
        if !live_provisional.trim().is_empty() {
            all_segments.push(live_provisional);
        }
        let mut final_transcript = join_transcript_segments(&all_segments);

        // Only if nothing was recognized yet (e.g. a very short utterance released before the
        // first live update completed), run a single silent transcription of the buffered tail.
        let mut fallback_samples: usize = 0;
        if final_transcript.is_empty() {
            if let Some(SegmentEvent::Final(tail)) = segmenter.flush() {
                fallback_samples = tail.len();
                let opts = TranscribeOptions {
                    language: cfg.asr.language.clone(),
                    output_mode: cfg.asr.output_mode.clone(),
                    is_provisional: false,
                };
                match asr.transcribe_samples(&tail, &opts).await {
                    Ok(res) if !res.text.trim().is_empty() => {
                        final_transcript = res.text;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        warn!("Fallback short-utterance transcription error: {err}");
                        if asr_error.is_none() {
                            asr_error = Some(err.to_string());
                        }
                    }
                }
            }
        }

        info!(
            seq,
            received_samples,
            total_frames,
            voiced_frames,
            peak_level,
            fallback_samples,
            transcript_len = final_transcript.len(),
            asr_error = ?asr_error,
            "Session finalized"
        );

        if self.session_seq.load(Ordering::SeqCst) != seq {
            return;
        }

        if final_transcript.is_empty() {
            if let Some(err_msg) = asr_error {
                self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                self.show_error(seq, err_msg);
            } else if let Some(pending) = existing_edit {
                if !pending.current_draft.is_empty() {
                    // Follow-up released without speaking: restore previous draft in Reviewing state
                    let last_inst = pending
                        .turns
                        .last()
                        .map(|t| t.instruction.clone())
                        .unwrap_or_default();
                    let draft = pending.current_draft.clone();
                    let original = pending.original_text.clone();
                    *self.pending_edit.lock() = Some(pending);
                    self.key_intercept.store(INTERCEPT_REVIEW, Ordering::Release);
                    {
                        let mut hud = self.hud.write();
                        hud.visible = true;
                        hud.mode = SessionMode::Edit;
                        hud.phase = HudPhase::Reviewing;
                        hud.committed_text = last_inst;
                        hud.provisional_text.clear();
                        hud.selected_text = Some(original);
                        hud.llm_output = draft;
                        hud.is_thinking = false;
                    }
                    self.show_overlay();
                    self.emit_hud();
                } else {
                    self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                    self.hide_overlay_now();
                }
            } else {
                self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                self.hide_overlay_now();
            }
            return;
        }

        match mode {
            SessionMode::Dictate => {
                let text_to_insert = if will_polish_dictation {
                    let cancel = Arc::new(AtomicBool::new(false));
                    *self.active_llm_cancel.lock() = Some(Arc::clone(&cancel));
                    // Keep the unpolished transcript available in case the user holds the
                    // shortcut again mid-polish to continue speaking.
                    *self.in_flight_polish_source.lock() = Some(final_transcript.clone());
                    self.key_intercept
                        .store(INTERCEPT_VOICE_INPUT, Ordering::Release);
                    {
                        let mut hud = self.hud.write();
                        hud.visible = true;
                        hud.phase = HudPhase::Polishing;
                        hud.committed_text = final_transcript.clone();
                        hud.provisional_text.clear();
                        hud.llm_output.clear();
                        hud.is_thinking = cfg.llm.polish_reasoning;
                    }
                    self.show_overlay();
                    self.emit_hud();

                    let req = EditRequest {
                        selected_text: final_transcript.clone(),
                        instruction: "元の入力内容や語順・話し言葉の雰囲気をそのまま維持しつつ、明らかな音声認識ミス・誤変換の修正と、意味を変えない自然な句読点・記号の調整だけを行ってください。接続詞を補ったり、別の意図のまとまりを読点（、）で無理に一文へ繋いだりせず、不完全な文でも意味の切れ目では句点（。）で区切って構いません。".to_string(),
                        system_prompt: cfg.llm.polish_system_prompt.clone(),
                        temperature: 0.1,
                        reasoning: cfg.llm.polish_reasoning,
                        reasoning_budget_tokens: cfg.llm.reasoning_budget_tokens,
                        history: Vec::new(),
                        cancel: Arc::clone(&cancel),
                    };

                    let orch_stream = Arc::clone(&self);
                    let cancel_cb = Arc::clone(&cancel);
                    let on_delta = Arc::new(move |ev: StreamEvent<'_>| {
                        if cancel_cb.load(Ordering::Acquire)
                            || orch_stream.session_seq.load(Ordering::SeqCst) != seq
                        {
                            return;
                        }
                        {
                            let mut hud = orch_stream.hud.write();
                            match ev {
                                StreamEvent::Delta(delta) => {
                                    hud.is_thinking = false;
                                    hud.llm_output.push_str(delta);
                                }
                                StreamEvent::Reset => {
                                    hud.llm_output.clear();
                                }
                            }
                        }
                        orch_stream.emit_hud();
                    });

                    let res = llm.edit_text_stream(&req, on_delta).await;
                    if cancel.load(Ordering::Acquire)
                        || self.session_seq.load(Ordering::SeqCst) != seq
                    {
                        return;
                    }
                    self.in_flight_polish_source.lock().take();
                    self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                    let polished = match res {
                        Ok(res) if !res.replacement_text.trim().is_empty() => res.replacement_text,
                        Ok(_) => final_transcript,
                        Err(err) => {
                            warn!("Dictation polish failed, using raw ASR transcript: {err}");
                            final_transcript
                        }
                    };
                    self.hide_overlay_now();
                    polished
                } else {
                    self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                    final_transcript
                };

                if self.session_seq.load(Ordering::SeqCst) != seq {
                    return;
                }
                if let Err(err) = insert_text_into_active_field(&text_to_insert, &cfg.input).await {
                    error!("Failed to insert dictated text: {err}");
                    self.show_error(seq, format!("Insert failed: {err}"));
                }
            }
            SessionMode::Edit => {
                if uses_embedded_llm(&cfg.llm) && !is_llm_model_ready(&cfg.llm) {
                    self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                    self.show_error(
                        seq,
                        "Gemma 4 E4B モデルが未ダウンロードです。セットアップ画面からダウンロードしてください。"
                            .to_string(),
                    );
                    self.open_setup_window();
                    return;
                }

                let (original, prev_draft, mut history) = match existing_edit {
                    Some(prev) => (prev.original_text, prev.current_draft, prev.turns),
                    None => (selected_text.unwrap_or_default(), String::new(), Vec::new()),
                };

                // Keep `pending_edit` live BEFORE streaming starts so shortcut interruption during
                // `Editing` preserves `original_text`, `history`, and `in_flight_instruction`.
                *self.pending_edit.lock() = Some(PendingEditSession {
                    original_text: original.clone(),
                    current_draft: prev_draft,
                    turns: history.clone(),
                    in_flight_instruction: Some(final_transcript.clone()),
                    input_cfg: cfg.input.clone(),
                });

                let cancel = Arc::new(AtomicBool::new(false));
                *self.active_llm_cancel.lock() = Some(Arc::clone(&cancel));
                self.key_intercept.store(INTERCEPT_ESC_ONLY, Ordering::Release);

                {
                    let mut hud = self.hud.write();
                    hud.phase = HudPhase::Editing;
                    hud.audio_level = 0.0;
                    hud.committed_text = final_transcript.clone();
                    hud.provisional_text.clear();
                    hud.llm_output.clear();
                    hud.is_thinking = cfg.llm.edit_reasoning;
                }
                self.emit_hud();

                let req = EditRequest {
                    selected_text: original.clone(),
                    instruction: final_transcript.clone(),
                    system_prompt: cfg.llm.edit_system_prompt.clone(),
                    temperature: cfg.llm.temperature,
                    reasoning: cfg.llm.edit_reasoning,
                    reasoning_budget_tokens: cfg.llm.reasoning_budget_tokens,
                    history: history.clone(),
                    cancel: Arc::clone(&cancel),
                };

                let orch_stream = Arc::clone(&self);
                let cancel_cb = Arc::clone(&cancel);
                let on_delta = Arc::new(move |ev: StreamEvent<'_>| {
                    if cancel_cb.load(Ordering::Acquire)
                        || orch_stream.session_seq.load(Ordering::SeqCst) != seq
                    {
                        return;
                    }
                    {
                        let mut hud = orch_stream.hud.write();
                        match ev {
                            StreamEvent::Delta(delta) => {
                                hud.is_thinking = false;
                                hud.llm_output.push_str(delta);
                            }
                            StreamEvent::Reset => {
                                hud.llm_output.clear();
                            }
                        }
                    }
                    orch_stream.emit_hud();
                });

                let res = llm.edit_text_stream(&req, on_delta).await;
                if cancel.load(Ordering::Acquire) || self.session_seq.load(Ordering::SeqCst) != seq
                {
                    info!(seq, "Edit stream cancelled or superseded");
                    return;
                }

                match res {
                    Ok(edit_res) => {
                        if edit_res.replacement_text.is_empty() {
                            self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                            self.pending_edit.lock().take();
                            self.show_error(seq, "LLM returned empty replacement text".to_string());
                            return;
                        }
                        history.push(EditTurn {
                            instruction: final_transcript,
                            result: edit_res.replacement_text.clone(),
                        });
                        *self.pending_edit.lock() = Some(PendingEditSession {
                            original_text: original.clone(),
                            current_draft: edit_res.replacement_text.clone(),
                            turns: history,
                            in_flight_instruction: None,
                            input_cfg: cfg.input.clone(),
                        });
                        self.key_intercept.store(INTERCEPT_REVIEW, Ordering::Release);
                        {
                            let mut hud = self.hud.write();
                            hud.visible = true;
                            hud.mode = SessionMode::Edit;
                            hud.phase = HudPhase::Reviewing;
                            hud.selected_text = Some(original);
                            hud.llm_output = edit_res.replacement_text;
                            hud.is_thinking = false;
                            hud.provisional_text.clear();
                        }
                        self.show_overlay();
                        self.emit_hud();
                    }
                    Err(err) => {
                        self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
                        self.pending_edit.lock().take();
                        error!("LLM edit failed: {err}");
                        self.show_error(seq, err.to_string());
                    }
                }
            }
        }
    }

    fn show_error(self: &Arc<Self>, seq: u64, msg: String) {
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

    fn hide_overlay_now(&self) {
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

    fn show_overlay(&self) {
        if let Some(win) = self.app.get_webview_window("overlay") {
            show_overlay_without_focus(&win);
        }
    }

    fn emit_hud(&self) {
        let snapshot = self.hud.read().clone();
        let _ = self.app.emit(HUD_EVENT_NAME, snapshot);
    }

    fn emit_setup(&self) {
        let snapshot = self.setup.read().clone();
        let _ = self.app.emit(SETUP_EVENT_NAME, snapshot);
    }
}

fn slice_has_speech(samples: &[f32], rms_threshold: f32) -> bool {
    if samples.is_empty() {
        return false;
    }
    for chunk in samples.chunks(320) {
        let sum_sq: f32 = chunk.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / chunk.len() as f32).sqrt();
        if rms >= rms_threshold {
            return true;
        }
    }
    false
}

fn short_asr_label(model: &str) -> String {
    if model.to_lowercase().contains("cohere-transcribe-2.0-nano") {
        "Transcribe 2 Nano".to_string()
    } else {
        model.rsplit('/').next().unwrap_or(model).to_string()
    }
}

fn short_llm_label(model: &str) -> String {
    if model.to_lowercase().contains("gemma-4-e4b") || model.eq_ignore_ascii_case("gemma4:e4b") {
        "Gemma 4 E4B".to_string()
    } else {
        model.to_string()
    }
}
