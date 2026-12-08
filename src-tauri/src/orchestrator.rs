use crate::asr::{
    build_asr_provider, join_transcript_segments, AsrProvider, ProviderHealth, TranscribeOptions,
};
use crate::audio::capture::AudioCapture;
use crate::audio::vad::{NaturalSegmenter, SegmentEvent};
use crate::config::{save_config, AppConfig, ShortcutConfig};
use crate::llm::{build_llm_provider, EditRequest, LlmProvider};
use crate::macos::hotkey::HotkeyEvent;
use crate::macos::overlay::{hide_overlay, show_overlay_without_focus};
use crate::macos::paste::insert_text_into_active_field;
use crate::macos::permissions::{check_permissions, PermissionStatus};
use crate::macos::selection::get_selected_text;
use crate::models::{
    build_setup_state, download_asr_model, download_llm_model, is_asr_model_ready,
    is_llm_model_ready, uses_embedded_asr, uses_embedded_llm, ModelItemStatus, SetupPhase,
    SetupState, SETUP_EVENT_NAME,
};
use parking_lot::RwLock;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{error, info, warn};

pub const HUD_EVENT_NAME: &str = "koe:hud-state";

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HudPhase {
    Idle,
    Listening,
    Editing,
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
    session_task: tauri::async_runtime::JoinHandle<()>,
}

pub struct AppOrchestrator {
    app: AppHandle,
    config: RwLock<AppConfig>,
    shortcut: Arc<RwLock<ShortcutConfig>>,
    asr: RwLock<Arc<dyn AsrProvider>>,
    llm: RwLock<Arc<dyn LlmProvider>>,
    hud: RwLock<HudState>,
    setup: RwLock<SetupState>,
    download_running: AtomicBool,
    active_session: Mutex<Option<ActiveSession>>,
    session_seq: AtomicU64,
}

impl AppOrchestrator {
    pub fn new(app: AppHandle, cfg: AppConfig, shortcut: Arc<RwLock<ShortcutConfig>>) -> Arc<Self> {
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
            error_message: None,
            asr_ready: is_asr_model_ready(&cfg.asr),
            llm_ready: is_llm_model_ready(&cfg.llm),
            permissions_ok: perms.accessibility && perms.input_monitoring,
        };

        Arc::new(Self {
            app,
            config: RwLock::new(cfg),
            shortcut,
            asr: RwLock::new(asr),
            llm: RwLock::new(llm),
            hud: RwLock::new(hud),
            setup: RwLock::new(setup_state),
            download_running: AtomicBool::new(false),
            active_session: Mutex::new(None),
            session_seq: AtomicU64::new(0),
        })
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

    pub fn open_setup_window(&self) {
        let state = self.current_setup_state();
        let _ = self.app.emit(SETUP_EVENT_NAME, state);
        if let Some(win) = self.app.get_webview_window("setup") {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }

    pub fn dismiss_setup_window(&self) {
        if let Some(win) = self.app.get_webview_window("setup") {
            let _ = win.hide();
        }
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

                    // Preload the lightweight ASR model right away so dictation is instant
                    let asr = orch.asr.read().clone();
                    if let Err(err) = asr.preload().await {
                        warn!("ASR preload warning after download: {err}");
                    }

                    let _ = orch.system_status().await;
                    {
                        let mut st = orch.setup.write();
                        st.phase = SetupPhase::Ready;
                        st.needs_download = false;
                    }
                    orch.emit_setup();

                    tokio::time::sleep(Duration::from_millis(900)).await;
                    orch.dismiss_setup_window();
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
    pub fn update_config(&self, new_cfg: AppConfig) -> anyhow::Result<AppConfig> {
        save_config(&new_cfg)?;
        *self.shortcut.write() = new_cfg.shortcut.clone();
        *self.asr.write() = build_asr_provider(&new_cfg.asr);
        *self.llm.write() = build_llm_provider(&new_cfg.llm);

        {
            let mut hud = self.hud.write();
            hud.shortcut_label = new_cfg.shortcut.display_label();
            hud.asr_model_label = short_asr_label(&new_cfg.asr.model);
            hud.llm_model_label = short_llm_label(&new_cfg.llm.model);
        }
        *self.setup.write() = build_setup_state(&new_cfg.asr, &new_cfg.llm);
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
            hud.permissions_ok = perms.accessibility && perms.input_monitoring;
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
        // 1. Hotkey event loop
        let orch = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            while let Some(ev) = hotkey_rx.recv().await {
                match ev {
                    HotkeyEvent::Pressed => orch.on_hotkey_pressed().await,
                    HotkeyEvent::Released => orch.on_hotkey_released().await,
                }
            }
        });

        // 2. Startup check: open setup confirmation dialog if embedded models are missing,
        // otherwise preload embedded ASR into memory for instant first dictation.
        let orch_boot = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            let st = orch_boot.current_setup_state();
            if st.needs_download {
                info!("Embedded models missing; opening first-launch download confirmation dialog");
                orch_boot.open_setup_window();
            } else {
                let asr = orch_boot.asr.read().clone();
                if let Err(err) = asr.preload().await {
                    warn!("Background ASR preload failed: {err}");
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

        let input_cfg = cfg.input.clone();
        let selected_text = tokio::task::spawn_blocking(move || get_selected_text(&input_cfg))
            .await
            .ok()
            .flatten();

        let mode = if selected_text.is_some() {
            SessionMode::Edit
        } else {
            SessionMode::Dictate
        };

        info!(
            seq,
            ?mode,
            has_selection = selected_text.is_some(),
            "Push-to-talk started"
        );

        let (audio_tx, audio_rx) = mpsc::unbounded_channel::<Vec<f32>>();
        let capture = match AudioCapture::start(audio_tx) {
            Ok(cap) => cap,
            Err(err) => {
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
            hud.committed_text.clear();
            hud.provisional_text.clear();
            hud.selected_text = selected_text.clone();
            hud.llm_output.clear();
            hud.error_message = None;
        }
        self.show_overlay();
        self.emit_hud();

        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let orch = Arc::clone(self);
        let session_task = tauri::async_runtime::spawn(async move {
            orch.run_session(seq, mode, selected_text, cfg, audio_rx, stop_rx)
                .await;
        });

        *session_guard = Some(ActiveSession {
            _capture: capture,
            stop_tx,
            session_task,
        });
    }

    async fn on_hotkey_released(self: &Arc<Self>) {
        let active = {
            let mut guard = self.active_session.lock().await;
            guard.take()
        };
        let Some(ActiveSession {
            _capture,
            stop_tx,
            session_task,
        }) = active
        else {
            return;
        };

        drop(_capture);
        info!("Push-to-talk released");
        let _ = stop_tx.send(());
        let _ = session_task.await;
    }

    async fn run_session(
        self: Arc<Self>,
        seq: u64,
        mode: SessionMode,
        selected_text: Option<String>,
        cfg: AppConfig,
        mut audio_rx: mpsc::UnboundedReceiver<Vec<f32>>,
        mut stop_rx: oneshot::Receiver<()>,
    ) {
        let asr = self.asr.read().clone();
        let llm = self.llm.read().clone();

        let mut segmenter = NaturalSegmenter::new(cfg.vad.clone());
        let committed_segments = Arc::new(Mutex::new(Vec::<String>::new()));
        let segment_epoch = Arc::new(AtomicU64::new(0));
        let provisional_busy = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(false));
        let latest_provisional_audio = Arc::new(parking_lot::Mutex::new(None::<Vec<f32>>));

        let (commit_tx, mut commit_rx) = mpsc::unbounded_channel::<Vec<f32>>();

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
                while let Some(samples) = commit_rx.recv().await {
                    info!(samples = samples.len(), "Transcribing checkpoint segment");
                    match asr.transcribe_samples(&samples, &opts).await {
                        Ok(res) => {
                            info!(text = %res.text, "ASR checkpoint result");
                            if !res.text.is_empty() {
                                let merged = {
                                    let mut segs = committed_segments.lock().await;
                                    segs.push(res.text);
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
                                let _ = commit_tx.send(seg);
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
                                            let epoch_at_start = epoch_ref.load(Ordering::SeqCst);
                                            match asr.transcribe_samples(&seg_samples, &opts).await {
                                                Ok(res) => {
                                                    if !released_ref.load(Ordering::Acquire)
                                                        && epoch_ref.load(Ordering::SeqCst) == epoch_at_start
                                                        && !res.text.is_empty()
                                                    {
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
                                segment_epoch.fetch_add(1, Ordering::SeqCst);
                                latest_provisional_audio.lock().take();
                                self.hud.write().provisional_text.clear();
                                self.emit_hud();
                                let _ = commit_tx.send(seg_samples);
                            }
                            SegmentEvent::Final(seg_samples) => {
                                segment_epoch.fetch_add(1, Ordering::SeqCst);
                                let _ = commit_tx.send(seg_samples);
                            }
                        }
                    }
                }
            }
        }

        // Snapshot already-recognized live text immediately upon shortcut release.
        let live_provisional = self.hud.read().provisional_text.clone();

        // In dictation mode, close the floating HUD immediately on release (no "確定中" phase).
        if mode == SessionMode::Dictate {
            self.hide_overlay_now();
        } else {
            self.hud.write().audio_level = 0.0;
            self.emit_hud();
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

        if final_transcript.is_empty() {
            if let Some(err_msg) = asr_error {
                self.show_error(seq, err_msg);
            } else {
                self.hide_overlay_now();
            }
            return;
        }

        match mode {
            SessionMode::Dictate => {
                if let Err(err) = insert_text_into_active_field(&final_transcript, &cfg.input).await
                {
                    error!("Failed to insert dictated text: {err}");
                    self.show_error(seq, format!("Insert failed: {err}"));
                }
            }
            SessionMode::Edit => {
                if uses_embedded_llm(&cfg.llm) && !is_llm_model_ready(&cfg.llm) {
                    self.show_error(
                        seq,
                        "Gemma 4 E4B モデルが未ダウンロードです。セットアップ画面からダウンロードしてください。"
                            .to_string(),
                    );
                    self.open_setup_window();
                    return;
                }

                let original = selected_text.unwrap_or_default();
                {
                    let mut hud = self.hud.write();
                    hud.phase = HudPhase::Editing;
                    hud.committed_text = final_transcript.clone();
                    hud.provisional_text.clear();
                    hud.llm_output.clear();
                }
                self.emit_hud();

                let req = EditRequest {
                    selected_text: original,
                    instruction: final_transcript,
                    system_prompt: cfg.llm.edit_system_prompt.clone(),
                    temperature: cfg.llm.temperature,
                };

                let orch_stream = Arc::clone(&self);
                let on_delta = Arc::new(move |delta: &str| {
                    {
                        let mut hud = orch_stream.hud.write();
                        hud.llm_output.push_str(delta);
                    }
                    orch_stream.emit_hud();
                });

                match llm.edit_text_stream(&req, on_delta).await {
                    Ok(edit_res) => {
                        if edit_res.replacement_text.is_empty() {
                            self.show_error(seq, "LLM returned empty replacement text".to_string());
                            return;
                        }
                        self.hide_overlay_now();

                        if let Err(err) =
                            insert_text_into_active_field(&edit_res.replacement_text, &cfg.input)
                                .await
                        {
                            error!("Failed to replace selected text: {err}");
                            self.show_error(seq, format!("Replace failed: {err}"));
                        }
                    }
                    Err(err) => {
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
