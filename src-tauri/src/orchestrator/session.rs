use super::llm_flow::build_speculative_prefill_fn;
use super::state::{HudPhase, PendingEditSession, SessionMode};
use super::{ActiveSession, AppOrchestrator};
use crate::asr::streaming::{AudioMutation, RollingAudioBuffer, StreamingSession};
use crate::asr::TranscribeOptions;
use crate::audio::capture::AudioCapture;
use crate::audio::{slice_has_speech, slice_rms};
use crate::config::AppConfig;
use crate::macos::hotkey::{INTERCEPT_CANCEL_ONLY, INTERCEPT_NONE, INTERCEPT_REVIEW};
use crate::macos::selection::{get_selected_text, get_surrounding_context, SurroundingContext};
use crate::models::{is_asr_model_ready, is_llm_model_ready, short_llm_label};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

impl AppOrchestrator {
    pub(crate) async fn on_hotkey_pressed(self: &Arc<Self>) {
        let mut session_guard = self.active_session.lock().await;
        if session_guard.is_some() {
            return;
        }

        let seq = self.session_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let cfg = self.config.read().clone();

        if !is_asr_model_ready(&cfg.asr) {
            self.open_settings_window(Some("models"));
            return;
        }

        let polish_cfg = cfg.llm.resolved_polish_config();
        let edit_cfg = cfg.llm.resolved_edit_config();
        let can_edit = cfg.llm.edit_enabled && is_llm_model_ready(&edit_cfg);
        let can_polish = cfg.llm.polish_dictation && is_llm_model_ready(&polish_cfg);

        // Wake GPU clocks and reset prefix hint immediately on hotkey press.
        {
            let asr = self.asr.read().clone();
            asr.reset_session_hint();
            asr.warmup_gpu();
        }

        if let Some(cancel) = self.active_llm_cancel.lock().take() {
            cancel.store(true, Ordering::SeqCst);
        }

        let (carried_dictation, carried_context) = match self.in_flight_polish_source.lock().take()
        {
            Some((text, ctx)) => (Some(text), ctx),
            None => (None, None),
        };

        let mut existing_edit = if carried_dictation.is_some() || !can_edit {
            None
        } else {
            self.pending_edit.lock().take()
        };
        if let Some(ref mut pending) = existing_edit {
            let partial = self.hud.read().llm_output.clone();
            pending.commit_interrupted_output(&partial);
        }

        let (mode, selected_text, hud_preview_selection, surrounding_context) =
            if carried_dictation.is_some() {
                (SessionMode::Dictate, None, None, carried_context)
            } else if let Some(ref pending) = existing_edit {
                (
                    SessionMode::Edit,
                    Some(pending.original_text.clone()),
                    Some(pending.preview_text()),
                    pending.surrounding_context.clone(),
                )
            } else {
                let input_cfg = cfg.input.clone();
                let want_edit_ctx = cfg.llm.edit_use_surrounding_context && can_edit;
                let want_polish_ctx = cfg.llm.polish_use_surrounding_context && can_polish;
                let (sel, ctx) = tokio::task::spawn_blocking(move || {
                    let sel = if can_edit {
                        get_selected_text(&input_cfg)
                    } else {
                        None
                    };
                    let want_ctx = if sel.is_some() {
                        want_edit_ctx
                    } else {
                        want_polish_ctx
                    };
                    let ctx = if want_ctx {
                        get_surrounding_context(400, 200)
                    } else {
                        None
                    };
                    (sel, ctx)
                })
                .await
                .unwrap_or((None, None));
                let m = if sel.is_some() {
                    SessionMode::Edit
                } else {
                    SessionMode::Dictate
                };
                (m, sel.clone(), sel, ctx)
            };

        self.key_intercept
            .store(INTERCEPT_CANCEL_ONLY, Ordering::Release);

        info!(
            seq,
            ?mode,
            has_selection = selected_text.is_some(),
            context_before_chars = surrounding_context
                .as_ref()
                .map(|c| c.before.chars().count())
                .unwrap_or(0),
            context_after_chars = surrounding_context
                .as_ref()
                .map(|c| c.after.chars().count())
                .unwrap_or(0),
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
            hud.llm_model_label = if mode == SessionMode::Edit {
                short_llm_label(&edit_cfg)
            } else {
                short_llm_label(&polish_cfg)
            };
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
                surrounding_context,
                existing_edit,
                carried_dictation,
                cfg,
                audio_rx,
                stop_rx,
            )
            .await;
        });

        *session_guard = Some(ActiveSession::new(capture, stop_tx));
    }

    pub(crate) async fn on_hotkey_released(self: &Arc<Self>) {
        let active = self.active_session.lock().await.take();
        let Some(session) = active else {
            return;
        };
        info!("Push-to-talk released");
        session.stop();
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_session(
        self: Arc<Self>,
        seq: u64,
        mode: SessionMode,
        selected_text: Option<String>,
        surrounding_context: Option<SurroundingContext>,
        existing_edit: Option<PendingEditSession>,
        carried_dictation: Option<String>,
        cfg: AppConfig,
        mut audio_rx: mpsc::UnboundedReceiver<Vec<f32>>,
        mut stop_rx: oneshot::Receiver<()>,
    ) {
        let asr = self.asr.read().clone();
        let llm = if mode == SessionMode::Edit {
            self.edit_llm.read().clone()
        } else {
            self.polish_llm.read().clone()
        };

        let polish_cfg = cfg.llm.resolved_polish_config();
        let edit_cfg = cfg.llm.resolved_edit_config();
        let will_polish_dictation =
            mode == SessionMode::Dictate && cfg.llm.polish_dictation && is_llm_model_ready(&polish_cfg);
        let will_run_edit =
            mode == SessionMode::Edit && cfg.llm.edit_enabled && is_llm_model_ready(&edit_cfg);

        let build_spec_prefill = build_speculative_prefill_fn(
            mode,
            will_polish_dictation,
            will_run_edit,
            &cfg,
            existing_edit.as_ref(),
            selected_text.as_deref(),
            surrounding_context.as_ref(),
        );

        if let Some(ref builder) = build_spec_prefill {
            let initial_spec = builder(carried_dictation.as_deref());
            let llm_bg = Arc::clone(&llm);
            tauri::async_runtime::spawn(async move {
                llm_bg.prefill_speculative(initial_spec).await;
            });
        }

        let rolling_audio = Arc::new(parking_lot::Mutex::new(RollingAudioBuffer::new()));
        let initial_committed_len = carried_dictation.as_ref().map(|s| s.len()).unwrap_or(0);
        let streaming = Arc::new(parking_lot::Mutex::new(StreamingSession::new(
            carried_dictation,
            cfg.vad.max_chunk_ms,
        )));
        let released = Arc::new(AtomicBool::new(false));
        let worker_notify = Arc::new(tokio::sync::Notify::new());

        let asr_worker = {
            let orch = Arc::clone(&self);
            let asr = Arc::clone(&asr);
            let llm_bg = Arc::clone(&llm);
            let spec_builder = build_spec_prefill.clone();
            let rolling_audio = Arc::clone(&rolling_audio);
            let streaming = Arc::clone(&streaming);
            let released_ref = Arc::clone(&released);
            let notify = Arc::clone(&worker_notify);
            let live_opts = TranscribeOptions {
                language: cfg.asr.language.clone(),
                output_mode: cfg.asr.output_mode.clone(),
                is_provisional: true,
            };
            tauri::async_runtime::spawn(async move {
                let mut first_error: Option<String> = None;
                let mut last_prefilled_len = initial_committed_len;
                loop {
                    notify.notified().await;
                    if released_ref.load(Ordering::Acquire) {
                        break;
                    }
                    let (rev, snap) = {
                        let buf = rolling_audio.lock();
                        if buf.len() < 3_200 {
                            continue;
                        }
                        buf.snapshot()
                    };
                    let snap_len = snap.len();
                    match asr.transcribe_samples(&snap, &live_opts).await {
                        Ok(res) => {
                            if released_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let update = streaming.lock().on_live_result(&snap, &res);
                            let mutated = {
                                let mut buf = rolling_audio.lock();
                                buf.mark_covered(rev, snap_len);
                                buf.apply_mutation(rev, &update.mutation)
                            };
                            if mutated {
                                asr.reset_session_hint();
                                if let AudioMutation::DropFront { cut_samples } = update.mutation {
                                    info!(
                                        cut_ms = (cut_samples as u64 * 1000) / 16_000,
                                        committed = ?update.newly_committed,
                                        tail_ms = rolling_audio.lock().duration_ms(),
                                        "Streaming window advanced"
                                    );
                                }
                            }
                            if !released_ref.load(Ordering::Acquire) {
                                if let Some(ref builder) = spec_builder
                                    && update.committed_text.len() >= last_prefilled_len + 24
                                {
                                    last_prefilled_len = update.committed_text.len();
                                    let spec = builder(Some(&update.committed_text));
                                    let llm_inc = Arc::clone(&llm_bg);
                                    tauri::async_runtime::spawn(async move {
                                        llm_inc.prefill_speculative(spec).await;
                                    });
                                }
                                {
                                    let mut hud = orch.hud.write();
                                    hud.committed_text = update.committed_text;
                                    hud.provisional_text = update.provisional_text;
                                }
                                orch.emit_hud();
                            }
                        }
                        Err(err) => {
                            warn!("Streaming live ASR error: {err}");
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
        let mut last_trigger = Instant::now();
        let mut received_samples: usize = 0;
        let mut peak_level: f32 = 0.0;
        let mut voiced_frames: usize = 0;
        let mut total_frames: usize = 0;
        let mut saw_sound_since_trigger = false;
        let trigger_interval = Duration::from_millis(cfg.vad.provisional_interval_ms.max(200));

        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    released.store(true, Ordering::Release);
                    asr.cancel_provisional();
                    worker_notify.notify_one();
                    while let Ok(samples) = audio_rx.try_recv() {
                        received_samples += samples.len();
                        rolling_audio.lock().push(&samples);
                    }
                    break;
                }
                maybe_samples = audio_rx.recv() => {
                    let Some(samples) = maybe_samples else {
                        released.store(true, Ordering::Release);
                        asr.cancel_provisional();
                        worker_notify.notify_one();
                        break;
                    };
                    received_samples += samples.len();
                    let rms = slice_rms(&samples);
                    let level = ((rms / 0.12).sqrt()).clamp(0.0, 1.0);
                    total_frames += 1;
                    if rms >= cfg.vad.speech_rms_threshold {
                        voiced_frames += 1;
                        saw_sound_since_trigger = true;
                    } else if rms >= 0.0012 {
                        saw_sound_since_trigger = true;
                    }
                    if level > peak_level {
                        peak_level = level;
                    }
                    if last_level_emit.elapsed() >= Duration::from_millis(33) {
                        last_level_emit = Instant::now();
                        self.hud.write().audio_level = level;
                        self.emit_hud();
                    }

                    let buf_ms = {
                        let mut buf = rolling_audio.lock();
                        buf.push(&samples);
                        buf.duration_ms()
                    };

                    if last_trigger.elapsed() >= trigger_interval
                        && buf_ms >= cfg.vad.min_speech_ms
                    {
                        let has_pending_text = !streaming.lock().provisional_text().is_empty();
                        if saw_sound_since_trigger || has_pending_text {
                            last_trigger = Instant::now();
                            saw_sound_since_trigger = false;
                            worker_notify.notify_one();
                        } else if buf_ms >= 2_500 {
                            let keep = (crate::asr::streaming::PRE_ROLL_MS as usize) * 16;
                            let mut buf = rolling_audio.lock();
                            let rev = buf.rev();
                            let cut = buf.len().saturating_sub(keep);
                            buf.apply_mutation(rev, &AudioMutation::DropFront { cut_samples: cut });
                        }
                    }
                }
            }
        }

        if mode == SessionMode::Dictate && !will_polish_dictation {
            self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
            self.hide_overlay_now();
        } else {
            self.hud.write().audio_level = 0.0;
        }

        let mut asr_error = asr_worker.await.ok().flatten();

        let mut fallback_samples: usize = 0;
        let (tail_samples, tail_already_covered) = {
            let mut buf = rolling_audio.lock();
            let uncovered = buf.uncovered_tail();
            let can_skip = streaming.lock().can_skip_final_asr();
            let covered = can_skip
                && uncovered.len() <= 8_000
                && !slice_has_speech(uncovered, cfg.vad.speech_rms_threshold);
            (buf.take_all(), covered)
        };

        let final_transcript = if tail_already_covered {
            streaming.lock().finalize(None)
        } else if tail_samples.len() >= 1_280 && (voiced_frames > 0 || peak_level >= 0.1) {
            fallback_samples = tail_samples.len();
            let opts = TranscribeOptions {
                language: cfg.asr.language.clone(),
                output_mode: cfg.asr.output_mode.clone(),
                is_provisional: false,
            };
            match asr.transcribe_samples(&tail_samples, &opts).await {
                Ok(res) if !res.text.trim().is_empty() => {
                    streaming.lock().finalize(Some(&res.text))
                }
                Ok(_) => streaming.lock().finalize(None),
                Err(err) => {
                    warn!("Tail utterance transcription error: {err}");
                    if asr_error.is_none() {
                        asr_error = Some(err.to_string());
                    }
                    streaming.lock().finalize(None)
                }
            }
        } else {
            streaming.lock().finalize(None)
        };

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
                self.run_dictation_finish(
                    seq,
                    final_transcript,
                    will_polish_dictation,
                    surrounding_context,
                    &cfg,
                    llm,
                )
                .await;
            }
            SessionMode::Edit => {
                self.run_edit_finish(
                    seq,
                    final_transcript,
                    existing_edit,
                    selected_text,
                    surrounding_context,
                    &cfg,
                    llm,
                )
                .await;
            }
        }
    }
}
