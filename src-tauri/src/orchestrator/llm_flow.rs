use super::state::{HudPhase, PendingEditSession, SessionMode};
use super::AppOrchestrator;
use crate::config::AppConfig;
use crate::llm::{
    EditRequest, EditTurn, LlmProvider, SpeculativePrefill, StreamEvent, TokenCallback,
    POLISH_INSTRUCTION,
};
use crate::macos::hotkey::{INTERCEPT_CANCEL_ONLY, INTERCEPT_NONE, INTERCEPT_REVIEW};
use crate::macos::paste::insert_text_into_active_field;
use crate::macos::selection::SurroundingContext;
use crate::models::{is_llm_model_ready, uses_embedded_llm};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

pub(crate) struct ResolvedEditContext {
    pub original: String,
    pub prev_draft: String,
    pub history: Vec<EditTurn>,
    pub surrounding_context: Option<SurroundingContext>,
}

pub(crate) fn resolve_edit_context(
    existing_edit: Option<PendingEditSession>,
    selected_text: Option<String>,
    surrounding_context: Option<SurroundingContext>,
) -> ResolvedEditContext {
    match existing_edit {
        Some(prev) => ResolvedEditContext {
            original: prev.original_text,
            prev_draft: prev.current_draft,
            history: prev.turns,
            surrounding_context: prev.surrounding_context.or(surrounding_context),
        },
        None => ResolvedEditContext {
            original: selected_text.unwrap_or_default(),
            prev_draft: String::new(),
            history: Vec::new(),
            surrounding_context,
        },
    }
}

pub(crate) type SpeculativePrefillBuilder =
    Arc<dyn Fn(Option<&str>) -> SpeculativePrefill + Send + Sync>;

pub(crate) fn build_speculative_prefill_fn(
    mode: SessionMode,
    will_polish_dictation: bool,
    will_run_edit: bool,
    cfg: &AppConfig,
    existing_edit: Option<&PendingEditSession>,
    selected_text: Option<&str>,
    surrounding_context: Option<&SurroundingContext>,
) -> Option<SpeculativePrefillBuilder> {
    if will_polish_dictation {
        let sys = cfg.llm.polish_system_prompt.clone();
        let reasoning = cfg.llm.polish_reasoning;
        let (cb, ca) = surrounding_context
            .map(SurroundingContext::non_empty_parts)
            .unwrap_or((None, None));
        Some(Arc::new(move |committed: Option<&str>| {
            SpeculativePrefill::Polish {
                system_prompt: sys.clone(),
                reasoning,
                context_before: cb.clone(),
                context_after: ca.clone(),
                instruction: POLISH_INSTRUCTION.to_string(),
                committed_speech: committed.map(str::to_string),
            }
        }))
    } else if mode == SessionMode::Edit && will_run_edit {
        let sys = cfg.llm.edit_system_prompt.clone();
        let reasoning = cfg.llm.edit_reasoning;
        let (orig, hist, edit_ctx) = match existing_edit {
            Some(prev) => (
                prev.original_text.clone(),
                prev.turns.clone(),
                prev.surrounding_context
                    .clone()
                    .or_else(|| surrounding_context.cloned()),
            ),
            None => (
                selected_text.unwrap_or_default().to_string(),
                Vec::new(),
                surrounding_context.cloned(),
            ),
        };
        let (cb, ca) = edit_ctx
            .as_ref()
            .map(SurroundingContext::non_empty_parts)
            .unwrap_or((None, None));
        Some(Arc::new(move |committed: Option<&str>| {
            SpeculativePrefill::Edit {
                system_prompt: sys.clone(),
                reasoning,
                context_before: cb.clone(),
                context_after: ca.clone(),
                selected_text: orig.clone(),
                history: hist.clone(),
                committed_instruction: committed.map(str::to_string),
            }
        }))
    } else {
        None
    }
}

impl AppOrchestrator {
    pub(crate) fn make_llm_stream_callback(
        self: &Arc<Self>,
        seq: u64,
        cancel: Arc<AtomicBool>,
    ) -> TokenCallback {
        let orch = Arc::clone(self);
        Arc::new(move |ev: StreamEvent<'_>| {
            if cancel.load(Ordering::Acquire) || orch.session_seq.load(Ordering::SeqCst) != seq {
                return;
            }
            {
                let mut hud = orch.hud.write();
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
            orch.emit_hud();
        })
    }

    pub(crate) async fn run_dictation_finish(
        self: &Arc<Self>,
        seq: u64,
        final_transcript: String,
        will_polish_dictation: bool,
        surrounding_context: Option<SurroundingContext>,
        cfg: &AppConfig,
        llm: Arc<dyn LlmProvider>,
    ) {
        let text_to_insert = if will_polish_dictation {
            let cancel = Arc::new(AtomicBool::new(false));
            *self.active_llm_cancel.lock() = Some(Arc::clone(&cancel));
            *self.in_flight_polish_source.lock() =
                Some((final_transcript.clone(), surrounding_context.clone()));
            self.key_intercept
                .store(INTERCEPT_CANCEL_ONLY, Ordering::Release);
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

            let (ctx_before, ctx_after) = surrounding_context
                .as_ref()
                .map(SurroundingContext::non_empty_parts)
                .unwrap_or((None, None));

            let req = EditRequest {
                selected_text: final_transcript.clone(),
                instruction: POLISH_INSTRUCTION.to_string(),
                system_prompt: cfg.llm.polish_system_prompt.clone(),
                temperature: cfg.llm.polish_temperature,
                reasoning: cfg.llm.polish_reasoning,
                reasoning_budget_tokens: cfg.llm.polish_reasoning_budget_tokens,
                context_before: ctx_before,
                context_after: ctx_after,
                history: Vec::new(),
                instruction_first: true,
                cancel: Arc::clone(&cancel),
            };

            let on_delta = self.make_llm_stream_callback(seq, Arc::clone(&cancel));
            let res = llm.edit_text_stream(&req, on_delta).await;
            if cancel.load(Ordering::Acquire) || self.session_seq.load(Ordering::SeqCst) != seq {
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_edit_finish(
        self: &Arc<Self>,
        seq: u64,
        final_transcript: String,
        existing_edit: Option<PendingEditSession>,
        selected_text: Option<String>,
        surrounding_context: Option<SurroundingContext>,
        cfg: &AppConfig,
        llm: Arc<dyn LlmProvider>,
    ) {
        let edit_cfg = cfg.llm.resolved_edit_config();
        if uses_embedded_llm(&edit_cfg) && !is_llm_model_ready(&edit_cfg) {
            self.key_intercept.store(INTERCEPT_NONE, Ordering::Release);
            self.show_error(
                seq,
                "Gemma 4 E4B モデルが未ダウンロードです。モデルタブからダウンロードしてください。"
                    .to_string(),
            );
            self.open_settings_window(Some("models"));
            return;
        }

        let ResolvedEditContext {
            original,
            prev_draft,
            mut history,
            surrounding_context: edit_context,
        } = resolve_edit_context(existing_edit, selected_text, surrounding_context);

        // Keep `pending_edit` populated during streaming so a shortcut interruption preserves history.
        *self.pending_edit.lock() = Some(PendingEditSession {
            original_text: original.clone(),
            current_draft: prev_draft,
            turns: history.clone(),
            in_flight_instruction: Some(final_transcript.clone()),
            surrounding_context: edit_context.clone(),
            input_cfg: cfg.input.clone(),
        });

        let cancel = Arc::new(AtomicBool::new(false));
        *self.active_llm_cancel.lock() = Some(Arc::clone(&cancel));
        self.key_intercept
            .store(INTERCEPT_CANCEL_ONLY, Ordering::Release);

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

        let (ctx_before, ctx_after) = edit_context
            .as_ref()
            .map(SurroundingContext::non_empty_parts)
            .unwrap_or((None, None));

        let req = EditRequest {
            selected_text: original.clone(),
            instruction: final_transcript.clone(),
            system_prompt: cfg.llm.edit_system_prompt.clone(),
            temperature: cfg.llm.edit_temperature,
            reasoning: cfg.llm.edit_reasoning,
            reasoning_budget_tokens: cfg.llm.edit_reasoning_budget_tokens,
            context_before: ctx_before,
            context_after: ctx_after,
            history: history.clone(),
            instruction_first: false,
            cancel: Arc::clone(&cancel),
        };

        let on_delta = self.make_llm_stream_callback(seq, Arc::clone(&cancel));
        let res = llm.edit_text_stream(&req, on_delta).await;
        if cancel.load(Ordering::Acquire) || self.session_seq.load(Ordering::SeqCst) != seq {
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
                    surrounding_context: edit_context,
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

    pub(crate) async fn on_confirm_edit(self: &Arc<Self>) {
        self.key_intercept.store(INTERCEPT_NONE, Ordering::SeqCst);
        let Some(session) = self.pending_edit.lock().take() else {
            return;
        };
        let seq = self.session_seq.load(Ordering::SeqCst);
        info!(
            draft_len = session.current_draft.len(),
            turns = session.turns.len(),
            "Confirming AI edit"
        );
        self.hide_overlay_now();
        if let Err(err) =
            insert_text_into_active_field(&session.current_draft, &session.input_cfg).await
        {
            error!("Failed to replace selected text on confirm: {err}");
            self.show_error(seq, format!("Replace failed: {err}"));
        }
    }

    pub(crate) async fn on_cancel_edit(self: &Arc<Self>) {
        self.session_seq.fetch_add(1, Ordering::SeqCst);
        self.key_intercept.store(INTERCEPT_NONE, Ordering::SeqCst);
        if let Some(cancel) = self.active_llm_cancel.lock().take() {
            cancel.store(true, Ordering::SeqCst);
        }
        self.in_flight_polish_source.lock().take();
        if let Some(active) = self.active_session.lock().await.take() {
            active.stop();
        }
        let had_pending = self.pending_edit.lock().take().is_some();
        info!(had_pending, "Cancelled session");
        self.hide_overlay_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InputConfig;

    #[test]
    fn resolve_edit_context_handles_first_turn_and_followup_history() {
        let ctx_first = resolve_edit_context(
            None,
            Some("元のテキスト".to_string()),
            Some(SurroundingContext {
                before: "前".to_string(),
                after: "後".to_string(),
            }),
        );
        assert_eq!(ctx_first.original, "元のテキスト");
        assert!(ctx_first.prev_draft.is_empty());
        assert!(ctx_first.history.is_empty());
        assert!(ctx_first.surrounding_context.is_some());

        let existing = PendingEditSession {
            original_text: "元のテキスト".to_string(),
            current_draft: "第一案".to_string(),
            turns: vec![EditTurn {
                instruction: "丁寧にして".to_string(),
                result: "第一案".to_string(),
            }],
            in_flight_instruction: None,
            surrounding_context: Some(SurroundingContext {
                before: "元の前".to_string(),
                after: String::new(),
            }),
            input_cfg: InputConfig::default(),
        };
        let ctx_followup = resolve_edit_context(Some(existing), Some("無視される".to_string()), None);
        assert_eq!(ctx_followup.original, "元のテキスト");
        assert_eq!(ctx_followup.prev_draft, "第一案");
        assert_eq!(ctx_followup.history.len(), 1);
        assert_eq!(
            ctx_followup.surrounding_context.unwrap().before,
            "元の前"
        );
    }

    #[test]
    fn build_speculative_prefill_fn_covers_polish_edit_followup_and_disabled() {
        let cfg = AppConfig::default();
        let ctx = SurroundingContext {
            before: "前文".to_string(),
            after: "  ".to_string(),
        };

        // Disabled -> None
        assert!(
            build_speculative_prefill_fn(SessionMode::Dictate, false, false, &cfg, None, None, None)
                .is_none()
        );

        // Polish mode
        let polish_fn = build_speculative_prefill_fn(
            SessionMode::Dictate,
            true,
            false,
            &cfg,
            None,
            None,
            Some(&ctx),
        )
        .expect("polish builder");
        match polish_fn(Some("途中まで")) {
            SpeculativePrefill::Polish {
                context_before,
                context_after,
                committed_speech,
                ..
            } => {
                assert_eq!(context_before.as_deref(), Some("前文"));
                assert_eq!(context_after, None);
                assert_eq!(committed_speech.as_deref(), Some("途中まで"));
            }
            other => panic!("Expected Polish, got {other:?}"),
        }

        // Edit mode first turn vs follow-up
        let existing = PendingEditSession {
            original_text: "元文".to_string(),
            current_draft: "案1".to_string(),
            turns: vec![EditTurn {
                instruction: "短く".to_string(),
                result: "案1".to_string(),
            }],
            in_flight_instruction: None,
            surrounding_context: Some(ctx),
            input_cfg: InputConfig::default(),
        };
        let edit_fn = build_speculative_prefill_fn(
            SessionMode::Edit,
            false,
            true,
            &cfg,
            Some(&existing),
            Some("ignored"),
            None,
        )
        .expect("edit followup builder");
        match edit_fn(Some("もっと")) {
            SpeculativePrefill::Edit {
                selected_text,
                history,
                committed_instruction,
                context_before,
                ..
            } => {
                assert_eq!(selected_text, "元文");
                assert_eq!(history.len(), 1);
                assert_eq!(committed_instruction.as_deref(), Some("もっと"));
                assert_eq!(context_before.as_deref(), Some("前文"));
            }
            other => panic!("Expected Edit, got {other:?}"),
        }
    }
}
