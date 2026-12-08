//! `LlmProvider` implementation backed by `Gemma4Engine` with speculative background
//! prefill, reasoning budget control, and lossless Prompt Lookup decoding.

use super::engine::{Gemma4Engine, MAX_CTX, MAX_VERIF_M};
use super::prompt::{
    format_gemma4_chat_prompt, format_gemma4_edit_speculative_prefix,
    format_gemma4_polish_speculative_prefix,
};
use super::speculative::{common_prefix_len, lookup_prompt_draft};
use super::thought_filter::{FilterOutput, ThoughtStreamFilter, strip_thought_blocks};
use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::gguf::{Gemma4Tokenizer, Utf8StreamDecoder};
use crate::llm::{
    EditRequest, EditResult, LlmProvider, POLISH_INSTRUCTION, SpeculativePrefill, StreamEvent,
    TokenCallback, clean_llm_replacement,
};
use crate::models::{is_llm_model_ready, llm_model_path};
use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use tracing::{debug, info};

const BUDGET_SOFT_LANDING_TOKENS: u32 = 32;

pub struct Gemma4MetalLlmProvider {
    cfg: LlmConfig,
    model_path: PathBuf,
    engine: Arc<Mutex<Option<Gemma4Engine>>>,
    /// Generation counter bumped by newer speculative prefills or real edits so stale queued
    /// background prefills abort even before acquiring `engine`.
    bg_gen: Arc<AtomicU64>,
    /// Cooperative cancel flag checked between prefill chunks inside `Gemma4Engine::prefill_tokens`.
    bg_cancel: Arc<AtomicBool>,
}

impl Gemma4MetalLlmProvider {
    pub fn new(cfg: &LlmConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            model_path: llm_model_path(cfg),
            engine: Arc::new(Mutex::new(None)),
            bg_gen: Arc::new(AtomicU64::new(0)),
            bg_cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[async_trait]
impl LlmProvider for Gemma4MetalLlmProvider {
    fn id(&self) -> &str {
        "embedded_llama_cpp"
    }

    fn display_name(&self) -> &str {
        "Gemma 4 E4B (Metal 4)"
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_llm_model_ready(&self.cfg);
        let loaded = self.engine.lock().is_some();
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded in Metal 4 GPU memory".to_string()
            } else if downloaded {
                "Model downloaded (loads on first edit)".to_string()
            } else {
                "Model not downloaded yet".to_string()
            },
        }
    }

    async fn preload(&self) -> Result<()> {
        let engine_arc = Arc::clone(&self.engine);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();
        let bg_cancel = Arc::clone(&self.bg_cancel);
        tokio::task::spawn_blocking(move || {
            let mut guard = engine_arc.lock();
            if guard.is_some() || !is_llm_model_ready(&cfg) {
                return Ok(());
            }
            let mut eng = Gemma4Engine::load(&path)?;
            let warm_prefix = format_gemma4_polish_speculative_prefix(
                &cfg.polish_system_prompt,
                cfg.polish_reasoning,
                None,
                None,
                POLISH_INSTRUCTION,
                None,
            );
            let sys_tokens = eng.tokenizer.encode(&warm_prefix, true, true);
            if !sys_tokens.is_empty() && sys_tokens.len() < MAX_CTX {
                let _ = eng.prefill_tokens(&sys_tokens, false, false, &bg_cancel);
                debug!(
                    tokens = sys_tokens.len(),
                    "Pre-warmed Gemma 4 Polish prefix KV cache"
                );
            }
            *guard = Some(eng);
            Ok(())
        })
        .await?
    }

    async fn prefill_speculative(&self, spec: SpeculativePrefill) {
        let prompt_prefix = match spec {
            SpeculativePrefill::Polish {
                system_prompt,
                reasoning,
                context_before,
                context_after,
                instruction,
                committed_speech,
            } => format_gemma4_polish_speculative_prefix(
                &system_prompt,
                reasoning,
                context_before.as_deref(),
                context_after.as_deref(),
                &instruction,
                committed_speech.as_deref(),
            ),
            SpeculativePrefill::Edit {
                system_prompt,
                reasoning,
                context_before,
                context_after,
                selected_text,
                history,
                committed_instruction,
            } => format_gemma4_edit_speculative_prefix(
                &system_prompt,
                reasoning,
                context_before.as_deref(),
                context_after.as_deref(),
                &selected_text,
                &history,
                committed_instruction.as_deref(),
            ),
        };
        if prompt_prefix.is_empty() {
            return;
        }
        let engine_arc = Arc::clone(&self.engine);
        let bg_gen = Arc::clone(&self.bg_gen);
        let bg_cancel = Arc::clone(&self.bg_cancel);
        let my_gen = bg_gen.fetch_add(1, Ordering::AcqRel) + 1;
        bg_cancel.store(true, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || {
            if bg_gen.load(Ordering::Acquire) != my_gen {
                return;
            }
            let mut guard = engine_arc.lock();
            if bg_gen.load(Ordering::Acquire) != my_gen {
                return;
            }
            let Some(eng) = guard.as_mut() else {
                return;
            };
            bg_cancel.store(false, Ordering::Release);
            let tokens = eng.tokenizer.encode(&prompt_prefix, true, true);
            if tokens.is_empty() || tokens.len() >= MAX_CTX - 64 {
                return;
            }
            let t0 = Instant::now();
            let before = common_prefix_len(&eng.cached_tokens, &tokens);
            if before == tokens.len() {
                return;
            }
            if eng
                .prefill_tokens(&tokens, false, false, &bg_cancel)
                .is_ok()
            {
                debug!(
                    total_tokens = tokens.len(),
                    new_tokens = eng.cached_tokens.len().saturating_sub(before),
                    elapsed_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "Speculative background KV prefill completed"
                );
            }
        })
        .await;
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> Result<EditResult> {
        self.bg_gen.fetch_add(1, Ordering::AcqRel);
        self.bg_cancel.store(true, Ordering::Release);

        let req_owned = req.clone();
        let engine_arc = Arc::clone(&self.engine);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();

        tokio::task::spawn_blocking(move || {
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            let mut guard = engine_arc.lock();
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            let eng = match guard.as_mut() {
                Some(e) => e,
                None => {
                    ensure!(
                        is_llm_model_ready(&cfg),
                        "Gemma 4 E4B モデルが未ダウンロードです。メニューバーからダウンロードしてください。"
                    );
                    guard.insert(Gemma4Engine::load(&path)?)
                }
            };
            let raw = run_metal_edit(eng, &req_owned, &on_delta)?;
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            let stripped = strip_thought_blocks(&raw);
            Ok(EditResult {
                replacement_text: clean_llm_replacement(&stripped, &req_owned.selected_text),
            })
        })
        .await?
    }
}

fn dispatch_filter_output(
    out: FilterOutput,
    on_delta: &TokenCallback,
    orphan_close_resets: &mut u32,
) {
    if out.reset {
        *orphan_close_resets += 1;
        on_delta(StreamEvent::Reset);
    }
    if let Some(clean_chunk) = out.text
        && !clean_chunk.is_empty()
    {
        on_delta(StreamEvent::Delta(&clean_chunk));
    }
}

struct StreamEmitter<'a> {
    utf8_dec: Utf8StreamDecoder,
    piece_bytes: Vec<u8>,
    full_text: String,
    filter: ThoughtStreamFilter,
    orphan_close_resets: u32,
    on_delta: &'a TokenCallback,
}

impl<'a> StreamEmitter<'a> {
    fn new(reasoning: bool, on_delta: &'a TokenCallback) -> Self {
        Self {
            utf8_dec: Utf8StreamDecoder::new(),
            piece_bytes: Vec::with_capacity(64),
            full_text: if reasoning {
                String::from("<|channel>thought\n")
            } else {
                String::new()
            },
            filter: if reasoning {
                ThoughtStreamFilter::new_inside_thought("<channel|>")
            } else {
                ThoughtStreamFilter::new()
            },
            orphan_close_resets: 0,
            on_delta,
        }
    }

    fn emit_token(&mut self, tok: u32, tokenizer: &Gemma4Tokenizer) -> (bool, String) {
        if tokenizer.is_eog(tok) {
            return (true, String::new());
        }
        self.piece_bytes.clear();
        tokenizer.decode_token_into(tok, true, &mut self.piece_bytes);
        let piece = self.utf8_dec.push_bytes(&self.piece_bytes);
        if piece == "<turn|>" || piece == "<eos>" || piece == "<end_of_turn>" {
            return (true, String::new());
        }
        if !piece.is_empty() {
            self.push_text(&piece);
        }
        (false, piece)
    }

    fn push_text(&mut self, text: &str) {
        self.full_text.push_str(text);
        let out = self.filter.push(text);
        dispatch_filter_output(out, self.on_delta, &mut self.orphan_close_resets);
    }

    fn finish(mut self) -> (String, u32) {
        let utf8_tail = self.utf8_dec.flush();
        if !utf8_tail.is_empty() {
            self.push_text(&utf8_tail);
        }
        if let Some(tail) = self.filter.finish()
            && !tail.is_empty()
        {
            (self.on_delta)(StreamEvent::Delta(&tail));
        }
        (self.full_text, self.orphan_close_resets)
    }
}

pub fn run_metal_edit(
    eng: &mut Gemma4Engine,
    req: &EditRequest,
    on_delta: &TokenCallback,
) -> Result<String> {
    let prompt = format_gemma4_chat_prompt(req);
    let tokens = eng.tokenizer.encode(&prompt, true, true);
    ensure!(!tokens.is_empty(), "Failed to tokenize prompt");
    ensure!(
        tokens.len() < MAX_CTX - 16,
        "Prompt too long ({} tokens, max {})",
        tokens.len(),
        MAX_CTX - 16
    );

    let greedy = req.temperature <= 0.01;
    let mut rng_state: u64 = 42 ^ (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

    let first_argmax = eng.prefill_tokens(&tokens, true, !greedy, &req.cancel)?;
    if req.cancel.load(Ordering::Acquire) {
        return Ok(String::new());
    }

    let mut next_token = if greedy {
        first_argmax.context("Missing first greedy token after prefill")?
    } else {
        eng.sample_from_logits(req.temperature, &mut rng_state)
    };

    let lookup_source: Vec<u32> = if greedy && !req.selected_text.is_empty() {
        eng.tokenizer.encode(&req.selected_text, false, false)
    } else {
        Vec::new()
    };

    let max_gen = (if req.reasoning { 4096 } else { 2048 }).min(MAX_CTX - tokens.len() - 1);
    let mut emitter = StreamEmitter::new(req.reasoning, on_delta);
    let mut generated_ids: Vec<u32> = Vec::with_capacity(256);
    let mut thought_tokens: u32 = 0;
    let mut forced_thought_close = false;

    let mut n_gen = 0usize;
    while n_gen < max_gen {
        if req.cancel.load(Ordering::Acquire) {
            break;
        }

        let (is_stop, last_piece) = emitter.emit_token(next_token, &eng.tokenizer);
        if is_stop {
            break;
        }
        generated_ids.push(next_token);
        n_gen += 1;
        if n_gen >= max_gen || eng.cached_tokens.len() + 1 >= MAX_CTX {
            break;
        }

        // Enforce reasoning token budget when inside a thought block.
        if let Some(end_tag) = emitter.filter.active_end_tag() {
            thought_tokens += 1;
            if req.reasoning_budget_tokens > 0
                && thought_tokens >= req.reasoning_budget_tokens
                && !forced_thought_close
            {
                let at_sentence_break = last_piece.ends_with('\n')
                    || last_piece.ends_with('.')
                    || last_piece.ends_with('。')
                    || last_piece.ends_with('!')
                    || last_piece.ends_with('?')
                    || last_piece.ends_with('！')
                    || last_piece.ends_with('？');
                let hard_cap = req
                    .reasoning_budget_tokens
                    .saturating_add(BUDGET_SOFT_LANDING_TOKENS);
                if at_sentence_break || thought_tokens >= hard_cap {
                    forced_thought_close = true;
                    let _ = eng.step_one(next_token, false)?;
                    let close_str = format!("\nDone.\n{end_tag}");
                    let close_tokens = eng.tokenizer.encode(&close_str, false, true);
                    if !close_tokens.is_empty()
                        && eng.cached_tokens.len() + close_tokens.len() < MAX_CTX
                    {
                        let mut full_seq = eng.cached_tokens.clone();
                        full_seq.extend_from_slice(&close_tokens);
                        let pred = eng.prefill_tokens(&full_seq, true, !greedy, &req.cancel)?;
                        emitter.push_text(&close_str);
                        next_token = if greedy {
                            pred.unwrap_or(eng.tokenizer.eos_id)
                        } else {
                            eng.sample_from_logits(req.temperature, &mut rng_state)
                        };
                        info!(
                            thought_tokens,
                            budget = req.reasoning_budget_tokens,
                            "Reasoning token budget reached; closing thought channel"
                        );
                        continue;
                    }
                }
            }
        }

        // Lossless Prompt Lookup speculative decoding (greedy mode, outside thought block).
        let can_speculate = greedy
            && emitter.filter.active_end_tag().is_none()
            && !lookup_source.is_empty()
            && eng.cached_tokens.len() + MAX_VERIF_M <= MAX_CTX;

        if can_speculate {
            let max_draft = (MAX_VERIF_M - 1).min(max_gen - n_gen);
            let drafts = lookup_prompt_draft(&lookup_source, &generated_ids, max_draft);
            if !drafts.is_empty() {
                let base_kv_len = eng.cached_tokens.len();
                let mut batch = Vec::with_capacity(1 + drafts.len());
                batch.push(next_token);
                batch.extend_from_slice(&drafts);

                let preds = eng.verify_batch(&batch)?;
                let mut accepted = 0usize;
                let mut stop_hit = false;
                let mut final_next = preds[0];

                for (i, &draft_tok) in drafts.iter().enumerate() {
                    if preds[i] == draft_tok {
                        let (is_eog, _) = emitter.emit_token(draft_tok, &eng.tokenizer);
                        accepted += 1;
                        if is_eog {
                            stop_hit = true;
                            break;
                        }
                        generated_ids.push(draft_tok);
                        n_gen += 1;
                        final_next = preds[i + 1];
                        if n_gen >= max_gen {
                            stop_hit = true;
                            break;
                        }
                    } else {
                        final_next = preds[i];
                        break;
                    }
                }

                // Retain KV entries for `next_token` plus accepted drafts; `final_next` is fed next.
                eng.cached_tokens.truncate(base_kv_len + 1 + accepted);

                if stop_hit {
                    break;
                }
                next_token = final_next;
                continue;
            }
        }

        let argmax = eng.step_one(next_token, !greedy)?;
        next_token = if greedy {
            argmax
        } else {
            eng.sample_from_logits(req.temperature, &mut rng_state)
        };
    }

    let (full_text, orphan_close_resets) = emitter.finish();

    if req.reasoning {
        info!(
            thought_tokens,
            forced_close = forced_thought_close,
            orphan_close_resets,
            budget = req.reasoning_budget_tokens,
            "Gemma 4 Metal 4 reasoning edit finished"
        );
    }

    Ok(full_text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::EditTurn;
    use crate::llm::gemma4::engine::ForwardMode;
    use crate::llm::gemma4::prompt::format_gemma4_system_prefix;

    fn synthetic_emitter_tokenizer() -> Gemma4Tokenizer {
        let vocab: &[(&str, u8)] = &[
            ("<eos>", 3),            // 0
            ("<bos>", 3),            // 1
            ("<turn|>", 3),          // 2
            ("<end_of_turn>", 1),    // 3
            ("<channel|>", 1),       // 4
            ("plan", 1),             // 5
            ("<0xE3>", 6),           // 6 ('あ' = E3 81 82)
            ("<0x81>", 6),           // 7
            ("<0x82>", 6),           // 8
            ("\u{2581}ok", 1),       // 9
        ];
        let mut arena = Vec::new();
        let mut spans = Vec::new();
        let mut types = Vec::new();
        for &(tok, ty) in vocab {
            let off = arena.len() as u32;
            arena.extend_from_slice(tok.as_bytes());
            spans.push((off, tok.len() as u32));
            types.push(ty);
        }
        Gemma4Tokenizer::build(arena, spans, types, Vec::new(), Vec::new(), 1, 0, true)
    }

    #[test]
    fn stream_emitter_filters_thought_assembles_utf8_and_stops_on_eog() {
        let tok = synthetic_emitter_tokenizer();
        let streamed = Arc::new(Mutex::new(String::new()));
        let resets = Arc::new(Mutex::new(0u32));
        let s_cb = Arc::clone(&streamed);
        let r_cb = Arc::clone(&resets);
        let cb: TokenCallback = Arc::new(move |ev| match ev {
            StreamEvent::Delta(d) => s_cb.lock().push_str(d),
            StreamEvent::Reset => {
                *r_cb.lock() += 1;
                s_cb.lock().clear();
            }
        });

        // Reasoning mode starts inside thought channel; split UTF-8 bytes after `<channel|>` stream intact.
        let mut em = StreamEmitter::new(true, &cb);
        assert!(!em.emit_token(5, &tok).0); // "plan" (suppressed)
        assert!(!em.emit_token(4, &tok).0); // "<channel|>"
        assert!(!em.emit_token(6, &tok).0); // 0xE3
        assert!(!em.emit_token(7, &tok).0); // 0x81
        assert!(!em.emit_token(8, &tok).0); // 0x82 -> "あ"
        assert!(!em.emit_token(9, &tok).0); // " ok"
        assert!(em.emit_token(2, &tok).0);  // "<turn|>" stops immediately
        let (full, orphan_resets) = em.finish();
        assert_eq!(orphan_resets, 0);
        assert_eq!(*resets.lock(), 0);
        assert_eq!(*streamed.lock(), "あ ok");
        assert_eq!(strip_thought_blocks(&full), "あ ok");

        // Non-reasoning mode stops on `<end_of_turn>` text marker as well as EOS.
        streamed.lock().clear();
        let mut em2 = StreamEmitter::new(false, &cb);
        assert!(!em2.emit_token(5, &tok).0);
        assert!(em2.emit_token(3, &tok).0);
        let (full2, _) = em2.finish();
        assert_eq!(full2, "plan");
        assert_eq!(*streamed.lock(), "plan");
    }

    #[test]
    #[ignore]
    fn bench_and_verify_metal_gemma4() {
        let cfg = LlmConfig::default();
        let path = llm_model_path(&cfg);
        if !path.exists() {
            println!("Skipping: GGUF missing at {}", path.display());
            return;
        }

        let t_load = Instant::now();
        let mut eng = Gemma4Engine::load(&path).expect("Gemma4Engine::load");
        println!(
            "[METAL 4 GEMMA4] load: {:.1} ms",
            t_load.elapsed().as_secs_f64() * 1000.0
        );

        let polish_req = EditRequest {
            selected_text: "こんにちは今日はとても良い天気ですね音声認識のパフォーマンスをテストしていますアップルシリコンのメタル4を使って非常に高速で軽量なローカル音声入力アプリを開発しています".to_string(),
            instruction: "元の入力内容や語順・話し言葉の雰囲気をそのまま維持しつつ、明らかな音声認識ミス・誤変換の修正と、意味を変えない自然な句読点・記号の調整だけを行ってください。".to_string(),
            system_prompt: cfg.polish_system_prompt.clone(),
            temperature: 0.0,
            reasoning: false,
            reasoning_budget_tokens: 0,
            context_before: Some("前の段落ではローカル音声認識の最適化について説明しました。".to_string()),
            context_after: None,
            history: Vec::new(),
            instruction_first: false,
            cancel: Arc::new(AtomicBool::new(false)),
        };

        let edit_req = EditRequest {
            selected_text: "明日の会議は14時からですが、資料の準備がまだ終わってないので少し遅れるかもしれません。".to_string(),
            instruction: "丁寧なビジネスメール調に書き直して".to_string(),
            system_prompt: cfg.edit_system_prompt.clone(),
            temperature: 0.0,
            reasoning: false,
            reasoning_budget_tokens: 0,
            context_before: Some("お世話になっております。田中です。".to_string()),
            context_after: Some("よろしくお願いいたします。".to_string()),
            history: Vec::new(),
            instruction_first: false,
            cancel: Arc::new(AtomicBool::new(false)),
        };

        let run_case = |eng: &mut Gemma4Engine, label: &str, req: &EditRequest| -> String {
            let prompt = format_gemma4_chat_prompt(req);
            let p_toks = eng.tokenizer.encode(&prompt, true, true).len();
            let t0 = Instant::now();
            let first_tok_ms = Arc::new(Mutex::new(None::<f64>));
            let ft = Arc::clone(&first_tok_ms);
            let cb: TokenCallback = Arc::new(move |ev| {
                if let StreamEvent::Delta(s) = ev
                    && !s.is_empty()
                {
                    let mut g = ft.lock();
                    if g.is_none() {
                        *g = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            });
            let out = run_metal_edit(eng, req, &cb).expect("run_metal_edit");
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ttft = first_tok_ms.lock().unwrap_or(total_ms);
            let n_out = eng.tokenizer.encode(&out, false, true).len();
            let gen_ms = (total_ms - ttft).max(1.0);
            let tps = (n_out.saturating_sub(1) as f64) / (gen_ms / 1000.0);
            println!(
                "[METAL 4 {label}] prompt_tok={p_toks} out_tok={n_out} TTFT={ttft:.1}ms total={total_ms:.1}ms eff_decode={tps:.1} tok/s\n  => {out}"
            );
            out
        };

        // Warmup and micro-profile M=1, M=3, M=6, M=64
        {
            eng.clear_kv_cache();
            let _ = eng
                .forward_batch(&[2], 0, ForwardMode::LastTokenLogits { full_logits: false })
                .unwrap();
            let dummy: Vec<u32> = vec![2; 64];
            let t0 = Instant::now();
            let _ = eng.forward_batch(&dummy, 0, ForwardMode::KvOnly).unwrap();
            println!(
                "[PROFILE] M=64 KvOnly:       {:.2} ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let t1 = Instant::now();
            let _ = eng
                .forward_batch(&[2], 64, ForwardMode::LastTokenLogits { full_logits: false })
                .unwrap();
            println!(
                "[PROFILE] M=1  Decode step:   {:.2} ms",
                t1.elapsed().as_secs_f64() * 1000.0
            );
            let t2 = Instant::now();
            let _ = eng
                .forward_batch(&[2, 2, 2], 65, ForwardMode::AllTokensArgmax)
                .unwrap();
            println!(
                "[PROFILE] M=3  Verify batch:  {:.2} ms",
                t2.elapsed().as_secs_f64() * 1000.0
            );
            let t3 = Instant::now();
            let _ = eng
                .forward_batch(&[2, 2, 2, 2, 2, 2], 68, ForwardMode::AllTokensArgmax)
                .unwrap();
            println!(
                "[PROFILE] M=6  Verify batch:  {:.2} ms",
                t3.elapsed().as_secs_f64() * 1000.0
            );
        }

        // 1. Cold runs
        eng.clear_kv_cache();
        let polish_cold = run_case(&mut eng, "polish_ja COLD", &polish_req);
        eng.clear_kv_cache();
        let edit_cold = run_case(&mut eng, "edit_ja COLD", &edit_req);

        // 2. System-prompt pre-warmed
        let no_cancel = AtomicBool::new(false);
        eng.clear_kv_cache();
        let sys_p = format_gemma4_system_prefix(&cfg.polish_system_prompt, false);
        let sys_toks = eng.tokenizer.encode(&sys_p, true, true);
        eng.prefill_tokens(&sys_toks, false, false, &no_cancel).unwrap();
        let _ = run_case(&mut eng, "polish_ja SYS_CACHED", &polish_req);

        // 3. Edit speculative prefill
        eng.clear_kv_cache();
        let spec_edit = format_gemma4_edit_speculative_prefix(
            &cfg.edit_system_prompt,
            false,
            edit_req.context_before.as_deref(),
            edit_req.context_after.as_deref(),
            &edit_req.selected_text,
            &[],
            None,
        );
        let spec_toks = eng.tokenizer.encode(&spec_edit, true, true);
        eng.prefill_tokens(&spec_toks, false, false, &no_cancel).unwrap();
        let edit_spec = run_case(&mut eng, "edit_ja SPEC_PREFILLED", &edit_req);

        // 4. Polish speculative prefill (`instruction_first = true`)
        let mut polish_if = polish_req.clone();
        polish_if.instruction_first = true;
        eng.clear_kv_cache();
        let committed_part = "こんにちは今日はとても良い天気ですね音声認識のパフォーマンスをテストしていますアップルシリコンのメタル4を使って非常に高速で軽量なローカル音声入力アプリを";
        let spec_polish = format_gemma4_polish_speculative_prefix(
            &cfg.polish_system_prompt,
            false,
            polish_if.context_before.as_deref(),
            polish_if.context_after.as_deref(),
            &polish_if.instruction,
            Some(committed_part),
        );
        let spec_ptoks = eng.tokenizer.encode(&spec_polish, true, true);
        eng.prefill_tokens(&spec_ptoks, false, false, &no_cancel).unwrap();
        let polish_spec_if = run_case(&mut eng, "polish_ja INST_FIRST+SPEC", &polish_if);

        // 5. Multi-turn follow-up Edit
        let followup_req = EditRequest {
            history: vec![EditTurn {
                instruction: edit_req.instruction.clone(),
                result: edit_spec.clone(),
            }],
            instruction: "もう少し簡潔に一文でまとめて".to_string(),
            ..edit_req.clone()
        };
        let spec_fu = format_gemma4_edit_speculative_prefix(
            &cfg.edit_system_prompt,
            false,
            followup_req.context_before.as_deref(),
            followup_req.context_after.as_deref(),
            &followup_req.selected_text,
            &followup_req.history,
            None,
        );
        let spec_fu_toks = eng.tokenizer.encode(&spec_fu, true, true);
        eng.prefill_tokens(&spec_fu_toks, false, false, &no_cancel).unwrap();
        let fu_out = run_case(&mut eng, "edit_ja FOLLOWUP_TURN2", &followup_req);
        assert!(!fu_out.trim().is_empty(), "Follow-up edit produced empty output");

        // 6. Reasoning + temperature sampling
        let mut reasoning_req = edit_req.clone();
        reasoning_req.reasoning = true;
        reasoning_req.reasoning_budget_tokens = 40;
        reasoning_req.temperature = 0.2;
        let reasoning_raw = run_case(&mut eng, "edit_ja REASONING+TEMP0.2", &reasoning_req);
        let reasoning_clean = strip_thought_blocks(&reasoning_raw);
        println!("  [REASONING CLEAN] => {reasoning_clean}");
        assert!(!reasoning_clean.is_empty(), "Reasoning edit produced empty clean output");

        assert_eq!(edit_cold, edit_spec, "Edit speculative prefill diverged from cold!");
        assert!(!polish_spec_if.trim().is_empty(), "Instruction-first polish produced empty output");
        assert_eq!(
            polish_cold,
            "こんにちは。今日はとても良い天気ですね。音声認識のパフォーマンスをテストしています。AppleシリコンのM4を使って、非常に高速で軽量なローカル音声入力アプリを開発しています。",
            "Polish cold output diverged from reference baseline!"
        );
        assert_eq!(
            edit_cold,
            "明日の会議は14時より開始予定ですが、資料の準備が未了のため、少々遅れてしまう可能性がございます。",
            "Edit cold output diverged from reference baseline!"
        );
    }
}
