use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::{
    build_edit_user_prompt, build_followup_user_prompt, clean_llm_replacement, EditRequest,
    EditResult, LlmProvider, TokenCallback,
};
use crate::models::{is_llm_model_ready, llm_model_path};
use anyhow::{Context, Result};
use async_trait::async_trait;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use tracing::info;

static LLAMA_BACKEND: OnceLock<Arc<LlamaBackend>> = OnceLock::new();

fn global_backend() -> Result<Arc<LlamaBackend>> {
    if let Some(b) = LLAMA_BACKEND.get() {
        return Ok(Arc::clone(b));
    }
    let mut backend = LlamaBackend::init().context("Failed to initialize llama.cpp backend")?;
    backend.void_logs();
    let arc = Arc::new(backend);
    let _ = LLAMA_BACKEND.set(Arc::clone(&arc));
    Ok(Arc::clone(LLAMA_BACKEND.get().unwrap()))
}

struct LoadedLlama {
    backend: Arc<LlamaBackend>,
    model: LlamaModel,
}

/// Embedded in-process llama.cpp (Metal GPU) LLM provider for Gemma 4 E4B GGUF.
/// Zero external servers, zero Ollama dependency.
pub struct EmbeddedLlamaLlmProvider {
    cfg: LlmConfig,
    model_path: PathBuf,
    loaded: Arc<Mutex<Option<LoadedLlama>>>,
}

impl EmbeddedLlamaLlmProvider {
    pub fn new(cfg: &LlmConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            model_path: llm_model_path(cfg),
            loaded: Arc::new(Mutex::new(None)),
        }
    }
}

#[async_trait]
impl LlmProvider for EmbeddedLlamaLlmProvider {
    fn id(&self) -> &str {
        "embedded_llama_cpp"
    }

    fn display_name(&self) -> &str {
        "Gemma 4 E4B (Embedded Metal)"
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_llm_model_ready(&self.cfg);
        let loaded = self.loaded.lock().map(|g| g.is_some()).unwrap_or(false);
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded in Metal GPU memory".to_string()
            } else if downloaded {
                "Model downloaded (loads on first edit)".to_string()
            } else {
                "Model not downloaded yet".to_string()
            },
        }
    }

    async fn preload(&self) -> Result<()> {
        let loaded_arc = Arc::clone(&self.loaded);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM engine lock poisoned"))?;
            if guard.is_some() || !is_llm_model_ready(&cfg) {
                return Ok(());
            }
            *guard = Some(load_llama_model(&path)?);
            Ok(())
        })
        .await?
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> Result<EditResult> {
        let req_owned = req.clone();
        let loaded_arc = Arc::clone(&self.loaded);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();

        tokio::task::spawn_blocking(move || {
            if req_owned.cancel.load(Ordering::Acquire) {
                anyhow::bail!("Cancelled");
            }
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM engine lock poisoned"))?;
            if req_owned.cancel.load(Ordering::Acquire) {
                anyhow::bail!("Cancelled");
            }
            if guard.is_none() {
                anyhow::ensure!(
                    is_llm_model_ready(&cfg),
                    "Gemma 4 E4B モデルが未ダウンロードです。メニューバーからダウンロードしてください。"
                );
                *guard = Some(load_llama_model(&path)?);
            }
            let engine = guard.as_ref().unwrap();
            let raw = run_llama_edit(engine, &req_owned, &on_delta)?;
            if req_owned.cancel.load(Ordering::Acquire) {
                anyhow::bail!("Cancelled");
            }
            let stripped = strip_thought_blocks(&raw);
            Ok(EditResult {
                replacement_text: clean_llm_replacement(&stripped, &req_owned.selected_text),
            })
        })
        .await?
    }
}

fn load_llama_model(path: &Path) -> Result<LoadedLlama> {
    info!(path = %path.display(), "Loading embedded Gemma 4 E4B GGUF onto Metal GPU");
    let backend = global_backend()?;
    let model_params = LlamaModelParams::default().with_n_gpu_layers(999);
    let model = LlamaModel::load_from_file(&backend, path, &model_params)
        .with_context(|| format!("Failed to load GGUF model at {}", path.display()))?;
    info!("Embedded Gemma 4 E4B GGUF loaded");
    Ok(LoadedLlama { backend, model })
}

/// Render the exact Google Gemma 4 Canonical Chat Template.
///
/// - When `req.reasoning == false`: omits `<|think|>` in the system turn and ends with
///   `<|turn>model\n`, which is Gemma 4's native non-thinking mode (zero reasoning tokens).
/// - When `req.reasoning == true`: injects `<|think|>\n` at the top of the system turn; the
///   resulting `<|channel>thought\n...<channel|>` trace is filtered out before display/paste.
fn format_gemma4_chat_prompt(req: &EditRequest) -> String {
    let mut prompt = String::with_capacity(1024);

    prompt.push_str("<|turn>system\n");
    if req.reasoning {
        prompt.push_str("<|think|>\n");
    }
    prompt.push_str(req.system_prompt.trim());
    if req.reasoning {
        prompt.push_str(
            "\nKeep your internal reasoning very brief (2-4 short lines max): quickly identify the exact edits needed without overthinking or second-guessing, then output the final text immediately.",
        );
    }
    prompt.push_str("<turn|>\n");

    if req.history.is_empty() {
        let user_prompt = build_edit_user_prompt(&req.selected_text, &req.instruction);
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&user_prompt);
        prompt.push_str("<turn|>\n");
    } else {
        for (idx, turn) in req.history.iter().enumerate() {
            let user_turn = if idx == 0 {
                build_edit_user_prompt(&req.selected_text, &turn.instruction)
            } else {
                build_followup_user_prompt(&turn.instruction)
            };
            prompt.push_str("<|turn>user\n");
            prompt.push_str(&user_turn);
            prompt.push_str("<turn|>\n");
            prompt.push_str("<|turn>model\n");
            prompt.push_str(turn.result.trim());
            prompt.push_str("<turn|>\n");
        }
        let latest_user = build_followup_user_prompt(&req.instruction);
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&latest_user);
        prompt.push_str("<turn|>\n");
    }

    prompt.push_str("<|turn>model\n");
    prompt
}

fn run_llama_edit(
    engine: &LoadedLlama,
    req: &EditRequest,
    on_delta: &TokenCallback,
) -> Result<String> {
    let prompt = format_gemma4_chat_prompt(req);

    let vocab = engine.model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    anyhow::ensure!(!tokens.is_empty(), "Failed to tokenize prompt");

    let max_gen: u32 = if req.reasoning { 4096 } else { 2048 };
    let n_ctx = (tokens.len() as u32 + max_gen + 16).clamp(4096, 16384);
    let ctx_params = LlamaContextParams::default().with_n_ctx(NonZeroU32::new(n_ctx));
    let mut ctx = engine
        .model
        .new_context(&engine.backend, ctx_params)
        .context("Failed to create llama.cpp context")?;

    let batch_cap = tokens.len().max(512);
    let mut batch = LlamaBatch::new(batch_cap, 1);
    let last_idx = tokens.len().saturating_sub(1);
    for (i, &tok) in tokens.iter().enumerate() {
        batch.add(tok, i as i32, &[0], i == last_idx)?;
    }

    ctx.decode(&mut batch).context("llama.cpp prefill failed")?;

    let mut sampler = if req.temperature <= 0.01 {
        LlamaSampler::greedy()
    } else {
        LlamaSampler::chain_simple([
            LlamaSampler::top_k(40),
            LlamaSampler::top_p(0.95, 1),
            LlamaSampler::temp(req.temperature),
            LlamaSampler::dist(42),
        ])
    };

    let mut n_cur = tokens.len() as i32;
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut full_text = String::new();
    let mut filter = ThoughtStreamFilter::new();
    let mut thought_tokens: u32 = 0;
    let mut forced_thought_close = false;

    for _ in 0..max_gen {
        if req.cancel.load(Ordering::Acquire) {
            break;
        }
        let token = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        // Request special tokens (`special = true`) so `<|channel>`, `<channel|>`, `<turn|>`
        // are emitted explicitly and never leak raw thinking text into the HUD or output.
        let piece_bytes = vocab.token_to_piece(token, true, None);
        let mut piece = String::with_capacity(piece_bytes.len() * 2);
        let (_res, _read, _had_err) = decoder.decode_to_string(&piece_bytes, &mut piece, false);

        if piece == "<turn|>" || piece == "<eos>" || piece == "<end_of_turn>" {
            break;
        }

        if !piece.is_empty() {
            full_text.push_str(&piece);
            if let Some(clean_chunk) = filter.push(&piece) {
                if !clean_chunk.is_empty() {
                    on_delta(&clean_chunk);
                }
            }
        }

        batch.clear();
        batch.add(token, n_cur, &[0], true)?;
        n_cur += 1;
        ctx.decode(&mut batch).context("llama.cpp decode failed")?;

        // Enforce a concise thinking budget by closing the thought channel cleanly when exceeded.
        if let Some(end_tag) = filter.active_end_tag() {
            thought_tokens += 1;
            if req.reasoning_budget_tokens > 0
                && thought_tokens >= req.reasoning_budget_tokens
                && !forced_thought_close
            {
                forced_thought_close = true;
                let close_str = format!("\n{end_tag}\n");
                let close_tokens = vocab.tokenize(close_str.as_bytes(), false, true);
                if !close_tokens.is_empty()
                    && (n_cur as u32) + (close_tokens.len() as u32) < n_ctx
                {
                    batch.clear();
                    let last_close = close_tokens.len() - 1;
                    for (idx, &ctok) in close_tokens.iter().enumerate() {
                        batch.add(ctok, n_cur, &[0], idx == last_close)?;
                        n_cur += 1;
                    }
                    ctx.decode(&mut batch)
                        .context("llama.cpp decode failed while closing thought channel")?;
                    full_text.push_str(&close_str);
                    if let Some(clean_chunk) = filter.push(&close_str) {
                        if !clean_chunk.is_empty() {
                            on_delta(&clean_chunk);
                        }
                    }
                    info!(
                        thought_tokens,
                        budget = req.reasoning_budget_tokens,
                        "Reasoning token budget reached; closing thought channel"
                    );
                }
            }
        }
    }

    if req.reasoning {
        info!(
            thought_tokens,
            forced_close = forced_thought_close,
            budget = req.reasoning_budget_tokens,
            "Gemma 4 reasoning edit finished"
        );
    }

    if let Some(tail) = filter.finish() {
        if !tail.is_empty() {
            on_delta(&tail);
        }
    }

    Ok(full_text)
}

const THOUGHT_TAG_PAIRS: [(&str, &str); 3] = [
    ("<|channel>", "<channel|>"),
    ("<|thought>", "<thought|>"),
    ("<think>", "</think>"),
];

/// Streaming filter that suppresses Gemma 4 `<|channel>thought...<channel|>` (and fallback
/// `<|thought>...<thought|>` / `<think>...</think>`) blocks from live HUD deltas.
struct ThoughtStreamFilter {
    buf: String,
    active_end_tag: Option<&'static str>,
    emitted_any: bool,
}

impl ThoughtStreamFilter {
    fn new() -> Self {
        Self {
            buf: String::new(),
            active_end_tag: None,
            emitted_any: false,
        }
    }

    fn active_end_tag(&self) -> Option<&'static str> {
        self.active_end_tag
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        self.buf.push_str(piece);
        let mut out = String::new();

        loop {
            if let Some(end_tag) = self.active_end_tag {
                if let Some(end_idx) = self.buf.find(end_tag) {
                    self.buf.drain(..end_idx + end_tag.len());
                    self.active_end_tag = None;
                    // Trim leading newlines immediately after closing a thought block
                    if !self.emitted_any {
                        let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\n', '\r']).len();
                        if trimmed_len > 0 {
                            self.buf.drain(..trimmed_len);
                        }
                    }
                    continue;
                }
                // Still inside thought block: keep only a small tail in case end_tag spans chunks
                let keep = end_tag.len();
                if self.buf.len() > keep * 2 {
                    let drop_to = self.buf.floor_char_boundary(self.buf.len() - keep);
                    self.buf.drain(..drop_to);
                }
                break;
            }

            // Not inside a thought block: check if any start tag appears in `self.buf`
            let earliest = THOUGHT_TAG_PAIRS
                .iter()
                .filter_map(|&(start, end)| self.buf.find(start).map(|idx| (idx, start, end)))
                .min_by_key(|&(idx, _, _)| idx);

            if let Some((idx, start, end)) = earliest {
                if idx > 0 {
                    out.push_str(&self.buf[..idx]);
                }
                self.buf.drain(..idx + start.len());
                self.active_end_tag = Some(end);
                continue;
            }

            // If buffer ends with a possible prefix of a start tag (starts with '<'), hold that tail
            if let Some(lt_idx) = self.buf.rfind('<') {
                let tail = &self.buf[lt_idx..];
                let maybe_tag_prefix = THOUGHT_TAG_PAIRS
                    .iter()
                    .any(|&(start, _)| start.starts_with(tail));
                if maybe_tag_prefix {
                    if lt_idx > 0 {
                        out.push_str(&self.buf[..lt_idx]);
                        self.buf.drain(..lt_idx);
                    }
                    break;
                }
            }

            out.push_str(&self.buf);
            self.buf.clear();
            break;
        }

        if !self.emitted_any {
            let trimmed = out.trim_start_matches(['\n', '\r']);
            if trimmed.is_empty() {
                return None;
            }
            let result = trimmed.to_string();
            self.emitted_any = true;
            Some(result)
        } else if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn finish(&mut self) -> Option<String> {
        if self.active_end_tag.is_some() || self.buf.is_empty() {
            self.buf.clear();
            return None;
        }
        let rem = std::mem::take(&mut self.buf);
        let cleaned = if !self.emitted_any {
            rem.trim_start_matches(['\n', '\r']).to_string()
        } else {
            rem
        };
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }
}

fn strip_thought_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    for &(start_tag, end_tag) in &THOUGHT_TAG_PAIRS {
        while let Some(start) = out.find(start_tag) {
            if let Some(rel_end) = out[start..].find(end_tag) {
                let end = start + rel_end + end_tag.len();
                out.replace_range(start..end, "");
            } else {
                // Unclosed thought block (e.g. hit max_gen while thinking): drop it
                out.truncate(start);
                break;
            }
        }
        // Guard against orphan closing tags (e.g. `...<channel|>answer`)
        if let Some(end_idx) = out.find(end_tag) {
            out.drain(..end_idx + end_tag.len());
        }
    }
    out.replace("<turn|>", "")
        .replace("<eos>", "")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_gemma4_thought_block() {
        let s1 = "<|channel>thought\nThinking Process:\n1. Rewrite politely.\n<channel|>\nこんにちは、よろしくお願いいたします。";
        assert_eq!(strip_thought_blocks(s1), "こんにちは、よろしくお願いいたします。");

        let s2 = "<|thought>\nThinking...\n<thought|>\nこんにちは、よろしくお願いいたします。";
        assert_eq!(strip_thought_blocks(s2), "こんにちは、よろしくお願いいたします。");

        // Verify streaming filter never leaks thought tokens
        let mut filter = ThoughtStreamFilter::new();
        let mut streamed = String::new();
        for chunk in [
            "<|chan",
            "nel>thought\nLet me think...",
            "<chan",
            "nel|>\n",
            "丁寧な",
            "表現です。",
        ] {
            if let Some(c) = filter.push(chunk) {
                streamed.push_str(&c);
            }
        }
        if let Some(tail) = filter.finish() {
            streamed.push_str(&tail);
        }
        assert_eq!(streamed, "丁寧な表現です。");

        // Orphan closing tag guard
        assert_eq!(
            strip_thought_blocks("Thinking...<channel|>こんにちは。"),
            "こんにちは。"
        );
    }
}
