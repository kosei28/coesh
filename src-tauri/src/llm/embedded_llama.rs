use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::{
    build_edit_user_prompt, clean_llm_replacement, EditRequest, EditResult, LlmProvider,
    TokenCallback,
};
use crate::models::{is_llm_model_ready, llm_model_path};
use anyhow::{Context, Result};
use async_trait::async_trait;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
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
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM engine lock poisoned"))?;
            if guard.is_none() {
                anyhow::ensure!(
                    is_llm_model_ready(&cfg),
                    "Gemma 4 E4B モデルが未ダウンロードです。メニューバーからダウンロードしてください。"
                );
                *guard = Some(load_llama_model(&path)?);
            }
            let engine = guard.as_ref().unwrap();
            let raw = run_llama_edit(engine, &req_owned, &on_delta)?;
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

fn format_chat_prompt(model: &LlamaModel, system_prompt: &str, user_prompt: &str) -> String {
    if let Ok(tmpl) = model.chat_template(None) {
        if let (Ok(sys), Ok(usr)) = (
            LlamaChatMessage::new("system".to_string(), system_prompt.to_string()),
            LlamaChatMessage::new("user".to_string(), user_prompt.to_string()),
        ) {
            if let Ok(rendered) = model.apply_chat_template(&tmpl, &[sys, usr], true) {
                return rendered;
            }
        }
    }

    // Fallback to standard Gemma 4 turn tags with empty thought block for direct output
    format!(
        "<|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|thought>\n<thought|>\n"
    )
}

fn run_llama_edit(
    engine: &LoadedLlama,
    req: &EditRequest,
    on_delta: &TokenCallback,
) -> Result<String> {
    let user_prompt = build_edit_user_prompt(&req.selected_text, &req.instruction);
    let prompt = format_chat_prompt(&engine.model, &req.system_prompt, &user_prompt);

    let vocab = engine.model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    anyhow::ensure!(!tokens.is_empty(), "Failed to tokenize prompt");

    let n_ctx = (tokens.len() as u32 + 2048).clamp(4096, 16384);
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
    let max_gen = 2048;
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut full_text = String::new();
    let mut in_thought = false;
    let mut pending_stream = String::new();

    for _ in 0..max_gen {
        let token = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        let piece_bytes = vocab.token_to_piece(token, false, None);
        let mut piece = String::with_capacity(piece_bytes.len() * 2);
        let (_res, _read, _had_err) = decoder.decode_to_string(&piece_bytes, &mut piece, false);

        if !piece.is_empty() {
            full_text.push_str(&piece);
            pending_stream.push_str(&piece);

            // Suppress `<|thought>...<thought|>` blocks from the live HUD stream
            if !in_thought && pending_stream.contains("<|thought>") {
                in_thought = true;
            }
            if in_thought {
                if let Some(end_idx) = pending_stream.find("<thought|>") {
                    in_thought = false;
                    let after = pending_stream[end_idx + "<thought|>".len()..].to_string();
                    pending_stream.clear();
                    if !after.is_empty() {
                        on_delta(&after);
                    }
                }
            } else if !pending_stream.starts_with('<') || pending_stream.len() > 12 {
                let to_emit = std::mem::take(&mut pending_stream);
                on_delta(&to_emit);
            }
        }

        batch.clear();
        batch.add(token, n_cur, &[0], true)?;
        n_cur += 1;
        ctx.decode(&mut batch).context("llama.cpp decode failed")?;
    }

    if !in_thought && !pending_stream.is_empty() {
        on_delta(&pending_stream);
    }

    Ok(full_text)
}

fn strip_thought_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(start) = out.find("<|thought>") {
        if let Some(rel_end) = out[start..].find("<thought|>") {
            let end = start + rel_end + "<thought|>".len();
            out.replace_range(start..end, "");
        } else {
            break;
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_gemma4_thought_block() {
        let s = "<|thought>\nThinking...\n<thought|>\nこんにちは、よろしくお願いいたします。";
        assert_eq!(strip_thought_blocks(s), "こんにちは、よろしくお願いいたします。");
    }
}
