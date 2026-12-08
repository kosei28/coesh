pub mod anthropic;
pub mod embedded_llama;
pub mod ollama;
pub mod openai_compat;

use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use async_trait::async_trait;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct EditTurn {
    pub instruction: String,
    pub result: String,
}

#[derive(Debug, Clone)]
pub struct EditRequest {
    pub selected_text: String,
    pub instruction: String,
    pub system_prompt: String,
    pub temperature: f32,
    pub reasoning: bool,
    /// Soft/hard upper bound on internal thinking tokens when `reasoning == true` (`0` = unlimited).
    pub reasoning_budget_tokens: u32,
    /// Previous edit turns while the current floating HUD session has remained open.
    pub history: Vec<EditTurn>,
    /// Cooperative cancellation flag checked per token/chunk so Esc or shortcut interruption aborts immediately.
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone)]
pub struct EditResult {
    pub replacement_text: String,
}

#[derive(Debug, Clone, Copy)]
pub enum StreamEvent<'a> {
    Delta(&'a str),
    Reset,
}

pub type TokenCallback = Arc<dyn Fn(StreamEvent<'_>) + Send + Sync>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn id(&self) -> &str;
    fn display_name(&self) -> &str;
    fn model_name(&self) -> &str;

    async fn health_check(&self) -> ProviderHealth;

    /// Optional warmup hook for embedded models.
    async fn preload(&self) -> anyhow::Result<()> {
        Ok(())
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult>;
}

/// Factory for swappable LLM backends.
pub fn build_llm_provider(cfg: &LlmConfig) -> Arc<dyn LlmProvider> {
    match cfg.provider.as_str() {
        "embedded_llama_cpp" => Arc::new(embedded_llama::EmbeddedLlamaLlmProvider::new(cfg)),
        "ollama" => Arc::new(ollama::OllamaLlmProvider::new(cfg)),
        "openai_compatible" => Arc::new(openai_compat::OpenAiCompatLlmProvider::new(cfg)),
        "anthropic" => Arc::new(anthropic::AnthropicLlmProvider::new(cfg)),
        other => {
            tracing::warn!("Unknown LLM provider '{other}', falling back to embedded_llama_cpp");
            Arc::new(embedded_llama::EmbeddedLlamaLlmProvider::new(cfg))
        }
    }
}

pub fn build_edit_user_prompt(selected_text: &str, instruction: &str) -> String {
    format!(
        "<selected_text>\n{selected_text}\n</selected_text>\n\n<instruction>\n{instruction}\n</instruction>\n\nOutput ONLY the edited replacement text:"
    )
}

pub fn build_followup_user_prompt(instruction: &str) -> String {
    format!(
        "<follow_up_instruction>\n{instruction}\n</follow_up_instruction>\n\nApply this follow-up instruction using the conversation history (you may refer back to the original <selected_text> or any earlier draft in this session) and output ONLY the updated replacement text:"
    )
}

/// Strip outer markdown code fences if the LLM wrapped a plain-text edit when the original selection had none.
pub fn clean_llm_replacement(raw: &str, original_selection: &str) -> String {
    let trimmed = raw.trim();
    if original_selection.contains("```") {
        return trimmed.to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(after_lang) = rest.find('\n').map(|idx| &rest[idx + 1..]) {
            if let Some(inner) = after_lang.strip_suffix("```") {
                return inner.trim_matches('\n').to_string();
            }
        }
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_unwanted_markdown_fences_only_when_original_had_none() {
        assert_eq!(
            clean_llm_replacement("```text\nこんにちは！\n```", "こんにちは"),
            "こんにちは！"
        );
        assert_eq!(
            clean_llm_replacement("```rust\nfn main() {}\n```", "```rust\nfn a() {}\n```"),
            "```rust\nfn main() {}\n```"
        );
    }
}
