pub mod anthropic;
pub mod gguf;
#[cfg(target_os = "macos")]
pub mod metal_gemma4;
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

/// Static instruction used by Dictation Polish mode (shared by orchestrator & speculative prefill).
pub const POLISH_INSTRUCTION: &str = "元の入力内容や語順・話し言葉の雰囲気をそのまま維持しつつ、明らかな音声認識ミス・誤変換の修正と、意味を変えない自然な句読点・記号の調整だけを行ってください。接続詞を補ったり、別の意図のまとまりを読点（、）で無理に一文へ繋いだりせず、不完全な文でも意味の切れ目では句点（。）で区切って構いません。";

#[derive(Debug, Clone)]
pub struct EditRequest {
    pub selected_text: String,
    pub instruction: String,
    pub system_prompt: String,
    pub temperature: f32,
    pub reasoning: bool,
    /// Soft/hard upper bound on internal thinking tokens when `reasoning == true` (`0` = unlimited).
    pub reasoning_budget_tokens: u32,
    /// Optional reference-only text immediately preceding the cursor/selection in the input field.
    pub context_before: Option<String>,
    /// Optional reference-only text immediately following the cursor/selection in the input field.
    pub context_after: Option<String>,
    /// Previous edit turns while the current floating HUD session has remained open.
    pub history: Vec<EditTurn>,
    /// When `true` (Dictation Polish mode), place the static `<instruction>` BEFORE `<selected_text>`
    /// so the entire prompt prefix + streaming committed speech can be KV-prefilled while speaking.
    pub instruction_first: bool,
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

    /// Optional speculative background KV-cache prefill while the user is speaking.
    async fn prefill_prefix(&self, _prompt_prefix: String) {}

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult>;
}

/// Factory for swappable LLM backends.
pub fn build_llm_provider(cfg: &LlmConfig) -> Arc<dyn LlmProvider> {
    match cfg.provider.as_str() {
        "embedded_llama_cpp" => build_embedded_llm(cfg),
        "ollama" => Arc::new(ollama::OllamaLlmProvider::new(cfg)),
        "openai_compatible" => Arc::new(openai_compat::OpenAiCompatLlmProvider::new(cfg)),
        "anthropic" => Arc::new(anthropic::AnthropicLlmProvider::new(cfg)),
        other => {
            tracing::warn!("Unknown LLM provider '{other}', falling back to embedded_llama_cpp");
            build_embedded_llm(cfg)
        }
    }
}

fn build_embedded_llm(cfg: &LlmConfig) -> Arc<dyn LlmProvider> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(metal_gemma4::EmbeddedGemma4MetalProvider::new(cfg))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(ollama::OllamaLlmProvider::new(cfg))
    }
}

pub fn build_edit_user_prompt(
    selected_text: &str,
    instruction: &str,
    context_before: Option<&str>,
    context_after: Option<&str>,
) -> String {
    build_edit_user_prompt_ordered(selected_text, instruction, context_before, context_after, false)
}

pub fn build_edit_user_prompt_ordered(
    selected_text: &str,
    instruction: &str,
    context_before: Option<&str>,
    context_after: Option<&str>,
    instruction_first: bool,
) -> String {
    let before = context_before.filter(|s| !s.trim().is_empty());
    let after = context_after.filter(|s| !s.trim().is_empty());

    let mut prompt = String::with_capacity(selected_text.len() + instruction.len() + 512);
    let has_ctx = before.is_some() || after.is_some();
    if has_ctx {
        prompt.push_str(
            "<surrounding_context note=\"reference only — match terminology, tone, and continuity, but NEVER repeat or include any of this surrounding text in your output\">\n",
        );
        if let Some(b) = before {
            prompt.push_str("<before>\n");
            prompt.push_str(b);
            prompt.push_str("\n</before>\n");
        }
        if let Some(a) = after {
            prompt.push_str("<after>\n");
            prompt.push_str(a);
            prompt.push_str("\n</after>\n");
        }
        prompt.push_str("</surrounding_context>\n\n");
    }

    if instruction_first {
        prompt.push_str("<instruction>\n");
        prompt.push_str(instruction);
        prompt.push_str("\n</instruction>\n\n<selected_text>\n");
        prompt.push_str(selected_text);
        prompt.push_str("\n</selected_text>\n\nOutput ONLY the edited replacement text:");
    } else if !has_ctx {
        prompt.push_str("<selected_text>\n");
        prompt.push_str(selected_text);
        prompt.push_str("\n</selected_text>\n\n<instruction>\n");
        prompt.push_str(instruction);
        prompt.push_str("\n</instruction>\n\nOutput ONLY the edited replacement text:");
    } else {
        prompt.push_str("<selected_text>\n");
        prompt.push_str(selected_text);
        prompt.push_str("\n</selected_text>\n\n<instruction>\n");
        prompt.push_str(instruction);
        prompt.push_str(
            "\n</instruction>\n\nOutput ONLY the replacement text for <selected_text> (do NOT include text from <surrounding_context>):",
        );
    }
    prompt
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
