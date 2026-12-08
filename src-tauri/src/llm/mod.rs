#[cfg(target_os = "macos")]
pub mod gemma4;
pub mod gguf;
pub mod openai_compat;

use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use async_trait::async_trait;
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Static instruction used by Dictation Polish mode.
pub const POLISH_INSTRUCTION: &str = "元の入力内容や語順・話し言葉の雰囲気をそのまま維持しつつ、明らかな音声認識ミス・誤変換の修正と、意味を変えない自然な句読点・記号の調整だけを行ってください。接続詞を補ったり、別の意図のまとまりを読点（、）で無理に一文へ繋いだりせず、不完全な文でも意味の切れ目では句点（。）で区切って構いません。";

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
    /// Upper bound on internal thinking tokens when `reasoning == true` (`0` = unlimited).
    pub reasoning_budget_tokens: u32,
    pub context_before: Option<String>,
    pub context_after: Option<String>,
    pub history: Vec<EditTurn>,
    /// Place `<instruction>` before `<selected_text>` so static polish instructions and streaming
    /// committed speech can be KV-prefilled while speaking.
    pub instruction_first: bool,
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

/// Provider-agnostic prompt state for optional background KV-cache speculative prefill.
#[derive(Debug, Clone)]
pub enum SpeculativePrefill {
    Polish {
        system_prompt: String,
        reasoning: bool,
        context_before: Option<String>,
        context_after: Option<String>,
        instruction: String,
        committed_speech: Option<String>,
    },
    Edit {
        system_prompt: String,
        reasoning: bool,
        context_before: Option<String>,
        context_after: Option<String>,
        selected_text: String,
        history: Vec<EditTurn>,
        committed_instruction: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatMessage {
    pub role: &'static str,
    pub content: String,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn id(&self) -> &str;
    fn display_name(&self) -> &str;
    fn model_name(&self) -> &str;

    async fn health_check(&self) -> ProviderHealth;

    async fn preload(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Optional speculative background KV-cache prefill while the user is speaking.
    async fn prefill_speculative(&self, _spec: SpeculativePrefill) {}

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult>;
}

pub fn build_llm_provider(cfg: &LlmConfig) -> Arc<dyn LlmProvider> {
    if cfg.provider == "openai_compatible" {
        return Arc::new(openai_compat::OpenAiCompatLlmProvider::new(cfg));
    }
    if cfg.provider != "embedded_llama_cpp" {
        tracing::warn!(
            provider = %cfg.provider,
            "Unknown LLM provider, falling back to embedded Gemma 4 Metal 4"
        );
    }
    #[cfg(target_os = "macos")]
    {
        Arc::new(gemma4::Gemma4MetalLlmProvider::new(cfg))
    }
    #[cfg(not(target_os = "macos"))]
    {
        tracing::warn!("Embedded Metal 4 LLM requires macOS, falling back to openai_compatible");
        Arc::new(openai_compat::OpenAiCompatLlmProvider::new(cfg))
    }
}

/// Append `<surrounding_context>...</surrounding_context>\n\n` if either side is non-empty.
pub fn append_surrounding_context(
    prompt: &mut String,
    context_before: Option<&str>,
    context_after: Option<&str>,
) -> bool {
    let before = context_before.filter(|s| !s.trim().is_empty());
    let after = context_after.filter(|s| !s.trim().is_empty());
    if before.is_none() && after.is_none() {
        return false;
    }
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
    true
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
    let mut prompt = String::with_capacity(selected_text.len() + instruction.len() + 512);
    let has_ctx = append_surrounding_context(&mut prompt, context_before, context_after);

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

/// Build OpenAI-format chat messages for a single-turn or multi-turn edit request.
pub fn build_edit_messages(req: &EditRequest) -> Vec<ChatMessage> {
    let mut messages = Vec::with_capacity(req.history.len() * 2 + 2);
    messages.push(ChatMessage {
        role: "system",
        content: req.system_prompt.clone(),
    });
    if req.history.is_empty() {
        messages.push(ChatMessage {
            role: "user",
            content: build_edit_user_prompt_ordered(
                &req.selected_text,
                &req.instruction,
                req.context_before.as_deref(),
                req.context_after.as_deref(),
                req.instruction_first,
            ),
        });
    } else {
        for (idx, turn) in req.history.iter().enumerate() {
            let user_msg = if idx == 0 {
                build_edit_user_prompt(
                    &req.selected_text,
                    &turn.instruction,
                    req.context_before.as_deref(),
                    req.context_after.as_deref(),
                )
            } else {
                build_followup_user_prompt(&turn.instruction)
            };
            messages.push(ChatMessage {
                role: "user",
                content: user_msg,
            });
            messages.push(ChatMessage {
                role: "assistant",
                content: turn.result.clone(),
            });
        }
        messages.push(ChatMessage {
            role: "user",
            content: build_followup_user_prompt(&req.instruction),
        });
    }
    messages
}

/// Strip outer markdown code fences if the LLM wrapped plain text when the original selection had none.
pub fn clean_llm_replacement(raw: &str, original_selection: &str) -> String {
    let trimmed = raw.trim();
    if original_selection.contains("```") {
        return trimmed.to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("```")
        && let Some(after_lang) = rest.find('\n').map(|idx| &rest[idx + 1..])
        && let Some(inner) = after_lang.strip_suffix("```")
    {
        return inner.trim_matches('\n').to_string();
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request() -> EditRequest {
        EditRequest {
            selected_text: "元のテキスト".to_string(),
            instruction: "丁寧にして".to_string(),
            system_prompt: "SYS".to_string(),
            temperature: 0.0,
            reasoning: false,
            reasoning_budget_tokens: 0,
            context_before: None,
            context_after: None,
            history: Vec::new(),
            instruction_first: false,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn append_surrounding_context_handles_empty_and_partial_sides() {
        let mut buf = String::new();
        assert!(!append_surrounding_context(&mut buf, Some("   "), None));
        assert!(buf.is_empty());

        assert!(append_surrounding_context(&mut buf, Some("前文"), None));
        assert!(buf.contains("<before>\n前文\n</before>"));
        assert!(!buf.contains("<after>"));

        let mut both = String::new();
        assert!(append_surrounding_context(&mut both, Some("前"), Some("後")));
        assert!(both.contains("<before>\n前\n</before>"));
        assert!(both.contains("<after>\n後\n</after>"));
    }

    #[test]
    fn build_edit_user_prompt_ordered_switches_tag_order() {
        let normal = build_edit_user_prompt_ordered("SEL", "INST", None, None, false);
        assert!(normal.find("<selected_text>").unwrap() < normal.find("<instruction>").unwrap());

        let inst_first = build_edit_user_prompt_ordered("SEL", "INST", Some("CTX"), None, true);
        assert!(inst_first.find("<surrounding_context").unwrap() < inst_first.find("<instruction>").unwrap());
        assert!(inst_first.find("<instruction>").unwrap() < inst_first.find("<selected_text>").unwrap());
    }

    #[test]
    fn build_edit_messages_handles_single_and_multi_turn_history() {
        let req1 = sample_request();
        let msgs1 = build_edit_messages(&req1);
        assert_eq!(msgs1.len(), 2);
        assert_eq!(msgs1[0].role, "system");
        assert_eq!(msgs1[1].role, "user");
        assert!(msgs1[1].content.contains("<selected_text>\n元のテキスト"));

        let mut req2 = sample_request();
        req2.history = vec![
            EditTurn {
                instruction: "1回目".to_string(),
                result: "結果1".to_string(),
            },
            EditTurn {
                instruction: "2回目".to_string(),
                result: "結果2".to_string(),
            },
        ];
        req2.instruction = "3回目".to_string();
        let msgs2 = build_edit_messages(&req2);
        assert_eq!(msgs2.len(), 6);
        assert_eq!(msgs2[0].role, "system");
        assert_eq!(msgs2[1].role, "user");
        assert!(msgs2[1].content.contains("1回目"));
        assert_eq!(msgs2[2].role, "assistant");
        assert_eq!(msgs2[2].content, "結果1");
        assert_eq!(msgs2[3].role, "user");
        assert!(msgs2[3].content.contains("<follow_up_instruction>\n2回目"));
        assert_eq!(msgs2[4].role, "assistant");
        assert_eq!(msgs2[4].content, "結果2");
        assert_eq!(msgs2[5].role, "user");
        assert!(msgs2[5].content.contains("<follow_up_instruction>\n3回目"));
    }

    #[test]
    fn clean_llm_replacement_strips_fences_only_when_original_had_none() {
        assert_eq!(clean_llm_replacement("```markdown\nこんにちは\n```", "元の文"), "こんにちは");
        assert_eq!(clean_llm_replacement("```\nline1\nline2\n```", "plain"), "line1\nline2");
        assert_eq!(
            clean_llm_replacement("```rust\nfn main() {}\n```", "```rust\nfn old() {}\n```"),
            "```rust\nfn main() {}\n```"
        );
        assert_eq!(clean_llm_replacement("  plain text  ", "orig"), "plain text");
    }
}
