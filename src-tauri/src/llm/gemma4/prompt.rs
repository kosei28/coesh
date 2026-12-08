//! Gemma 4 canonical chat template and speculative KV prefill prefix builders.
//!
//! Each speculative prefix builder is guaranteed to produce an exact string prefix
//! of `format_gemma4_chat_prompt` for the corresponding final request so that
//! Longest Common Prefix KV cache reuse works without recomputing shared tokens.

use crate::llm::{
    EditRequest, EditTurn, append_surrounding_context, build_edit_user_prompt,
    build_edit_user_prompt_ordered, build_followup_user_prompt,
};

const REASONING_CONCISE_GUIDANCE: &str = "\nKeep your internal reasoning very brief (2-4 short lines max): quickly identify the exact edits needed without overthinking or second-guessing, then output the final text immediately.";

/// Build the reusable `<|turn>system\n...<turn|>\n` prefix.
pub fn format_gemma4_system_prefix(system_prompt: &str, reasoning: bool) -> String {
    let mut prompt = String::with_capacity(system_prompt.len() + 256);
    prompt.push_str("<|turn>system\n");
    if reasoning {
        prompt.push_str("<|think|>\n");
    }
    prompt.push_str(system_prompt.trim());
    if reasoning {
        prompt.push_str(REASONING_CONCISE_GUIDANCE);
    }
    prompt.push_str("<turn|>\n");
    prompt
}

fn append_edit_history(
    out: &mut String,
    selected_text: &str,
    context_before: Option<&str>,
    context_after: Option<&str>,
    history: &[EditTurn],
) {
    for (idx, turn) in history.iter().enumerate() {
        let user_turn = if idx == 0 {
            build_edit_user_prompt(
                selected_text,
                &turn.instruction,
                context_before,
                context_after,
            )
        } else {
            build_followup_user_prompt(&turn.instruction)
        };
        out.push_str("<|turn>user\n");
        out.push_str(&user_turn);
        out.push_str("<turn|>\n");
        out.push_str("<|turn>model\n");
        out.push_str(turn.result.trim());
        out.push_str("<turn|>\n");
    }
}

/// Build a speculative prompt prefix for Dictation Polish mode (`instruction_first = true`).
///
/// Prefills `<system> + <surrounding_context> + <instruction> + <selected_text>\n{committed_speech}`
/// while the user is speaking.
pub fn format_gemma4_polish_speculative_prefix(
    system_prompt: &str,
    reasoning: bool,
    context_before: Option<&str>,
    context_after: Option<&str>,
    instruction: &str,
    committed_speech: Option<&str>,
) -> String {
    let mut prompt = format_gemma4_system_prefix(system_prompt, reasoning);
    prompt.push_str("<|turn>user\n");
    append_surrounding_context(&mut prompt, context_before, context_after);
    prompt.push_str("<instruction>\n");
    prompt.push_str(instruction);
    prompt.push_str("\n</instruction>\n\n<selected_text>\n");
    if let Some(speech) = committed_speech {
        prompt.push_str(speech);
    }
    prompt
}

/// Build a speculative prompt prefix for Edit mode (first turn or multi-turn follow-up).
pub fn format_gemma4_edit_speculative_prefix(
    system_prompt: &str,
    reasoning: bool,
    context_before: Option<&str>,
    context_after: Option<&str>,
    selected_text: &str,
    history: &[EditTurn],
    committed_instruction: Option<&str>,
) -> String {
    let mut prompt = format_gemma4_system_prefix(system_prompt, reasoning);
    if history.is_empty() {
        prompt.push_str("<|turn>user\n");
        append_surrounding_context(&mut prompt, context_before, context_after);
        prompt.push_str("<selected_text>\n");
        prompt.push_str(selected_text);
        prompt.push_str("\n</selected_text>\n\n<instruction>\n");
        if let Some(inst) = committed_instruction {
            prompt.push_str(inst);
        }
    } else {
        append_edit_history(
            &mut prompt,
            selected_text,
            context_before,
            context_after,
            history,
        );
        prompt.push_str("<|turn>user\n<follow_up_instruction>\n");
        if let Some(inst) = committed_instruction {
            prompt.push_str(inst);
        }
    }
    prompt
}

/// Render the canonical Gemma 4 chat prompt for a complete edit or polish request.
pub fn format_gemma4_chat_prompt(req: &EditRequest) -> String {
    let mut prompt = format_gemma4_system_prefix(&req.system_prompt, req.reasoning);

    if req.history.is_empty() {
        let user_prompt = build_edit_user_prompt_ordered(
            &req.selected_text,
            &req.instruction,
            req.context_before.as_deref(),
            req.context_after.as_deref(),
            req.instruction_first,
        );
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&user_prompt);
        prompt.push_str("<turn|>\n");
    } else {
        append_edit_history(
            &mut prompt,
            &req.selected_text,
            req.context_before.as_deref(),
            req.context_after.as_deref(),
            &req.history,
        );
        let latest_user = build_followup_user_prompt(&req.instruction);
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&latest_user);
        prompt.push_str("<turn|>\n");
    }

    if req.reasoning {
        prompt.push_str("<|turn>model\n<|channel>thought\n");
    } else {
        prompt.push_str("<|turn>model\n");
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn make_req(
        instruction_first: bool,
        reasoning: bool,
        context_before: Option<&str>,
        context_after: Option<&str>,
        history: Vec<EditTurn>,
    ) -> EditRequest {
        EditRequest {
            selected_text: "こんにちは世界。今日は晴れです。".to_string(),
            instruction: "丁寧に書き直して".to_string(),
            system_prompt: "  System prompt  ".to_string(),
            temperature: 0.0,
            reasoning,
            reasoning_budget_tokens: 0,
            context_before: context_before.map(str::to_string),
            context_after: context_after.map(str::to_string),
            history,
            instruction_first,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn polish_speculative_prefix_is_exact_prefix_of_chat_prompt() {
        for reasoning in [false, true] {
            for (before, after) in [(None, None), (Some("前の文"), Some("後の文"))] {
                let req = make_req(true, reasoning, before, after, Vec::new());
                let full = format_gemma4_chat_prompt(&req);

                let prefix_empty = format_gemma4_polish_speculative_prefix(
                    &req.system_prompt,
                    reasoning,
                    before,
                    after,
                    &req.instruction,
                    None,
                );
                assert!(
                    full.starts_with(&prefix_empty),
                    "Empty polish prefix diverged (reasoning={reasoning})"
                );

                let prefix_partial = format_gemma4_polish_speculative_prefix(
                    &req.system_prompt,
                    reasoning,
                    before,
                    after,
                    &req.instruction,
                    Some("こんにちは世界。"),
                );
                assert!(
                    full.starts_with(&prefix_partial),
                    "Committed-speech polish prefix diverged (reasoning={reasoning})"
                );
                assert!(prefix_partial.len() > prefix_empty.len());
            }
        }
    }

    #[test]
    fn edit_speculative_prefix_is_exact_prefix_for_first_and_followup_turns() {
        // First turn
        for reasoning in [false, true] {
            let req = make_req(false, reasoning, Some("前文"), None, Vec::new());
            let full = format_gemma4_chat_prompt(&req);
            let prefix = format_gemma4_edit_speculative_prefix(
                &req.system_prompt,
                reasoning,
                Some("前文"),
                None,
                &req.selected_text,
                &[],
                Some("丁寧に"),
            );
            assert!(full.starts_with(&prefix));
        }

        // Multi-turn follow-up
        let history = vec![EditTurn {
            instruction: "短くして".to_string(),
            result: "短い結果".to_string(),
        }];
        let req = make_req(false, false, Some("前文"), Some("後文"), history.clone());
        let full = format_gemma4_chat_prompt(&req);
        let prefix = format_gemma4_edit_speculative_prefix(
            &req.system_prompt,
            false,
            Some("前文"),
            Some("後文"),
            &req.selected_text,
            &history,
            Some("丁寧に"),
        );
        assert!(full.starts_with(&prefix));
        assert!(full.ends_with("<|turn>model\n"));
    }

    #[test]
    fn reasoning_prompt_opens_thought_channel() {
        let req = make_req(false, true, None, None, Vec::new());
        let full = format_gemma4_chat_prompt(&req);
        assert!(full.contains("<|think|>\n"));
        assert!(full.ends_with("<|turn>model\n<|channel>thought\n"));
    }
}
