use crate::asr::ProviderHealth;
use crate::config::{InputConfig, ShortcutConfig};
use crate::llm::EditTurn;
use crate::macos::permissions::PermissionStatus;
use crate::macos::selection::SurroundingContext;
use serde::Serialize;

pub const HUD_EVENT_NAME: &str = "coesh:hud-state";
pub const SETTINGS_TAB_EVENT_NAME: &str = "coesh:settings-tab";
pub const SHORTCUT_CAPTURED_EVENT_NAME: &str = "coesh:shortcut-captured";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CapturedShortcutPayload {
    pub target: String,
    pub shortcut: ShortcutConfig,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HudPhase {
    Idle,
    Listening,
    Polishing,
    Editing,
    Reviewing,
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
    pub is_thinking: bool,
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

#[derive(Debug, Clone)]
pub(crate) struct PendingEditSession {
    pub original_text: String,
    pub current_draft: String,
    pub turns: Vec<EditTurn>,
    pub in_flight_instruction: Option<String>,
    pub surrounding_context: Option<SurroundingContext>,
    pub input_cfg: InputConfig,
}

impl PendingEditSession {
    /// Preserve a partially streamed output as a turn when the user interrupts mid-edit.
    pub fn commit_interrupted_output(&mut self, partial_output: &str) {
        if let Some(inst) = self.in_flight_instruction.take() {
            let trimmed = partial_output.trim();
            if !trimmed.is_empty() {
                self.turns.push(EditTurn {
                    instruction: inst,
                    result: format!("{trimmed}（途中で中断）"),
                });
            }
        }
    }

    /// Preview string shown in the HUD while recording a follow-up edit instruction.
    pub fn preview_text(&self) -> String {
        if self.current_draft.is_empty() {
            self.original_text.clone()
        } else {
            self.current_draft.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_edit_session_preview_and_interrupted_commit() {
        let mut session = PendingEditSession {
            original_text: "元の文章".to_string(),
            current_draft: String::new(),
            turns: Vec::new(),
            in_flight_instruction: Some("丁寧にして".to_string()),
            surrounding_context: None,
            input_cfg: InputConfig::default(),
        };
        assert_eq!(session.preview_text(), "元の文章");

        session.commit_interrupted_output("  途中までの出力  ");
        assert!(session.in_flight_instruction.is_none());
        assert_eq!(session.turns.len(), 1);
        assert_eq!(session.turns[0].instruction, "丁寧にして");
        assert_eq!(session.turns[0].result, "途中までの出力（途中で中断）");

        // Empty partial output should not push an empty turn.
        session.in_flight_instruction = Some("もっと短く".to_string());
        session.commit_interrupted_output("   ");
        assert_eq!(session.turns.len(), 1);

        session.current_draft = "確定前の下書き".to_string();
        assert_eq!(session.preview_text(), "確定前の下書き");
    }
}
