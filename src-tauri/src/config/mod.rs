pub mod prompts;
pub mod shortcuts;

pub use prompts::{default_edit_system_prompt, default_polish_system_prompt};
pub use shortcuts::{
    default_cancel_shortcut, default_confirm_shortcut, keycode_display_name, ActiveShortcuts,
    ModifierKey, ShortcutConfig,
};

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use tracing::{info, warn};

/// Kind of an OpenAI-compatible external API model entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalModelKind {
    Asr,
    Llm,
}

/// User-managed OpenAI-compatible external API model profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalModelConfig {
    pub id: String,
    pub kind: ExternalModelKind,
    pub name: String,
    pub endpoint: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
}

/// Top-level persisted application configuration (`~/Library/Application Support/coesh/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default = "default_true")]
    pub open_settings_on_startup: bool,
    pub shortcut: ShortcutConfig,
    #[serde(default = "default_confirm_shortcut")]
    pub confirm_shortcut: ShortcutConfig,
    #[serde(default = "default_cancel_shortcut")]
    pub cancel_shortcut: ShortcutConfig,
    pub asr: AsrConfig,
    pub llm: LlmConfig,
    #[serde(default)]
    pub external_models: Vec<ExternalModelConfig>,
    pub vad: VadConfig,
    pub input: InputConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            open_settings_on_startup: true,
            shortcut: ShortcutConfig::default(),
            confirm_shortcut: default_confirm_shortcut(),
            cancel_shortcut: default_cancel_shortcut(),
            asr: AsrConfig::default(),
            llm: LlmConfig::default(),
            external_models: Vec::new(),
            vad: VadConfig::default(),
            input: InputConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    /// Provider id: `"embedded_cohere_nano"` (built-in Metal 4 Cohere Transcribe 2) or `"openai_compatible"`.
    pub provider: String,
    pub model: String,
    /// Optional ISO-639-1 language code (e.g. `"ja"`, `"en"`). `None` auto-detects per utterance.
    pub language: Option<String>,
    /// Cohere Transcribe 2 output mode: `"clean"` or `"verbatim"`.
    pub output_mode: String,
    pub local_model_dir: Option<String>,
    pub hf_repo: Option<String>,
    pub endpoint: String,
    pub api_key: Option<String>,
    /// References an `AppConfig::external_models` entry when `provider == "openai_compatible"`.
    #[serde(default)]
    pub external_model_id: Option<String>,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            provider: "embedded_cohere_nano".to_string(),
            model: "CohereLabs/cohere-transcribe-2.0-nano".to_string(),
            language: None,
            output_mode: "clean".to_string(),
            local_model_dir: None,
            hf_repo: None,
            endpoint: String::new(),
            api_key: None,
            external_model_id: None,
        }
    }
}

/// Per-task LLM model selection overriding the legacy top-level `LlmConfig` fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmModelBinding {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub external_model_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// Legacy/fallback provider id: `"embedded_llama_cpp"` or `"openai_compatible"`.
    pub provider: String,
    pub model: String,
    pub local_model_path: Option<String>,
    pub gguf_url: Option<String>,
    pub endpoint: String,
    pub api_key: Option<String>,
    /// Legacy/fallback external model id when `provider == "openai_compatible"`.
    #[serde(default)]
    pub external_model_id: Option<String>,
    /// Model override for dictation polish (`None` inherits the top-level fields).
    #[serde(default)]
    pub polish_model: Option<LlmModelBinding>,
    #[serde(default = "default_true")]
    pub polish_dictation: bool,
    #[serde(default = "default_true")]
    pub polish_use_surrounding_context: bool,
    #[serde(default)]
    pub polish_reasoning: bool,
    /// Upper bound on internal thinking tokens for dictation polish (`0` = unlimited).
    #[serde(default = "default_reasoning_budget_tokens")]
    pub polish_reasoning_budget_tokens: u32,
    #[serde(default)]
    pub polish_temperature: f32,
    #[serde(default = "default_polish_system_prompt")]
    pub polish_system_prompt: String,
    /// Model override for voice text editing (`None` inherits the top-level fields).
    #[serde(default)]
    pub edit_model: Option<LlmModelBinding>,
    #[serde(default = "default_true")]
    pub edit_enabled: bool,
    #[serde(default = "default_true")]
    pub edit_use_surrounding_context: bool,
    #[serde(default = "default_true")]
    pub edit_reasoning: bool,
    /// Upper bound on internal thinking tokens for text editing (`0` = unlimited).
    #[serde(default = "default_reasoning_budget_tokens")]
    pub edit_reasoning_budget_tokens: u32,
    #[serde(default = "default_edit_temperature")]
    pub edit_temperature: f32,
    pub edit_system_prompt: String,
}

impl LlmConfig {
    pub fn any_ai_enabled(&self) -> bool {
        self.polish_dictation || self.edit_enabled
    }

    /// Resolve effective provider/model/endpoint/key for dictation polish.
    pub fn resolved_polish_config(&self) -> LlmConfig {
        self.with_binding(self.polish_model.as_ref())
    }

    /// Resolve effective provider/model/endpoint/key for voice text editing.
    pub fn resolved_edit_config(&self) -> LlmConfig {
        self.with_binding(self.edit_model.as_ref())
    }

    fn with_binding(&self, binding: Option<&LlmModelBinding>) -> LlmConfig {
        let mut out = self.clone();
        if let Some(b) = binding {
            out.provider = b.provider.clone();
            out.model = b.model.clone();
            out.endpoint = b.endpoint.clone();
            out.api_key = b.api_key.clone();
            out.external_model_id = b.external_model_id.clone();
        }
        out
    }
}

fn default_true() -> bool {
    true
}

fn default_reasoning_budget_tokens() -> u32 {
    256
}

fn default_edit_temperature() -> f32 {
    0.2
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "embedded_llama_cpp".to_string(),
            model: "gemma-4-E4B-it".to_string(),
            local_model_path: None,
            gguf_url: None,
            endpoint: String::new(),
            api_key: None,
            external_model_id: None,
            polish_model: None,
            polish_dictation: true,
            polish_use_surrounding_context: true,
            polish_reasoning: false,
            polish_reasoning_budget_tokens: default_reasoning_budget_tokens(),
            polish_temperature: 0.0,
            polish_system_prompt: default_polish_system_prompt(),
            edit_model: None,
            edit_enabled: true,
            edit_use_surrounding_context: true,
            edit_reasoning: true,
            edit_reasoning_budget_tokens: default_reasoning_budget_tokens(),
            edit_temperature: default_edit_temperature(),
            edit_system_prompt: default_edit_system_prompt(),
        }
    }
}

/// Parameters controlling streaming ASR live preview cadence and rolling-window safety ceiling.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    /// RMS energy threshold for detecting new speech activity (`0.0..=1.0`).
    pub speech_rms_threshold: f32,
    /// Minimum buffered audio duration (ms) before triggering live provisional ASR.
    pub min_speech_ms: u64,
    /// Safety ceiling (ms) for the active rolling ASR window before forcing a commit.
    pub max_chunk_ms: u64,
    /// Minimum interval (ms) between live provisional ASR updates while speaking.
    pub provisional_interval_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_rms_threshold: 0.003,
            min_speech_ms: 200,
            max_chunk_ms: 35_000,
            provisional_interval_ms: 400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InputConfig {
    /// Fall back to temporary clipboard usage (`Cmd+C` / `Cmd+V`) when macOS Accessibility cannot directly read or write.
    #[serde(default = "default_true", alias = "clipboard_fallback_for_selection")]
    pub use_clipboard_fallback: bool,
    #[serde(default = "default_true")]
    pub restore_clipboard: bool,
    /// Delay (ms) after sending `Cmd+V` before restoring the previous clipboard.
    pub paste_delay_ms: u64,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            use_clipboard_fallback: true,
            restore_clipboard: true,
            paste_delay_ms: 110,
        }
    }
}

pub fn config_path() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("coesh").join("config.json")
}

pub fn models_base_dir() -> PathBuf {
    let base = dirs::data_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("coesh").join("models")
}

pub fn load_or_create_config() -> AppConfig {
    let path = config_path();
    if path.exists() {
        match fs::read_to_string(&path) {
            Ok(raw) => match serde_json::from_str::<AppConfig>(&raw) {
                Ok(cfg) => {
                    info!("Loaded config from {}", path.display());
                    return cfg;
                }
                Err(err) => {
                    warn!(
                        "Failed to parse config at {}: {err}. Using defaults.",
                        path.display()
                    );
                }
            },
            Err(err) => {
                warn!(
                    "Failed to read config at {}: {err}. Using defaults.",
                    path.display()
                );
            }
        }
    }

    let cfg = AppConfig::default();
    if let Err(err) = save_config(&cfg) {
        warn!("Could not write default config to {}: {err}", path.display());
    }
    cfg
}

pub fn save_config(cfg: &AppConfig) -> anyhow::Result<PathBuf> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(cfg)?;
    fs::write(&path, json)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_defaults_are_separate_for_edit_and_polish() {
        let cfg = AppConfig::default();
        assert!(cfg.llm.edit_enabled);
        assert!(cfg.llm.polish_dictation);
        assert!(cfg.llm.any_ai_enabled());
        assert!(cfg.llm.edit_reasoning);
        assert!(!cfg.llm.polish_reasoning);
        assert_eq!(cfg.llm.polish_reasoning_budget_tokens, 256);
        assert_eq!(cfg.llm.edit_reasoning_budget_tokens, 256);
        assert!((cfg.llm.polish_temperature - 0.0).abs() < 1e-6);
        assert!((cfg.llm.edit_temperature - 0.2).abs() < 1e-6);
        assert!(cfg.llm.polish_use_surrounding_context);
        assert!(cfg.llm.edit_use_surrounding_context);
        assert!(cfg.llm.polish_model.is_none());
        assert!(cfg.llm.edit_model.is_none());
        assert!(cfg.asr.endpoint.is_empty());
        assert!(cfg.llm.endpoint.is_empty());
    }

    #[test]
    fn deserializes_empty_and_legacy_config_with_removed_fields() {
        let from_empty: AppConfig = serde_json::from_str("{}").expect("empty json");
        assert_eq!(from_empty.asr.provider, "embedded_cohere_nano");
        assert_eq!(from_empty.llm.provider, "embedded_llama_cpp");
        assert_eq!(from_empty.vad.max_chunk_ms, 35_000);

        // Legacy configs containing removed fields (like split_search_window_ms / temperature) must parse cleanly.
        let legacy = r#"{
            "vad": {
                "speech_rms_threshold": 0.01,
                "split_search_window_ms": 5000,
                "max_chunk_ms": 20000
            },
            "llm": {
                "temperature": 0.5,
                "reasoning_budget_tokens": 128,
                "edit_temperature": 0.4,
                "polish_temperature": 0.1
            },
            "input": {
                "clipboard_fallback_for_selection": false
            }
        }"#;
        let parsed: AppConfig = serde_json::from_str(legacy).expect("legacy json");
        assert!((parsed.vad.speech_rms_threshold - 0.01).abs() < 1e-6);
        assert_eq!(parsed.vad.max_chunk_ms, 20_000);
        assert!((parsed.llm.edit_temperature - 0.4).abs() < 1e-6);
        assert!((parsed.llm.polish_temperature - 0.1).abs() < 1e-6);
        assert!(parsed.llm.edit_enabled);
        assert!(parsed.llm.edit_reasoning);
        assert!(!parsed.llm.polish_reasoning);
        assert!(!parsed.input.use_clipboard_fallback);
        assert!(parsed.external_models.is_empty());
        assert!(parsed.asr.external_model_id.is_none());
        assert!(parsed.llm.external_model_id.is_none());
    }

    #[test]
    fn external_models_and_selection_roundtrip() {
        let mut cfg = AppConfig::default();
        cfg.external_models.push(ExternalModelConfig {
            id: "ext-llm-1".to_string(),
            kind: ExternalModelKind::Llm,
            name: "GPT-4o mini".to_string(),
            endpoint: "https://api.openai.com/v1".to_string(),
            model: "gpt-4o-mini".to_string(),
            api_key: Some("sk-test".to_string()),
        });
        cfg.external_models.push(ExternalModelConfig {
            id: "ext-asr-1".to_string(),
            kind: ExternalModelKind::Asr,
            name: "Whisper".to_string(),
            endpoint: "https://api.openai.com/v1".to_string(),
            model: "whisper-1".to_string(),
            api_key: None,
        });
        cfg.llm.polish_model = Some(LlmModelBinding {
            provider: "openai_compatible".to_string(),
            model: "gpt-4o-mini".to_string(),
            endpoint: "https://api.openai.com/v1".to_string(),
            api_key: Some("sk-test".to_string()),
            external_model_id: Some("ext-llm-1".to_string()),
        });
        cfg.asr.external_model_id = Some("ext-asr-1".to_string());

        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed: AppConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.external_models.len(), 2);
        assert_eq!(parsed.external_models[0].kind, ExternalModelKind::Llm);
        assert_eq!(parsed.external_models[1].kind, ExternalModelKind::Asr);
        assert_eq!(
            parsed.llm.resolved_polish_config().provider,
            "openai_compatible"
        );
        assert_eq!(parsed.llm.resolved_polish_config().model, "gpt-4o-mini");
        assert_eq!(
            parsed.llm.resolved_edit_config().provider,
            "embedded_llama_cpp"
        );
        assert_eq!(parsed.asr.external_model_id.as_deref(), Some("ext-asr-1"));
    }
}
