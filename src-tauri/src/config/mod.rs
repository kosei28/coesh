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

/// Top-level persisted application configuration (`~/Library/Application Support/com.koe.app/config.json`).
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
            endpoint: "http://127.0.0.1:18421".to_string(),
            api_key: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// Provider id: `"embedded_llama_cpp"` (built-in Metal 4 Gemma 4 E4B GGUF; id preserved for config compatibility)
    /// or `"openai_compatible"`.
    pub provider: String,
    pub model: String,
    pub local_model_path: Option<String>,
    pub gguf_url: Option<String>,
    pub endpoint: String,
    pub api_key: Option<String>,
    pub temperature: f32,
    #[serde(default = "default_true")]
    pub edit_reasoning: bool,
    #[serde(default)]
    pub polish_reasoning: bool,
    /// Upper bound on internal thinking tokens when reasoning is enabled (`0` = unlimited).
    #[serde(default = "default_reasoning_budget_tokens")]
    pub reasoning_budget_tokens: u32,
    #[serde(default = "default_true")]
    pub polish_dictation: bool,
    #[serde(default = "default_true")]
    pub use_surrounding_context: bool,
    pub edit_system_prompt: String,
    #[serde(default = "default_polish_system_prompt")]
    pub polish_system_prompt: String,
}

fn default_true() -> bool {
    true
}

fn default_reasoning_budget_tokens() -> u32 {
    256
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "embedded_llama_cpp".to_string(),
            model: "gemma-4-E4B-it".to_string(),
            local_model_path: None,
            gguf_url: None,
            endpoint: "http://127.0.0.1:8080".to_string(),
            api_key: None,
            temperature: 0.2,
            edit_reasoning: true,
            polish_reasoning: false,
            reasoning_budget_tokens: default_reasoning_budget_tokens(),
            polish_dictation: true,
            use_surrounding_context: true,
            edit_system_prompt: default_edit_system_prompt(),
            polish_system_prompt: default_polish_system_prompt(),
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
    /// Fallback to `Cmd+C` clipboard snapshot (with immediate restore) when macOS Accessibility does not expose selection.
    pub clipboard_fallback_for_selection: bool,
    pub restore_clipboard: bool,
    /// Delay (ms) after sending `Cmd+V` before restoring the previous clipboard.
    pub paste_delay_ms: u64,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            clipboard_fallback_for_selection: true,
            restore_clipboard: true,
            paste_delay_ms: 110,
        }
    }
}

pub fn config_path() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("com.koe.app").join("config.json")
}

pub fn models_base_dir() -> PathBuf {
    let base = dirs::data_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("com.koe.app").join("models")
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
        assert!(cfg.llm.edit_reasoning);
        assert!(!cfg.llm.polish_reasoning);
        assert_eq!(cfg.llm.reasoning_budget_tokens, 256);
        assert!(cfg.llm.polish_dictation);
        assert!(cfg.llm.use_surrounding_context);
    }

    #[test]
    fn deserializes_empty_and_legacy_config_with_removed_fields() {
        let from_empty: AppConfig = serde_json::from_str("{}").expect("empty json");
        assert_eq!(from_empty.asr.provider, "embedded_cohere_nano");
        assert_eq!(from_empty.llm.provider, "embedded_llama_cpp");
        assert_eq!(from_empty.vad.max_chunk_ms, 35_000);

        // Legacy configs containing removed fields (like split_search_window_ms) must parse cleanly.
        let legacy = r#"{
            "vad": {
                "speech_rms_threshold": 0.01,
                "split_search_window_ms": 5000,
                "max_chunk_ms": 20000
            },
            "llm": {
                "temperature": 0.5
            }
        }"#;
        let parsed: AppConfig = serde_json::from_str(legacy).expect("legacy json");
        assert!((parsed.vad.speech_rms_threshold - 0.01).abs() < 1e-6);
        assert_eq!(parsed.vad.max_chunk_ms, 20_000);
        assert!((parsed.llm.temperature - 0.5).abs() < 1e-6);
        assert!(parsed.llm.edit_reasoning);
        assert!(!parsed.llm.polish_reasoning);
    }
}
