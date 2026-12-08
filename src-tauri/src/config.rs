use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use tracing::{info, warn};

/// Top-level persisted application configuration.
/// Stored at `~/Library/Application Support/com.koe.app/config.json`.
/// Designed so a future Settings UI can bind directly to this schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub shortcut: ShortcutConfig,
    pub asr: AsrConfig,
    pub llm: LlmConfig,
    pub vad: VadConfig,
    pub input: InputConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            shortcut: ShortcutConfig::default(),
            asr: AsrConfig::default(),
            llm: LlmConfig::default(),
            vad: VadConfig::default(),
            input: InputConfig::default(),
        }
    }
}

/// Configurable push-to-talk shortcut.
/// Default is Right Option (`ModifierOnly { modifier: RightOption }`),
/// and can be switched in `config.json` (or future Settings UI) to any
/// single modifier key or key combination.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShortcutConfig {
    ModifierOnly { modifier: ModifierKey },
    KeyCombo {
        /// macOS virtual keycode (Carbon / HIToolbox kVK_ANSI_*)
        keycode: u16,
        modifiers: Vec<ModifierKey>,
    },
}

impl Default for ShortcutConfig {
    fn default() -> Self {
        Self::ModifierOnly {
            modifier: ModifierKey::RightOption,
        }
    }
}

impl ShortcutConfig {
    pub fn display_label(&self) -> String {
        match self {
            Self::ModifierOnly { modifier } => modifier.display_label().to_string(),
            Self::KeyCombo { keycode, modifiers } => {
                let mut parts: Vec<String> = modifiers
                    .iter()
                    .map(|m| m.short_symbol().to_string())
                    .collect();
                parts.push(format!("Key({keycode})"));
                parts.join(" + ")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ModifierKey {
    LeftOption,
    RightOption,
    LeftCommand,
    RightCommand,
    LeftControl,
    RightControl,
    LeftShift,
    RightShift,
    Fn,
}

impl ModifierKey {
    /// macOS virtual keycode for this modifier key.
    pub const fn keycode(self) -> u16 {
        match self {
            Self::LeftCommand => 55,
            Self::RightCommand => 54,
            Self::LeftShift => 56,
            Self::RightShift => 60,
            Self::LeftOption => 58,
            Self::RightOption => 61,
            Self::LeftControl => 59,
            Self::RightControl => 62,
            Self::Fn => 63,
        }
    }

    /// Device-dependent CGEventFlags mask identifying the specific side of the modifier key.
    /// Source: IOKit / `IOLLEvent.h` (`NX_DEVICE*KEYMASK`).
    pub const fn device_flag_mask(self) -> u64 {
        match self {
            Self::LeftControl => 0x0000_0001,
            Self::LeftShift => 0x0000_0002,
            Self::RightShift => 0x0000_0004,
            Self::LeftCommand => 0x0000_0008,
            Self::RightCommand => 0x0000_0010,
            Self::LeftOption => 0x0000_0020,
            Self::RightOption => 0x0000_0040,
            Self::RightControl => 0x0000_2000,
            Self::Fn => 0x0080_0000, // kCGEventFlagMaskSecondaryFn
        }
    }

    /// Broad CGEventFlags mask for fallback checks.
    pub const fn generic_flag_mask(self) -> u64 {
        match self {
            Self::LeftOption | Self::RightOption => 0x0008_0000,   // Alternate
            Self::LeftCommand | Self::RightCommand => 0x0010_0000, // Command
            Self::LeftControl | Self::RightControl => 0x0004_0000, // Control
            Self::LeftShift | Self::RightShift => 0x0002_0000,     // Shift
            Self::Fn => 0x0080_0000,                               // SecondaryFn
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::LeftOption => "Left ⌥ Option",
            Self::RightOption => "Right ⌥ Option",
            Self::LeftCommand => "Left ⌘ Command",
            Self::RightCommand => "Right ⌘ Command",
            Self::LeftControl => "Left ⌃ Control",
            Self::RightControl => "Right ⌃ Control",
            Self::LeftShift => "Left ⇧ Shift",
            Self::RightShift => "Right ⇧ Shift",
            Self::Fn => "Fn / Globe",
        }
    }

    pub const fn short_symbol(self) -> &'static str {
        match self {
            Self::LeftOption => "L⌥",
            Self::RightOption => "R⌥",
            Self::LeftCommand => "L⌘",
            Self::RightCommand => "R⌘",
            Self::LeftControl => "L⌃",
            Self::RightControl => "R⌃",
            Self::LeftShift => "L⇧",
            Self::RightShift => "R⇧",
            Self::Fn => "Fn",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    /// Swappable provider identifier:
    /// - "embedded_cohere_nano" (default: built-in ONNX Runtime running Cohere Transcribe 2 Nano)
    /// - "openai_compatible" (whisper.cpp server, OpenAI, Groq, etc.)
    pub provider: String,
    /// Model identifier passed to the provider.
    pub model: String,
    /// Optional ISO-639-1 language code (e.g. "ja", "en"). `None` uses auto-detection.
    pub language: Option<String>,
    /// Cohere Transcribe 2 output mode: "clean" (default for dictation) or "verbatim".
    pub output_mode: String,
    /// Optional override directory for local ONNX model files.
    pub local_model_dir: Option<String>,
    /// Optional Hugging Face repo override for downloading the ONNX bundle.
    pub hf_repo: Option<String>,
    /// HTTP base URL (used only when provider = "openai_compatible").
    pub endpoint: String,
    /// Optional API key (used by remote OpenAI-compatible services).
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
    /// Swappable provider identifier:
    /// - "embedded_llama_cpp" (default: built-in llama.cpp Metal running Gemma 4 E4B GGUF)
    /// - "ollama" (local Ollama server)
    /// - "openai_compatible" (llama-server, mlx_lm.server, LM Studio, OpenAI, Gemini, etc.)
    /// - "anthropic" (Anthropic Messages API)
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Optional override path to a local `.gguf` file for `embedded_llama_cpp`.
    pub local_model_path: Option<String>,
    /// Optional override download URL for the `.gguf` model.
    pub gguf_url: Option<String>,
    /// HTTP base URL (used by ollama / openai_compatible / anthropic).
    pub endpoint: String,
    /// Optional API key for cloud providers.
    pub api_key: Option<String>,
    /// Generation temperature.
    pub temperature: f32,
    /// Enable LLM internal reasoning / thinking tokens for AI text editing (default `true`).
    /// Reasoning traces are automatically stripped from the HUD and final pasted text.
    #[serde(default = "default_true")]
    pub edit_reasoning: bool,
    /// Enable LLM internal reasoning / thinking tokens for post-ASR dictation polishing (default `false`).
    /// Reasoning traces are automatically stripped from the HUD and final pasted text.
    #[serde(default)]
    pub polish_reasoning: bool,
    /// Maximum thinking tokens allowed when reasoning is enabled (`0` = unlimited).
    /// Keeps Gemma 4 concise and prevents overthinking / long waits during inline edits.
    #[serde(default = "default_reasoning_budget_tokens")]
    pub reasoning_budget_tokens: u32,
    /// Optional post-processing on dictation commit: use the LLM to adjust
    /// punctuation and obvious ASR mis-conversions while preserving spoken style & original wording.
    #[serde(default = "default_true")]
    pub polish_dictation: bool,
    /// System prompt used when editing selected text with voice instructions.
    pub edit_system_prompt: String,
    /// System prompt used when `polish_dictation` is enabled.
    #[serde(default = "default_polish_system_prompt")]
    pub polish_system_prompt: String,
}

fn default_true() -> bool {
    true
}

fn default_reasoning_budget_tokens() -> u32 {
    192
}

fn default_polish_system_prompt() -> String {
    concat!(
        "You lightly clean up a raw automatic speech recognition (ASR) transcript while staying strictly faithful to what the speaker actually said.\n",
        "1. In-place error restoration: When a word or phrase clearly mismatches the context due to speech-recognition or conversion errors, replace it in place using context and phonetic similarity (homophones, orthography/kanji/term errors, voicing or consonant/vowel confusion, dropped/extra/substituted sounds).\n",
        "2. Punctuation & symbols without altering meaning: Add, remove, or adjust punctuation and symbols (periods, commas, question/exclamation marks, quotes, separators, etc.) to match phrasing and tone. Incomplete clauses or short spoken fragments are completely fine as standalone sentences — feel free to break thoughts with a period (。) mid-utterance instead of joining separate thoughts with a comma (、) into one sentence when merging them would alter the meaning.\n",
        "3. Disfluencies: Remove only clearly accidental false starts or noise-like fillers, while keeping intentional repetitions or conversational fillers that carry nuance, emphasis, or rhythm.\n\n",
        "STRICT FAITHFULNESS:\n",
        "- NEVER add words the speaker did not say — do NOT insert conjunctions, transitional words, or missing clauses to stitch fragments into a single polished sentence.\n",
        "- Keep the speaker's original wording, clause structure, register (colloquial/casual or formal), and sentence endings intact.\n",
        "- Do not formalize, paraphrase, summarize, or change intent.\n",
        "- Preserve the original language and output ONLY the adjusted text — no explanations, no surrounding quotes, and no markdown code fences."
    )
    .to_string()
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "embedded_llama_cpp".to_string(),
            model: "gemma-4-E4B-it".to_string(),
            local_model_path: None,
            gguf_url: None,
            endpoint: "http://127.0.0.1:11434".to_string(),
            api_key: None,
            temperature: 0.2,
            edit_reasoning: true,
            polish_reasoning: false,
            reasoning_budget_tokens: default_reasoning_budget_tokens(),
            polish_dictation: true,
            edit_system_prompt: concat!(
                "You are a precise inline text editor inside a macOS dictation app.\n",
                "The user selected some text and spoke an editing instruction — apply the instruction thoroughly and accurately.\n",
                "- When the instruction asks to fix conversion errors, typos, speech-recognition mistakes, or unnatural wording, actively inspect the entire text using full context and phonetic/orthographic similarity (homophones, wrong kanji/kana/loanwords/technical terms, voicing or sound slips, missing/extra characters) and fix every error you find rather than leaving the text unchanged.\n",
                "- Preserve the original language, formatting, line breaks, and tone except where the instruction asks to change or correct them.\n",
                "- Return ONLY the revised replacement text — no explanations, no markdown code fences, and no conversational preamble or quotes unless they belong in the edited text itself."
            )
            .to_string(),
            polish_system_prompt: default_polish_system_prompt(),
        }
    }
}

/// Parameters controlling live preview and long-audio chunking,
/// aligned with Cohere Transcribe 2's internal 35s energy-valley chunking
/// (`max_audio_clip_s = 35.0`, `overlap_chunk_second = 5.0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    /// RMS energy threshold for detecting new speech activity (0.0 .. 1.0).
    pub speech_rms_threshold: f32,
    /// Minimum voiced duration (ms) before starting live provisional previews.
    pub min_speech_ms: u64,
    /// Maximum length (ms) of the active buffer before checkpointing at the quietest
    /// trailing energy valley (matches Cohere ASR's `max_audio_clip_s = 35.0`).
    pub max_chunk_ms: u64,
    /// Trailing window (ms) searched for the quietest split point when `max_chunk_ms` is hit
    /// (matches Cohere ASR's `overlap_chunk_second = 5.0`).
    pub split_search_window_ms: u64,
    /// Interval (ms) between live provisional ASR updates while speaking.
    pub provisional_interval_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_rms_threshold: 0.003,
            min_speech_ms: 200,
            max_chunk_ms: 35_000,
            split_search_window_ms: 5_000,
            provisional_interval_ms: 400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InputConfig {
    /// If macOS Accessibility does not report selected text (e.g. certain web/Electron views),
    /// safely snapshot clipboard with Cmd+C and immediately restore previous clipboard contents.
    pub clipboard_fallback_for_selection: bool,
    /// Restore the user's previous clipboard contents after pasting the result.
    pub restore_clipboard: bool,
    /// Delay (ms) after sending Cmd+V before restoring the original clipboard.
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
        assert_eq!(cfg.llm.reasoning_budget_tokens, 192);

        // Legacy config.json with single `reasoning` field cleanly uses the new separate defaults.
        let legacy: AppConfig =
            serde_json::from_str(r#"{"llm":{"reasoning":false}}"#).expect("parse legacy config");
        assert!(legacy.llm.edit_reasoning);
        assert!(!legacy.llm.polish_reasoning);

        // Explicit separate overrides work independently.
        let custom: AppConfig = serde_json::from_str(
            r#"{"llm":{"edit_reasoning":false,"polish_reasoning":true}}"#,
        )
        .expect("parse custom config");
        assert!(!custom.llm.edit_reasoning);
        assert!(custom.llm.polish_reasoning);
    }
}
