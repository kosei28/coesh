use crate::config::{AsrConfig, LlmConfig};
use serde::Serialize;

pub const SETUP_EVENT_NAME: &str = "coesh:setup-state";

pub const OFFICIAL_COHERE_NANO_REPO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const OFFICIAL_COHERE_FULL_REPO: &str = "CohereLabs/cohere-transcribe-2.0";
pub const OFFICIAL_COHERE_WEIGHTS_FILE: &str = "model.safetensors";
pub const OFFICIAL_COHERE_NANO_WEIGHTS_BYTES: u64 = 912_147_414;
pub const OFFICIAL_COHERE_NANO_TOTAL_BYTES: u64 = 912_147_414 + 1_816_684 + 1_936;
pub const OFFICIAL_COHERE_FULL_WEIGHTS_BYTES: u64 = 4_294_823_566;
pub const OFFICIAL_COHERE_FULL_TOTAL_BYTES: u64 = 4_294_823_566 + 1_816_684 + 1_938;

pub const OFFICIAL_GEMMA_REPO: &str = "google/gemma-4-E4B-it-qat-q4_0-gguf";
pub const OFFICIAL_GEMMA_GGUF_FILE: &str = "gemma-4-E4B_q4_0-it.gguf";
pub const OFFICIAL_GEMMA_TOTAL_BYTES: u64 = 5_154_941_280;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Asr,
    Llm,
}

#[derive(Debug, Clone, Copy)]
pub struct AsrModelSpec {
    pub id: &'static str,
    pub model_key: &'static str,
    pub repo: &'static str,
    pub dir_name: &'static str,
    pub display_name: &'static str,
    pub short_label: &'static str,
    pub spec_label: &'static str,
    pub description: &'static str,
    pub weights_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct LlmModelSpec {
    pub id: &'static str,
    pub model_key: &'static str,
    pub repo: &'static str,
    pub dir_name: &'static str,
    pub file_name: &'static str,
    pub display_name: &'static str,
    pub short_label: &'static str,
    pub spec_label: &'static str,
    pub description: &'static str,
    pub total_bytes: u64,
}

pub const COHERE_FULL_SPEC: AsrModelSpec = AsrModelSpec {
    id: "cohere-transcribe-2.0",
    model_key: OFFICIAL_COHERE_FULL_REPO,
    repo: OFFICIAL_COHERE_FULL_REPO,
    dir_name: "cohere-transcribe-2.0",
    display_name: "Cohere Transcribe 2",
    short_label: "Cohere 2B",
    spec_label: "2B · 高精度",
    description: "長文や専門用語に強い高精度モデル（INT8 / Q4）",
    weights_bytes: OFFICIAL_COHERE_FULL_WEIGHTS_BYTES,
    total_bytes: OFFICIAL_COHERE_FULL_TOTAL_BYTES,
};

pub const COHERE_NANO_SPEC: AsrModelSpec = AsrModelSpec {
    id: "cohere-transcribe-2.0-nano",
    model_key: OFFICIAL_COHERE_NANO_REPO,
    repo: OFFICIAL_COHERE_NANO_REPO,
    dir_name: "cohere-transcribe-2.0-nano",
    display_name: "Cohere Transcribe 2 Nano",
    short_label: "Cohere Nano",
    spec_label: "450M · 高速",
    description: "省メモリで高速に認識（推奨）",
    weights_bytes: OFFICIAL_COHERE_NANO_WEIGHTS_BYTES,
    total_bytes: OFFICIAL_COHERE_NANO_TOTAL_BYTES,
};

pub const GEMMA_4_E4B_SPEC: LlmModelSpec = LlmModelSpec {
    id: "gemma-4-e4b",
    model_key: "gemma-4-E4B-it",
    repo: OFFICIAL_GEMMA_REPO,
    dir_name: "gemma-4-e4b",
    file_name: OFFICIAL_GEMMA_GGUF_FILE,
    display_name: "Gemma 4 E4B QAT",
    short_label: "Gemma 4 E4B",
    spec_label: "4B · Q4_0",
    description: "文章整形・テキスト編集用のローカルモデル",
    total_bytes: OFFICIAL_GEMMA_TOTAL_BYTES,
};

pub const ASR_MODEL_SPECS: &[AsrModelSpec] = &[COHERE_FULL_SPEC, COHERE_NANO_SPEC];
pub const LLM_MODEL_SPECS: &[LlmModelSpec] = &[GEMMA_4_E4B_SPEC];

pub fn find_asr_spec_by_id(id: &str) -> Option<AsrModelSpec> {
    ASR_MODEL_SPECS.iter().copied().find(|s| s.id == id)
}

pub fn find_llm_spec_by_id(id: &str) -> Option<LlmModelSpec> {
    LLM_MODEL_SPECS.iter().copied().find(|s| s.id == id)
}

pub fn asr_model_spec(cfg: &AsrConfig) -> AsrModelSpec {
    let lower = cfg.model.trim().to_ascii_lowercase();
    if lower == "coherelabs/cohere-transcribe-2.0" || lower == "cohere-transcribe-2.0" {
        COHERE_FULL_SPEC
    } else {
        COHERE_NANO_SPEC
    }
}

pub fn llm_model_spec(_cfg: &LlmConfig) -> LlmModelSpec {
    GEMMA_4_E4B_SPEC
}

pub fn uses_embedded_asr(cfg: &AsrConfig) -> bool {
    matches!(
        cfg.provider.as_str(),
        "embedded_cohere_nano"
            | "cohere_transcribe_2_nano"
            | "embedded_cohere"
            | "cohere_transcribe_2"
    )
}

pub fn uses_embedded_llm(cfg: &LlmConfig) -> bool {
    cfg.provider == "embedded_llama_cpp"
}

/// Returns true when at least one enabled LLM feature (polish or edit) is bound to the embedded local model.
pub fn needs_embedded_llm(cfg: &LlmConfig) -> bool {
    (cfg.polish_dictation && uses_embedded_llm(&cfg.resolved_polish_config()))
        || (cfg.edit_enabled && uses_embedded_llm(&cfg.resolved_edit_config()))
}

pub fn resolved_asr_repo(spec: AsrModelSpec, cfg: &AsrConfig) -> &str {
    if spec.id == asr_model_spec(cfg).id {
        cfg.hf_repo
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(spec.repo)
    } else {
        spec.repo
    }
}

pub fn short_asr_label(cfg: &AsrConfig) -> String {
    if uses_embedded_asr(cfg) {
        asr_model_spec(cfg).short_label.to_string()
    } else {
        cfg.model.clone()
    }
}

pub fn short_llm_label(cfg: &LlmConfig) -> String {
    if uses_embedded_llm(cfg) {
        llm_model_spec(cfg).short_label.to_string()
    } else {
        cfg.model.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_model_spec_resolves_nano_and_2b_aliases() {
        let mut cfg = AsrConfig::default();
        assert_eq!(asr_model_spec(&cfg).id, "cohere-transcribe-2.0-nano");

        for model in [
            "CohereLabs/cohere-transcribe-2.0",
            "cohere-transcribe-2.0",
            "  COHERELABS/COHERE-TRANSCRIBE-2.0  ",
        ] {
            cfg.model = model.to_string();
            assert_eq!(
                asr_model_spec(&cfg).id,
                "cohere-transcribe-2.0",
                "model={model}"
            );
        }

        cfg.model = "unknown-model".to_string();
        assert_eq!(asr_model_spec(&cfg).id, "cohere-transcribe-2.0-nano");
    }

    #[test]
    fn embedded_provider_detection_and_short_labels() {
        let mut asr = AsrConfig::default();
        assert!(uses_embedded_asr(&asr));
        assert_eq!(short_asr_label(&asr), "Cohere Nano");

        asr.model = "CohereLabs/cohere-transcribe-2.0".to_string();
        assert_eq!(short_asr_label(&asr), "Cohere 2B");

        asr.provider = "openai_compatible".to_string();
        asr.model = "whisper-1".to_string();
        assert!(!uses_embedded_asr(&asr));
        assert_eq!(short_asr_label(&asr), "whisper-1");

        let mut llm = LlmConfig::default();
        assert!(uses_embedded_llm(&llm));
        assert_eq!(short_llm_label(&llm), "Gemma 4 E4B");

        llm.provider = "openai_compatible".to_string();
        llm.model = "gpt-4o-mini".to_string();
        assert!(!uses_embedded_llm(&llm));
        assert_eq!(short_llm_label(&llm), "gpt-4o-mini");
    }
}
