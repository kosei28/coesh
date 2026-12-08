pub mod catalog;
pub mod download;
pub mod state;
pub mod storage;

pub use catalog::{
    asr_model_spec, find_asr_spec_by_id, find_llm_spec_by_id, llm_model_spec, needs_embedded_llm,
    short_asr_label, short_llm_label, uses_embedded_asr, uses_embedded_llm, AsrModelSpec,
    LlmModelSpec, ModelKind, ASR_MODEL_SPECS, COHERE_FULL_SPEC, COHERE_NANO_SPEC,
    GEMMA_4_E4B_SPEC, LLM_MODEL_SPECS, OFFICIAL_COHERE_FULL_REPO, OFFICIAL_COHERE_NANO_REPO,
    OFFICIAL_COHERE_WEIGHTS_FILE, OFFICIAL_GEMMA_GGUF_FILE, OFFICIAL_GEMMA_REPO, SETUP_EVENT_NAME,
};
pub use download::{download_catalog_model, DownloadOutcome};
pub use state::{
    build_setup_state, ModelCatalogItem, ModelDownloadProgress, ModelItemStatus, ModelRuntimeInfo,
    SetupState,
};
pub use storage::{
    asr_model_dir, asr_spec_dir, delete_catalog_model_files, is_asr_model_ready, is_asr_spec_ready,
    is_catalog_model_ready, is_llm_model_ready, is_llm_spec_ready, llm_model_path, llm_spec_path,
};
