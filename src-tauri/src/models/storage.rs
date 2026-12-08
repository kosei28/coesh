use crate::config::{models_base_dir, AsrConfig, LlmConfig};
use crate::models::catalog::{
    asr_model_spec, find_asr_spec_by_id, find_llm_spec_by_id, llm_model_spec, uses_embedded_asr,
    uses_embedded_llm, AsrModelSpec, LlmModelSpec, OFFICIAL_COHERE_WEIGHTS_FILE,
};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use tokio::fs;
use tracing::info;

const MIN_WEIGHTS_BYTES: u64 = 100 * 1024 * 1024;

pub fn asr_model_dir(cfg: &AsrConfig) -> PathBuf {
    asr_spec_dir(asr_model_spec(cfg), cfg)
}

pub fn asr_spec_dir(spec: AsrModelSpec, cfg: &AsrConfig) -> PathBuf {
    asr_spec_dir_in(&models_base_dir(), spec, cfg)
}

pub(crate) fn asr_spec_dir_in(base_dir: &Path, spec: AsrModelSpec, cfg: &AsrConfig) -> PathBuf {
    if spec.id == asr_model_spec(cfg).id
        && let Some(custom) = &cfg.local_model_dir
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    base_dir.join(spec.dir_name)
}

pub fn llm_model_path(cfg: &LlmConfig) -> PathBuf {
    llm_spec_path(llm_model_spec(cfg), cfg)
}

pub fn llm_spec_path(spec: LlmModelSpec, cfg: &LlmConfig) -> PathBuf {
    llm_spec_path_in(&models_base_dir(), spec, cfg)
}

pub(crate) fn llm_spec_path_in(base_dir: &Path, spec: LlmModelSpec, cfg: &LlmConfig) -> PathBuf {
    if spec.id == llm_model_spec(cfg).id
        && let Some(custom) = &cfg.local_model_path
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    base_dir.join(spec.dir_name).join(spec.file_name)
}

pub fn is_asr_spec_ready(spec: AsrModelSpec, cfg: &AsrConfig) -> bool {
    is_asr_spec_ready_in(&models_base_dir(), spec, cfg)
}

pub(crate) fn is_asr_spec_ready_in(base_dir: &Path, spec: AsrModelSpec, cfg: &AsrConfig) -> bool {
    let dir = asr_spec_dir_in(base_dir, spec, cfg);
    file_len(&dir.join(OFFICIAL_COHERE_WEIGHTS_FILE)) >= MIN_WEIGHTS_BYTES
        && dir.join("config.json").exists()
        && dir.join("tokenizer.json").exists()
}

pub fn is_asr_model_ready(cfg: &AsrConfig) -> bool {
    if uses_embedded_asr(cfg) {
        is_asr_spec_ready(asr_model_spec(cfg), cfg)
    } else {
        !cfg.endpoint.trim().is_empty() && !cfg.model.trim().is_empty()
    }
}

pub fn is_llm_spec_ready(spec: LlmModelSpec, cfg: &LlmConfig) -> bool {
    is_llm_spec_ready_in(&models_base_dir(), spec, cfg)
}

pub(crate) fn is_llm_spec_ready_in(base_dir: &Path, spec: LlmModelSpec, cfg: &LlmConfig) -> bool {
    file_len(&llm_spec_path_in(base_dir, spec, cfg)) >= MIN_WEIGHTS_BYTES
}

pub fn is_llm_model_ready(cfg: &LlmConfig) -> bool {
    if uses_embedded_llm(cfg) {
        is_llm_spec_ready(llm_model_spec(cfg), cfg)
    } else {
        !cfg.endpoint.trim().is_empty() && !cfg.model.trim().is_empty()
    }
}

pub fn is_catalog_model_ready(model_id: &str, asr_cfg: &AsrConfig, llm_cfg: &LlmConfig) -> bool {
    if let Some(spec) = find_asr_spec_by_id(model_id) {
        return is_asr_spec_ready(spec, asr_cfg);
    }
    if let Some(spec) = find_llm_spec_by_id(model_id) {
        return is_llm_spec_ready(spec, llm_cfg);
    }
    false
}

pub(crate) fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

pub(crate) fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

pub(crate) fn asr_spec_disk_bytes_in(
    base_dir: &Path,
    spec: AsrModelSpec,
    cfg: &AsrConfig,
    ready: bool,
) -> (u64, u64) {
    let dir = asr_spec_dir_in(base_dir, spec, cfg);
    let weights_path = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);
    let config_len = file_len(&dir.join("config.json"));
    let tok_len = file_len(&dir.join("tokenizer.json"));
    if ready {
        let total = file_len(&weights_path) + config_len + tok_len;
        let actual = if total > 0 { total } else { spec.total_bytes };
        (actual, actual)
    } else {
        let weights_or_part = file_len(&weights_path).max(file_len(&part_path(&weights_path)));
        let partial = weights_or_part + config_len + tok_len;
        (partial, spec.total_bytes.max(partial))
    }
}

pub(crate) fn llm_spec_disk_bytes_in(
    base_dir: &Path,
    spec: LlmModelSpec,
    cfg: &LlmConfig,
    ready: bool,
) -> (u64, u64) {
    let path = llm_spec_path_in(base_dir, spec, cfg);
    if ready {
        let size = file_len(&path);
        let actual = if size > 0 { size } else { spec.total_bytes };
        (actual, actual)
    } else {
        let partial = file_len(&path).max(file_len(&part_path(&path)));
        (partial, spec.total_bytes.max(partial))
    }
}

/// Remove local files (completed or partial `.part` cache) for a specific catalog model.
pub async fn delete_catalog_model_files(
    model_id: &str,
    asr_cfg: &AsrConfig,
    llm_cfg: &LlmConfig,
) -> Result<()> {
    if let Some(spec) = find_asr_spec_by_id(model_id) {
        let dir = asr_spec_dir(spec, asr_cfg);
        if dir.exists() {
            fs::remove_dir_all(&dir)
                .await
                .with_context(|| format!("Failed deleting model directory {}", dir.display()))?;
            info!(model_id, dir = %dir.display(), "Deleted ASR model files");
        }
        return Ok(());
    }
    if let Some(spec) = find_llm_spec_by_id(model_id) {
        let path = llm_spec_path(spec, llm_cfg);
        let part = part_path(&path);
        if path.exists() {
            fs::remove_file(&path)
                .await
                .with_context(|| format!("Failed deleting LLM file {}", path.display()))?;
        }
        if part.exists() {
            fs::remove_file(&part)
                .await
                .with_context(|| format!("Failed deleting partial LLM file {}", part.display()))?;
        }
        info!(model_id, path = %path.display(), "Deleted LLM model files");
        return Ok(());
    }
    Err(anyhow!("Unknown model id: {model_id}"))
}
