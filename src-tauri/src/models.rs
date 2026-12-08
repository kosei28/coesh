use crate::config::{models_base_dir, AsrConfig, LlmConfig};
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

pub const SETUP_EVENT_NAME: &str = "koe:setup-state";

/// Official CohereLabs repositories (Apache-2.0, same `cohere_asr_v2` architecture).
pub const OFFICIAL_COHERE_NANO_REPO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const OFFICIAL_COHERE_FULL_REPO: &str = "CohereLabs/cohere-transcribe-2.0";
pub const OFFICIAL_COHERE_WEIGHTS_FILE: &str = "model.safetensors";
pub const OFFICIAL_COHERE_NANO_WEIGHTS_BYTES: u64 = 912_147_414;
pub const OFFICIAL_COHERE_NANO_TOTAL_BYTES: u64 = 912_147_414 + 1_816_684 + 1_936;
pub const OFFICIAL_COHERE_FULL_WEIGHTS_BYTES: u64 = 4_294_823_566;
pub const OFFICIAL_COHERE_FULL_TOTAL_BYTES: u64 = 4_294_823_566 + 1_816_684 + 1_938;

/// Official Google QAT GGUF repository (`google/gemma-4-E4B-it-qat-q4_0-gguf`).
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
    pub spec_label: &'static str,
    pub description: &'static str,
    pub total_bytes: u64,
}

pub const COHERE_NANO_SPEC: AsrModelSpec = AsrModelSpec {
    id: "cohere-transcribe-2.0-nano",
    model_key: OFFICIAL_COHERE_NANO_REPO,
    repo: OFFICIAL_COHERE_NANO_REPO,
    dir_name: "cohere-transcribe-2.0-nano",
    display_name: "Cohere Transcribe 2 Nano",
    spec_label: "450M · 高速",
    description: "省メモリで高速に認識（推奨）",
    weights_bytes: OFFICIAL_COHERE_NANO_WEIGHTS_BYTES,
    total_bytes: OFFICIAL_COHERE_NANO_TOTAL_BYTES,
};

pub const COHERE_FULL_SPEC: AsrModelSpec = AsrModelSpec {
    id: "cohere-transcribe-2.0",
    model_key: OFFICIAL_COHERE_FULL_REPO,
    repo: OFFICIAL_COHERE_FULL_REPO,
    dir_name: "cohere-transcribe-2.0",
    display_name: "Cohere Transcribe 2",
    spec_label: "2B · 高精度",
    description: "長文や専門用語に強い高精度モデル（INT8 / Q4）",
    weights_bytes: OFFICIAL_COHERE_FULL_WEIGHTS_BYTES,
    total_bytes: OFFICIAL_COHERE_FULL_TOTAL_BYTES,
};

pub const GEMMA_4_E4B_SPEC: LlmModelSpec = LlmModelSpec {
    id: "gemma-4-e4b",
    model_key: "gemma-4-E4B-it",
    repo: OFFICIAL_GEMMA_REPO,
    dir_name: "gemma-4-e4b",
    file_name: OFFICIAL_GEMMA_GGUF_FILE,
    display_name: "Gemma 4 E4B QAT",
    spec_label: "4B · Q4_0",
    description: "文章整形・AI 編集用のローカルモデル",
    total_bytes: OFFICIAL_GEMMA_TOTAL_BYTES,
};

pub const ASR_MODEL_SPECS: &[AsrModelSpec] = &[COHERE_NANO_SPEC, COHERE_FULL_SPEC];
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

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelItemStatus {
    #[default]
    NotDownloaded,
    Downloading,
    Verifying,
    Ready,
    Error,
}

#[derive(Debug, Clone, Default)]
pub struct ModelDownloadProgress {
    pub status: ModelItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ModelRuntimeInfo {
    pub download: Option<ModelDownloadProgress>,
    pub error_message: Option<String>,
    pub is_loading: bool,
    pub is_loaded: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalogItem {
    pub id: String,
    pub kind: ModelKind,
    pub model_key: String,
    pub name: String,
    pub spec_label: String,
    pub description: String,
    pub repo: String,
    pub status: ModelItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub error_message: Option<String>,
    pub is_active: bool,
    pub is_loading: bool,
    pub is_loaded: bool,
    pub can_delete: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    /// True only when at least one currently active required model is not downloaded yet.
    pub needs_download: bool,
    /// True when any model in the catalog is currently downloading or verifying.
    pub has_active_downloads: bool,
    pub models: Vec<ModelCatalogItem>,
    pub total_disk_bytes: u64,
    pub models_dir: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadOutcome {
    Completed,
    Cancelled,
}

pub fn asr_model_dir(cfg: &AsrConfig) -> PathBuf {
    asr_spec_dir(asr_model_spec(cfg), cfg)
}

pub fn asr_spec_dir(spec: AsrModelSpec, cfg: &AsrConfig) -> PathBuf {
    if spec.id == asr_model_spec(cfg).id {
        if let Some(custom) = &cfg.local_model_dir {
            if !custom.trim().is_empty() {
                return PathBuf::from(custom);
            }
        }
    }
    models_base_dir().join(spec.dir_name)
}

pub fn llm_model_path(cfg: &LlmConfig) -> PathBuf {
    llm_spec_path(llm_model_spec(cfg), cfg)
}

pub fn llm_spec_path(spec: LlmModelSpec, cfg: &LlmConfig) -> PathBuf {
    if spec.id == llm_model_spec(cfg).id {
        if let Some(custom) = &cfg.local_model_path {
            if !custom.trim().is_empty() {
                return PathBuf::from(custom);
            }
        }
    }
    models_base_dir().join(spec.dir_name).join(spec.file_name)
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

pub fn is_asr_spec_ready(spec: AsrModelSpec, cfg: &AsrConfig) -> bool {
    let dir = asr_spec_dir(spec, cfg);
    let weights_ok = std::fs::metadata(dir.join(OFFICIAL_COHERE_WEIGHTS_FILE))
        .map(|m| m.len() >= 100 * 1024 * 1024)
        .unwrap_or(false);
    let config_ok = dir.join("config.json").exists();
    let tok_ok = dir.join("tokenizer.json").exists();
    weights_ok && config_ok && tok_ok
}

pub fn is_asr_model_ready(cfg: &AsrConfig) -> bool {
    if !uses_embedded_asr(cfg) {
        return true;
    }
    is_asr_spec_ready(asr_model_spec(cfg), cfg)
}

pub fn is_llm_spec_ready(spec: LlmModelSpec, cfg: &LlmConfig) -> bool {
    let path = llm_spec_path(spec, cfg);
    std::fs::metadata(&path)
        .map(|m| m.len() >= 100 * 1024 * 1024)
        .unwrap_or(false)
}

pub fn is_llm_model_ready(cfg: &LlmConfig) -> bool {
    if !uses_embedded_llm(cfg) {
        return true;
    }
    is_llm_spec_ready(llm_model_spec(cfg), cfg)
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

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn asr_spec_disk_bytes(spec: AsrModelSpec, cfg: &AsrConfig, ready: bool) -> (u64, u64) {
    let dir = asr_spec_dir(spec, cfg);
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

fn llm_spec_disk_bytes(spec: LlmModelSpec, cfg: &LlmConfig, ready: bool) -> (u64, u64) {
    let path = llm_spec_path(spec, cfg);
    if ready {
        let size = file_len(&path);
        let actual = if size > 0 { size } else { spec.total_bytes };
        (actual, actual)
    } else {
        let partial = file_len(&part_path(&path));
        (partial, spec.total_bytes.max(partial))
    }
}

pub fn build_setup_state(
    asr_cfg: &AsrConfig,
    llm_cfg: &LlmConfig,
    runtime: &HashMap<String, ModelRuntimeInfo>,
) -> SetupState {
    let mut models = Vec::new();
    let mut total_disk_bytes = 0u64;

    if uses_embedded_asr(asr_cfg) {
        let active_asr = asr_model_spec(asr_cfg);
        for &spec in ASR_MODEL_SPECS {
            let is_active = spec.id == active_asr.id;
            let disk_ready = is_asr_spec_ready(spec, asr_cfg);
            let (disk_done, disk_total) = asr_spec_disk_bytes(spec, asr_cfg, disk_ready);
            total_disk_bytes = total_disk_bytes.saturating_add(disk_done);

            let rt = runtime.get(spec.id);
            let (status, downloaded_bytes, total_bytes, speed_bps, error_message) =
                if let Some(dl) = rt.and_then(|r| r.download.as_ref()) {
                    (
                        dl.status,
                        dl.downloaded_bytes,
                        dl.total_bytes.max(dl.downloaded_bytes),
                        dl.speed_bps,
                        None,
                    )
                } else if disk_ready {
                    (ModelItemStatus::Ready, disk_done, disk_total, 0, None)
                } else if let Some(err) = rt.and_then(|r| r.error_message.clone()) {
                    (ModelItemStatus::Error, disk_done, disk_total, 0, Some(err))
                } else {
                    (
                        ModelItemStatus::NotDownloaded,
                        disk_done,
                        disk_total,
                        0,
                        None,
                    )
                };

            let repo = if is_active {
                asr_cfg
                    .hf_repo
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(spec.repo)
            } else {
                spec.repo
            };

            let is_downloading = matches!(
                status,
                ModelItemStatus::Downloading | ModelItemStatus::Verifying
            );
            let is_loading = is_active && rt.map(|r| r.is_loading).unwrap_or(false);
            let is_loaded = is_active && disk_ready && rt.map(|r| r.is_loaded).unwrap_or(false);
            let can_delete = !is_active && !is_downloading && (disk_ready || disk_done > 0);

            models.push(ModelCatalogItem {
                id: spec.id.to_string(),
                kind: ModelKind::Asr,
                model_key: spec.model_key.to_string(),
                name: spec.display_name.to_string(),
                spec_label: spec.spec_label.to_string(),
                description: spec.description.to_string(),
                repo: repo.to_string(),
                status,
                downloaded_bytes,
                total_bytes,
                speed_bps,
                error_message,
                is_active,
                is_loading,
                is_loaded,
                can_delete,
            });
        }
    }

    if uses_embedded_llm(llm_cfg) {
        let active_llm = llm_model_spec(llm_cfg);
        for &spec in LLM_MODEL_SPECS {
            let is_active = spec.id == active_llm.id;
            let disk_ready = is_llm_spec_ready(spec, llm_cfg);
            let (disk_done, disk_total) = llm_spec_disk_bytes(spec, llm_cfg, disk_ready);
            total_disk_bytes = total_disk_bytes.saturating_add(disk_done);

            let rt = runtime.get(spec.id);
            let (status, downloaded_bytes, total_bytes, speed_bps, error_message) =
                if let Some(dl) = rt.and_then(|r| r.download.as_ref()) {
                    (
                        dl.status,
                        dl.downloaded_bytes,
                        dl.total_bytes.max(dl.downloaded_bytes),
                        dl.speed_bps,
                        None,
                    )
                } else if disk_ready {
                    (ModelItemStatus::Ready, disk_done, disk_total, 0, None)
                } else if let Some(err) = rt.and_then(|r| r.error_message.clone()) {
                    (ModelItemStatus::Error, disk_done, disk_total, 0, Some(err))
                } else {
                    (
                        ModelItemStatus::NotDownloaded,
                        disk_done,
                        disk_total,
                        0,
                        None,
                    )
                };

            let is_downloading = matches!(
                status,
                ModelItemStatus::Downloading | ModelItemStatus::Verifying
            );
            let is_loading = is_active && rt.map(|r| r.is_loading).unwrap_or(false);
            let is_loaded = is_active && disk_ready && rt.map(|r| r.is_loaded).unwrap_or(false);
            let can_delete = !is_active && !is_downloading && (disk_ready || disk_done > 0);

            models.push(ModelCatalogItem {
                id: spec.id.to_string(),
                kind: ModelKind::Llm,
                model_key: spec.model_key.to_string(),
                name: spec.display_name.to_string(),
                spec_label: spec.spec_label.to_string(),
                description: spec.description.to_string(),
                repo: spec.repo.to_string(),
                status,
                downloaded_bytes,
                total_bytes,
                speed_bps,
                error_message,
                is_active,
                is_loading,
                is_loaded,
                can_delete,
            });
        }
    }

    let needs_download = models
        .iter()
        .any(|m| m.is_active && m.status != ModelItemStatus::Ready);
    let has_active_downloads = models.iter().any(|m| {
        matches!(
            m.status,
            ModelItemStatus::Downloading | ModelItemStatus::Verifying
        )
    });

    SetupState {
        needs_download,
        has_active_downloads,
        models,
        total_disk_bytes,
        models_dir: models_base_dir().to_string_lossy().to_string(),
    }
}

/// Download a specific catalog model (ASR or LLM) with HTTP Range resume and cooperative cancellation.
pub async fn download_catalog_model<F>(
    client: &reqwest::Client,
    model_id: &str,
    asr_cfg: &AsrConfig,
    llm_cfg: &LlmConfig,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<DownloadOutcome>
where
    F: FnMut(ModelItemStatus, u64, u64, u64),
{
    if let Some(spec) = find_asr_spec_by_id(model_id) {
        return download_asr_spec(client, spec, asr_cfg, cancel, on_progress).await;
    }
    if let Some(spec) = find_llm_spec_by_id(model_id) {
        return download_llm_spec(client, spec, llm_cfg, cancel, on_progress).await;
    }
    Err(anyhow!("Unknown model id: {model_id}"))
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

async fn download_asr_spec<F>(
    client: &reqwest::Client,
    spec: AsrModelSpec,
    cfg: &AsrConfig,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadOutcome>
where
    F: FnMut(ModelItemStatus, u64, u64, u64),
{
    let dir = asr_spec_dir(spec, cfg);
    fs::create_dir_all(&dir).await?;

    let is_active = spec.id == asr_model_spec(cfg).id;
    let repo = if is_active {
        cfg.hf_repo
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(spec.repo)
    } else {
        spec.repo
    };
    let base_url = format!("https://huggingface.co/{repo}/resolve/main");

    // 1. Small metadata files (`config.json`, `tokenizer.json`) written atomically via `.part`
    for rel in ["config.json", "tokenizer.json"] {
        if cancel.load(Ordering::Acquire) {
            return Ok(DownloadOutcome::Cancelled);
        }
        let dest = dir.join(rel);
        if !dest.exists() {
            let url = format!("{base_url}/{rel}");
            info!(url = %url, model = spec.display_name, "Downloading official Cohere metadata");
            let resp = tokio::select! {
                _ = wait_cancelled(cancel) => return Ok(DownloadOutcome::Cancelled),
                res = client.get(&url).send() => res?,
            };
            let bytes = tokio::select! {
                _ = wait_cancelled(cancel) => return Ok(DownloadOutcome::Cancelled),
                res = resp.error_for_status()?.bytes() => res?,
            };
            let tmp = part_path(&dest);
            fs::write(&tmp, &bytes).await?;
            fs::rename(&tmp, &dest).await?;
        }
    }

    let meta_bytes = file_len(&dir.join("config.json")) + file_len(&dir.join("tokenizer.json"));

    // 2. Official `model.safetensors` (resumable + cancellable)
    let weights_dest = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);
    if !is_asr_spec_ready(spec, cfg) {
        let url = format!("{base_url}/{OFFICIAL_COHERE_WEIGHTS_FILE}");
        info!(
            url = %url,
            dest = %weights_dest.display(),
            model = spec.display_name,
            "Downloading official Cohere Transcribe 2 safetensors"
        );
        let mut total_hint = spec.weights_bytes;
        let outcome = download_file_resumable(
            client,
            &url,
            &weights_dest,
            &mut total_hint,
            cancel,
            |done, total, speed| {
                on_progress(
                    ModelItemStatus::Downloading,
                    done + meta_bytes,
                    total + meta_bytes,
                    speed,
                );
            },
        )
        .await
        .with_context(|| format!("Failed downloading {repo} {OFFICIAL_COHERE_WEIGHTS_FILE}"))?;

        if outcome == DownloadOutcome::Cancelled {
            info!(model = spec.display_name, "ASR model download cancelled");
            return Ok(DownloadOutcome::Cancelled);
        }
    }

    let final_total = file_len(&weights_dest) + meta_bytes;
    on_progress(ModelItemStatus::Ready, final_total, final_total, 0);
    info!(dir = %dir.display(), model = spec.display_name, "Official Cohere Transcribe 2 ready");
    Ok(DownloadOutcome::Completed)
}

async fn download_llm_spec<F>(
    client: &reqwest::Client,
    spec: LlmModelSpec,
    cfg: &LlmConfig,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadOutcome>
where
    F: FnMut(ModelItemStatus, u64, u64, u64),
{
    let dest = llm_spec_path(spec, cfg);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).await?;
    }

    if is_llm_spec_ready(spec, cfg) {
        let size = file_len(&dest);
        on_progress(ModelItemStatus::Ready, size, size, 0);
        return Ok(DownloadOutcome::Completed);
    }

    let url = cfg
        .gguf_url
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            format!(
                "https://huggingface.co/{}/resolve/main/{}",
                spec.repo, spec.file_name
            )
        });

    info!(url = %url, dest = %dest.display(), model = spec.display_name, "Downloading official LLM GGUF");

    let mut total_expected = spec.total_bytes;
    let outcome = download_file_resumable(
        client,
        &url,
        &dest,
        &mut total_expected,
        cancel,
        |done, total, speed| {
            on_progress(ModelItemStatus::Downloading, done, total, speed);
        },
    )
    .await
    .with_context(|| format!("Failed downloading {}", spec.display_name))?;

    if outcome == DownloadOutcome::Cancelled {
        info!(model = spec.display_name, "LLM model download cancelled");
        return Ok(DownloadOutcome::Cancelled);
    }

    let final_size = file_len(&dest);
    on_progress(ModelItemStatus::Ready, final_size, final_size, 0);
    info!(path = %dest.display(), bytes = final_size, model = spec.display_name, "Official LLM GGUF ready");
    Ok(DownloadOutcome::Completed)
}

async fn wait_cancelled(cancel: &AtomicBool) {
    while !cancel.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(80)).await;
    }
}

async fn download_file_resumable<P>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    total_hint: &mut u64,
    cancel: &AtomicBool,
    mut on_progress: P,
) -> Result<DownloadOutcome>
where
    P: FnMut(u64, u64, u64),
{
    if cancel.load(Ordering::Acquire) {
        return Ok(DownloadOutcome::Cancelled);
    }

    let part = part_path(dest);
    let existing = fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);

    // Emit initial progress immediately so UI reflects any already-resumed bytes before first chunk arrives.
    on_progress(existing, (*total_hint).max(existing), 0);

    let mut req = client.get(url);
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }

    let resp = tokio::select! {
        _ = wait_cancelled(cancel) => return Ok(DownloadOutcome::Cancelled),
        res = req.send() => res?,
    };
    let status = resp.status();

    let (resp, mut file, done) =
        if status == reqwest::StatusCode::PARTIAL_CONTENT && existing > 0 {
            if let Some(content_len) = resp.content_length() {
                *total_hint = existing + content_len;
            }
            let f = OpenOptions::new().append(true).open(&part).await?;
            (resp, f, existing)
        } else if status.is_success() {
            if let Some(content_len) = resp.content_length() {
                *total_hint = content_len;
            }
            let f = fs::File::create(&part).await?;
            (resp, f, 0)
        } else {
            warn!("Unexpected HTTP status {status} resuming {url}; retrying fresh");
            let _ = fs::remove_file(&part).await;
            let fresh = tokio::select! {
                _ = wait_cancelled(cancel) => return Ok(DownloadOutcome::Cancelled),
                res = client.get(url).send() => res?.error_for_status()?,
            };
            if let Some(content_len) = fresh.content_length() {
                *total_hint = content_len;
            }
            let f = fs::File::create(&part).await?;
            (fresh, f, 0)
        };

    let outcome = stream_to_file(resp, &mut file, done, *total_hint, cancel, &mut on_progress).await?;
    file.flush().await?;
    drop(file);

    if outcome == DownloadOutcome::Cancelled {
        // Keep `.part` intact so the user can resume seamlessly later.
        return Ok(DownloadOutcome::Cancelled);
    }

    fs::rename(&part, dest).await?;
    Ok(DownloadOutcome::Completed)
}

async fn stream_to_file<P>(
    resp: reqwest::Response,
    file: &mut fs::File,
    mut done: u64,
    total: u64,
    cancel: &AtomicBool,
    on_progress: &mut P,
) -> Result<DownloadOutcome>
where
    P: FnMut(u64, u64, u64),
{
    let start_done = done;
    let started = Instant::now();
    let mut last_emit = Instant::now();
    let mut stream = resp.bytes_stream();

    loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(DownloadOutcome::Cancelled);
        }
        let next_chunk = tokio::select! {
            _ = wait_cancelled(cancel) => return Ok(DownloadOutcome::Cancelled),
            chunk = stream.next() => chunk,
        };
        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            let elapsed = started.elapsed().as_secs_f64().max(0.05);
            let speed = ((done.saturating_sub(start_done)) as f64 / elapsed) as u64;
            on_progress(done, total.max(done), speed);
        }
    }

    let elapsed = started.elapsed().as_secs_f64().max(0.05);
    let speed = ((done.saturating_sub(start_done)) as f64 / elapsed) as u64;
    on_progress(done, total.max(done), speed);
    Ok(DownloadOutcome::Completed)
}

fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_contains_both_asr_models_and_llm() {
        let mut asr = AsrConfig::default();
        asr.local_model_dir = Some("/tmp/koe-nonexistent-asr-test".to_string());
        let mut llm = LlmConfig::default();
        llm.local_model_path = Some("/tmp/koe-nonexistent-llm-test.gguf".to_string());

        let state = build_setup_state(&asr, &llm, &HashMap::new());
        let ids: Vec<&str> = state.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "cohere-transcribe-2.0-nano",
                "cohere-transcribe-2.0",
                "gemma-4-e4b",
            ]
        );
        assert!(state.needs_download);
        assert!(!state.has_active_downloads);
        assert!(state.models[0].is_active);
        assert!(!state.models[1].is_active);
        assert!(state.models[2].is_active);
    }

    #[test]
    fn optional_downloading_model_sets_has_active_downloads_without_touching_active_flag() {
        let mut asr = AsrConfig::default();
        asr.local_model_dir = Some("/tmp/koe-nonexistent-asr-test".to_string());
        let mut llm = LlmConfig::default();
        llm.local_model_path = Some("/tmp/koe-nonexistent-llm-test.gguf".to_string());

        let mut rt = HashMap::new();
        rt.insert(
            COHERE_FULL_SPEC.id.to_string(),
            ModelRuntimeInfo {
                download: Some(ModelDownloadProgress {
                    status: ModelItemStatus::Downloading,
                    downloaded_bytes: 512_000_000,
                    total_bytes: COHERE_FULL_SPEC.total_bytes,
                    speed_bps: 12_000_000,
                }),
                ..Default::default()
            },
        );

        let state = build_setup_state(&asr, &llm, &rt);
        assert!(state.has_active_downloads);
        let full = state
            .models
            .iter()
            .find(|m| m.id == COHERE_FULL_SPEC.id)
            .unwrap();
        assert_eq!(full.status, ModelItemStatus::Downloading);
        assert_eq!(full.downloaded_bytes, 512_000_000);
        assert!(!full.is_active);
        assert!(!full.can_delete);
    }
}
