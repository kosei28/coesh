use crate::config::{models_base_dir, AsrConfig, LlmConfig};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

pub const SETUP_EVENT_NAME: &str = "koe:setup-state";

/// Official CohereLabs repository (`CohereLabs/cohere-transcribe-2.0-nano`, Apache-2.0).
pub const OFFICIAL_COHERE_REPO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const OFFICIAL_COHERE_WEIGHTS_FILE: &str = "model.safetensors";
pub const OFFICIAL_COHERE_TOTAL_BYTES: u64 = 912_147_414 + 1_816_684 + 1_936;

/// Official Google QAT GGUF repository (`google/gemma-4-E4B-it-qat-q4_0-gguf`).
pub const OFFICIAL_GEMMA_REPO: &str = "google/gemma-4-E4B-it-qat-q4_0-gguf";
pub const OFFICIAL_GEMMA_GGUF_FILE: &str = "gemma-4-E4B_q4_0-it.gguf";
pub const OFFICIAL_GEMMA_TOTAL_BYTES: u64 = 5_154_941_280;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SetupPhase {
    Confirm,
    Downloading,
    Loading,
    Ready,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelItemStatus {
    Missing,
    Downloading,
    Verifying,
    Ready,
    Error,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadItem {
    pub id: String,
    pub name: String,
    pub role: String,
    pub repo: String,
    pub status: ModelItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    pub needs_download: bool,
    pub phase: SetupPhase,
    pub models: Vec<ModelDownloadItem>,
    pub error_message: Option<String>,
    pub models_dir: String,
}

pub fn asr_model_dir(cfg: &AsrConfig) -> PathBuf {
    if let Some(custom) = &cfg.local_model_dir {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    models_base_dir().join("cohere-transcribe-2.0-nano")
}

pub fn llm_model_path(cfg: &LlmConfig) -> PathBuf {
    if let Some(custom) = &cfg.local_model_path {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    models_base_dir()
        .join("gemma-4-e4b")
        .join(OFFICIAL_GEMMA_GGUF_FILE)
}

pub fn uses_embedded_asr(cfg: &AsrConfig) -> bool {
    matches!(
        cfg.provider.as_str(),
        "embedded_cohere_nano" | "cohere_transcribe_2_nano"
    )
}

pub fn uses_embedded_llm(cfg: &LlmConfig) -> bool {
    cfg.provider == "embedded_llama_cpp"
}

pub fn is_asr_model_ready(cfg: &AsrConfig) -> bool {
    if !uses_embedded_asr(cfg) {
        return true;
    }
    let dir = asr_model_dir(cfg);
    let weights_ok = std::fs::metadata(dir.join(OFFICIAL_COHERE_WEIGHTS_FILE))
        .map(|m| m.len() >= 100 * 1024 * 1024)
        .unwrap_or(false);
    let config_ok = dir.join("config.json").exists();
    let tok_ok = dir.join("tokenizer.json").exists();
    weights_ok && config_ok && tok_ok
}

pub fn is_llm_model_ready(cfg: &LlmConfig) -> bool {
    if !uses_embedded_llm(cfg) {
        return true;
    }
    let path = llm_model_path(cfg);
    std::fs::metadata(&path)
        .map(|m| m.len() >= 100 * 1024 * 1024)
        .unwrap_or(false)
}

pub fn build_setup_state(asr_cfg: &AsrConfig, llm_cfg: &LlmConfig) -> SetupState {
    let mut models = Vec::new();

    if uses_embedded_asr(asr_cfg) {
        let ready = is_asr_model_ready(asr_cfg);
        let dir = asr_model_dir(asr_cfg);
        let existing_bytes = if ready {
            std::fs::metadata(dir.join(OFFICIAL_COHERE_WEIGHTS_FILE))
                .map(|m| m.len())
                .unwrap_or(OFFICIAL_COHERE_TOTAL_BYTES)
        } else {
            let part = part_path(&dir.join(OFFICIAL_COHERE_WEIGHTS_FILE));
            std::fs::metadata(part).map(|m| m.len()).unwrap_or(0)
        };
        models.push(ModelDownloadItem {
            id: "asr".to_string(),
            name: "Cohere Transcribe 2 Nano (公式)".to_string(),
            role: "音声認識 (ASR / Metal)".to_string(),
            repo: OFFICIAL_COHERE_REPO.to_string(),
            status: if ready {
                ModelItemStatus::Ready
            } else {
                ModelItemStatus::Missing
            },
            downloaded_bytes: existing_bytes,
            total_bytes: OFFICIAL_COHERE_TOTAL_BYTES,
            speed_bps: 0,
        });
    }

    if uses_embedded_llm(llm_cfg) {
        let ready = is_llm_model_ready(llm_cfg);
        let existing_bytes = if ready {
            std::fs::metadata(llm_model_path(llm_cfg))
                .map(|m| m.len())
                .unwrap_or(OFFICIAL_GEMMA_TOTAL_BYTES)
        } else {
            let part = part_path(&llm_model_path(llm_cfg));
            std::fs::metadata(part).map(|m| m.len()).unwrap_or(0)
        };
        models.push(ModelDownloadItem {
            id: "llm".to_string(),
            name: "Gemma 4 E4B QAT (Google 公式)".to_string(),
            role: "選択テキストの AI 編集 (LLM / Metal)".to_string(),
            repo: format!("{OFFICIAL_GEMMA_REPO} / {OFFICIAL_GEMMA_GGUF_FILE}"),
            status: if ready {
                ModelItemStatus::Ready
            } else {
                ModelItemStatus::Missing
            },
            downloaded_bytes: existing_bytes,
            total_bytes: OFFICIAL_GEMMA_TOTAL_BYTES,
            speed_bps: 0,
        });
    }

    let needs_download = models.iter().any(|m| m.status != ModelItemStatus::Ready);

    SetupState {
        needs_download,
        phase: if needs_download {
            SetupPhase::Confirm
        } else {
            SetupPhase::Ready
        },
        models,
        error_message: None,
        models_dir: models_base_dir().to_string_lossy().to_string(),
    }
}

/// Download official `CohereLabs/cohere-transcribe-2.0-nano` (`config.json`, `tokenizer.json`,
/// and `model.safetensors`) with HTTP Range resume support.
pub async fn download_asr_model<F>(
    client: &reqwest::Client,
    cfg: &AsrConfig,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(ModelItemStatus, u64, u64, u64),
{
    let dir = asr_model_dir(cfg);
    fs::create_dir_all(&dir).await?;

    let repo = cfg
        .hf_repo
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(OFFICIAL_COHERE_REPO);
    let base_url = format!("https://huggingface.co/{repo}/resolve/main");

    // 1. Small metadata files (`config.json`, `tokenizer.json`)
    for rel in ["config.json", "tokenizer.json"] {
        let dest = dir.join(rel);
        if !dest.exists() {
            let url = format!("{base_url}/{rel}");
            info!(url = %url, "Downloading official Cohere metadata");
            let bytes = client
                .get(&url)
                .send()
                .await?
                .error_for_status()?
                .bytes()
                .await?;
            fs::write(&dest, &bytes).await?;
        }
    }

    // 2. Official `model.safetensors` (~912 MB, resumable)
    let weights_dest = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);
    if !is_asr_model_ready(cfg) {
        let url = format!("{base_url}/{OFFICIAL_COHERE_WEIGHTS_FILE}");
        info!(url = %url, dest = %weights_dest.display(), "Downloading official Cohere Transcribe 2 Nano safetensors");
        let mut total_hint = 912_147_414_u64;
        download_file_resumable(
            client,
            &url,
            &weights_dest,
            &mut total_hint,
            |done, total, speed| {
                on_progress(ModelItemStatus::Downloading, done, total, speed);
            },
        )
        .await
        .context("Failed downloading CohereLabs/cohere-transcribe-2.0-nano model.safetensors")?;
    }

    let final_size = fs::metadata(&weights_dest).await?.len();
    on_progress(ModelItemStatus::Ready, final_size, final_size, 0);
    info!(dir = %dir.display(), "Official Cohere Transcribe 2 Nano ready");
    Ok(dir)
}

/// Download official Google `google/gemma-4-E4B-it-qat-q4_0-gguf` (`gemma-4-E4B_q4_0-it.gguf`)
/// with HTTP Range resume support.
pub async fn download_llm_model<F>(
    client: &reqwest::Client,
    cfg: &LlmConfig,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(ModelItemStatus, u64, u64, u64),
{
    let dest = llm_model_path(cfg);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).await?;
    }

    if is_llm_model_ready(cfg) {
        let size = fs::metadata(&dest).await?.len();
        on_progress(ModelItemStatus::Ready, size, size, 0);
        return Ok(dest);
    }

    let url = cfg
        .gguf_url
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            format!(
                "https://huggingface.co/{OFFICIAL_GEMMA_REPO}/resolve/main/{OFFICIAL_GEMMA_GGUF_FILE}"
            )
        });

    info!(url = %url, dest = %dest.display(), "Downloading official Google Gemma 4 E4B QAT GGUF");

    let mut total_expected = OFFICIAL_GEMMA_TOTAL_BYTES;
    download_file_resumable(
        client,
        &url,
        &dest,
        &mut total_expected,
        |done, total, speed| {
            on_progress(ModelItemStatus::Downloading, done, total, speed);
        },
    )
    .await
    .context("Failed downloading official Google Gemma 4 E4B QAT GGUF")?;

    let final_size = fs::metadata(&dest).await?.len();
    on_progress(ModelItemStatus::Ready, final_size, final_size, 0);
    info!(path = %dest.display(), bytes = final_size, "Official Google Gemma 4 E4B QAT ready");
    Ok(dest)
}

async fn download_file_resumable<P>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    total_hint: &mut u64,
    mut on_progress: P,
) -> Result<()>
where
    P: FnMut(u64, u64, u64),
{
    let part = part_path(dest);
    let existing = fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);

    let mut req = client.get(url);
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }

    let resp = req.send().await?;
    let status = resp.status();

    let (mut file, mut done) = if status == reqwest::StatusCode::PARTIAL_CONTENT && existing > 0 {
        if let Some(content_len) = resp.content_length() {
            *total_hint = existing + content_len;
        }
        let f = OpenOptions::new().append(true).open(&part).await?;
        (f, existing)
    } else if status.is_success() {
        if let Some(content_len) = resp.content_length() {
            *total_hint = content_len;
        }
        let f = fs::File::create(&part).await?;
        (f, 0)
    } else {
        warn!("Unexpected HTTP status {status} resuming {url}; retrying fresh");
        let _ = fs::remove_file(&part).await;
        let fresh = client.get(url).send().await?.error_for_status()?;
        if let Some(content_len) = fresh.content_length() {
            *total_hint = content_len;
        }
        let mut f = fs::File::create(&part).await?;
        stream_to_file(fresh, &mut f, 0, *total_hint, &mut on_progress).await?;
        f.flush().await?;
        drop(f);
        fs::rename(&part, dest).await?;
        return Ok(());
    };

    let start_done = done;
    let started = Instant::now();
    let mut last_emit = Instant::now();
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            let elapsed = started.elapsed().as_secs_f64().max(0.05);
            let speed = ((done - start_done) as f64 / elapsed) as u64;
            on_progress(done, (*total_hint).max(done), speed);
        }
    }

    file.flush().await?;
    drop(file);
    fs::rename(&part, dest).await?;
    Ok(())
}

async fn stream_to_file<P>(
    resp: reqwest::Response,
    file: &mut fs::File,
    mut done: u64,
    total: u64,
    on_progress: &mut P,
) -> Result<()>
where
    P: FnMut(u64, u64, u64),
{
    let started = Instant::now();
    let mut last_emit = Instant::now();
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            let elapsed = started.elapsed().as_secs_f64().max(0.05);
            let speed = (done as f64 / elapsed) as u64;
            on_progress(done, total.max(done), speed);
        }
    }
    Ok(())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}
