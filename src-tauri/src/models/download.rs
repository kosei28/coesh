use crate::config::{AsrConfig, LlmConfig};
use crate::models::catalog::{
    find_asr_spec_by_id, find_llm_spec_by_id, resolved_asr_repo, AsrModelSpec, LlmModelSpec,
    OFFICIAL_COHERE_WEIGHTS_FILE,
};
use crate::models::state::ModelItemStatus;
use crate::models::storage::{
    asr_spec_dir, file_len, is_asr_spec_ready, is_llm_spec_ready, llm_spec_path, part_path,
};
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadOutcome {
    Completed,
    Cancelled,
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

    let repo = resolved_asr_repo(spec, cfg);
    let base_url = format!("https://huggingface.co/{repo}/resolve/main");

    for rel in ["config.json", "tokenizer.json"] {
        if cancel.load(Ordering::Acquire) {
            return Ok(DownloadOutcome::Cancelled);
        }
        let dest = dir.join(rel);
        if !dest.exists() {
            let url = format!("{base_url}/{rel}");
            info!(url = %url, model = spec.display_name, "Downloading Cohere metadata");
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
    let weights_dest = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);

    if !is_asr_spec_ready(spec, cfg) {
        let url = format!("{base_url}/{OFFICIAL_COHERE_WEIGHTS_FILE}");
        info!(
            url = %url,
            dest = %weights_dest.display(),
            model = spec.display_name,
            "Downloading Cohere Transcribe 2 safetensors"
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
    info!(dir = %dir.display(), model = spec.display_name, "Cohere Transcribe 2 ready");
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

    info!(url = %url, dest = %dest.display(), model = spec.display_name, "Downloading LLM GGUF");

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
    info!(path = %dest.display(), bytes = final_size, model = spec.display_name, "LLM GGUF ready");
    Ok(DownloadOutcome::Completed)
}

async fn wait_cancelled(cancel: &AtomicBool) {
    while !cancel.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

pub(crate) async fn download_file_resumable<P>(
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
        // Keep `.part` intact for later Range resume.
        return Ok(DownloadOutcome::Cancelled);
    }

    fs::rename(&part, dest).await?;
    Ok(DownloadOutcome::Completed)
}

fn compute_speed_bps(delta_bytes: u64, started: Instant) -> u64 {
    let elapsed = started.elapsed().as_secs_f64().max(0.05);
    (delta_bytes as f64 / elapsed) as u64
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
            let speed = compute_speed_bps(done.saturating_sub(start_done), started);
            on_progress(done, total.max(done), speed);
        }
    }

    let speed = compute_speed_bps(done.saturating_sub(start_done), started);
    on_progress(done, total.max(done), speed);
    Ok(DownloadOutcome::Completed)
}
