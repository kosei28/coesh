//! `AsrProvider` implementation backed by `CohereEngine`.

use super::alignment::decode_wav_to_f32;
use super::engine::{
    CohereEngine, dispatch_gpu_clock_warmup, load_cohere_metal, run_inference_with_timings,
};
use crate::asr::{AsrProvider, ProviderHealth, TranscribeOptions, TranscriptionResult};
use crate::config::AsrConfig;
use crate::models::{asr_model_dir, asr_model_spec, is_asr_model_ready};
use anyhow::{Result, ensure};
use async_trait::async_trait;
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct CohereMetalAsrProvider {
    cfg: AsrConfig,
    model_dir: PathBuf,
    display_label: String,
    loaded: Arc<Mutex<Option<CohereEngine>>>,
    provisional_gen: Arc<AtomicU64>,
    hint_reset_gen: Arc<AtomicU64>,
}

impl CohereMetalAsrProvider {
    pub fn new(cfg: &AsrConfig) -> Self {
        let spec = asr_model_spec(cfg);
        Self {
            cfg: cfg.clone(),
            model_dir: asr_model_dir(cfg),
            display_label: format!("{} (Metal 4)", spec.display_name),
            loaded: Arc::new(Mutex::new(None)),
            provisional_gen: Arc::new(AtomicU64::new(0)),
            hint_reset_gen: Arc::new(AtomicU64::new(0)),
        }
    }

    #[cfg(test)]
    pub(crate) fn provisional_generation(&self) -> u64 {
        self.provisional_gen.load(Ordering::Acquire)
    }
}

#[async_trait]
impl AsrProvider for CohereMetalAsrProvider {
    fn id(&self) -> &str {
        "embedded_cohere_nano"
    }

    fn display_name(&self) -> &str {
        &self.display_label
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    fn cancel_provisional(&self) {
        self.provisional_gen.fetch_add(1, Ordering::AcqRel);
    }

    fn reset_session_hint(&self) {
        self.hint_reset_gen.fetch_add(1, Ordering::AcqRel);
    }

    fn warmup_gpu(&self) {
        let loaded_arc = Arc::clone(&self.loaded);
        std::thread::spawn(move || {
            let Some(guard) = loaded_arc.try_lock() else {
                return;
            };
            if let Some(engine) = guard.as_ref() {
                let _ = dispatch_gpu_clock_warmup(engine);
            }
        });
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_asr_model_ready(&self.cfg);
        let loaded = self.loaded.lock().is_some();
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded on Apple Metal 4 GPU (INT8/Q4)".to_string()
            } else if downloaded {
                "Official model downloaded (loads on first use)".to_string()
            } else {
                "Model not downloaded yet".to_string()
            },
        }
    }

    async fn preload(&self) -> Result<()> {
        let loaded_arc = Arc::clone(&self.loaded);
        let dir = self.model_dir.clone();
        let cfg = self.cfg.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = loaded_arc.lock();
            if guard.is_some() || !is_asr_model_ready(&cfg) {
                return Ok(());
            }
            *guard = Some(load_cohere_metal(&dir)?);
            Ok(())
        })
        .await?
    }

    async fn transcribe_samples(
        &self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<TranscriptionResult> {
        let samples_owned = samples.to_vec();
        let opts_owned = opts.clone();
        let loaded_arc = Arc::clone(&self.loaded);
        let dir = self.model_dir.clone();
        let cfg = self.cfg.clone();
        let prov_gen_arc = Arc::clone(&self.provisional_gen);
        let hint_reset_arc = Arc::clone(&self.hint_reset_gen);
        let expected_gen = if opts.is_provisional {
            Some(prov_gen_arc.load(Ordering::Acquire))
        } else {
            prov_gen_arc.fetch_add(1, Ordering::AcqRel);
            None
        };

        tokio::task::spawn_blocking(move || {
            let is_stale = || {
                expected_gen
                    .map(|g| prov_gen_arc.load(Ordering::Acquire) != g)
                    .unwrap_or(false)
            };
            if is_stale() {
                return Ok(TranscriptionResult {
                    text: String::new(),
                    detected_language: opts_owned.language.clone(),
                    tokens: Vec::new(),
                });
            }

            let mut guard = loaded_arc.lock();
            if is_stale() {
                return Ok(TranscriptionResult {
                    text: String::new(),
                    detected_language: opts_owned.language.clone(),
                    tokens: Vec::new(),
                });
            }
            let engine = match guard.as_mut() {
                Some(e) => e,
                None => {
                    let spec = asr_model_spec(&cfg);
                    ensure!(
                        is_asr_model_ready(&cfg),
                        "{} 公式モデルが未ダウンロードです。",
                        spec.display_name
                    );
                    guard.insert(load_cohere_metal(&dir)?)
                }
            };
            let cur_reset_gen = hint_reset_arc.load(Ordering::Acquire);
            if engine.last_hint_reset_gen != cur_reset_gen {
                engine.prefix_hint = None;
                engine.last_hint_reset_gen = cur_reset_gen;
            }
            let (text, tokens) =
                run_inference_with_timings(engine, &samples_owned, &opts_owned, &is_stale)?;
            Ok(TranscriptionResult {
                text,
                detected_language: opts_owned.language.clone(),
                tokens,
            })
        })
        .await?
    }

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> Result<TranscriptionResult> {
        let samples = decode_wav_to_f32(&wav_bytes)?;
        self.transcribe_samples(&samples, opts).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provisional_cancellation_advances_generation() {
        let provider = CohereMetalAsrProvider::new(&AsrConfig::default());
        let g0 = provider.provisional_generation();
        provider.cancel_provisional();
        assert_eq!(provider.provisional_generation(), g0 + 1);
    }
}
