use crate::asr::{AsrProvider, ProviderHealth, TranscribeOptions, TranscriptionResult};
use crate::config::AsrConfig;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use std::time::Duration;

/// Generic OpenAI-compatible `/v1/audio/transcriptions` ASR provider.
/// Works seamlessly with `second-state/cohere_transcribe_rs`, `whisper.cpp` server,
/// `mlx-audio` server, OpenAI Whisper/GPT-4o-transcribe, Groq Whisper, etc.
pub struct OpenAiCompatAsrProvider {
    client: reqwest::Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
}

impl OpenAiCompatAsrProvider {
    pub fn new(cfg: &AsrConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            client,
            endpoint: cfg.endpoint.trim_end_matches('/').to_string(),
            model: cfg.model.clone(),
            api_key: cfg.api_key.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiTranscriptionResp {
    text: String,
    language: Option<String>,
}

#[async_trait]
impl AsrProvider for OpenAiCompatAsrProvider {
    fn id(&self) -> &str {
        "openai_compatible"
    }

    fn display_name(&self) -> &str {
        "OpenAI-Compatible ASR"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let url = format!("{}/v1/models", self.endpoint);
        let mut req = self.client.get(&url).timeout(Duration::from_secs(3));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => ProviderHealth {
                ready: true,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: "Connected".to_string(),
            },
            Ok(resp) => ProviderHealth {
                ready: true,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: format!("Reachable (HTTP {})", resp.status()),
            },
            Err(err) => ProviderHealth {
                ready: false,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: format!("Unreachable: {err}"),
            },
        }
    }

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult> {
        let url = if self.endpoint.ends_with("/v1/audio/transcriptions") {
            self.endpoint.clone()
        } else if self.endpoint.ends_with("/v1") {
            format!("{}/audio/transcriptions", self.endpoint)
        } else {
            format!("{}/v1/audio/transcriptions", self.endpoint)
        };

        let file_part = Part::bytes(wav_bytes)
            .file_name("chunk.wav")
            .mime_str("audio/wav")?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.model.clone());

        if let Some(lang) = &opts.language {
            if !lang.trim().is_empty() {
                form = form.text("language", lang.clone());
            }
        }

        let mut req = self.client.post(&url).multipart(form);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("OpenAI-compatible ASR error ({status}): {body}");
        }

        let parsed: OpenAiTranscriptionResp = resp.json().await?;
        Ok(TranscriptionResult {
            text: parsed.text.trim().to_string(),
            detected_language: parsed.language,
            tokens: Vec::new(),
        })
    }
}
