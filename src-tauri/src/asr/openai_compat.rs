use crate::asr::{AsrProvider, ProviderHealth, TranscribeOptions, TranscriptionResult};
use crate::config::AsrConfig;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use std::time::Duration;

/// Generic OpenAI-compatible `/v1/audio/transcriptions` ASR provider.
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

fn join_v1_endpoint(base: &str, path: &str) -> String {
    let base = base.trim_end_matches('/');
    let path = path.trim_start_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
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
        if self.endpoint.trim().is_empty() || self.model.trim().is_empty() {
            return ProviderHealth {
                ready: false,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: "Endpoint or model not configured".to_string(),
            };
        }
        let url = join_v1_endpoint(&self.endpoint, "models");
        let mut req = self.client.get(&url).timeout(Duration::from_secs(3));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let (ready, detail) = match req.send().await {
            Ok(resp) if resp.status().is_success() => (true, "Connected".to_string()),
            Ok(resp) => (true, format!("Reachable (HTTP {})", resp.status())),
            Err(err) => (false, format!("Unreachable: {err}")),
        };
        ProviderHealth {
            ready,
            provider: self.display_name().to_string(),
            model: self.model.clone(),
            detail,
        }
    }

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult> {
        let url = join_v1_endpoint(&self.endpoint, "audio/transcriptions");

        let file_part = Part::bytes(wav_bytes)
            .file_name("chunk.wav")
            .mime_str("audio/wav")?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.model.clone());

        if let Some(lang) = &opts.language
            && !lang.trim().is_empty()
        {
            form = form.text("language", lang.clone());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_v1_endpoint_handles_trailing_slash_and_existing_v1() {
        assert_eq!(
            join_v1_endpoint("https://api.openai.com", "audio/transcriptions"),
            "https://api.openai.com/v1/audio/transcriptions"
        );
        assert_eq!(
            join_v1_endpoint("http://localhost:8000/v1/", "/models"),
            "http://localhost:8000/v1/models"
        );
    }
}
