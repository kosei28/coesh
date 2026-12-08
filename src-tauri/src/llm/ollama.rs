use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::{
    build_edit_user_prompt, build_followup_user_prompt, clean_llm_replacement, EditRequest,
    EditResult, LlmProvider, StreamEvent, TokenCallback,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Local Ollama LLM provider — defaults to `gemma4:e4b` on `http://127.0.0.1:11434`.
pub struct OllamaLlmProvider {
    client: reqwest::Client,
    endpoint: String,
    model: String,
}

impl OllamaLlmProvider {
    pub fn new(cfg: &LlmConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            client,
            endpoint: cfg.endpoint.trim_end_matches('/').to_string(),
            model: cfg.model.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    models: Vec<OllamaTagModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagModel {
    name: String,
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    stream: bool,
    think: bool,
    messages: Vec<OllamaMessage>,
    options: OllamaOptions,
}

#[derive(Debug, Serialize)]
struct OllamaMessage {
    role: &'static str,
    content: String,
}

#[derive(Debug, Serialize)]
struct OllamaOptions {
    temperature: f32,
}

#[derive(Debug, Deserialize)]
struct OllamaStreamChunk {
    message: Option<OllamaChunkMessage>,
    done: Option<bool>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaChunkMessage {
    content: String,
}

#[async_trait]
impl LlmProvider for OllamaLlmProvider {
    fn id(&self) -> &str {
        "ollama"
    }

    fn display_name(&self) -> &str {
        "Ollama"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let url = format!("{}/api/tags", self.endpoint);
        match self
            .client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => match resp.json::<TagsResponse>().await {
                Ok(tags) => {
                    let has_model = tags.models.iter().any(|m| {
                        m.name == self.model
                            || m.name.starts_with(&format!("{}:", self.model))
                            || self.model == m.name.trim_end_matches(":latest")
                    });
                    if has_model {
                        ProviderHealth {
                            ready: true,
                            provider: self.display_name().to_string(),
                            model: self.model.clone(),
                            detail: "Ready".to_string(),
                        }
                    } else {
                        ProviderHealth {
                            ready: false,
                            provider: self.display_name().to_string(),
                            model: self.model.clone(),
                            detail: format!("Model not pulled. Run: ollama pull {}", self.model),
                        }
                    }
                }
                Err(_) => ProviderHealth {
                    ready: true,
                    provider: self.display_name().to_string(),
                    model: self.model.clone(),
                    detail: "Connected".to_string(),
                },
            },
            Ok(resp) => ProviderHealth {
                ready: false,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: format!("Ollama HTTP {}", resp.status()),
            },
            Err(_) => ProviderHealth {
                ready: false,
                provider: self.display_name().to_string(),
                model: self.model.clone(),
                detail: "Ollama not running (start Ollama app or `ollama serve`)".to_string(),
            },
        }
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult> {
        let url = format!("{}/api/chat", self.endpoint);
        let mut messages = vec![OllamaMessage {
            role: "system",
            content: req.system_prompt.clone(),
        }];
        if req.history.is_empty() {
            messages.push(OllamaMessage {
                role: "user",
                content: build_edit_user_prompt(
                    &req.selected_text,
                    &req.instruction,
                    req.context_before.as_deref(),
                    req.context_after.as_deref(),
                ),
            });
        } else {
            for (idx, turn) in req.history.iter().enumerate() {
                let user_msg = if idx == 0 {
                    build_edit_user_prompt(
                        &req.selected_text,
                        &turn.instruction,
                        req.context_before.as_deref(),
                        req.context_after.as_deref(),
                    )
                } else {
                    build_followup_user_prompt(&turn.instruction)
                };
                messages.push(OllamaMessage {
                    role: "user",
                    content: user_msg,
                });
                messages.push(OllamaMessage {
                    role: "assistant",
                    content: turn.result.clone(),
                });
            }
            messages.push(OllamaMessage {
                role: "user",
                content: build_followup_user_prompt(&req.instruction),
            });
        }

        let payload = OllamaChatRequest {
            model: &self.model,
            stream: true,
            think: req.reasoning,
            messages,
            options: OllamaOptions {
                temperature: req.temperature,
            },
        };

        let resp = self
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                anyhow::anyhow!(
                    "Ollama unreachable at {} (is Ollama running?): {e}",
                    self.endpoint
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama error ({status}): {body}");
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut full_text = String::new();

        while let Some(chunk_res) = stream.next().await {
            if req.cancel.load(Ordering::Acquire) {
                anyhow::bail!("Cancelled");
            }
            let chunk = chunk_res?;
            let text_piece = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text_piece);

            while let Some(nl_idx) = line_buf.find('\n') {
                let line = line_buf[..nl_idx].trim().to_string();
                line_buf.drain(..=nl_idx);
                if line.is_empty() {
                    continue;
                }
                if let Ok(parsed) = serde_json::from_str::<OllamaStreamChunk>(&line) {
                    if let Some(err) = parsed.error {
                        anyhow::bail!("Ollama stream error: {err}");
                    }
                    if let Some(msg) = parsed.message {
                        if !msg.content.is_empty() {
                            full_text.push_str(&msg.content);
                            on_delta(StreamEvent::Delta(&msg.content));
                        }
                    }
                    if parsed.done == Some(true) {
                        break;
                    }
                }
            }
        }

        Ok(EditResult {
            replacement_text: clean_llm_replacement(&full_text, &req.selected_text),
        })
    }
}
