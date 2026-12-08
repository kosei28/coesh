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

/// Native Anthropic Messages API provider (for easy cloud swapping via config).
pub struct AnthropicLlmProvider {
    client: reqwest::Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
}

impl AnthropicLlmProvider {
    pub fn new(cfg: &LlmConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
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

#[derive(Debug, Serialize)]
struct AnthropicReq<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    temperature: f32,
    system: &'a str,
    messages: Vec<AnthropicMsg>,
}

#[derive(Debug, Serialize)]
struct AnthropicMsg {
    role: &'static str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicEvent {
    #[serde(rename = "type")]
    kind: String,
    delta: Option<AnthropicDelta>,
}

#[derive(Debug, Deserialize)]
struct AnthropicDelta {
    text: Option<String>,
}

#[async_trait]
impl LlmProvider for AnthropicLlmProvider {
    fn id(&self) -> &str {
        "anthropic"
    }

    fn display_name(&self) -> &str {
        "Anthropic"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn health_check(&self) -> ProviderHealth {
        ProviderHealth {
            ready: self.api_key.as_deref().is_some_and(|k| !k.is_empty()),
            provider: self.display_name().to_string(),
            model: self.model.clone(),
            detail: if self.api_key.is_some() {
                "API key configured".to_string()
            } else {
                "Missing api_key in config.json".to_string()
            },
        }
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult> {
        let key = self
            .api_key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Missing Anthropic api_key in config.json"))?;

        let url = if self.endpoint.ends_with("/v1/messages") {
            self.endpoint.clone()
        } else {
            format!("{}/v1/messages", self.endpoint)
        };

        let mut messages = Vec::new();
        if req.history.is_empty() {
            messages.push(AnthropicMsg {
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
                messages.push(AnthropicMsg {
                    role: "user",
                    content: user_msg,
                });
                messages.push(AnthropicMsg {
                    role: "assistant",
                    content: turn.result.clone(),
                });
            }
            messages.push(AnthropicMsg {
                role: "user",
                content: build_followup_user_prompt(&req.instruction),
            });
        }
        let payload = AnthropicReq {
            model: &self.model,
            max_tokens: 4096,
            stream: true,
            temperature: req.temperature,
            system: &req.system_prompt,
            messages,
        };

        let resp = self
            .client
            .post(&url)
            .header("x-api-key", key)
            .header("anthropic-version", "2023-06-01")
            .json(&payload)
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API error ({status}): {body}");
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut full_text = String::new();

        while let Some(chunk_res) = stream.next().await {
            if req.cancel.load(Ordering::Acquire) {
                anyhow::bail!("Cancelled");
            }
            let chunk = chunk_res?;
            line_buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(nl_idx) = line_buf.find('\n') {
                let line = line_buf[..nl_idx].trim().to_string();
                line_buf.drain(..=nl_idx);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                if let Ok(ev) = serde_json::from_str::<AnthropicEvent>(data.trim()) {
                    if ev.kind == "content_block_delta" {
                        if let Some(txt) = ev.delta.and_then(|d| d.text) {
                            full_text.push_str(&txt);
                            on_delta(StreamEvent::Delta(&txt));
                        }
                    }
                }
            }
        }

        Ok(EditResult {
            replacement_text: clean_llm_replacement(&full_text, &req.selected_text),
        })
    }
}
