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

/// OpenAI-compatible `/v1/chat/completions` streaming provider.
/// Works with `llama-server`, `mlx_lm.server`, LM Studio, OpenAI, Gemini OpenAI-compat, etc.
pub struct OpenAiCompatLlmProvider {
    client: reqwest::Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
}

impl OpenAiCompatLlmProvider {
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
struct ChatReq<'a> {
    model: &'a str,
    stream: bool,
    temperature: f32,
    messages: Vec<ChatMsg>,
}

#[derive(Debug, Serialize)]
struct ChatMsg {
    role: &'static str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct SseChunk {
    choices: Vec<SseChoice>,
}

#[derive(Debug, Deserialize)]
struct SseChoice {
    delta: SseDelta,
}

#[derive(Debug, Deserialize)]
struct SseDelta {
    content: Option<String>,
}

#[async_trait]
impl LlmProvider for OpenAiCompatLlmProvider {
    fn id(&self) -> &str {
        "openai_compatible"
    }

    fn display_name(&self) -> &str {
        "OpenAI-Compatible LLM"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let url = if self.endpoint.ends_with("/v1") {
            format!("{}/models", self.endpoint)
        } else {
            format!("{}/v1/models", self.endpoint)
        };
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

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult> {
        let url = if self.endpoint.ends_with("/v1/chat/completions") {
            self.endpoint.clone()
        } else if self.endpoint.ends_with("/v1") {
            format!("{}/chat/completions", self.endpoint)
        } else {
            format!("{}/v1/chat/completions", self.endpoint)
        };

        let mut messages = vec![ChatMsg {
            role: "system",
            content: req.system_prompt.clone(),
        }];
        if req.history.is_empty() {
            messages.push(ChatMsg {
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
                messages.push(ChatMsg {
                    role: "user",
                    content: user_msg,
                });
                messages.push(ChatMsg {
                    role: "assistant",
                    content: turn.result.clone(),
                });
            }
            messages.push(ChatMsg {
                role: "user",
                content: build_followup_user_prompt(&req.instruction),
            });
        }
        let payload = ChatReq {
            model: &self.model,
            stream: true,
            temperature: req.temperature,
            messages,
        };

        let mut http_req = self.client.post(&url).json(&payload);
        if let Some(key) = &self.api_key {
            http_req = http_req.bearer_auth(key);
        }

        let resp = http_req.send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("LLM error ({status}): {body}");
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
                let data = data.trim();
                if data == "[DONE]" || data.is_empty() {
                    continue;
                }
                if let Ok(parsed) = serde_json::from_str::<SseChunk>(data) {
                    if let Some(content) = parsed
                        .choices
                        .first()
                        .and_then(|c| c.delta.content.as_deref())
                    {
                        if !content.is_empty() {
                            full_text.push_str(content);
                            on_delta(StreamEvent::Delta(content));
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
