use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::{
    ChatMessage, EditRequest, EditResult, LlmProvider, StreamEvent, TokenCallback,
    build_edit_messages, clean_llm_replacement,
};
use anyhow::bail;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering;
use std::time::Duration;

/// OpenAI-compatible `/v1/chat/completions` streaming provider.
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

pub(crate) fn join_v1_endpoint(base: &str, path: &str) -> String {
    let base = base.trim_end_matches('/');
    let path = path.trim_start_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
    }
}

pub(crate) fn extract_sse_delta(line: &str) -> Option<SseEvent> {
    let data = line
        .trim()
        .strip_prefix("data:")?
        .strip_prefix(' ')
        .or_else(|| line.trim().strip_prefix("data:"))?;
    if data == "[DONE]" {
        return Some(SseEvent::Done);
    }
    if data.is_empty() {
        return None;
    }
    let parsed = serde_json::from_str::<SseChunk>(data).ok()?;
    let content = parsed.choices.into_iter().next()?.delta.content?;
    if content.is_empty() {
        None
    } else {
        Some(SseEvent::Content(content))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SseEvent {
    Content(String),
    Done,
}

#[derive(Debug, Serialize)]
struct ChatReq<'a> {
    model: &'a str,
    stream: bool,
    temperature: f32,
    messages: Vec<ChatMessage>,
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

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> anyhow::Result<EditResult> {
        let url = join_v1_endpoint(&self.endpoint, "chat/completions");
        let payload = ChatReq {
            model: &self.model,
            stream: true,
            temperature: req.temperature,
            messages: build_edit_messages(req),
        };

        let mut http_req = self.client.post(&url).json(&payload);
        if let Some(key) = &self.api_key {
            http_req = http_req.bearer_auth(key);
        }

        let resp = http_req.send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("LLM error ({status}): {body}");
        }

        let mut stream = resp.bytes_stream();
        // Buffer raw bytes until '\n' so multi-byte UTF-8 characters split across chunks decode intact.
        let mut raw_buf = Vec::<u8>::new();
        let mut full_text = String::new();
        let mut done = false;

        while let Some(chunk) = stream.next().await {
            if req.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            raw_buf.extend_from_slice(&chunk?);
            while let Some(nl) = raw_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes = raw_buf.drain(..=nl).collect::<Vec<u8>>();
                line_bytes.pop();
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                match extract_sse_delta(&line) {
                    Some(SseEvent::Done) => {
                        done = true;
                        break;
                    }
                    Some(SseEvent::Content(content)) => {
                        full_text.push_str(&content);
                        on_delta(StreamEvent::Delta(&content));
                    }
                    None => {}
                }
            }
            if done {
                break;
            }
        }

        if !done && !raw_buf.is_empty() {
            let line = String::from_utf8_lossy(&raw_buf);
            if let Some(SseEvent::Content(content)) = extract_sse_delta(&line) {
                full_text.push_str(&content);
                on_delta(StreamEvent::Delta(&content));
            }
        }

        Ok(EditResult {
            replacement_text: clean_llm_replacement(&full_text, &req.selected_text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_v1_endpoint_normalizes_slashes_and_v1_suffix() {
        assert_eq!(
            join_v1_endpoint("https://api.openai.com", "chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            join_v1_endpoint("https://api.openai.com/", "/models"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            join_v1_endpoint("http://localhost:8080/v1", "chat/completions"),
            "http://localhost:8080/v1/chat/completions"
        );
        assert_eq!(
            join_v1_endpoint("http://localhost:8080/v1/", "models"),
            "http://localhost:8080/v1/models"
        );
    }

    #[test]
    fn extract_sse_delta_parses_content_done_and_ignores_noise() {
        assert_eq!(
            extract_sse_delta(r#"data: {"choices":[{"delta":{"content":"こん"}}]}"#),
            Some(SseEvent::Content("こん".to_string()))
        );
        assert_eq!(
            extract_sse_delta(r#"data:{"choices":[{"delta":{"content":"にちは"}}]}"#),
            Some(SseEvent::Content("にちは".to_string()))
        );
        assert_eq!(extract_sse_delta("data: [DONE]"), Some(SseEvent::Done));
        assert_eq!(extract_sse_delta("data:[DONE]"), Some(SseEvent::Done));
        assert_eq!(extract_sse_delta(": keep-alive"), None);
        assert_eq!(extract_sse_delta("data: "), None);
        assert_eq!(
            extract_sse_delta(r#"data: {"choices":[{"delta":{"content":""}}]}"#),
            None
        );
        assert_eq!(extract_sse_delta("data: {not json"), None);
    }
}
