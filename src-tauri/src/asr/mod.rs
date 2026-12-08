pub mod embedded_cohere;
pub mod metal_runtime;
pub mod openai_compat;
pub mod streaming;
pub mod weight_pack;

use crate::audio::encode_wav_16k_mono;
use crate::config::AsrConfig;
use async_trait::async_trait;
use serde::Serialize;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize)]
pub struct ProviderHealth {
    pub ready: bool,
    pub provider: String,
    pub model: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub output_mode: String,
    pub is_provisional: bool,
}

/// A decoded text piece paired with its estimated audio timestamp (in ms relative to chunk start).
#[derive(Debug, Clone)]
pub struct TokenTiming {
    pub text: String,
    pub time_ms: u64,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub detected_language: Option<String>,
    /// Per-token audio timestamps extracted from decoder cross-attention (empty for remote APIs).
    pub tokens: Vec<TokenTiming>,
}

#[async_trait]
pub trait AsrProvider: Send + Sync {
    fn id(&self) -> &str;
    fn display_name(&self) -> &str;
    fn model_name(&self) -> &str;

    async fn health_check(&self) -> ProviderHealth;

    /// Optional warmup hook (e.g. preload embedded Metal graphs into memory).
    async fn preload(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Cooperatively abort any in-flight provisional live-preview transcription so a
    /// checkpoint commit or push-to-talk release never waits behind stale preview work.
    fn cancel_provisional(&self) {}

    /// Fire-and-forget tiny GPU compute burst on hotkey press to bring Apple GPU out of
    /// idle low-clock state before the first transcription runs.
    fn warmup_gpu(&self) {}

    /// Clear any cached prefix-verification hint when starting a new utterance/segment.
    fn reset_session_hint(&self) {}

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult>;

    /// Direct 16 kHz mono f32 entry point (embedded engines override to avoid WAV encode/decode).
    async fn transcribe_samples(
        &self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult> {
        let wav = encode_wav_16k_mono(samples)?;
        self.transcribe(wav, opts).await
    }
}

/// Factory that instantiates the configured ASR provider.
pub fn build_asr_provider(cfg: &AsrConfig) -> Arc<dyn AsrProvider> {
    match cfg.provider.as_str() {
        "embedded_cohere_nano"
        | "cohere_transcribe_2_nano"
        | "embedded_cohere"
        | "cohere_transcribe_2" => {
            Arc::new(embedded_cohere::EmbeddedCohereAsrProvider::new(cfg))
        }
        "openai_compatible" => Arc::new(openai_compat::OpenAiCompatAsrProvider::new(cfg)),
        other => {
            tracing::warn!("Unknown ASR provider '{other}', falling back to embedded_cohere_nano");
            Arc::new(embedded_cohere::EmbeddedCohereAsrProvider::new(cfg))
        }
    }
}

/// Join multiple transcribed segments cleanly without injecting stray spaces between CJK/Japanese characters,
/// while preserving word spaces between Latin/ASCII words.
pub fn join_transcript_segments(segments: &[String]) -> String {
    let mut out = String::new();
    for seg in segments {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !out.is_empty() && needs_space_between(&out, trimmed) {
            out.push(' ');
        }
        out.push_str(trimmed);
    }
    out
}

fn needs_space_between(left: &str, right: &str) -> bool {
    let Some(last_char) = left.chars().last() else {
        return false;
    };
    let Some(first_char) = right.chars().next() else {
        return false;
    };
    if last_char.is_whitespace() || first_char.is_whitespace() {
        return false;
    }
    if is_cjk_or_jp(last_char) || is_cjk_or_jp(first_char) {
        return false;
    }
    if matches!(
        first_char,
        '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '،' | '؛' | '؟' | '…' | '»' | '”' | '’'
    ) {
        return false;
    }
    true
}

fn is_cjk_or_jp(c: char) -> bool {
    matches!(
        c as u32,
        0x3000..=0x303F
        | 0x3040..=0x309F
        | 0x30A0..=0x30FF
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xFF00..=0xFFEF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_japanese_without_spaces_and_english_with_spaces() {
        assert_eq!(
            join_transcript_segments(&["こんにちは、".into(), "今日はいい天気ですね。".into()]),
            "こんにちは、今日はいい天気ですね。"
        );
        assert_eq!(
            join_transcript_segments(&["Hello".into(), "world".into(), "!".into()]),
            "Hello world!"
        );
        assert_eq!(
            join_transcript_segments(&["Rustで".into(), "アプリを作る".into()]),
            "Rustでアプリを作る"
        );
    }
}
