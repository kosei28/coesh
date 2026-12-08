#[cfg(target_os = "macos")]
pub mod cohere;
pub mod openai_compat;
pub mod streaming;

use crate::audio::encode_wav_16k_mono;
use crate::config::AsrConfig;
use crate::models::uses_embedded_asr;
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

/// A decoded text piece paired with its estimated audio timestamp (ms relative to chunk start).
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

    async fn preload(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Cooperatively abort any in-flight provisional live-preview transcription.
    fn cancel_provisional(&self) {}

    /// Fire-and-forget GPU compute burst on hotkey press to wake idle GPU clocks.
    fn warmup_gpu(&self) {}

    /// Clear any cached prefix-verification hint when starting a new utterance/segment.
    fn reset_session_hint(&self) {}

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult>;

    /// Direct 16 kHz mono f32 entry point (embedded engines override to avoid WAV round-trip).
    async fn transcribe_samples(
        &self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> anyhow::Result<TranscriptionResult> {
        let wav = encode_wav_16k_mono(samples)?;
        self.transcribe(wav, opts).await
    }
}

pub fn build_asr_provider(cfg: &AsrConfig) -> Arc<dyn AsrProvider> {
    if cfg.provider == "openai_compatible" {
        return Arc::new(openai_compat::OpenAiCompatAsrProvider::new(cfg));
    }
    if !uses_embedded_asr(cfg) {
        tracing::warn!(
            provider = %cfg.provider,
            "Unknown ASR provider, falling back to embedded Cohere Metal 4"
        );
    }
    #[cfg(target_os = "macos")]
    {
        Arc::new(cohere::CohereMetalAsrProvider::new(cfg))
    }
    #[cfg(not(target_os = "macos"))]
    {
        tracing::warn!("Embedded Metal 4 ASR requires macOS, falling back to openai_compatible");
        Arc::new(openai_compat::OpenAiCompatAsrProvider::new(cfg))
    }
}

/// Join transcribed segments without injecting stray spaces between CJK/Japanese characters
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
    fn join_transcript_segments_handles_cjk_latin_punctuation_and_blanks() {
        assert_eq!(join_transcript_segments(&[]), "");
        assert_eq!(
            join_transcript_segments(&["  ".into(), "こんにちは。".into(), "今日は晴れです。".into()]),
            "こんにちは。今日は晴れです。"
        );
        assert_eq!(
            join_transcript_segments(&["Hello".into(), "world".into(), "!".into()]),
            "Hello world!"
        );
        assert_eq!(
            join_transcript_segments(&["Apple".into(), "シリコン".into(), "M4".into()]),
            "AppleシリコンM4"
        );
    }
}
