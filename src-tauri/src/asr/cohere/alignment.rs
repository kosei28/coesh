//! Prompt construction, WAV decoding, and cross-attention token timestamp alignment.

use crate::asr::{TokenTiming, TranscribeOptions};
use anyhow::{Context, Result};
use tokenizers::Tokenizer;

/// Compute monotonic per-token timestamps (ms) and peak confidences from raw cross-attention
/// `(peak_frame, peak_weight)` records laid out as `[pos][layer][head]`.
pub(crate) fn compute_token_timestamps(
    align_raw: &[[f32; 2]],
    prompt_len: usize,
    n_tokens: usize,
    num_layers: usize,
    num_heads: usize,
    t3: usize,
    audio_ms: u64,
) -> (Vec<u64>, Vec<f32>) {
    if n_tokens == 0 || num_layers == 0 || num_heads == 0 {
        return (Vec::new(), Vec::new());
    }

    let per_tok = num_layers * num_heads;
    let max_pos = align_raw.len() / per_tok;
    // Upper decoder layers directly attend to the next predicted token.
    let start_layer = num_layers / 2;
    let max_frame = t3.saturating_sub(1) as f32;

    let mut raw_frames: Vec<(f32, f32)> = Vec::with_capacity(n_tokens);
    let mut candidates: Vec<(f32, f32)> = Vec::with_capacity(per_tok);

    for i in 0..n_tokens {
        let tok_pos = prompt_len.saturating_sub(1) + i;
        if tok_pos >= max_pos {
            raw_frames.push((max_frame, 0.0));
            continue;
        }
        let slice = &align_raw[tok_pos * per_tok..(tok_pos + 1) * per_tok];
        let upper_slice = &slice[start_layer * num_heads..];
        candidates.clear();
        for &[frame, weight] in upper_slice {
            if frame.is_finite() && weight.is_finite() && weight >= 0.08 {
                candidates.push((frame.clamp(0.0, max_frame), weight));
            }
        }
        if candidates.is_empty() {
            for &[frame, weight] in slice {
                if frame.is_finite() && weight.is_finite() && weight > 0.0 {
                    candidates.push((frame.clamp(0.0, max_frame), weight));
                }
            }
        }

        // Drop attention-sink frame 0/1 when enough confident heads point further into the clip.
        let non_sink_weight: f32 = candidates
            .iter()
            .filter(|&&(f, _)| f >= 2.0)
            .map(|&(_, w)| w)
            .sum();
        let total_weight: f32 = candidates.iter().map(|&(_, w)| w).sum();
        if i > 0 && non_sink_weight >= total_weight * 0.35 {
            candidates.retain(|&(f, _)| f >= 2.0);
        }

        if candidates.is_empty() {
            let fallback = raw_frames.last().map(|&(f, _)| f).unwrap_or(0.0);
            raw_frames.push((fallback, 0.0));
            continue;
        }

        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let sum_w: f32 = candidates.iter().map(|&(_, w)| w).sum();
        let half_w = sum_w * 0.5;
        let mut acc = 0.0f32;
        let mut med = candidates[candidates.len() / 2].0;
        let mut max_w = 0.0f32;
        for &(f, w) in &candidates {
            if w > max_w {
                max_w = w;
            }
            acc += w;
            if acc >= half_w {
                med = f;
                break;
            }
        }
        raw_frames.push((med, max_w));
    }

    // 3-point median filter removes single-token punctuation jumps, followed by monotonic clamping.
    let n = raw_frames.len();
    let mut smooth_ms = Vec::with_capacity(n);
    let mut confidences = Vec::with_capacity(n);
    let mut prev_ms = 0u64;
    for i in 0..n {
        let f = if n >= 3 && i > 0 && i + 1 < n {
            let mut tri = [raw_frames[i - 1].0, raw_frames[i].0, raw_frames[i + 1].0];
            tri.sort_by(|a, b| a.total_cmp(b));
            tri[1]
        } else {
            raw_frames[i].0
        };
        // 1 encoder frame = 8 * HOP_SIZE (1280 samples) = 80 ms at 16 kHz.
        let ms = ((f * 80.0).round() as u64).min(audio_ms);
        let mono = ms.max(prev_ms);
        prev_ms = mono;
        smooth_ms.push(mono);
        confidences.push(raw_frames[i].1);
    }

    (smooth_ms, confidences)
}

/// Decode generated token IDs and pair each UTF-8 text piece with its monotonic audio timestamp.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_token_timings(
    tokenizer: &Tokenizer,
    align_raw: &[[f32; 2]],
    num_layers: usize,
    num_heads: usize,
    prompt_len: usize,
    generated: &[u32],
    t3: usize,
    audio_ms: u64,
) -> Result<(String, Vec<TokenTiming>)> {
    if generated.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let decoded_raw = tokenizer
        .decode(generated, true)
        .map_err(|e| anyhow::anyhow!("Tokenizer decode failed: {e}"))?;
    let trimmed = decoded_raw.trim().to_string();
    if trimmed.is_empty() {
        return Ok((String::new(), Vec::new()));
    }

    let (smooth_ms, confidences) = compute_token_timestamps(
        align_raw,
        prompt_len,
        generated.len(),
        num_layers,
        num_heads,
        t3,
        audio_ms,
    );

    let n = generated.len();
    let mut timings = Vec::with_capacity(n);
    let mut prev_decoded = String::new();
    for i in 0..n {
        let cur = tokenizer.decode(&generated[..=i], true).unwrap_or_default();
        if cur.ends_with('\u{FFFD}') {
            continue;
        }
        let cur_t = cur.trim_start();
        if cur_t.len() > prev_decoded.len() && cur_t.starts_with(&prev_decoded) {
            let piece = cur_t[prev_decoded.len()..].to_string();
            if !piece.is_empty() {
                timings.push(TokenTiming {
                    text: piece,
                    time_ms: smooth_ms[i],
                    confidence: confidences[i],
                });
                prev_decoded = cur_t.to_string();
            }
        }
    }

    while let Some(last) = timings.last_mut() {
        let trimmed_end = last.text.trim_end().to_string();
        if trimmed_end.is_empty() {
            timings.pop();
        } else {
            last.text = trimmed_end;
            break;
        }
    }

    let joined: String = timings.iter().map(|t| t.text.as_str()).collect();
    if joined != trimmed {
        timings.clear();
        timings.push(TokenTiming {
            text: trimmed.clone(),
            time_ms: smooth_ms.last().copied().unwrap_or(audio_ms),
            confidence: confidences.last().copied().unwrap_or(0.0),
        });
    }

    Ok((trimmed, timings))
}

pub(crate) fn build_prompt_ids(tokenizer: &Tokenizer, opts: &TranscribeOptions) -> Result<Vec<u32>> {
    let mode_tok = if opts.output_mode == "verbatim" {
        "<|verbatim|>"
    } else {
        "<|clean|>"
    };
    let lang_tok = match opts.language.as_deref().map(str::trim) {
        Some(l) if !l.is_empty() => format!("<|{l}|>"),
        _ => "<|unklang|>".to_string(),
    };

    let fixed_tokens = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        mode_tok,
    ];
    let mut ids = Vec::with_capacity(fixed_tokens.len() + 1);
    for tok in fixed_tokens {
        let id = tokenizer
            .token_to_id(tok)
            .with_context(|| format!("Token '{tok}' not found in tokenizer.json"))?;
        ids.push(id);
    }
    let lang_id = tokenizer
        .token_to_id(&lang_tok)
        .or_else(|| tokenizer.token_to_id("<|unklang|>"))
        .with_context(|| format!("Language token '{lang_tok}' not found in tokenizer.json"))?;
    ids.push(lang_id);
    Ok(ids)
}

pub(crate) fn decode_wav_to_f32(wav_bytes: &[u8]) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::new(std::io::Cursor::new(wav_bytes))?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::encode_wav_16k_mono;

    #[test]
    fn compute_token_timestamps_uses_upper_layers_drops_sinks_and_smooths_spikes() {
        let num_layers = 4;
        let num_heads = 2;
        let per_tok = num_layers * num_heads;
        let prompt_len = 2; // first generated token reads pos = 1
        let n_tokens = 3;
        // Layout: [pos][layer][head]; 4 positions total (0..4).
        let mut align_raw = vec![[0.0f32, 0.0f32]; (prompt_len - 1 + n_tokens) * per_tok];

        let mut set_pos = |pos: usize, lower_f: f32, upper_entries: &[[f32; 2]]| {
            let base = pos * per_tok;
            for l in 0..(num_layers / 2) {
                for h in 0..num_heads {
                    align_raw[base + l * num_heads + h] = [lower_f, 0.9];
                }
            }
            for (idx, &entry) in upper_entries.iter().enumerate() {
                align_raw[base + (num_layers / 2) * num_heads + idx] = entry;
            }
        };

        // Token 0 (pos 1): upper layers attend to frame 5 (400 ms); lower layers ignored.
        set_pos(1, 50.0, &[[5.0, 0.8], [5.0, 0.7], [5.0, 0.6], [5.0, 0.5]]);
        // Token 1 (pos 2): attention sink at frame 0 (0.3) + spike at frame 40 (0.8) -> 3-point median smooths!
        set_pos(2, 0.0, &[[0.0, 0.3], [40.0, 0.8], [40.0, 0.8], [40.0, 0.8]]);
        // Token 2 (pos 3): upper layers attend to frame 10 (800 ms), clamped to audio_ms = 750 ms.
        set_pos(3, 0.0, &[[0.0, 0.2], [10.0, 0.9], [10.0, 0.9], [10.0, 0.9]]);

        let (ms, conf) =
            compute_token_timestamps(&align_raw, prompt_len, n_tokens, num_layers, num_heads, 60, 750);
        assert_eq!(ms.len(), 3);
        assert_eq!(conf.len(), 3);
        assert_eq!(ms[0], 400);
        // Median of [5, 40, 10] = 10 -> 800ms clamped to audio_ms=750ms!
        assert_eq!(ms[1], 750);
        assert_eq!(ms[2], 750);
        assert!(ms.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn compute_token_timestamps_handles_empty_inputs() {
        let (ms, conf) = compute_token_timestamps(&[], 1, 0, 4, 4, 10, 1000);
        assert!(ms.is_empty());
        assert!(conf.is_empty());
    }

    #[test]
    fn decode_wav_to_f32_roundtrips_int16_and_float_wavs() {
        let input = [0.0f32, 0.5, -0.5, 0.25];
        let wav = encode_wav_16k_mono(&input).unwrap();
        let decoded = decode_wav_to_f32(&wav).unwrap();
        assert_eq!(decoded.len(), input.len());
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "expected {a}, got {b}");
        }

        // Float32 WAV path
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for &s in &input {
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        let decoded_f32 = decode_wav_to_f32(cursor.get_ref()).unwrap();
        assert_eq!(decoded_f32, input);
    }

    fn synthetic_cohere_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "▁": 0,
                    "<|startofcontext|>": 1,
                    "<|startoftranscript|>": 2,
                    "<|pnc|>": 3,
                    "<|clean|>": 4,
                    "<|verbatim|>": 5,
                    "<|unklang|>": 6,
                    "<|ja|>": 7,
                    "こんにちは": 8,
                    "。": 9
                },
                "unk_token": "<|unklang|>"
            },
            "decoder": { "type": "Fuse" }
        }"#;
        Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
    }

    #[test]
    fn build_prompt_ids_handles_modes_known_lang_and_unklang_fallback() {
        let tok = synthetic_cohere_tokenizer();

        let opts_ja = TranscribeOptions {
            language: Some("ja".to_string()),
            output_mode: "clean".to_string(),
            is_provisional: false,
        };
        assert_eq!(build_prompt_ids(&tok, &opts_ja).unwrap(), vec![0, 1, 2, 3, 4, 7]);

        let opts_unknown = TranscribeOptions {
            language: Some("xx".to_string()),
            output_mode: "verbatim".to_string(),
            is_provisional: true,
        };
        assert_eq!(
            build_prompt_ids(&tok, &opts_unknown).unwrap(),
            vec![0, 1, 2, 3, 5, 6]
        );
    }

    #[test]
    fn extract_token_timings_pairs_decoded_pieces_with_timestamps() {
        let tok = synthetic_cohere_tokenizer();
        // 2 layers, 1 head -> per_tok = 2; prompt_len = 2, generated = [8, 9] -> pos 1 and 2
        let align_raw = vec![
            [0.0, 0.0], [0.0, 0.0], // pos 0
            [0.0, 0.1], [5.0, 0.9], // pos 1 -> frame 5 = 400ms
            [0.0, 0.1], [10.0, 0.9], // pos 2 -> frame 10 = 800ms
        ];
        let (text, timings) =
            extract_token_timings(&tok, &align_raw, 2, 1, 2, &[8, 9], 20, 1_000).unwrap();
        assert_eq!(text, "こんにちは。");
        assert_eq!(timings.len(), 2);
        assert_eq!(timings[0].text, "こんにちは");
        assert_eq!(timings[0].time_ms, 400);
        assert_eq!(timings[1].text, "。");
        assert_eq!(timings[1].time_ms, 800);
    }
}
