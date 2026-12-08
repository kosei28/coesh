pub mod capture;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Encode 16 kHz mono `f32` samples (`-1.0..=1.0`) into a 16-bit PCM WAV byte buffer.
pub fn encode_wav_16k_mono(samples: &[f32]) -> anyhow::Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let pcm = (clamped * i16::MAX as f32).round() as i16;
            writer.write_sample(pcm)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

/// Root-mean-square energy of an audio slice.
pub fn slice_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Returns true if any 20 ms frame (320 samples at 16 kHz) meets or exceeds `threshold`.
pub fn slice_has_speech(samples: &[f32], threshold: f32) -> bool {
    samples
        .chunks(320)
        .any(|chunk| !chunk.is_empty() && slice_rms(chunk) >= threshold)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn encode_wav_16k_mono_header_clamping_and_roundtrip() {
        let input = [-2.0_f32, -1.0, 0.0, 0.5, 1.0, 2.5];
        let wav = encode_wav_16k_mono(&input).expect("encode wav");
        let mut reader = hound::WavReader::new(Cursor::new(&wav)).expect("read wav");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, TARGET_SAMPLE_RATE);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);

        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded.len(), input.len());
        assert_eq!(decoded[0], -32_767);
        assert_eq!(decoded[1], -32_767);
        assert_eq!(decoded[2], 0);
        assert!((decoded[3] as f32 / 32_767.0 - 0.5).abs() < 1e-4);
        assert_eq!(decoded[4], 32_767);
        assert_eq!(decoded[5], 32_767);
    }

    #[test]
    fn slice_rms_and_speech_detection_handle_edges() {
        assert_eq!(slice_rms(&[]), 0.0);
        assert!(!slice_has_speech(&[], 0.003));
        assert_eq!(slice_rms(&[0.0; 160]), 0.0);
        assert!(!slice_has_speech(&[0.001; 160], 0.003));
        assert!((slice_rms(&[0.5; 64]) - 0.5).abs() < 1e-6);
        assert!(slice_has_speech(&[0.01; 160], 0.003));
    }
}
