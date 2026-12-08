use crate::audio::TARGET_SAMPLE_RATE;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use tokio::sync::mpsc;
use tracing::{error, info};

/// Manages an active microphone capture session, resampling input in real time to 16 kHz mono `f32`.
pub struct AudioCapture {
    _stream: Stream,
}

impl AudioCapture {
    pub fn start(tx: mpsc::UnboundedSender<Vec<f32>>) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No default microphone input device found")?;

        let supported = device
            .default_input_config()
            .context("Failed to query default input device config")?;

        let input_rate = supported.sample_rate();
        let channels = supported.channels() as usize;
        let sample_format = supported.sample_format();
        let stream_config: StreamConfig = supported.into();

        info!(
            device = ?device.description().ok(),
            input_rate,
            channels,
            ?sample_format,
            "Starting microphone capture"
        );

        let stream = match sample_format {
            SampleFormat::F32 => {
                build_input_stream::<f32, _>(&device, stream_config, input_rate, channels, tx, |s| s)?
            }
            SampleFormat::I16 => build_input_stream::<i16, _>(
                &device,
                stream_config,
                input_rate,
                channels,
                tx,
                |s| s as f32 / 32768.0,
            )?,
            SampleFormat::U16 => build_input_stream::<u16, _>(
                &device,
                stream_config,
                input_rate,
                channels,
                tx,
                |s| (s as f32 - 32768.0) / 32768.0,
            )?,
            other => anyhow::bail!("Unsupported input sample format: {other:?}"),
        };

        stream.play().context("Failed to start microphone stream")?;
        Ok(Self { _stream: stream })
    }
}

fn build_input_stream<T, F>(
    device: &cpal::Device,
    stream_config: StreamConfig,
    input_rate: u32,
    channels: usize,
    tx: mpsc::UnboundedSender<Vec<f32>>,
    to_f32: F,
) -> Result<Stream>
where
    T: cpal::SizedSample + Copy,
    F: Fn(T) -> f32 + Send + 'static,
{
    let mut resampler = LinearResampler::new(input_rate, TARGET_SAMPLE_RATE);
    let stream = device.build_input_stream(
        stream_config,
        move |data: &[T], _| {
            let mono = downmix_to_mono(data, channels, &to_f32);
            let resampled = resampler.process(&mono);
            if !resampled.is_empty() {
                let _ = tx.send(resampled);
            }
        },
        |err| error!("Audio input stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

pub(crate) fn downmix_to_mono<T: Copy>(
    interleaved: &[T],
    channels: usize,
    to_f32: impl Fn(T) -> f32,
) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.iter().copied().map(to_f32).collect();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    let inv = 1.0 / channels as f32;
    for chunk in interleaved.chunks_exact(channels) {
        let sum: f32 = chunk.iter().copied().map(&to_f32).sum();
        out.push(sum * inv);
    }
    out
}

/// Streaming linear resampler for real-time speech downsampling (e.g. 48 kHz -> 16 kHz).
pub(crate) struct LinearResampler {
    ratio: f64,
    phase: f64,
    last_sample: f32,
    has_last: bool,
}

impl LinearResampler {
    pub(crate) fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            ratio: in_rate as f64 / out_rate as f64,
            phase: 0.0,
            last_sample: 0.0,
            has_last: false,
        }
    }

    pub(crate) fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if (self.ratio - 1.0).abs() < 1e-6 {
            self.last_sample = *input.last().unwrap();
            self.has_last = true;
            return input.to_vec();
        }

        let estimated = ((input.len() as f64) / self.ratio).ceil() as usize + 2;
        let mut out = Vec::with_capacity(estimated);

        let prev = if self.has_last {
            self.last_sample
        } else {
            input[0]
        };

        // Virtual index -1 holds `prev`, 0..input.len() holds `input`.
        // Stop before the final sample so fractional positions in `[len-1, len)` wait for the
        // next chunk and interpolate cleanly across chunk boundaries (`idx = -1`, `idx + 1 = 0`).
        let limit = (input.len() - 1) as f64;
        while self.phase < limit {
            let idx = self.phase.floor() as isize;
            let frac = (self.phase - idx as f64) as f32;

            let s0 = if idx < 0 { prev } else { input[idx as usize] };
            let s1 = input[(idx + 1) as usize];

            out.push(s0 + (s1 - s0) * frac);
            self.phase += self.ratio;
        }

        self.phase -= input.len() as f64;
        self.last_sample = *input.last().unwrap();
        self.has_last = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_to_mono_averages_channels() {
        assert_eq!(
            downmix_to_mono(&[0.2_f32, -0.4, 0.8], 1, |s| s),
            vec![0.2, -0.4, 0.8]
        );
        assert_eq!(
            downmix_to_mono(&[1.0_f32, 0.0, 0.5, 0.5], 2, |s| s),
            vec![0.5, 0.5]
        );

        let out = downmix_to_mono(&[i16::MAX, 0, -32768, 0], 2, |s| s as f32 / 32768.0);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.5).abs() < 1e-3);
        assert!((out[1] + 0.5).abs() < 1e-3);
    }

    #[test]
    fn linear_resampler_handles_passthrough_decimation_and_chunk_continuity() {
        // 1:1 passthrough
        let mut r1 = LinearResampler::new(16_000, 16_000);
        assert_eq!(r1.process(&[0.1, 0.2, 0.3]), vec![0.1, 0.2, 0.3]);

        // 48 kHz -> 16 kHz exact 3:1 ratio on a linear ramp
        let mut r48 = LinearResampler::new(48_000, 16_000);
        let ramp: Vec<f32> = (0..300).map(|i| i as f32 / 300.0).collect();
        let out_full = r48.process(&ramp);
        assert_eq!(out_full.len(), 100);
        assert!((out_full[0] - 0.0).abs() < 1e-6);
        assert!((out_full[50] - 150.0 / 300.0).abs() < 1e-5);

        // 44.1 kHz -> 16 kHz: chunked processing preserves phase continuity vs single-shot
        let sig: Vec<f32> = (0..4410)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin())
            .collect();
        let mut r_single = LinearResampler::new(44_100, 16_000);
        let y_single = r_single.process(&sig);

        let mut r_chunked = LinearResampler::new(44_100, 16_000);
        let mut y_chunked = Vec::new();
        for chunk in sig.chunks(512) {
            y_chunked.extend(r_chunked.process(chunk));
        }
        assert_eq!(y_single.len(), y_chunked.len());
        let max_err = y_single
            .iter()
            .zip(&y_chunked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "Phase discontinuity across chunks: max_err={max_err}");
    }
}
