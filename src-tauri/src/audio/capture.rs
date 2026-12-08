use crate::audio::TARGET_SAMPLE_RATE;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use tokio::sync::mpsc;
use tracing::{error, info};

/// Manages an active CoreAudio microphone capture session, resampling input
/// in real time to 16 kHz mono `f32` chunks.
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

        let err_fn = |err| {
            error!("Audio input stream error: {err}");
        };

        let stream = match sample_format {
            SampleFormat::F32 => {
                let mut resampler = LinearResampler::new(input_rate, TARGET_SAMPLE_RATE);
                device.build_input_stream(
                    stream_config,
                    move |data: &[f32], _| {
                        let mono = downmix_to_mono_f32(data, channels);
                        let resampled = resampler.process(&mono);
                        if !resampled.is_empty() {
                            let _ = tx.send(resampled);
                        }
                    },
                    err_fn,
                    None,
                )?
            }
            SampleFormat::I16 => {
                let mut resampler = LinearResampler::new(input_rate, TARGET_SAMPLE_RATE);
                device.build_input_stream(
                    stream_config,
                    move |data: &[i16], _| {
                        let mono = downmix_to_mono_i16(data, channels);
                        let resampled = resampler.process(&mono);
                        if !resampled.is_empty() {
                            let _ = tx.send(resampled);
                        }
                    },
                    err_fn,
                    None,
                )?
            }
            SampleFormat::U16 => {
                let mut resampler = LinearResampler::new(input_rate, TARGET_SAMPLE_RATE);
                device.build_input_stream(
                    stream_config,
                    move |data: &[u16], _| {
                        let mono = downmix_to_mono_u16(data, channels);
                        let resampled = resampler.process(&mono);
                        if !resampled.is_empty() {
                            let _ = tx.send(resampled);
                        }
                    },
                    err_fn,
                    None,
                )?
            }
            other => anyhow::bail!("Unsupported input sample format: {other:?}"),
        };

        stream.play().context("Failed to start microphone stream")?;
        Ok(Self { _stream: stream })
    }
}

fn downmix_to_mono_f32(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    let inv = 1.0 / channels as f32;
    for chunk in interleaved.chunks_exact(channels) {
        let sum: f32 = chunk.iter().copied().sum();
        out.push(sum * inv);
    }
    out
}

fn downmix_to_mono_i16(interleaved: &[i16], channels: usize) -> Vec<f32> {
    let scale = 1.0 / 32768.0_f32;
    if channels <= 1 {
        return interleaved.iter().map(|&s| s as f32 * scale).collect();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    let inv = scale / channels as f32;
    for chunk in interleaved.chunks_exact(channels) {
        let sum: f32 = chunk.iter().map(|&s| s as f32).sum();
        out.push(sum * inv);
    }
    out
}

fn downmix_to_mono_u16(interleaved: &[u16], channels: usize) -> Vec<f32> {
    let to_f32 = |s: u16| (s as f32 - 32768.0) / 32768.0;
    if channels <= 1 {
        return interleaved.iter().map(|&s| to_f32(s)).collect();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    let inv = 1.0 / channels as f32;
    for chunk in interleaved.chunks_exact(channels) {
        let sum: f32 = chunk.iter().map(|&s| to_f32(s)).sum();
        out.push(sum * inv);
    }
    out
}

/// Lightweight streaming linear resampler for real-time speech downsampling (e.g. 48k -> 16k).
struct LinearResampler {
    ratio: f64,
    phase: f64,
    last_sample: f32,
    has_last: bool,
}

impl LinearResampler {
    fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            ratio: in_rate as f64 / out_rate as f64,
            phase: 0.0,
            last_sample: 0.0,
            has_last: false,
        }
    }

    fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if (self.ratio - 1.0).abs() < 1e-6 {
            return input.to_vec();
        }

        let estimated = ((input.len() as f64) / self.ratio).ceil() as usize + 2;
        let mut out = Vec::with_capacity(estimated);

        let prev = if self.has_last {
            self.last_sample
        } else {
            input[0]
        };

        // Virtual slice where index -1 is `prev`, 0..input.len() is `input`.
        while self.phase < input.len() as f64 {
            let idx = self.phase.floor() as isize;
            let frac = (self.phase - idx as f64) as f32;

            let s0 = if idx < 0 { prev } else { input[idx as usize] };
            let s1 = if idx + 1 < 0 {
                prev
            } else if ((idx + 1) as usize) < input.len() {
                input[(idx + 1) as usize]
            } else {
                *input.last().unwrap()
            };

            out.push(s0 + (s1 - s0) * frac);
            self.phase += self.ratio;
        }

        self.phase -= input.len() as f64;
        self.last_sample = *input.last().unwrap();
        self.has_last = true;
        out
    }
}
