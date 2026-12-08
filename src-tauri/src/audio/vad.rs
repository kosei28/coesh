use crate::audio::TARGET_SAMPLE_RATE;
use crate::config::VadConfig;

/// 20ms frame at 16 kHz = 320 samples.
const FRAME_MS: u64 = 20;
const FRAME_SAMPLES: usize = (TARGET_SAMPLE_RATE as u64 * FRAME_MS / 1000) as usize;
/// Sliding energy window (5 frames = 100ms) for finding the quietest valley when splitting.
const ENERGY_WINDOW_FRAMES: usize = 5;
/// Brief natural breath duration (ms) used to trigger a clean zero-overlap checkpoint
/// once the buffer enters the soft checkpoint window (`max_chunk_ms - 2 * split_search_window_ms`).
const SOFT_CHECKPOINT_BREATH_MS: u64 = 140;

#[derive(Debug, Clone)]
pub enum SegmentEvent {
    /// Periodic audio level (0.0..=1.0) for the HUD waveform visualizer.
    AudioLevel(f32),
    /// Live snapshot of the entire current un-finalized buffer so non-streaming ASR
    /// renders real-time, self-correcting text without mid-sentence chopping.
    Provisional(Vec<f32>),
    /// Checkpoint chunk emitted ONLY when the buffer reaches `max_chunk_ms` (35s),
    /// split at the quietest energy valley in the trailing `split_search_window_ms` (5s) —
    /// mirroring Cohere ASR's internal `_split_audio_chunks_energy`.
    Committed(Vec<f32>),
    /// Final remaining audio emitted once when push-to-talk is released.
    Final(Vec<f32>),
}

/// Real-time buffer & Cohere-aligned energy-valley chunker.
///
/// Never splits mid-sentence on breaths or thinking pauses; keeps full sentence context
/// for maximum punctuation & Japanese conversion accuracy, updating a live preview
/// periodically and checkpointing only at the model's native 35s chunk boundary.
pub struct NaturalSegmenter {
    cfg: VadConfig,
    pending: Vec<f32>,
    active_segment: Vec<f32>,
    active_frame_rms: Vec<f32>,
    peak_rms: f32,
    voiced_ms: u64,
    trailing_silence_ms: u64,
    ms_since_last_provisional: u64,
    has_new_speech_since_provisional: bool,
}

impl NaturalSegmenter {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            pending: Vec::with_capacity(FRAME_SAMPLES * 4),
            active_segment: Vec::new(),
            active_frame_rms: Vec::new(),
            peak_rms: 0.0,
            voiced_ms: 0,
            trailing_silence_ms: 0,
            ms_since_last_provisional: 0,
            has_new_speech_since_provisional: false,
        }
    }

    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<SegmentEvent> {
        let mut events = Vec::new();
        self.pending.extend_from_slice(samples);

        while self.pending.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending.drain(..FRAME_SAMPLES).collect();
            self.process_frame(&frame, &mut events);
        }

        events
    }

    /// Emit the entire remaining un-checkpointed audio once when push-to-talk is released.
    pub fn flush(&mut self) -> Option<SegmentEvent> {
        if !self.pending.is_empty() {
            self.active_segment.extend_from_slice(&self.pending);
            self.pending.clear();
        }

        let has_audio = self.active_segment.len() >= FRAME_SAMPLES * 4
            && (self.voiced_ms > 0 || self.peak_rms >= 0.0015);

        if has_audio {
            let audio = std::mem::take(&mut self.active_segment);
            self.reset();
            Some(SegmentEvent::Final(audio))
        } else {
            self.reset();
            None
        }
    }

    fn process_frame(&mut self, frame: &[f32], events: &mut Vec<SegmentEvent>) {
        let rms = compute_rms(frame);
        if rms > self.peak_rms {
            self.peak_rms = rms;
        }

        let level = ((rms / 0.12).sqrt()).clamp(0.0, 1.0);
        events.push(SegmentEvent::AudioLevel(level));

        self.active_segment.extend_from_slice(frame);
        self.active_frame_rms.push(rms);
        self.ms_since_last_provisional += FRAME_MS;

        if rms >= self.cfg.speech_rms_threshold {
            self.voiced_ms += FRAME_MS;
            self.trailing_silence_ms = 0;
            self.has_new_speech_since_provisional = true;
        } else {
            self.trailing_silence_ms += FRAME_MS;
        }

        // 1a. Soft natural-breath checkpoint: once inside the trailing checkpoint window
        // (e.g. 25s..35s), split cleanly right at the end of the first brief >=140ms breath
        // so chunk #2 starts empty (0ms leftover) and live preview continues seamlessly.
        let active_ms = (self.active_segment.len() as u64 * 1000) / TARGET_SAMPLE_RATE as u64;
        let soft_chunk_ms = self
            .cfg
            .max_chunk_ms
            .saturating_sub(self.cfg.split_search_window_ms.saturating_mul(2));
        if soft_chunk_ms > 0
            && active_ms >= soft_chunk_ms
            && self.voiced_ms >= self.cfg.min_speech_ms
            && self.trailing_silence_ms >= SOFT_CHECKPOINT_BREATH_MS
        {
            let committed = std::mem::take(&mut self.active_segment);
            self.reset();
            events.push(SegmentEvent::Committed(committed));
            return;
        }

        // 1b. Hard Cohere-aligned chunk boundary: if no breath occurred by `max_chunk_ms` (35s),
        // split cleanly at the quietest energy valley within the last `split_search_window_ms` (5s).
        if active_ms >= self.cfg.max_chunk_ms {
            let split_frame = self.find_quietest_split_frame();
            let split_sample = (split_frame * FRAME_SAMPLES).min(self.active_segment.len());
            if split_sample > 0 {
                let tail = self.active_segment.split_off(split_sample);
                let committed = std::mem::replace(&mut self.active_segment, tail);
                if split_frame < self.active_frame_rms.len() {
                    self.active_frame_rms.drain(..split_frame);
                } else {
                    self.active_frame_rms.clear();
                }

                // Recompute tail speech metrics for the newly starting chunk
                self.peak_rms = self
                    .active_frame_rms
                    .iter()
                    .copied()
                    .fold(0.0_f32, f32::max);
                self.voiced_ms = self
                    .active_frame_rms
                    .iter()
                    .filter(|&&r| r >= self.cfg.speech_rms_threshold)
                    .count() as u64
                    * FRAME_MS;
                self.ms_since_last_provisional = 0;
                self.has_new_speech_since_provisional = self.voiced_ms > 0;

                events.push(SegmentEvent::Committed(committed));
                return;
            }
        }

        // 2. Periodic live preview on the full un-checkpointed buffer while speaking
        if self.voiced_ms >= self.cfg.min_speech_ms
            && self.has_new_speech_since_provisional
            && self.ms_since_last_provisional >= self.cfg.provisional_interval_ms
        {
            self.ms_since_last_provisional = 0;
            self.has_new_speech_since_provisional = false;
            events.push(SegmentEvent::Provisional(self.active_segment.clone()));
        }
    }

    /// Find the quietest sliding-window energy valley within the trailing
    /// `split_search_window_ms` (5s) of `active_frame_rms`, mirroring Cohere's
    /// `_find_split_point_energy`.
    fn find_quietest_split_frame(&self) -> usize {
        let total_frames = self.active_frame_rms.len();
        if total_frames <= ENERGY_WINDOW_FRAMES {
            return total_frames;
        }
        let window_frames = ((self.cfg.split_search_window_ms / FRAME_MS) as usize)
            .max(ENERGY_WINDOW_FRAMES)
            .min(total_frames);
        let search_start = total_frames.saturating_sub(window_frames);
        let search_end = total_frames.saturating_sub(ENERGY_WINDOW_FRAMES);
        if search_end <= search_start {
            return total_frames;
        }

        let mut best_frame = search_end;
        let mut min_energy = f32::MAX;
        for start in search_start..=search_end {
            let energy: f32 = self.active_frame_rms[start..start + ENERGY_WINDOW_FRAMES]
                .iter()
                .map(|&r| r * r)
                .sum();
            if energy < min_energy {
                min_energy = energy;
                best_frame = start + ENERGY_WINDOW_FRAMES / 2;
            }
        }
        best_frame
    }

    fn reset(&mut self) {
        self.active_segment.clear();
        self.active_frame_rms.clear();
        self.peak_rms = 0.0;
        self.voiced_ms = 0;
        self.trailing_silence_ms = 0;
        self.ms_since_last_provisional = 0;
        self.has_new_speech_since_provisional = false;
    }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_samples(ms: u64, amp: f32) -> Vec<f32> {
        let count = (TARGET_SAMPLE_RATE as u64 * ms / 1000) as usize;
        (0..count)
            .map(|i| {
                amp * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / TARGET_SAMPLE_RATE as f32)
                    .sin()
            })
            .collect()
    }

    fn silence_samples(ms: u64) -> Vec<f32> {
        vec![0.0; (TARGET_SAMPLE_RATE as u64 * ms / 1000) as usize]
    }

    #[test]
    fn never_splits_on_pauses_and_updates_provisional_live() {
        let mut seg = NaturalSegmenter::new(VadConfig::default());

        let evs1 = seg.push_samples(&tone_samples(1_200, 0.1));
        assert!(
            evs1.iter().any(|e| matches!(e, SegmentEvent::Provisional(_))),
            "Expected live provisional update while speaking"
        );
        // 3 seconds of thinking silence must NOT trigger a mid-sentence commit
        let evs2 = seg.push_samples(&silence_samples(3_000));
        assert!(
            !evs2.iter().any(|e| matches!(e, SegmentEvent::Committed(_))),
            "Must not split mid-sentence on silence pause"
        );
        // Releasing flushes the full intact audio in one pass
        let flushed = seg.flush();
        assert!(matches!(flushed, Some(SegmentEvent::Final(buf)) if buf.len() >= 16_000 * 4));
    }

    #[test]
    fn checkpoints_at_max_chunk_in_quietest_trailing_valley() {
        let cfg = VadConfig {
            max_chunk_ms: 4_000,
            split_search_window_ms: 1_000,
            ..VadConfig::default()
        };
        let mut seg = NaturalSegmenter::new(cfg);

        // 3.3s speech + 0.3s quiet valley + 0.5s speech (= 4.1s > 4.0s max_chunk_ms)
        let mut audio = Vec::new();
        audio.extend(tone_samples(3_300, 0.2));
        audio.extend(silence_samples(300));
        audio.extend(tone_samples(500, 0.2));

        let evs = seg.push_samples(&audio);
        let committed = evs.iter().find_map(|e| match e {
            SegmentEvent::Committed(buf) => Some(buf),
            _ => None,
        });
        let committed = committed.expect("Expected energy-valley checkpoint at max_chunk_ms");
        let committed_ms = (committed.len() as u64 * 1000) / TARGET_SAMPLE_RATE as u64;
        // Split should land inside the quiet valley (3300..3600ms)
        assert!(
            (3_250..=3_650).contains(&committed_ms),
            "Expected split inside 3300..3600ms valley, got {committed_ms}ms"
        );
    }

    #[test]
    fn flushes_quiet_speech_on_release() {
        let mut seg = NaturalSegmenter::new(VadConfig {
            speech_rms_threshold: 0.012,
            ..VadConfig::default()
        });
        let _ = seg.push_samples(&tone_samples(800, 0.005));
        let flushed = seg.flush();
        assert!(matches!(flushed, Some(SegmentEvent::Final(buf)) if !buf.is_empty()));
    }
}
