//! Speech Horizon streaming ASR controller driven by model token timestamps,
//! Overlap-Anchor Alignment, and flicker/dropout-resistant LocalAgreement:
//!
//! 1. Empty: tolerate transient empty flickers without dropping text or audio; trim leading
//!    unrecognized noise down to a 600 ms pre-roll only after sustained empty passes.
//! 2. Settling: commit once the hypothesis is stable across 2+ passes, non-regressed against
//!    recent/best hypotheses, and idle past speech end (2.0 s sentence / 3.2 s open clause).
//! 3. Active speech: keep full context up to 9.5–17 s to avoid unnecessary mid-utterance cuts.
//!    When advancing the rolling window, intentionally cut *before* the committed boundary on
//!    continuous speech (retaining ~350–550 ms of committed tail as Conformer left-context and
//!    alignment anchor) so the onset right after a commit is never clipped, then strip only the
//!    retained anchor overlap using both `committed_suffix` and `expected_tail`.

use crate::asr::{join_transcript_segments, TokenTiming, TranscriptionResult};
use crate::audio::TARGET_SAMPLE_RATE;
use std::collections::VecDeque;

const SR: usize = TARGET_SAMPLE_RATE as usize; // 16_000
const SAMPLES_PER_MS: usize = SR / 1000; // 16

/// Pre-roll kept at the live edge after trimming empty noise or settling a finished utterance.
pub const PRE_ROLL_MS: u64 = 600;
const SPEECH_END_PAD_MS: u64 = 500;
const LEAD_NOISE_TRIM_TRIGGER_MS: u64 = 2_000;
const EMPTY_PASSES_BEFORE_CLEAR: u32 = 3;
const SETTLE_SENTENCE_IDLE_MS: u64 = 2_000;
const SETTLE_FRAGMENT_IDLE_MS: u64 = 3_200;
const SENTENCE_HORIZON_MS: u64 = 2_600;
const SENTENCE_MIN_WINDOW_MS: u64 = 9_500;
const CLAUSE_HORIZON_MS: u64 = 3_800;
const CLAUSE_MIN_WINDOW_MS: u64 = 13_500;
const PHRASE_HORIZON_MS: u64 = 4_600;
const PHRASE_MIN_WINDOW_MS: u64 = 17_000;
const BOUNDARY_LOOKAHEAD_CHARS: usize = 3;
const SAFETY_MAX_AUDIO_MS: u64 = 24_000;
const RECENT_HYP_CAPACITY: usize = 5;

/// Mutation to apply to the live rolling audio buffer after processing an ASR pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioMutation {
    None,
    /// Drop `samples[..cut_samples]` from the front of the active buffer.
    DropFront { cut_samples: usize },
}

/// Output of applying one live ASR result to [`StreamingSession`].
#[derive(Debug, Clone)]
pub struct StreamingUpdate {
    /// Newly committed clause/sentence text (if any) to append permanently.
    pub newly_committed: Option<String>,
    /// Full joined committed text so far (including any carried-over text).
    pub committed_text: String,
    /// Current live provisional text for the retained active tail.
    pub provisional_text: String,
    /// Audio buffer mutation to apply atomically to the rolling buffer.
    pub mutation: AudioMutation,
}

/// Rolling audio buffer shared between the microphone capture loop and the live ASR worker.
/// Tracks a revision counter so mutations computed against a snapshot never clobber new audio
/// appended while ASR inference was running.
pub struct RollingAudioBuffer {
    samples: Vec<f32>,
    rev: u64,
    last_covered_samples: usize,
    last_covered_rev: u64,
}

impl RollingAudioBuffer {
    pub fn new() -> Self {
        Self {
            samples: Vec::with_capacity(SR * 12),
            rev: 0,
            last_covered_samples: 0,
            last_covered_rev: 0,
        }
    }

    pub fn push(&mut self, incoming: &[f32]) {
        self.samples.extend_from_slice(incoming);
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn duration_ms(&self) -> u64 {
        (self.samples.len() as u64 * 1000) / SR as u64
    }

    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Snapshot the entire active rolling buffer for an ASR pass.
    pub fn snapshot(&self) -> (u64, Vec<f32>) {
        (self.rev, self.samples.clone())
    }

    /// Mark that an ASR pass for `(rev, sample_len)` succeeded.
    pub fn mark_covered(&mut self, rev: u64, sample_len: usize) {
        if rev == self.rev {
            self.last_covered_rev = rev;
            self.last_covered_samples = sample_len.min(self.samples.len());
        }
    }

    /// Apply a buffer mutation computed against snapshot `expected_rev` while preserving
    /// any fresh samples appended after the snapshot during inference.
    pub fn apply_mutation(&mut self, expected_rev: u64, mutation: &AudioMutation) -> bool {
        if expected_rev != self.rev {
            return false;
        }
        match *mutation {
            AudioMutation::None => false,
            AudioMutation::DropFront { cut_samples } => {
                let cut = cut_samples.min(self.samples.len());
                if cut == 0 {
                    return false;
                }
                self.samples.drain(..cut);
                self.rev = self.rev.wrapping_add(1);
                self.last_covered_samples = self.last_covered_samples.saturating_sub(cut);
                self.last_covered_rev = self.rev;
                true
            }
        }
    }

    /// Uncovered samples remaining at the tail on Push-to-Talk release.
    pub fn uncovered_tail(&self) -> &[f32] {
        if self.last_covered_rev == self.rev && self.last_covered_samples <= self.samples.len() {
            &self.samples[self.last_covered_samples..]
        } else {
            &self.samples[..]
        }
    }

    pub fn take_all(&mut self) -> Vec<f32> {
        self.rev = self.rev.wrapping_add(1);
        self.last_covered_samples = 0;
        self.last_covered_rev = self.rev;
        std::mem::take(&mut self.samples)
    }
}

impl Default for RollingAudioBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Anchor captured when advancing the rolling audio buffer so intentional left-overlap audio
/// can be aligned and stripped cleanly on subsequent passes without clipping post-commit speech.
#[derive(Debug, Clone)]
struct CommitAnchor {
    /// Tail of the just-committed text (for suffix-prefix overlap alignment).
    committed_suffix: String,
    /// Provisional text already seen immediately after the boundary before `DropFront`.
    expected_tail: String,
}

/// Recent non-empty hypothesis entry used to detect flicker/dropout regressions.
#[derive(Debug, Clone)]
struct HypEntry {
    text: String,
    char_count: usize,
}

/// Stateful streaming text & segmentation controller for a single push-to-talk session.
pub struct StreamingSession {
    committed_segments: Vec<String>,
    prev_text: String,
    same_hyp_count: u32,
    provisional_text: String,
    active_anchor: Option<CommitAnchor>,
    recent_hyps: VecDeque<HypEntry>,
    /// Longest hypothesis confirmed by >= 2 passes (or stable prefix agreement) in the current window.
    best_stable_hyp: String,
    consecutive_empty_count: u32,
    consecutive_regressed_count: u32,
    safety_max_audio_ms: u64,
}

impl StreamingSession {
    pub fn new(initial_committed: Option<String>, max_chunk_ms: u64) -> Self {
        let mut committed_segments = Vec::new();
        if let Some(prev) = initial_committed
            && !prev.trim().is_empty()
        {
            committed_segments.push(prev.trim().to_string());
        }
        // Keep safety ceiling comfortably below Cohere's 35s max clip while honoring smaller configs.
        let safety_max_audio_ms = max_chunk_ms.clamp(8_000, SAFETY_MAX_AUDIO_MS);
        Self {
            committed_segments,
            prev_text: String::new(),
            same_hyp_count: 0,
            provisional_text: String::new(),
            active_anchor: None,
            recent_hyps: VecDeque::with_capacity(RECENT_HYP_CAPACITY),
            best_stable_hyp: String::new(),
            consecutive_empty_count: 0,
            consecutive_regressed_count: 0,
            safety_max_audio_ms,
        }
    }

    pub fn committed_text(&self) -> String {
        join_transcript_segments(&self.committed_segments)
    }

    pub fn provisional_text(&self) -> &str {
        &self.provisional_text
    }

    pub fn has_any_text(&self) -> bool {
        !self.provisional_text.is_empty()
            || !self.best_stable_hyp.is_empty()
            || !self.committed_segments.is_empty()
    }

    /// Whether the live provisional hypothesis is stable enough to skip a final full-tail ASR
    /// pass on Push-to-Talk release (when only trailing silence remains uncovered).
    pub fn can_skip_final_asr(&self) -> bool {
        if !self.has_any_text() {
            return false;
        }
        if self.consecutive_empty_count > 0 || self.consecutive_regressed_count > 0 {
            return false;
        }
        if self.provisional_text.is_empty() {
            // Everything already settled cleanly into committed_segments.
            return !self.committed_segments.is_empty();
        }
        self.same_hyp_count >= 2 && !self.is_regressed_against_best(&self.provisional_text)
    }

    fn reset_window_tracking(&mut self) {
        self.recent_hyps.clear();
        self.best_stable_hyp.clear();
        self.consecutive_empty_count = 0;
        self.consecutive_regressed_count = 0;
    }

    fn is_regressed_against_best(&self, candidate: &str) -> bool {
        let cand_chars = candidate.chars().count();
        if !self.best_stable_hyp.is_empty() {
            let best_chars = self.best_stable_hyp.chars().count();
            if best_chars >= cand_chars + 2 && is_truncated_or_dropped(candidate, &self.best_stable_hyp)
            {
                return true;
            }
        }
        false
    }

    fn is_regressed_against_recent(&self, candidate: &str) -> bool {
        if self.is_regressed_against_best(candidate) {
            return true;
        }
        let cand_chars = candidate.chars().count();
        for entry in &self.recent_hyps {
            if entry.char_count >= cand_chars + 2
                && is_truncated_or_dropped(candidate, &entry.text)
            {
                return true;
            }
        }
        false
    }

    fn record_hypothesis(&mut self, text: &str, lcp_bytes: usize) {
        let char_count = text.chars().count();
        // Promote to `best_stable_hyp` when the full text matched across >= 2 passes,
        // or when the confirmed common prefix between consecutive passes exceeds our previous best.
        if self.same_hyp_count >= 2 && char_count > self.best_stable_hyp.chars().count() {
            self.best_stable_hyp = text.to_string();
        } else if lcp_bytes > 0 {
            let stable_prefix = text[..lcp_bytes].trim();
            if stable_prefix.chars().count() > self.best_stable_hyp.chars().count() {
                self.best_stable_hyp = stable_prefix.to_string();
            }
        }

        if self.recent_hyps.len() >= RECENT_HYP_CAPACITY {
            self.recent_hyps.pop_front();
        }
        self.recent_hyps.push_back(HypEntry {
            text: text.to_string(),
            char_count,
        });
    }

    /// Process one live ASR result for `snap_samples` using the unified Speech Horizon +
    /// Overlap-Anchor Alignment + Flicker Protection model.
    pub fn on_live_result(
        &mut self,
        snap_samples: &[f32],
        result: &TranscriptionResult,
    ) -> StreamingUpdate {
        let snap_len = snap_samples.len();
        let snap_ms = (snap_len as u64 * 1000) / SR as u64;
        let raw_text = result.text.trim();

        // 1. Empty (silence, noise, or transient dropout flicker).
        if raw_text.is_empty() {
            return self.handle_empty(snap_len, snap_ms);
        }

        // Align and strip intentional left-overlap anchor audio after a previous window advance.
        let (effective_text, effective_tokens) = if let Some(ref anchor) = self.active_anchor {
            strip_anchor_overlap(anchor, raw_text, &result.tokens)
        } else {
            (raw_text.to_string(), result.tokens.clone())
        };

        if effective_text.is_empty() {
            return self.handle_empty(snap_len, snap_ms);
        }

        self.consecutive_empty_count = 0;

        // Check whether this hypothesis regressed (dropped text) compared to recent/stable history
        // before mutating `prev_text` or committing.
        let regressed = self.is_regressed_against_recent(&effective_text);
        if regressed {
            self.consecutive_regressed_count = self.consecutive_regressed_count.saturating_add(1);
        } else {
            self.consecutive_regressed_count = 0;
        }

        // LocalAgreement stability tracking
        let lcp_bytes = longest_common_char_prefix_bytes(&self.prev_text, &effective_text);
        if effective_text == self.prev_text {
            self.same_hyp_count = self.same_hyp_count.saturating_add(1);
        } else {
            self.same_hyp_count = 1;
        }
        self.prev_text = effective_text.clone();
        self.record_hypothesis(&effective_text, lcp_bytes);

        let has_timings = !effective_tokens.is_empty();
        let last_tok_ms = effective_tokens
            .last()
            .map(|t| t.time_ms)
            .unwrap_or(snap_ms);
        let speech_end_est_ms = last_tok_ms.saturating_add(SPEECH_END_PAD_MS).min(snap_ms);
        let idle_ms = snap_ms.saturating_sub(speech_end_est_ms);

        // 2. Settling: user paused and hypothesis is stable AND not regressed -> commit cleanly.
        if has_timings && self.same_hyp_count >= 2 && !regressed {
            let settle_threshold = if ends_with_sentence_end(&effective_text) {
                SETTLE_SENTENCE_IDLE_MS
            } else {
                SETTLE_FRAGMENT_IDLE_MS
            };
            if idle_ms >= settle_threshold {
                self.committed_segments.push(effective_text.clone());
                let committed_now = self.committed_text();
                self.prev_text.clear();
                self.same_hyp_count = 0;
                self.provisional_text.clear();
                self.reset_window_tracking();
                self.active_anchor = Some(CommitAnchor {
                    committed_suffix: tail_chars(&committed_now, 24),
                    expected_tail: String::new(),
                });

                let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
                let cut = snap_len.saturating_sub(keep);
                return StreamingUpdate {
                    newly_committed: Some(effective_text),
                    committed_text: committed_now,
                    provisional_text: String::new(),
                    mutation: if cut >= SAMPLES_PER_MS * 400 {
                        AudioMutation::DropFront { cut_samples: cut }
                    } else {
                        AudioMutation::None
                    },
                };
            }
        }

        // 3. Active speech: commit earlier stable boundary once the window is long enough and
        //    the trailing horizon has matured. Skip during transient regressions unless at safety ceiling.
        let allow_active_commit = !regressed || snap_ms >= self.safety_max_audio_ms;
        if has_timings
            && allow_active_commit
            && snap_ms >= SENTENCE_MIN_WINDOW_MS
            && lcp_bytes > 0
            && let Some((commit_tok_idx, commit_byte_end)) = choose_horizon_commit(
                &effective_text,
                &effective_tokens,
                lcp_bytes,
                snap_ms,
                self.safety_max_audio_ms,
            )
        {
            let commit_piece = effective_text[..commit_byte_end].trim().to_string();
            let tail_piece = effective_text[commit_byte_end..].trim().to_string();
            if !commit_piece.is_empty()
                && !tail_piece.is_empty()
                && let Some(cut_sample) = find_acoustic_cut_sample(
                    snap_samples,
                    &effective_tokens,
                    commit_tok_idx,
                    snap_ms >= self.safety_max_audio_ms,
                )
            {
                self.committed_segments.push(commit_piece.clone());
                let committed_now = self.committed_text();
                self.provisional_text = tail_piece.clone();
                self.prev_text = tail_piece.clone();
                self.same_hyp_count = 1;
                self.reset_window_tracking();
                self.best_stable_hyp = tail_piece.clone();
                self.active_anchor = Some(CommitAnchor {
                    committed_suffix: tail_chars(&committed_now, 24),
                    expected_tail: tail_piece.clone(),
                });
                return StreamingUpdate {
                    newly_committed: Some(commit_piece),
                    committed_text: committed_now,
                    provisional_text: tail_piece,
                    mutation: AudioMutation::DropFront {
                        cut_samples: cut_sample,
                    },
                };
            }
        }

        // Fallback safety commit for remote providers without token timings at safety ceiling.
        if !has_timings && snap_ms >= self.safety_max_audio_ms {
            let best_commit = self.pick_best_over_regression(&effective_text);
            self.committed_segments.push(best_commit.clone());
            let committed_now = self.committed_text();
            self.prev_text.clear();
            self.same_hyp_count = 0;
            self.provisional_text.clear();
            self.reset_window_tracking();
            self.active_anchor = Some(CommitAnchor {
                committed_suffix: tail_chars(&committed_now, 24),
                expected_tail: String::new(),
            });
            let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
            return StreamingUpdate {
                newly_committed: Some(best_commit),
                committed_text: committed_now,
                provisional_text: String::new(),
                mutation: AudioMutation::DropFront {
                    cut_samples: snap_len.saturating_sub(keep),
                },
            };
        }

        // Avoid jarring UI flicker on a single-pass sudden dropout: hold the previous displayed
        // provisional text for 1 pass while tracking the real hypothesis underneath.
        let display_text = if regressed
            && self.consecutive_regressed_count == 1
            && !self.provisional_text.is_empty()
            && effective_text.chars().count() * 100 < self.provisional_text.chars().count() * 80
        {
            self.provisional_text.clone()
        } else {
            self.provisional_text = effective_text;
            self.provisional_text.clone()
        };

        StreamingUpdate {
            newly_committed: None,
            committed_text: self.committed_text(),
            provisional_text: display_text,
            mutation: AudioMutation::None,
        }
    }

    fn handle_empty(&mut self, snap_len: usize, snap_ms: u64) -> StreamingUpdate {
        self.consecutive_empty_count = self.consecutive_empty_count.saturating_add(1);

        // If we recently recognized text in the current window, do NOT immediately erase it or
        // drop the audio buffer on 1-2 transient empty passes (protects against flicker dropouts!).
        let has_live_hyp = !self.provisional_text.is_empty() || !self.best_stable_hyp.is_empty();
        if has_live_hyp && self.consecutive_empty_count < EMPTY_PASSES_BEFORE_CLEAR {
            return StreamingUpdate {
                newly_committed: None,
                committed_text: self.committed_text(),
                provisional_text: self.provisional_text.clone(),
                mutation: AudioMutation::None,
            };
        }

        // Only trim leading unrecognized noise when no speech was confirmed in this window
        // (or after sustained empty passes without a stable hypothesis).
        if !self.best_stable_hyp.is_empty() {
            // Never discard audio that already produced a stable multi-pass hypothesis; keep it
            // for finalization or recovery on the next pass.
            return StreamingUpdate {
                newly_committed: None,
                committed_text: self.committed_text(),
                provisional_text: if self.provisional_text.is_empty() {
                    self.best_stable_hyp.clone()
                } else {
                    self.provisional_text.clone()
                },
                mutation: AudioMutation::None,
            };
        }

        self.prev_text.clear();
        self.same_hyp_count = 0;
        self.provisional_text.clear();
        self.recent_hyps.clear();
        self.consecutive_regressed_count = 0;

        let mutation = if snap_ms >= LEAD_NOISE_TRIM_TRIGGER_MS
            && self.consecutive_empty_count >= 2
        {
            let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
            let cut = snap_len.saturating_sub(keep);
            if cut >= SAMPLES_PER_MS * 400 {
                self.consecutive_empty_count = 0;
                AudioMutation::DropFront { cut_samples: cut }
            } else {
                AudioMutation::None
            }
        } else {
            AudioMutation::None
        };
        StreamingUpdate {
            newly_committed: None,
            committed_text: self.committed_text(),
            provisional_text: String::new(),
            mutation,
        }
    }

    fn pick_best_over_regression(&self, candidate: &str) -> String {
        let cand_t = candidate.trim();
        let cand_chars = cand_t.chars().count();

        // 1. Prefer a multi-pass confirmed `best_stable_hyp` if the candidate is empty or a clear
        //    dropout/truncation of it.
        if !self.best_stable_hyp.is_empty() {
            let best_chars = self.best_stable_hyp.chars().count();
            if cand_t.is_empty()
                || (best_chars >= cand_chars + 2
                    && is_truncated_or_dropped(cand_t, &self.best_stable_hyp))
            {
                return self.best_stable_hyp.clone();
            }
        }

        // 2. If candidate is empty or strictly truncated compared to the longest recent live pass
        //    (e.g. final pass flickered right on Push-to-Talk release), rescue the fuller recent text.
        if let Some(best_recent) = self
            .recent_hyps
            .iter()
            .rev()
            .take(3)
            .max_by_key(|h| h.char_count)
            && (cand_t.is_empty()
                || (best_recent.char_count >= cand_chars + 2
                    && is_strict_prefix_truncation(cand_t, &best_recent.text)))
        {
            return best_recent.text.clone();
        }

        cand_t.to_string()
    }

    /// Finalize the session on Push-to-Talk release with the final tail ASR text (or cached best).
    pub fn finalize(&mut self, final_tail_text: Option<&str>) -> String {
        let raw_candidate = final_tail_text.map(str::trim).unwrap_or("");
        let stripped = if !raw_candidate.is_empty() {
            if let Some(ref anchor) = self.active_anchor {
                strip_anchor_overlap(anchor, raw_candidate, &[]).0
            } else {
                raw_candidate.to_string()
            }
        } else {
            String::new()
        };

        let chosen = if stripped.is_empty() {
            let fallback = self.pick_best_over_regression(&self.provisional_text);
            if fallback.is_empty() {
                self.provisional_text.trim().to_string()
            } else {
                fallback
            }
        } else {
            self.pick_best_over_regression(&stripped)
        };

        if !chosen.is_empty() {
            self.committed_segments.push(chosen);
        }
        self.provisional_text.clear();
        self.reset_window_tracking();
        self.committed_text()
    }
}

/// Find the longest UTF-8 character-aligned common prefix byte length of `a` and `b`.
fn longest_common_char_prefix_bytes(a: &str, b: &str) -> usize {
    let mut len = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        len += ca.len_utf8();
    }
    len
}

fn is_sentence_punct(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '۔' | '।' | '॥' | '…'
    )
}

fn is_clause_punct(c: char) -> bool {
    matches!(
        c,
        ',' | ';' | ':' | '、' | '，' | '；' | '：' | '،' | '؛' | '—' | '–'
    )
}

fn is_closing_quote_or_bracket(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | ')' | ']' | '}' | '」' | '』' | '）' | '】' | '》' | '”' | '’' | '»'
    )
}

fn is_boundary_punct(c: char) -> bool {
    is_sentence_punct(c) || is_clause_punct(c) || c == '・'
}

fn is_punct_only(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty()
        && t.chars()
            .all(|c| is_boundary_punct(c) || is_closing_quote_or_bracket(c))
}

fn ends_with_sentence_end(s: &str) -> bool {
    let trimmed = s.trim_end().trim_end_matches(is_closing_quote_or_bracket);
    let Some(last) = trimmed.chars().last() else {
        return false;
    };
    if last == '.' {
        return !ends_with_common_abbreviation(trimmed);
    }
    is_sentence_punct(last)
}

fn is_no_space_script(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3400..=0x4DBF // CJK Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x0E00..=0x0E7F // Thai
    )
}

fn ends_with_common_abbreviation(commit_prefix: &str) -> bool {
    let lower = commit_prefix.trim_end().to_ascii_lowercase();
    const ABBREVS: &[&str] = &[
        "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "vs.", "etc.", "e.g.", "i.e.",
        "no.", "fig.", "vol.", "inc.", "ltd.", "co.",
    ];
    ABBREVS.iter().any(|&abbr| {
        if let Some(before) = lower.strip_suffix(abbr) {
            before
                .chars()
                .last()
                .map(|c| !c.is_alphabetic())
                .unwrap_or(true)
        } else {
            false
        }
    })
}

/// Choose the best mature boundary `k` (committing `tokens[0..=k]`, keeping `tokens[k+1..]`)
/// using a single unified Speech Horizon rule: stronger boundaries mature with a shorter tail
/// horizon (`2.2s` sentence -> `3.6s` clause/pause -> `4.5s` word/phrase), and every boundary
/// must have stable lookahead characters past it so oscillating edges never commit mid-wobble.
fn choose_horizon_commit(
    text: &str,
    tokens: &[TokenTiming],
    lcp_bytes: usize,
    snap_ms: u64,
    safety_max_audio_ms: u64,
) -> Option<(usize, usize)> {
    if tokens.len() < 3 {
        return None;
    }
    let total_tok_bytes: usize = tokens.iter().map(|t| t.text.len()).sum();
    if total_tok_bytes != text.len() {
        return None;
    }

    let mut best_tier: u8 = 0; // 5=sentence, 4=clause punct, 3=breath pause, 2=word/phrase, 1=safety
    let mut best_choice: Option<(usize, usize)> = None;

    let mut byte_end = 0usize;
    for k in 0..(tokens.len() - 1) {
        byte_end += tokens[k].text.len();
        if byte_end > lcp_bytes {
            break;
        }
        let tail_str = text[byte_end..].trim();
        if tail_str.chars().count() < 3 {
            break;
        }
        // Require at least 2 stable characters *after* the boundary (except at safety ceiling)
        // so tentative punctuation at a wobbling tail edge never locks in prematurely.
        let stable_after = text[byte_end..lcp_bytes].trim();
        if snap_ms < safety_max_audio_ms && stable_after.chars().count() < BOUNDARY_LOOKAHEAD_CHARS
        {
            break;
        }
        let commit_str = text[..byte_end].trim();
        if commit_str.chars().count() < 2 {
            continue;
        }

        let next_ms = tokens[k + 1].time_ms;
        let last_word_ms = last_non_punct_time_ms(tokens, k);
        let approx_cut_ms = if next_ms > last_word_ms + 500 {
            next_ms.saturating_sub(240)
        } else {
            (last_word_ms + next_ms) / 2
        };
        if approx_cut_ms < 800 || approx_cut_ms >= snap_ms {
            continue;
        }
        let tail_horizon_ms = snap_ms.saturating_sub(approx_cut_ms);

        let cur_piece = tokens[k].text.trim_end();
        let next_piece = tokens[k + 1].text.as_str();
        let next_starts_with_closing = next_piece
            .trim_start()
            .chars()
            .next()
            .map(is_closing_quote_or_bracket)
            .unwrap_or(false);
        if next_starts_with_closing {
            continue;
        }

        let last_ch = cur_piece.chars().last();
        let last_before_quote = cur_piece
            .trim_end_matches(is_closing_quote_or_bracket)
            .chars()
            .last();
        let next_starts_digit = next_piece
            .chars()
            .next()
            .map(|c| c.is_ascii_digit())
            .unwrap_or(false);
        let next_starts_dot = next_piece.starts_with('.');

        // Tier 5 (Strongest): Sentence-ending punctuation, matures after 2.6s tail horizon
        let is_sentence = snap_ms >= SENTENCE_MIN_WINDOW_MS
            && tail_horizon_ms >= SENTENCE_HORIZON_MS
            && match last_before_quote {
                Some('.') => {
                    !next_starts_digit
                        && !next_starts_dot
                        && !ends_with_common_abbreviation(commit_str)
                }
                Some(c) if is_sentence_punct(c) => !next_starts_dot,
                _ => false,
            };

        // Tier 4 (Strong): Explicit clause punctuation (`、`, `,`, `，`, `;`, `:`), matures after 3.8s tail horizon
        let has_clause_punct = match last_ch {
            Some(',' | ':') => !next_starts_digit,
            Some(c) if is_clause_punct(c) => true,
            _ => false,
        };
        let is_clause_punct_boundary = snap_ms >= CLAUSE_MIN_WINDOW_MS
            && tail_horizon_ms >= CLAUSE_HORIZON_MS
            && has_clause_punct;

        // Tier 3 (Medium): Genuine acoustic breath pause (>= 550ms) without punctuation
        let has_pause_gap = next_ms >= last_word_ms.saturating_add(550);
        let is_pause_boundary = snap_ms >= CLAUSE_MIN_WINDOW_MS
            && tail_horizon_ms >= CLAUSE_HORIZON_MS
            && has_pause_gap;

        // Tier 2 (Soft): Whitespace word boundary or no-space script phrase boundary, matures after 4.6s tail horizon
        let has_whitespace_boundary = next_piece
            .chars()
            .next()
            .map(char::is_whitespace)
            .unwrap_or(false)
            || tokens[k]
                .text
                .chars()
                .last()
                .map(char::is_whitespace)
                .unwrap_or(false);
        let is_word_or_phrase = snap_ms >= PHRASE_MIN_WINDOW_MS
            && tail_horizon_ms >= PHRASE_HORIZON_MS
            && (has_whitespace_boundary || is_no_space_phrase_boundary(commit_str, next_piece));

        // Tier 1 (Safety ceiling): Any stable token boundary at >= 24s keeping >= 3.5s tail
        let is_safety = snap_ms >= safety_max_audio_ms
            && tail_horizon_ms >= 3_500
            && (!is_punct_only(next_piece) || k + 2 >= tokens.len());

        let tier = if is_sentence {
            5
        } else if is_clause_punct_boundary {
            4
        } else if is_pause_boundary {
            3
        } else if is_word_or_phrase {
            2
        } else if is_safety {
            1
        } else {
            0
        };

        if tier > 0 && tier >= best_tier {
            best_tier = tier;
            best_choice = Some((k, byte_end));
        }
    }

    best_choice
}

/// Script-automatic phrase boundary detector for no-space scripts (Japanese, Chinese, or CJK↔Latin
/// code-switching) when punctuation is absent. Triggered purely by Unicode character classes.
fn is_no_space_phrase_boundary(commit_prefix: &str, next_piece: &str) -> bool {
    let Some(prev_ch) = commit_prefix.chars().last() else {
        return false;
    };
    let Some(next_ch) = next_piece.trim_start().chars().next() else {
        return false;
    };

    if is_no_space_script(prev_ch) != is_no_space_script(next_ch)
        && (prev_ch.is_alphanumeric() || is_no_space_script(prev_ch))
        && (next_ch.is_alphanumeric() || is_no_space_script(next_ch))
    {
        return true;
    }

    let next_is_content_start = matches!(
        next_ch as u32,
        0x4E00..=0x9FFF | 0x30A0..=0x30FF | 0x0041..=0x005A | 0x0061..=0x007A
    );
    if next_is_content_start {
        const JP_ENDINGS: &[&str] = &[
            "けど", "けれど", "から", "ので", "のに", "たら", "れば", "して", "って", "です",
            "ます", "は", "が", "を", "に", "で", "も", "と",
        ];
        if JP_ENDINGS.iter().any(|e| commit_prefix.ends_with(e)) {
            return true;
        }

        let has_kana = commit_prefix
            .chars()
            .any(|c| matches!(c as u32, 0x3040..=0x30FF));
        if !has_kana {
            const ZH_ENDINGS: &[&str] = &[
                "了", "的", "吗", "呢", "吧", "啊", "呀", "过", "着", "的话", "以后", "之后",
                "时候", "因为", "所以", "但是", "然后",
            ];
            if ZH_ENDINGS.iter().any(|e| commit_prefix.ends_with(e)) {
                return true;
            }
        }
    }

    false
}

fn last_non_punct_time_ms(tokens: &[TokenTiming], k: usize) -> u64 {
    for i in (0..=k).rev() {
        if !is_punct_only(&tokens[i].text) {
            return tokens[i].time_ms;
        }
    }
    tokens[k].time_ms
}

/// Find a safe audio cut sample index that NEVER clips the onset of kept token `k + 1`.
///
/// - When there is a clear acoustic pause (>= 550 ms) between committed token `k` and kept token
///   `k + 1`, cut at the quietest valley leaving at least 300 ms of clean lead-in before `next_ms`.
/// - During continuous speech (< 550 ms gap), intentionally cut *before* `last_word_ms` (retaining
///   ~350–550 ms of committed tail speech as Conformer left-context + alignment anchor). The
///   resulting small overlap is cleanly stripped by `strip_anchor_overlap`.
pub(crate) fn find_acoustic_cut_sample(
    samples: &[f32],
    tokens: &[TokenTiming],
    k: usize,
    at_safety_ceiling: bool,
) -> Option<usize> {
    let snap_len = samples.len();
    let next_ms = tokens.get(k + 1)?.time_ms;
    let last_word_ms = last_non_punct_time_ms(tokens, k);

    let (lo_ms, hi_ms) = if next_ms >= last_word_ms.saturating_add(550) {
        // Pause boundary: keep >= 300 ms clean silence lead-in before `next_ms`.
        let hi = next_ms.saturating_sub(300);
        let lo = last_word_ms
            .saturating_add(80)
            .min(hi.saturating_sub(80));
        (lo, hi.max(lo + 40))
    } else {
        // Continuous speech: intentionally cut *before* `last_word_ms` so the committed tail
        // (~1–2 words) acts as Conformer acoustic context + alignment anchor and `k+1` is intact.
        let hi = last_word_ms.saturating_sub(180);
        let lo = last_word_ms.saturating_sub(600);
        (lo, hi.max(lo + 40))
    };

    let lo_s = (lo_ms as usize * SAMPLES_PER_MS).min(snap_len);
    let hi_s = (hi_ms as usize * SAMPLES_PER_MS).min(snap_len);
    let min_keep_ms = if at_safety_ceiling { 1_800 } else { 2_200 };
    let min_keep_s = min_keep_ms * SAMPLES_PER_MS;
    let max_cut_s = snap_len.saturating_sub(min_keep_s);
    let lo_s = lo_s.min(max_cut_s);
    let hi_s = hi_s.min(max_cut_s);
    let min_cut_s = if at_safety_ceiling {
        600 * SAMPLES_PER_MS
    } else {
        1_200 * SAMPLES_PER_MS
    };
    if hi_s < min_cut_s {
        return None;
    }

    let win = 60 * SAMPLES_PER_MS;
    let step = 20 * SAMPLES_PER_MS;
    let mut best_cut = (lo_s + hi_s) / 2;
    let mut best_energy = f32::MAX;
    let mut pos = lo_s;
    while pos + win <= hi_s {
        let energy: f32 = samples[pos..pos + win].iter().map(|&x| x * x).sum();
        if energy < best_energy {
            best_energy = energy;
            best_cut = pos + win / 2;
        }
        pos += step;
    }
    if best_cut < min_cut_s {
        return None;
    }
    Some(best_cut)
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(max_chars);
    chars[start..].iter().collect()
}

fn strip_trailing_punct_and_ws(s: &str) -> &str {
    s.trim_end_matches(|c: char| {
        c.is_whitespace() || is_boundary_punct(c) || is_closing_quote_or_bracket(c)
    })
}

/// True when `shorter` is a strict prefix truncation of `longer` (ignoring trailing punctuation),
/// e.g. `"明日の会議"` vs `"明日の会議について話します。"`.
fn is_strict_prefix_truncation(shorter: &str, longer: &str) -> bool {
    let s = strip_trailing_punct_and_ws(shorter);
    let l = strip_trailing_punct_and_ws(longer);
    if s.is_empty() || l.chars().count() <= s.chars().count() {
        return false;
    }
    l.starts_with(s)
}

/// True when `shorter` appears to have lost words/tail compared to `longer` (either strict prefix
/// truncation or >= 75% common prefix with noticeably fewer characters).
fn is_truncated_or_dropped(shorter: &str, longer: &str) -> bool {
    let s = strip_trailing_punct_and_ws(shorter);
    let l = strip_trailing_punct_and_ws(longer);
    let s_chars = s.chars().count();
    let l_chars = l.chars().count();
    if s_chars == 0 || l_chars < s_chars + 2 {
        return false;
    }
    if l.starts_with(s) {
        return true;
    }
    let lcp_b = longest_common_char_prefix_bytes(s, l);
    let lcp_chars = s[..lcp_b].chars().count();
    lcp_chars >= 2 && lcp_chars * 100 >= s_chars * 75
}

/// Align and strip the intentional left-overlap anchor region after a rolling-buffer cut.
///
/// Priority 1 (`expected_tail` alignment): when advancing during active speech, we already know
/// the text that immediately followed the boundary before cutting. If that expected tail appears
/// near the start of `raw_text` after a short anchor/bleed prefix, slice cleanly right before it.
///
/// Priority 2 (`committed_suffix` alignment): fall back to suffix-prefix deduplication (including
/// tolerance for punctuation shifts and 1–2 char cut-edge fragments ahead of a strong match).
fn strip_anchor_overlap(
    anchor: &CommitAnchor,
    raw_text: &str,
    tokens: &[TokenTiming],
) -> (String, Vec<TokenTiming>) {
    let new_t = raw_text.trim_start();
    if new_t.is_empty() {
        return (String::new(), Vec::new());
    }

    // Priority 1: locate `expected_tail` onset within the leading anchor zone of `new_t`.
    let expected_clean = anchor
        .expected_tail
        .trim_start_matches(|c: char| c.is_whitespace() || is_boundary_punct(c));
    if !expected_clean.is_empty() {
        let exp_chars: Vec<char> = expected_clean.chars().collect();
        let probe_len = if exp_chars.first().copied().map(is_no_space_script).unwrap_or(false) {
            exp_chars.len().min(6)
        } else {
            exp_chars.len().min(10)
        };
        let min_probe = if exp_chars.first().copied().map(is_no_space_script).unwrap_or(false) {
            3
        } else {
            4
        };
        if probe_len >= min_probe {
            let new_chars: Vec<char> = new_t.chars().collect();
            let search_limit = new_chars.len().min(20);
            for len in (min_probe..=probe_len).rev() {
                let probe: String = exp_chars[..len].iter().collect();
                if let Some(byte_idx) = new_t.find(&probe) {
                    let char_idx = new_t[..byte_idx].chars().count();
                    if char_idx == 0 {
                        // Already starts cleanly at expected tail — strip nothing!
                        return (new_t.to_string(), tokens.to_vec());
                    }
                    if char_idx <= search_limit {
                        let lead = &new_t[..byte_idx];
                        if is_plausible_anchor_lead(&anchor.committed_suffix, lead) {
                            return slice_text_and_tokens(raw_text, new_t, byte_idx, tokens);
                        }
                    }
                    break;
                }
            }
        }
    }

    // Priority 2: suffix-prefix overlap against `committed_suffix` (with cut-edge tolerance).
    dedup_committed_overlap(&anchor.committed_suffix, raw_text, tokens)
}

/// True if `lead` (sitting right before `expected_tail` in the post-cut hypothesis) looks like
/// retained anchor audio from `committed_suffix` or a tiny cut-edge fragment (<= 4 chars).
fn is_plausible_anchor_lead(committed_suffix: &str, lead: &str) -> bool {
    let lead_trimmed = lead.trim();
    if lead_trimmed.is_empty() {
        return true;
    }
    let lead_chars: Vec<char> = lead_trimmed
        .chars()
        .filter(|&c| !c.is_whitespace() && !is_boundary_punct(c) && !is_closing_quote_or_bracket(c))
        .collect();
    if lead_chars.len() <= 4 {
        return true;
    }
    let comm_chars: Vec<char> = committed_suffix
        .chars()
        .filter(|&c| !c.is_whitespace() && !is_boundary_punct(c) && !is_closing_quote_or_bracket(c))
        .collect();
    if comm_chars.is_empty() {
        return false;
    }
    // Check if any >= 2-char slice of `lead_chars` appears near the end of `comm_chars`.
    let shared = lead_chars
        .windows(2)
        .filter(|w| comm_chars.windows(2).any(|cw| cw == *w))
        .count();
    shared >= 1
}

fn slice_text_and_tokens(
    raw_text: &str,
    trimmed_start: &str,
    mut strip_bytes: usize,
    tokens: &[TokenTiming],
) -> (String, Vec<TokenTiming>) {
    while strip_bytes < trimmed_start.len() {
        let Some(ch) = trimmed_start[strip_bytes..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            strip_bytes += ch.len_utf8();
        } else {
            break;
        }
    }
    let trimmed_text = trimmed_start[strip_bytes..].to_string();

    let tok_total_bytes: usize = tokens.iter().map(|t| t.text.len()).sum();
    let token_strip_bytes = if tok_total_bytes == raw_text.len() {
        strip_bytes + (raw_text.len() - trimmed_start.len())
    } else {
        strip_bytes
    };

    let mut new_tokens = Vec::new();
    let mut consumed = 0usize;
    for tok in tokens {
        let tok_end = consumed + tok.text.len();
        if tok_end <= token_strip_bytes {
            consumed = tok_end;
            continue;
        }
        if consumed < token_strip_bytes {
            let cut = tok.text.ceil_char_boundary(token_strip_bytes - consumed);
            let piece = tok.text[cut..].to_string();
            if !piece.is_empty() {
                new_tokens.push(TokenTiming {
                    text: piece,
                    time_ms: tok.time_ms,
                    confidence: tok.confidence,
                });
            }
        } else {
            new_tokens.push(tok.clone());
        }
        consumed = tok_end;
    }

    (trimmed_text, new_tokens)
}

/// Strip small duplicated boundary syllables/words or punctuation that bleed across an audio cut.
/// Respects word boundaries for space-delimited scripts (Latin, Arabic, Hangul, Cyrillic, Greek)
/// while allowing >= 2-char suffix-prefix matching for no-space scripts (Japanese, Chinese, Thai).
pub fn dedup_committed_overlap(
    committed: &str,
    new_text: &str,
    tokens: &[TokenTiming],
) -> (String, Vec<TokenTiming>) {
    let committed_t = committed.trim_end();
    let new_t = new_text.trim_start();
    if committed_t.is_empty() || new_t.is_empty() {
        return (new_t.to_string(), tokens.to_vec());
    }

    let committed_chars: Vec<char> = committed_t.chars().collect();
    let new_chars: Vec<char> = new_t.chars().collect();
    let max_overlap = committed_chars.len().min(new_chars.len()).min(20);

    let is_valid_overlap = |c_chars: &[char], n_chars: &[char], k: usize| -> bool {
        if c_chars[c_chars.len() - k..] != n_chars[..k] {
            return false;
        }
        let first_ch = n_chars[0];
        if is_no_space_script(first_ch) {
            return k >= 2;
        }
        let left_ok = c_chars.len() == k
            || c_chars[c_chars.len() - k - 1].is_whitespace()
            || is_boundary_punct(c_chars[c_chars.len() - k - 1]);
        let right_ok = n_chars.len() == k
            || n_chars[k].is_whitespace()
            || is_boundary_punct(n_chars[k])
            || is_closing_quote_or_bracket(n_chars[k]);
        left_ok && right_ok && k >= 2
    };

    let mut strip_chars = 0usize;
    for k in (2..=max_overlap).rev() {
        if is_valid_overlap(&committed_chars, &new_chars, k) {
            strip_chars = k;
            break;
        }
    }

    let committed_no_punct: Vec<char> = committed_t
        .trim_end_matches(|c| is_boundary_punct(c) || is_closing_quote_or_bracket(c))
        .chars()
        .collect();

    if strip_chars == 0 {
        let max_np = committed_no_punct.len().min(new_chars.len()).min(20);
        for k in (2..=max_np).rev() {
            if is_valid_overlap(&committed_no_punct, &new_chars, k) {
                strip_chars = k;
                if strip_chars < new_chars.len() && is_boundary_punct(new_chars[strip_chars]) {
                    strip_chars += 1;
                }
                break;
            }
        }
    }

    // Handle 1–2 char cut-edge artifact ahead of a strong (>= 3 char) suffix overlap,
    // e.g. committed `"〜なんですけど、"` + raw `"ん、ですけど、次の話"`.
    if strip_chars == 0 && new_chars.len() >= 5 {
        for skip in 1..=2usize {
            let sub = &new_chars[skip..];
            let max_sub = committed_no_punct.len().min(sub.len()).min(18);
            for k in (3..=max_sub).rev() {
                if is_valid_overlap(&committed_no_punct, sub, k) {
                    strip_chars = skip + k;
                    if strip_chars < new_chars.len() && is_boundary_punct(new_chars[strip_chars]) {
                        strip_chars += 1;
                    }
                    break;
                }
            }
            if strip_chars > 0 {
                break;
            }
        }
    }

    if strip_chars == 0
        && committed_chars
            .last()
            .map(|&c| is_boundary_punct(c) || is_closing_quote_or_bracket(c))
            .unwrap_or(false)
        && is_boundary_punct(new_chars[0])
    {
        strip_chars = 1;
    }

    if strip_chars == 0 {
        return (new_t.to_string(), tokens.to_vec());
    }

    let strip_bytes: usize = new_chars[..strip_chars]
        .iter()
        .map(|c| c.len_utf8())
        .sum();
    slice_text_and_tokens(new_text, new_t, strip_bytes, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_toks(pairs: &[(&str, u64)]) -> (String, Vec<TokenTiming>) {
        let mut text = String::new();
        let mut toks = Vec::new();
        for &(p, ms) in pairs {
            text.push_str(p);
            toks.push(TokenTiming {
                text: p.to_string(),
                time_ms: ms,
                confidence: 0.9,
            });
        }
        (text, toks)
    }

    #[test]
    fn trims_leading_unrecognized_noise_only_after_sustained_empty_passes() {
        let mut session = StreamingSession::new(None, 35_000);
        let loud_noise = vec![0.1_f32; SR * 3];
        let res = TranscriptionResult {
            text: String::new(),
            detected_language: Some("ja".into()),
            tokens: Vec::new(),
        };
        // First empty pass does not drop audio yet (tolerates transient empty flicker).
        let upd1 = session.on_live_result(&loud_noise, &res);
        assert!(upd1.newly_committed.is_none());
        assert_eq!(upd1.mutation, AudioMutation::None);

        // Second consecutive empty pass trims leading noise down to PRE_ROLL_MS.
        let upd2 = session.on_live_result(&loud_noise, &res);
        assert!(upd2.newly_committed.is_none());
        assert_eq!(
            upd2.mutation,
            AudioMutation::DropFront {
                cut_samples: SR * 3 - (PRE_ROLL_MS as usize * SAMPLES_PER_MS)
            }
        );
    }

    #[test]
    fn settles_finished_sentence_and_open_fragment_after_idle_pause() {
        // 1. Finished sentence settles cleanly after >= 2.0s idle past speech end (even in cafe noise!)
        let mut sess1 = StreamingSession::new(None, 35_000);
        let audio_4s = vec![0.05_f32; SR * 4]; // 1.4s + 0.5s pad = 1.9s -> idle = 2.1s >= 2.0s
        let (t1, tok1) = mk_toks(&[("こんにちは", 600), ("。", 1_400)]);
        let r1 = TranscriptionResult {
            text: t1,
            detected_language: None,
            tokens: tok1,
        };
        assert!(sess1.on_live_result(&audio_4s, &r1).newly_committed.is_none());
        let upd1 = sess1.on_live_result(&audio_4s, &r1);
        assert_eq!(upd1.newly_committed.as_deref(), Some("こんにちは。"));
        assert!(upd1.provisional_text.is_empty());
        assert_eq!(
            upd1.mutation,
            AudioMutation::DropFront {
                cut_samples: SR * 4 - (PRE_ROLL_MS as usize * SAMPLES_PER_MS)
            }
        );

        // 2. Open fragment (no period) stays editable at 4.0s (idle = 2.1s < 3.2s), then settles at 5.5s (idle = 3.6s)!
        let mut sess2 = StreamingSession::new(None, 35_000);
        let (t2, tok2) = mk_toks(&[("今日の会議", 600), ("なんだけど", 1_400)]);
        let r2 = TranscriptionResult {
            text: t2,
            detected_language: None,
            tokens: tok2,
        };
        assert!(sess2.on_live_result(&audio_4s, &r2).newly_committed.is_none());
        assert!(sess2.on_live_result(&audio_4s, &r2).newly_committed.is_none());

        let audio_5500 = vec![0.05_f32; SR * 5 + SR / 2];
        let upd2 = sess2.on_live_result(&audio_5500, &r2);
        assert_eq!(upd2.newly_committed.as_deref(), Some("今日の会議なんだけど"));
        assert!(upd2.provisional_text.is_empty());
    }

    #[test]
    fn commits_stable_sentence_and_keeps_active_tail_for_adjustment() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 10];
        let (text, tokens) = mk_toks(&[
            ("こんにちは", 400),
            ("。", 1_200),
            ("今日は", 2_200),
            ("いい天気ですね", 4_200),
            ("。", 4_800),
            ("音声認識を", 6_200),
            ("テストして", 7_500),
            ("います", 8_800),
        ]);
        let res = TranscriptionResult {
            text,
            detected_language: Some("ja".into()),
            tokens,
        };
        assert!(session.on_live_result(&audio, &res).newly_committed.is_none());

        let upd2 = session.on_live_result(&audio, &res);
        assert_eq!(
            upd2.newly_committed.as_deref(),
            Some("こんにちは。今日はいい天気ですね。")
        );
        assert_eq!(upd2.provisional_text, "音声認識をテストしています");
        match upd2.mutation {
            AudioMutation::DropFront { cut_samples } => {
                let cut_ms = (cut_samples as u64 * 1000) / SR as u64;
                // Pause >= 550ms -> must leave >= 300ms clean lead-in before 6_200ms (cut <= 5_900ms).
                assert!(
                    (4_200..=5_900).contains(&cut_ms),
                    "Expected safe pause cut before tail onset, got {cut_ms}ms"
                );
            }
            other => panic!("Expected DropFront, got {other:?}"),
        }
    }

    #[test]
    fn continuous_speech_cut_retains_left_overlap_anchor_and_aligns_cleanly() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 14];
        // Continuous Japanese speech with NO pause across `、` (last_word_ms=5_200, next_ms=5_450, gap=250ms < 550ms).
        let (text, tokens) = mk_toks(&[
            ("明日の午後の", 1_200),
            ("ミーティング", 3_000),
            ("なんです", 4_500),
            ("けど", 5_200),
            ("、", 5_350),
            ("ちょっと", 5_450),
            ("予定が", 7_200),
            ("重なっちゃって", 9_500),
            ("15時以降に", 11_800),
        ]);
        let res = TranscriptionResult {
            text,
            detected_language: Some("ja".into()),
            tokens,
        };
        assert!(session.on_live_result(&audio, &res).newly_committed.is_none());
        let upd = session.on_live_result(&audio, &res);
        assert_eq!(
            upd.newly_committed.as_deref(),
            Some("明日の午後のミーティングなんですけど、")
        );
        assert_eq!(upd.provisional_text, "ちょっと予定が重なっちゃって15時以降に");
        match upd.mutation {
            AudioMutation::DropFront { cut_samples } => {
                let cut_ms = (cut_samples as u64 * 1000) / SR as u64;
                // Continuous speech cut MUST stay strictly BEFORE `last_word_ms` (5_200ms)
                // so the onset of `ちょっと` (5_450ms) can NEVER be clipped!
                assert!(
                    (4_550..=5_050).contains(&cut_ms),
                    "Expected intentional overlap cut before last_word_ms (5200ms), got {cut_ms}ms"
                );
            }
            other => panic!("Expected DropFront, got {other:?}"),
        }

        // Next pass re-recognizes retained anchor `"けど、"` (or even a slightly shifted cut-edge
        // fragment `"ん、けど、"`) before `"ちょっと予定が…"`. Anchor alignment strips ONLY the lead!
        let next_audio = vec![0.02_f32; SR * 9];
        let (next_txt, next_toks) = mk_toks(&[
            ("ん、けど、", 300),
            ("ちょっと", 800),
            ("予定が", 2_100),
            ("重なっちゃって", 4_200),
            ("15時以降に変更できますか？", 7_000),
        ]);
        let upd_next = session.on_live_result(
            &next_audio,
            &TranscriptionResult {
                text: next_txt,
                detected_language: Some("ja".into()),
                tokens: next_toks,
            },
        );
        assert_eq!(
            upd_next.provisional_text,
            "ちょっと予定が重なっちゃって15時以降に変更できますか？"
        );
        assert_eq!(
            session.finalize(None),
            "明日の午後のミーティングなんですけど、ちょっと予定が重なっちゃって15時以降に変更できますか？"
        );
    }

    #[test]
    fn flicker_dropout_blocks_premature_commit_and_rescues_stable_text_on_finalize() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio_5s = vec![0.02_f32; SR * 5];
        let (full_txt, full_toks) = mk_toks(&[
            ("明日の会議", 600),
            ("について", 1_200),
            ("話します", 1_800),
            ("。", 2_100),
        ]);
        let full_res = TranscriptionResult {
            text: full_txt,
            detected_language: Some("ja".into()),
            tokens: full_toks,
        };
        // Pass 1 (3.2s): full text recognized (idle too short to settle yet).
        let audio_3200 = vec![0.02_f32; SR * 3 + SR / 5];
        let _ = session.on_live_result(&audio_3200, &full_res);
        // Pass 2 (3.5s): full text confirmed -> promoted to `best_stable_hyp`.
        let audio_3500 = vec![0.02_f32; SR * 3 + SR / 2];
        let _ = session.on_live_result(&audio_3500, &full_res);

        // Pass 3 (4.5s): transient empty flicker must NOT clear provisional text or drop audio!
        let empty_res = TranscriptionResult {
            text: String::new(),
            detected_language: Some("ja".into()),
            tokens: Vec::new(),
        };
        let upd_empty = session.on_live_result(&audio_5s, &empty_res);
        assert_eq!(upd_empty.provisional_text, "明日の会議について話します。");
        assert_eq!(upd_empty.mutation, AudioMutation::None);
        assert!(!session.can_skip_final_asr());

        // Pass 4 & 5 (5.0s): ASR flickers and drops the tail to `"明日の会議"` twice in a row!
        // Even with idle_ms >= 2.0s and 2 identical truncated passes, Settling MUST NOT commit the dropped text!
        let (drop_txt, drop_toks) = mk_toks(&[("明日の会議", 600), ("。", 900)]);
        let drop_res = TranscriptionResult {
            text: drop_txt,
            detected_language: Some("ja".into()),
            tokens: drop_toks,
        };
        let upd_d1 = session.on_live_result(&audio_5s, &drop_res);
        assert!(upd_d1.newly_committed.is_none());
        let upd_d2 = session.on_live_result(&audio_5s, &drop_res);
        assert!(
            upd_d2.newly_committed.is_none(),
            "Must not settle/commit a regressed hypothesis that dropped previously confirmed tail text"
        );
        assert!(!session.can_skip_final_asr());

        // Push-to-Talk release: even if the final pass also returns the truncated `"明日の会議"`,
        // `finalize()` rescues the complete confirmed hypothesis `"明日の会議について話します。"`.
        assert_eq!(
            session.finalize(Some("明日の会議")),
            "明日の会議について話します。"
        );
    }

    #[test]
    fn blocks_commit_when_edge_right_after_punctuation_is_wobbling() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 11];
        let (t1, tok1) = mk_toks(&[
            ("予測で入った", 1_800),
            ("。", 2_400),
            ("あ", 5_800),
            ("えっと", 8_200),
        ]);
        let (t2, tok2) = mk_toks(&[
            ("予測で入った", 1_800),
            ("。", 2_400),
            ("微妙な", 5_800),
            ("記号", 8_200),
        ]);
        let _ = session.on_live_result(
            &audio,
            &TranscriptionResult {
                text: t1,
                detected_language: None,
                tokens: tok1,
            },
        );
        let upd = session.on_live_result(
            &audio,
            &TranscriptionResult {
                text: t2,
                detected_language: None,
                tokens: tok2,
            },
        );
        assert!(
            upd.newly_committed.is_none(),
            "Must not commit at a boundary whose immediately following text is still wobbling"
        );
    }

    #[test]
    fn deduplicates_boundary_overlap_with_punctuation_shift_and_cut_artifact() {
        let (clean, _) = dedup_committed_overlap(
            "今日はいい天気ですね。",
            "ですね、音声認識のテストです。",
            &[],
        );
        assert_eq!(clean, "音声認識のテストです。");

        let (clean2, _) = dedup_committed_overlap("こんにちは。", "。今日は", &[]);
        assert_eq!(clean2, "今日は");

        let (clean_art, _) = dedup_committed_overlap(
            "ミーティングなんですけど、",
            "ん、ですけど、次の話です。",
            &[],
        );
        assert_eq!(clean_art, "次の話です。");

        let (en_dup, _) = dedup_committed_overlap("Hello world.", "world, how are you?", &[]);
        assert_eq!(en_dup, "how are you?");
        let (en_safe, _) = dedup_committed_overlap("I am working", "in the office", &[]);
        assert_eq!(en_safe, "in the office");
    }

    #[test]
    fn multilingual_boundaries_work_without_language_config() {
        // 1. English: skips "3.14" and "Dr.", splits cleanly at actual sentence end (>= 9.5s window)
        let mut en_sess = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 10];
        let (en_txt, en_toks) = mk_toks(&[
            ("Dr.", 500),
            (" Smith", 1_100),
            (" measured", 1_800),
            (" 3.", 2_400),
            ("14", 2_800),
            (".", 3_200),
            (" Now", 5_200),
            (" we", 6_400),
            (" continue", 8_000),
        ]);
        let en_res = TranscriptionResult {
            text: en_txt,
            detected_language: None,
            tokens: en_toks,
        };
        let _ = en_sess.on_live_result(&audio, &en_res);
        let upd_en = en_sess.on_live_result(&audio, &en_res);
        assert_eq!(upd_en.newly_committed.as_deref(), Some("Dr. Smith measured 3.14."));
        assert_eq!(upd_en.provisional_text, "Now we continue");

        // 2. Chinese fullwidth comma `，` at >= 13.5s with >= 3.8s tail horizon
        let mut zh_sess = StreamingSession::new(None, 35_000);
        let audio_14s = vec![0.02_f32; SR * 14];
        let (zh_txt, zh_toks) = mk_toks(&[
            ("今天", 1_000),
            ("天气", 2_400),
            ("很好", 4_200),
            ("，", 4_800),
            ("我们", 6_800),
            ("一起", 9_200),
            ("去散步", 12_000),
        ]);
        let zh_res = TranscriptionResult {
            text: zh_txt,
            detected_language: None,
            tokens: zh_toks,
        };
        let _ = zh_sess.on_live_result(&audio_14s, &zh_res);
        let upd_zh = zh_sess.on_live_result(&audio_14s, &zh_res);
        assert_eq!(upd_zh.newly_committed.as_deref(), Some("今天天气很好，"));
        assert_eq!(upd_zh.provisional_text, "我们一起去散步");

        // 3. Arabic question mark `؟`
        let mut ar_sess = StreamingSession::new(None, 35_000);
        let (ar_txt, ar_toks) = mk_toks(&[
            ("كيف", 800),
            (" حالك", 2_000),
            ("؟", 3_000),
            (" أنا", 5_400),
            (" بخير", 7_800),
        ]);
        let ar_res = TranscriptionResult {
            text: ar_txt,
            detected_language: None,
            tokens: ar_toks,
        };
        let _ = ar_sess.on_live_result(&audio, &ar_res);
        let upd_ar = ar_sess.on_live_result(&audio, &ar_res);
        assert_eq!(upd_ar.newly_committed.as_deref(), Some("كيف حالك؟"));
        assert_eq!(upd_ar.provisional_text, "أنا بخير");
    }

    #[test]
    fn rolling_buffer_preserves_new_audio_appended_during_inference() {
        let mut buf = RollingAudioBuffer::default();
        assert!(buf.is_empty());
        buf.push(&vec![1.0; SR * 6]);
        let (rev, _snap) = buf.snapshot();
        buf.mark_covered(rev, SR * 5);
        buf.push(&vec![2.0; SR]);
        assert_eq!(buf.uncovered_tail().len(), SR * 2);

        // Stale revision mutation is safely ignored.
        assert!(!buf.apply_mutation(rev + 99, &AudioMutation::DropFront { cut_samples: SR }));

        let applied = buf.apply_mutation(rev, &AudioMutation::DropFront { cut_samples: SR * 4 });
        assert!(applied);
        assert_eq!(buf.len(), SR * 3);
        assert_eq!(buf.samples[SR * 2], 2.0);
        assert_eq!(buf.uncovered_tail().len(), SR * 2);

        let all = buf.take_all();
        assert_eq!(all.len(), SR * 3);
        assert!(buf.is_empty());
    }

    #[test]
    fn dedup_committed_overlap_slices_multibyte_tokens_cleanly() {
        let (text, tokens) = mk_toks(&[("ですね、音声", 100), ("認識です。", 400)]);
        let (clean, new_toks) = dedup_committed_overlap("今日はいい天気ですね。", &text, &tokens);
        assert_eq!(clean, "音声認識です。");
        let joined: String = new_toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(joined, clean);
        assert_eq!(new_toks.len(), 2);
        assert_eq!(new_toks[0].time_ms, 100);
    }

    #[test]
    fn find_acoustic_cut_sample_picks_quiet_valley_with_safe_lead_in() {
        let mut audio = vec![0.5_f32; SR * 7];
        // Carve a quiet valley around 2.50s..2.70s between token k (1.8s) and k+1 (3.0s).
        let valley_start = 2_500 * SAMPLES_PER_MS;
        let valley_end = 2_700 * SAMPLES_PER_MS;
        for s in &mut audio[valley_start..valley_end] {
            *s = 0.0;
        }
        let (_, tokens) = mk_toks(&[("前半", 1_800), ("後半", 3_000)]);
        let cut = find_acoustic_cut_sample(&audio, &tokens, 0, false).expect("cut sample");
        assert!(
            (valley_start..=valley_end).contains(&cut),
            "expected cut inside quiet valley [{valley_start}, {valley_end}], got {cut}"
        );
    }

    #[test]
    fn finalize_uses_explicit_tail_or_provisional_and_dedups() {
        let mut s1 = StreamingSession::new(Some("最初。".to_string()), 35_000);
        let res = TranscriptionResult {
            text: "続きです。".to_string(),
            detected_language: None,
            tokens: Vec::new(),
        };
        let _ = s1.on_live_result(&vec![0.0; SR], &res);
        assert!(s1.has_any_text());
        assert_eq!(s1.finalize(None), "最初。続きです。");

        let mut s2 = StreamingSession::new(None, 35_000);
        s2.committed_segments.push("今日はいい天気ですね。".to_string());
        s2.active_anchor = Some(CommitAnchor {
            committed_suffix: "今日はいい天気ですね。".to_string(),
            expected_tail: String::new(),
        });
        assert_eq!(
            s2.finalize(Some("ですね、また明日。")),
            "今日はいい天気ですね。また明日。"
        );
    }

    #[test]
    fn dedup_committed_overlap_handles_leading_whitespace_with_tokens() {
        let (text, tokens) = mk_toks(&[("  ですね、", 100), ("続きです。", 400)]);
        let (clean, new_toks) = dedup_committed_overlap("今日はいい天気ですね。", &text, &tokens);
        assert_eq!(clean, "続きです。");
        let joined: String = new_toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(joined, clean);
    }

    #[test]
    fn no_space_phrase_pause_and_safety_ceiling_tiers() {
        // Tier 2 helper: Japanese particle -> content start, Chinese particle -> content, CJK<->Latin.
        assert!(is_no_space_phrase_boundary("今日は", "天気"));
        assert!(is_no_space_phrase_boundary("我们去了", "公园"));
        assert!(is_no_space_phrase_boundary("Apple", "シリコン"));
        assert!(!is_no_space_phrase_boundary("こんに", "ちは"));

        // Tier 3: clear breath pause (>= 550ms) without punctuation at >= 13.5s with >= 3.8s tail horizon.
        let mut sess_pause = StreamingSession::new(None, 35_000);
        let audio_14s = vec![0.02_f32; SR * 14];
        let (p_txt, p_toks) = mk_toks(&[
            ("最初の話題", 2_000),
            ("について", 2_400),
            ("次の話題を", 4_200),
            ("続けて", 10_800),
            ("話します", 11_300),
        ]);
        let res_p = TranscriptionResult {
            text: p_txt,
            detected_language: None,
            tokens: p_toks,
        };
        assert!(sess_pause.on_live_result(&audio_14s, &res_p).newly_committed.is_none());
        let upd_p = sess_pause.on_live_result(&audio_14s, &res_p);
        assert_eq!(upd_p.newly_committed.as_deref(), Some("最初の話題について"));
        assert_eq!(upd_p.provisional_text, "次の話題を続けて話します");

        // Remote provider fallback (no token timings) commits at safety ceiling.
        let mut sess_remote = StreamingSession::new(None, 8_000);
        let audio_8s = vec![0.02_f32; SR * 8];
        let res_remote = TranscriptionResult {
            text: "リモート音声認識の長い発話".to_string(),
            detected_language: None,
            tokens: Vec::new(),
        };
        let upd_r = sess_remote.on_live_result(&audio_8s, &res_remote);
        assert_eq!(
            upd_r.newly_committed.as_deref(),
            Some("リモート音声認識の長い発話")
        );
        assert!(upd_r.provisional_text.is_empty());
    }
}
