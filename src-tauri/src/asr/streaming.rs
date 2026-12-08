//! Speech Horizon streaming ASR controller driven by model token timestamps and LocalAgreement-2:
//!
//! 1. Empty: retain a 600 ms pre-roll, dropping leading unrecognized audio once >= 1.6 s.
//! 2. Settling: commit once the hypothesis is stable across 2 passes and idle past speech end
//!    (1.6 s after sentence punctuation, 2.8 s after an open clause), resetting to a 600 ms pre-roll.
//! 3. Active speech: commit earlier stable boundaries once their trailing horizon matures
//!    (2.2 s sentence, 3.6 s clause/pause, 4.5 s word/phrase).

use crate::asr::{join_transcript_segments, TokenTiming, TranscriptionResult};
use crate::audio::TARGET_SAMPLE_RATE;

const SR: usize = TARGET_SAMPLE_RATE as usize; // 16_000
const SAMPLES_PER_MS: usize = SR / 1000; // 16

/// Pre-roll kept at the live edge after trimming empty noise or settling a finished utterance.
pub const PRE_ROLL_MS: u64 = 600;
const SPEECH_END_PAD_MS: u64 = 500;
const LEAD_NOISE_TRIM_TRIGGER_MS: u64 = 1_600;
const SETTLE_SENTENCE_IDLE_MS: u64 = 1_600;
const SETTLE_FRAGMENT_IDLE_MS: u64 = 2_800;
const SENTENCE_HORIZON_MS: u64 = 2_200;
const SENTENCE_MIN_WINDOW_MS: u64 = 4_500;
const CLAUSE_HORIZON_MS: u64 = 3_600;
const CLAUSE_MIN_WINDOW_MS: u64 = 7_500;
const PHRASE_HORIZON_MS: u64 = 4_500;
const PHRASE_MIN_WINDOW_MS: u64 = 12_000;
const BOUNDARY_LOOKAHEAD_CHARS: usize = 2;
const SAFETY_MAX_AUDIO_MS: u64 = 22_000;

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

/// Stateful streaming text & segmentation controller for a single push-to-talk session.
pub struct StreamingSession {
    committed_segments: Vec<String>,
    prev_text: String,
    same_hyp_count: u32,
    provisional_text: String,
    post_commit_guard: bool,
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
            post_commit_guard: false,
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
        !self.provisional_text.is_empty() || !self.committed_segments.is_empty()
    }

    /// Process one live ASR result for `snap_samples` using the unified Speech Horizon model:
    /// 1. Empty -> trim unrecognized leading silence/noise down to 600ms pre-roll.
    /// 2. Settling -> once stable and idle past the last recognized token (1.6s sentence / 2.8s open),
    ///    commit cleanly and reset to 600ms pre-roll.
    /// 3. Active speech -> commit earlier stable boundaries once their trailing horizon has matured.
    pub fn on_live_result(
        &mut self,
        snap_samples: &[f32],
        result: &TranscriptionResult,
    ) -> StreamingUpdate {
        let snap_len = snap_samples.len();
        let snap_ms = (snap_len as u64 * 1000) / SR as u64;
        let raw_text = result.text.trim();

        // 1. Empty (silence or background noise): keep only 600ms pre-roll.
        if raw_text.is_empty() {
            return self.handle_empty(snap_len, snap_ms);
        }

        // Deduplicate any tiny boundary bleed right after a previous commit.
        let (effective_text, effective_tokens) = if self.post_commit_guard {
            let committed_now = self.committed_text();
            dedup_committed_overlap(&committed_now, raw_text, &result.tokens)
        } else {
            (raw_text.to_string(), result.tokens.clone())
        };

        if effective_text.is_empty() {
            return self.handle_empty(snap_len, snap_ms);
        }

        // LocalAgreement-2 stability tracking
        let lcp_bytes = longest_common_char_prefix_bytes(&self.prev_text, &effective_text);
        if effective_text == self.prev_text {
            self.same_hyp_count = self.same_hyp_count.saturating_add(1);
        } else {
            self.same_hyp_count = 1;
        }
        self.prev_text = effective_text.clone();

        let has_timings = !effective_tokens.is_empty();
        let last_tok_ms = effective_tokens
            .last()
            .map(|t| t.time_ms)
            .unwrap_or(snap_ms);
        let speech_end_est_ms = last_tok_ms.saturating_add(SPEECH_END_PAD_MS).min(snap_ms);
        let idle_ms = snap_ms.saturating_sub(speech_end_est_ms);

        // 2. Settling: user paused and hypothesis stopped changing -> commit cleanly!
        //    Works identically in quiet rooms and noisy cafes because `idle_ms` comes from ASR
        //    token timestamps, never RMS silence.
        if has_timings && self.same_hyp_count >= 2 {
            let settle_threshold = if ends_with_sentence_end(&effective_text) {
                SETTLE_SENTENCE_IDLE_MS
            } else {
                SETTLE_FRAGMENT_IDLE_MS
            };
            if idle_ms >= settle_threshold {
                self.committed_segments.push(effective_text.clone());
                self.prev_text.clear();
                self.same_hyp_count = 0;
                self.provisional_text.clear();
                self.post_commit_guard = true;

                let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
                let cut = snap_len.saturating_sub(keep);
                return StreamingUpdate {
                    newly_committed: Some(effective_text),
                    committed_text: self.committed_text(),
                    provisional_text: String::new(),
                    mutation: if cut >= SAMPLES_PER_MS * 400 {
                        AudioMutation::DropFront { cut_samples: cut }
                    } else {
                        AudioMutation::None
                    },
                };
            }
        }

        // 3. Active speech: commit earlier stable boundary once its trailing horizon has matured.
        if has_timings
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
                && let Some(cut_sample) =
                    find_acoustic_cut_sample(snap_samples, &effective_tokens, commit_tok_idx)
            {
                self.committed_segments.push(commit_piece.clone());
                self.provisional_text = tail_piece.clone();
                self.prev_text = tail_piece.clone();
                self.same_hyp_count = 1;
                self.post_commit_guard = true;
                return StreamingUpdate {
                    newly_committed: Some(commit_piece),
                    committed_text: self.committed_text(),
                    provisional_text: tail_piece,
                    mutation: AudioMutation::DropFront {
                        cut_samples: cut_sample,
                    },
                };
            }
        }

        // Fallback safety commit for remote providers without token timings at safety ceiling.
        if !has_timings && snap_ms >= self.safety_max_audio_ms {
            self.committed_segments.push(effective_text.clone());
            self.prev_text.clear();
            self.same_hyp_count = 0;
            self.provisional_text.clear();
            self.post_commit_guard = true;
            let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
            return StreamingUpdate {
                newly_committed: Some(effective_text),
                committed_text: self.committed_text(),
                provisional_text: String::new(),
                mutation: AudioMutation::DropFront {
                    cut_samples: snap_len.saturating_sub(keep),
                },
            };
        }

        self.provisional_text = effective_text;
        StreamingUpdate {
            newly_committed: None,
            committed_text: self.committed_text(),
            provisional_text: self.provisional_text.clone(),
            mutation: AudioMutation::None,
        }
    }

    fn handle_empty(&mut self, snap_len: usize, snap_ms: u64) -> StreamingUpdate {
        self.prev_text.clear();
        self.same_hyp_count = 0;
        self.provisional_text.clear();
        let mutation = if snap_ms >= LEAD_NOISE_TRIM_TRIGGER_MS {
            let keep = (PRE_ROLL_MS as usize * SAMPLES_PER_MS).min(snap_len);
            let cut = snap_len.saturating_sub(keep);
            if cut >= SAMPLES_PER_MS * 400 {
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

    /// Finalize the session on Push-to-Talk release with the final tail ASR text (or cached provisional).
    pub fn finalize(&mut self, final_tail_text: Option<&str>) -> String {
        let candidate = final_tail_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.provisional_text.trim());
        if !candidate.is_empty() {
            let clean = if self.post_commit_guard {
                let committed_now = self.committed_text();
                dedup_committed_overlap(&committed_now, candidate, &[]).0
            } else {
                candidate.to_string()
            };
            if !clean.is_empty() {
                self.committed_segments.push(clean);
            }
        }
        self.provisional_text.clear();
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

    let mut best_tier: u8 = 0; // 4=sentence, 3=clause/pause, 2=word/phrase, 1=safety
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

        // Tier 4 (Strong): Sentence-ending punctuation, matures after 2.2s tail horizon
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

        // Tier 3 (Medium): Clause punctuation OR clear acoustic breath pause (>= 320ms), matures after 3.6s tail horizon
        let has_pause_gap = next_ms >= last_word_ms.saturating_add(320);
        let has_clause_punct = match last_ch {
            Some(',' | ':') => !next_starts_digit,
            Some(c) if is_clause_punct(c) => true,
            _ => false,
        };
        let is_clause_or_pause = snap_ms >= CLAUSE_MIN_WINDOW_MS
            && tail_horizon_ms >= CLAUSE_HORIZON_MS
            && (has_clause_punct || has_pause_gap);

        // Tier 2 (Soft): Whitespace word boundary or no-space script phrase boundary, matures after 4.5s tail horizon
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

        // Tier 1 (Safety ceiling): Any stable token boundary at >= 22s keeping >= 3.5s tail
        let is_safety = snap_ms >= safety_max_audio_ms
            && tail_horizon_ms >= 3_500
            && (!is_punct_only(next_piece) || k + 2 >= tokens.len());

        let tier = if is_sentence {
            4
        } else if is_clause_or_pause {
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

/// Find the quietest acoustic valley sample index between committed token `k` and kept token `k + 1`.
pub(crate) fn find_acoustic_cut_sample(
    samples: &[f32],
    tokens: &[TokenTiming],
    k: usize,
) -> Option<usize> {
    let snap_len = samples.len();
    let next_ms = tokens.get(k + 1)?.time_ms;
    let last_word_ms = last_non_punct_time_ms(tokens, k);

    let (lo_ms, hi_ms) = if next_ms > last_word_ms + 500 {
        let lo = next_ms.saturating_sub(420).max(last_word_ms + 180);
        let hi = next_ms.saturating_sub(140).max(lo + 40);
        (lo, hi)
    } else {
        let mid = (last_word_ms + next_ms) / 2;
        let lo = mid.saturating_sub(120).max(last_word_ms);
        let hi = (mid + 120).min(next_ms.max(lo + 40));
        (lo, hi)
    };

    let lo_s = (lo_ms as usize * SAMPLES_PER_MS).min(snap_len);
    let hi_s = (hi_ms as usize * SAMPLES_PER_MS).min(snap_len);
    let min_keep_s = 1_600 * SAMPLES_PER_MS;
    let max_cut_s = snap_len.saturating_sub(min_keep_s);
    let lo_s = lo_s.min(max_cut_s);
    let hi_s = hi_s.min(max_cut_s);
    if hi_s < 600 * SAMPLES_PER_MS {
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
    if best_cut < 600 * SAMPLES_PER_MS {
        return None;
    }
    Some(best_cut)
}

/// Strip small duplicated boundary syllables/words or punctuation that occasionally bleed across an audio cut.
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
    let max_overlap = committed_chars.len().min(new_chars.len()).min(16);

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

    if strip_chars == 0 {
        let committed_no_punct: Vec<char> = committed_t
            .trim_end_matches(|c| is_boundary_punct(c) || is_closing_quote_or_bracket(c))
            .chars()
            .collect();
        let max_np = committed_no_punct.len().min(new_chars.len()).min(16);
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

    let mut strip_bytes: usize = new_chars[..strip_chars]
        .iter()
        .map(|c| c.len_utf8())
        .sum();
    while strip_bytes < new_t.len() {
        let Some(ch) = new_t[strip_bytes..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            strip_bytes += ch.len_utf8();
        } else {
            break;
        }
    }
    let trimmed_text = new_t[strip_bytes..].to_string();

    // Account for leading whitespace trimmed from `new_text` when `tokens` still carries it.
    let tok_total_bytes: usize = tokens.iter().map(|t| t.text.len()).sum();
    let token_strip_bytes = if tok_total_bytes == new_text.len() {
        strip_bytes + (new_text.len() - new_t.len())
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
    fn trims_leading_unrecognized_noise_even_with_high_amplitude() {
        let mut session = StreamingSession::new(None, 35_000);
        let loud_noise = vec![0.1_f32; SR * 3];
        let res = TranscriptionResult {
            text: String::new(),
            detected_language: Some("ja".into()),
            tokens: Vec::new(),
        };
        let upd = session.on_live_result(&loud_noise, &res);
        assert!(upd.newly_committed.is_none());
        assert_eq!(
            upd.mutation,
            AudioMutation::DropFront {
                cut_samples: SR * 3 - (PRE_ROLL_MS as usize * SAMPLES_PER_MS)
            }
        );
    }

    #[test]
    fn settles_finished_sentence_and_open_fragment_after_idle_pause() {
        // 1. Finished sentence settles cleanly after ~1.6s idle past speech end (even in cafe noise!)
        let mut sess1 = StreamingSession::new(None, 35_000);
        let audio_4s = vec![0.05_f32; SR * 4]; // loud noise after 1.5s speech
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

        // 2. Open fragment (no period) stays editable at 4.0s (idle = 2.1s < 2.8s), then settles at 5.0s (idle = 3.1s)!
        let mut sess2 = StreamingSession::new(None, 35_000);
        let (t2, tok2) = mk_toks(&[("今日の会議", 600), ("なんだけど", 1_400)]);
        let r2 = TranscriptionResult {
            text: t2,
            detected_language: None,
            tokens: tok2,
        };
        assert!(sess2.on_live_result(&audio_4s, &r2).newly_committed.is_none());
        assert!(sess2.on_live_result(&audio_4s, &r2).newly_committed.is_none());

        let audio_5s = vec![0.05_f32; SR * 5];
        let upd2 = sess2.on_live_result(&audio_5s, &r2);
        assert_eq!(upd2.newly_committed.as_deref(), Some("今日の会議なんだけど"));
        assert!(upd2.provisional_text.is_empty());
    }

    #[test]
    fn commits_stable_sentence_and_keeps_active_tail_for_adjustment() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 8];
        let (text, tokens) = mk_toks(&[
            ("こんにちは", 400),
            ("。", 1_200),
            ("今日は", 2_000),
            ("いい天気ですね", 3_200),
            ("。", 3_800),
            ("音声認識を", 5_200),
            ("テストして", 6_500),
            ("います", 7_400),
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
                assert!(
                    (3_600..=5_200).contains(&cut_ms),
                    "Expected cut between sentence 2 and tail, got {cut_ms}ms"
                );
            }
            other => panic!("Expected DropFront, got {other:?}"),
        }
    }

    #[test]
    fn blocks_commit_when_edge_right_after_punctuation_is_wobbling() {
        let mut session = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 7];
        let (t1, tok1) = mk_toks(&[
            ("予測で入った", 1_200),
            ("。", 1_800),
            ("あ", 3_800),
            ("えっと", 5_800),
        ]);
        let (t2, tok2) = mk_toks(&[
            ("予測で入った", 1_200),
            ("。", 1_800),
            ("微妙な", 3_800),
            ("記号", 5_800),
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
    fn deduplicates_boundary_overlap_with_punctuation_shift() {
        let (clean, _) = dedup_committed_overlap(
            "今日はいい天気ですね。",
            "ですね、音声認識のテストです。",
            &[],
        );
        assert_eq!(clean, "音声認識のテストです。");

        let (clean2, _) = dedup_committed_overlap("こんにちは。", "。今日は", &[]);
        assert_eq!(clean2, "今日は");

        let (en_dup, _) = dedup_committed_overlap("Hello world.", "world, how are you?", &[]);
        assert_eq!(en_dup, "how are you?");
        let (en_safe, _) = dedup_committed_overlap("I am working", "in the office", &[]);
        assert_eq!(en_safe, "in the office");
    }

    #[test]
    fn multilingual_boundaries_work_without_language_config() {
        // 1. English: skips "3.14" and "Dr.", splits cleanly at actual sentence end
        let mut en_sess = StreamingSession::new(None, 35_000);
        let audio = vec![0.02_f32; SR * 8];
        let (en_txt, en_toks) = mk_toks(&[
            ("Dr.", 500),
            (" Smith", 900),
            (" measured", 1_400),
            (" 3.", 1_900),
            ("14", 2_200),
            (".", 2_600),
            (" Now", 4_400),
            (" we", 5_200),
            (" continue", 6_500),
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

        // 2. Chinese fullwidth comma `，` at >= 7.5s with >= 3.6s tail horizon
        let mut zh_sess = StreamingSession::new(None, 35_000);
        let audio_9s = vec![0.02_f32; SR * 9];
        let (zh_txt, zh_toks) = mk_toks(&[
            ("今天", 600),
            ("天气", 1_400),
            ("很好", 2_400),
            ("，", 3_000),
            ("我们", 5_200),
            ("一起", 6_600),
            ("去散步", 8_000),
        ]);
        let zh_res = TranscriptionResult {
            text: zh_txt,
            detected_language: None,
            tokens: zh_toks,
        };
        let _ = zh_sess.on_live_result(&audio_9s, &zh_res);
        let upd_zh = zh_sess.on_live_result(&audio_9s, &zh_res);
        assert_eq!(upd_zh.newly_committed.as_deref(), Some("今天天气很好，"));
        assert_eq!(upd_zh.provisional_text, "我们一起去散步");

        // 3. Arabic question mark `؟`
        let mut ar_sess = StreamingSession::new(None, 35_000);
        let (ar_txt, ar_toks) = mk_toks(&[
            ("كيف", 600),
            (" حالك", 1_500),
            ("؟", 2_400),
            (" أنا", 4_800),
            (" بخير", 6_400),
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
    fn find_acoustic_cut_sample_picks_quiet_valley_between_tokens() {
        let mut audio = vec![0.5_f32; SR * 6];
        // Carve a quiet valley around 2.60s..2.80s between token k (1.8s) and k+1 (3.0s).
        let valley_start = 2_600 * SAMPLES_PER_MS;
        let valley_end = 2_800 * SAMPLES_PER_MS;
        for s in &mut audio[valley_start..valley_end] {
            *s = 0.0;
        }
        let (_, tokens) = mk_toks(&[("前半", 1_800), ("後半", 3_000)]);
        let cut = find_acoustic_cut_sample(&audio, &tokens, 0).expect("cut sample");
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
        s2.post_commit_guard = true;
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

        // Tier 3: clear breath pause (>= 320ms) without punctuation at >= 7.5s with >= 3.6s tail horizon.
        let mut sess_pause = StreamingSession::new(None, 35_000);
        let audio_9s = vec![0.02_f32; SR * 9];
        let (p_txt, p_toks) = mk_toks(&[
            ("最初の話題", 1_000),
            ("について", 2_000),
            ("次の話題を", 3_200),
            ("続けて", 6_500),
            ("話します", 7_500),
        ]);
        let res_p = TranscriptionResult {
            text: p_txt,
            detected_language: None,
            tokens: p_toks,
        };
        assert!(sess_pause.on_live_result(&audio_9s, &res_p).newly_committed.is_none());
        let upd_p = sess_pause.on_live_result(&audio_9s, &res_p);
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
