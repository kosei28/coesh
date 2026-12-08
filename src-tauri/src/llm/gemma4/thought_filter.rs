//! Streaming and batch stripping of Gemma 4 / reasoning thought channels.

const THOUGHT_TAG_PAIRS: [(&str, &str); 3] = [
    ("<|channel>", "<channel|>"),
    ("<|thought>", "<thought|>"),
    ("<think>", "</think>"),
];

pub struct ThoughtStreamFilter {
    buf: String,
    active_end_tag: Option<&'static str>,
    emitted_any: bool,
}

pub struct FilterOutput {
    /// True when an orphan closing tag was seen, signaling that previously emitted text was thought.
    pub reset: bool,
    pub text: Option<String>,
}

impl ThoughtStreamFilter {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            active_end_tag: None,
            emitted_any: false,
        }
    }

    pub fn new_inside_thought(end_tag: &'static str) -> Self {
        Self {
            buf: String::new(),
            active_end_tag: Some(end_tag),
            emitted_any: false,
        }
    }

    pub fn active_end_tag(&self) -> Option<&'static str> {
        self.active_end_tag
    }

    pub fn push(&mut self, piece: &str) -> FilterOutput {
        self.buf.push_str(piece);
        let mut out = String::new();
        let mut reset = false;

        loop {
            if let Some(end_tag) = self.active_end_tag {
                if let Some(end_idx) = self.buf.find(end_tag) {
                    self.buf.drain(..end_idx + end_tag.len());
                    self.active_end_tag = None;
                    if !self.emitted_any {
                        drain_leading_newlines(&mut self.buf);
                    }
                    continue;
                }
                let keep = end_tag.len();
                if self.buf.len() > keep * 2 {
                    let drop_to = self.buf.floor_char_boundary(self.buf.len() - keep);
                    self.buf.drain(..drop_to);
                }
                break;
            }

            let earliest_start = THOUGHT_TAG_PAIRS
                .iter()
                .filter_map(|&(start, end)| self.buf.find(start).map(|idx| (idx, start, Some(end))))
                .min_by_key(|&(idx, _, _)| idx);
            let earliest_orphan_end = THOUGHT_TAG_PAIRS
                .iter()
                .filter_map(|&(_, end)| self.buf.find(end).map(|idx| (idx, end, None)))
                .min_by_key(|&(idx, _, _)| idx);

            let earliest = match (earliest_start, earliest_orphan_end) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };

            if let Some((idx, tag, maybe_end)) = earliest {
                if let Some(end) = maybe_end {
                    if idx > 0 {
                        out.push_str(&self.buf[..idx]);
                    }
                    self.buf.drain(..idx + tag.len());
                    self.active_end_tag = Some(end);
                } else {
                    out.clear();
                    self.buf.drain(..idx + tag.len());
                    drain_leading_newlines(&mut self.buf);
                    self.emitted_any = false;
                    reset = true;
                }
                continue;
            }

            if let Some(lt_idx) = self.buf.rfind('<') {
                let tail = &self.buf[lt_idx..];
                let maybe_tag_prefix = THOUGHT_TAG_PAIRS
                    .iter()
                    .any(|&(start, end)| start.starts_with(tail) || end.starts_with(tail));
                if maybe_tag_prefix {
                    if lt_idx > 0 {
                        out.push_str(&self.buf[..lt_idx]);
                        self.buf.drain(..lt_idx);
                    }
                    break;
                }
            }

            out.push_str(&self.buf);
            self.buf.clear();
            break;
        }

        let text = if !self.emitted_any {
            let trimmed = out.trim_start_matches(['\n', '\r']);
            if trimmed.is_empty() {
                None
            } else {
                self.emitted_any = true;
                Some(trimmed.to_string())
            }
        } else if out.is_empty() {
            None
        } else {
            Some(out)
        };

        FilterOutput { reset, text }
    }

    pub fn finish(&mut self) -> Option<String> {
        if self.active_end_tag.is_some() || self.buf.is_empty() {
            self.buf.clear();
            return None;
        }
        let rem = std::mem::take(&mut self.buf);
        let cleaned = if !self.emitted_any {
            rem.trim_start_matches(['\n', '\r']).to_string()
        } else {
            rem
        };
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }
}

impl Default for ThoughtStreamFilter {
    fn default() -> Self {
        Self::new()
    }
}

fn drain_leading_newlines(buf: &mut String) {
    let trimmed_len = buf.len() - buf.trim_start_matches(['\n', '\r']).len();
    if trimmed_len > 0 {
        buf.drain(..trimmed_len);
    }
}

pub fn strip_thought_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    for &(start_tag, end_tag) in &THOUGHT_TAG_PAIRS {
        while let Some(start) = out.find(start_tag) {
            if let Some(rel_end) = out[start..].find(end_tag) {
                let end = start + rel_end + end_tag.len();
                out.replace_range(start..end, "");
            } else {
                out.truncate(start);
                break;
            }
        }
        while let Some(end_idx) = out.find(end_tag) {
            out.drain(..end_idx + end_tag.len());
        }
    }
    out.replace("<turn|>", "")
        .replace("<eos>", "")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_stream(mut filter: ThoughtStreamFilter, chunks: &[&str]) -> (String, u32) {
        let mut streamed = String::new();
        let mut resets = 0u32;
        for &chunk in chunks {
            let res = filter.push(chunk);
            if res.reset {
                resets += 1;
                streamed.clear();
            }
            if let Some(c) = res.text {
                streamed.push_str(&c);
            }
        }
        if let Some(tail) = filter.finish() {
            streamed.push_str(&tail);
        }
        (streamed, resets)
    }

    #[test]
    fn filters_split_thought_tags_across_chunks() {
        let (out, resets) = run_stream(
            ThoughtStreamFilter::new(),
            &["<|chan", "nel>thought\n計画", "<chan", "nel|>\n", "丁寧な", "表現です。"],
        );
        assert_eq!(out, "丁寧な表現です。");
        assert_eq!(resets, 0);

        let (out2, _) = run_stream(
            ThoughtStreamFilter::new(),
            &["<thi", "nk>internal</th", "ink>\n\n最終出力"],
        );
        assert_eq!(out2, "最終出力");
    }

    #[test]
    fn inside_thought_mode_suppresses_until_end_tag() {
        let (out, resets) = run_stream(
            ThoughtStreamFilter::new_inside_thought("<channel|>"),
            &["step 1\nstep 2", "<channel|>\n", "回答"],
        );
        assert_eq!(out, "回答");
        assert_eq!(resets, 0);

        // Unclosed thought discards buffered text on finish.
        let (unclosed, _) = run_stream(
            ThoughtStreamFilter::new_inside_thought("<channel|>"),
            &["never closed"],
        );
        assert!(unclosed.is_empty());
    }

    #[test]
    fn orphan_closing_tag_emits_reset_and_preserves_subsequent_answer() {
        let (out, resets) = run_stream(
            ThoughtStreamFilter::new(),
            &["leaked thought", "<channel|>\n", "本回答"],
        );
        assert_eq!(resets, 1);
        assert_eq!(out, "本回答");
    }

    #[test]
    fn non_tag_angle_brackets_pass_through_intact() {
        let (out, resets) = run_stream(ThoughtStreamFilter::new(), &["a < b && c < d"]);
        assert_eq!(resets, 0);
        assert_eq!(out, "a < b && c < d");
    }

    #[test]
    fn strip_thought_blocks_handles_closed_unclosed_orphan_and_control_tokens() {
        assert_eq!(
            strip_thought_blocks("<|channel>thought\nplan<channel|>\n答え<turn|>"),
            "答え"
        );
        assert_eq!(strip_thought_blocks("prefix<think>unclosed"), "prefix");
        assert_eq!(strip_thought_blocks("orphan</think>  clean<eos>"), "clean");
    }
}
