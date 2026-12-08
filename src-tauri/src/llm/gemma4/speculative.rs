//! Pure CPU helpers for KV prefix matching, Prompt Lookup drafting, and logit sampling.

#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Find up to `max_draft` continuation tokens from `source` (the tokenized `<selected_text>`)
/// by matching the longest recent suffix (`4`, `3`, or `2` tokens) of `recent`.
pub fn lookup_prompt_draft(source: &[u32], recent: &[u32], max_draft: usize) -> Vec<u32> {
    if source.len() < 2 || recent.is_empty() || max_draft == 0 {
        return Vec::new();
    }
    let max_ngram = recent.len().min(4);
    if max_ngram < 2 {
        return Vec::new();
    }
    for ngram in (2..=max_ngram).rev() {
        if source.len() <= ngram {
            continue;
        }
        let needle = &recent[recent.len() - ngram..];
        for i in 0..=(source.len() - ngram - 1) {
            if &source[i..i + ngram] == needle {
                let start = i + ngram;
                let end = (start + max_draft).min(source.len());
                return source[start..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// Sample a token ID from softcapped logits using greedy argmax (`temp <= 0.01`)
/// or allocation-free top-k (40) + top-p (0.95) nucleus sampling.
pub fn sample_logits_slice(logits: &[f32], temp: f32, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temp <= 0.01 {
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        return best_id;
    }

    const TOP_K: usize = 40;
    let mut top: [(f32, u32); TOP_K] = [(f32::NEG_INFINITY, 0); TOP_K];
    let mut min_val = f32::NEG_INFINITY;
    let mut min_idx = 0usize;

    for (i, &v) in logits.iter().enumerate() {
        if v > min_val {
            top[min_idx] = (v, i as u32);
            let mut mv = top[0].0;
            let mut mi = 0;
            for (k, &(tv, _)) in top.iter().enumerate().skip(1) {
                if tv < mv {
                    mv = tv;
                    mi = k;
                }
            }
            min_val = mv;
            min_idx = mi;
        }
    }

    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    let max_logit = top[0].0;
    if !max_logit.is_finite() {
        return top[0].1;
    }
    let inv_t = 1.0f32 / temp.max(1e-4);

    let mut probs = [0.0f32; TOP_K];
    let mut sum = 0.0f32;
    for (i, &(v, _)) in top.iter().enumerate() {
        if !v.is_finite() {
            break;
        }
        let p = ((v - max_logit) * inv_t).exp();
        probs[i] = p;
        sum += p;
    }
    if sum <= 0.0 {
        return top[0].1;
    }
    for p in &mut probs {
        *p /= sum;
    }

    const TOP_P: f32 = 0.95;
    let mut cum = 0.0f32;
    let mut keep = TOP_K;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= TOP_P {
            keep = i + 1;
            break;
        }
    }
    let renorm: f32 = probs[..keep].iter().sum();

    // xorshift64*
    if *rng == 0 {
        *rng = 0x9E37_79B9_7F4A_7C15;
    }
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let r = ((*rng).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / ((1u64 << 53) as f64);
    let target = (r as f32) * renorm;
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += probs[i];
        if acc >= target {
            return top[i].1;
        }
    }
    top[keep - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_prefix_len_counts_matching_leading_tokens() {
        assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
    }

    #[test]
    fn lookup_prompt_draft_prefers_longest_ngram_and_caps_length() {
        // Source contains both a 2-gram match [10, 11] -> [99] and a 3-gram match [9, 10, 11] -> [12, 13, 14].
        let source = [10, 11, 99, 9, 10, 11, 12, 13, 14];
        let recent = [8, 9, 10, 11];
        assert_eq!(lookup_prompt_draft(&source, &recent, 5), vec![12, 13, 14]);
        assert_eq!(lookup_prompt_draft(&source, &recent, 2), vec![12, 13]);
        assert!(lookup_prompt_draft(&source, &[10], 4).is_empty());
        assert!(lookup_prompt_draft(&source, &recent, 0).is_empty());
        assert!(lookup_prompt_draft(&[10, 11], &[10, 11], 4).is_empty());
    }

    #[test]
    fn sample_logits_slice_greedy_and_nucleus_sampling() {
        let mut rng = 0u64;
        assert_eq!(sample_logits_slice(&[], 0.0, &mut rng), 0);

        let logits = [f32::NEG_INFINITY, 1.5, f32::NAN, 4.2, 3.0];
        assert_eq!(sample_logits_slice(&logits, 0.0, &mut rng), 3);

        // Temperature > 0.01 with rng=0 initializes xorshift64* and returns a valid finite index.
        let mut rng_a = 0u64;
        let mut rng_b = 0u64;
        let pick_a = sample_logits_slice(&logits, 0.5, &mut rng_a);
        let pick_b = sample_logits_slice(&logits, 0.5, &mut rng_b);
        assert_eq!(pick_a, pick_b);
        assert_ne!(rng_a, 0);
        assert!(matches!(pick_a, 1 | 3 | 4));
    }
}
