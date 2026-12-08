//! Compact flat-arena Gemma 4 BPE tokenizer and incremental UTF-8 stream decoder.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

const EMPTY_SLOT: u32 = u32::MAX;

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn hash_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in a {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x100000001b3);
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Clone, Copy)]
struct MergeSlot {
    offset: u32,
    left_len: u16,
    right_len: u16,
    rank: u32,
}

impl MergeSlot {
    const EMPTY: Self = Self {
        offset: 0,
        left_len: 0,
        right_len: 0,
        rank: EMPTY_SLOT,
    };
}

/// Zero-allocation-per-token Gemma 4 BPE tokenizer backed by flat byte arenas.
pub struct Gemma4Tokenizer {
    tokens_arena: Vec<u8>,
    token_spans: Vec<(u32, u32)>,
    token_types: Vec<u8>,
    token_table: Vec<u32>,
    token_mask: usize,
    merges_arena: Vec<u8>,
    merge_table: Vec<MergeSlot>,
    merge_mask: usize,
    /// Control / user-defined / unknown special tokens sorted longest-first.
    special_tokens: Vec<u32>,
    byte_tokens: [u32; 256],
    pub bos_id: u32,
    pub eos_id: u32,
    pub turn_end_id: Option<u32>,
    pub add_bos: bool,
    pub escape_whitespaces: bool,
}

impl Gemma4Tokenizer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        tokens_arena: Vec<u8>,
        token_spans: Vec<(u32, u32)>,
        mut token_types: Vec<u8>,
        merges_arena: Vec<u8>,
        merge_entries: Vec<(u32, u16, u16, u32)>,
        bos_id: u32,
        eos_id: u32,
        add_bos: bool,
    ) -> Self {
        let n_vocab = token_spans.len();
        let tok_cap = (n_vocab * 2).next_power_of_two();
        let token_mask = tok_cap - 1;
        let mut token_table = vec![EMPTY_SLOT; tok_cap];
        let mut special_tokens = Vec::new();
        let mut byte_tokens = [EMPTY_SLOT; 256];
        let mut turn_end_id = None;

        if token_types.len() < n_vocab {
            token_types.resize(n_vocab, 1);
        }

        for id in 0..n_vocab {
            let (off, len) = token_spans[id];
            let bytes = &tokens_arena[off as usize..(off + len) as usize];
            if !bytes.is_empty() {
                let mut slot = (hash_bytes(bytes) as usize) & token_mask;
                while token_table[slot] != EMPTY_SLOT {
                    let (eoff, elen) = token_spans[token_table[slot] as usize];
                    if &tokens_arena[eoff as usize..(eoff + elen) as usize] == bytes {
                        break;
                    }
                    slot = (slot + 1) & token_mask;
                }
                if token_table[slot] == EMPTY_SLOT {
                    token_table[slot] = id as u32;
                }
            }
            let ttype = token_types[id];
            if (ttype == 2 || ttype == 3 || ttype == 4) && !bytes.is_empty() {
                special_tokens.push(id as u32);
            }
            if ttype == 6
                && bytes.len() == 6
                && &bytes[..3] == b"<0x"
                && bytes[5] == b'>'
                && let Ok(hex) = std::str::from_utf8(&bytes[3..5])
                && let Ok(b) = u8::from_str_radix(hex, 16)
            {
                byte_tokens[b as usize] = id as u32;
            }
            if bytes == b"<turn|>" {
                turn_end_id = Some(id as u32);
            }
        }

        special_tokens.sort_by(|&a, &b| {
            let la = token_spans[a as usize].1;
            let lb = token_spans[b as usize].1;
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        let merge_cap = (merge_entries.len().max(16) * 2).next_power_of_two();
        let merge_mask = merge_cap - 1;
        let mut merge_table = vec![MergeSlot::EMPTY; merge_cap];
        for (offset, left_len, right_len, rank) in merge_entries {
            let base = offset as usize;
            let ll = left_len as usize;
            let rl = right_len as usize;
            let left = &merges_arena[base..base + ll];
            let right = &merges_arena[base + ll..base + ll + rl];
            let mut slot = (hash_pair(left, right) as usize) & merge_mask;
            while merge_table[slot].rank != EMPTY_SLOT {
                let s = merge_table[slot];
                if s.left_len == left_len && s.right_len == right_len {
                    let sb = s.offset as usize;
                    if &merges_arena[sb..sb + ll] == left
                        && &merges_arena[sb + ll..sb + ll + rl] == right
                    {
                        break;
                    }
                }
                slot = (slot + 1) & merge_mask;
            }
            if merge_table[slot].rank == EMPTY_SLOT {
                merge_table[slot] = MergeSlot {
                    offset,
                    left_len,
                    right_len,
                    rank,
                };
            }
        }

        Self {
            tokens_arena,
            token_spans,
            token_types,
            token_table,
            token_mask,
            merges_arena,
            merge_table,
            merge_mask,
            special_tokens,
            byte_tokens,
            bos_id,
            eos_id,
            turn_end_id,
            add_bos,
            escape_whitespaces: true,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.token_spans.len()
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let Some(&(off, len)) = self.token_spans.get(id as usize) else {
            return &[];
        };
        &self.tokens_arena[off as usize..(off + len) as usize]
    }

    #[inline]
    pub fn token_str(&self, id: u32) -> &str {
        std::str::from_utf8(self.token_bytes(id)).unwrap_or("")
    }

    #[inline]
    pub fn token_type(&self, id: u32) -> u8 {
        self.token_types.get(id as usize).copied().unwrap_or(1)
    }

    #[inline]
    pub fn is_eog(&self, id: u32) -> bool {
        id == self.eos_id || self.turn_end_id == Some(id)
    }

    #[inline]
    pub fn text_to_id(&self, bytes: &[u8]) -> Option<u32> {
        let mut idx = (hash_bytes(bytes) as usize) & self.token_mask;
        loop {
            let id = self.token_table[idx];
            if id == EMPTY_SLOT {
                return None;
            }
            if self.token_bytes(id) == bytes {
                return Some(id);
            }
            idx = (idx + 1) & self.token_mask;
        }
    }

    #[inline]
    fn find_merge_rank(&self, left: &[u8], right: &[u8]) -> Option<u32> {
        let mut idx = (hash_pair(left, right) as usize) & self.merge_mask;
        loop {
            let slot = self.merge_table[idx];
            if slot.rank == EMPTY_SLOT {
                return None;
            }
            if slot.left_len as usize == left.len() && slot.right_len as usize == right.len() {
                let base = slot.offset as usize;
                let ll = slot.left_len as usize;
                let rl = slot.right_len as usize;
                if &self.merges_arena[base..base + ll] == left
                    && &self.merges_arena[base + ll..base + ll + rl] == right
                {
                    return Some(slot.rank);
                }
            }
            idx = (idx + 1) & self.merge_mask;
        }
    }

    /// Encode UTF-8 text into Gemma 4 token IDs.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        if add_special && self.add_bos {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }

        enum Frag<'a> {
            Raw(&'a str),
            Tok(u32),
        }
        let mut frags: Vec<Frag<'_>> = vec![Frag::Raw(text)];

        for &sid in &self.special_tokens {
            let stype = self.token_type(sid);
            if !parse_special && (stype == 3 || stype == 2) {
                continue;
            }
            let pat = self.token_str(sid);
            if pat.is_empty() || !text.contains(pat) {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for frag in frags {
                match frag {
                    Frag::Tok(t) => next.push(Frag::Tok(t)),
                    Frag::Raw(s) => {
                        let mut rem = s;
                        while let Some(pos) = rem.find(pat) {
                            if pos > 0 {
                                next.push(Frag::Raw(&rem[..pos]));
                            }
                            next.push(Frag::Tok(sid));
                            rem = &rem[pos + pat.len()..];
                        }
                        if !rem.is_empty() {
                            next.push(Frag::Raw(rem));
                        }
                    }
                }
            }
            frags = next;
        }

        for frag in frags {
            match frag {
                Frag::Tok(t) => out.push(t),
                Frag::Raw(raw) => {
                    if self.escape_whitespaces && raw.contains(' ') {
                        let escaped = raw.replace(' ', "\u{2581}");
                        self.bpe_tokenize_text(&escaped, &mut out);
                    } else {
                        self.bpe_tokenize_text(raw, &mut out);
                    }
                }
            }
        }

        out
    }

    fn bpe_tokenize_text(&self, text: &str, out: &mut Vec<u32>) {
        // Pre-split strictly on `[^\n]+|[\n]+` (SPM-style BPE).
        let bytes = text.as_bytes();
        let mut start = 0usize;
        while start < bytes.len() {
            let is_nl = bytes[start] == b'\n';
            let mut end = start + 1;
            while end < bytes.len() && (bytes[end] == b'\n') == is_nl {
                end += 1;
            }
            let word = &text[start..end];
            if is_nl {
                // Multi-newline tokens are not represented in space-delimited BPE merges, so check vocab directly.
                if let Some(id) = self.text_to_id(word.as_bytes()) {
                    out.push(id);
                } else {
                    self.bpe_word(word, out);
                }
            } else {
                self.bpe_word(word, out);
            }
            start = end;
        }
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        let wb = word.as_bytes();
        if wb.is_empty() {
            return;
        }

        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }

        #[derive(Clone, Copy, Eq, PartialEq)]
        struct Bigram {
            rank: u32,
            left: usize,
            right: usize,
            len: usize,
        }

        impl Ord for Bigram {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .rank
                    .cmp(&self.rank)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut syms: Vec<Sym> = Vec::with_capacity(word.chars().count());
        let mut off = 0usize;
        for ch in word.chars() {
            let clen = ch.len_utf8();
            let idx = syms.len() as isize;
            let next = if off + clen == wb.len() { -1 } else { idx + 1 };
            syms.push(Sym {
                start: off,
                len: clen,
                prev: idx - 1,
                next,
            });
            off += clen;
        }

        let mut heap: BinaryHeap<Bigram> = BinaryHeap::with_capacity(syms.len());
        let push_pair = |left: isize, right: isize, syms: &[Sym], heap: &mut BinaryHeap<Bigram>| {
            if left < 0 || right < 0 {
                return;
            }
            let l = left as usize;
            let r = right as usize;
            let ls = &wb[syms[l].start..syms[l].start + syms[l].len];
            let rs = &wb[syms[r].start..syms[r].start + syms[r].len];
            if let Some(rank) = self.find_merge_rank(ls, rs) {
                heap.push(Bigram {
                    rank,
                    left: l,
                    right: r,
                    len: ls.len() + rs.len(),
                });
            }
        };

        for i in 1..syms.len() {
            push_pair((i - 1) as isize, i as isize, &syms, &mut heap);
        }

        while let Some(bg) = heap.pop() {
            if syms[bg.left].len == 0
                || syms[bg.right].len == 0
                || syms[bg.left].next != bg.right as isize
                || syms[bg.left].len + syms[bg.right].len != bg.len
            {
                continue;
            }
            syms[bg.left].len += syms[bg.right].len;
            syms[bg.right].len = 0;
            let next = syms[bg.right].next;
            syms[bg.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = bg.left as isize;
            }
            let prev = syms[bg.left].prev;
            push_pair(prev, bg.left as isize, &syms, &mut heap);
            push_pair(bg.left as isize, next, &syms, &mut heap);
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let sym = syms[cur as usize];
            if sym.len > 0 {
                let slice = &wb[sym.start..sym.start + sym.len];
                if let Some(id) = self.text_to_id(slice) {
                    out.push(id);
                } else {
                    for &b in slice {
                        let btok = self.byte_tokens[b as usize];
                        if btok != EMPTY_SLOT {
                            out.push(btok);
                        }
                    }
                }
            }
            cur = sym.next;
        }
    }

    /// Append decoded UTF-8 bytes for `id` (unescaping `▁` -> `' '` and `<0xXX>` -> raw byte).
    pub fn decode_token_into(&self, id: u32, include_special: bool, out: &mut Vec<u8>) {
        if (id as usize) >= self.token_spans.len() {
            return;
        }
        let ttype = self.token_type(id);
        if ttype == 6 {
            let b = self.token_bytes(id);
            if b.len() == 6
                && &b[..3] == b"<0x"
                && b[5] == b'>'
                && let Ok(hex) = std::str::from_utf8(&b[3..5])
                && let Ok(val) = u8::from_str_radix(hex, 16)
            {
                out.push(val);
                return;
            }
        }
        if !include_special && ttype == 3 {
            return;
        }
        let raw = self.token_bytes(id);
        if ttype == 3 || !self.escape_whitespaces {
            out.extend_from_slice(raw);
            return;
        }
        let mut i = 0;
        while i < raw.len() {
            if i + 2 < raw.len() && raw[i] == 0xE2 && raw[i + 1] == 0x96 && raw[i + 2] == 0x81 {
                out.push(b' ');
                i += 3;
            } else {
                out.push(raw[i]);
                i += 1;
            }
        }
    }
}

/// Incremental UTF-8 decoder that buffers incomplete trailing multi-byte sequences across chunks.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        });
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => break,
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..invalid_len);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_tokenizer() -> Gemma4Tokenizer {
        let vocab: &[(&str, u8)] = &[
            ("<eos>", 3),      // 0
            ("<bos>", 3),      // 1
            ("<turn|>", 3),    // 2
            ("<|turn>", 3),    // 3
            ("a", 1),          // 4
            ("b", 1),          // 5
            ("c", 1),          // 6
            ("ab", 1),         // 7
            ("bc", 1),         // 8
            ("abc", 1),        // 9
            ("\u{2581}", 1),   // 10
            ("\u{2581}a", 1),  // 11
            ("\n", 1),         // 12
            ("\n\n", 1),       // 13
            ("<0xF0>", 6),     // 14
            ("<0x9F>", 6),     // 15
            ("<0x98>", 6),     // 16
            ("<0x80>", 6),     // 17
        ];
        let mut tokens_arena = Vec::new();
        let mut token_spans = Vec::new();
        let mut token_types = Vec::new();
        for &(tok, ty) in vocab {
            let off = tokens_arena.len() as u32;
            tokens_arena.extend_from_slice(tok.as_bytes());
            token_spans.push((off, tok.len() as u32));
            token_types.push(ty);
        }

        let merges: &[(&str, &str)] = &[
            ("a", "b"),
            ("ab", "c"),
            ("\u{2581}", "a"),
        ];
        let mut merges_arena = Vec::new();
        let mut merge_entries = Vec::new();
        for (rank, &(l, r)) in merges.iter().enumerate() {
            let off = merges_arena.len() as u32;
            merges_arena.extend_from_slice(l.as_bytes());
            merges_arena.extend_from_slice(r.as_bytes());
            merge_entries.push((off, l.len() as u16, r.len() as u16, rank as u32));
        }

        Gemma4Tokenizer::build(
            tokens_arena,
            token_spans,
            token_types,
            merges_arena,
            merge_entries,
            1,
            0,
            true,
        )
    }

    #[test]
    fn synthetic_bpe_merges_specials_newlines_and_byte_fallback() {
        let tok = build_synthetic_tokenizer();
        assert!(tok.is_eog(0));
        assert!(tok.is_eog(2));
        assert!(!tok.is_eog(1));

        // BPE merge priority: a+b -> ab -> abc; space -> ▁a; multi-newline direct lookup.
        let ids = tok.encode("<|turn>abc a\n\n<turn|>", true, true);
        assert_eq!(ids, vec![1, 3, 9, 11, 13, 2]);

        // With parse_special=false, special tokens are not matched as control IDs.
        let ids_no_special = tok.encode("abc", false, false);
        assert_eq!(ids_no_special, vec![9]);

        // Unknown UTF-8 sequence falls back to <0xXX> byte tokens and decodes back cleanly.
        let emoji_ids = tok.encode("😀", false, false);
        assert_eq!(emoji_ids, vec![14, 15, 16, 17]);
        let mut decoded = Vec::new();
        for id in emoji_ids {
            tok.decode_token_into(id, false, &mut decoded);
        }
        assert_eq!(String::from_utf8(decoded).unwrap(), "😀");

        // Space unescaping (`▁a` -> ` a`) and special token suppression.
        let mut buf = Vec::new();
        tok.decode_token_into(3, false, &mut buf);
        tok.decode_token_into(11, false, &mut buf);
        assert_eq!(String::from_utf8(buf).unwrap(), " a");
    }

    #[test]
    fn utf8_stream_decoder_handles_split_multibyte_and_invalid_bytes() {
        let mut dec = Utf8StreamDecoder::new();
        let ja = "こんにちは".as_bytes();
        // Split right inside the first 3-byte UTF-8 character.
        assert_eq!(dec.push_bytes(&ja[..2]), "");
        assert_eq!(dec.push_bytes(&ja[2..5]), "こ");
        assert_eq!(dec.push_bytes(&ja[5..]), "んにちは");
        assert_eq!(dec.flush(), "");

        // Invalid byte produces U+FFFD while preserving subsequent valid UTF-8.
        let mut dec2 = Utf8StreamDecoder::new();
        assert_eq!(dec2.push_bytes(&[0xFF, b'o', b'k']), "\u{FFFD}ok");

        // Trailing incomplete sequence is flushed as replacement char.
        assert_eq!(dec2.push_bytes(&[0xE3, 0x81]), "");
        assert_eq!(dec2.flush(), "\u{FFFD}");
    }

    #[test]
    #[ignore]
    fn real_gemma4_tokenizer_roundtrip() {
        let cfg = crate::config::LlmConfig::default();
        let path = crate::models::llm_model_path(&cfg);
        if !path.exists() {
            println!("Skipping: GGUF missing at {}", path.display());
            return;
        }
        let file = std::fs::File::open(&path).expect("open GGUF");
        let mmap = unsafe { memmap2::Mmap::map(&file).expect("mmap GGUF") };
        let gguf = crate::llm::gguf::GgufFile::parse(&mmap).expect("parse GGUF");
        let sample = "<|turn>system\nテスト指示。\n\n<turn|>\n<|turn>user\nHello 世界 😀 123!<turn|>\n";
        let ids = gguf.tokenizer.encode(sample, true, true);
        assert_eq!(ids[0], gguf.tokenizer.bos_id);
        let mut raw = Vec::new();
        for &id in &ids[1..] {
            gguf.tokenizer.decode_token_into(id, true, &mut raw);
        }
        assert_eq!(String::from_utf8(raw).unwrap(), sample);
    }
}
