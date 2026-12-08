//! Zero-copy GGUF v3 parser and pure-Rust Gemma 4 BPE tokenizer.
//!
//! Parses metadata, tensor byte offsets, and vocabulary/merge tables directly from a
//! memory-mapped GGUF file without copying any model weights.

use anyhow::{Context, Result, bail, ensure};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// GGML tensor quantization / element types used by Gemma 4 E4B Q4_0 GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            14 => Ok(Self::Q6K),
            other => bail!("Unsupported GGML tensor type id {other}"),
        }
    }

    pub fn byte_size(self, n_elems: u64) -> Result<usize> {
        let bytes = match self {
            Self::F32 => n_elems * 4,
            Self::F16 => n_elems * 2,
            Self::Q4_0 => {
                ensure!(n_elems % 32 == 0, "Q4_0 n_elems {n_elems} not divisible by 32");
                (n_elems / 32) * 18
            }
            Self::Q6K => {
                ensure!(n_elems % 256 == 0, "Q6_K n_elems {n_elems} not divisible by 256");
                (n_elems / 256) * 210
            }
        };
        Ok(bytes as usize)
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Absolute byte offset from the start of the GGUF file (32-byte aligned).
    pub abs_offset: usize,
    pub byte_len: usize,
}

/// Model architecture hyperparameters extracted from GGUF KV metadata.
#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_embd_per_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim_swa: usize,
    pub head_dim_global: usize,
    pub sliding_window: usize,
    pub shared_kv_layers: usize,
    /// Number of early layers that own and write a KV cache (`n_layer - shared_kv_layers`).
    pub n_layer_kv: usize,
    /// True if layer `l` uses sliding-window attention (hd = head_dim_swa); false for Global (hd = head_dim_global).
    pub is_swa: Vec<bool>,
    /// For every layer `l in 0..n_layer`, the KV cache layer index (`0..n_layer_kv`) that layer `l` reads from.
    pub kv_src_layer: Vec<usize>,
    pub rms_eps: f32,
    pub rope_freq_base_swa: f32,
    pub rope_freq_base_global: f32,
    pub final_logit_softcap: f32,
}

/// Fast FNV-1a 64-bit hash for byte slices.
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

const EMPTY_SLOT: u32 = u32::MAX;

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

/// Compact, zero-allocation-per-token Gemma 4 BPE tokenizer backed by flat arenas.
pub struct Gemma4Tokenizer {
    tokens_arena: Vec<u8>,
    token_spans: Vec<(u32, u32)>,
    token_types: Vec<u8>,
    /// Open-addressed map from token UTF-8 bytes -> token id.
    token_table: Vec<u32>,
    token_mask: usize,
    /// Flat arena + open-addressed hash table for BPE merges `(left, right) -> rank`.
    merges_arena: Vec<u8>,
    merge_table: Vec<MergeSlot>,
    merge_mask: usize,
    /// Control / user-defined / unknown special tokens sorted longest-first for verbatim partitioning.
    special_tokens: Vec<u32>,
    /// Direct lookup for byte fallback tokens `<0x00>`..`<0xFF>`.
    byte_tokens: [u32; 256],
    pub bos_id: u32,
    pub eos_id: u32,
    pub turn_end_id: Option<u32>,
    pub add_bos: bool,
    pub escape_whitespaces: bool,
}

impl Gemma4Tokenizer {
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.token_spans.len()
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let (off, len) = self.token_spans[id as usize];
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

    /// Encode UTF-8 text into Gemma 4 token IDs, matching `llama.cpp` `vocab.tokenize(text, add_bos, parse_special)`.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        if add_special && self.add_bos {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }

        // Partition by special tokens (longest-first, matching `llama_vocab::impl::tokenizer_st_partition`).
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
            if pat.is_empty() {
                continue;
            }
            // Fast path: skip allocating a new fragment vec if pattern isn't anywhere in `text`.
            if !text.contains(pat) {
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
        // Pre-split strictly on `[^\n]+|[\n]+` (Gemma 4 SPM-style BPE).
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
                // Gemma 4 pure-newline fast lookup (matches llama.cpp PR #21343)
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
                // Min-heap by rank, breaking ties by leftmost position.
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
            if syms[bg.left].len == 0 || syms[bg.right].len == 0 {
                continue;
            }
            if syms[bg.left].next != bg.right as isize {
                continue;
            }
            if syms[bg.left].len + syms[bg.right].len != bg.len {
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

    /// Append raw decoded UTF-8 bytes for `id` (converting `▁` -> `' '` and `<0xXX>` -> byte).
    pub fn decode_token_into(&self, id: u32, include_special: bool, out: &mut Vec<u8>) {
        if (id as usize) >= self.token_spans.len() {
            return;
        }
        let ttype = self.token_type(id);
        // Byte token (`<0xXX>`)
        if ttype == 6 {
            let b = self.token_bytes(id);
            if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
                if let Ok(hex) = std::str::from_utf8(&b[3..5]) {
                    if let Ok(val) = u8::from_str_radix(hex, 16) {
                        out.push(val);
                        return;
                    }
                }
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
        // Replace U+2581 (`\xE2\x96\x81`) with ASCII space `0x20`.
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

/// Incremental UTF-8 byte-stream decoder that buffers incomplete trailing multi-byte sequences
/// across token boundaries and emits valid UTF-8 chunks without external dependencies.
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
                        None => break, // Incomplete trailing sequence; wait for next token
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

/// Parsed GGUF v3 index (header + config + tokenizer + tensor map).
pub struct GgufFile {
    pub config: Gemma4Config,
    pub tokenizer: Gemma4Tokenizer,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

impl GgufFile {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(data);
        let magic = cur.read_bytes(4)?;
        ensure!(magic == b"GGUF", "Not a GGUF file (bad magic)");
        let version = cur.read_u32()?;
        ensure!(version == 2 || version == 3, "Unsupported GGUF version {version}");
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        // Metadata fields we extract directly while streaming KVs (avoiding materializing huge unused arrays).
        let mut alignment: usize = 32;
        let mut n_layer: Option<usize> = None;
        let mut n_embd: Option<usize> = None;
        let mut n_ff: Option<usize> = None;
        let mut n_embd_per_layer: Option<usize> = None;
        let mut n_head: Option<usize> = None;
        let mut n_head_kv: Option<usize> = None;
        let mut head_dim_swa: Option<usize> = None;
        let mut head_dim_global: Option<usize> = None;
        let mut sliding_window: Option<usize> = None;
        let mut shared_kv_layers: usize = 0;
        let mut sliding_pattern: Vec<bool> = Vec::new();
        let mut rms_eps: f32 = 1e-6;
        let mut rope_freq_base_swa: f32 = 10_000.0;
        let mut rope_freq_base_global: f32 = 1_000_000.0;
        let mut final_logit_softcap: f32 = 30.0;

        // Tokenizer extraction
        let mut tokens_arena: Vec<u8> = Vec::new();
        let mut token_spans: Vec<(u32, u32)> = Vec::new();
        let mut token_types: Vec<u8> = Vec::new();
        let mut merges_arena: Vec<u8> = Vec::new();
        let mut merge_entries: Vec<(u32, u16, u16, u32)> = Vec::new();
        let mut bos_id: u32 = 2;
        let mut eos_id: u32 = 1;
        let mut add_bos: bool = true;

        for _ in 0..kv_count {
            let key = cur.read_str()?;
            let vtype = cur.read_u32()?;
            match key {
                "general.alignment" => alignment = cur.read_scalar_usize(vtype)?,
                "gemma4.block_count" => n_layer = Some(cur.read_scalar_usize(vtype)?),
                "gemma4.embedding_length" => n_embd = Some(cur.read_scalar_usize(vtype)?),
                "gemma4.feed_forward_length" => n_ff = Some(cur.read_scalar_usize(vtype)?),
                "gemma4.embedding_length_per_layer_input" => {
                    n_embd_per_layer = Some(cur.read_scalar_usize(vtype)?)
                }
                "gemma4.attention.head_count" => n_head = Some(cur.read_scalar_usize(vtype)?),
                "gemma4.attention.head_count_kv" => n_head_kv = Some(cur.read_scalar_usize(vtype)?),
                "gemma4.attention.key_length_swa" => {
                    head_dim_swa = Some(cur.read_scalar_usize(vtype)?)
                }
                "gemma4.attention.key_length" => {
                    head_dim_global = Some(cur.read_scalar_usize(vtype)?)
                }
                "gemma4.attention.sliding_window" => {
                    sliding_window = Some(cur.read_scalar_usize(vtype)?)
                }
                "gemma4.attention.shared_kv_layers" => {
                    shared_kv_layers = cur.read_scalar_usize(vtype)?
                }
                "gemma4.attention.sliding_window_pattern" => {
                    ensure!(vtype == 9, "sliding_window_pattern must be array");
                    let etype = cur.read_u32()?;
                    let len = cur.read_u64()? as usize;
                    sliding_pattern.reserve(len);
                    for _ in 0..len {
                        let b = match etype {
                            7 | 0 => cur.read_u8()? != 0,
                            4 => cur.read_u32()? != 0,
                            5 => cur.read_i32()? != 0,
                            other => bail!("Unexpected sliding_window_pattern elem type {other}"),
                        };
                        sliding_pattern.push(b);
                    }
                }
                "gemma4.attention.layer_norm_rms_epsilon" => rms_eps = cur.read_scalar_f32(vtype)?,
                "gemma4.rope.freq_base_swa" => rope_freq_base_swa = cur.read_scalar_f32(vtype)?,
                "gemma4.rope.freq_base" => rope_freq_base_global = cur.read_scalar_f32(vtype)?,
                "gemma4.final_logit_softcapping" => {
                    final_logit_softcap = cur.read_scalar_f32(vtype)?
                }
                "tokenizer.ggml.bos_token_id" => bos_id = cur.read_scalar_usize(vtype)? as u32,
                "tokenizer.ggml.eos_token_id" => eos_id = cur.read_scalar_usize(vtype)? as u32,
                "tokenizer.ggml.add_bos_token" => add_bos = cur.read_scalar_bool(vtype)?,
                "tokenizer.ggml.tokens" => {
                    ensure!(vtype == 9, "tokenizer.ggml.tokens must be array");
                    let etype = cur.read_u32()?;
                    ensure!(etype == 8, "tokenizer.ggml.tokens elem must be string");
                    let n = cur.read_u64()? as usize;
                    tokens_arena.reserve(n * 8);
                    token_spans.reserve(n);
                    for _ in 0..n {
                        let s = cur.read_str_bytes()?;
                        let off = tokens_arena.len() as u32;
                        tokens_arena.extend_from_slice(s);
                        token_spans.push((off, s.len() as u32));
                    }
                }
                "tokenizer.ggml.token_type" => {
                    ensure!(vtype == 9, "tokenizer.ggml.token_type must be array");
                    let etype = cur.read_u32()?;
                    ensure!(etype == 5 || etype == 4, "token_type elem must be i32/u32");
                    let n = cur.read_u64()? as usize;
                    token_types.reserve(n);
                    for _ in 0..n {
                        token_types.push(cur.read_u32()? as u8);
                    }
                }
                "tokenizer.ggml.merges" => {
                    ensure!(vtype == 9, "tokenizer.ggml.merges must be array");
                    let etype = cur.read_u32()?;
                    ensure!(etype == 8, "tokenizer.ggml.merges elem must be string");
                    let n = cur.read_u64()? as usize;
                    merges_arena.reserve(n * 10);
                    merge_entries.reserve(n);
                    for rank in 0..n {
                        let raw = cur.read_str_bytes()?;
                        // Split at first ASCII space after index 0 (matches llama-vocab.cpp:2160)
                        if raw.len() >= 3 {
                            if let Some(rel) = raw[1..].iter().position(|&b| b == b' ') {
                                let pos = rel + 1;
                                let left = &raw[..pos];
                                let right = &raw[pos + 1..];
                                if !right.is_empty()
                                    && left.len() <= u16::MAX as usize
                                    && right.len() <= u16::MAX as usize
                                {
                                    let off = merges_arena.len() as u32;
                                    merges_arena.extend_from_slice(left);
                                    merges_arena.extend_from_slice(right);
                                    merge_entries.push((
                                        off,
                                        left.len() as u16,
                                        right.len() as u16,
                                        rank as u32,
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => cur.skip_value(vtype)?,
            }
        }

        // Parse tensor infos
        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_str()?.to_string();
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems = 1u64;
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                dims.push(d);
                n_elems = n_elems.checked_mul(d).context("Tensor dimension overflow")?;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let rel_offset = cur.read_u64()? as usize;
            let byte_len = ggml_type.byte_size(n_elems)?;
            raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
        }

        let align = alignment.max(32);
        let data_offset = (cur.pos + align - 1) & !(align - 1);
        ensure!(
            data_offset <= data.len(),
            "GGUF data_offset {data_offset} exceeds file length {}",
            data.len()
        );

        let mut tensors = HashMap::with_capacity(tensor_count);
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            let abs_offset = data_offset + rel_offset;
            ensure!(
                abs_offset + byte_len <= data.len(),
                "Tensor '{name}' out of file bounds ({abs_offset} + {byte_len} > {})",
                data.len()
            );
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    abs_offset,
                    byte_len,
                },
            );
        }

        // Build Gemma4Config
        let n_layer = n_layer.context("Missing gemma4.block_count")?;
        let n_embd = n_embd.context("Missing gemma4.embedding_length")?;
        let n_ff = n_ff.context("Missing gemma4.feed_forward_length")?;
        let n_embd_per_layer =
            n_embd_per_layer.context("Missing gemma4.embedding_length_per_layer_input")?;
        let n_head = n_head.context("Missing gemma4.attention.head_count")?;
        let n_head_kv = n_head_kv.context("Missing gemma4.attention.head_count_kv")?;
        let head_dim_swa = head_dim_swa.context("Missing gemma4.attention.key_length_swa")?;
        let head_dim_global = head_dim_global.context("Missing gemma4.attention.key_length")?;
        let sliding_window = sliding_window.unwrap_or(512);
        let n_vocab = token_spans.len();
        ensure!(n_vocab > 0, "Missing tokenizer.ggml.tokens");
        ensure!(
            sliding_pattern.len() == n_layer,
            "sliding_window_pattern len {} != n_layer {n_layer}",
            sliding_pattern.len()
        );

        let n_layer_kv = n_layer.saturating_sub(shared_kv_layers);
        let last_swa_kv = (0..n_layer_kv)
            .rev()
            .find(|&l| sliding_pattern[l])
            .context("No SWA KV layer found")?;
        let last_global_kv = (0..n_layer_kv)
            .rev()
            .find(|&l| !sliding_pattern[l])
            .context("No Global KV layer found")?;

        let mut kv_src_layer = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            if l < n_layer_kv {
                kv_src_layer.push(l);
            } else if sliding_pattern[l] {
                kv_src_layer.push(last_swa_kv);
            } else {
                kv_src_layer.push(last_global_kv);
            }
        }

        let config = Gemma4Config {
            n_layer,
            n_embd,
            n_ff,
            n_vocab,
            n_embd_per_layer,
            n_head,
            n_head_kv,
            head_dim_swa,
            head_dim_global,
            sliding_window,
            shared_kv_layers,
            n_layer_kv,
            is_swa: sliding_pattern,
            kv_src_layer,
            rms_eps,
            rope_freq_base_swa,
            rope_freq_base_global,
            final_logit_softcap,
        };

        // Build flat open-addressed token_to_id table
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
                    if token_table[slot] != EMPTY_SLOT {
                        let (eoff, elen) = token_spans[token_table[slot] as usize];
                        if &tokens_arena[eoff as usize..(eoff + elen) as usize] == bytes {
                            break;
                        }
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
            if ttype == 6 && bytes.len() == 6 && &bytes[..3] == b"<0x" && bytes[5] == b'>' {
                if let Ok(hex) = std::str::from_utf8(&bytes[3..5]) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        byte_tokens[b as usize] = id as u32;
                    }
                }
            }
            if bytes == b"<turn|>" {
                turn_end_id = Some(id as u32);
            }
        }

        // Sort special tokens longest-first (tie-break by ascending id for determinism).
        special_tokens.sort_by(|&a, &b| {
            let la = token_spans[a as usize].1;
            let lb = token_spans[b as usize].1;
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        // Build flat open-addressed BPE merge rank table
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
                        break; // Keep earlier (lower) rank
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

        let tokenizer = Gemma4Tokenizer {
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
        };

        Ok(Self {
            config,
            tokenizer,
            tensors,
            data_offset,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing required GGUF tensor '{name}'"))
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            self.pos + n <= self.data.len(),
            "Unexpected EOF reading {n} bytes at offset {}",
            self.pos
        );
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_str_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_u64()? as usize;
        self.read_bytes(len)
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str> {
        let b = self.read_str_bytes()?;
        std::str::from_utf8(b).context("Invalid UTF-8 string in GGUF")
    }

    fn read_scalar_usize(&mut self, vtype: u32) -> Result<usize> {
        Ok(match vtype {
            0 => self.read_u8()? as usize,
            2 => u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()) as usize,
            4 => self.read_u32()? as usize,
            5 => self.read_i32()? as usize,
            10 => self.read_u64()? as usize,
            11 => i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()) as usize,
            other => bail!("Expected integer GGUF KV type, got {other}"),
        })
    }

    fn read_scalar_f32(&mut self, vtype: u32) -> Result<f32> {
        Ok(match vtype {
            6 => self.read_f32()?,
            12 => f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()) as f32,
            other => bail!("Expected float GGUF KV type, got {other}"),
        })
    }

    fn read_scalar_bool(&mut self, vtype: u32) -> Result<bool> {
        Ok(match vtype {
            7 | 0 => self.read_u8()? != 0,
            4 => self.read_u32()? != 0,
            other => bail!("Expected bool GGUF KV type, got {other}"),
        })
    }

    fn skip_value(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4 | 5 | 6 => {
                self.read_bytes(4)?;
            }
            10 | 11 | 12 => {
                self.read_bytes(8)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let etype = self.read_u32()?;
                let len = self.read_u64()? as usize;
                match etype {
                    0 | 1 | 7 => {
                        self.read_bytes(len)?;
                    }
                    2 | 3 => {
                        self.read_bytes(len * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.read_bytes(len * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.read_bytes(len * 8)?;
                    }
                    _ => {
                        for _ in 0..len {
                            self.skip_value(etype)?;
                        }
                    }
                }
            }
            other => bail!("Unknown GGUF value type {other}"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_decoder_handles_split_multibyte_chars() {
        let mut dec = Utf8StreamDecoder::new();
        let s = "こんにちは🚀";
        let bytes = s.as_bytes();
        let mut out = String::new();
        for chunk in bytes.chunks(2) {
            out.push_str(&dec.push_bytes(chunk));
        }
        out.push_str(&dec.flush());
        assert_eq!(out, s);
    }

    #[test]
    #[ignore]
    fn verify_gguf_and_tokenizer_matches_llama_cpp() {
        use crate::config::LlmConfig;
        use crate::models::llm_model_path;
        use memmap2::Mmap;
        use std::fs::File;
        use std::time::Instant;

        let path = llm_model_path(&LlmConfig::default());
        if !path.exists() {
            println!("Skipping: GGUF not found at {}", path.display());
            return;
        }
        let t0 = Instant::now();
        let file = File::open(&path).expect("open gguf");
        let mmap = unsafe { Mmap::map(&file).expect("mmap gguf") };
        let gguf = GgufFile::parse(&mmap).expect("parse gguf");
        println!(
            "[GGUF] parsed {} tensors, vocab={} in {:.1} ms",
            gguf.tensors.len(),
            gguf.tokenizer.vocab_size(),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        assert_eq!(gguf.config.n_layer, 42);
        assert_eq!(gguf.config.n_embd, 2560);
        assert_eq!(gguf.config.n_ff, 10240);
        assert_eq!(gguf.config.n_layer_kv, 24);
        assert_eq!(gguf.config.kv_src_layer[24], 22);
        assert_eq!(gguf.config.kv_src_layer[29], 23);

        // Bit-exact comparison against llama.cpp reference IDs captured in Step 1!
        let sample0 = "<|turn>system\nこんにちは、今日はいい天気ですね。<turn|>\n<|turn>user\nHello world! 3.14 & <selected_text>\nRustで高速化\n</selected_text><turn|>\n<|turn>model\n<|channel>thought\n";
        let expected0: Vec<u32> = vec![
            2, 105, 9731, 107, 85141, 236951, 90082, 18137, 228212, 31875, 236924, 106, 107, 105,
            2364, 107, 9259, 1902, 236888, 236743, 236800, 236761, 236770, 236812, 833, 655, 11951,
            236779, 1005, 236813, 107, 107732, 237007, 60285, 237474, 107, 954, 11951, 236779,
            1005, 236813, 106, 107, 105, 4368, 107, 100, 45518, 107,
        ];
        let got0 = gguf.tokenizer.encode(sample0, true, true);
        assert_eq!(got0, expected0, "Sample 0 tokenizer mismatch!");

        let sample1 = "   leading spaces\n\n\nmultiple newlines\t\ttabs! 日本語とEnglish混在🚀";
        let expected1: Vec<u32> = vec![
            2, 139, 26016, 9952, 109, 43819, 861, 8721, 255969, 39218, 236888, 33375, 238582,
            237032, 27832, 239262, 237075, 242015,
        ];
        let got1 = gguf.tokenizer.encode(sample1, true, true);
        assert_eq!(got1, expected1, "Sample 1 tokenizer mismatch!");

        // Verify roundtrip decode
        let mut bytes = Vec::new();
        for &id in &got1[1..] {
            gguf.tokenizer.decode_token_into(id, false, &mut bytes);
        }
        assert_eq!(String::from_utf8(bytes).unwrap(), sample1);
        println!("[GGUF] Tokenizer 100% bit-exact match with llama.cpp!");
    }
}
