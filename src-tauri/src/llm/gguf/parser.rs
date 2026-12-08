//! Zero-copy GGUF v2/v3 binary metadata and tensor-offset parser for Gemma 4.

use super::tokenizer::Gemma4Tokenizer;
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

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
            Self::F32 => n_elems.checked_mul(4),
            Self::F16 => n_elems.checked_mul(2),
            Self::Q4_0 => {
                ensure!(
                    n_elems.is_multiple_of(32),
                    "Q4_0 n_elems {n_elems} not divisible by 32"
                );
                (n_elems / 32).checked_mul(18)
            }
            Self::Q6K => {
                ensure!(
                    n_elems.is_multiple_of(256),
                    "Q6_K n_elems {n_elems} not divisible by 256"
                );
                (n_elems / 256).checked_mul(210)
            }
        }
        .context("Tensor byte size overflow")?;
        usize::try_from(bytes).context("Tensor byte size exceeds usize")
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
    /// Number of early layers that compute and write their own KV cache (`n_layer - shared_kv_layers`).
    pub n_layer_kv: usize,
    pub is_swa: Vec<bool>,
    /// KV cache layer index (`0..n_layer_kv`) read by each layer `l in 0..n_layer`.
    pub kv_src_layer: Vec<usize>,
    pub rms_eps: f32,
    pub rope_freq_base_swa: f32,
    pub rope_freq_base_global: f32,
    pub final_logit_softcap: f32,
}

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
        let tensor_count = usize::try_from(cur.read_u64()?).context("tensor_count overflow")?;
        let kv_count = usize::try_from(cur.read_u64()?).context("kv_count overflow")?;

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
                    let len = cur.read_len()?;
                    sliding_pattern.reserve(len.min(1024));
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
                    let n = cur.read_len()?;
                    token_spans.reserve(n.min(data.len() / 8));
                    for _ in 0..n {
                        let s = cur.read_str_bytes()?;
                        let off = u32::try_from(tokens_arena.len()).context("tokens arena > 4GB")?;
                        let slen = u32::try_from(s.len()).context("token > 4GB")?;
                        tokens_arena.extend_from_slice(s);
                        token_spans.push((off, slen));
                    }
                }
                "tokenizer.ggml.token_type" => {
                    ensure!(vtype == 9, "tokenizer.ggml.token_type must be array");
                    let etype = cur.read_u32()?;
                    ensure!(etype == 5 || etype == 4, "token_type elem must be i32/u32");
                    let n = cur.read_len()?;
                    token_types.reserve(n.min(data.len() / 4));
                    for _ in 0..n {
                        token_types.push(cur.read_u32()? as u8);
                    }
                }
                "tokenizer.ggml.merges" => {
                    ensure!(vtype == 9, "tokenizer.ggml.merges must be array");
                    let etype = cur.read_u32()?;
                    ensure!(etype == 8, "tokenizer.ggml.merges elem must be string");
                    let n = cur.read_len()?;
                    merge_entries.reserve(n.min(data.len() / 8));
                    for rank in 0..n {
                        let raw = cur.read_str_bytes()?;
                        if raw.len() >= 3
                            && let Some(rel) = raw[1..].iter().position(|&b| b == b' ')
                        {
                            let pos = rel + 1;
                            let left = &raw[..pos];
                            let right = &raw[pos + 1..];
                            if !right.is_empty()
                                && left.len() <= u16::MAX as usize
                                && right.len() <= u16::MAX as usize
                            {
                                let off = u32::try_from(merges_arena.len())
                                    .context("merges arena > 4GB")?;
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
                _ => cur.skip_value(vtype)?,
            }
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.read_str()?.to_string();
            let n_dims = cur.read_u32()? as usize;
            ensure!(n_dims <= 8, "Unreasonable tensor rank {n_dims}");
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems = 1u64;
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                dims.push(d);
                n_elems = n_elems.checked_mul(d).context("Tensor dimension overflow")?;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let rel_offset = usize::try_from(cur.read_u64()?).context("Tensor offset overflow")?;
            let byte_len = ggml_type.byte_size(n_elems)?;
            raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
        }

        let align = alignment.max(32);
        ensure!(align.is_power_of_two(), "GGUF alignment {align} must be power of two");
        let data_offset = cur
            .pos
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .context("GGUF data_offset overflow")?;
        ensure!(
            data_offset <= data.len(),
            "GGUF data_offset {data_offset} exceeds file length {}",
            data.len()
        );

        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            let abs_offset = data_offset
                .checked_add(rel_offset)
                .context("Tensor absolute offset overflow")?;
            let end = abs_offset
                .checked_add(byte_len)
                .context("Tensor end offset overflow")?;
            ensure!(
                end <= data.len(),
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
        for (l, &is_swa) in sliding_pattern.iter().enumerate().take(n_layer) {
            if l < n_layer_kv {
                kv_src_layer.push(l);
            } else if is_swa {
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

        let tokenizer = Gemma4Tokenizer::build(
            tokens_arena,
            token_spans,
            token_types,
            merges_arena,
            merge_entries,
            bos_id,
            eos_id,
            add_bos,
        );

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
        let end = self
            .pos
            .checked_add(n)
            .context("GGUF cursor offset overflow")?;
        ensure!(
            end <= self.data.len(),
            "Unexpected EOF reading {n} bytes at offset {}",
            self.pos
        );
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.read_bytes(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    #[inline]
    fn read_len(&mut self) -> Result<usize> {
        usize::try_from(self.read_u64()?).context("GGUF length exceeds usize")
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_str_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_len()?;
        self.read_bytes(len)
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.read_str_bytes()?).context("Invalid UTF-8 string in GGUF")
    }

    fn read_scalar_usize(&mut self, vtype: u32) -> Result<usize> {
        Ok(match vtype {
            0 => self.read_u8()? as usize,
            2 => u16::from_le_bytes(self.read_array::<2>()?) as usize,
            4 => self.read_u32()? as usize,
            5 => usize::try_from(self.read_i32()?).context("negative i32 KV")?,
            10 => usize::try_from(self.read_u64()?).context("u64 KV exceeds usize")?,
            11 => usize::try_from(i64::from_le_bytes(self.read_array::<8>()?))
                .context("negative/overflow i64 KV")?,
            other => bail!("Expected integer GGUF KV type, got {other}"),
        })
    }

    fn read_scalar_f32(&mut self, vtype: u32) -> Result<f32> {
        Ok(match vtype {
            6 => self.read_f32()?,
            12 => f64::from_le_bytes(self.read_array::<8>()?) as f32,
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
            4..=6 => {
                self.read_bytes(4)?;
            }
            10..=12 => {
                self.read_bytes(8)?;
            }
            8 => {
                let len = self.read_len()?;
                self.read_bytes(len)?;
            }
            9 => {
                let etype = self.read_u32()?;
                let len = self.read_len()?;
                match etype {
                    0 | 1 | 7 => {
                        self.read_bytes(len)?;
                    }
                    2 | 3 => {
                        let bytes = len.checked_mul(2).context("Array skip overflow")?;
                        self.read_bytes(bytes)?;
                    }
                    4..=6 => {
                        let bytes = len.checked_mul(4).context("Array skip overflow")?;
                        self.read_bytes(bytes)?;
                    }
                    10..=12 => {
                        let bytes = len.checked_mul(8).context("Array skip overflow")?;
                        self.read_bytes(bytes)?;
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

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    }

    fn push_kv_bool_array(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&7u32.to_le_bytes()); // bool
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }

    fn build_synthetic_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&14u64.to_le_bytes()); // kv_count = 14

        push_kv_u32(&mut buf, "gemma4.block_count", 6);
        push_kv_u32(&mut buf, "gemma4.embedding_length", 128);
        push_kv_u32(&mut buf, "gemma4.feed_forward_length", 256);
        push_kv_u32(&mut buf, "gemma4.embedding_length_per_layer_input", 32);
        push_kv_u32(&mut buf, "gemma4.attention.head_count", 4);
        push_kv_u32(&mut buf, "gemma4.attention.head_count_kv", 2);
        push_kv_u32(&mut buf, "gemma4.attention.key_length_swa", 32);
        push_kv_u32(&mut buf, "gemma4.attention.key_length", 64);
        push_kv_u32(&mut buf, "gemma4.attention.shared_kv_layers", 2);
        // Layers 0..4 have own KV (0:SWA, 1:SWA, 2:Global, 3:SWA), layers 4..6 share (4:SWA->3, 5:Global->2).
        push_kv_bool_array(
            &mut buf,
            "gemma4.attention.sliding_window_pattern",
            &[true, true, false, true, true, false],
        );
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 0);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 1);
        push_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", true);
        push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &["<bos>", "<eos>", "a", "b"]);

        // Tensor 0: 32 elements of Q4_0 = 18 bytes at rel_offset = 0.
        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&(GgmlType::Q4_0 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Pad to 32-byte alignment + 18 bytes of tensor payload.
        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned + 18, 0xAB);
        buf
    }

    #[test]
    fn ggml_type_byte_size_validates_block_multiples() {
        assert_eq!(GgmlType::F32.byte_size(10).unwrap(), 40);
        assert_eq!(GgmlType::F16.byte_size(10).unwrap(), 20);
        assert_eq!(GgmlType::Q4_0.byte_size(64).unwrap(), 36);
        assert_eq!(GgmlType::Q6K.byte_size(512).unwrap(), 420);
        assert!(GgmlType::Q4_0.byte_size(31).is_err());
        assert!(GgmlType::Q6K.byte_size(255).is_err());
        assert!(GgmlType::from_u32(999).is_err());
    }

    #[test]
    fn parses_synthetic_gguf_v3_and_computes_shared_kv_mapping() {
        let bytes = build_synthetic_gguf();
        let gguf = GgufFile::parse(&bytes).expect("valid synthetic GGUF");
        assert_eq!(gguf.config.n_layer, 6);
        assert_eq!(gguf.config.n_layer_kv, 4);
        assert_eq!(gguf.config.kv_src_layer, vec![0, 1, 2, 3, 3, 2]);
        assert_eq!(gguf.config.n_vocab, 4);
        assert!(gguf.data_offset.is_multiple_of(32));

        let t = gguf.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t.ggml_type, GgmlType::Q4_0);
        assert_eq!(t.byte_len, 18);
        assert_eq!(t.abs_offset, gguf.data_offset);
        assert!(gguf.tensor("missing").is_err());
    }

    #[test]
    fn rejects_malformed_or_truncated_gguf() {
        assert!(GgufFile::parse(b"NOPE").is_err());

        let mut bad_ver = build_synthetic_gguf();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(GgufFile::parse(&bad_ver).is_err());

        let valid = build_synthetic_gguf();
        assert!(GgufFile::parse(&valid[..valid.len() - 1]).is_err());

        // Negative i32 KV for an unsigned field must be rejected rather than wrapping.
        let mut neg_buf = Vec::new();
        neg_buf.extend_from_slice(b"GGUF");
        neg_buf.extend_from_slice(&3u32.to_le_bytes());
        neg_buf.extend_from_slice(&0u64.to_le_bytes());
        neg_buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut neg_buf, "gemma4.block_count");
        neg_buf.extend_from_slice(&5u32.to_le_bytes()); // i32
        neg_buf.extend_from_slice(&(-1i32).to_le_bytes());
        assert!(GgufFile::parse(&neg_buf).is_err());
    }
}
