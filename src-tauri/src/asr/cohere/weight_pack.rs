//! Direct safetensors -> packed/quantized Metal binary builder and zero-copy mmap cache.
//!
//! Converts official `CohereAsrV2` safetensors (Nano 450M or 2B) once on first load into a
//! 16 KiB page-aligned binary cache (`coesh-metal-v1.bin` + `coesh-metal-v1.json`) with exact folds:
//! - Eval-mode BatchNorm1d folded into 1D depthwise conv weights and biases (F32).
//! - Gate + Up concatenated for fused SwiGLU; Q + K + V concatenated.
//! - Subsampler output linear columns reordered `[C, F] -> [F, C]` for zero-transpose flow.
//! - Decoder cross-attention K/V pre-multiplied by `encoder_bridge` in F32 on GPU.
//! - Encoder linear weights quantized to per-row symmetric INT8; decoder weights & LM head to Q4 group-32.
//! - Sparse Slaney mel filterbank non-zero bin spans precomputed.

use crate::metal::{MetalBuffer, MetalContext, MetalPipeline};
use crate::models::OFFICIAL_COHERE_WEIGHTS_FILE;
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Instant, UNIX_EPOCH};
use tracing::info;

pub(crate) const CACHE_FORMAT_VERSION: u32 = 1;
const CACHE_BIN_FILE: &str = "coesh-metal-v1.bin";
const CACHE_IDX_FILE: &str = "coesh-metal-v1.json";
pub(crate) const TENSOR_ALIGN: usize = 256;
pub(crate) const PAGE_ALIGN: usize = 16_384; // Apple Silicon 16 KiB VM page size

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CohereV2Config {
    pub encoder_config: EncoderConfig,
    pub decoder_config: DecoderConfig,
    pub eos_token_id: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub conv_kernel_size: usize,
    pub subsampling_conv_channels: usize,
    pub num_mel_bins: usize,
    #[serde(default = "default_ff_scale")]
    pub feed_forward_residual_scale: f64,
}

fn default_ff_scale() -> f64 {
    0.5
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub encoder_hidden_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedIndex {
    pub version: u32,
    pub source_size: u64,
    pub source_mtime_secs: u64,
    pub total_bytes: usize,
    pub offsets: HashMap<String, usize>,
}

pub struct PackedWeights {
    pub buffer: MetalBuffer,
    pub index: PackedIndex,
}

impl PackedWeights {
    #[inline]
    pub fn offset(&self, name: &str) -> Result<usize> {
        self.index
            .offsets
            .get(name)
            .copied()
            .with_context(|| format!("Missing packed tensor '{name}'"))
    }
}

/// Load packed weights via zero-copy `mmap`, building the cache from `model.safetensors` on first use.
pub fn load_or_build_packed_weights(
    ctx: &mut MetalContext,
    dir: &Path,
    cfg: &CohereV2Config,
) -> Result<PackedWeights> {
    let weights_path = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);
    let meta = fs::metadata(&weights_path)
        .with_context(|| format!("Missing {}", weights_path.display()))?;
    let source_size = meta.len();
    let source_mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let bin_path = dir.join(CACHE_BIN_FILE);
    let idx_path = dir.join(CACHE_IDX_FILE);

    if let Ok(index) = try_load_valid_index(&idx_path, &bin_path, source_size, source_mtime_secs) {
        let t0 = Instant::now();
        let file = File::open(&bin_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let buffer = ctx.wrap_mmap_nocopy(mmap)?;
        info!(
            dir = %dir.display(),
            cache_mb = format!("{:.1}", index.total_bytes as f64 / (1024.0 * 1024.0)),
            ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "Mapped cached Metal 4 ASR weights (zero-copy)"
        );
        return Ok(PackedWeights { buffer, index });
    }

    let t0 = Instant::now();
    info!(
        dir = %dir.display(),
        source_mb = format!("{:.1}", source_size as f64 / (1024.0 * 1024.0)),
        "First-time GPU packing official safetensors -> Metal 4 INT8/Q4 cache"
    );
    let index = build_packed_cache_gpu(
        ctx,
        &weights_path,
        &bin_path,
        &idx_path,
        cfg,
        source_size,
        source_mtime_secs,
    )?;
    let file = File::open(&bin_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let buffer = ctx.wrap_mmap_nocopy(mmap)?;
    info!(
        dir = %dir.display(),
        packed_mb = format!("{:.1}", index.total_bytes as f64 / (1024.0 * 1024.0)),
        ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        "Built and mapped Metal 4 INT8/Q4 ASR cache"
    );
    Ok(PackedWeights { buffer, index })
}

pub(crate) fn try_load_valid_index(
    idx_path: &Path,
    bin_path: &Path,
    source_size: u64,
    source_mtime_secs: u64,
) -> Result<PackedIndex> {
    let raw = fs::read_to_string(idx_path)?;
    let idx: PackedIndex = serde_json::from_str(&raw)?;
    if idx.version != CACHE_FORMAT_VERSION
        || idx.source_size != source_size
        || idx.source_mtime_secs != source_mtime_secs
    {
        bail!("Cache version or source metadata mismatch");
    }
    let bin_len = fs::metadata(bin_path)?.len() as usize;
    if bin_len != idx.total_bytes || bin_len == 0 || !bin_len.is_multiple_of(PAGE_ALIGN) {
        bail!("Cache binary size invalid");
    }
    Ok(idx)
}

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("Missing tensor '{name}' in safetensors"))?;
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_bits(u16::from_le_bytes(c)).to_f32())
            .collect()),
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        other => bail!("Unsupported dtype {other:?} for tensor '{name}'"),
    }
}

fn read_bf16_bytes<'a>(st: &'a SafeTensors<'a>, name: &str) -> Result<Cow<'a, [u8]>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("Missing tensor '{name}' in safetensors"))?;
    match view.dtype() {
        Dtype::BF16 => Ok(Cow::Borrowed(view.data())),
        Dtype::F16 | Dtype::F32 => {
            let f = read_f32(st, name)?;
            let mut out = Vec::with_capacity(f.len() * 2);
            for v in f {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        other => bail!("Unsupported dtype {other:?} for tensor '{name}'"),
    }
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bf16_bytes_to_f16_bytes(bf16_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bf16_bytes.len());
    for &c in bf16_bytes.as_chunks::<2>().0 {
        let v = bf16::from_bits(u16::from_le_bytes(c)).to_f32();
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

struct GpuPacker {
    pipe_bf16_i8: MetalPipeline,
    pipe_f32_i8: MetalPipeline,
    pipe_bf16_q4: MetalPipeline,
    pipe_bf16_mm: MetalPipeline,
    src_a: MetalBuffer,
    src_b: MetalBuffer,
    mid_f32: MetalBuffer,
    dst_q: MetalBuffer,
    dst_s: MetalBuffer,
}

impl GpuPacker {
    fn new(ctx: &mut MetalContext) -> Result<Self> {
        // Sized for the largest single matrix (tied embedding [16384, 1024] BF16 = 32 MB).
        Ok(Self {
            pipe_bf16_i8: ctx.pipeline("pack_bf16_to_i8", &[], &[])?,
            pipe_f32_i8: ctx.pipeline("pack_f32_to_i8", &[], &[])?,
            pipe_bf16_q4: ctx.pipeline("pack_bf16_to_q4", &[], &[])?,
            pipe_bf16_mm: ctx.pipeline("pack_bf16_matmul_f32", &[], &[])?,
            src_a: ctx.alloc_buffer(40 * 1024 * 1024)?,
            src_b: ctx.alloc_buffer(8 * 1024 * 1024)?,
            mid_f32: ctx.alloc_buffer(24 * 1024 * 1024)?,
            dst_q: ctx.alloc_buffer(20 * 1024 * 1024)?,
            dst_s: ctx.alloc_buffer(4 * 1024 * 1024)?,
        })
    }

    fn copy_slices_to_src_a(&self, slices: &[&[u8]], expected_bytes: usize) -> Result<()> {
        let total: usize = slices.iter().map(|s| s.len()).sum();
        ensure!(
            total == expected_bytes,
            "Weight slice byte size mismatch: got {total}, expected {expected_bytes}"
        );
        ensure!(
            total <= self.src_a.len(),
            "Weight slice ({total} bytes) exceeds GPU staging buffer ({} bytes)",
            self.src_a.len()
        );
        unsafe {
            let mut dst = self.src_a.contents_ptr().cast::<u8>();
            for s in slices {
                std::ptr::copy_nonoverlapping(s.as_ptr(), dst, s.len());
                dst = dst.add(s.len());
            }
        }
        Ok(())
    }

    fn run_i8_pack(
        &self,
        ctx: &MetalContext,
        pipe: &MetalPipeline,
        src_buf: &MetalBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(&[u8], &[u8])> {
        let q_bytes = rows
            .checked_mul(cols)
            .context("INT8 output byte size overflow")?;
        let s_bytes = rows
            .checked_mul(4)
            .context("INT8 scale byte size overflow")?;
        ensure!(
            q_bytes <= self.dst_q.len() && s_bytes <= self.dst_s.len(),
            "INT8 packed output ({q_bytes}/{s_bytes} bytes) exceeds GPU staging buffers"
        );
        let cb = ctx.command_buffer()?;
        {
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(pipe);
            enc.set_buffer(src_buf, 0, 0);
            enc.set_buffer(&self.dst_q, 0, 1);
            enc.set_buffer(&self.dst_s, 0, 2);
            let k_i32 = cols as i32;
            enc.set_bytes(&k_i32, 3);
            enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
            enc.end_encoding();
        }
        cb.commit();
        cb.wait_until_completed()?;
        unsafe {
            Ok((
                self.dst_q.as_slice::<u8>(q_bytes),
                self.dst_s.as_slice::<u8>(s_bytes),
            ))
        }
    }

    fn quantize_bf16_slices_to_i8(
        &self,
        ctx: &MetalContext,
        slices: &[&[u8]],
        rows: usize,
        cols: usize,
    ) -> Result<(&[u8], &[u8])> {
        self.copy_slices_to_src_a(slices, rows * cols * 2)?;
        self.run_i8_pack(ctx, &self.pipe_bf16_i8, &self.src_a, rows, cols)
    }

    fn quantize_f32_to_i8(
        &self,
        ctx: &MetalContext,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(&[u8], &[u8])> {
        ensure!(
            data.len() == rows * cols,
            "F32 tensor length mismatch: got {}, expected {}",
            data.len(),
            rows * cols
        );
        let byte_len = std::mem::size_of_val(data);
        ensure!(
            byte_len <= self.mid_f32.len(),
            "F32 tensor ({byte_len} bytes) exceeds GPU staging buffer ({} bytes)",
            self.mid_f32.len()
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                self.mid_f32.contents_ptr().cast::<u8>(),
                byte_len,
            );
        }
        self.run_i8_pack(ctx, &self.pipe_f32_i8, &self.mid_f32, rows, cols)
    }

    fn quantize_bf16_slices_to_q4(
        &self,
        ctx: &MetalContext,
        slices: &[&[u8]],
        rows: usize,
        cols: usize,
    ) -> Result<(&[u8], &[u8])> {
        ensure!(cols.is_multiple_of(32), "Q4 cols {cols} not divisible by 32");
        self.copy_slices_to_src_a(slices, rows * cols * 2)?;
        let groups = cols / 32;
        let q_bytes = rows * groups * 16;
        let s_bytes = rows * groups * 4;
        ensure!(
            q_bytes <= self.dst_q.len() && s_bytes <= self.dst_s.len(),
            "Q4 packed output ({q_bytes}/{s_bytes} bytes) exceeds GPU staging buffers"
        );
        let cb = ctx.command_buffer()?;
        {
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&self.pipe_bf16_q4);
            enc.set_buffer(&self.src_a, 0, 0);
            enc.set_buffer(&self.dst_q, 0, 1);
            enc.set_buffer(&self.dst_s, 0, 2);
            let k_i32 = cols as i32;
            enc.set_bytes(&k_i32, 3);
            enc.dispatch_threads((groups, rows, 1), (32, 8, 1));
            enc.end_encoding();
        }
        cb.commit();
        cb.wait_until_completed()?;
        unsafe {
            Ok((
                self.dst_q.as_slice::<u8>(q_bytes),
                self.dst_s.as_slice::<u8>(s_bytes),
            ))
        }
    }

    /// Compute `[k_proj; v_proj] @ bridge` in F32 on GPU, then quantize directly to INT8.
    fn fold_cross_kv_to_i8(
        &self,
        ctx: &MetalContext,
        k_bf16: &[u8],
        v_bf16: &[u8],
        bridge_bf16: &[u8],
        dd: usize,
        d: usize,
    ) -> Result<(&[u8], &[u8])> {
        let rows = 2 * dd;
        self.copy_slices_to_src_a(&[k_bf16, v_bf16], rows * dd * 2)?;
        ensure!(
            bridge_bf16.len() <= self.src_b.len(),
            "Bridge tensor ({} bytes) exceeds GPU staging buffer ({} bytes)",
            bridge_bf16.len(),
            self.src_b.len()
        );
        let mid_bytes = rows * d * 4;
        let q_bytes = rows * d;
        let s_bytes = rows * 4;
        ensure!(
            mid_bytes <= self.mid_f32.len()
                && q_bytes <= self.dst_q.len()
                && s_bytes <= self.dst_s.len(),
            "Cross-KV fold output exceeds GPU staging buffers"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                bridge_bf16.as_ptr(),
                self.src_b.contents_ptr().cast::<u8>(),
                bridge_bf16.len(),
            );
        }
        let cb = ctx.command_buffer()?;
        {
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&self.pipe_bf16_mm);
            enc.set_buffer(&self.src_a, 0, 0);
            enc.set_buffer(&self.src_b, 0, 1);
            enc.set_buffer(&self.mid_f32, 0, 2);
            let dims: [i32; 4] = [rows as i32, d as i32, dd as i32, 0];
            enc.set_bytes(&dims, 3);
            enc.dispatch_threads((d, rows, 1), (16, 16, 1));

            enc.set_pipeline(&self.pipe_f32_i8);
            enc.set_buffer(&self.mid_f32, 0, 0);
            enc.set_buffer(&self.dst_q, 0, 1);
            enc.set_buffer(&self.dst_s, 0, 2);
            let k_i32 = d as i32;
            enc.set_bytes(&k_i32, 3);
            enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
            enc.end_encoding();
        }
        cb.commit();
        cb.wait_until_completed()?;
        unsafe {
            Ok((
                self.dst_q.as_slice::<u8>(rows * d),
                self.dst_s.as_slice::<u8>(rows * 4),
            ))
        }
    }
}

pub(crate) struct BinWriter {
    writer: BufWriter<File>,
    offsets: HashMap<String, usize>,
    cursor: usize,
    zeros_pad: Vec<u8>,
}

impl BinWriter {
    pub(crate) fn create(path: &Path) -> Result<Self> {
        Ok(Self {
            writer: BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?),
            offsets: HashMap::new(),
            cursor: 0,
            zeros_pad: vec![0u8; PAGE_ALIGN],
        })
    }

    pub(crate) fn write(&mut self, name: impl Into<String>, data: &[u8]) -> Result<()> {
        let pad = (TENSOR_ALIGN - (self.cursor % TENSOR_ALIGN)) % TENSOR_ALIGN;
        if pad > 0 {
            self.writer.write_all(&self.zeros_pad[..pad])?;
            self.cursor += pad;
        }
        self.offsets.insert(name.into(), self.cursor);
        self.writer.write_all(data)?;
        self.cursor += data.len();
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(usize, HashMap<String, usize>)> {
        let final_pad = (PAGE_ALIGN - (self.cursor % PAGE_ALIGN)) % PAGE_ALIGN;
        if final_pad > 0 {
            self.writer.write_all(&self.zeros_pad[..final_pad])?;
            self.cursor += final_pad;
        }
        self.writer.flush()?;
        Ok((self.cursor, self.offsets))
    }
}

fn build_packed_cache_gpu(
    ctx: &mut MetalContext,
    weights_path: &Path,
    bin_path: &Path,
    idx_path: &Path,
    cfg: &CohereV2Config,
    source_size: u64,
    source_mtime_secs: u64,
) -> Result<PackedIndex> {
    let file = File::open(weights_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("Failed to parse safetensors {}", weights_path.display()))?;

    let packer = GpuPacker::new(ctx)?;
    let bin_tmp = bin_path.with_extension("bin.tmp");
    let idx_tmp = idx_path.with_extension("json.tmp");
    let mut out = BinWriter::create(&bin_tmp)?;

    let enc = &cfg.encoder_config;
    let dec = &cfg.decoder_config;
    let d = enc.hidden_size;
    let f = enc.intermediate_size;
    let dd = dec.hidden_size;
    let df = dec.intermediate_size;
    let c_sub = enc.subsampling_conv_channels;

    // 1. Mel frontend
    let window = read_f32(&st, "preprocessor.featurizer.window")?;
    let fb = read_f32(&st, "preprocessor.featurizer.fb")?;
    let mut spans = Vec::with_capacity(128 * 4);
    for m in 0..128 {
        let row = &fb[m * 257..(m + 1) * 257];
        let mut start = 0u16;
        let mut end = 0u16;
        let mut found = false;
        for (k, &val) in row.iter().enumerate() {
            if val != 0.0 {
                if !found {
                    start = k as u16;
                    found = true;
                }
                end = (k + 1) as u16;
            }
        }
        spans.extend_from_slice(&start.to_le_bytes());
        spans.extend_from_slice(&end.to_le_bytes());
    }
    out.write("mel.window", &f32_slice_to_bytes(&window))?;
    out.write("mel.fb", &f32_slice_to_bytes(&fb))?;
    out.write("mel.span", &spans)?;

    // 2. Subsampler & global norms
    for (dst, src) in [
        ("sub.conv0.w", "encoder.pre_encode.conv.0.weight"),
        ("sub.conv0.b", "encoder.pre_encode.conv.0.bias"),
        ("sub.dw1.w", "encoder.pre_encode.conv.2.weight"),
        ("sub.dw1.b", "encoder.pre_encode.conv.2.bias"),
        ("sub.pw1.b", "encoder.pre_encode.conv.3.bias"),
        ("sub.dw2.w", "encoder.pre_encode.conv.5.weight"),
        ("sub.dw2.b", "encoder.pre_encode.conv.5.bias"),
        ("sub.pw2.b", "encoder.pre_encode.conv.6.bias"),
        ("sub.out.b", "encoder.pre_encode.out.bias"),
        ("enc.final_norm", "encoder.final_norm.weight"),
        ("dec.final_norm", "transf_decoder._decoder.final_norm.weight"),
    ] {
        out.write(dst, &f32_slice_to_bytes(&read_f32(&st, src)?))?;
    }

    let pw1 = read_bf16_bytes(&st, "encoder.pre_encode.conv.3.weight")?;
    let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&pw1], c_sub, c_sub)?;
    out.write("sub.pw1.q", q)?;
    out.write("sub.pw1.s", sc)?;

    let pw2 = read_bf16_bytes(&st, "encoder.pre_encode.conv.6.weight")?;
    let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&pw2], c_sub, c_sub)?;
    out.write("sub.pw2.q", q)?;
    out.write("sub.pw2.s", sc)?;

    // Reorder sub.out.weight [D, 256, 16] -> [D, 16, 256]
    let out_raw = read_f32(&st, "encoder.pre_encode.out.weight")?;
    let out_freq = enc.num_mel_bins / 8;
    let k_sub = c_sub * out_freq;
    let mut out_reordered = vec![0.0f32; d * k_sub];
    for r in 0..d {
        let src_row = &out_raw[r * k_sub..(r + 1) * k_sub];
        let dst_row = &mut out_reordered[r * k_sub..(r + 1) * k_sub];
        for ch in 0..c_sub {
            for freq in 0..out_freq {
                dst_row[freq * c_sub + ch] = src_row[ch * out_freq + freq];
            }
        }
    }
    let (q, sc) = packer.quantize_f32_to_i8(ctx, &out_reordered, d, k_sub)?;
    out.write("sub.out.q", q)?;
    out.write("sub.out.s", sc)?;

    // 3. Decoder token embedding (single read -> FP16 lookup + Q4 tied head)
    let embed_bf16 =
        read_bf16_bytes(&st, "transf_decoder._decoder.embedding.token_embedding.weight")?;
    out.write("dec.embed_f16", &bf16_bytes_to_f16_bytes(&embed_bf16))?;
    let (hq, hsm) = packer.quantize_bf16_slices_to_q4(ctx, &[&embed_bf16], dec.vocab_size, dd)?;
    out.write("dec.head.q", hq)?;
    out.write("dec.head.sm", hsm)?;

    // 4. Encoder layers (INT8)
    for i in 0..enc.num_hidden_layers {
        let p = format!("encoder.layers.{i}.");
        let o = format!("enc.{i}.");

        for norm_name in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ] {
            out.write(
                format!("{o}{norm_name}"),
                &f32_slice_to_bytes(&read_f32(&st, &format!("{p}{norm_name}.weight"))?),
            )?;
        }

        for (ff_src, ff_dst) in [("feed_forward1", "ff1"), ("feed_forward2", "ff2")] {
            let gw = read_bf16_bytes(&st, &format!("{p}{ff_src}.gate_proj.weight"))?;
            let uw = read_bf16_bytes(&st, &format!("{p}{ff_src}.up_proj.weight"))?;
            let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&gw, &uw], 2 * f, d)?;
            out.write(format!("{o}{ff_dst}.gu.q"), q)?;
            out.write(format!("{o}{ff_dst}.gu.s"), sc)?;

            let mut gu_b = read_f32(&st, &format!("{p}{ff_src}.gate_proj.bias"))?;
            gu_b.extend(read_f32(&st, &format!("{p}{ff_src}.up_proj.bias"))?);
            out.write(format!("{o}{ff_dst}.gu.b"), &f32_slice_to_bytes(&gu_b))?;

            let dw = read_bf16_bytes(&st, &format!("{p}{ff_src}.down_proj.weight"))?;
            let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&dw], d, f)?;
            out.write(format!("{o}{ff_dst}.down.q"), q)?;
            out.write(format!("{o}{ff_dst}.down.s"), sc)?;
            out.write(
                format!("{o}{ff_dst}.down.b"),
                &f32_slice_to_bytes(&read_f32(&st, &format!("{p}{ff_src}.down_proj.bias"))?),
            )?;
        }

        let qw = read_bf16_bytes(&st, &format!("{p}self_attn.linear_q.weight"))?;
        let kw = read_bf16_bytes(&st, &format!("{p}self_attn.linear_k.weight"))?;
        let vw = read_bf16_bytes(&st, &format!("{p}self_attn.linear_v.weight"))?;
        let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&qw, &kw, &vw], 3 * d, d)?;
        out.write(format!("{o}attn.qkv.q"), q)?;
        out.write(format!("{o}attn.qkv.s"), sc)?;

        let aow = read_bf16_bytes(&st, &format!("{p}self_attn.linear_out.weight"))?;
        let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&aow], d, d)?;
        out.write(format!("{o}attn.o.q"), q)?;
        out.write(format!("{o}attn.o.s"), sc)?;
        out.write(
            format!("{o}attn.o.b"),
            &f32_slice_to_bytes(&read_f32(&st, &format!("{p}self_attn.linear_out.bias"))?),
        )?;
        out.write(
            format!("{o}attn.qn"),
            &f32_slice_to_bytes(&read_f32(&st, &format!("{p}self_attn.q_norm.weight"))?),
        )?;
        out.write(
            format!("{o}attn.kn"),
            &f32_slice_to_bytes(&read_f32(&st, &format!("{p}self_attn.k_norm.weight"))?),
        )?;

        let pw1w = read_bf16_bytes(&st, &format!("{p}conv.pointwise_conv1.weight"))?;
        let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&pw1w], 2 * d, d)?;
        out.write(format!("{o}conv.pw1.q"), q)?;
        out.write(format!("{o}conv.pw1.s"), sc)?;
        out.write(
            format!("{o}conv.pw1.b"),
            &f32_slice_to_bytes(&read_f32(&st, &format!("{p}conv.pointwise_conv1.bias"))?),
        )?;

        let dw_w = read_f32(&st, &format!("{p}conv.depthwise_conv.weight"))?;
        let dw_b = read_f32(&st, &format!("{p}conv.depthwise_conv.bias"))?;
        let bn_w = read_f32(&st, &format!("{p}conv.batch_norm.weight"))?;
        let bn_b = read_f32(&st, &format!("{p}conv.batch_norm.bias"))?;
        let bn_mean = read_f32(&st, &format!("{p}conv.batch_norm.running_mean"))?;
        let bn_var = read_f32(&st, &format!("{p}conv.batch_norm.running_var"))?;
        let mut folded_w = vec![0.0f32; d * 9];
        let mut folded_b = vec![0.0f32; d];
        for c in 0..d {
            let scale = bn_w[c] / (bn_var[c] + 1e-5_f32).sqrt();
            for k in 0..9 {
                folded_w[c * 9 + k] = dw_w[c * 9 + k] * scale;
            }
            folded_b[c] = (dw_b[c] - bn_mean[c]) * scale + bn_b[c];
        }
        out.write(format!("{o}conv.dw.w"), &f32_slice_to_bytes(&folded_w))?;
        out.write(format!("{o}conv.dw.b"), &f32_slice_to_bytes(&folded_b))?;

        let pw2w = read_bf16_bytes(&st, &format!("{p}conv.pointwise_conv2.weight"))?;
        let (q, sc) = packer.quantize_bf16_slices_to_i8(ctx, &[&pw2w], d, d)?;
        out.write(format!("{o}conv.pw2.q"), q)?;
        out.write(format!("{o}conv.pw2.s"), sc)?;
        out.write(
            format!("{o}conv.pw2.b"),
            &f32_slice_to_bytes(&read_f32(&st, &format!("{p}conv.pointwise_conv2.bias"))?),
        )?;
    }

    // 5. Decoder layers (Q4 + GPU encoder_bridge matmul fold)
    let bridge_bf16 = read_bf16_bytes(&st, "transf_decoder._decoder.encoder_bridge.weight")?;
    for i in 0..dec.num_hidden_layers {
        let p = format!("transf_decoder._decoder.layers.{i}.");
        let o = format!("dec.{i}.");

        for (src, dst) in [
            ("self_norm.weight", "self_norm"),
            ("cross_norm.weight", "cross_norm"),
            ("ffn_norm.weight", "ffn_norm"),
            ("self_attention.q_norm.weight", "self.qn"),
            ("self_attention.k_norm.weight", "self.kn"),
            ("cross_attention.q_norm.weight", "cross.qn"),
            ("cross_attention.k_norm.weight", "cross.kn"),
        ] {
            out.write(
                format!("{o}{dst}"),
                &f32_slice_to_bytes(&read_f32(&st, &format!("{p}{src}"))?),
            )?;
        }

        let sq = read_bf16_bytes(&st, &format!("{p}self_attention.q_proj.weight"))?;
        let sk = read_bf16_bytes(&st, &format!("{p}self_attention.k_proj.weight"))?;
        let sv = read_bf16_bytes(&st, &format!("{p}self_attention.v_proj.weight"))?;
        let qkv_rows = (sq.len() + sk.len() + sv.len()) / (2 * dd);
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&sq, &sk, &sv], qkv_rows, dd)?;
        out.write(format!("{o}self.qkv.q"), q)?;
        out.write(format!("{o}self.qkv.sm"), sm)?;

        let so = read_bf16_bytes(&st, &format!("{p}self_attention.o_proj.weight"))?;
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&so], dd, dd)?;
        out.write(format!("{o}self.o.q"), q)?;
        out.write(format!("{o}self.o.sm"), sm)?;

        let cq = read_bf16_bytes(&st, &format!("{p}cross_attention.q_proj.weight"))?;
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&cq], dd, dd)?;
        out.write(format!("{o}cross.q.q"), q)?;
        out.write(format!("{o}cross.q.sm"), sm)?;

        let co = read_bf16_bytes(&st, &format!("{p}cross_attention.o_proj.weight"))?;
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&co], dd, dd)?;
        out.write(format!("{o}cross.o.q"), q)?;
        out.write(format!("{o}cross.o.sm"), sm)?;

        let ck = read_bf16_bytes(&st, &format!("{p}cross_attention.k_proj.weight"))?;
        let cv = read_bf16_bytes(&st, &format!("{p}cross_attention.v_proj.weight"))?;
        let (q, sc) = packer.fold_cross_kv_to_i8(ctx, &ck, &cv, &bridge_bf16, dd, d)?;
        out.write(format!("{o}cross.kv.q"), q)?;
        out.write(format!("{o}cross.kv.s"), sc)?;

        let fg = read_bf16_bytes(&st, &format!("{p}ffn.gate_proj.weight"))?;
        let fu = read_bf16_bytes(&st, &format!("{p}ffn.up_proj.weight"))?;
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&fg, &fu], 2 * df, dd)?;
        out.write(format!("{o}ffn.gu.q"), q)?;
        out.write(format!("{o}ffn.gu.sm"), sm)?;

        let fd = read_bf16_bytes(&st, &format!("{p}ffn.down_proj.weight"))?;
        let (q, sm) = packer.quantize_bf16_slices_to_q4(ctx, &[&fd], dd, df)?;
        out.write(format!("{o}ffn.down.q"), q)?;
        out.write(format!("{o}ffn.down.sm"), sm)?;
    }

    let (total_bytes, offsets) = out.finish()?;
    let index = PackedIndex {
        version: CACHE_FORMAT_VERSION,
        source_size,
        source_mtime_secs,
        total_bytes,
        offsets,
    };
    fs::write(&idx_tmp, serde_json::to_vec(&index)?)?;
    fs::rename(&bin_tmp, bin_path)?;
    fs::rename(&idx_tmp, idx_path)?;

    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "coesh_weight_pack_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bin_writer_enforces_tensor_and_page_alignment() {
        let dir = temp_dir("align");
        let bin_path = dir.join("test.bin");
        let mut writer = BinWriter::create(&bin_path).unwrap();
        writer.write("first", &[1u8; 13]).unwrap();
        writer.write("second", &[2u8; 300]).unwrap();
        writer.write("third", &[3u8; 7]).unwrap();
        let (total, offsets) = writer.finish().unwrap();

        assert_eq!(offsets["first"], 0);
        assert_eq!(offsets["second"], TENSOR_ALIGN);
        assert_eq!(offsets["third"], TENSOR_ALIGN * 3);
        assert!(total.is_multiple_of(PAGE_ALIGN));
        assert_eq!(fs::metadata(&bin_path).unwrap().len() as usize, total);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn try_load_valid_index_validates_version_metadata_and_page_alignment() {
        let dir = temp_dir("index");
        let bin_path = dir.join("cache.bin");
        let idx_path = dir.join("cache.json");

        fs::write(&bin_path, vec![0u8; PAGE_ALIGN]).unwrap();
        let valid = PackedIndex {
            version: CACHE_FORMAT_VERSION,
            source_size: 1234,
            source_mtime_secs: 5678,
            total_bytes: PAGE_ALIGN,
            offsets: HashMap::from([("a".to_string(), 0)]),
        };
        fs::write(&idx_path, serde_json::to_vec(&valid).unwrap()).unwrap();

        assert!(try_load_valid_index(&idx_path, &bin_path, 1234, 5678).is_ok());
        assert!(try_load_valid_index(&idx_path, &bin_path, 9999, 5678).is_err());
        assert!(try_load_valid_index(&idx_path, &bin_path, 1234, 9999).is_err());

        // Version mismatch
        let mut bad_ver = valid.clone();
        bad_ver.version = CACHE_FORMAT_VERSION + 1;
        fs::write(&idx_path, serde_json::to_vec(&bad_ver).unwrap()).unwrap();
        assert!(try_load_valid_index(&idx_path, &bin_path, 1234, 5678).is_err());

        // Misaligned binary size
        fs::write(&bin_path, vec![0u8; 1024]).unwrap();
        let mut bad_len = valid;
        bad_len.total_bytes = 1024;
        fs::write(&idx_path, serde_json::to_vec(&bad_len).unwrap()).unwrap();
        assert!(try_load_valid_index(&idx_path, &bin_path, 1234, 5678).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
