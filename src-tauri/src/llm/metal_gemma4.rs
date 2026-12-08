//! Pure-Rust Apple Metal 4.0 runtime for Gemma 4 E4B (GGUF Q4_0 / Q6_K / F16).
//!
//! Features:
//! - Zero-copy `mmap` weight loading (no RAM duplication of 2.31 GB per-layer embeddings).
//! - Persistent linear FP16 KV cache (117.5 MB for 4096 ctx) with O(1) prefix rollback & reuse.
//! - 43% FREE prefill skip: top 18 shared-KV layers (`24..41`) run only on the final token
//!   during prompt prefill and are skipped entirely during background speculative prefill.
//! - Lossless Prompt Lookup speculative decoding (drafts up to 8 tokens from `<selected_text>`
//!   and verifies all in 1 batched Metal 4 forward pass).
//! - Preemptive background speculative prefill while the user is speaking.

use crate::asr::metal_runtime::{MetalBuffer, MetalComputeEncoder, MetalContext, MetalPipeline};
use crate::asr::ProviderHealth;
use crate::config::LlmConfig;
use crate::llm::gguf::{Gemma4Config, Gemma4Tokenizer, GgufFile, GgmlType, Utf8StreamDecoder};
use crate::llm::{
    build_edit_user_prompt, build_edit_user_prompt_ordered, build_followup_user_prompt,
    clean_llm_replacement, EditRequest, EditResult, EditTurn, LlmProvider, StreamEvent,
    TokenCallback, POLISH_INSTRUCTION,
};
use crate::models::{is_llm_model_ready, llm_model_path};
use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use memmap2::Mmap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::{debug, info};

const KERNEL_SOURCE: &str = include_str!("gemma4_kernels.metal");

pub const MAX_CTX: usize = 4096;
const MAX_PREFILL_BATCH: usize = 256;
const BG_PREFILL_CHUNK: usize = 64;
const MAX_VERIF_M: usize = 6; // 1 anchor token + up to 5 draft tokens (3KB block-tiled single-pass LM head!)
const LM_HEAD_PARTS: usize = 2048;

const EPI_STORE: i32 = 0;
const EPI_STORE_F32: i32 = 1;
const EPI_GEGLU: i32 = 2;
const EPI_GELU_PLE: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    m: i32,
    n_embd: i32,
    n_layer: i32,
    n_embd_ple: i32,
    embd_scale: f32,
    ple_tok_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct F16GemmParams {
    m: i32,
    n: i32,
    k: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PleCombineParams {
    m: i32,
    n_layer: i32,
    d: i32,
    eps: f32,
    inv_sqrt2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    d: i32,
    eps: f32,
    has_layer_scale: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4GemmParams {
    m: i32,
    n: i32,
    k: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeNormParams {
    m: i32,
    n_head: i32,
    hd: i32,
    pos0: i32,
    max_ctx: i32,
    eps: f32,
    is_kv_cache: i32,
    apply_rope: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    m: i32,
    n_head: i32,
    n_head_kv: i32,
    hd: i32,
    pos0: i32,
    max_ctx: i32,
    window: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LmHeadParams {
    m: i32,
    n_vocab: i32,
    k: i32,
    n_parts: i32,
    softcap: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    /// Prefill KV cache only: skips top 18 shared-KV layers & LM head (43% free skip).
    KvOnly,
    /// Compute logits for the final token in the batch (prefill end or single-token decode).
    LastTokenLogits { full_logits: bool },
    /// Speculative verification (`M = 2..=MAX_VERIF_M`): compute argmax for every row.
    AllTokensArgmax,
}

/// Pre-resolved byte offsets into the single zero-copy GGUF `MetalBuffer`.
struct LayerOffsets {
    attn_norm: usize,
    wq: usize,
    wk: Option<usize>,
    wv: Option<usize>,
    wo: usize,
    q_norm: usize,
    k_norm: Option<usize>,
    post_attn_norm: usize,
    ffn_norm: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
    post_ffw_norm: usize,
    ple_inp_gate: usize,
    ple_proj: usize,
    ple_post_norm: usize,
    layer_out_scale: Option<usize>,
}

struct GlobalOffsets {
    tok_embd: usize,
    ple_tok_embd: usize,
    ple_model_proj: usize,
    ple_proj_norm: usize,
    output_norm: usize,
}

struct Pipelines {
    embed_q6k: MetalPipeline,
    f16_gemm: MetalPipeline,
    f16_gemv_1: MetalPipeline,
    ple_combine: MetalPipeline,
    rmsnorm_f32_f16: MetalPipeline,
    cast_f32_f16: MetalPipeline,
    post_norm_res: MetalPipeline,
    q4_gemv_1_store: MetalPipeline,
    q4_gemv_1_f32: MetalPipeline,
    q4_gemv_1_ple: MetalPipeline,
    q4_geglu_1: MetalPipeline,
    // Indexed by `m - 2` for m in 2..=6
    q4_gemv_m_store: [MetalPipeline; 5],
    q4_gemv_m_f32: [MetalPipeline; 5],
    q4_gemv_m_ple: [MetalPipeline; 5],
    q4_geglu_m: [MetalPipeline; 5],
    q4_gemm_16_store: MetalPipeline,
    q4_gemm_16_f32: MetalPipeline,
    q4_gemm_16_geglu: MetalPipeline,
    q4_gemm_16_ple: MetalPipeline,
    q4_gemm_32_store: MetalPipeline,
    q4_gemm_32_f32: MetalPipeline,
    q4_gemm_32_geglu: MetalPipeline,
    q4_gemm_32_ple: MetalPipeline,
    q4_gemm_64_store: MetalPipeline,
    q4_gemm_64_f32: MetalPipeline,
    q4_gemm_64_geglu: MetalPipeline,
    q4_gemm_64_ple: MetalPipeline,
    head_norm_rope: MetalPipeline,
    gqa_attn: MetalPipeline,
    gqa_attn_prefill: MetalPipeline,
    lm_head_1_argmax: MetalPipeline,
    lm_head_1_full: MetalPipeline,
    lm_head_multi: [MetalPipeline; 5],
    lm_head_reduce: MetalPipeline,
}

/// Stateful Metal 4.0 Gemma 4 E4B inference engine with persistent linear KV cache.
pub struct Gemma4Engine {
    ctx: MetalContext,
    pipes: Pipelines,
    gguf_buf: MetalBuffer,
    pub config: Gemma4Config,
    pub tokenizer: Gemma4Tokenizer,
    globals: GlobalOffsets,
    layers: Vec<LayerOffsets>,
    inv_freq_swa: MetalBuffer,
    inv_freq_global: MetalBuffer,
    // Persistent linear FP16 KV cache for layers 0..n_layer_kv (24 layers)
    kv_k: Vec<MetalBuffer>,
    kv_v: Vec<MetalBuffer>,
    // Private scratch buffers sized for MAX_PREFILL_BATCH
    x_buf: MetalBuffer,
    x_f16_buf: MetalBuffer,
    sub_f32_buf: MetalBuffer,
    ple_tok_buf: MetalBuffer,
    ple_proj_buf: MetalBuffer,
    ple_buf: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_out_buf: MetalBuffer,
    ff_up_buf: MetalBuffer,
    ff_mid_buf: MetalBuffer,
    ple_gate_buf: MetalBuffer,
    // Shared CPU/GPU I/O buffers
    tokens_buf: MetalBuffer,
    partials_buf: MetalBuffer,
    argmax_buf: MetalBuffer,
    logits_buf: MetalBuffer,
    /// Exact sequence of token IDs currently populated in `kv_k`/`kv_v` at positions `0..cached_tokens.len()`.
    pub cached_tokens: Vec<u32>,
}

impl Gemma4Engine {
    pub fn load(path: &Path) -> Result<Self> {
        let t0 = Instant::now();
        info!(path = %path.display(), "Loading Gemma 4 E4B GGUF into Metal 4 runtime");

        let file =
            File::open(path).with_context(|| format!("Failed to open GGUF {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).context("Failed to mmap GGUF file")? };
        let gguf = GgufFile::parse(&mmap)?;
        let cfg = gguf.config.clone();

        ensure!(cfg.n_embd == 2560, "Expected n_embd=2560, got {}", cfg.n_embd);
        ensure!(cfg.n_head == 8 && cfg.n_head_kv == 2, "Unexpected GQA heads");

        // Resolve global & per-layer byte offsets
        let globals = GlobalOffsets {
            tok_embd: require_tensor(&gguf, "token_embd.weight", GgmlType::Q6K)?,
            ple_tok_embd: require_tensor(&gguf, "per_layer_token_embd.weight", GgmlType::Q6K)?,
            ple_model_proj: require_tensor(&gguf, "per_layer_model_proj.weight", GgmlType::F16)?,
            ple_proj_norm: require_tensor(&gguf, "per_layer_proj_norm.weight", GgmlType::F32)?,
            output_norm: require_tensor(&gguf, "output_norm.weight", GgmlType::F32)?,
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let has_kv = l < cfg.n_layer_kv;
            let wk = if has_kv {
                Some(require_tensor(&gguf, &format!("blk.{l}.attn_k.weight"), GgmlType::Q4_0)?)
            } else {
                None
            };
            let wv = if has_kv {
                gguf.tensors
                    .get(&format!("blk.{l}.attn_v.weight"))
                    .map(|t| t.abs_offset)
                    .or(wk)
            } else {
                None
            };
            let k_norm = if has_kv {
                Some(require_tensor(
                    &gguf,
                    &format!("blk.{l}.attn_k_norm.weight"),
                    GgmlType::F32,
                )?)
            } else {
                None
            };
            let layer_out_scale = gguf
                .tensors
                .get(&format!("blk.{l}.layer_output_scale.weight"))
                .map(|t| t.abs_offset);

            layers.push(LayerOffsets {
                attn_norm: require_tensor(&gguf, &format!("blk.{l}.attn_norm.weight"), GgmlType::F32)?,
                wq: require_tensor(&gguf, &format!("blk.{l}.attn_q.weight"), GgmlType::Q4_0)?,
                wk,
                wv,
                wo: require_tensor(&gguf, &format!("blk.{l}.attn_output.weight"), GgmlType::Q4_0)?,
                q_norm: require_tensor(&gguf, &format!("blk.{l}.attn_q_norm.weight"), GgmlType::F32)?,
                k_norm,
                post_attn_norm: require_tensor(
                    &gguf,
                    &format!("blk.{l}.post_attention_norm.weight"),
                    GgmlType::F32,
                )?,
                ffn_norm: require_tensor(&gguf, &format!("blk.{l}.ffn_norm.weight"), GgmlType::F32)?,
                ffn_gate: require_tensor(&gguf, &format!("blk.{l}.ffn_gate.weight"), GgmlType::Q4_0)?,
                ffn_up: require_tensor(&gguf, &format!("blk.{l}.ffn_up.weight"), GgmlType::Q4_0)?,
                ffn_down: require_tensor(&gguf, &format!("blk.{l}.ffn_down.weight"), GgmlType::Q4_0)?,
                post_ffw_norm: require_tensor(
                    &gguf,
                    &format!("blk.{l}.post_ffw_norm.weight"),
                    GgmlType::F32,
                )?,
                ple_inp_gate: require_tensor(
                    &gguf,
                    &format!("blk.{l}.inp_gate.weight"),
                    GgmlType::Q4_0,
                )?,
                ple_proj: require_tensor(&gguf, &format!("blk.{l}.proj.weight"), GgmlType::Q4_0)?,
                ple_post_norm: require_tensor(
                    &gguf,
                    &format!("blk.{l}.post_norm.weight"),
                    GgmlType::F32,
                )?,
                layer_out_scale,
            });
        }

        // Precompute RoPE inverse frequencies (SWA + Proportional RoPE for Global)
        let half_swa = cfg.head_dim_swa / 2;
        let inv_swa: Vec<f32> = (0..half_swa)
            .map(|d| {
                (cfg.rope_freq_base_swa as f64)
                    .powf(-2.0 * (d as f64) / (cfg.head_dim_swa as f64)) as f32
            })
            .collect();

        let half_global = cfg.head_dim_global / 2;
        let first_global = (0..cfg.n_layer)
            .find(|&l| !cfg.is_swa[l])
            .context("No Global layer found")?;
        let rope_freqs_info = gguf
            .tensors
            .get("rope_freqs.weight")
            .or_else(|| gguf.tensors.get(&format!("blk.{first_global}.rope_freqs.weight")))
            .context("Missing required GGUF tensor 'rope_freqs.weight'")?;
        ensure!(
            rope_freqs_info.ggml_type == GgmlType::F32
                && rope_freqs_info.byte_len == half_global * 4,
            "Unexpected rope_freqs.weight layout"
        );
        let rf_bytes = &mmap[rope_freqs_info.abs_offset..rope_freqs_info.abs_offset + rope_freqs_info.byte_len];
        let inv_global: Vec<f32> = (0..half_global)
            .map(|d| {
                let f = f32::from_le_bytes(rf_bytes[d * 4..d * 4 + 4].try_into().unwrap());
                if f > 1e10 || f <= 0.0 || !f.is_finite() {
                    0.0 // Non-rotated dimension (Proportional RoPE)
                } else {
                    ((cfg.rope_freq_base_global as f64)
                        .powf(-2.0 * (d as f64) / (cfg.head_dim_global as f64))
                        / (f as f64)) as f32
                }
            })
            .collect();

        // Initialize Metal 4.0 context & compile pipelines
        let mut ctx = MetalContext::with_source(KERNEL_SOURCE)?;
        let pipes = Pipelines {
            embed_q6k: ctx.pipeline("g4_embed_q6k", &[], &[])?,
            f16_gemm: ctx.pipeline("g4_f16_gemm_32x64", &[], &[])?,
            f16_gemv_1: ctx.pipeline("g4_f16_gemv_1", &[], &[])?,
            ple_combine: ctx.pipeline("g4_ple_combine", &[], &[])?,
            rmsnorm_f32_f16: ctx.pipeline("g4_rmsnorm_f32_to_f16", &[], &[])?,
            cast_f32_f16: ctx.pipeline("g4_cast_f32_to_f16", &[], &[])?,
            post_norm_res: ctx.pipeline("g4_post_norm_res_f32", &[], &[])?,
            q4_gemv_1_store: ctx.pipeline("g4_q4_0_gemv_1", &[(0, EPI_STORE)], &[])?,
            q4_gemv_1_f32: ctx.pipeline("g4_q4_0_gemv_1", &[(0, EPI_STORE_F32)], &[])?,
            q4_gemv_1_ple: ctx.pipeline("g4_q4_0_gemv_1", &[(0, EPI_GELU_PLE)], &[])?,
            q4_geglu_1: ctx.pipeline("g4_q4_0_geglu_1", &[], &[])?,
            q4_gemv_m_store: [
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE), (1, 2)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE), (1, 3)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE), (1, 4)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE), (1, 5)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE), (1, 6)], &[])?,
            ],
            q4_gemv_m_f32: [
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE_F32), (1, 2)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE_F32), (1, 3)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE_F32), (1, 4)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE_F32), (1, 5)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_STORE_F32), (1, 6)], &[])?,
            ],
            q4_gemv_m_ple: [
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_GELU_PLE), (1, 2)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_GELU_PLE), (1, 3)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_GELU_PLE), (1, 4)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_GELU_PLE), (1, 5)], &[])?,
                ctx.pipeline("g4_q4_0_gemv_m", &[(0, EPI_GELU_PLE), (1, 6)], &[])?,
            ],
            q4_geglu_m: [
                ctx.pipeline("g4_q4_0_geglu_m", &[(1, 2)], &[])?,
                ctx.pipeline("g4_q4_0_geglu_m", &[(1, 3)], &[])?,
                ctx.pipeline("g4_q4_0_geglu_m", &[(1, 4)], &[])?,
                ctx.pipeline("g4_q4_0_geglu_m", &[(1, 5)], &[])?,
                ctx.pipeline("g4_q4_0_geglu_m", &[(1, 6)], &[])?,
            ],
            q4_gemm_16_store: ctx.pipeline("g4_q4_0_gemm_16x64", &[(0, EPI_STORE)], &[])?,
            q4_gemm_16_f32: ctx.pipeline("g4_q4_0_gemm_16x64", &[(0, EPI_STORE_F32)], &[])?,
            q4_gemm_16_geglu: ctx.pipeline("g4_q4_0_gemm_16x64", &[(0, EPI_GEGLU)], &[])?,
            q4_gemm_16_ple: ctx.pipeline("g4_q4_0_gemm_16x64", &[(0, EPI_GELU_PLE)], &[])?,
            q4_gemm_32_store: ctx.pipeline("g4_q4_0_gemm_32x64", &[(0, EPI_STORE)], &[])?,
            q4_gemm_32_f32: ctx.pipeline("g4_q4_0_gemm_32x64", &[(0, EPI_STORE_F32)], &[])?,
            q4_gemm_32_geglu: ctx.pipeline("g4_q4_0_gemm_32x64", &[(0, EPI_GEGLU)], &[])?,
            q4_gemm_32_ple: ctx.pipeline("g4_q4_0_gemm_32x64", &[(0, EPI_GELU_PLE)], &[])?,
            q4_gemm_64_store: ctx.pipeline("g4_q4_0_gemm_64x64", &[(0, EPI_STORE)], &[])?,
            q4_gemm_64_f32: ctx.pipeline("g4_q4_0_gemm_64x64", &[(0, EPI_STORE_F32)], &[])?,
            q4_gemm_64_geglu: ctx.pipeline("g4_q4_0_gemm_64x64", &[(0, EPI_GEGLU)], &[])?,
            q4_gemm_64_ple: ctx.pipeline("g4_q4_0_gemm_64x64", &[(0, EPI_GELU_PLE)], &[])?,
            head_norm_rope: ctx.pipeline("g4_head_norm_rope_store", &[], &[])?,
            gqa_attn: ctx.pipeline("g4_gqa_attention", &[], &[])?,
            gqa_attn_prefill: ctx.pipeline("g4_gqa_attn_prefill", &[], &[])?,
            lm_head_1_argmax: ctx.pipeline("g4_lm_head_q6k_1", &[], &[(2, false)])?,
            lm_head_1_full: ctx.pipeline("g4_lm_head_q6k_1", &[], &[(2, true)])?,
            lm_head_multi: [
                ctx.pipeline("g4_lm_head_q6k_multi", &[(1, 2)], &[])?,
                ctx.pipeline("g4_lm_head_q6k_multi", &[(1, 3)], &[])?,
                ctx.pipeline("g4_lm_head_q6k_multi", &[(1, 4)], &[])?,
                ctx.pipeline("g4_lm_head_q6k_multi", &[(1, 5)], &[])?,
                ctx.pipeline("g4_lm_head_q6k_multi", &[(1, 6)], &[])?,
            ],
            lm_head_reduce: ctx.pipeline("g4_lm_head_reduce", &[], &[])?,
        };

        let inv_freq_swa = ctx.buffer_from_slice(&inv_swa)?;
        let inv_freq_global = ctx.buffer_from_slice(&inv_global)?;

        // Zero-copy GPU buffer over entire GGUF mmap!
        let gguf_buf = ctx.wrap_mmap_nocopy(mmap)?;

        // Allocate persistent linear FP16 KV cache (StorageModePrivate) for layers 0..24
        let mut kv_k = Vec::with_capacity(cfg.n_layer_kv);
        let mut kv_v = Vec::with_capacity(cfg.n_layer_kv);
        for l in 0..cfg.n_layer_kv {
            let hd = if cfg.is_swa[l] {
                cfg.head_dim_swa
            } else {
                cfg.head_dim_global
            };
            let bytes = cfg.n_head_kv * MAX_CTX * hd * 2;
            kv_k.push(ctx.alloc_private_buffer(bytes)?);
            kv_v.push(ctx.alloc_private_buffer(bytes)?);
        }

        // Allocate private activation scratch buffers (MAX_PREFILL_BATCH)
        let max_q_dim = cfg.n_head * cfg.head_dim_global;
        let max_kv_dim = cfg.n_head_kv * cfg.head_dim_global;
        let ple_total = cfg.n_layer * cfg.n_embd_per_layer;

        let x_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_embd * 4)?;
        let x_f16_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_embd * 2)?;
        let sub_f32_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_embd * 4)?;
        let ple_tok_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * ple_total * 2)?;
        let ple_proj_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * ple_total * 4)?;
        let ple_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * ple_total * 2)?;
        let q_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * max_q_dim * 2)?;
        let k_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * max_kv_dim * 2)?;
        let v_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * max_kv_dim * 2)?;
        let attn_out_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * max_q_dim * 2)?;
        let ff_up_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_ff * 2)?;
        let ff_mid_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_ff * 2)?;
        let ple_gate_buf = ctx.alloc_private_buffer(MAX_PREFILL_BATCH * cfg.n_embd_per_layer * 2)?;

        // Shared CPU/GPU I/O buffers
        let tokens_buf = ctx.alloc_buffer(MAX_PREFILL_BATCH * 4)?;
        let partials_buf = ctx.alloc_buffer(MAX_VERIF_M * LM_HEAD_PARTS * 8)?;
        let argmax_buf = ctx.alloc_buffer(MAX_VERIF_M * 4)?;
        let logits_buf = ctx.alloc_buffer(cfg.n_vocab * 4)?;

        info!(
            device = %ctx.device_name(),
            load_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "Gemma 4 E4B Metal 4.0 runtime ready (zero-copy mmap)"
        );

        Ok(Self {
            ctx,
            pipes,
            gguf_buf,
            config: cfg,
            tokenizer: gguf.tokenizer,
            globals,
            layers,
            inv_freq_swa,
            inv_freq_global,
            kv_k,
            kv_v,
            x_buf,
            x_f16_buf,
            sub_f32_buf,
            ple_tok_buf,
            ple_proj_buf,
            ple_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            ff_up_buf,
            ff_mid_buf,
            ple_gate_buf,
            tokens_buf,
            partials_buf,
            argmax_buf,
            logits_buf,
            cached_tokens: Vec::with_capacity(MAX_CTX),
        })
    }

    pub fn clear_kv_cache(&mut self) {
        self.cached_tokens.clear();
    }

    /// Prefill `tokens` using automatic Longest Common Prefix KV cache reuse!
    ///
    /// - If `need_last_logits == false` (background speculative prefill), runs in small 64-token
    ///   chunks with `ForwardMode::KvOnly` (skipping layers 24..41 + LM head completely!) and
    ///   commits each chunk to `cached_tokens` so even an interrupted prefill is reused.
    /// - If `need_last_logits == true`, runs remaining tokens and computes the next-token prediction
    ///   (returns `Some(argmax_id)` when `!full_logits`, or populates `logits_buf` when `full_logits`).
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        need_last_logits: bool,
        full_logits: bool,
        cancel: &AtomicBool,
    ) -> Result<Option<u32>> {
        ensure!(!tokens.is_empty(), "Cannot prefill empty token slice");
        ensure!(
            tokens.len() <= MAX_CTX,
            "Prompt length {} exceeds MAX_CTX {MAX_CTX}",
            tokens.len()
        );

        let mut lcp = common_prefix_len(&self.cached_tokens, tokens);
        if need_last_logits && lcp == tokens.len() && lcp > 0 {
            // Re-evaluate final token so we have fresh logits/argmax for generation.
            lcp -= 1;
        }
        // O(1) zero-copy KV cache rollback!
        self.cached_tokens.truncate(lcp);

        if lcp == tokens.len() {
            return Ok(None);
        }

        let chunk_cap = if need_last_logits {
            MAX_PREFILL_BATCH
        } else {
            BG_PREFILL_CHUNK
        };

        let mut pos = lcp;
        let mut last_pred = None;
        while pos < tokens.len() {
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            let end = (pos + chunk_cap).min(tokens.len());
            let is_last_chunk = end == tokens.len();
            let mode = if is_last_chunk && need_last_logits {
                ForwardMode::LastTokenLogits { full_logits }
            } else {
                ForwardMode::KvOnly
            };
            let preds = self.forward_batch(&tokens[pos..end], pos, mode)?;
            self.cached_tokens.extend_from_slice(&tokens[pos..end]);
            if is_last_chunk && need_last_logits && !full_logits {
                last_pred = preds.first().copied();
            }
            pos = end;
        }

        Ok(last_pred)
    }

    /// Single-token decode step at `pos = self.cached_tokens.len()`.
    pub fn step_one(&mut self, token: u32, full_logits: bool) -> Result<u32> {
        let pos = self.cached_tokens.len();
        ensure!(pos < MAX_CTX, "KV cache full (MAX_CTX={MAX_CTX})");
        let preds = self.forward_batch(
            &[token],
            pos,
            ForwardMode::LastTokenLogits { full_logits },
        )?;
        self.cached_tokens.push(token);
        Ok(preds.first().copied().unwrap_or(0))
    }

    /// Batched Prompt Lookup speculative verification (`tokens.len()` in `2..=MAX_VERIF_M`).
    /// Appends all `tokens` into KV cache and returns argmax predictions for every position `0..M`.
    /// Caller must call `self.cached_tokens.truncate(base_len + accepted)` afterwards to discard rejected drafts!
    pub fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(
            (2..=MAX_VERIF_M).contains(&m),
            "verify_batch expects 2..={MAX_VERIF_M} tokens, got {m}"
        );
        let pos = self.cached_tokens.len();
        ensure!(pos + m <= MAX_CTX, "KV cache overflow during verification");
        let preds = self.forward_batch(tokens, pos, ForwardMode::AllTokensArgmax)?;
        self.cached_tokens.extend_from_slice(tokens);
        Ok(preds)
    }

    /// Sample a token from `logits_buf` (already softcapped on GPU) with top-k=40, top-p=0.95, temp.
    pub fn sample_from_logits(&self, temp: f32, rng: &mut u64) -> u32 {
        let logits = unsafe { self.logits_buf.as_slice::<f32>(self.config.n_vocab) };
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

        // Maintain a tiny top-40 candidate list in a single linear scan (zero heap allocations!).
        const TOP_K: usize = 40;
        let mut top: [(f32, u32); TOP_K] = [(f32::NEG_INFINITY, 0); TOP_K];
        let mut min_val = f32::NEG_INFINITY;
        let mut min_idx = 0usize;

        for (i, &v) in logits.iter().enumerate() {
            if v > min_val {
                top[min_idx] = (v, i as u32);
                // Recompute minimum inside the 40-element array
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

        // Sort descending by logit
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        let max_logit = top[0].0;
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

        // Top-p = 0.95 nucleus cutoff (always keep at least 1 candidate)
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

    fn forward_batch(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        mode: ForwardMode,
    ) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= MAX_PREFILL_BATCH, "Invalid batch size {m}");

        // Write input token IDs into shared GPU buffer
        unsafe {
            let dst = self.tokens_buf.as_mut_slice::<u32>(m);
            dst.copy_from_slice(tokens);
        }

        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_ple = cfg.n_embd_per_layer;
        let ple_total = cfg.n_layer * n_ple;

        let cmd = self.ctx.command_buffer()?;
        let enc = cmd.compute_encoder()?;

        // 1. Q6_K token embedding + per-layer token embedding lookup
        let embed_p = EmbedParams {
            m: m as i32,
            n_embd: n_embd as i32,
            n_layer: cfg.n_layer as i32,
            n_embd_ple: n_ple as i32,
            embd_scale: (n_embd as f32).sqrt(),
            ple_tok_scale: (n_ple as f32).sqrt(),
        };
        enc.set_pipeline(&self.pipes.embed_q6k);
        enc.set_buffer(&self.tokens_buf, 0, 0);
        enc.set_buffer(&self.gguf_buf, self.globals.tok_embd, 1);
        enc.set_buffer(&self.gguf_buf, self.globals.ple_tok_embd, 2);
        enc.set_buffer(&self.x_buf, 0, 3);
        enc.set_buffer(&self.x_f16_buf, 0, 4);
        enc.set_buffer(&self.ple_tok_buf, 0, 5);
        enc.set_bytes(&embed_p, 6);
        enc.dispatch_threadgroups(((n_embd / 256) + (ple_total / 256), m, 1), (32, 1, 1));

        // 2. Per-layer model projection (F16) + RMSNorm + combine into layer-major ple_buf[42, M, 256]
        let ple_proj_p = F16GemmParams {
            m: m as i32,
            n: ple_total as i32,
            k: n_embd as i32,
            scale: 1.0 / (n_embd as f32).sqrt(),
        };
        if m == 1 {
            enc.set_pipeline(&self.pipes.f16_gemv_1);
            enc.set_buffer(&self.x_f16_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, self.globals.ple_model_proj, 1);
            enc.set_buffer(&self.ple_proj_buf, 0, 2);
            enc.set_bytes(&ple_proj_p, 3);
            enc.dispatch_threadgroups((ple_total.div_ceil(8), 1, 1), (64, 1, 1));
        } else {
            enc.set_pipeline(&self.pipes.f16_gemm);
            enc.set_buffer(&self.x_f16_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, self.globals.ple_model_proj, 1);
            enc.set_buffer(&self.ple_proj_buf, 0, 2);
            enc.set_bytes(&ple_proj_p, 3);
            enc.dispatch_threadgroups((ple_total.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }

        let n_layers_to_run = match mode {
            ForwardMode::KvOnly => cfg.n_layer_kv, // 43% FREE SKIP of layers 24..41!
            ForwardMode::LastTokenLogits { .. } | ForwardMode::AllTokensArgmax => cfg.n_layer,
        };

        let ple_comb_p = PleCombineParams {
            m: m as i32,
            n_layer: cfg.n_layer as i32,
            d: n_ple as i32,
            eps: cfg.rms_eps,
            inv_sqrt2: std::f32::consts::FRAC_1_SQRT_2,
        };
        enc.set_pipeline(&self.pipes.ple_combine);
        enc.set_buffer(&self.ple_proj_buf, 0, 0);
        enc.set_buffer(&self.ple_tok_buf, 0, 1);
        enc.set_buffer(&self.gguf_buf, self.globals.ple_proj_norm, 2);
        enc.set_buffer(&self.ple_buf, 0, 3);
        enc.set_bytes(&ple_comb_p, 4);
        enc.dispatch_threadgroups((n_layers_to_run, m, 1), (256, 1, 1));

        // 3. Transformer layers
        for l in 0..n_layers_to_run {
            let lw = &self.layers[l];
            let has_kv = l < cfg.n_layer_kv;
            let kv_src = cfg.kv_src_layer[l];
            let is_swa = cfg.is_swa[l];
            let hd = if is_swa {
                cfg.head_dim_swa
            } else {
                cfg.head_dim_global
            };
            let q_dim = cfg.n_head * hd;
            let kv_dim = cfg.n_head_kv * hd;
            let inv_freq = if is_swa {
                &self.inv_freq_swa
            } else {
                &self.inv_freq_global
            };

            // 43% FREE PREFILL SKIP: for top shared-KV layers (l >= 24) in LastTokenLogits mode,
            // slice directly to the final row (M = 1) with zero buffer copies!
            let slice_last_only =
                !has_kv && m > 1 && matches!(mode, ForwardMode::LastTokenLogits { .. });
            let cur_m = if slice_last_only { 1 } else { m };
            let cur_pos0 = if slice_last_only { pos0 + m - 1 } else { pos0 };
            let x_off = if slice_last_only {
                (m - 1) * n_embd * 4
            } else {
                0
            };
            let ple_off = if slice_last_only {
                (l * m + (m - 1)) * n_ple * 2
            } else {
                l * m * n_ple * 2
            };

            // 3a. attn_norm: x[cur_m, 2560] (f32) -> x_f16_buf[cur_m, 2560] (f16)
            let norm_p = NormParams {
                d: n_embd as i32,
                eps: cfg.rms_eps,
                has_layer_scale: 0,
                pad: 0,
            };
            enc.set_pipeline(&self.pipes.rmsnorm_f32_f16);
            enc.set_buffer(&self.x_buf, x_off, 0);
            enc.set_buffer(&self.gguf_buf, lw.attn_norm, 1);
            enc.set_buffer(&self.x_f16_buf, 0, 2);
            enc.set_bytes(&norm_p, 3);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            // 3b. Q projection (+ K, V projections for KV layers)
            self.encode_q4_linear(
                &enc,
                cur_m,
                q_dim,
                n_embd,
                EPI_STORE,
                &self.x_f16_buf,
                lw.wq,
                &self.x_f16_buf,
                0,
                &self.q_buf,
            );
            if has_kv {
                let wk_off = lw.wk.unwrap();
                let wv_off = lw.wv.unwrap();
                self.encode_q4_linear(
                    &enc,
                    cur_m,
                    kv_dim,
                    n_embd,
                    EPI_STORE,
                    &self.x_f16_buf,
                    wk_off,
                    &self.x_f16_buf,
                    0,
                    &self.k_buf,
                );
                if wv_off != wk_off {
                    self.encode_q4_linear(
                        &enc,
                        cur_m,
                        kv_dim,
                        n_embd,
                        EPI_STORE,
                        &self.x_f16_buf,
                        wv_off,
                        &self.x_f16_buf,
                        0,
                        &self.v_buf,
                    );
                }
            }

            // 3c. Q RMSNorm + RoPE (in-place on q_buf)
            let q_rope_p = RopeNormParams {
                m: cur_m as i32,
                n_head: cfg.n_head as i32,
                hd: hd as i32,
                pos0: cur_pos0 as i32,
                max_ctx: MAX_CTX as i32,
                eps: cfg.rms_eps,
                is_kv_cache: 0,
                apply_rope: 1,
            };
            enc.set_pipeline(&self.pipes.head_norm_rope);
            enc.set_buffer(&self.q_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, lw.q_norm, 1);
            enc.set_buffer(inv_freq, 0, 2);
            enc.set_buffer(&self.q_buf, 0, 3);
            enc.set_bytes(&q_rope_p, 4);
            enc.dispatch_threadgroups((cfg.n_head, cur_m, 1), (hd / 2, 1, 1));

            // 3d. K RMSNorm + RoPE -> kv_k[l], V weightless RMSNorm -> kv_v[l]
            if has_kv {
                let k_rope_p = RopeNormParams {
                    m: cur_m as i32,
                    n_head: cfg.n_head_kv as i32,
                    hd: hd as i32,
                    pos0: cur_pos0 as i32,
                    max_ctx: MAX_CTX as i32,
                    eps: cfg.rms_eps,
                    is_kv_cache: 1,
                    apply_rope: 1,
                };
                enc.set_pipeline(&self.pipes.head_norm_rope);
                enc.set_buffer(&self.k_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, lw.k_norm.unwrap(), 1);
                enc.set_buffer(inv_freq, 0, 2);
                enc.set_buffer(&self.kv_k[l], 0, 3);
                enc.set_bytes(&k_rope_p, 4);
                enc.dispatch_threadgroups((cfg.n_head_kv, cur_m, 1), (hd / 2, 1, 1));

                let v_src = if lw.wv == lw.wk {
                    &self.k_buf
                } else {
                    &self.v_buf
                };
                let v_norm_p = RopeNormParams {
                    m: cur_m as i32,
                    n_head: cfg.n_head_kv as i32,
                    hd: hd as i32,
                    pos0: cur_pos0 as i32,
                    max_ctx: MAX_CTX as i32,
                    eps: cfg.rms_eps,
                    is_kv_cache: 1,
                    apply_rope: 0,
                };
                enc.set_pipeline(&self.pipes.head_norm_rope);
                enc.set_buffer(v_src, 0, 0);
                enc.set_buffer(&self.gguf_buf, lw.q_norm, 1); // unused when apply_rope == 0
                enc.set_buffer(inv_freq, 0, 2);               // unused when apply_rope == 0
                enc.set_buffer(&self.kv_v[l], 0, 3);
                enc.set_bytes(&v_norm_p, 4);
                enc.dispatch_threadgroups((cfg.n_head_kv, cur_m, 1), (hd / 2, 1, 1));
            }

            // 3e. GQA Attention (scale = 1.0, SWA-512 or Global causal)
            let attn_p = AttnParams {
                m: cur_m as i32,
                n_head: cfg.n_head as i32,
                n_head_kv: cfg.n_head_kv as i32,
                hd: hd as i32,
                pos0: cur_pos0 as i32,
                max_ctx: MAX_CTX as i32,
                window: if is_swa { cfg.sliding_window as i32 } else { 0 },
                pad: 0,
            };
            if cur_m >= 16 {
                enc.set_pipeline(&self.pipes.gqa_attn_prefill);
                enc.set_buffer(&self.q_buf, 0, 0);
                enc.set_buffer(&self.kv_k[kv_src], 0, 1);
                enc.set_buffer(&self.kv_v[kv_src], 0, 2);
                enc.set_buffer(&self.attn_out_buf, 0, 3);
                enc.set_bytes(&attn_p, 4);
                enc.dispatch_threadgroups((cfg.n_head, cur_m.div_ceil(4), 1), (128, 1, 1));
            } else {
                enc.set_pipeline(&self.pipes.gqa_attn);
                enc.set_buffer(&self.q_buf, 0, 0);
                enc.set_buffer(&self.kv_k[kv_src], 0, 1);
                enc.set_buffer(&self.kv_v[kv_src], 0, 2);
                enc.set_buffer(&self.attn_out_buf, 0, 3);
                enc.set_bytes(&attn_p, 4);
                enc.dispatch_threadgroups((cfg.n_head, cur_m, 1), (128, 1, 1));
            }

            // 3f. Output projection wo -> sub_f32_buf + post_attention_norm + residual -> x_buf
            self.encode_q4_linear(
                &enc,
                cur_m,
                n_embd,
                q_dim,
                EPI_STORE_F32,
                &self.attn_out_buf,
                lw.wo,
                &self.attn_out_buf,
                0,
                &self.sub_f32_buf,
            );

            enc.set_pipeline(&self.pipes.post_norm_res);
            enc.set_buffer(&self.x_buf, x_off, 0);
            enc.set_buffer(&self.sub_f32_buf, 0, 1);
            enc.set_buffer(&self.gguf_buf, lw.post_attn_norm, 2);
            enc.set_buffer(&self.gguf_buf, lw.post_attn_norm, 3); // unused
            enc.set_buffer(&self.x_buf, x_off, 4);
            enc.set_bytes(&norm_p, 5);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            // 3g. FFN: ffn_norm -> ffn_up -> fused (gelu_tanh(ffn_gate) * ffn_up) -> ffn_down -> post_ffw_norm + residual
            enc.set_pipeline(&self.pipes.rmsnorm_f32_f16);
            enc.set_buffer(&self.x_buf, x_off, 0);
            enc.set_buffer(&self.gguf_buf, lw.ffn_norm, 1);
            enc.set_buffer(&self.x_f16_buf, 0, 2);
            enc.set_bytes(&norm_p, 3);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            if cur_m == 1 {
                let geglu_p = Q4GemmParams {
                    m: 1,
                    n: n_ff as i32,
                    k: n_embd as i32,
                    pad: 0,
                };
                enc.set_pipeline(&self.pipes.q4_geglu_1);
                enc.set_buffer(&self.x_f16_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, lw.ffn_gate, 1);
                enc.set_buffer(&self.gguf_buf, lw.ffn_up, 2);
                enc.set_buffer(&self.ff_mid_buf, 0, 3);
                enc.set_bytes(&geglu_p, 4);
                enc.dispatch_threadgroups((n_ff.div_ceil(4), 1, 1), (64, 1, 1));
            } else if cur_m <= MAX_VERIF_M {
                let geglu_p = Q4GemmParams {
                    m: cur_m as i32,
                    n: n_ff as i32,
                    k: n_embd as i32,
                    pad: 0,
                };
                enc.set_pipeline(&self.pipes.q4_geglu_m[cur_m - 2]);
                enc.set_buffer(&self.x_f16_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, lw.ffn_gate, 1);
                enc.set_buffer(&self.gguf_buf, lw.ffn_up, 2);
                enc.set_buffer(&self.ff_mid_buf, 0, 3);
                enc.set_bytes(&geglu_p, 4);
                enc.dispatch_threadgroups((n_ff.div_ceil(2), 1, 1), (64, 1, 1));
            } else {
                self.encode_q4_linear(
                    &enc,
                    cur_m,
                    n_ff,
                    n_embd,
                    EPI_STORE,
                    &self.x_f16_buf,
                    lw.ffn_up,
                    &self.x_f16_buf,
                    0,
                    &self.ff_up_buf,
                );
                self.encode_q4_linear(
                    &enc,
                    cur_m,
                    n_ff,
                    n_embd,
                    EPI_GEGLU,
                    &self.x_f16_buf,
                    lw.ffn_gate,
                    &self.ff_up_buf,
                    0,
                    &self.ff_mid_buf,
                );
            }
            self.encode_q4_linear(
                &enc,
                cur_m,
                n_embd,
                n_ff,
                EPI_STORE_F32,
                &self.ff_mid_buf,
                lw.ffn_down,
                &self.ff_mid_buf,
                0,
                &self.sub_f32_buf,
            );

            enc.set_pipeline(&self.pipes.post_norm_res);
            enc.set_buffer(&self.x_buf, x_off, 0);
            enc.set_buffer(&self.sub_f32_buf, 0, 1);
            enc.set_buffer(&self.gguf_buf, lw.post_ffw_norm, 2);
            enc.set_buffer(&self.gguf_buf, lw.post_ffw_norm, 3); // unused
            enc.set_buffer(&self.x_buf, x_off, 4);
            enc.set_bytes(&norm_p, 5);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            // 3h. Per-Layer Embedding (PLE) residual block:
            //     convert x_buf (pe_in) -> half? Wait: inp_gate takes pe_in directly (NO pre-norm!).
            //     Reuse `g4_rmsnorm`? No! `inp_gate` takes raw `pe_in` (not normed)!
            //     Let's cast `pe_in`? WAIT: let's check if we need a f32->f16 cast kernel or if
            //     we should add a 10-line `g4_cast_f32_to_f16` kernel!
            //     YES — we MUST NOT normalize `pe_in` before `inp_gate`! Let's invoke `g4_cast_f32_to_f16`!
            //     (We'll add `g4_cast_f32_to_f16` right below!)
            self.encode_ple_block(&enc, cur_m, x_off, ple_off, lw);
        }

        // 4. Final output_norm + Tied Q6_K LM head (skipped in KvOnly mode!)
        let out_rows = match mode {
            ForwardMode::KvOnly => {
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed()?;
                return Ok(Vec::new());
            }
            ForwardMode::LastTokenLogits { .. } => 1,
            ForwardMode::AllTokensArgmax => m,
        };
        let final_x_off = match mode {
            ForwardMode::LastTokenLogits { .. } if m > 1 => (m - 1) * n_embd * 4,
            _ => 0,
        };
        let full_logits = matches!(mode, ForwardMode::LastTokenLogits { full_logits: true });

        let out_norm_p = NormParams {
            d: n_embd as i32,
            eps: cfg.rms_eps,
            has_layer_scale: 0,
            pad: 0,
        };
        enc.set_pipeline(&self.pipes.rmsnorm_f32_f16);
        enc.set_buffer(&self.x_buf, final_x_off, 0);
        enc.set_buffer(&self.gguf_buf, self.globals.output_norm, 1);
        enc.set_buffer(&self.x_f16_buf, 0, 2);
        enc.set_bytes(&out_norm_p, 3);
        enc.dispatch_threadgroups((out_rows, 1, 1), (256, 1, 1));

        let lm_p = LmHeadParams {
            m: out_rows as i32,
            n_vocab: cfg.n_vocab as i32,
            k: n_embd as i32,
            n_parts: LM_HEAD_PARTS as i32,
            softcap: cfg.final_logit_softcap,
        };
        if full_logits {
            enc.set_pipeline(&self.pipes.lm_head_1_full);
            enc.set_buffer(&self.x_f16_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, self.globals.tok_embd, 1);
            enc.set_buffer(&self.partials_buf, 0, 2);
            enc.set_buffer(&self.logits_buf, 0, 3);
            enc.set_bytes(&lm_p, 4);
            enc.dispatch_threadgroups((LM_HEAD_PARTS, 1, 1), (128, 1, 1));
        } else {
            if out_rows == 1 {
                enc.set_pipeline(&self.pipes.lm_head_1_argmax);
                enc.set_buffer(&self.x_f16_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, self.globals.tok_embd, 1);
                enc.set_buffer(&self.partials_buf, 0, 2);
                enc.set_buffer(&self.logits_buf, 0, 3);
                enc.set_bytes(&lm_p, 4);
                enc.dispatch_threadgroups((LM_HEAD_PARTS, 1, 1), (128, 1, 1));
            } else {
                // 3KB block-tiled single-pass Q6_K LM head (reads 550MB ONCE for all M in 2..=6!)
                enc.set_pipeline(&self.pipes.lm_head_multi[out_rows - 2]);
                enc.set_buffer(&self.x_f16_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, self.globals.tok_embd, 1);
                enc.set_buffer(&self.partials_buf, 0, 2);
                enc.set_bytes(&lm_p, 3);
                enc.dispatch_threadgroups((LM_HEAD_PARTS, 1, 1), (128, 1, 1));
            }

            let n_parts_i32 = LM_HEAD_PARTS as i32;
            enc.set_pipeline(&self.pipes.lm_head_reduce);
            enc.set_buffer(&self.partials_buf, 0, 0);
            enc.set_buffer(&self.argmax_buf, 0, 1);
            enc.set_bytes(&n_parts_i32, 2);
            enc.dispatch_threadgroups((out_rows, 1, 1), (256, 1, 1));
        }

        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed()?;

        if full_logits {
            Ok(Vec::new())
        } else {
            let out = unsafe { self.argmax_buf.as_slice::<u32>(out_rows) };
            Ok(out.to_vec())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q4_linear(
        &self,
        enc: &MetalComputeEncoder,
        m: usize,
        n: usize,
        k: usize,
        epi: i32,
        x_buf: &MetalBuffer,
        w_off: usize,
        aux_buf: &MetalBuffer,
        aux_off: usize,
        out_buf: &MetalBuffer,
    ) {
        let p = Q4GemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            pad: 0,
        };
        if m == 1 {
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemv_1_f32,
                EPI_GELU_PLE => &self.pipes.q4_gemv_1_ple,
                _ => &self.pipes.q4_gemv_1_store,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(x_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, w_off, 1);
            enc.set_buffer(aux_buf, aux_off, 2);
            enc.set_buffer(out_buf, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (64, 1, 1));
        } else if m <= MAX_VERIF_M {
            let idx = m - 2;
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemv_m_f32[idx],
                EPI_GELU_PLE => &self.pipes.q4_gemv_m_ple[idx],
                _ => &self.pipes.q4_gemv_m_store[idx],
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(x_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, w_off, 1);
            enc.set_buffer(aux_buf, aux_off, 2);
            enc.set_buffer(out_buf, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (64, 1, 1));
        } else if m <= 24 {
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemm_16_f32,
                EPI_GEGLU => &self.pipes.q4_gemm_16_geglu,
                EPI_GELU_PLE => &self.pipes.q4_gemm_16_ple,
                _ => &self.pipes.q4_gemm_16_store,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(x_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, w_off, 1);
            enc.set_buffer(aux_buf, aux_off, 2);
            enc.set_buffer(out_buf, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(16), 1), (128, 1, 1));
        } else if m <= 48 {
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemm_32_f32,
                EPI_GEGLU => &self.pipes.q4_gemm_32_geglu,
                EPI_GELU_PLE => &self.pipes.q4_gemm_32_ple,
                _ => &self.pipes.q4_gemm_32_store,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(x_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, w_off, 1);
            enc.set_buffer(aux_buf, aux_off, 2);
            enc.set_buffer(out_buf, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        } else {
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemm_64_f32,
                EPI_GEGLU => &self.pipes.q4_gemm_64_geglu,
                EPI_GELU_PLE => &self.pipes.q4_gemm_64_ple,
                _ => &self.pipes.q4_gemm_64_store,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(x_buf, 0, 0);
            enc.set_buffer(&self.gguf_buf, w_off, 1);
            enc.set_buffer(aux_buf, aux_off, 2);
            enc.set_buffer(out_buf, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (256, 1, 1));
        }
    }

    fn encode_ple_block(
        &self,
        enc: &MetalComputeEncoder,
        cur_m: usize,
        x_off: usize,
        ple_off: usize,
        lw: &LayerOffsets,
    ) {
        let n_embd = self.config.n_embd;
        let n_ple = self.config.n_embd_per_layer;

        // Cast raw `pe_in` (x_buf, FP32) -> `x_f16_buf` (FP16) with NO normalization!
        // `rmsnorm_f32_to_f16` with `has_layer_scale == -1`? Better: dedicated `g4_cast_f32_to_f16`!
        let cast_n = (cur_m * n_embd) as i32;
        enc.set_pipeline(&self.pipes.cast_f32_f16);
        enc.set_buffer(&self.x_buf, x_off, 0);
        enc.set_buffer(&self.x_f16_buf, 0, 1);
        enc.set_bytes(&cast_n, 2);
        enc.dispatch_threadgroups(((cur_m * n_embd).div_ceil(256 * 4), 1, 1), (256, 1, 1));

        // pg = gelu_tanh(pe_in @ inp_gate^T) * ple[l]
        self.encode_q4_linear(
            enc,
            cur_m,
            n_ple,
            n_embd,
            EPI_GELU_PLE,
            &self.x_f16_buf,
            lw.ple_inp_gate,
            &self.ple_buf,
            ple_off,
            &self.ple_gate_buf,
        );

        // proj = pg @ per_layer_proj^T -> sub_f32_buf
        self.encode_q4_linear(
            enc,
            cur_m,
            n_embd,
            n_ple,
            EPI_STORE_F32,
            &self.ple_gate_buf,
            lw.ple_proj,
            &self.ple_gate_buf,
            0,
            &self.sub_f32_buf,
        );

        // x = (pe_in + rmsnorm(proj, post_norm, eps)) * layer_output_scale
        let (has_ls, ls_off) = match lw.layer_out_scale {
            Some(off) => (1, off),
            None => (0, lw.ple_post_norm),
        };
        let norm_p = NormParams {
            d: n_embd as i32,
            eps: self.config.rms_eps,
            has_layer_scale: has_ls,
            pad: 0,
        };
        enc.set_pipeline(&self.pipes.post_norm_res);
        enc.set_buffer(&self.x_buf, x_off, 0);
        enc.set_buffer(&self.sub_f32_buf, 0, 1);
        enc.set_buffer(&self.gguf_buf, lw.ple_post_norm, 2);
        enc.set_buffer(&self.gguf_buf, ls_off, 3);
        enc.set_buffer(&self.x_buf, x_off, 4);
        enc.set_bytes(&norm_p, 5);
        enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));
    }
}

fn require_tensor(gguf: &GgufFile, name: &str, expected: GgmlType) -> Result<usize> {
    let info = gguf.tensor(name)?;
    ensure!(
        info.ggml_type == expected,
        "Tensor '{name}' has type {:?}, expected {:?}",
        info.ggml_type,
        expected
    );
    Ok(info.abs_offset)
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// =================================================================================================
// Prompt Lookup Speculative Decoding (Lossless!)
// =================================================================================================

/// Find up to `max_draft` continuation tokens from `source` (the tokenized `<selected_text>`)
/// by matching the longest recent suffix (`3`, `2`, or `1` tokens) of `generated` (or the last
/// anchor token when starting from empty output).
fn lookup_prompt_draft(
    source: &[u32],
    recent: &[u32],
    max_draft: usize,
) -> Vec<u32> {
    if source.len() < 2 || recent.is_empty() || max_draft == 0 {
        return Vec::new();
    }
    let max_ngram = recent.len().min(4);
    if max_ngram < 2 {
        return Vec::new();
    }
    for ngram in (2..=max_ngram).rev() {
        let needle = &recent[recent.len() - ngram..];
        // Search from right to left (or left to right? For polishing/editing, text is generated
        // monotonically from start to end of `<selected_text>`, so searching left-to-right for
        // the earliest match AFTER our rough cursor, or simply searching all positions, works great.
        // Searching left-to-right for `ngram >= 2` is super accurate!).
        if source.len() <= ngram {
            continue;
        }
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

// =================================================================================================
// EmbeddedGemma4MetalProvider (LlmProvider implementation)
// =================================================================================================

pub struct EmbeddedGemma4MetalProvider {
    cfg: LlmConfig,
    model_path: PathBuf,
    engine: Arc<Mutex<Option<Gemma4Engine>>>,
    /// Preemptive cancellation flag for background speculative prefill:
    /// whenever a real `edit_text_stream` arrives, it flips this to `true` so any in-flight
    /// background prefill yields the engine lock immediately (<40ms).
    bg_cancel: Arc<AtomicBool>,
}

impl EmbeddedGemma4MetalProvider {
    pub fn new(cfg: &LlmConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            model_path: llm_model_path(cfg),
            engine: Arc::new(Mutex::new(None)),
            bg_cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[async_trait]
impl LlmProvider for EmbeddedGemma4MetalProvider {
    fn id(&self) -> &str {
        "embedded_llama_cpp"
    }

    fn display_name(&self) -> &str {
        "Gemma 4 E4B (Metal 4)"
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_llm_model_ready(&self.cfg);
        let loaded = self.engine.lock().map(|g| g.is_some()).unwrap_or(false);
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded in Metal 4 GPU memory".to_string()
            } else if downloaded {
                "Model downloaded (loads on first edit)".to_string()
            } else {
                "Model not downloaded yet".to_string()
            },
        }
    }

    async fn preload(&self) -> Result<()> {
        let engine_arc = Arc::clone(&self.engine);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();
        let bg_cancel = Arc::clone(&self.bg_cancel);
        tokio::task::spawn_blocking(move || {
            let mut guard = engine_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM engine lock poisoned"))?;
            if guard.is_some() || !is_llm_model_ready(&cfg) {
                return Ok(());
            }
            let mut eng = Gemma4Engine::load(&path)?;
            // Pre-warm the default Polish system prompt + static instruction into KV cache
            // so even an instant dictation starts with the entire prompt prefix hot in GPU memory!
            let warm_prefix = format_gemma4_polish_speculative_prefix(
                &cfg.polish_system_prompt,
                cfg.polish_reasoning,
                None,
                None,
                POLISH_INSTRUCTION,
                None,
            );
            let sys_tokens = eng.tokenizer.encode(&warm_prefix, true, true);
            if !sys_tokens.is_empty() && sys_tokens.len() < MAX_CTX {
                let _ = eng.prefill_tokens(&sys_tokens, false, false, &bg_cancel);
                debug!(
                    tokens = sys_tokens.len(),
                    "Pre-warmed Gemma 4 Polish prefix KV cache"
                );
            }
            *guard = Some(eng);
            Ok(())
        })
        .await?
    }

    async fn prefill_prefix(&self, prompt_prefix: String) {
        if prompt_prefix.is_empty() {
            return;
        }
        let engine_arc = Arc::clone(&self.engine);
        let bg_cancel = Arc::clone(&self.bg_cancel);
        // Cancel any previous background prefill first, then start fresh.
        bg_cancel.store(true, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || {
            let Ok(mut guard) = engine_arc.lock() else {
                return;
            };
            let Some(eng) = guard.as_mut() else {
                return;
            };
            bg_cancel.store(false, Ordering::Release);
            let tokens = eng.tokenizer.encode(&prompt_prefix, true, true);
            if tokens.is_empty() || tokens.len() >= MAX_CTX - 64 {
                return;
            }
            let t0 = Instant::now();
            let before = common_prefix_len(&eng.cached_tokens, &tokens);
            if before == tokens.len() {
                return;
            }
            if let Ok(_) = eng.prefill_tokens(&tokens, false, false, &bg_cancel) {
                debug!(
                    total_tokens = tokens.len(),
                    new_tokens = eng.cached_tokens.len().saturating_sub(before),
                    elapsed_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "Speculative background KV prefill completed"
                );
            }
        })
        .await;
    }

    async fn edit_text_stream(
        &self,
        req: &EditRequest,
        on_delta: TokenCallback,
    ) -> Result<EditResult> {
        // Immediately interrupt any in-flight background speculative prefill!
        self.bg_cancel.store(true, Ordering::Release);

        let req_owned = req.clone();
        let engine_arc = Arc::clone(&self.engine);
        let path = self.model_path.clone();
        let cfg = self.cfg.clone();

        tokio::task::spawn_blocking(move || {
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            let mut guard = engine_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM engine lock poisoned"))?;
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            if guard.is_none() {
                ensure!(
                    is_llm_model_ready(&cfg),
                    "Gemma 4 E4B モデルが未ダウンロードです。メニューバーからダウンロードしてください。"
                );
                *guard = Some(Gemma4Engine::load(&path)?);
            }
            let eng = guard.as_mut().unwrap();
            let raw = run_metal_edit(eng, &req_owned, &on_delta)?;
            if req_owned.cancel.load(Ordering::Acquire) {
                bail!("Cancelled");
            }
            let stripped = strip_thought_blocks(&raw);
            Ok(EditResult {
                replacement_text: clean_llm_replacement(&stripped, &req_owned.selected_text),
            })
        })
        .await?
    }
}

/// Build the reusable `<|turn>system\n...<turn|>\n` prefix (matches `format_gemma4_chat_prompt`).
pub fn format_gemma4_system_prefix(system_prompt: &str, reasoning: bool) -> String {
    let mut prompt = String::with_capacity(system_prompt.len() + 256);
    prompt.push_str("<|turn>system\n");
    if reasoning {
        prompt.push_str("<|think|>\n");
    }
    prompt.push_str(system_prompt.trim());
    if reasoning {
        prompt.push_str(
            "\nKeep your internal reasoning very brief (2-4 short lines max): quickly identify the exact edits needed without overthinking or second-guessing, then output the final text immediately.",
        );
    }
    prompt.push_str("<turn|>\n");
    prompt
}

/// Build a speculative prompt prefix for Dictation Polish mode (`instruction_first = true`).
///
/// Prefills `<system> + <surrounding_context> + <instruction> + <selected_text>\n{committed_speech}`
/// while the user is speaking, leaving only the final ~5–15 tokens on hotkey release!
pub fn format_gemma4_polish_speculative_prefix(
    system_prompt: &str,
    reasoning: bool,
    context_before: Option<&str>,
    context_after: Option<&str>,
    instruction: &str,
    committed_speech: Option<&str>,
) -> String {
    let mut prompt = format_gemma4_system_prefix(system_prompt, reasoning);
    let before = context_before.filter(|s| !s.trim().is_empty());
    let after = context_after.filter(|s| !s.trim().is_empty());

    prompt.push_str("<|turn>user\n");
    if before.is_some() || after.is_some() {
        prompt.push_str(
            "<surrounding_context note=\"reference only — match terminology, tone, and continuity, but NEVER repeat or include any of this surrounding text in your output\">\n",
        );
        if let Some(b) = before {
            prompt.push_str("<before>\n");
            prompt.push_str(b);
            prompt.push_str("\n</before>\n");
        }
        if let Some(a) = after {
            prompt.push_str("<after>\n");
            prompt.push_str(a);
            prompt.push_str("\n</after>\n");
        }
        prompt.push_str("</surrounding_context>\n\n");
    }
    prompt.push_str("<instruction>\n");
    prompt.push_str(instruction);
    prompt.push_str("\n</instruction>\n\n<selected_text>\n");
    if let Some(speech) = committed_speech {
        prompt.push_str(speech);
    }
    prompt
}

/// Build a speculative prompt prefix for Edit mode (first turn OR multi-turn follow-up).
///
/// Prefills the entire `<system> + <surrounding_context> + <selected_text>` (or full conversation
/// history) immediately on Push-to-Talk press, plus any committed speech of the spoken instruction!
pub fn format_gemma4_edit_speculative_prefix(
    system_prompt: &str,
    reasoning: bool,
    context_before: Option<&str>,
    context_after: Option<&str>,
    selected_text: &str,
    history: &[EditTurn],
    committed_instruction: Option<&str>,
) -> String {
    let mut prompt = format_gemma4_system_prefix(system_prompt, reasoning);
    if history.is_empty() {
        let before = context_before.filter(|s| !s.trim().is_empty());
        let after = context_after.filter(|s| !s.trim().is_empty());
        prompt.push_str("<|turn>user\n");
        if before.is_some() || after.is_some() {
            prompt.push_str(
                "<surrounding_context note=\"reference only — match terminology, tone, and continuity, but NEVER repeat or include any of this surrounding text in your output\">\n",
            );
            if let Some(b) = before {
                prompt.push_str("<before>\n");
                prompt.push_str(b);
                prompt.push_str("\n</before>\n");
            }
            if let Some(a) = after {
                prompt.push_str("<after>\n");
                prompt.push_str(a);
                prompt.push_str("\n</after>\n");
            }
            prompt.push_str("</surrounding_context>\n\n");
        }
        prompt.push_str("<selected_text>\n");
        prompt.push_str(selected_text);
        prompt.push_str("\n</selected_text>\n\n<instruction>\n");
        if let Some(inst) = committed_instruction {
            prompt.push_str(inst);
        }
    } else {
        for (idx, turn) in history.iter().enumerate() {
            let user_turn = if idx == 0 {
                build_edit_user_prompt(
                    selected_text,
                    &turn.instruction,
                    context_before,
                    context_after,
                )
            } else {
                build_followup_user_prompt(&turn.instruction)
            };
            prompt.push_str("<|turn>user\n");
            prompt.push_str(&user_turn);
            prompt.push_str("<turn|>\n");
            prompt.push_str("<|turn>model\n");
            prompt.push_str(turn.result.trim());
            prompt.push_str("<turn|>\n");
        }
        prompt.push_str("<|turn>user\n<follow_up_instruction>\n");
        if let Some(inst) = committed_instruction {
            prompt.push_str(inst);
        }
    }
    prompt
}

/// Render the exact Google Gemma 4 Canonical Chat Template (bit-identical to `embedded_llama.rs`).
pub fn format_gemma4_chat_prompt(req: &EditRequest) -> String {
    let mut prompt = format_gemma4_system_prefix(&req.system_prompt, req.reasoning);

    if req.history.is_empty() {
        let user_prompt = build_edit_user_prompt_ordered(
            &req.selected_text,
            &req.instruction,
            req.context_before.as_deref(),
            req.context_after.as_deref(),
            req.instruction_first,
        );
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&user_prompt);
        prompt.push_str("<turn|>\n");
    } else {
        for (idx, turn) in req.history.iter().enumerate() {
            let user_turn = if idx == 0 {
                build_edit_user_prompt(
                    &req.selected_text,
                    &turn.instruction,
                    req.context_before.as_deref(),
                    req.context_after.as_deref(),
                )
            } else {
                build_followup_user_prompt(&turn.instruction)
            };
            prompt.push_str("<|turn>user\n");
            prompt.push_str(&user_turn);
            prompt.push_str("<turn|>\n");
            prompt.push_str("<|turn>model\n");
            prompt.push_str(turn.result.trim());
            prompt.push_str("<turn|>\n");
        }
        let latest_user = build_followup_user_prompt(&req.instruction);
        prompt.push_str("<|turn>user\n");
        prompt.push_str(&latest_user);
        prompt.push_str("<turn|>\n");
    }

    if req.reasoning {
        prompt.push_str("<|turn>model\n<|channel>thought\n");
    } else {
        prompt.push_str("<|turn>model\n");
    }
    prompt
}

pub fn run_metal_edit(
    eng: &mut Gemma4Engine,
    req: &EditRequest,
    on_delta: &TokenCallback,
) -> Result<String> {
    let prompt = format_gemma4_chat_prompt(req);
    let tokens = eng.tokenizer.encode(&prompt, true, true);
    ensure!(!tokens.is_empty(), "Failed to tokenize prompt");
    ensure!(
        tokens.len() < MAX_CTX - 16,
        "Prompt too long ({} tokens, max {})",
        tokens.len(),
        MAX_CTX - 16
    );

    let greedy = req.temperature <= 0.01;
    let mut rng_state: u64 = 42 ^ (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

    // Prefill prompt with automatic KV prefix reuse & 43% top-layer skip!
    let first_argmax = eng.prefill_tokens(&tokens, true, !greedy, &req.cancel)?;
    if req.cancel.load(Ordering::Acquire) {
        return Ok(String::new());
    }

    let mut next_token = if greedy {
        first_argmax.context("Missing first greedy token after prefill")?
    } else {
        eng.sample_from_logits(req.temperature, &mut rng_state)
    };

    // Tokenize `<selected_text>` for lossless Prompt Lookup speculative decoding (greedy mode).
    let lookup_source: Vec<u32> = if greedy && !req.selected_text.is_empty() {
        eng.tokenizer.encode(&req.selected_text, false, false)
    } else {
        Vec::new()
    };

    let max_gen = (if req.reasoning { 4096 } else { 2048 }).min(MAX_CTX - tokens.len() - 1);
    let mut utf8_dec = Utf8StreamDecoder::new();
    let mut piece_bytes = Vec::with_capacity(64);
    let mut full_text = if req.reasoning {
        String::from("<|channel>thought\n")
    } else {
        String::new()
    };
    let mut filter = if req.reasoning {
        ThoughtStreamFilter::new_inside_thought("<channel|>")
    } else {
        ThoughtStreamFilter::new()
    };
    let mut generated_ids: Vec<u32> = Vec::with_capacity(256);
    let mut thought_tokens: u32 = 0;
    let mut forced_thought_close = false;
    let mut orphan_close_resets: u32 = 0;
    const BUDGET_SOFT_LANDING_TOKENS: u32 = 32;

    let emit_token = |tok: u32,
                          tokenizer: &Gemma4Tokenizer,
                          utf8_dec: &mut Utf8StreamDecoder,
                          piece_bytes: &mut Vec<u8>,
                          full_text: &mut String,
                          filter: &mut ThoughtStreamFilter,
                          orphan_close_resets: &mut u32|
     -> (bool, String) {
        if tokenizer.is_eog(tok) {
            return (true, String::new());
        }
        piece_bytes.clear();
        tokenizer.decode_token_into(tok, true, piece_bytes);
        let piece = utf8_dec.push_bytes(piece_bytes);
        if piece == "<turn|>" || piece == "<eos>" || piece == "<end_of_turn>" {
            return (true, String::new());
        }
        if !piece.is_empty() {
            full_text.push_str(&piece);
            let out = filter.push(&piece);
            if out.reset {
                *orphan_close_resets += 1;
                on_delta(StreamEvent::Reset);
            }
            if let Some(clean_chunk) = out.text {
                if !clean_chunk.is_empty() {
                    on_delta(StreamEvent::Delta(&clean_chunk));
                }
            }
        }
        (false, piece)
    };

    let mut n_gen = 0usize;
    while n_gen < max_gen {
        if req.cancel.load(Ordering::Acquire) {
            break;
        }

        // Emit `next_token` immediately!
        let (is_stop, last_piece) = emit_token(
            next_token,
            &eng.tokenizer,
            &mut utf8_dec,
            &mut piece_bytes,
            &mut full_text,
            &mut filter,
            &mut orphan_close_resets,
        );
        if is_stop {
            break;
        }
        generated_ids.push(next_token);
        n_gen += 1;
        if n_gen >= max_gen || eng.cached_tokens.len() + 1 >= MAX_CTX {
            break;
        }

        // Check reasoning budget closing (when inside thought block)
        if let Some(end_tag) = filter.active_end_tag() {
            thought_tokens += 1;
            if req.reasoning_budget_tokens > 0
                && thought_tokens >= req.reasoning_budget_tokens
                && !forced_thought_close
            {
                let at_sentence_break = last_piece.ends_with('\n')
                    || last_piece.ends_with('.')
                    || last_piece.ends_with('。')
                    || last_piece.ends_with('!')
                    || last_piece.ends_with('?')
                    || last_piece.ends_with('！')
                    || last_piece.ends_with('？');
                let hard_cap = req
                    .reasoning_budget_tokens
                    .saturating_add(BUDGET_SOFT_LANDING_TOKENS);
                if at_sentence_break || thought_tokens >= hard_cap {
                    forced_thought_close = true;
                    // Commit `next_token` first, then append closing sequence
                    let _ = eng.step_one(next_token, false)?;
                    let close_str = format!("\nDone.\n{end_tag}");
                    let close_tokens = eng.tokenizer.encode(&close_str, false, true);
                    if !close_tokens.is_empty()
                        && eng.cached_tokens.len() + close_tokens.len() < MAX_CTX
                    {
                        let mut full_seq = eng.cached_tokens.clone();
                        full_seq.extend_from_slice(&close_tokens);
                        let pred = eng.prefill_tokens(&full_seq, true, !greedy, &req.cancel)?;
                        full_text.push_str(&close_str);
                        let out = filter.push(&close_str);
                        if out.reset {
                            orphan_close_resets += 1;
                            on_delta(StreamEvent::Reset);
                        }
                        if let Some(clean_chunk) = out.text {
                            if !clean_chunk.is_empty() {
                                on_delta(StreamEvent::Delta(&clean_chunk));
                            }
                        }
                        next_token = if greedy {
                            pred.unwrap_or(eng.tokenizer.eos_id)
                        } else {
                            eng.sample_from_logits(req.temperature, &mut rng_state)
                        };
                        info!(
                            thought_tokens,
                            budget = req.reasoning_budget_tokens,
                            "Reasoning token budget reached; closing thought channel"
                        );
                        continue;
                    }
                }
            }
        }

        // Lossless Prompt Lookup Speculative Decoding (active when greedy & outside thought block!)
        let can_speculate = greedy
            && filter.active_end_tag().is_none()
            && !lookup_source.is_empty()
            && eng.cached_tokens.len() + MAX_VERIF_M <= MAX_CTX;

        if can_speculate {
            let max_draft = (MAX_VERIF_M - 1).min(max_gen - n_gen);
            let drafts = lookup_prompt_draft(&lookup_source, &generated_ids, max_draft);
            if !drafts.is_empty() {
                let base_kv_len = eng.cached_tokens.len();
                let mut batch = Vec::with_capacity(1 + drafts.len());
                batch.push(next_token);
                batch.extend_from_slice(&drafts);

                // Verify `[next_token, d0, d1, ..., d_{k-1}]` in ONE batched Metal 4 pass!
                let preds = eng.verify_batch(&batch)?;
                // `preds[0]` predicts the token after `next_token` (should match `d0`),
                // `preds[i]` predicts the token after `d_{i-1}` (should match `d_i`),
                // `preds[k]` is the free bonus token if all `k` drafts matched!
                let mut accepted = 0usize;
                let mut stop_hit = false;
                let mut final_next = preds[0];

                for (i, &draft_tok) in drafts.iter().enumerate() {
                    if preds[i] == draft_tok {
                        let (is_eog, _) = emit_token(
                            draft_tok,
                            &eng.tokenizer,
                            &mut utf8_dec,
                            &mut piece_bytes,
                            &mut full_text,
                            &mut filter,
                            &mut orphan_close_resets,
                        );
                        accepted += 1;
                        if is_eog {
                            stop_hit = true;
                            break;
                        }
                        generated_ids.push(draft_tok);
                        n_gen += 1;
                        final_next = preds[i + 1];
                        if n_gen >= max_gen {
                            stop_hit = true;
                            break;
                        }
                    } else {
                        final_next = preds[i];
                        break;
                    }
                }

                // Keep KV cache entries for `next_token` + the `accepted` verified draft tokens!
                // Note `final_next` itself has NOT been fed into KV cache yet — it becomes `next_token`
                // on the very next iteration!
                eng.cached_tokens.truncate(base_kv_len + 1 + accepted);

                if stop_hit {
                    break;
                }
                next_token = final_next;
                continue;
            }
        }

        // Standard single-token decode step
        let argmax = eng.step_one(next_token, !greedy)?;
        next_token = if greedy {
            argmax
        } else {
            eng.sample_from_logits(req.temperature, &mut rng_state)
        };
    }

    let utf8_tail = utf8_dec.flush();
    if !utf8_tail.is_empty() {
        full_text.push_str(&utf8_tail);
        let out = filter.push(&utf8_tail);
        if out.reset {
            on_delta(StreamEvent::Reset);
        }
        if let Some(c) = out.text {
            if !c.is_empty() {
                on_delta(StreamEvent::Delta(&c));
            }
        }
    }
    if let Some(tail) = filter.finish() {
        if !tail.is_empty() {
            on_delta(StreamEvent::Delta(&tail));
        }
    }

    if req.reasoning {
        info!(
            thought_tokens,
            forced_close = forced_thought_close,
            orphan_close_resets,
            budget = req.reasoning_budget_tokens,
            "Gemma 4 Metal 4 reasoning edit finished"
        );
    }

    Ok(full_text)
}

const THOUGHT_TAG_PAIRS: [(&str, &str); 3] = [
    ("<|channel>", "<channel|>"),
    ("<|thought>", "<thought|>"),
    ("<think>", "</think>"),
];

struct ThoughtStreamFilter {
    buf: String,
    active_end_tag: Option<&'static str>,
    emitted_any: bool,
}

struct FilterOutput {
    reset: bool,
    text: Option<String>,
}

impl ThoughtStreamFilter {
    fn new() -> Self {
        Self {
            buf: String::new(),
            active_end_tag: None,
            emitted_any: false,
        }
    }

    fn new_inside_thought(end_tag: &'static str) -> Self {
        Self {
            buf: String::new(),
            active_end_tag: Some(end_tag),
            emitted_any: false,
        }
    }

    fn active_end_tag(&self) -> Option<&'static str> {
        self.active_end_tag
    }

    fn push(&mut self, piece: &str) -> FilterOutput {
        self.buf.push_str(piece);
        let mut out = String::new();
        let mut reset = false;

        loop {
            if let Some(end_tag) = self.active_end_tag {
                if let Some(end_idx) = self.buf.find(end_tag) {
                    self.buf.drain(..end_idx + end_tag.len());
                    self.active_end_tag = None;
                    if !self.emitted_any {
                        let trimmed_len =
                            self.buf.len() - self.buf.trim_start_matches(['\n', '\r']).len();
                        if trimmed_len > 0 {
                            self.buf.drain(..trimmed_len);
                        }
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
                    let trimmed_len =
                        self.buf.len() - self.buf.trim_start_matches(['\n', '\r']).len();
                    if trimmed_len > 0 {
                        self.buf.drain(..trimmed_len);
                    }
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
                let result = trimmed.to_string();
                self.emitted_any = true;
                Some(result)
            }
        } else if out.is_empty() {
            None
        } else {
            Some(out)
        };

        FilterOutput { reset, text }
    }

    fn finish(&mut self) -> Option<String> {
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

    #[test]
    fn prompt_lookup_finds_longest_suffix_continuation() {
        let src = vec![10, 20, 30, 40, 50, 60, 70];
        assert_eq!(lookup_prompt_draft(&src, &[20, 30], 3), vec![40, 50, 60]);
        assert_eq!(lookup_prompt_draft(&src, &[40, 50], 4), vec![60, 70]);
        assert_eq!(lookup_prompt_draft(&src, &[70], 4), Vec::<u32>::new());
    }

    #[test]
    fn strips_gemma4_thought_block() {
        let s1 = "<|channel>thought\nThinking Process:\n1. Rewrite politely.\n<channel|>\nこんにちは、よろしくお願いいたします。";
        assert_eq!(
            strip_thought_blocks(s1),
            "こんにちは、よろしくお願いいたします。"
        );

        let mut filter = ThoughtStreamFilter::new();
        let mut streamed = String::new();
        for chunk in [
            "<|chan",
            "nel>thought\nLet me think...",
            "<chan",
            "nel|>\n",
            "丁寧な",
            "表現です。",
        ] {
            let res = filter.push(chunk);
            if res.reset {
                streamed.clear();
            }
            if let Some(c) = res.text {
                streamed.push_str(&c);
            }
        }
        if let Some(tail) = filter.finish() {
            streamed.push_str(&tail);
        }
        assert_eq!(streamed, "丁寧な表現です。");
    }

    #[test]
    #[ignore]
    fn bench_and_verify_metal_gemma4() {
        let cfg = LlmConfig::default();
        let path = llm_model_path(&cfg);
        if !path.exists() {
            println!("Skipping: GGUF missing at {}", path.display());
            return;
        }

        let t_load = Instant::now();
        let mut eng = Gemma4Engine::load(&path).expect("Gemma4Engine::load");
        println!(
            "[METAL 4 GEMMA4] load: {:.1} ms",
            t_load.elapsed().as_secs_f64() * 1000.0
        );

        let polish_req = EditRequest {
            selected_text: "こんにちは今日はとても良い天気ですね音声認識のパフォーマンスをテストしていますアップルシリコンのメタル4を使って非常に高速で軽量なローカル音声入力アプリを開発しています".to_string(),
            instruction: "元の入力内容や語順・話し言葉の雰囲気をそのまま維持しつつ、明らかな音声認識ミス・誤変換の修正と、意味を変えない自然な句読点・記号の調整だけを行ってください。".to_string(),
            system_prompt: cfg.polish_system_prompt.clone(),
            temperature: 0.0,
            reasoning: false,
            reasoning_budget_tokens: 0,
            context_before: Some("前の段落ではローカル音声認識の最適化について説明しました。".to_string()),
            context_after: None,
            history: Vec::new(),
            instruction_first: false,
            cancel: Arc::new(AtomicBool::new(false)),
        };

        let edit_req = EditRequest {
            selected_text: "明日の会議は14時からですが、資料の準備がまだ終わってないので少し遅れるかもしれません。".to_string(),
            instruction: "丁寧なビジネスメール調に書き直して".to_string(),
            system_prompt: cfg.edit_system_prompt.clone(),
            temperature: 0.0,
            reasoning: false,
            reasoning_budget_tokens: 0,
            context_before: Some("お世話になっております。田中です。".to_string()),
            context_after: Some("よろしくお願いいたします。".to_string()),
            history: Vec::new(),
            instruction_first: false,
            cancel: Arc::new(AtomicBool::new(false)),
        };

        let run_case = |eng: &mut Gemma4Engine, label: &str, req: &EditRequest| -> String {
            let prompt = format_gemma4_chat_prompt(req);
            let p_toks = eng.tokenizer.encode(&prompt, true, true).len();
            let t0 = Instant::now();
            let first_tok_ms = Arc::new(Mutex::new(None::<f64>));
            let ft = Arc::clone(&first_tok_ms);
            let cb: TokenCallback = Arc::new(move |ev| {
                if let StreamEvent::Delta(s) = ev {
                    if !s.is_empty() {
                        let mut g = ft.lock().unwrap();
                        if g.is_none() {
                            *g = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                    }
                }
            });
            let out = run_metal_edit(eng, req, &cb).expect("run_metal_edit");
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ttft = first_tok_ms.lock().unwrap().unwrap_or(total_ms);
            let n_out = eng.tokenizer.encode(&out, false, true).len();
            let gen_ms = (total_ms - ttft).max(1.0);
            let tps = (n_out.saturating_sub(1) as f64) / (gen_ms / 1000.0);
            println!(
                "[METAL 4 {label}] prompt_tok={p_toks} out_tok={n_out} TTFT={ttft:.1}ms total={total_ms:.1}ms eff_decode={tps:.1} tok/s\n  => {out}"
            );
            out
        };

        // Warmup once, then profile warm GPU latency of M=1, M=6 Verify, M=64 Prefill!
        {
            eng.clear_kv_cache();
            let _ = eng.forward_batch(&[2], 0, ForwardMode::LastTokenLogits { full_logits: false }).unwrap();
            let dummy: Vec<u32> = vec![2; 64];
            let t0 = Instant::now();
            let _ = eng.forward_batch(&dummy, 0, ForwardMode::KvOnly).unwrap();
            println!("[PROFILE] M=64 KvOnly (24 layers GEMM):    {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            let _ = eng.forward_batch(&[2], 64, ForwardMode::KvOnly).unwrap();
            println!("[PROFILE] M=1  KvOnly (24 layers GEMV):    {:.2} ms", t1.elapsed().as_secs_f64() * 1000.0);

            let t2 = Instant::now();
            let _ = eng.forward_batch(&[2], 64, ForwardMode::LastTokenLogits { full_logits: false }).unwrap();
            println!("[PROFILE] M=1  Full   (42 layers + LM):    {:.2} ms", t2.elapsed().as_secs_f64() * 1000.0);

            let t3a = Instant::now();
            let _ = eng.forward_batch(&[2; 3], 64, ForwardMode::KvOnly).unwrap();
            println!("[PROFILE] M=3  KvOnly (24 layers GEMVm):   {:.2} ms", t3a.elapsed().as_secs_f64() * 1000.0);

            let t3b = Instant::now();
            let _ = eng.forward_batch(&[2; 3], 64, ForwardMode::AllTokensArgmax).unwrap();
            println!("[PROFILE] M=3  Verify (42 layers + LM3):   {:.2} ms", t3b.elapsed().as_secs_f64() * 1000.0);

            let t4a = Instant::now();
            let _ = eng.forward_batch(&[2; 6], 64, ForwardMode::KvOnly).unwrap();
            println!("[PROFILE] M=6  KvOnly (24 layers GEMVm):   {:.2} ms", t4a.elapsed().as_secs_f64() * 1000.0);

            let t4b = Instant::now();
            let _ = eng.forward_batch(&[2; 6], 64, ForwardMode::AllTokensArgmax).unwrap();
            println!("[PROFILE] M=6  Verify (42 layers + 3KB LM):{:.2} ms", t4b.elapsed().as_secs_f64() * 1000.0);
        }

        // 1. Cold runs (empty KV cache)
        eng.clear_kv_cache();
        let polish_cold = run_case(&mut eng, "polish_ja COLD", &polish_req);
        eng.clear_kv_cache();
        let edit_cold = run_case(&mut eng, "edit_ja COLD", &edit_req);

        // 2. System-prompt pre-warmed (steady state!)
        let no_cancel = AtomicBool::new(false);
        eng.clear_kv_cache();
        let sys_p = format_gemma4_system_prefix(&cfg.polish_system_prompt, false);
        let sys_toks = eng.tokenizer.encode(&sys_p, true, true);
        eng.prefill_tokens(&sys_toks, false, false, &no_cancel).unwrap();
        let _ = run_case(&mut eng, "polish_ja SYS_CACHED", &polish_req);

        // 3. Background speculative prefill while user is speaking (Edit mode: selected_text already known!)
        eng.clear_kv_cache();
        let spec_edit = format_gemma4_edit_speculative_prefix(
            &cfg.edit_system_prompt,
            false,
            edit_req.context_before.as_deref(),
            edit_req.context_after.as_deref(),
            &edit_req.selected_text,
            &[],
            None,
        );
        let spec_toks = eng.tokenizer.encode(&spec_edit, true, true);
        eng.prefill_tokens(&spec_toks, false, false, &no_cancel).unwrap();
        let edit_spec = run_case(&mut eng, "edit_ja SPEC_PREFILLED", &edit_req);

        // 4. Background speculative prefill for Polish mode (`instruction_first = true` + committed speech!)
        let mut polish_if = polish_req.clone();
        polish_if.instruction_first = true;
        eng.clear_kv_cache();
        // Simulate streaming ASR having committed everything except the final 10 chars!
        let committed_part = "こんにちは今日はとても良い天気ですね音声認識のパフォーマンスをテストしていますアップルシリコンのメタル4を使って非常に高速で軽量なローカル音声入力アプリを";
        let spec_polish = format_gemma4_polish_speculative_prefix(
            &cfg.polish_system_prompt,
            false,
            polish_if.context_before.as_deref(),
            polish_if.context_after.as_deref(),
            &polish_if.instruction,
            Some(committed_part),
        );
        let spec_ptoks = eng.tokenizer.encode(&spec_polish, true, true);
        eng.prefill_tokens(&spec_ptoks, false, false, &no_cancel).unwrap();
        let polish_spec_if = run_case(&mut eng, "polish_ja INST_FIRST+SPEC", &polish_if);

        // 5. Multi-turn follow-up Edit (KV cache prefix reuse from turn 1!)
        let followup_req = EditRequest {
            history: vec![EditTurn {
                instruction: edit_req.instruction.clone(),
                result: edit_spec.clone(),
            }],
            instruction: "もう少し簡潔に一文でまとめて".to_string(),
            ..edit_req.clone()
        };
        let spec_fu = format_gemma4_edit_speculative_prefix(
            &cfg.edit_system_prompt,
            false,
            followup_req.context_before.as_deref(),
            followup_req.context_after.as_deref(),
            &followup_req.selected_text,
            &followup_req.history,
            None,
        );
        let spec_fu_toks = eng.tokenizer.encode(&spec_fu, true, true);
        eng.prefill_tokens(&spec_fu_toks, false, false, &no_cancel).unwrap();
        let fu_out = run_case(&mut eng, "edit_ja FOLLOWUP_TURN2", &followup_req);
        assert!(!fu_out.trim().is_empty(), "Follow-up edit produced empty output");

        // 6. Reasoning mode with budget + Sampling mode (temp = 0.2)
        let mut reasoning_req = edit_req.clone();
        reasoning_req.reasoning = true;
        reasoning_req.reasoning_budget_tokens = 40;
        reasoning_req.temperature = 0.2;
        let reasoning_raw = run_case(&mut eng, "edit_ja REASONING+TEMP0.2", &reasoning_req);
        let reasoning_clean = strip_thought_blocks(&reasoning_raw);
        println!("  [REASONING CLEAN] => {reasoning_clean}");
        assert!(!reasoning_clean.is_empty(), "Reasoning edit produced empty clean output");

        assert_eq!(edit_cold, edit_spec, "Edit speculative prefill diverged from cold!");
        assert!(!polish_spec_if.trim().is_empty(), "Instruction-first polish produced empty output");
        assert_eq!(
            polish_cold,
            "こんにちは。今日はとても良い天気ですね。音声認識のパフォーマンスをテストしています。AppleシリコンのM4を使って、非常に高速で軽量なローカル音声入力アプリを開発しています。",
            "Polish cold output diverged from llama.cpp baseline!"
        );
        assert_eq!(
            edit_cold,
            "明日の会議は14時より開始予定ですが、資料の準備が未了のため、少々遅れてしまう可能性がございます。",
            "Edit cold output diverged from llama.cpp baseline!"
        );
    }
}
