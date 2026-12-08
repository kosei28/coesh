//! Stateful Metal 4.0 Gemma 4 E4B inference engine with zero-copy mmap weights
//! and a persistent linear FP16 KV cache.

use super::speculative::{common_prefix_len, sample_logits_slice};
use crate::llm::gguf::{Gemma4Config, Gemma4Tokenizer, GgufFile, GgmlType};
use crate::metal::{MetalBuffer, MetalComputeEncoder, MetalContext, MetalPipeline};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::info;

const KERNEL_SOURCE: &str = include_str!("kernels.metal");

pub const MAX_CTX: usize = 4096;
const MAX_PREFILL_BATCH: usize = 256;
const BG_PREFILL_CHUNK: usize = 64;
/// 1 anchor token + up to 5 draft tokens (matched to 3 KB block-tiled multi-row LM head).
pub const MAX_VERIF_M: usize = 6;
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
    /// Populate KV cache for layers `0..n_layer_kv`; skips shared-KV top layers and LM head.
    KvOnly,
    /// Compute logits for the final token in the batch (prefill end or single-token decode).
    LastTokenLogits { full_logits: bool },
    /// Speculative verification (`M = 2..=MAX_VERIF_M`): compute argmax for every row.
    AllTokensArgmax,
}

/// KV projection & K-norm offsets for layers that own KV cache entries (`l < n_layer_kv`).
#[derive(Clone, Copy)]
struct LayerKvOffsets {
    wk: usize,
    wv: usize,
    k_norm: usize,
}

/// Byte offsets into the single zero-copy GGUF `MetalBuffer`.
struct LayerOffsets {
    attn_norm: usize,
    wq: usize,
    kv: Option<LayerKvOffsets>,
    wo: usize,
    q_norm: usize,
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

struct Q4TilePipes {
    store: MetalPipeline,
    f32: MetalPipeline,
    geglu: MetalPipeline,
    ple: MetalPipeline,
}

impl Q4TilePipes {
    fn compile(ctx: &mut MetalContext, name: &str) -> Result<Self> {
        Ok(Self {
            store: ctx.pipeline(name, &[(0, EPI_STORE)], &[])?,
            f32: ctx.pipeline(name, &[(0, EPI_STORE_F32)], &[])?,
            geglu: ctx.pipeline(name, &[(0, EPI_GEGLU)], &[])?,
            ple: ctx.pipeline(name, &[(0, EPI_GELU_PLE)], &[])?,
        })
    }

    fn select(&self, epi: i32) -> &MetalPipeline {
        match epi {
            EPI_STORE_F32 => &self.f32,
            EPI_GEGLU => &self.geglu,
            EPI_GELU_PLE => &self.ple,
            _ => &self.store,
        }
    }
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
    // Indexed by `m - 2` for m in 2..=MAX_VERIF_M
    q4_gemv_m_store: [MetalPipeline; 5],
    q4_gemv_m_f32: [MetalPipeline; 5],
    q4_gemv_m_ple: [MetalPipeline; 5],
    q4_geglu_m: [MetalPipeline; 5],
    q4_gemm_16: Q4TilePipes,
    q4_gemm_32: Q4TilePipes,
    q4_gemm_64: Q4TilePipes,
    head_norm_rope: MetalPipeline,
    gqa_attn: MetalPipeline,
    gqa_attn_prefill: MetalPipeline,
    lm_head_1_argmax: MetalPipeline,
    lm_head_1_full: MetalPipeline,
    lm_head_multi: [MetalPipeline; 5],
    lm_head_reduce: MetalPipeline,
}

impl Pipelines {
    fn compile(ctx: &mut MetalContext) -> Result<Self> {
        fn compile_verif(
            ctx: &mut MetalContext,
            name: &str,
            epi: Option<i32>,
        ) -> Result<[MetalPipeline; 5]> {
            let mut out = Vec::with_capacity(5);
            for m in 2..=MAX_VERIF_M as i32 {
                let consts: Vec<(usize, i32)> = match epi {
                    Some(e) => vec![(0, e), (1, m)],
                    None => vec![(1, m)],
                };
                out.push(ctx.pipeline(name, &consts, &[])?);
            }
            Ok(out.try_into().ok().unwrap())
        }

        Ok(Self {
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
            q4_gemv_m_store: compile_verif(ctx, "g4_q4_0_gemv_m", Some(EPI_STORE))?,
            q4_gemv_m_f32: compile_verif(ctx, "g4_q4_0_gemv_m", Some(EPI_STORE_F32))?,
            q4_gemv_m_ple: compile_verif(ctx, "g4_q4_0_gemv_m", Some(EPI_GELU_PLE))?,
            q4_geglu_m: compile_verif(ctx, "g4_q4_0_geglu_m", None)?,
            q4_gemm_16: Q4TilePipes::compile(ctx, "g4_q4_0_gemm_16x64")?,
            q4_gemm_32: Q4TilePipes::compile(ctx, "g4_q4_0_gemm_32x64")?,
            q4_gemm_64: Q4TilePipes::compile(ctx, "g4_q4_0_gemm_64x64")?,
            head_norm_rope: ctx.pipeline("g4_head_norm_rope_store", &[], &[])?,
            gqa_attn: ctx.pipeline("g4_gqa_attention", &[], &[])?,
            gqa_attn_prefill: ctx.pipeline("g4_gqa_attn_prefill", &[], &[])?,
            lm_head_1_argmax: ctx.pipeline("g4_lm_head_q6k_1", &[], &[(2, false)])?,
            lm_head_1_full: ctx.pipeline("g4_lm_head_q6k_1", &[], &[(2, true)])?,
            lm_head_multi: compile_verif(ctx, "g4_lm_head_q6k_multi", None)?,
            lm_head_reduce: ctx.pipeline("g4_lm_head_reduce", &[], &[])?,
        })
    }
}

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
    // Persistent linear FP16 KV cache for layers 0..n_layer_kv
    kv_k: Vec<MetalBuffer>,
    kv_v: Vec<MetalBuffer>,
    // Private activation scratch buffers sized for MAX_PREFILL_BATCH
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
    /// Exact sequence of token IDs currently populated in `kv_k`/`kv_v` at positions `0..len`.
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

        let globals = resolve_globals(&gguf)?;
        let layers = resolve_layers(&gguf, &cfg)?;
        let (inv_swa, inv_global) = build_rope_inv_freqs(&gguf, &mmap, &cfg)?;

        let mut ctx = MetalContext::from_source(KERNEL_SOURCE)?;
        let pipes = Pipelines::compile(&mut ctx)?;
        let inv_freq_swa = ctx.buffer_from_slice(&inv_swa)?;
        let inv_freq_global = ctx.buffer_from_slice(&inv_global)?;
        let gguf_buf = ctx.wrap_mmap_nocopy(mmap)?;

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

        let tokens_buf = ctx.alloc_buffer(MAX_PREFILL_BATCH * 4)?;
        let partials_buf = ctx.alloc_buffer(MAX_VERIF_M * LM_HEAD_PARTS * 8)?;
        let argmax_buf = ctx.alloc_buffer(MAX_VERIF_M * 4)?;
        let logits_buf = ctx.alloc_buffer(cfg.n_vocab * 4)?;

        info!(
            device = %ctx.device_name(),
            load_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "Gemma 4 E4B Metal 4.0 runtime ready"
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

    #[cfg(test)]
    pub fn clear_kv_cache(&mut self) {
        self.cached_tokens.clear();
    }

    /// Prefill `tokens` with automatic Longest Common Prefix KV cache reuse.
    ///
    /// When `need_last_logits == false` (background speculative prefill), executes in
    /// `BG_PREFILL_CHUNK` batches with `ForwardMode::KvOnly` (skipping shared-KV layers
    /// `n_layer_kv..n_layer` and the LM head) and commits each chunk so interrupted
    /// prefills remain reusable.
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
            lcp -= 1;
        }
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
    ///
    /// Appends all `tokens` into KV cache and returns argmax predictions for every position.
    /// Caller must truncate `self.cached_tokens` to discard rejected drafts.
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

    /// Sample a token from `logits_buf` (already softcapped on GPU).
    pub fn sample_from_logits(&self, temp: f32, rng: &mut u64) -> u32 {
        let logits = unsafe { self.logits_buf.as_slice::<f32>(self.config.n_vocab) };
        sample_logits_slice(logits, temp, rng)
    }

    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        mode: ForwardMode,
    ) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(
            (1..=MAX_PREFILL_BATCH).contains(&m),
            "Invalid batch size {m}"
        );
        if matches!(mode, ForwardMode::AllTokensArgmax) {
            ensure!(
                (2..=MAX_VERIF_M).contains(&m),
                "AllTokensArgmax expects 2..={MAX_VERIF_M} tokens, got {m}"
            );
        }

        unsafe {
            self.tokens_buf
                .as_mut_slice::<u32>(m)
                .copy_from_slice(tokens);
        }

        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_ple = cfg.n_embd_per_layer;
        let ple_total = cfg.n_layer * n_ple;

        let cmd = self.ctx.command_buffer()?;
        let enc = cmd.compute_encoder()?;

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
            ForwardMode::KvOnly => cfg.n_layer_kv,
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

            // Top shared-KV layers only contribute to the final token's logits in LastTokenLogits mode.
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
            if let Some(kv) = lw.kv {
                self.encode_q4_linear(
                    &enc,
                    cur_m,
                    kv_dim,
                    n_embd,
                    EPI_STORE,
                    &self.x_f16_buf,
                    kv.wk,
                    &self.x_f16_buf,
                    0,
                    &self.k_buf,
                );
                if kv.wv != kv.wk {
                    self.encode_q4_linear(
                        &enc,
                        cur_m,
                        kv_dim,
                        n_embd,
                        EPI_STORE,
                        &self.x_f16_buf,
                        kv.wv,
                        &self.x_f16_buf,
                        0,
                        &self.v_buf,
                    );
                }
            }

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

            if let Some(kv) = lw.kv {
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
                enc.set_buffer(&self.gguf_buf, kv.k_norm, 1);
                enc.set_buffer(inv_freq, 0, 2);
                enc.set_buffer(&self.kv_k[l], 0, 3);
                enc.set_bytes(&k_rope_p, 4);
                enc.dispatch_threadgroups((cfg.n_head_kv, cur_m, 1), (hd / 2, 1, 1));

                let v_src = if kv.wv == kv.wk {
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
                enc.set_buffer(&self.gguf_buf, lw.q_norm, 1);
                enc.set_buffer(inv_freq, 0, 2);
                enc.set_buffer(&self.kv_v[l], 0, 3);
                enc.set_bytes(&v_norm_p, 4);
                enc.dispatch_threadgroups((cfg.n_head_kv, cur_m, 1), (hd / 2, 1, 1));
            }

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
            enc.set_buffer(&self.gguf_buf, lw.post_attn_norm, 3);
            enc.set_buffer(&self.x_buf, x_off, 4);
            enc.set_bytes(&norm_p, 5);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipes.rmsnorm_f32_f16);
            enc.set_buffer(&self.x_buf, x_off, 0);
            enc.set_buffer(&self.gguf_buf, lw.ffn_norm, 1);
            enc.set_buffer(&self.x_f16_buf, 0, 2);
            enc.set_bytes(&norm_p, 3);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            if cur_m <= MAX_VERIF_M {
                let geglu_p = Q4GemmParams {
                    m: cur_m as i32,
                    n: n_ff as i32,
                    k: n_embd as i32,
                    pad: 0,
                };
                let (pipe, grid_x) = if cur_m == 1 {
                    (&self.pipes.q4_geglu_1, n_ff.div_ceil(4))
                } else {
                    (&self.pipes.q4_geglu_m[cur_m - 2], n_ff.div_ceil(2))
                };
                enc.set_pipeline(pipe);
                enc.set_buffer(&self.x_f16_buf, 0, 0);
                enc.set_buffer(&self.gguf_buf, lw.ffn_gate, 1);
                enc.set_buffer(&self.gguf_buf, lw.ffn_up, 2);
                enc.set_buffer(&self.ff_mid_buf, 0, 3);
                enc.set_bytes(&geglu_p, 4);
                enc.dispatch_threadgroups((grid_x, 1, 1), (64, 1, 1));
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
            enc.set_buffer(&self.gguf_buf, lw.post_ffw_norm, 3);
            enc.set_buffer(&self.x_buf, x_off, 4);
            enc.set_bytes(&norm_p, 5);
            enc.dispatch_threadgroups((cur_m, 1, 1), (256, 1, 1));

            self.encode_ple_block(&enc, cur_m, x_off, ple_off, lw);
        }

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
        let (pipe, grid, tg) = if m == 1 {
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemv_1_f32,
                EPI_GELU_PLE => &self.pipes.q4_gemv_1_ple,
                _ => &self.pipes.q4_gemv_1_store,
            };
            (pipe, (n.div_ceil(4), 1, 1), (64, 1, 1))
        } else if m <= MAX_VERIF_M {
            let idx = m - 2;
            let pipe = match epi {
                EPI_STORE_F32 => &self.pipes.q4_gemv_m_f32[idx],
                EPI_GELU_PLE => &self.pipes.q4_gemv_m_ple[idx],
                _ => &self.pipes.q4_gemv_m_store[idx],
            };
            (pipe, (n.div_ceil(4), 1, 1), (64, 1, 1))
        } else if m <= 24 {
            (
                self.pipes.q4_gemm_16.select(epi),
                (n.div_ceil(64), m.div_ceil(16), 1),
                (128, 1, 1),
            )
        } else if m <= 48 {
            (
                self.pipes.q4_gemm_32.select(epi),
                (n.div_ceil(64), m.div_ceil(32), 1),
                (128, 1, 1),
            )
        } else {
            (
                self.pipes.q4_gemm_64.select(epi),
                (n.div_ceil(64), m.div_ceil(64), 1),
                (256, 1, 1),
            )
        };

        enc.set_pipeline(pipe);
        enc.set_buffer(x_buf, 0, 0);
        enc.set_buffer(&self.gguf_buf, w_off, 1);
        enc.set_buffer(aux_buf, aux_off, 2);
        enc.set_buffer(out_buf, 0, 3);
        enc.set_bytes(&p, 4);
        enc.dispatch_threadgroups(grid, tg);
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

        // `inp_gate` takes unnormalized residual `x_buf`, so cast FP32 -> FP16 directly.
        let cast_n = (cur_m * n_embd) as i32;
        enc.set_pipeline(&self.pipes.cast_f32_f16);
        enc.set_buffer(&self.x_buf, x_off, 0);
        enc.set_buffer(&self.x_f16_buf, 0, 1);
        enc.set_bytes(&cast_n, 2);
        enc.dispatch_threadgroups(((cur_m * n_embd).div_ceil(256 * 4), 1, 1), (256, 1, 1));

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

fn resolve_globals(gguf: &GgufFile) -> Result<GlobalOffsets> {
    Ok(GlobalOffsets {
        tok_embd: require_tensor(gguf, "token_embd.weight", GgmlType::Q6K)?,
        ple_tok_embd: require_tensor(gguf, "per_layer_token_embd.weight", GgmlType::Q6K)?,
        ple_model_proj: require_tensor(gguf, "per_layer_model_proj.weight", GgmlType::F16)?,
        ple_proj_norm: require_tensor(gguf, "per_layer_proj_norm.weight", GgmlType::F32)?,
        output_norm: require_tensor(gguf, "output_norm.weight", GgmlType::F32)?,
    })
}

fn optional_tensor(gguf: &GgufFile, name: &str, expected: GgmlType) -> Result<Option<usize>> {
    let Some(t) = gguf.tensors.get(name) else {
        return Ok(None);
    };
    ensure!(
        t.ggml_type == expected,
        "Tensor '{name}' expected {expected:?}, got {:?}",
        t.ggml_type
    );
    Ok(Some(t.abs_offset))
}

fn resolve_layers(gguf: &GgufFile, cfg: &Gemma4Config) -> Result<Vec<LayerOffsets>> {
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for l in 0..cfg.n_layer {
        let kv = if l < cfg.n_layer_kv {
            let wk = require_tensor(gguf, &format!("blk.{l}.attn_k.weight"), GgmlType::Q4_0)?;
            let wv = optional_tensor(gguf, &format!("blk.{l}.attn_v.weight"), GgmlType::Q4_0)?
                .unwrap_or(wk);
            let k_norm =
                require_tensor(gguf, &format!("blk.{l}.attn_k_norm.weight"), GgmlType::F32)?;
            Some(LayerKvOffsets { wk, wv, k_norm })
        } else {
            None
        };
        let layer_out_scale = optional_tensor(
            gguf,
            &format!("blk.{l}.layer_output_scale.weight"),
            GgmlType::F32,
        )?;

        layers.push(LayerOffsets {
            attn_norm: require_tensor(gguf, &format!("blk.{l}.attn_norm.weight"), GgmlType::F32)?,
            wq: require_tensor(gguf, &format!("blk.{l}.attn_q.weight"), GgmlType::Q4_0)?,
            kv,
            wo: require_tensor(gguf, &format!("blk.{l}.attn_output.weight"), GgmlType::Q4_0)?,
            q_norm: require_tensor(gguf, &format!("blk.{l}.attn_q_norm.weight"), GgmlType::F32)?,
            post_attn_norm: require_tensor(
                gguf,
                &format!("blk.{l}.post_attention_norm.weight"),
                GgmlType::F32,
            )?,
            ffn_norm: require_tensor(gguf, &format!("blk.{l}.ffn_norm.weight"), GgmlType::F32)?,
            ffn_gate: require_tensor(gguf, &format!("blk.{l}.ffn_gate.weight"), GgmlType::Q4_0)?,
            ffn_up: require_tensor(gguf, &format!("blk.{l}.ffn_up.weight"), GgmlType::Q4_0)?,
            ffn_down: require_tensor(gguf, &format!("blk.{l}.ffn_down.weight"), GgmlType::Q4_0)?,
            post_ffw_norm: require_tensor(
                gguf,
                &format!("blk.{l}.post_ffw_norm.weight"),
                GgmlType::F32,
            )?,
            ple_inp_gate: require_tensor(
                gguf,
                &format!("blk.{l}.inp_gate.weight"),
                GgmlType::Q4_0,
            )?,
            ple_proj: require_tensor(gguf, &format!("blk.{l}.proj.weight"), GgmlType::Q4_0)?,
            ple_post_norm: require_tensor(
                gguf,
                &format!("blk.{l}.post_norm.weight"),
                GgmlType::F32,
            )?,
            layer_out_scale,
        });
    }
    Ok(layers)
}

fn build_rope_inv_freqs(
    gguf: &GgufFile,
    mmap: &[u8],
    cfg: &Gemma4Config,
) -> Result<(Vec<f32>, Vec<f32>)> {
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
        rope_freqs_info.ggml_type == GgmlType::F32 && rope_freqs_info.byte_len == half_global * 4,
        "Unexpected rope_freqs.weight layout"
    );
    let rf_bytes =
        &mmap[rope_freqs_info.abs_offset..rope_freqs_info.abs_offset + rope_freqs_info.byte_len];
    let inv_global: Vec<f32> = rf_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(d, &chunk)| {
            let f = f32::from_le_bytes(chunk);
            if f > 1e10 || f <= 0.0 || !f.is_finite() {
                0.0
            } else {
                ((cfg.rope_freq_base_global as f64)
                    .powf(-2.0 * (d as f64) / (cfg.head_dim_global as f64))
                    / (f as f64)) as f32
            }
        })
        .collect();

    Ok((inv_swa, inv_global))
}
