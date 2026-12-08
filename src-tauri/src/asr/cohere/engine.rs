//! Loaded Metal 4.0 Cohere Transcribe 2 engine state, pipeline compilation,
//! buffer allocation, and top-level chunk inference orchestration.

use super::alignment::{build_prompt_ids, extract_token_timings};
use super::decode::{encode_verify_single_block, read_generated_tokens, run_autoregressive_loop};
use super::encode::{encode_encoder_pass, encode_gemm_i8};
use super::weight_pack::{CohereV2Config, PackedWeights, load_or_build_packed_weights};
use crate::asr::{TokenTiming, TranscribeOptions};
use crate::metal::{MetalBuffer, MetalCommandBuffer, MetalContext, MetalPipeline};
use anyhow::{Context, Result, bail};
use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;
use tracing::info;

pub(crate) const KERNEL_SOURCE: &str = include_str!("kernels.metal");

pub(crate) const HOP_SIZE: usize = 160;
pub(crate) const PREEMPHASIS: f32 = 0.97;
pub(crate) const LOG_EPS: f32 = 1.0 / 16_777_216.0; // 2^-24
pub(crate) const NORM_EPS: f32 = 1e-5;
const MAX_CLIP_SECONDS: usize = 35;
const MAX_AUDIO_SAMPLES: usize = (MAX_CLIP_SECONDS + 1) * 16_000;
pub(crate) const MAX_DECODE_STEPS: usize = 512;
const VERIFY_BLOCK: usize = 16;
const PREFIX_FP_SAMPLES: usize = 64;

pub(crate) const EPI_STORE: i32 = 0;
pub(crate) const EPI_SWIGLU: i32 = 1;
pub(crate) const EPI_GLU: i32 = 2;
pub(crate) const EPI_SILU: i32 = 3;
pub(crate) const EPI_RESIDUAL: i32 = 4;
pub(crate) const EPI_FLOAT: i32 = 5;

pub(crate) const HEAD_GV_ROWS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MelParams {
    pub n_samples: i32,
    pub n_frames: i32,
    pub preemphasis: f32,
    pub log_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormParams {
    pub d: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmParams {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub res_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct QkNormRopeParams {
    pub row_stride: i32,
    pub q_heads: i32,
    pub k_heads: i32,
    pub q_off: i32,
    pub k_off: i32,
    pub pos0: i32,
    pub apply_rope: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemvParams {
    pub n: i32,
    pub k: i32,
    pub m: i32,
    pub res_scale: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DecState {
    pub pos: i32,
    pub done: i32,
    pub prompt_len: i32,
    pub max_len: i32,
    pub eos: i32,
    pub pad: [i32; 3],
}

#[derive(Clone, Copy)]
pub(crate) struct Int8MatOffsets {
    pub q: usize,
    pub s: usize,
    pub b: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Q4MatOffsets {
    pub q: usize,
    pub sm: usize,
}

pub(crate) struct EncLayerRefs {
    pub norm_ff1: usize,
    pub ff1_gu: Int8MatOffsets,
    pub ff1_down: Int8MatOffsets,
    pub norm_attn: usize,
    pub attn_qkv: Int8MatOffsets,
    pub attn_qn: usize,
    pub attn_kn: usize,
    pub attn_o: Int8MatOffsets,
    pub norm_conv: usize,
    pub conv_pw1: Int8MatOffsets,
    pub conv_dw_w: usize,
    pub conv_dw_b: usize,
    pub conv_pw2: Int8MatOffsets,
    pub norm_ff2: usize,
    pub ff2_gu: Int8MatOffsets,
    pub ff2_down: Int8MatOffsets,
}

pub(crate) struct DecLayerRefs {
    pub self_norm: usize,
    pub self_qkv: Q4MatOffsets,
    pub self_qn: usize,
    pub self_kn: usize,
    pub self_o: Q4MatOffsets,
    pub cross_norm: usize,
    pub cross_q: Q4MatOffsets,
    pub cross_qn: usize,
    pub cross_kn: usize,
    pub cross_kv: Int8MatOffsets,
    pub cross_o: Q4MatOffsets,
    pub ffn_norm: usize,
    pub ffn_gu: Q4MatOffsets,
    pub ffn_down: Q4MatOffsets,
    pub cache_byte_off: usize,
    pub cross_kv_byte_off: usize,
}

pub(crate) struct ModelOffsets {
    pub mel_window: usize,
    pub mel_fb: usize,
    pub mel_span: usize,
    pub sub_conv0_w: usize,
    pub sub_conv0_b: usize,
    pub sub_dw1_w: usize,
    pub sub_dw1_b: usize,
    pub sub_pw1: Int8MatOffsets,
    pub sub_dw2_w: usize,
    pub sub_dw2_b: usize,
    pub sub_pw2: Int8MatOffsets,
    pub sub_out: Int8MatOffsets,
    pub enc_layers: Vec<EncLayerRefs>,
    pub enc_final_norm: usize,
    pub dec_layers: Vec<DecLayerRefs>,
    pub dec_embed_f16: usize,
    pub dec_head: Q4MatOffsets,
    pub dec_final_norm: usize,
}

pub(crate) struct GemmTileSet {
    t16x32_2: MetalPipeline,
    t16x64_4: MetalPipeline,
    t32x32_2: MetalPipeline,
    t32x128_4: MetalPipeline,
}

impl GemmTileSet {
    fn compile(ctx: &mut MetalContext, epi: i32, has_bias: bool) -> Result<Self> {
        Ok(Self {
            t16x32_2: ctx.pipeline("gemm_i8_16x32_2", &[(0, epi)], &[(1, has_bias)])?,
            t16x64_4: ctx.pipeline("gemm_i8_16x64_4", &[(0, epi)], &[(1, has_bias)])?,
            t32x32_2: ctx.pipeline("gemm_i8_32x32_2", &[(0, epi)], &[(1, has_bias)])?,
            t32x128_4: ctx.pipeline("gemm_i8_32x128_4", &[(0, epi)], &[(1, has_bias)])?,
        })
    }

    #[inline]
    pub(crate) fn select(
        &self,
        m: usize,
        n: usize,
        paired: bool,
    ) -> (&MetalPipeline, usize, usize, usize) {
        if paired {
            if n <= 1280 || m <= 48 || (n >= 3840 && m > 160) {
                (&self.t16x32_2, 16, 32, 2)
            } else {
                (&self.t16x64_4, 16, 64, 4)
            }
        } else if m <= 24 {
            (&self.t16x32_2, 16, 32, 2)
        } else if n >= 3840 && m > 112 {
            (&self.t32x128_4, 32, 128, 4)
        } else if n >= 768 {
            (&self.t16x64_4, 16, 64, 4)
        } else {
            (&self.t32x32_2, 32, 32, 2)
        }
    }
}

pub(crate) struct Pipelines {
    pub fft_mel: MetalPipeline,
    pub mel_stats: MetalPipeline,
    pub sub_conv0: MetalPipeline,
    pub sub_dw: MetalPipeline,
    pub rmsnorm_vec4: MetalPipeline,
    pub qk_norm_rope_enc: MetalPipeline,
    pub qk_norm_rope_128: MetalPipeline,
    pub flash_attn_enc: MetalPipeline,
    pub dwconv_silu: MetalPipeline,
    pub gemm_silu: GemmTileSet,
    pub gemm_float: GemmTileSet,
    pub gemm_swiglu: GemmTileSet,
    pub gemm_glu: GemmTileSet,
    pub gemm_residual: GemmTileSet,
    pub gemm_store_nobias: GemmTileSet,
    pub dec_embed_range_norm0: MetalPipeline,
    pub dec_rmsnorm: MetalPipeline,
    pub dec_prep_range: MetalPipeline,
    pub dec_self_attn_range: MetalPipeline,
    pub dec_self_attn_one: MetalPipeline,
    pub dec_cross_attn: MetalPipeline,
    pub dec_argmax_rows: MetalPipeline,
    pub dec_next_reduced: MetalPipeline,
    pub q4_store_r1: MetalPipeline,
    pub q4_store_r2: MetalPipeline,
    pub q4_block_store: MetalPipeline,
    pub q4_res_r1: MetalPipeline,
    pub q4_res_r2: MetalPipeline,
    pub q4_block_res: MetalPipeline,
    pub q4_swiglu_r2: MetalPipeline,
    pub q4_block_swiglu: MetalPipeline,
    pub q4_head_argmax: MetalPipeline,
    pub q4_head_b16: MetalPipeline,
}

pub(crate) struct PrefixHint {
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    audio_len: usize,
    fp_stride: usize,
    fp_samples: Vec<u32>,
}

impl PrefixHint {
    pub(crate) fn from_run(prompt_ids: Vec<u32>, generated_ids: Vec<u32>, samples: &[f32]) -> Self {
        let fp_span = samples.len().min(16_000);
        let fp_stride = (fp_span / PREFIX_FP_SAMPLES).max(1);
        let fp_samples = (0..fp_span)
            .step_by(fp_stride)
            .take(PREFIX_FP_SAMPLES)
            .map(|i| samples[i].to_bits())
            .collect();
        Self {
            prompt_ids,
            generated_ids,
            audio_len: samples.len(),
            fp_stride,
            fp_samples,
        }
    }

    pub(crate) fn matches(&self, prompt_ids: &[u32], samples: &[f32]) -> bool {
        if self.generated_ids.is_empty() || self.prompt_ids != prompt_ids {
            return false;
        }
        if samples.len().saturating_mul(2) < self.audio_len {
            return false;
        }
        let fp_span = self.audio_len.min(16_000);
        if samples.len() < fp_span {
            return false;
        }
        self.fp_samples
            .iter()
            .enumerate()
            .all(|(k, &bits)| samples[k * self.fp_stride].to_bits() == bits)
    }
}

pub(crate) struct CohereEngine {
    pub ctx: MetalContext,
    pub cfg: CohereV2Config,
    pub weights: PackedWeights,
    pub offsets: ModelOffsets,
    pub pipes: Pipelines,
    pub tokenizer: Tokenizer,
    pub max_t3: usize,
    pub prefix_hint: Option<PrefixHint>,
    pub last_hint_reset_gen: u64,
    // Shared CPU/GPU I/O buffers
    pub audio_buf: MetalBuffer,
    pub tokens_buf: MetalBuffer,
    pub pred_tokens_buf: MetalBuffer,
    pub align_buf: MetalBuffer,
    pub state_buf: MetalBuffer,
    pub enc_cos: MetalBuffer,
    pub enc_sin: MetalBuffer,
    pub dec_cos: MetalBuffer,
    pub dec_sin: MetalBuffer,
    // GPU-only private scratch buffers
    pub mel_buf: MetalBuffer,
    pub mel_stats_buf: MetalBuffer,
    pub x_buf: MetalBuffer,
    pub pool_a: MetalBuffer,
    pub pool_b: MetalBuffer,
    pub pool_c: MetalBuffer,
    pub cross_kv_buf: MetalBuffer,
    pub xd_buf: MetalBuffer,
    pub xdn_buf: MetalBuffer,
    pub dqkv_buf: MetalBuffer,
    pub dah_buf: MetalBuffer,
    pub dq_buf: MetalBuffer,
    pub dh_buf: MetalBuffer,
    pub argmax_partials_buf: MetalBuffer,
    pub cache_k_buf: MetalBuffer,
    pub cache_v_buf: MetalBuffer,
}

pub(crate) fn load_cohere_metal(dir: &Path) -> Result<CohereEngine> {
    let t_total = Instant::now();
    let mut ctx = MetalContext::from_source(KERNEL_SOURCE)?;

    let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
        .context("Missing config.json in Cohere model dir")?;
    let cfg: CohereV2Config = serde_json::from_str(&cfg_raw).context("Invalid config.json")?;

    let enc_hd = cfg.encoder_config.hidden_size / cfg.encoder_config.num_attention_heads;
    if enc_hd != 96 && enc_hd != 160 {
        bail!("Unsupported Cohere encoder head_dim={enc_hd} (expected 96 for Nano or 160 for 2B)");
    }
    if cfg.decoder_config.hidden_size != 1024 || cfg.decoder_config.head_dim != 128 {
        bail!(
            "Unsupported Cohere decoder shape hidden={} head_dim={}",
            cfg.decoder_config.hidden_size,
            cfg.decoder_config.head_dim
        );
    }

    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {e}"))?;

    let weights = load_or_build_packed_weights(&mut ctx, dir, &cfg)?;

    let max_valid_frames = MAX_AUDIO_SAMPLES / HOP_SIZE;
    let max_t1 = (max_valid_frames + 2) / 2;
    let max_t2 = max_t1.div_ceil(2);
    let max_t3 = max_t2.div_ceil(2);

    let offsets = resolve_offsets(&weights, &cfg, max_t3)?;
    let pipes = precompile_pipelines(&mut ctx, &cfg)?;

    let d = cfg.encoder_config.hidden_size;
    let f = cfg.encoder_config.intermediate_size;
    let dd = cfg.decoder_config.hidden_size;
    let df = cfg.decoder_config.intermediate_size;
    let dl = cfg.decoder_config.num_hidden_layers;
    let dec_heads = cfg.decoder_config.num_attention_heads;
    let dec_kv_heads = cfg.decoder_config.num_key_value_heads;
    let dec_hd = cfg.decoder_config.head_dim;

    let audio_buf = ctx.alloc_buffer(MAX_AUDIO_SAMPLES * 4)?;
    let tokens_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * 4)?;
    let pred_tokens_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * 4)?;
    let align_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * dl * dec_heads * 8)?;
    let state_buf = ctx.alloc_buffer(std::mem::size_of::<DecState>())?;
    let (enc_cos, enc_sin) = build_rope_tables(&ctx, max_t3 + 16, enc_hd, 10000.0)?;
    let (dec_cos, dec_sin) = build_rope_tables(&ctx, MAX_DECODE_STEPS + 16, dec_hd, 10000.0)?;

    let mel_buf = ctx.alloc_private_buffer(max_valid_frames * 128 * 4)?;
    let mel_stats_buf = ctx.alloc_private_buffer(128 * 8)?;
    let x_buf = ctx.alloc_private_buffer(max_t3 * d * 4)?;

    // Pool A: sub0 | sub1p | sub2p | qkv_buf (+32 rows padding for FlashAttention block loads)
    let pool_a_bytes = (max_t1 * 64 * 256 * 2)
        .max(max_t2 * 32 * 256 * 2)
        .max(max_t3 * 16 * 256 * 2)
        .max((max_t3 + 32) * 3 * d * 2);
    // Pool B: sub1 | sub2 | h_buf | g_buf
    let pool_b_bytes = (max_t2 * 32 * 256 * 2)
        .max(max_t3 * 16 * 256 * 2)
        .max(max_t3 * f * 2)
        .max(max_t3 * d * 2);
    // Pool C: xn_buf | ah_buf | g2_buf | enc_buf
    let pool_c_bytes = max_t3 * d * 2;
    let pool_a = ctx.alloc_private_buffer(pool_a_bytes)?;
    let pool_b = ctx.alloc_private_buffer(pool_b_bytes)?;
    let pool_c = ctx.alloc_private_buffer(pool_c_bytes)?;

    let cross_kv_buf = ctx.alloc_private_buffer(dl * max_t3 * 2 * dd * 2)?;
    let xd_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * dd * 4)?;
    let xdn_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * dd * 2)?;
    let dqkv_buf =
        ctx.alloc_private_buffer(VERIFY_BLOCK * (dec_heads + 2 * dec_kv_heads) * dec_hd * 2)?;
    let dah_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * dd * 2)?;
    let dq_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * dd * 2)?;
    let dh_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * df * 2)?;
    let num_head_blocks = cfg.decoder_config.vocab_size.div_ceil(8 * HEAD_GV_ROWS);
    let argmax_partials_buf = ctx.alloc_private_buffer(VERIFY_BLOCK * num_head_blocks * 8)?;
    let cache_k_buf = ctx.alloc_private_buffer(dl * dec_kv_heads * MAX_DECODE_STEPS * dec_hd * 2)?;
    let cache_v_buf = ctx.alloc_private_buffer(dl * dec_kv_heads * MAX_DECODE_STEPS * dec_hd * 2)?;

    info!(
        device = %ctx.device_name(),
        enc_layers = cfg.encoder_config.num_hidden_layers,
        enc_hidden = d,
        dec_layers = dl,
        packed_mb = format!("{:.1}", weights.index.total_bytes as f64 / (1024.0 * 1024.0)),
        load_ms = format!("{:.1}", t_total.elapsed().as_secs_f64() * 1000.0),
        "Metal 4 Cohere Transcribe 2 engine ready"
    );

    let engine = CohereEngine {
        ctx,
        cfg,
        weights,
        offsets,
        pipes,
        tokenizer,
        max_t3,
        prefix_hint: None,
        last_hint_reset_gen: 0,
        audio_buf,
        tokens_buf,
        pred_tokens_buf,
        align_buf,
        state_buf,
        enc_cos,
        enc_sin,
        dec_cos,
        dec_sin,
        mel_buf,
        mel_stats_buf,
        x_buf,
        pool_a,
        pool_b,
        pool_c,
        cross_kv_buf,
        xd_buf,
        xdn_buf,
        dqkv_buf,
        dah_buf,
        dq_buf,
        dh_buf,
        argmax_partials_buf,
        cache_k_buf,
        cache_v_buf,
    };
    let _ = dispatch_gpu_clock_warmup(&engine);
    Ok(engine)
}

fn build_rope_tables(
    ctx: &MetalContext,
    positions: usize,
    head_dim: usize,
    theta: f64,
) -> Result<(MetalBuffer, MetalBuffer)> {
    let half = head_dim / 2;
    let mut cos_v = vec![0.0f32; positions * half];
    let mut sin_v = vec![0.0f32; positions * half];
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();
    for p in 0..positions {
        let pf = p as f64;
        for (i, &f) in inv_freq.iter().enumerate() {
            let a = pf * f;
            cos_v[p * half + i] = a.cos() as f32;
            sin_v[p * half + i] = a.sin() as f32;
        }
    }
    Ok((ctx.buffer_from_slice(&cos_v)?, ctx.buffer_from_slice(&sin_v)?))
}

fn resolve_offsets(w: &PackedWeights, cfg: &CohereV2Config, max_t3: usize) -> Result<ModelOffsets> {
    let i8_bias = |prefix: &str| -> Result<Int8MatOffsets> {
        Ok(Int8MatOffsets {
            q: w.offset(&format!("{prefix}.q"))?,
            s: w.offset(&format!("{prefix}.s"))?,
            b: w.offset(&format!("{prefix}.b"))?,
        })
    };
    let i8_nobias = |prefix: &str| -> Result<Int8MatOffsets> {
        Ok(Int8MatOffsets {
            q: w.offset(&format!("{prefix}.q"))?,
            s: w.offset(&format!("{prefix}.s"))?,
            b: 0,
        })
    };
    let q4 = |prefix: &str| -> Result<Q4MatOffsets> {
        Ok(Q4MatOffsets {
            q: w.offset(&format!("{prefix}.q"))?,
            sm: w.offset(&format!("{prefix}.sm"))?,
        })
    };

    let mut enc_layers = Vec::with_capacity(cfg.encoder_config.num_hidden_layers);
    for i in 0..cfg.encoder_config.num_hidden_layers {
        let o = format!("enc.{i}");
        enc_layers.push(EncLayerRefs {
            norm_ff1: w.offset(&format!("{o}.norm_feed_forward1"))?,
            ff1_gu: i8_bias(&format!("{o}.ff1.gu"))?,
            ff1_down: i8_bias(&format!("{o}.ff1.down"))?,
            norm_attn: w.offset(&format!("{o}.norm_self_att"))?,
            attn_qkv: i8_nobias(&format!("{o}.attn.qkv"))?,
            attn_qn: w.offset(&format!("{o}.attn.qn"))?,
            attn_kn: w.offset(&format!("{o}.attn.kn"))?,
            attn_o: i8_bias(&format!("{o}.attn.o"))?,
            norm_conv: w.offset(&format!("{o}.norm_conv"))?,
            conv_pw1: i8_bias(&format!("{o}.conv.pw1"))?,
            conv_dw_w: w.offset(&format!("{o}.conv.dw.w"))?,
            conv_dw_b: w.offset(&format!("{o}.conv.dw.b"))?,
            conv_pw2: i8_bias(&format!("{o}.conv.pw2"))?,
            norm_ff2: w.offset(&format!("{o}.norm_feed_forward2"))?,
            ff2_gu: i8_bias(&format!("{o}.ff2.gu"))?,
            ff2_down: i8_bias(&format!("{o}.ff2.down"))?,
        });
    }

    let dc = &cfg.decoder_config;
    let cache_layer_stride = dc.num_key_value_heads * MAX_DECODE_STEPS * dc.head_dim * 2;
    let cross_kv_layer_stride = max_t3 * 2 * dc.hidden_size * 2;
    let mut dec_layers = Vec::with_capacity(dc.num_hidden_layers);
    for i in 0..dc.num_hidden_layers {
        let o = format!("dec.{i}");
        dec_layers.push(DecLayerRefs {
            self_norm: w.offset(&format!("{o}.self_norm"))?,
            self_qkv: q4(&format!("{o}.self.qkv"))?,
            self_qn: w.offset(&format!("{o}.self.qn"))?,
            self_kn: w.offset(&format!("{o}.self.kn"))?,
            self_o: q4(&format!("{o}.self.o"))?,
            cross_norm: w.offset(&format!("{o}.cross_norm"))?,
            cross_q: q4(&format!("{o}.cross.q"))?,
            cross_qn: w.offset(&format!("{o}.cross.qn"))?,
            cross_kn: w.offset(&format!("{o}.cross.kn"))?,
            cross_kv: i8_nobias(&format!("{o}.cross.kv"))?,
            cross_o: q4(&format!("{o}.cross.o"))?,
            ffn_norm: w.offset(&format!("{o}.ffn_norm"))?,
            ffn_gu: q4(&format!("{o}.ffn.gu"))?,
            ffn_down: q4(&format!("{o}.ffn.down"))?,
            cache_byte_off: i * cache_layer_stride,
            cross_kv_byte_off: i * cross_kv_layer_stride,
        });
    }

    Ok(ModelOffsets {
        mel_window: w.offset("mel.window")?,
        mel_fb: w.offset("mel.fb")?,
        mel_span: w.offset("mel.span")?,
        sub_conv0_w: w.offset("sub.conv0.w")?,
        sub_conv0_b: w.offset("sub.conv0.b")?,
        sub_dw1_w: w.offset("sub.dw1.w")?,
        sub_dw1_b: w.offset("sub.dw1.b")?,
        sub_pw1: i8_bias("sub.pw1")?,
        sub_dw2_w: w.offset("sub.dw2.w")?,
        sub_dw2_b: w.offset("sub.dw2.b")?,
        sub_pw2: i8_bias("sub.pw2")?,
        sub_out: i8_bias("sub.out")?,
        enc_layers,
        enc_final_norm: w.offset("enc.final_norm")?,
        dec_layers,
        dec_embed_f16: w.offset("dec.embed_f16")?,
        dec_head: q4("dec.head")?,
        dec_final_norm: w.offset("dec.final_norm")?,
    })
}

fn precompile_pipelines(
    ctx: &mut MetalContext,
    cfg: &CohereV2Config,
) -> Result<Pipelines> {
    let enc_hd = cfg.encoder_config.hidden_size / cfg.encoder_config.num_attention_heads;
    let (qk_enc_name, attn_enc_name) = if enc_hd == 96 {
        ("qk_norm_rope_96", "flash_attn_enc_96")
    } else {
        ("qk_norm_rope_160", "flash_attn_enc_160")
    };

    Ok(Pipelines {
        fft_mel: ctx.pipeline("fft_mel_frames", &[], &[])?,
        mel_stats: ctx.pipeline("mel_norm_stats", &[], &[])?,
        sub_conv0: ctx.pipeline("sub_conv0", &[], &[])?,
        sub_dw: ctx.pipeline("sub_dw", &[], &[])?,
        rmsnorm_vec4: ctx.pipeline("rmsnorm_vec4", &[], &[])?,
        qk_norm_rope_enc: ctx.pipeline(qk_enc_name, &[], &[])?,
        qk_norm_rope_128: ctx.pipeline("qk_norm_rope_128", &[], &[])?,
        flash_attn_enc: ctx.pipeline(attn_enc_name, &[], &[])?,
        dwconv_silu: ctx.pipeline("dwconv_silu_tiled", &[], &[])?,
        gemm_silu: GemmTileSet::compile(ctx, EPI_SILU, true)?,
        gemm_float: GemmTileSet::compile(ctx, EPI_FLOAT, true)?,
        gemm_swiglu: GemmTileSet::compile(ctx, EPI_SWIGLU, true)?,
        gemm_glu: GemmTileSet::compile(ctx, EPI_GLU, true)?,
        gemm_residual: GemmTileSet::compile(ctx, EPI_RESIDUAL, true)?,
        gemm_store_nobias: GemmTileSet::compile(ctx, EPI_STORE, false)?,
        dec_embed_range_norm0: ctx.pipeline("dec_embed_range_norm0", &[], &[])?,
        dec_rmsnorm: ctx.pipeline("dec_rmsnorm", &[], &[])?,
        dec_prep_range: ctx.pipeline("dec_prep_range", &[], &[])?,
        dec_self_attn_range: ctx.pipeline("dec_self_attn_range", &[], &[])?,
        dec_self_attn_one: ctx.pipeline("dec_self_attn_one", &[], &[])?,
        dec_cross_attn: ctx.pipeline("dec_cross_attn", &[], &[])?,
        dec_argmax_rows: ctx.pipeline("dec_argmax_rows", &[], &[])?,
        dec_next_reduced: ctx.pipeline("dec_next_reduced", &[], &[])?,
        q4_store_r1: ctx.pipeline("gemv_q4_r1", &[(0, EPI_STORE)], &[(2, true)])?,
        q4_store_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_STORE)], &[(2, true)])?,
        q4_block_store: ctx.pipeline("gemv_q4_block16", &[(0, EPI_STORE)], &[(2, true)])?,
        q4_res_r1: ctx.pipeline("gemv_q4_r1", &[(0, EPI_RESIDUAL)], &[(2, true)])?,
        q4_res_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_RESIDUAL)], &[(2, true)])?,
        q4_block_res: ctx.pipeline("gemv_q4_block16", &[(0, EPI_RESIDUAL)], &[(2, true)])?,
        q4_swiglu_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_SWIGLU)], &[(2, true)])?,
        q4_block_swiglu: ctx.pipeline("gemv_q4_block16", &[(0, EPI_SWIGLU)], &[(2, true)])?,
        q4_head_argmax: ctx.pipeline("gemv_q4_head_r8", &[], &[(2, true)])?,
        q4_head_b16: ctx.pipeline("gemv_q4_head_b16", &[], &[])?,
    })
}

/// Dispatch a brief compute burst on scratch buffers to wake Apple GPU clocks from idle.
pub(crate) fn dispatch_gpu_clock_warmup(e: &CohereEngine) -> Result<()> {
    let cb = e.ctx.command_buffer()?;
    {
        let enc = cb.compute_encoder()?;
        let wb = &e.weights.buffer;
        let d = e.cfg.encoder_config.hidden_size;
        let l0 = &e.offsets.enc_layers[0];
        for _ in 0..8 {
            encode_gemm_i8(
                &e.pipes.gemm_store_nobias,
                wb,
                &enc,
                &e.audio_buf,
                0,
                l0.attn_qkv,
                &e.pool_a,
                0,
                32,
                3 * d,
                d,
                false,
                false,
                1.0,
            );
        }
        enc.end_encoding();
    }
    cb.commit();
    cb.wait_until_completed()?;
    Ok(())
}

pub(crate) fn run_inference_with_timings(
    engine: &mut CohereEngine,
    samples: &[f32],
    opts: &TranscribeOptions,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(String, Vec<TokenTiming>)> {
    if samples.len() < HOP_SIZE * 2 || is_cancelled() {
        return Ok((String::new(), Vec::new()));
    }

    let max_single = MAX_CLIP_SECONDS * 16_000;
    if samples.len() > max_single {
        engine.prefix_hint = None;
        let mut parts = Vec::new();
        let mut all_tokens = Vec::new();
        let mut pos = 0usize;
        while pos < samples.len() {
            if is_cancelled() {
                return Ok((String::new(), Vec::new()));
            }
            let end = (pos + max_single).min(samples.len());
            let offset_ms = (pos as u64 * 1000) / 16_000;
            engine.prefix_hint = None;
            let (txt, mut toks) =
                run_single_chunk(engine, &samples[pos..end], opts, is_cancelled)?;
            if !txt.is_empty() {
                parts.push(txt);
            }
            for t in &mut toks {
                t.time_ms += offset_ms;
            }
            all_tokens.extend(toks);
            pos = end;
        }
        engine.prefix_hint = None;
        return Ok((crate::asr::join_transcript_segments(&parts), all_tokens));
    }

    run_single_chunk(engine, samples, opts, is_cancelled)
}

fn run_single_chunk(
    engine: &mut CohereEngine,
    samples: &[f32],
    opts: &TranscribeOptions,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(String, Vec<TokenTiming>)> {
    let valid_frames = samples.len() / HOP_SIZE;
    if valid_frames < 2 {
        return Ok((String::new(), Vec::new()));
    }
    let t1 = (valid_frames + 2) / 2;
    let t2 = t1.div_ceil(2);
    let t3 = t2.div_ceil(2);
    if t3 == 0 || t3 > engine.max_t3 {
        bail!(
            "Audio chunk too long for Metal scratch buffers (t3={t3} > {})",
            engine.max_t3
        );
    }

    unsafe {
        engine
            .audio_buf
            .as_mut_slice::<f32>(samples.len())
            .copy_from_slice(samples);
    }

    let prompt_ids = build_prompt_ids(&engine.tokenizer, opts)?;
    let prompt_len = prompt_ids.len();
    if prompt_len > VERIFY_BLOCK {
        bail!("Prompt length {prompt_len} exceeds VERIFY_BLOCK={VERIFY_BLOCK}");
    }

    let (draft_tokens, prev_audio_len) = match engine.prefix_hint.as_ref() {
        Some(h) if h.matches(&prompt_ids, samples) => {
            let max_draft = MAX_DECODE_STEPS.saturating_sub(prompt_len + 2);
            (
                h.generated_ids
                    .iter()
                    .copied()
                    .take(max_draft)
                    .collect::<Vec<_>>(),
                h.audio_len,
            )
        }
        _ => (Vec::new(), 0),
    };
    let use_verify = !draft_tokens.is_empty();
    let total_prefill = prompt_len + draft_tokens.len();

    unsafe {
        let tok = engine.tokens_buf.as_mut_slice::<i32>(MAX_DECODE_STEPS);
        for (i, &id) in prompt_ids.iter().enumerate() {
            tok[i] = id as i32;
        }
        for (i, &id) in draft_tokens.iter().enumerate() {
            tok[prompt_len + i] = id as i32;
        }
        let st = engine.state_buf.as_mut_slice::<DecState>(1);
        st[0] = DecState {
            pos: (total_prefill - 1) as i32,
            done: 0,
            prompt_len: prompt_len as i32,
            max_len: MAX_DECODE_STEPS as i32,
            eos: engine.cfg.eos_token_id as i32,
            pad: [0; 3],
        };
    }

    let t_cpu0 = Instant::now();
    let cb_enc = engine.ctx.command_buffer()?;
    encode_encoder_pass(
        engine,
        &cb_enc,
        samples.len(),
        valid_frames,
        t1,
        t2,
        t3,
        if use_verify { None } else { Some(prompt_len) },
    )?;
    let cpu_enc_ms = t_cpu0.elapsed().as_secs_f64() * 1000.0;
    cb_enc.commit();

    let t_enc_submit = Instant::now();
    let mut enc_gpu_ms = 0.0;
    let mut dec_gpu_ms = 0.0;
    let mut cpu_dec_ms = 0.0;
    let mut encoded_steps = 0usize;
    let mut verified_matched = 0usize;
    let state_ptr = engine.state_buf.contents_ptr().cast::<DecState>();
    let mut cancelled = false;
    let mut inflight: VecDeque<(bool, MetalCommandBuffer)> = VecDeque::with_capacity(4);

    let generated: Vec<u32> = if use_verify {
        let mut matched = 0usize;
        let mut next_tok = engine.cfg.eos_token_id;
        let mut diverged = false;
        let mut pos0 = 0usize;
        let mut enc_waited = false;
        let mut cb_enc_opt = Some(cb_enc);

        while pos0 < total_prefill && !diverged {
            if is_cancelled() {
                unsafe {
                    std::ptr::write_volatile(&mut (*state_ptr).done, 1);
                }
                cancelled = true;
                break;
            }
            let rows = (total_prefill - pos0).min(VERIFY_BLOCK);
            let td0 = Instant::now();
            let cb_verify = engine.ctx.command_buffer()?;
            {
                let enc = cb_verify.compute_encoder()?;
                encode_verify_single_block(engine, &enc, t3, pos0, rows);
                enc.end_encoding();
            }
            cpu_dec_ms += td0.elapsed().as_secs_f64() * 1000.0;
            cb_verify.commit();

            if !enc_waited {
                if let Some(cb) = cb_enc_opt.take() {
                    cb.wait_until_completed()?;
                    enc_gpu_ms = cb.gpu_elapsed_ms();
                }
                enc_waited = true;
            }
            cb_verify.wait_until_completed()?;
            dec_gpu_ms += cb_verify.gpu_elapsed_ms();

            if is_cancelled() {
                cancelled = true;
                break;
            }

            let pred = unsafe { engine.pred_tokens_buf.as_slice::<i32>(pos0 + rows) };
            let check_start = pos0.max(prompt_len - 1);
            for (pos, &pred_tok) in pred
                .iter()
                .enumerate()
                .take(pos0 + rows)
                .skip(check_start)
            {
                let i = pos - (prompt_len - 1);
                let p = pred_tok as u32;
                if i < draft_tokens.len() && p == draft_tokens[i] {
                    matched += 1;
                } else {
                    next_tok = p;
                    diverged = true;
                    break;
                }
            }
            pos0 += rows;
        }
        if let Some(cb) = cb_enc_opt.take() {
            cb.wait_until_completed()?;
            enc_gpu_ms = cb.gpu_elapsed_ms();
        }
        if cancelled || is_cancelled() {
            return Ok((String::new(), Vec::new()));
        }
        verified_matched = matched;

        if next_tok == engine.cfg.eos_token_id {
            draft_tokens[..matched].to_vec()
        } else {
            let resume_pos = prompt_len + matched;
            unsafe {
                let tok = engine.tokens_buf.as_mut_slice::<i32>(MAX_DECODE_STEPS);
                tok[resume_pos] = next_tok as i32;
                let st = engine.state_buf.as_mut_slice::<DecState>(1);
                st[0].pos = resume_pos as i32;
                st[0].done = 0;
            }

            let max_steps = MAX_DECODE_STEPS.saturating_sub(resume_pos + 1);
            let delta_secs =
                ((samples.len().saturating_sub(prev_audio_len)) as f64 / 16_000.0).max(0.0);
            let tail_est = if matched == draft_tokens.len() {
                (delta_secs * 5.0) as usize + 4
            } else {
                draft_tokens.len().saturating_sub(matched) + (delta_secs * 4.5) as usize + 4
            };
            let estimate = tail_est.clamp(4, max_steps.max(1));

            run_autoregressive_loop(
                engine,
                &mut inflight,
                t3,
                max_steps,
                estimate,
                1,
                Some(resume_pos),
                is_cancelled,
                &mut encoded_steps,
                &mut enc_gpu_ms,
                &mut dec_gpu_ms,
                &mut cpu_dec_ms,
                &mut cancelled,
            )?;

            if cancelled || is_cancelled() {
                return Ok((String::new(), Vec::new()));
            }
            read_generated_tokens(engine, prompt_len)
        }
    } else {
        inflight.push_back((true, cb_enc));
        let max_steps = MAX_DECODE_STEPS.saturating_sub(prompt_len);
        let audio_secs = samples.len() as f64 / 16_000.0;
        let estimate = (1 + (audio_secs * 4.2) as usize + 3).min(max_steps);

        run_autoregressive_loop(
            engine,
            &mut inflight,
            t3,
            max_steps,
            estimate,
            prompt_len,
            None,
            is_cancelled,
            &mut encoded_steps,
            &mut enc_gpu_ms,
            &mut dec_gpu_ms,
            &mut cpu_dec_ms,
            &mut cancelled,
        )?;

        if cancelled || is_cancelled() {
            return Ok((String::new(), Vec::new()));
        }
        read_generated_tokens(engine, prompt_len)
    };

    let wall_after_enc = t_enc_submit.elapsed().as_secs_f64() * 1000.0;
    engine.prefix_hint = Some(PrefixHint::from_run(prompt_ids, generated.clone(), samples));

    tracing::debug!(
        t3,
        tokens = generated.len(),
        draft = draft_tokens.len(),
        matched = verified_matched,
        encoded_steps,
        cpu_enc_ms = format!("{cpu_enc_ms:.1}"),
        cpu_dec_ms = format!("{cpu_dec_ms:.1}"),
        enc_gpu_ms = format!("{enc_gpu_ms:.1}"),
        dec_gpu_ms = format!("{dec_gpu_ms:.1}"),
        wall_ms = format!("{wall_after_enc:.1}"),
        "Metal 4 ASR chunk profile"
    );

    let audio_ms = (samples.len() as u64 * 1000) / 16_000;
    let dl = engine.cfg.decoder_config.num_hidden_layers;
    let heads = engine.cfg.decoder_config.num_attention_heads;
    let max_pos = (prompt_len - 1 + generated.len()).min(MAX_DECODE_STEPS);
    let align_raw = unsafe { engine.align_buf.as_slice::<[f32; 2]>(max_pos * dl * heads) };
    extract_token_timings(
        &engine.tokenizer,
        align_raw,
        dl,
        heads,
        prompt_len,
        &generated,
        t3,
        audio_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hint_matches_grown_audio_and_rejects_mismatches() {
        let base_audio: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let hint = PrefixHint::from_run(vec![1, 2, 3], vec![10, 20], &base_audio);

        // Appending more audio preserves the leading fingerprint -> matches.
        let mut extended = base_audio.clone();
        extended.extend_from_slice(&vec![0.1; 8_000]);
        assert!(hint.matches(&[1, 2, 3], &extended));

        // Different prompt IDs -> does not match.
        assert!(!hint.matches(&[1, 2, 9], &extended));

        // Modified leading audio (e.g. after front trim) -> does not match.
        let mut shifted = base_audio[100..].to_vec();
        shifted.extend_from_slice(&vec![0.0; 100]);
        assert!(!hint.matches(&[1, 2, 3], &shifted));

        // Much shorter audio -> does not match.
        assert!(!hint.matches(&[1, 2, 3], &base_audio[..4_000]));

        // Empty generated IDs -> never matches.
        let empty_hint = PrefixHint::from_run(vec![1], Vec::new(), &base_audio);
        assert!(!empty_hint.matches(&[1], &base_audio));
    }

    #[test]
    #[ignore]
    fn metal4_asr_kernels_compile() {
        let mut ctx = MetalContext::from_source(KERNEL_SOURCE).expect("Metal 4 ASR shader compile");
        for name in [
            "fft_mel_frames",
            "mel_norm_stats",
            "sub_conv0",
            "sub_dw",
            "rmsnorm_vec4",
            "qk_norm_rope_96",
            "qk_norm_rope_160",
            "qk_norm_rope_128",
            "flash_attn_enc_96",
            "flash_attn_enc_160",
            "dwconv_silu_tiled",
            "dec_embed_range_norm0",
            "dec_rmsnorm",
            "dec_prep_range",
            "dec_self_attn_range",
            "dec_self_attn_one",
            "dec_cross_attn",
            "dec_argmax_rows",
            "dec_next_reduced",
            "gemv_q4_head_b16",
        ] {
            ctx.pipeline(name, &[], &[])
                .unwrap_or_else(|e| panic!("Pipeline {name} failed: {e}"));
        }
    }

    #[test]
    #[ignore]
    fn smoke_metal4_cohere_model() {
        let cfg = crate::config::AsrConfig::default();
        let dir = crate::models::asr_model_dir(&cfg);
        if !crate::models::is_asr_model_ready(&cfg) {
            println!("Skipping: Cohere model missing at {}", dir.display());
            return;
        }
        let mut eng = load_cohere_metal(&dir).expect("load_cohere_metal");
        // Synthetic 1.5s quiet audio (no external fixture dependency) + cancellation check.
        let samples = vec![0.0_f32; 24_000];
        let opts = TranscribeOptions {
            language: Some("ja".to_string()),
            output_mode: "clean".to_string(),
            is_provisional: false,
        };
        let t0 = Instant::now();
        let (text, _timings) = run_inference_with_timings(&mut eng, &samples, &opts, &|| false)
            .expect("run_inference_with_timings");
        println!(
            "[METAL 4 COHERE SMOKE] elapsed={:.1}ms text={text:?}",
            t0.elapsed().as_secs_f64() * 1000.0
        );

        let (cancelled_text, cancelled_timings) =
            run_inference_with_timings(&mut eng, &samples, &opts, &|| true)
                .expect("cancelled inference");
        assert!(cancelled_text.is_empty());
        assert!(cancelled_timings.is_empty());
    }
}
