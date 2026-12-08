//! High-speed pure-Rust Apple Metal 4.0 ASR runtime for official
//! `CohereLabs/cohere-transcribe-2.0-nano` (450M) and `CohereLabs/cohere-transcribe-2.0` (2B).

use crate::asr::metal_runtime::{MetalBuffer, MetalCommandBuffer, MetalComputeEncoder, MetalContext, MetalPipeline};
use crate::asr::weight_pack::{CohereV2Config, PackedWeights, load_or_build_packed_weights};
use crate::asr::{
    AsrProvider, ProviderHealth, TokenTiming, TranscribeOptions, TranscriptionResult,
};
use crate::config::AsrConfig;
use crate::models::{asr_model_dir, asr_model_spec, is_asr_model_ready};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use tracing::info;

const HOP_SIZE: usize = 160;
const PREEMPHASIS: f32 = 0.97;
const LOG_EPS: f32 = 1.0 / 16_777_216.0; // 2^-24
const NORM_EPS: f32 = 1e-5;
const MAX_CLIP_SECONDS: usize = 35;
const MAX_AUDIO_SAMPLES: usize = (MAX_CLIP_SECONDS + 1) * 16_000;
const MAX_DECODE_STEPS: usize = 512;
const VERIFY_BLOCK: usize = 16;
const PREFIX_FP_SAMPLES: usize = 64;

const EPI_STORE: i32 = 0;
const EPI_SWIGLU: i32 = 1;
const EPI_GLU: i32 = 2;
const EPI_SILU: i32 = 3;
const EPI_RESIDUAL: i32 = 4;
const EPI_FLOAT: i32 = 5;

const HEAD_GV_ROWS: usize = 8; // 16384 / (8 * 8) = 256 partial argmax blocks (~81 GB/s on M2)

#[repr(C)]
#[derive(Clone, Copy)]
struct MelParams {
    n_samples: i32,
    n_frames: i32,
    preemphasis: f32,
    log_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    d: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: i32,
    n: i32,
    k: i32,
    res_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkNormRopeParams {
    row_stride: i32,
    q_heads: i32,
    k_heads: i32,
    q_off: i32,
    k_off: i32,
    pos0: i32,
    apply_rope: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    n: i32,
    k: i32,
    m: i32,
    res_scale: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    pad: [i32; 3],
}

#[derive(Clone, Copy)]
struct Int8MatOffsets {
    q: usize,
    s: usize,
    b: usize, // 0 when unused
}

#[derive(Clone, Copy)]
struct Q4MatOffsets {
    q: usize,
    sm: usize,
}

struct EncLayerRefs {
    norm_ff1: usize,
    ff1_gu: Int8MatOffsets,
    ff1_down: Int8MatOffsets,
    norm_attn: usize,
    attn_qkv: Int8MatOffsets,
    attn_qn: usize,
    attn_kn: usize,
    attn_o: Int8MatOffsets,
    norm_conv: usize,
    conv_pw1: Int8MatOffsets,
    conv_dw_w: usize,
    conv_dw_b: usize,
    conv_pw2: Int8MatOffsets,
    norm_ff2: usize,
    ff2_gu: Int8MatOffsets,
    ff2_down: Int8MatOffsets,
}

struct DecLayerRefs {
    self_norm: usize,
    self_qkv: Q4MatOffsets,
    self_qn: usize,
    self_kn: usize,
    self_o: Q4MatOffsets,
    cross_norm: usize,
    cross_q: Q4MatOffsets,
    cross_qn: usize,
    cross_kn: usize,
    cross_kv: Int8MatOffsets,
    cross_o: Q4MatOffsets,
    ffn_norm: usize,
    ffn_gu: Q4MatOffsets,
    ffn_down: Q4MatOffsets,
    cache_byte_off: usize,
    cross_kv_byte_off: usize,
}

struct ModelOffsets {
    mel_window: usize,
    mel_fb: usize,
    mel_span: usize,
    sub_conv0_w: usize,
    sub_conv0_b: usize,
    sub_dw1_w: usize,
    sub_dw1_b: usize,
    sub_pw1: Int8MatOffsets,
    sub_dw2_w: usize,
    sub_dw2_b: usize,
    sub_pw2: Int8MatOffsets,
    sub_out: Int8MatOffsets,
    enc_layers: Vec<EncLayerRefs>,
    enc_final_norm: usize,
    dec_layers: Vec<DecLayerRefs>,
    dec_embed_f16: usize,
    dec_head: Q4MatOffsets,
    dec_final_norm: usize,
}

struct GemmTileSet {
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
    fn select(&self, m: usize, n: usize, paired: bool) -> (&MetalPipeline, usize, usize, usize) {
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

struct PrecompiledPipelines {
    fft_mel: MetalPipeline,
    mel_stats: MetalPipeline,
    sub_conv0: MetalPipeline,
    sub_dw: MetalPipeline,
    rmsnorm_vec4: MetalPipeline,
    qk_norm_rope_enc: MetalPipeline,
    qk_norm_rope_128: MetalPipeline,
    flash_attn_enc: MetalPipeline,
    dwconv_silu: MetalPipeline,
    // Pre-resolved GEMM pipeline sets (zero HashMap / String lookups per dispatch!)
    gemm_silu: GemmTileSet,
    gemm_float: GemmTileSet,
    gemm_swiglu: GemmTileSet,
    gemm_glu: GemmTileSet,
    gemm_residual: GemmTileSet,
    gemm_store_nobias: GemmTileSet,
    // Decoder pipelines
    dec_embed_range_norm0: MetalPipeline,
    dec_rmsnorm: MetalPipeline,
    dec_prep_range: MetalPipeline,
    dec_self_attn_range: MetalPipeline,
    dec_self_attn_one: MetalPipeline,
    dec_cross_attn: MetalPipeline,
    dec_argmax_rows: MetalPipeline,
    dec_next_reduced: MetalPipeline,
    // Decoder Q4 GEMV (ALL FUSED_NORM=false reading hot L1 half[1024] from dec_rmsnorm!)
    q4_store_r1: MetalPipeline,
    q4_store_r2: MetalPipeline,
    q4_block_store: MetalPipeline,
    q4_res_r1: MetalPipeline,
    q4_res_r2: MetalPipeline,
    q4_block_res: MetalPipeline,
    q4_swiglu_r2: MetalPipeline,
    q4_block_swiglu: MetalPipeline,
    q4_head_argmax: MetalPipeline,
    q4_head_b16: MetalPipeline,
}

struct PrefixHint {
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    audio_len: usize,
    fp_stride: usize,
    fp_samples: Vec<u32>,
}

impl PrefixHint {
    fn from_run(prompt_ids: Vec<u32>, generated_ids: Vec<u32>, samples: &[f32]) -> Self {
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

    fn matches(&self, prompt_ids: &[u32], samples: &[f32]) -> bool {
        if self.generated_ids.is_empty() || self.prompt_ids != prompt_ids {
            return false;
        }
        // Allow both growing clips (live preview / soft breath) and slight valley trims (35s hard split).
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

struct LoadedCohereMetal {
    ctx: MetalContext,
    cfg: CohereV2Config,
    weights: PackedWeights,
    offsets: ModelOffsets,
    pipes: PrecompiledPipelines,
    tokenizer: Tokenizer,
    max_t3: usize,
    prefix_hint: Option<PrefixHint>,
    last_hint_reset_gen: u64,
    // Shared CPU/GPU I/O buffers
    audio_buf: MetalBuffer,
    tokens_buf: MetalBuffer,
    pred_tokens_buf: MetalBuffer,
    align_buf: MetalBuffer,
    state_buf: MetalBuffer,
    enc_cos: MetalBuffer,
    enc_sin: MetalBuffer,
    dec_cos: MetalBuffer,
    dec_sin: MetalBuffer,
    // GPU-only StorageModePrivate scratch buffers (aliased into 3 pools for encoder/subsampler)
    mel_buf: MetalBuffer,
    mel_stats_buf: MetalBuffer,
    x_buf: MetalBuffer,
    pool_a: MetalBuffer, // sub0 | sub1p | sub2p | qkv_buf
    pool_b: MetalBuffer, // sub1 | sub2 | h_buf | g_buf
    pool_c: MetalBuffer, // xn_buf | ah_buf | g2_buf | enc_buf
    cross_kv_buf: MetalBuffer,
    xd_buf: MetalBuffer,
    xdn_buf: MetalBuffer,
    dqkv_buf: MetalBuffer,
    dah_buf: MetalBuffer,
    dq_buf: MetalBuffer,
    dh_buf: MetalBuffer,
    argmax_partials_buf: MetalBuffer,
    cache_k_buf: MetalBuffer,
    cache_v_buf: MetalBuffer,
}

/// Embedded pure-Rust Metal 4.0 provider for official
/// `CohereLabs/cohere-transcribe-2.0-nano` (450M) and `CohereLabs/cohere-transcribe-2.0` (2B).
pub struct EmbeddedCohereAsrProvider {
    cfg: AsrConfig,
    model_dir: PathBuf,
    display_label: String,
    loaded: Arc<Mutex<Option<LoadedCohereMetal>>>,
    provisional_gen: Arc<AtomicU64>,
    hint_reset_gen: Arc<AtomicU64>,
}

impl EmbeddedCohereAsrProvider {
    pub fn new(cfg: &AsrConfig) -> Self {
        let spec = asr_model_spec(cfg);
        Self {
            cfg: cfg.clone(),
            model_dir: asr_model_dir(cfg),
            display_label: format!("{} (Metal 4)", spec.display_name),
            loaded: Arc::new(Mutex::new(None)),
            provisional_gen: Arc::new(AtomicU64::new(0)),
            hint_reset_gen: Arc::new(AtomicU64::new(0)),
        }
    }
}

#[async_trait]
impl AsrProvider for EmbeddedCohereAsrProvider {
    fn id(&self) -> &str {
        "embedded_cohere_nano"
    }

    fn display_name(&self) -> &str {
        &self.display_label
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    fn cancel_provisional(&self) {
        self.provisional_gen.fetch_add(1, Ordering::AcqRel);
    }

    fn reset_session_hint(&self) {
        self.hint_reset_gen.fetch_add(1, Ordering::AcqRel);
    }

    fn warmup_gpu(&self) {
        let loaded_arc = Arc::clone(&self.loaded);
        std::thread::spawn(move || {
            let Ok(guard) = loaded_arc.try_lock() else {
                return;
            };
            let Some(engine) = guard.as_ref() else {
                return;
            };
            let _ = dispatch_gpu_clock_warmup(engine);
        });
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_asr_model_ready(&self.cfg);
        let loaded = self.loaded.lock().map(|g| g.is_some()).unwrap_or(false);
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded on Apple Metal 4 GPU (INT8/Q4)".to_string()
            } else if downloaded {
                "Official model downloaded (loads on first use)".to_string()
            } else {
                "Model not downloaded yet".to_string()
            },
        }
    }

    async fn preload(&self) -> Result<()> {
        let loaded_arc = Arc::clone(&self.loaded);
        let dir = self.model_dir.clone();
        let cfg = self.cfg.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("ASR engine lock poisoned"))?;
            if guard.is_some() || !is_asr_model_ready(&cfg) {
                return Ok(());
            }
            *guard = Some(load_cohere_metal(&dir)?);
            Ok(())
        })
        .await?
    }

    async fn transcribe_samples(
        &self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<TranscriptionResult> {
        let samples_owned = samples.to_vec();
        let opts_owned = opts.clone();
        let loaded_arc = Arc::clone(&self.loaded);
        let dir = self.model_dir.clone();
        let cfg = self.cfg.clone();
        let prov_gen_arc = Arc::clone(&self.provisional_gen);
        let hint_reset_arc = Arc::clone(&self.hint_reset_gen);
        let expected_gen = if opts.is_provisional {
            Some(prov_gen_arc.load(Ordering::Acquire))
        } else {
            // Non-provisional (checkpoint or final) supersedes any in-flight preview immediately.
            prov_gen_arc.fetch_add(1, Ordering::AcqRel);
            None
        };

        tokio::task::spawn_blocking(move || {
            if let Some(g) = expected_gen {
                if prov_gen_arc.load(Ordering::Acquire) != g {
                    return Ok(TranscriptionResult {
                        text: String::new(),
                        detected_language: opts_owned.language.clone(),
                        tokens: Vec::new(),
                    });
                }
            }

            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("ASR engine lock poisoned"))?;
            if let Some(g) = expected_gen {
                if prov_gen_arc.load(Ordering::Acquire) != g {
                    return Ok(TranscriptionResult {
                        text: String::new(),
                        detected_language: opts_owned.language.clone(),
                        tokens: Vec::new(),
                    });
                }
            }
            if guard.is_none() {
                let spec = asr_model_spec(&cfg);
                anyhow::ensure!(
                    is_asr_model_ready(&cfg),
                    "{} 公式モデルが未ダウンロードです。",
                    spec.display_name
                );
                *guard = Some(load_cohere_metal(&dir)?);
            }
            let engine = guard.as_mut().unwrap();
            let cur_reset_gen = hint_reset_arc.load(Ordering::Acquire);
            if engine.last_hint_reset_gen != cur_reset_gen {
                engine.prefix_hint = None;
                engine.last_hint_reset_gen = cur_reset_gen;
            }
            let cancel_check = || -> bool {
                match expected_gen {
                    Some(g) => prov_gen_arc.load(Ordering::Acquire) != g,
                    None => false,
                }
            };
            let (text, tokens) =
                run_inference_with_timings(engine, &samples_owned, &opts_owned, &cancel_check)?;
            Ok(TranscriptionResult {
                text,
                detected_language: opts_owned.language.clone(),
                tokens,
            })
        })
        .await?
    }

    async fn transcribe(
        &self,
        wav_bytes: Vec<u8>,
        opts: &TranscribeOptions,
    ) -> Result<TranscriptionResult> {
        let samples = decode_wav_to_f32(&wav_bytes)?;
        self.transcribe_samples(&samples, opts).await
    }
}

fn load_cohere_metal(dir: &Path) -> Result<LoadedCohereMetal> {
    let t_total = Instant::now();
    let mut ctx = MetalContext::new()?;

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
    let max_t2 = (max_t1 + 1) / 2;
    let max_t3 = (max_t2 + 1) / 2;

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

    // Shared CPU/GPU I/O buffers
    let audio_buf = ctx.alloc_buffer(MAX_AUDIO_SAMPLES * 4)?;
    let tokens_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * 4)?;
    let pred_tokens_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * 4)?;
    let align_buf = ctx.alloc_buffer(MAX_DECODE_STEPS * dl * dec_heads * 8)?;
    let state_buf = ctx.alloc_buffer(std::mem::size_of::<DecState>())?;
    let (enc_cos, enc_sin) = build_rope_tables(&ctx, max_t3 + 16, enc_hd, 10000.0)?;
    let (dec_cos, dec_sin) = build_rope_tables(&ctx, MAX_DECODE_STEPS + 16, dec_hd, 10000.0)?;

    // GPU-only StorageModePrivate scratch buffers + 3 non-overlapping aliased encoder pools
    let mel_buf = ctx.alloc_private_buffer(max_valid_frames * 128 * 4)?;
    let mel_stats_buf = ctx.alloc_private_buffer(128 * 8)?;
    let x_buf = ctx.alloc_private_buffer(max_t3 * d * 4)?;

    // Pool A: sub0 | sub1p | sub2p | qkv_buf (padded +32 rows for FlashAttention block loads)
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

    let engine = LoadedCohereMetal {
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
    // Prime Metal GPU page tables & shader caches once during load/preload so the user's
    // very first push-to-talk clip has zero first-submission stall!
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

fn precompile_pipelines(ctx: &mut MetalContext, cfg: &CohereV2Config) -> Result<PrecompiledPipelines> {
    let enc_hd = cfg.encoder_config.hidden_size / cfg.encoder_config.num_attention_heads;
    let qk_enc_name = if enc_hd == 96 {
        "qk_norm_rope_96"
    } else {
        "qk_norm_rope_160"
    };
    let attn_enc_name = if enc_hd == 96 {
        "flash_attn_enc_96"
    } else {
        "flash_attn_enc_160"
    };

    Ok(PrecompiledPipelines {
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
        q4_store_r1: ctx.pipeline("gemv_q4_r1", &[(0, EPI_STORE)], &[(2, true), (3, false)])?,
        q4_store_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_STORE)], &[(2, true), (3, false)])?,
        q4_block_store: ctx.pipeline("gemv_q4_block16", &[(0, EPI_STORE)], &[(2, true)])?,
        q4_res_r1: ctx.pipeline("gemv_q4_r1", &[(0, EPI_RESIDUAL)], &[(2, true), (3, false)])?,
        q4_res_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_RESIDUAL)], &[(2, true), (3, false)])?,
        q4_block_res: ctx.pipeline("gemv_q4_block16", &[(0, EPI_RESIDUAL)], &[(2, true)])?,
        q4_swiglu_r2: ctx.pipeline("gemv_q4_r2", &[(0, EPI_SWIGLU)], &[(2, true), (3, false)])?,
        q4_block_swiglu: ctx.pipeline("gemv_q4_block16", &[(0, EPI_SWIGLU)], &[(2, true)])?,
        q4_head_argmax: ctx.pipeline("gemv_q4_head_r8", &[], &[(2, true)])?,
        q4_head_b16: ctx.pipeline("gemv_q4_head_b16", &[], &[])?,
    })
}

#[cfg(test)]
fn run_inference(
    engine: &mut LoadedCohereMetal,
    samples: &[f32],
    opts: &TranscribeOptions,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<String> {
    let (text, _) = run_inference_with_timings(engine, samples, opts, is_cancelled)?;
    Ok(text)
}

fn run_inference_with_timings(
    engine: &mut LoadedCohereMetal,
    samples: &[f32],
    opts: &TranscribeOptions,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(String, Vec<TokenTiming>)> {
    if samples.len() < HOP_SIZE * 2 || is_cancelled() {
        return Ok((String::new(), Vec::new()));
    }

    // Safety guard for clips > 35s passed directly: chunk at 35s boundaries.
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

/// Dispatch a tiny ~2 ms GPU compute burst on scratch buffers to wake Apple GPU clocks
/// from idle P-state before audio transcription starts.
fn dispatch_gpu_clock_warmup(e: &LoadedCohereMetal) -> Result<()> {
    let cb = e.ctx.command_buffer()?;
    {
        let enc = cb.compute_encoder()?;
        let wb = &e.weights.buffer;
        let d = e.cfg.encoder_config.hidden_size;
        let l0 = &e.offsets.enc_layers[0];
        // Read finite initialized bytes from `audio_buf` (2.2 MB >> 32 * d * 2) into scratch `pool_a`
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

fn run_single_chunk(
    engine: &mut LoadedCohereMetal,
    samples: &[f32],
    opts: &TranscribeOptions,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(String, Vec<TokenTiming>)> {
    let valid_frames = samples.len() / HOP_SIZE;
    if valid_frames < 2 {
        return Ok((String::new(), Vec::new()));
    }
    let t1 = (valid_frames + 2) / 2;
    let t2 = (t1 + 1) / 2;
    let t3 = (t2 + 1) / 2;
    if t3 == 0 || t3 > engine.max_t3 {
        bail!("Audio chunk too long for Metal scratch buffers (t3={t3} > {})", engine.max_t3);
    }

    // 1. Copy PCM audio into shared GPU buffer (zero allocation)
    unsafe {
        let dst = engine.audio_buf.as_mut_slice::<f32>(samples.len());
        dst.copy_from_slice(samples);
    }

    // 2. Build prompt tokens & check if a matching previous preview enables lossless prefix verification
    let prompt_ids = build_prompt_ids(&engine.tokenizer, opts)?;
    let prompt_len = prompt_ids.len();
    if prompt_len > VERIFY_BLOCK {
        bail!("Prompt length {prompt_len} exceeds VERIFY_BLOCK={VERIFY_BLOCK}");
    }

    let (draft_tokens, prev_audio_len) = match engine.prefix_hint.as_ref() {
        Some(h) if h.matches(&prompt_ids, samples) => {
            let max_draft = MAX_DECODE_STEPS.saturating_sub(prompt_len + 2);
            (
                h.generated_ids.iter().copied().take(max_draft).collect::<Vec<_>>(),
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

    // 3. Encode ENTIRE frontend + subsampler + encoder + concurrent cross-KV in ONE command buffer!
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
        // 4A. Block-by-block lossless 16-row parallel prefix verification with immediate early exit
        // on the first mismatched block (never wastes GPU work on diverged suffix blocks!).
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
            for pos in check_start..(pos0 + rows) {
                let i = pos - (prompt_len - 1);
                let p = pred[pos] as u32;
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
                // Diverged mid-prefix: estimate remaining tokens from remaining draft + new audio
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
        // 4B. Normal single-pass cold decode (prompt prefill + pipelined autoregressive loop)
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

    // Cache verified/generated tokens as lossless prefix hint for the next growing preview or commit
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
    if std::env::var_os("KOE_ASR_PROFILE").is_some() {
        eprintln!(
            "  [profile] t3={t3} tok={} draft={} match={verified_matched} steps={encoded_steps} cpu_enc={cpu_enc_ms:.1}ms cpu_dec={cpu_dec_ms:.1}ms enc_gpu={enc_gpu_ms:.1}ms dec_gpu={dec_gpu_ms:.1}ms wall={wall_after_enc:.1}ms",
            generated.len(),
            draft_tokens.len(),
        );
    }

    let audio_ms = (samples.len() as u64 * 1000) / 16_000;
    let (decoded_text, timings) =
        extract_token_timings(engine, prompt_len, &generated, t3, audio_ms)?;
    Ok((decoded_text, timings))
}

/// Extract per-token audio timestamps (ms) from decoder cross-attention peak frames recorded
/// during inference, pairing each decoded text piece with its monotonic audio timestamp.
fn extract_token_timings(
    engine: &LoadedCohereMetal,
    prompt_len: usize,
    generated: &[u32],
    t3: usize,
    audio_ms: u64,
) -> Result<(String, Vec<TokenTiming>)> {
    if generated.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let decoded_raw = engine
        .tokenizer
        .decode(generated, true)
        .map_err(|e| anyhow::anyhow!("Tokenizer decode failed: {e}"))?;
    let trimmed = decoded_raw.trim().to_string();
    if trimmed.is_empty() {
        return Ok((String::new(), Vec::new()));
    }

    let dl = engine.cfg.decoder_config.num_hidden_layers;
    let heads = engine.cfg.decoder_config.num_attention_heads;
    let per_tok = dl * heads;
    let max_pos = (prompt_len - 1 + generated.len()).min(MAX_DECODE_STEPS);
    let align_raw = unsafe { engine.align_buf.as_slice::<[f32; 2]>(max_pos * per_tok) };

    // Estimate each token's audio frame using confidence-weighted median across sharp cross-attn
    // heads in the upper half of decoder layers (which directly attend to the next predicted token).
    let start_layer = dl / 2;
    let mut raw_frames: Vec<(f32, f32)> = Vec::with_capacity(generated.len());
    let mut candidates: Vec<(f32, f32)> = Vec::with_capacity(per_tok);
    for i in 0..generated.len() {
        let tok_pos = prompt_len - 1 + i;
        if tok_pos >= max_pos {
            raw_frames.push((t3.saturating_sub(1) as f32, 0.0));
            continue;
        }
        let slice = &align_raw[tok_pos * per_tok..(tok_pos + 1) * per_tok];
        let upper_slice = &slice[start_layer * heads..];
        candidates.clear();
        for &[frame, weight] in upper_slice {
            if frame.is_finite() && weight.is_finite() && weight >= 0.08 {
                candidates.push((frame.clamp(0.0, t3.saturating_sub(1) as f32), weight));
            }
        }
        if candidates.is_empty() {
            for &[frame, weight] in slice {
                if frame.is_finite() && weight.is_finite() && weight > 0.0 {
                    candidates.push((frame.clamp(0.0, t3.saturating_sub(1) as f32), weight));
                }
            }
        }
        // Drop attention-sink frame 0 if enough confident heads point past the first 2 frames
        let non_sink_weight: f32 = candidates
            .iter()
            .filter(|&&(f, _)| f >= 2.0)
            .map(|&(_, w)| w)
            .sum();
        let total_weight: f32 = candidates.iter().map(|&(_, w)| w).sum();
        if i > 0 && non_sink_weight >= total_weight * 0.35 {
            candidates.retain(|&(f, _)| f >= 2.0);
        }

        if candidates.is_empty() {
            let fallback = raw_frames.last().map(|&(f, _)| f).unwrap_or(0.0);
            raw_frames.push((fallback, 0.0));
            continue;
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let sum_w: f32 = candidates.iter().map(|&(_, w)| w).sum();
        let half_w = sum_w * 0.5;
        let mut acc = 0.0f32;
        let mut med = candidates[candidates.len() / 2].0;
        let mut max_w = 0.0f32;
        for &(f, w) in &candidates {
            if w > max_w {
                max_w = w;
            }
            acc += w;
            if acc >= half_w {
                med = f;
                break;
            }
        }
        raw_frames.push((med, max_w));
    }

    // 3-point median filter to remove single-token punctuation jumps, then monotonic clamp
    let n = raw_frames.len();
    let mut smooth_ms: Vec<u64> = Vec::with_capacity(n);
    let mut prev_ms = 0u64;
    for i in 0..n {
        let f = if n >= 3 && i > 0 && i + 1 < n {
            let mut tri = [raw_frames[i - 1].0, raw_frames[i].0, raw_frames[i + 1].0];
            tri.sort_by(|a, b| a.total_cmp(b));
            tri[1]
        } else {
            raw_frames[i].0
        };
        // 1 encoder frame = 8 * HOP_SIZE (1280 samples) = 80 ms at 16 kHz
        let ms = ((f * 80.0).round() as u64).min(audio_ms);
        let mono = ms.max(prev_ms);
        prev_ms = mono;
        smooth_ms.push(mono);
    }

    // Map token IDs to UTF-8 text slices so concatenating `timings` equals `trimmed`!
    let mut timings = Vec::with_capacity(n);
    let mut prev_decoded = String::new();
    for i in 0..n {
        let cur = engine
            .tokenizer
            .decode(&generated[..=i], true)
            .unwrap_or_default();
        if cur.ends_with('\u{FFFD}') {
            continue;
        }
        let cur_t = cur.trim_start();
        if cur_t.len() > prev_decoded.len() && cur_t.starts_with(&prev_decoded) {
            let piece = cur_t[prev_decoded.len()..].to_string();
            if !piece.is_empty() {
                timings.push(TokenTiming {
                    text: piece,
                    time_ms: smooth_ms[i],
                    confidence: raw_frames[i].1,
                });
                prev_decoded = cur_t.to_string();
            }
        }
    }
    // Trim any trailing whitespace from the final piece to match `trimmed`
    while let Some(last) = timings.last_mut() {
        let trimmed_end = last.text.trim_end().to_string();
        if trimmed_end.is_empty() {
            timings.pop();
        } else {
            last.text = trimmed_end;
            break;
        }
    }
    let joined: String = timings.iter().map(|t| t.text.as_str()).collect();
    if joined != trimmed {
        // Fallback if tokenizer normalization altered prefix bytes
        timings.clear();
        let last_ms = smooth_ms.last().copied().unwrap_or(audio_ms);
        timings.push(TokenTiming {
            text: trimmed.clone(),
            time_ms: last_ms,
            confidence: raw_frames.last().map(|&(_, c)| c).unwrap_or(0.0),
        });
    }

    Ok((trimmed, timings))
}

fn read_generated_tokens(engine: &LoadedCohereMetal, prompt_len: usize) -> Vec<u32> {
    let (final_pos, tok_slice) = unsafe {
        let st = &engine.state_buf.as_slice::<DecState>(1)[0];
        let count = ((st.pos + 2).max(0) as usize).min(MAX_DECODE_STEPS);
        let toks = engine.tokens_buf.as_slice::<i32>(count);
        (count, toks)
    };
    let mut generated = Vec::with_capacity(final_pos.saturating_sub(prompt_len));
    for &id in &tok_slice[prompt_len..final_pos] {
        let u = id as u32;
        if u == engine.cfg.eos_token_id {
            break;
        }
        generated.push(u);
    }
    generated
}

#[allow(clippy::too_many_arguments)]
fn run_autoregressive_loop(
    engine: &LoadedCohereMetal,
    inflight: &mut VecDeque<(bool, MetalCommandBuffer)>,
    t3: usize,
    max_steps: usize,
    estimate: usize,
    first_rows: usize,
    embed_single_pos: Option<usize>,
    is_cancelled: &dyn Fn() -> bool,
    encoded_steps: &mut usize,
    enc_gpu_ms: &mut f64,
    dec_gpu_ms: &mut f64,
    cpu_dec_ms: &mut f64,
    cancelled: &mut bool,
) -> Result<()> {
    let state_ptr = engine.state_buf.contents_ptr().cast::<DecState>();
    let mut pending_embed_pos = embed_single_pos;

    while *encoded_steps < max_steps {
        if is_cancelled() {
            unsafe {
                std::ptr::write_volatile(&mut (*state_ptr).done, 1);
            }
            *cancelled = true;
            break;
        }
        let done_now = unsafe { std::ptr::read_volatile(&(*state_ptr).done) };
        if done_now != 0 {
            break;
        }
        if *encoded_steps >= estimate {
            while inflight.len() >= 2 {
                if let Some((is_enc, cb)) = inflight.pop_front() {
                    cb.wait_until_completed()?;
                    if is_enc {
                        *enc_gpu_ms = cb.gpu_elapsed_ms();
                    } else {
                        *dec_gpu_ms += cb.gpu_elapsed_ms();
                    }
                }
            }
            if is_cancelled() {
                unsafe {
                    std::ptr::write_volatile(&mut (*state_ptr).done, 1);
                }
                *cancelled = true;
                break;
            }
            let done_after = unsafe { std::ptr::read_volatile(&(*state_ptr).done) };
            if done_after != 0 {
                break;
            }
        }

        let batch = if *encoded_steps < estimate {
            (estimate - *encoded_steps).min(8)
        } else {
            4
        }
        .min(max_steps - *encoded_steps);

        let td0 = Instant::now();
        let cb_dec = engine.ctx.command_buffer()?;
        {
            let enc = cb_dec.compute_encoder()?;
            if let Some(pos) = pending_embed_pos.take() {
                encode_embed_range_norm0(engine, &enc, pos, 1);
            }
            encode_decoder_steps(
                engine,
                &enc,
                batch,
                t3,
                if *encoded_steps == 0 { first_rows } else { 1 },
            );
            enc.end_encoding();
        }
        *cpu_dec_ms += td0.elapsed().as_secs_f64() * 1000.0;
        cb_dec.commit();
        inflight.push_back((false, cb_dec));
        *encoded_steps += batch;
    }

    while let Some((is_enc, cb)) = inflight.pop_front() {
        cb.wait_until_completed()?;
        if is_enc {
            *enc_gpu_ms = cb.gpu_elapsed_ms();
        } else {
            *dec_gpu_ms += cb.gpu_elapsed_ms();
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_gemm_i8(
    tiles: &GemmTileSet,
    w_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    x_buf: &MetalBuffer,
    x_off: usize,
    mat: Int8MatOffsets,
    out_buf: &MetalBuffer,
    out_off: usize,
    m: usize,
    n: usize,
    k: usize,
    paired: bool,
    has_bias: bool,
    res_scale: f32,
) {
    let (pipe, tm, tn, sgs) = tiles.select(m, n, paired);
    enc.set_pipeline(pipe);
    enc.set_buffer(x_buf, x_off, 0);
    enc.set_buffer(w_buf, mat.q, 1);
    enc.set_buffer(w_buf, mat.s, 2);
    enc.set_buffer(w_buf, if has_bias { mat.b } else { 0 }, 3);
    enc.set_buffer(out_buf, out_off, 4);
    let params = GemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        res_scale,
    };
    enc.set_bytes(&params, 5);
    enc.dispatch_threadgroups((n.div_ceil(tn), m.div_ceil(tm), 1), (32 * sgs, 1, 1));
}

fn encode_rmsnorm(
    pipe: &MetalPipeline,
    w_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    x_buf: &MetalBuffer,
    w_off: usize,
    y_buf: &MetalBuffer,
    rows: usize,
    d: usize,
    eps: f32,
) {
    enc.set_pipeline(pipe);
    enc.set_buffer(x_buf, 0, 0);
    enc.set_buffer(w_buf, w_off, 1);
    enc.set_buffer(y_buf, 0, 2);
    let p = NormParams { d: d as i32, eps };
    enc.set_bytes(&p, 3);
    enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
fn encode_encoder_pass(
    e: &LoadedCohereMetal,
    cb: &MetalCommandBuffer,
    n_samples: usize,
    valid_frames: usize,
    t1: usize,
    t2: usize,
    t3: usize,
    embed_prompt_rows: Option<usize>,
) -> Result<()> {
    let wb = &e.weights.buffer;
    let off = &e.offsets;
    let ec = &e.cfg.encoder_config;
    let dc = &e.cfg.decoder_config;
    let d = ec.hidden_size;
    let f = ec.intermediate_size;
    let enc_heads = ec.num_attention_heads;
    let enc_eps = ec.rms_norm_eps as f32;
    let ff_scale = ec.feed_forward_residual_scale as f32;

    // Pass A (Serial): FFT Mel -> Subsampler -> Conformer Encoder -> Final RMSNorm
    {
        let enc = cb.compute_encoder()?;

        // 1. GPU 512-pt FFT + sparse Slaney mel filterbank
        enc.set_pipeline(&e.pipes.fft_mel);
        enc.set_buffer(&e.audio_buf, 0, 0);
        enc.set_buffer(wb, off.mel_window, 1);
        enc.set_buffer(wb, off.mel_fb, 2);
        enc.set_buffer(wb, off.mel_span, 3);
        enc.set_buffer(&e.mel_buf, 0, 4);
        let mp = MelParams {
            n_samples: n_samples as i32,
            n_frames: valid_frames as i32,
            preemphasis: PREEMPHASIS,
            log_eps: LOG_EPS,
        };
        enc.set_bytes(&mp, 5);
        enc.dispatch_threadgroups((valid_frames, 1, 1), (256, 1, 1));

        // 2. Per-bin mean & inv-std
        enc.set_pipeline(&e.pipes.mel_stats);
        enc.set_buffer(&e.mel_buf, 0, 0);
        enc.set_buffer(&e.mel_stats_buf, 0, 1);
        let t_i32 = valid_frames as i32;
        enc.set_bytes(&t_i32, 2);
        enc.set_bytes(&NORM_EPS, 3);
        enc.dispatch_threadgroups((128, 1, 1), (256, 1, 1));

        // 3. Subsampler (threadgroup-tiled conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> out)
        // Buffer aliases: pool_a = sub0|sub1p|sub2p|qkv, pool_b = sub1|sub2|h|g, pool_c = xn|ah|g2|enc
        enc.set_pipeline(&e.pipes.sub_conv0);
        enc.set_buffer(&e.mel_buf, 0, 0);
        enc.set_buffer(wb, off.sub_conv0_w, 1);
        enc.set_buffer(wb, off.sub_conv0_b, 2);
        enc.set_buffer(&e.pool_a, 0, 3);
        let d2: [i32; 2] = [valid_frames as i32, t1 as i32];
        enc.set_bytes(&d2, 4);
        enc.set_buffer(&e.mel_stats_buf, 0, 5);
        enc.dispatch_threadgroups((64, t1, 1), (256, 1, 1));

        // dw1: [t1, 64, 256] -> [t2, 32, 256]
        enc.set_pipeline(&e.pipes.sub_dw);
        enc.set_buffer(&e.pool_a, 0, 0);
        enc.set_buffer(wb, off.sub_dw1_w, 1);
        enc.set_buffer(wb, off.sub_dw1_b, 2);
        enc.set_buffer(&e.pool_b, 0, 3);
        let d3_1: [i32; 4] = [t1 as i32, t2 as i32, 64, 0];
        enc.set_bytes(&d3_1, 4);
        enc.dispatch_threads((256, 32, t2), (256, 1, 1));

        encode_gemm_i8(
            &e.pipes.gemm_silu, wb, &enc, &e.pool_b, 0, off.sub_pw1, &e.pool_a, 0,
            t2 * 32, 256, 256, false, true, 1.0,
        );

        // dw2: [t2, 32, 256] -> [t3, 16, 256]
        enc.set_pipeline(&e.pipes.sub_dw);
        enc.set_buffer(&e.pool_a, 0, 0);
        enc.set_buffer(wb, off.sub_dw2_w, 1);
        enc.set_buffer(wb, off.sub_dw2_b, 2);
        enc.set_buffer(&e.pool_b, 0, 3);
        let d3_2: [i32; 4] = [t2 as i32, t3 as i32, 32, 0];
        enc.set_bytes(&d3_2, 4);
        enc.dispatch_threads((256, 16, t3), (256, 1, 1));

        encode_gemm_i8(
            &e.pipes.gemm_silu, wb, &enc, &e.pool_b, 0, off.sub_pw2, &e.pool_a, 0,
            t3 * 16, 256, 256, false, true, 1.0,
        );

        // sub.out: [t3, 4096] -> x_buf [t3, D] (FP32 residual stream)
        encode_gemm_i8(
            &e.pipes.gemm_float, wb, &enc, &e.pool_a, 0, off.sub_out, &e.x_buf, 0,
            t3, d, 4096, false, true, 1.0,
        );

        // 4. Conformer encoder blocks (24 for Nano, 48 for 2B)
        let t3_i32 = t3 as i32;
        let td_dw: [i32; 2] = [t3 as i32, d as i32];
        for layer in &off.enc_layers {
            // FF1 (half-step)
            encode_rmsnorm(&e.pipes.rmsnorm_vec4, wb, &enc, &e.x_buf, layer.norm_ff1, &e.pool_c, t3, d, enc_eps);
            encode_gemm_i8(
                &e.pipes.gemm_swiglu, wb, &enc, &e.pool_c, 0, layer.ff1_gu, &e.pool_b, 0,
                t3, f, d, true, true, 1.0,
            );
            encode_gemm_i8(
                &e.pipes.gemm_residual, wb, &enc, &e.pool_b, 0, layer.ff1_down, &e.x_buf, 0,
                t3, d, f, false, true, ff_scale,
            );

            // Self-Attention
            encode_rmsnorm(&e.pipes.rmsnorm_vec4, wb, &enc, &e.x_buf, layer.norm_attn, &e.pool_c, t3, d, enc_eps);
            encode_gemm_i8(
                &e.pipes.gemm_store_nobias, wb, &enc, &e.pool_c, 0, layer.attn_qkv, &e.pool_a, 0,
                t3, 3 * d, d, false, false, 1.0,
            );

            enc.set_pipeline(&e.pipes.qk_norm_rope_enc);
            enc.set_buffer(&e.pool_a, 0, 0);
            enc.set_buffer(wb, layer.attn_qn, 1);
            enc.set_buffer(wb, layer.attn_kn, 2);
            enc.set_buffer(&e.enc_cos, 0, 3);
            enc.set_buffer(&e.enc_sin, 0, 4);
            let qkr = QkNormRopeParams {
                row_stride: (3 * d) as i32,
                q_heads: enc_heads as i32,
                k_heads: enc_heads as i32,
                q_off: 0,
                k_off: d as i32,
                pos0: 0,
                apply_rope: 1,
                eps: enc_eps,
            };
            enc.set_bytes(&qkr, 5);
            enc.dispatch_threadgroups((t3, 2 * enc_heads, 1), (32, 1, 1));

            enc.set_pipeline(&e.pipes.flash_attn_enc);
            enc.set_buffer(&e.pool_a, 0, 0);
            enc.set_buffer(&e.pool_c, 0, 1);
            enc.set_bytes(&t3_i32, 2);
            enc.dispatch_threadgroups((t3.div_ceil(32), enc_heads, 1), (128, 1, 1));

            encode_gemm_i8(
                &e.pipes.gemm_residual, wb, &enc, &e.pool_c, 0, layer.attn_o, &e.x_buf, 0,
                t3, d, d, false, true, 1.0,
            );

            // Conv Module
            encode_rmsnorm(&e.pipes.rmsnorm_vec4, wb, &enc, &e.x_buf, layer.norm_conv, &e.pool_c, t3, d, enc_eps);
            encode_gemm_i8(
                &e.pipes.gemm_glu, wb, &enc, &e.pool_c, 0, layer.conv_pw1, &e.pool_b, 0,
                t3, d, d, true, true, 1.0,
            );

            enc.set_pipeline(&e.pipes.dwconv_silu);
            enc.set_buffer(&e.pool_b, 0, 0);
            enc.set_buffer(wb, layer.conv_dw_w, 1);
            enc.set_buffer(wb, layer.conv_dw_b, 2);
            enc.set_buffer(&e.pool_c, 0, 3);
            enc.set_bytes(&td_dw, 4);
            enc.dispatch_threads((d, t3.div_ceil(4), 1), (256, 1, 1));

            encode_gemm_i8(
                &e.pipes.gemm_residual, wb, &enc, &e.pool_c, 0, layer.conv_pw2, &e.x_buf, 0,
                t3, d, d, false, true, 1.0,
            );

            // FF2 (half-step)
            encode_rmsnorm(&e.pipes.rmsnorm_vec4, wb, &enc, &e.x_buf, layer.norm_ff2, &e.pool_c, t3, d, enc_eps);
            encode_gemm_i8(
                &e.pipes.gemm_swiglu, wb, &enc, &e.pool_c, 0, layer.ff2_gu, &e.pool_b, 0,
                t3, f, d, true, true, 1.0,
            );
            encode_gemm_i8(
                &e.pipes.gemm_residual, wb, &enc, &e.pool_b, 0, layer.ff2_down, &e.x_buf, 0,
                t3, d, f, false, true, ff_scale,
            );
        }

        // 5. Encoder final RMSNorm -> pool_c (enc_buf) [t3, D] (FP16)
        encode_rmsnorm(&e.pipes.rmsnorm_vec4, wb, &enc, &e.x_buf, off.enc_final_norm, &e.pool_c, t3, d, enc_eps);
        enc.end_encoding();
    }

    // Pass B (Concurrent): All decoder layers' cross.kv GEMMs + optional prompt embed in parallel!
    {
        let cenc = cb.concurrent_compute_encoder()?;
        let dd = dc.hidden_size;
        let dec_heads = dc.num_attention_heads;
        let dec_eps = dc.rms_norm_eps as f32;

        for dl in &off.dec_layers {
            encode_gemm_i8(
                &e.pipes.gemm_store_nobias, wb, &cenc, &e.pool_c, 0, dl.cross_kv, &e.cross_kv_buf, dl.cross_kv_byte_off,
                t3, 2 * dd, d, false, false, 1.0,
            );
        }
        if let Some(prompt_rows) = embed_prompt_rows {
            encode_embed_range_norm0(e, &cenc, 0, prompt_rows);
        }

        cenc.memory_barrier_buffers();

        let qkr = QkNormRopeParams {
            row_stride: (2 * dd) as i32,
            q_heads: 0,
            k_heads: dec_heads as i32,
            q_off: 0,
            k_off: 0,
            pos0: 0,
            apply_rope: 0,
            eps: dec_eps,
        };
        for dl in &off.dec_layers {
            cenc.set_pipeline(&e.pipes.qk_norm_rope_128);
            cenc.set_buffer(&e.cross_kv_buf, dl.cross_kv_byte_off, 0);
            cenc.set_buffer(wb, dl.cross_kn, 1);
            cenc.set_buffer(wb, dl.cross_kn, 2);
            cenc.set_buffer(&e.dec_cos, 0, 3);
            cenc.set_buffer(&e.dec_sin, 0, 4);
            cenc.set_bytes(&qkr, 5);
            cenc.dispatch_threadgroups((t3, dec_heads, 1), (32, 1, 1));
        }

        cenc.end_encoding();
    }

    Ok(())
}

/// Embed `rows` tokens starting at `pos0` into `xd_buf` AND fuse Layer-0 `self_norm` into `xdn_buf`.
fn encode_embed_range_norm0(
    e: &LoadedCohereMetal,
    enc: &MetalComputeEncoder,
    pos0: usize,
    rows: usize,
) {
    let eps = e.cfg.decoder_config.rms_norm_eps as f32;
    let pm: [i32; 2] = [pos0 as i32, rows as i32];
    enc.set_pipeline(&e.pipes.dec_embed_range_norm0);
    enc.set_buffer(&e.weights.buffer, e.offsets.dec_embed_f16, 0);
    enc.set_buffer(&e.tokens_buf, 0, 1);
    enc.set_buffer(&e.weights.buffer, e.offsets.dec_layers[0].self_norm, 2);
    enc.set_buffer(&e.xd_buf, 0, 3);
    enc.set_buffer(&e.xdn_buf, 0, 4);
    enc.set_bytes(&pm, 5);
    enc.set_bytes(&eps, 6);
    enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
fn encode_gemv_q4(
    pipe: &MetalPipeline,
    wb: &MetalBuffer,
    state_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    mat: Q4MatOffsets,
    x_buf: &MetalBuffer,
    x_off: usize,
    out_buf: &MetalBuffer,
    n: usize,
    k: usize,
    rows: usize,
    gv_rows: usize,
    norm_off: usize,
    eps: f32,
) {
    enc.set_pipeline(pipe);
    enc.set_buffer(wb, mat.q, 0);
    enc.set_buffer(x_buf, x_off, 1);
    enc.set_buffer(wb, mat.sm, 2);
    enc.set_buffer(out_buf, 0, 3);
    let p = GemvParams {
        n: n as i32,
        k: k as i32,
        m: rows as i32,
        res_scale: 1.0,
        eps,
    };
    enc.set_bytes(&p, 4);
    enc.set_buffer(state_buf, 0, 5);
    enc.set_buffer(wb, norm_off, 6);
    let per_tg = 8 * gv_rows;
    enc.dispatch_threadgroups((n.div_ceil(per_tg), 1, 1), (256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
fn encode_gemv_q4_block(
    pipe: &MetalPipeline,
    wb: &MetalBuffer,
    state_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    mat: Q4MatOffsets,
    x_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    n: usize,
    k: usize,
    rows: usize,
    eps: f32,
) {
    enc.set_pipeline(pipe);
    enc.set_buffer(wb, mat.q, 0);
    enc.set_buffer(x_buf, 0, 1);
    enc.set_buffer(wb, mat.sm, 2);
    enc.set_buffer(out_buf, 0, 3);
    let p = GemvParams {
        n: n as i32,
        k: k as i32,
        m: rows as i32,
        res_scale: 1.0,
        eps,
    };
    enc.set_bytes(&p, 4);
    enc.set_buffer(state_buf, 0, 5);
    enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (256, 1, 1));
}

#[inline]
fn encode_dec_rmsnorm(
    pipe: &MetalPipeline,
    wb: &MetalBuffer,
    state_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    x_buf: &MetalBuffer,
    x_off: usize,
    w_off: usize,
    y_buf: &MetalBuffer,
    rows: usize,
    eps: f32,
) {
    enc.set_pipeline(pipe);
    enc.set_buffer(x_buf, x_off, 0);
    enc.set_buffer(wb, w_off, 1);
    enc.set_buffer(y_buf, 0, 2);
    enc.set_buffer(state_buf, 0, 3);
    enc.set_bytes(&eps, 4);
    enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
}

/// Run all `dl` decoder layers on a block of `rows <= VERIFY_BLOCK` tokens starting at `pos0`,
/// reusing Q4 weights across all `rows` tokens! Assumes `xd_buf` and Layer-0 normed `xdn_buf`
/// are already populated by `encode_embed_range_norm0`.
fn encode_decoder_block_layers(
    e: &LoadedCohereMetal,
    enc: &MetalComputeEncoder,
    s_len: usize,
    pos0: usize,
    rows: usize,
) {
    let dc = &e.cfg.decoder_config;
    let dd = dc.hidden_size;
    let df = dc.intermediate_size;
    let qkv_n = (dc.num_attention_heads + 2 * dc.num_key_value_heads) * dc.head_dim;
    let eps = dc.rms_norm_eps as f32;
    let s_i32 = s_len as i32;
    let pm: [i32; 2] = [pos0 as i32, rows as i32];
    let wb = &e.weights.buffer;

    for (layer_idx, l) in e.offsets.dec_layers.iter().enumerate() {
        // Layer 0 self_norm is already fused into `dec_embed_range_norm0`!
        if layer_idx > 0 {
            encode_dec_rmsnorm(
                &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
                &e.xd_buf, 0, l.self_norm, &e.xdn_buf, rows, eps,
            );
        }
        encode_gemv_q4_block(
            &e.pipes.q4_block_store, wb, &e.state_buf, enc, l.self_qkv,
            &e.xdn_buf, &e.dqkv_buf, qkv_n, dd, rows, eps,
        );

        enc.set_pipeline(&e.pipes.dec_prep_range);
        enc.set_buffer(&e.dqkv_buf, 0, 0);
        enc.set_buffer(wb, l.self_qn, 1);
        enc.set_buffer(wb, l.self_kn, 2);
        enc.set_buffer(&e.dec_cos, 0, 3);
        enc.set_buffer(&e.dec_sin, 0, 4);
        enc.set_buffer(&e.cache_k_buf, l.cache_byte_off, 5);
        enc.set_buffer(&e.cache_v_buf, l.cache_byte_off, 6);
        enc.set_buffer(&e.state_buf, 0, 7);
        enc.set_bytes(&eps, 8);
        enc.set_bytes(&pm, 9);
        enc.dispatch_threadgroups(
            (dc.num_attention_heads + dc.num_key_value_heads, rows, 1),
            (32, 1, 1),
        );

        enc.set_pipeline(&e.pipes.dec_self_attn_range);
        enc.set_buffer(&e.dqkv_buf, 0, 0);
        enc.set_buffer(&e.cache_k_buf, l.cache_byte_off, 1);
        enc.set_buffer(&e.cache_v_buf, l.cache_byte_off, 2);
        enc.set_buffer(&e.dah_buf, 0, 3);
        enc.set_buffer(&e.state_buf, 0, 4);
        enc.set_bytes(&pm, 5);
        enc.dispatch_threadgroups((dc.num_attention_heads, rows, 1), (256, 1, 1));

        encode_gemv_q4_block(
            &e.pipes.q4_block_res, wb, &e.state_buf, enc, l.self_o,
            &e.dah_buf, &e.xd_buf, dd, dd, rows, eps,
        );

        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
            &e.xd_buf, 0, l.cross_norm, &e.xdn_buf, rows, eps,
        );
        encode_gemv_q4_block(
            &e.pipes.q4_block_store, wb, &e.state_buf, enc, l.cross_q,
            &e.xdn_buf, &e.dq_buf, dd, dd, rows, eps,
        );

        enc.set_pipeline(&e.pipes.dec_cross_attn);
        enc.set_buffer(&e.dq_buf, 0, 0);
        enc.set_buffer(wb, l.cross_qn, 1);
        enc.set_buffer(&e.cross_kv_buf, l.cross_kv_byte_off, 2);
        enc.set_buffer(&e.dah_buf, 0, 3);
        enc.set_buffer(&e.state_buf, 0, 4);
        enc.set_bytes(&s_i32, 5);
        enc.set_bytes(&eps, 6);
        enc.set_buffer(&e.align_buf, 0, 7);
        let align_info: [i32; 4] = [
            layer_idx as i32,
            dc.num_hidden_layers as i32,
            pos0 as i32,
            0,
        ];
        enc.set_bytes(&align_info, 8);
        enc.dispatch_threadgroups((dc.num_attention_heads, rows, 1), (512, 1, 1));

        encode_gemv_q4_block(
            &e.pipes.q4_block_res, wb, &e.state_buf, enc, l.cross_o,
            &e.dah_buf, &e.xd_buf, dd, dd, rows, eps,
        );

        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
            &e.xd_buf, 0, l.ffn_norm, &e.xdn_buf, rows, eps,
        );
        encode_gemv_q4_block(
            &e.pipes.q4_block_swiglu, wb, &e.state_buf, enc, l.ffn_gu,
            &e.xdn_buf, &e.dh_buf, df, dd, rows, eps,
        );
        encode_gemv_q4_block(
            &e.pipes.q4_block_res, wb, &e.state_buf, enc, l.ffn_down,
            &e.dh_buf, &e.xd_buf, dd, df, rows, eps,
        );
    }
}

/// Encode a single parallel verification block (`rows <= VERIFY_BLOCK`) starting at `pos0`,
/// writing greedy argmax predictions into `pred_tokens_buf[pos0..pos0 + rows]`.
fn encode_verify_single_block(
    e: &LoadedCohereMetal,
    enc: &MetalComputeEncoder,
    s_len: usize,
    pos0: usize,
    rows: usize,
) {
    let dc = &e.cfg.decoder_config;
    let dd = dc.hidden_size;
    let eps = dc.rms_norm_eps as f32;
    let wb = &e.weights.buffer;
    let num_head_blocks = dc.vocab_size.div_ceil(8 * HEAD_GV_ROWS);
    let num_head_blocks_i32 = num_head_blocks as i32;

    encode_embed_range_norm0(e, enc, pos0, rows);
    encode_decoder_block_layers(e, enc, s_len, pos0, rows);

    // Final norm + multi-row LM head + parallel argmax reduction for all `rows` tokens
    encode_dec_rmsnorm(
        &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
        &e.xd_buf, 0, e.offsets.dec_final_norm, &e.xdn_buf, rows, eps,
    );
    enc.set_pipeline(&e.pipes.q4_head_b16);
    enc.set_buffer(wb, e.offsets.dec_head.q, 0);
    enc.set_buffer(&e.xdn_buf, 0, 1);
    enc.set_buffer(wb, e.offsets.dec_head.sm, 2);
    enc.set_buffer(&e.argmax_partials_buf, 0, 3);
    let hp = GemvParams {
        n: dc.vocab_size as i32,
        k: dd as i32,
        m: rows as i32,
        res_scale: 1.0,
        eps,
    };
    enc.set_bytes(&hp, 4);
    enc.set_bytes(&num_head_blocks_i32, 5);
    enc.dispatch_threadgroups((num_head_blocks, 1, 1), (256, 1, 1));

    enc.set_pipeline(&e.pipes.dec_argmax_rows);
    enc.set_buffer(&e.argmax_partials_buf, 0, 0);
    enc.set_buffer(&e.pred_tokens_buf, 0, 1);
    // Metal `int3` is 16-byte aligned -> pass 4 x i32!
    let ap: [i32; 4] = [num_head_blocks_i32, pos0 as i32, rows as i32, 0];
    enc.set_bytes(&ap, 2);
    enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
}

fn encode_decoder_steps(
    e: &LoadedCohereMetal,
    enc: &MetalComputeEncoder,
    count: usize,
    s_len: usize,
    first_rows: usize,
) {
    let dc = &e.cfg.decoder_config;
    let dd = dc.hidden_size;
    let df = dc.intermediate_size;
    let qkv_n = (dc.num_attention_heads + 2 * dc.num_key_value_heads) * dc.head_dim;
    let eps = dc.rms_norm_eps as f32;
    let s_i32 = s_len as i32;
    let wb = &e.weights.buffer;
    let num_head_blocks = dc.vocab_size.div_ceil(8 * HEAD_GV_ROWS);
    let num_head_blocks_i32 = num_head_blocks as i32;

    for step in 0..count {
        let rows = if step == 0 { first_rows } else { 1 };
        if rows > 1 {
            encode_decoder_block_layers(e, enc, s_len, 0, rows);
        } else {
            for (layer_idx, l) in e.offsets.dec_layers.iter().enumerate() {
                // Layer 0 self_norm is fused directly inside `dec_embed_range_norm0` and `dec_next_reduced`!
                if layer_idx > 0 {
                    encode_dec_rmsnorm(
                        &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
                        &e.xd_buf, 0, l.self_norm, &e.xdn_buf, 1, eps,
                    );
                }
                encode_gemv_q4(
                    &e.pipes.q4_store_r2, wb, &e.state_buf, enc, l.self_qkv,
                    &e.xdn_buf, 0, &e.dqkv_buf, qkv_n, dd, 1, 2, 0, eps,
                );

                enc.set_pipeline(&e.pipes.dec_self_attn_one);
                enc.set_buffer(&e.dqkv_buf, 0, 0);
                enc.set_buffer(wb, l.self_qn, 1);
                enc.set_buffer(wb, l.self_kn, 2);
                enc.set_buffer(&e.dec_cos, 0, 3);
                enc.set_buffer(&e.dec_sin, 0, 4);
                enc.set_buffer(&e.cache_k_buf, l.cache_byte_off, 5);
                enc.set_buffer(&e.cache_v_buf, l.cache_byte_off, 6);
                enc.set_buffer(&e.state_buf, 0, 7);
                enc.set_bytes(&eps, 8);
                enc.set_buffer(&e.dah_buf, 0, 9);
                enc.dispatch_threadgroups((dc.num_attention_heads, 1, 1), (256, 1, 1));

                encode_gemv_q4(
                    &e.pipes.q4_res_r1, wb, &e.state_buf, enc, l.self_o,
                    &e.dah_buf, 0, &e.xd_buf, dd, dd, 1, 1, 0, eps,
                );

                encode_dec_rmsnorm(
                    &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
                    &e.xd_buf, 0, l.cross_norm, &e.xdn_buf, 1, eps,
                );
                encode_gemv_q4(
                    &e.pipes.q4_store_r1, wb, &e.state_buf, enc, l.cross_q,
                    &e.xdn_buf, 0, &e.dq_buf, dd, dd, 1, 1, 0, eps,
                );

                enc.set_pipeline(&e.pipes.dec_cross_attn);
                enc.set_buffer(&e.dq_buf, 0, 0);
                enc.set_buffer(wb, l.cross_qn, 1);
                enc.set_buffer(&e.cross_kv_buf, l.cross_kv_byte_off, 2);
                enc.set_buffer(&e.dah_buf, 0, 3);
                enc.set_buffer(&e.state_buf, 0, 4);
                enc.set_bytes(&s_i32, 5);
                enc.set_bytes(&eps, 6);
                enc.set_buffer(&e.align_buf, 0, 7);
                let align_info: [i32; 4] = [layer_idx as i32, dc.num_hidden_layers as i32, -1, 0];
                enc.set_bytes(&align_info, 8);
                enc.dispatch_threadgroups((dc.num_attention_heads, 1, 1), (512, 1, 1));

                encode_gemv_q4(
                    &e.pipes.q4_res_r1, wb, &e.state_buf, enc, l.cross_o,
                    &e.dah_buf, 0, &e.xd_buf, dd, dd, 1, 1, 0, eps,
                );

                encode_dec_rmsnorm(
                    &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
                    &e.xd_buf, 0, l.ffn_norm, &e.xdn_buf, 1, eps,
                );
                encode_gemv_q4(
                    &e.pipes.q4_swiglu_r2, wb, &e.state_buf, enc, l.ffn_gu,
                    &e.xdn_buf, 0, &e.dh_buf, df, dd, 1, 2, 0, eps,
                );
                encode_gemv_q4(
                    &e.pipes.q4_res_r2, wb, &e.state_buf, enc, l.ffn_down,
                    &e.dh_buf, 0, &e.xd_buf, dd, df, 1, 2, 0, eps,
                );
            }
        }

        // Tied LM head on last row: dec_rmsnorm -> gemv_q4_head_r8 (256 partial argmax blocks)
        let last_row_off = (rows - 1) * dd * 4;
        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm, wb, &e.state_buf, enc,
            &e.xd_buf, last_row_off, e.offsets.dec_final_norm, &e.xdn_buf, 1, eps,
        );
        enc.set_pipeline(&e.pipes.q4_head_argmax);
        enc.set_buffer(wb, e.offsets.dec_head.q, 0);
        enc.set_buffer(&e.xdn_buf, 0, 1);
        enc.set_buffer(wb, e.offsets.dec_head.sm, 2);
        enc.set_buffer(&e.argmax_partials_buf, 0, 3);
        let hp = GemvParams {
            n: dc.vocab_size as i32,
            k: dd as i32,
            m: 1,
            res_scale: 1.0,
            eps,
        };
        enc.set_bytes(&hp, 4);
        enc.set_buffer(&e.state_buf, 0, 5);
        enc.dispatch_threadgroups((num_head_blocks, 1, 1), (256, 1, 1));

        // Global argmax reduction + EOS check + next token embedding + fused Layer-0 self_norm!
        enc.set_pipeline(&e.pipes.dec_next_reduced);
        enc.set_buffer(&e.argmax_partials_buf, 0, 0);
        enc.set_buffer(&e.tokens_buf, 0, 1);
        enc.set_buffer(&e.state_buf, 0, 2);
        enc.set_bytes(&num_head_blocks_i32, 3);
        enc.set_buffer(wb, e.offsets.dec_embed_f16, 4);
        enc.set_buffer(&e.xd_buf, 0, 5);
        enc.set_buffer(wb, e.offsets.dec_layers[0].self_norm, 6);
        enc.set_buffer(&e.xdn_buf, 0, 7);
        enc.set_bytes(&eps, 8);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }
}

fn build_prompt_ids(tokenizer: &Tokenizer, opts: &TranscribeOptions) -> Result<Vec<u32>> {
    let mode_tok = if opts.output_mode == "verbatim" {
        "<|verbatim|>"
    } else {
        "<|clean|>"
    };
    let lang_tok = match opts.language.as_deref().map(str::trim) {
        Some(l) if !l.is_empty() => format!("<|{l}|>"),
        _ => "<|unklang|>".to_string(),
    };

    let tokens = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        mode_tok,
        &lang_tok,
    ];
    let mut ids = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let id = tokenizer
            .token_to_id(tok)
            .or_else(|| {
                if tok.starts_with("<|") {
                    tokenizer.token_to_id("<|unklang|>")
                } else {
                    None
                }
            })
            .with_context(|| format!("Token '{tok}' not found in tokenizer.json"))?;
        ids.push(id);
    }
    Ok(ids)
}

fn decode_wav_to_f32(wav_bytes: &[u8]) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::new(std::io::Cursor::new(wav_bytes))?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::OFFICIAL_COHERE_WEIGHTS_FILE;

    #[test]
    fn provisional_cancellation_advances_generation() {
        let provider = EmbeddedCohereAsrProvider::new(&AsrConfig::default());
        let g0 = provider.provisional_gen.load(Ordering::Acquire);
        provider.cancel_provisional();
        let g1 = provider.provisional_gen.load(Ordering::Acquire);
        assert_eq!(g1, g0 + 1);
    }

    #[test]
    fn prefix_hint_matches_growing_clip_and_rejects_different_audio() {
        let prompt = vec![1, 2, 3, 4, 5, 6];
        let generated = vec![10, 20, 30];
        let audio_a: Vec<f32> = (0..32_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut audio_a_longer = audio_a.clone();
        audio_a_longer.extend((32_000..48_000).map(|i| (i as f32 * 0.01).cos()));
        let audio_a_trimmed = audio_a[..24_000].to_vec();
        let audio_b: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.02 + 1.0).cos()).collect();

        let hint = PrefixHint::from_run(prompt.clone(), generated, &audio_a);
        assert!(hint.matches(&prompt, &audio_a_longer));
        assert!(hint.matches(&prompt, &audio_a_trimmed));
        assert!(!hint.matches(&prompt, &audio_b));
        assert!(!hint.matches(&[1, 2, 3, 4, 5, 99], &audio_a_longer));
        assert!(!hint.matches(&prompt, &audio_a[..8_000]));
    }

    #[test]
    fn metal4_kernels_compile_and_run_smoke() {
        // Skip gracefully if running inside a GPU-less sandbox (e.g., CI without Metal access).
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let _ = ctx.pipeline("fft_mel_frames", &[], &[]).expect("fft_mel_frames");
        let _ = ctx.pipeline("mel_norm_stats", &[], &[]).expect("mel_norm_stats");
        let _ = ctx.pipeline("sub_conv0", &[], &[]).expect("sub_conv0");
        let _ = ctx.pipeline("flash_attn_enc_96", &[], &[]).expect("flash_attn_enc_96");
        let _ = ctx.pipeline("flash_attn_enc_160", &[], &[]).expect("flash_attn_enc_160");
        let _ = ctx.pipeline("gemv_q4_head_r8", &[], &[(2, true)]).expect("gemv_q4_head_r8");
        let _ = ctx.pipeline("gemv_q4_block16", &[(0, EPI_STORE)], &[(2, true)]).expect("gemv_q4_block16");
        let _ = ctx.pipeline("gemv_q4_head_b16", &[], &[]).expect("gemv_q4_head_b16");
        let _ = ctx.pipeline("dec_embed_range_norm0", &[], &[]).expect("dec_embed_range_norm0");
        let _ = ctx.pipeline("dec_prep_range", &[], &[]).expect("dec_prep_range");
        let _ = ctx.pipeline("dec_self_attn_range", &[], &[]).expect("dec_self_attn_range");
        let _ = ctx.pipeline("dec_argmax_rows", &[], &[]).expect("dec_argmax_rows");
        let _ = ctx.pipeline("dec_rmsnorm", &[], &[]).expect("dec_rmsnorm");
        let _ = ctx.pipeline("dec_next_reduced", &[], &[]).expect("dec_next_reduced");
        let _ = ctx.pipeline("pack_bf16_to_i8", &[], &[]).expect("pack_bf16_to_i8");
        let _ = ctx.pipeline("pack_bf16_to_q4", &[], &[]).expect("pack_bf16_to_q4");

        // End-to-end smoke check when local Nano model is present on disk
        let default_dir = asr_model_dir(&AsrConfig::default());
        if default_dir.join(OFFICIAL_COHERE_WEIGHTS_FILE).exists()
            && default_dir.join("config.json").exists()
            && default_dir.join("tokenizer.json").exists()
        {
            let mut engine = load_cohere_metal(&default_dir).expect("load_cohere_metal");
            dispatch_gpu_clock_warmup(&engine).expect("gpu warmup");
            let dummy_audio = vec![0.005_f32; 16_000];
            let opts = TranscribeOptions {
                language: Some("ja".to_string()),
                output_mode: "clean".to_string(),
                is_provisional: true,
            };
            let _ = run_inference(&mut engine, &dummy_audio, &opts, &|| false)
                .expect("Metal 4 forward smoke");
            // Cancelled run immediately returns empty string
            let cancelled = run_inference(&mut engine, &dummy_audio, &opts, &|| true)
                .expect("cancelled inference");
            assert!(cancelled.is_empty());
        }
    }

    #[test]
    #[ignore]
    fn bench_metal4_asr() {
        let clips = [
            ("ja_6.8s", "/tmp/bench_ja_5s.wav", Some("ja")),
            ("ja_25.0s", "/tmp/bench_ja_25s_clip.wav", Some("ja")),
            ("en_5.5s", "/tmp/bench_en_5s.wav", Some("en")),
        ];
        let models = [
            ("nano", "CohereLabs/cohere-transcribe-2.0-nano"),
            ("2b", "CohereLabs/cohere-transcribe-2.0"),
        ];
        for (label, model_key) in models {
            let cfg = AsrConfig {
                model: model_key.to_string(),
                ..AsrConfig::default()
            };
            let dir = asr_model_dir(&cfg);
            if !dir.join(OFFICIAL_COHERE_WEIGHTS_FILE).exists() {
                println!("[{label}] missing at {}", dir.display());
                continue;
            }
            let t_load = Instant::now();
            let mut engine = load_cohere_metal(&dir).expect("load_cohere_metal");
            println!(
                "[METAL4 {label}] load: {:.1} ms (cache={:.1} MB)",
                t_load.elapsed().as_secs_f64() * 1000.0,
                engine.weights.index.total_bytes as f64 / (1024.0 * 1024.0)
            );
            let tw = Instant::now();
            dispatch_gpu_clock_warmup(&engine).expect("gpu clock warmup");
            println!("[METAL4 {label}] warmup_gpu: {:.1} ms", tw.elapsed().as_secs_f64() * 1000.0);

            let mut cold_ja25_text = String::new();
            let mut ja25_samples = Vec::new();
            for (cname, path, lang) in clips {
                let bytes = std::fs::read(path).expect("read wav");
                let samples = decode_wav_to_f32(&bytes).expect("decode wav");
                let opts = TranscribeOptions {
                    language: lang.map(str::to_string),
                    output_mode: "clean".to_string(),
                    is_provisional: false,
                };
                if cname == "ja_6.8s" {
                    engine.prefix_hint = None;
                    let _ = run_inference(&mut engine, &samples, &opts, &|| false).expect("warmup");
                }
                engine.prefix_hint = None;
                let t0 = Instant::now();
                let text = run_inference(&mut engine, &samples, &opts, &|| false).expect("infer");
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let dur = samples.len() as f64 / 16000.0;
                println!(
                    "[METAL4 {label}] {cname} ({dur:.2}s) COLD: {ms:.1} ms ({:.1}x RTF) => {text}",
                    (dur * 1000.0) / ms
                );
                if cname == "ja_25.0s" {
                    cold_ja25_text = text;
                    ja25_samples = samples;
                }
            }

            // Lossless Speculative Prefix Verification benchmark + BIT-EXACT parity check!
            // 1) Exact 25.0s checkpoint benchmark (apples-to-apples with Phase 1) + 22s -> 25s boundary!
            if ja25_samples.len() >= 25 * 16_000 {
                let opts_ja = TranscribeOptions {
                    language: Some("ja".to_string()),
                    output_mode: "clean".to_string(),
                    is_provisional: false,
                };
                let clip_25s = &ja25_samples[..25 * 16_000];
                engine.prefix_hint = None;
                let t_c25 = Instant::now();
                let txt_c25 = run_inference(&mut engine, clip_25s, &opts_ja, &|| false)
                    .expect("cold 25s");
                let ms_c25 = t_c25.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[METAL4 {label}] ja_25.0s (25.00s) COLD: {ms_c25:.1} ms ({:.1}x RTF)",
                    25000.0 / ms_c25
                );

                // Simulate 22.0s live preview -> 25.0s checkpoint commit
                engine.prefix_hint = None;
                let _ = run_inference(&mut engine, &clip_25s[..22 * 16_000], &opts_ja, &|| false)
                    .expect("prefix 22s");
                let t_v25 = Instant::now();
                let txt_v25 = run_inference(&mut engine, clip_25s, &opts_ja, &|| false)
                    .expect("verified 22s->25s");
                let ms_v25 = t_v25.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[METAL4 {label}] ja_22s->25s BOUNDARY VERIFIED: {ms_v25:.1} ms ({:.1}x RTF) exact_match={}",
                    25000.0 / ms_v25,
                    txt_v25 == txt_c25
                );
                assert_eq!(
                    txt_v25, txt_c25,
                    "22s->25s prefix verification MUST match cold 25s decode bit-for-bit!"
                );

                // Full 35s clip: 25s -> 35s and 35s -> 35s (100% verify)
                engine.prefix_hint = None;
                let _ = run_inference(&mut engine, &ja25_samples[..25 * 16_000], &opts_ja, &|| false)
                    .expect("prefix 25s");
                let t_ver = Instant::now();
                let txt_ver = run_inference(&mut engine, &ja25_samples, &opts_ja, &|| false)
                    .expect("verified 35s");
                let ms_ver = t_ver.elapsed().as_secs_f64() * 1000.0;
                let dur = ja25_samples.len() as f64 / 16000.0;
                println!(
                    "[METAL4 {label}] ja_25s->35s VERIFIED: {ms_ver:.1} ms ({:.1}x RTF) exact_match={}",
                    (dur * 1000.0) / ms_ver,
                    txt_ver == cold_ja25_text
                );
                assert_eq!(
                    txt_ver, cold_ja25_text,
                    "Lossless prefix verification MUST match cold greedy decode bit-for-bit!"
                );

                let t_full = Instant::now();
                let txt_full = run_inference(&mut engine, &ja25_samples, &opts_ja, &|| false)
                    .expect("full verified 35s");
                let ms_full = t_full.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[METAL4 {label}] ja_35s->35s 100%_VERIFIED: {ms_full:.1} ms ({:.1}x RTF) exact_match={}",
                    (dur * 1000.0) / ms_full,
                    txt_full == cold_ja25_text
                );
                assert_eq!(txt_full, cold_ja25_text);
            }
        }
    }

    #[test]
    #[ignore]
    fn probe_cross_attn_alignment() {
        let part1 = decode_wav_to_f32(&std::fs::read("/tmp/probe_p1.wav").expect("p1")).unwrap();
        let part2 = decode_wav_to_f32(&std::fs::read("/tmp/probe_p2.wav").expect("p2")).unwrap();
        // Deterministic band-limited pink-ish cafe noise (RMS ~ 0.035 — well above normal VAD threshold!)
        let make_noise = |secs: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(secs * 16_000);
            let mut state: u64 = 0x1234_5678_9abc_def0;
            let mut lp = 0.0f32;
            for _ in 0..(secs * 16_000) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let w = (((state >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.08;
                lp = lp * 0.85 + w * 0.15;
                out.push(lp);
            }
            out
        };
        let noise_5s = make_noise(5);

        let mut speech_noise_speech = Vec::new();
        speech_noise_speech.extend_from_slice(&part1);
        speech_noise_speech.extend_from_slice(&noise_5s);
        speech_noise_speech.extend_from_slice(&part2);

        let mut speech_trailing_noise = Vec::new();
        speech_trailing_noise.extend_from_slice(&part1);
        speech_trailing_noise.extend_from_slice(&noise_5s);

        let p1_ms = (part1.len() as u64 * 1000) / 16_000;
        let p2_start_ms = ((part1.len() + noise_5s.len()) as u64 * 1000) / 16_000;
        println!("Part1: 0..{p1_ms}ms, Noise: {p1_ms}..{p2_start_ms}ms, Part2: {p2_start_ms}..{}ms", (speech_noise_speech.len() as u64 * 1000) / 16_000);

        let opts = TranscribeOptions {
            language: Some("ja".to_string()),
            output_mode: "clean".to_string(),
            is_provisional: true,
        };
        for (label, model_key) in [
            ("nano", "CohereLabs/cohere-transcribe-2.0-nano"),
            ("2b", "CohereLabs/cohere-transcribe-2.0"),
        ] {
            let cfg = AsrConfig {
                model: model_key.to_string(),
                ..AsrConfig::default()
            };
            let dir = asr_model_dir(&cfg);
            if !dir.join(OFFICIAL_COHERE_WEIGHTS_FILE).exists() {
                continue;
            }
            let mut engine = load_cohere_metal(&dir).expect("load");
            println!("\n=== {label} ===");

            engine.prefix_hint = None;
            let (txt_n, toks_n) =
                run_inference_with_timings(&mut engine, &noise_5s, &opts, &|| false).unwrap();
            println!("[pure 5s noise] text={txt_n:?} toks={}", toks_n.len());

            engine.prefix_hint = None;
            let (txt_tr, toks_tr) =
                run_inference_with_timings(&mut engine, &speech_trailing_noise, &opts, &|| false)
                    .unwrap();
            let last_ms_tr = toks_tr.last().map(|t| t.time_ms).unwrap_or(0);
            println!(
                "[speech + 5s trailing noise (total={}ms)] last_tok_ms={last_ms_tr}ms text={txt_tr:?}",
                (speech_trailing_noise.len() as u64 * 1000) / 16_000
            );

            engine.prefix_hint = None;
            let (txt_gap, toks_gap) =
                run_inference_with_timings(&mut engine, &speech_noise_speech, &opts, &|| false)
                    .unwrap();
            println!("[speech + 5s noise + speech] text={txt_gap:?}");
            for t in &toks_gap {
                print!("[{}@{}ms] ", t.text, t.time_ms);
            }
            println!();
        }
    }

    #[test]
    #[ignore]
    fn test_streaming_e2e_gpu() {
        use crate::asr::streaming::{AudioMutation, RollingAudioBuffer, StreamingSession};

        let make_noise = |secs: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(secs * 16_000);
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
            let mut lp = 0.0f32;
            for _ in 0..(secs * 16_000) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let w = (((state >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.08;
                lp = lp * 0.85 + w * 0.15;
                out.push(lp);
            }
            out
        };

        let p1 = decode_wav_to_f32(&std::fs::read("/tmp/probe_p1.wav").expect("p1")).unwrap();
        let p2 = decode_wav_to_f32(&std::fs::read("/tmp/probe_p2.wav").expect("p2")).unwrap();
        let long_ja = decode_wav_to_f32(&std::fs::read("/tmp/probe_long.wav").expect("long")).unwrap();

        let opts = TranscribeOptions {
            language: Some("ja".to_string()),
            output_mode: "clean".to_string(),
            is_provisional: true,
        };

        let run_stream_sim = |engine: &mut LoadedCohereMetal, name: &str, stream: &[f32]| -> (String, u64, usize, usize) {
            let mut buf = RollingAudioBuffer::new();
            let mut sess = StreamingSession::new(None, 35_000);
            let mut max_win_ms = 0u64;
            let mut commit_count = 0usize;
            let mut compact_count = 0usize;
            let mut latencies = Vec::new();
            engine.prefix_hint = None;

            for (tick, chunk) in stream.chunks(8_000).enumerate() {
                buf.push(chunk);
                if buf.duration_ms() < 400 {
                    continue;
                }
                let (rev, snap) = buf.snapshot();
                let win_ms = (snap.len() as u64 * 1000) / 16_000;
                max_win_ms = max_win_ms.max(win_ms);
                let t0 = Instant::now();
                let (text, tokens) =
                    run_inference_with_timings(engine, &snap, &opts, &|| false).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                latencies.push(ms);
                let res = TranscriptionResult {
                    text,
                    detected_language: Some("ja".into()),
                    tokens,
                };
                let upd = sess.on_live_result(&snap, &res);
                buf.mark_covered(rev, snap.len());
                if buf.apply_mutation(rev, &upd.mutation) {
                    engine.prefix_hint = None;
                    if let AudioMutation::DropFront { cut_samples } = upd.mutation {
                        if upd.newly_committed.is_some() {
                            commit_count += 1;
                            println!(
                                "  [{name} t={:.1}s] COMMIT ({:.1}ms, win={win_ms}ms->{}ms): {:?}",
                                (tick + 1) as f64 * 0.5,
                                ms,
                                buf.duration_ms(),
                                upd.newly_committed.as_deref().unwrap_or("")
                            );
                        } else {
                            compact_count += 1;
                            println!(
                                "  [{name} t={:.1}s] TRIM NOISE ({:.1}ms, cut={}ms, win->{}ms)",
                                (tick + 1) as f64 * 0.5,
                                ms,
                                (cut_samples as u64 * 1000) / 16_000,
                                buf.duration_ms()
                            );
                        }
                    }
                }
            }
            let tail = buf.take_all();
            let final_text = if tail.len() >= 1_600 {
                let (t, _) = run_inference_with_timings(engine, &tail, &opts, &|| false).unwrap();
                sess.finalize(Some(&t))
            } else {
                sess.finalize(None)
            };
            let avg_ms = latencies.iter().sum::<f64>() / latencies.len().max(1) as f64;
            println!(
                "  [{name} DONE] max_win={max_win_ms}ms commits={commit_count} compacts={compact_count} avg_tick={avg_ms:.1}ms\n  => {final_text}"
            );
            (final_text, max_win_ms, commit_count, compact_count)
        };

        // Build Scenario A: 4s loud cafe noise + ~35s multi-sentence speech (= 39s > 35s model limit!)
        let mut scen_a = make_noise(4);
        scen_a.extend_from_slice(&long_ja);

        // Build Scenario B: p1 (1.8s) + 8s loud cafe noise + p2 (2.3s) (= 12.1s)
        let mut scen_b = Vec::new();
        scen_b.extend_from_slice(&p1);
        scen_b.extend_from_slice(&make_noise(8));
        scen_b.extend_from_slice(&p2);

        for (label, model_key) in [
            ("nano", "CohereLabs/cohere-transcribe-2.0-nano"),
            ("2b", "CohereLabs/cohere-transcribe-2.0"),
        ] {
            let cfg = AsrConfig {
                model: model_key.to_string(),
                ..AsrConfig::default()
            };
            let dir = asr_model_dir(&cfg);
            if !dir.join(OFFICIAL_COHERE_WEIGHTS_FILE).exists() {
                continue;
            }
            let mut engine = load_cohere_metal(&dir).expect("load");
            println!("\n================ {label} ================");
            let (txt_a, max_a, commits_a, _) = run_stream_sim(&mut engine, "A:4sNoise+35sSpeech", &scen_a);
            assert!(max_a < 20_000, "{label} Scenario A active window stayed compact ({max_a}ms)");
            assert!(commits_a >= 2, "{label} Scenario A committed incrementally ({commits_a})");
            assert!(txt_a.contains("天気") && txt_a.contains("25秒") || txt_a.contains("二十五秒"));

            let (txt_b, max_b, _, compacts_b) = run_stream_sim(&mut engine, "B:MidSentence8sCafeNoise", &scen_b);
            assert!(compacts_b >= 1 || max_b < 8_000, "{label} Scenario B compacted/trimmed 8s noisy pause");
            assert!(txt_b.contains("会議") && (txt_b.contains("3時") || txt_b.contains("三時")));
        }
    }
}
