use crate::asr::{AsrProvider, ProviderHealth, TranscribeOptions, TranscriptionResult};
use crate::config::AsrConfig;
use crate::models::{asr_model_dir, is_asr_model_ready, OFFICIAL_COHERE_WEIGHTS_FILE};
use anyhow::{Context, Result};
use async_trait::async_trait;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{
    conv1d, conv2d, linear, linear_no_bias, ops, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig,
    Linear, Module, VarBuilder,
};
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;
use tracing::info;

const HOP_SIZE: usize = 160;
const WIN_SIZE: usize = 400;
const FFT_SIZE: usize = 512;
const PREEMPHASIS: f32 = 0.97;
const MAX_DECODE_STEPS: usize = 512;

#[derive(Debug, Clone, Deserialize)]
struct CohereV2Config {
    encoder_config: EncoderConfig,
    decoder_config: DecoderConfig,
    eos_token_id: u32,
}

#[derive(Debug, Clone, Deserialize)]
struct EncoderConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    conv_kernel_size: usize,
    subsampling_conv_channels: usize,
    num_mel_bins: usize,
    #[serde(default = "default_ff_scale")]
    feed_forward_residual_scale: f64,
}

fn default_ff_scale() -> f64 {
    0.5
}

#[derive(Debug, Clone, Deserialize)]
struct DecoderConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    encoder_hidden_size: usize,
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> candle_core::Result<Self> {
        let weight = vb.get(size, "weight")?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.recip()?.sqrt()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?.to_dtype(x.dtype())?;
        normed.broadcast_mul(&self.weight)
    }
}

struct SwiGlu {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGlu {
    fn load(
        hidden: usize,
        intermediate: usize,
        bias: bool,
        vb: VarBuilder,
    ) -> candle_core::Result<Self> {
        let (gate_proj, up_proj, down_proj) = if bias {
            (
                linear(hidden, intermediate, vb.pp("gate_proj"))?,
                linear(hidden, intermediate, vb.pp("up_proj"))?,
                linear(intermediate, hidden, vb.pp("down_proj"))?,
            )
        } else {
            (
                linear_no_bias(hidden, intermediate, vb.pp("gate_proj"))?,
                linear_no_bias(hidden, intermediate, vb.pp("up_proj"))?,
                linear_no_bias(intermediate, hidden, vb.pp("down_proj"))?,
            )
        };
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let gate = ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Fast vectorized depthwise 2D convolution (`groups = C`, `kernel = 3x3`, `stride = 2`, `padding = 1`).
/// Avoids Candle's per-group loop (256 separate Metal kernel launches per layer).
struct DepthwiseConv2d3x3S2 {
    w_taps: Vec<Tensor>, // 9 tensors of shape [1, C, 1, 1] in row-major (kh * 3 + kw)
    bias: Tensor,        // [1, C, 1, 1]
}

impl DepthwiseConv2d3x3S2 {
    fn load(channels: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let w = vb.get((channels, 1, 3, 3), "weight")?;
        let bias = vb.get(channels, "bias")?.reshape((1, channels, 1, 1))?;
        let mut w_taps = Vec::with_capacity(9);
        for kh in 0..3 {
            for kw in 0..3 {
                let tap = w
                    .i((.., 0, kh, kw))?
                    .contiguous()?
                    .reshape((1, channels, 1, 1))?;
                w_taps.push(tap);
            }
        }
        Ok(Self { w_taps, bias })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let h_out = (h + 1) / 2;
        let w_out = (w + 1) / 2;
        let dev = x.device();
        let xp = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?;

        let iw_indices: Vec<Tensor> = (0..3)
            .map(|kw| {
                let idx: Vec<u32> = (0..w_out).map(|j| (kw + j * 2) as u32).collect();
                Tensor::from_vec(idx, w_out, dev)
            })
            .collect::<candle_core::Result<_>>()?;

        let mut acc: Option<Tensor> = None;
        for kh in 0..3 {
            let ih: Vec<u32> = (0..h_out).map(|i| (kh + i * 2) as u32).collect();
            let ih_t = Tensor::from_vec(ih, h_out, dev)?;
            let xp_h = xp.index_select(&ih_t, 2)?;
            for kw in 0..3 {
                let patch = xp_h.index_select(&iw_indices[kw], 3)?.contiguous()?;
                let term = patch.broadcast_mul(&self.w_taps[kh * 3 + kw])?;
                acc = Some(match acc {
                    Some(prev) => (prev + term)?,
                    None => term,
                });
            }
        }
        acc.unwrap().broadcast_add(&self.bias)
    }
}

/// Fast vectorized depthwise 1D convolution (`groups = C`, `stride = 1`, same padding).
/// Avoids Candle's per-group loop (768 separate Metal kernel launches × 24 layers = 18,432 launches).
struct DepthwiseConv1d {
    w_taps: Vec<Tensor>, // K tensors of shape [1, C, 1]
    bias: Tensor,        // [1, C, 1]
    pad: usize,
}

impl DepthwiseConv1d {
    fn load(channels: usize, kernel_size: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let w = vb.get((channels, 1, kernel_size), "weight")?;
        let bias = vb.get(channels, "bias")?.reshape((1, channels, 1))?;
        let mut w_taps = Vec::with_capacity(kernel_size);
        for k in 0..kernel_size {
            let tap = w
                .i((.., 0, k))?
                .contiguous()?
                .reshape((1, channels, 1))?;
            w_taps.push(tap);
        }
        Ok(Self {
            w_taps,
            bias,
            pad: (kernel_size - 1) / 2,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let t = x.dim(2)?;
        let xp = x.pad_with_zeros(2, self.pad, self.pad)?;
        let mut acc = xp
            .narrow(2, 0, t)?
            .contiguous()?
            .broadcast_mul(&self.w_taps[0])?;
        for (k, tap) in self.w_taps.iter().enumerate().skip(1) {
            let term = xp.narrow(2, k, t)?.contiguous()?.broadcast_mul(tap)?;
            acc = (acc + term)?;
        }
        acc.broadcast_add(&self.bias)
    }
}

struct PreEncode {
    conv0: Conv2d,
    conv2: DepthwiseConv2d3x3S2,
    conv3: Conv2d,
    conv5: DepthwiseConv2d3x3S2,
    conv6: Conv2d,
    out: Linear,
}

impl PreEncode {
    fn load(cfg: &EncoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let c = cfg.subsampling_conv_channels;
        let cvb = vb.pp("conv");
        let conv0 = conv2d(
            1,
            c,
            3,
            Conv2dConfig {
                padding: 1,
                stride: 2,
                ..Default::default()
            },
            cvb.pp("0"),
        )?;
        let conv2 = DepthwiseConv2d3x3S2::load(c, cvb.pp("2"))?;
        let conv3 = conv2d(c, c, 1, Conv2dConfig::default(), cvb.pp("3"))?;
        let conv5 = DepthwiseConv2d3x3S2::load(c, cvb.pp("5"))?;
        let conv6 = conv2d(c, c, 1, Conv2dConfig::default(), cvb.pp("6"))?;
        let out_freq = cfg.num_mel_bins / 8;
        let out = linear(c * out_freq, cfg.hidden_size, vb.pp("out"))?;
        Ok(Self {
            conv0,
            conv2,
            conv3,
            conv5,
            conv6,
            out,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        // x: [B, T, M=128] -> [B, 1, T, M]
        let h = x.unsqueeze(1)?;
        let h = ops::silu(&self.conv0.forward(&h)?)?;
        let h = self.conv2.forward(&h)?;
        let h = ops::silu(&self.conv3.forward(&h)?)?;
        let h = self.conv5.forward(&h)?;
        let h = ops::silu(&self.conv6.forward(&h)?)?;
        // [B, C=256, T', F'=16] -> [B, T', C*F'=4096]
        let (b, c, t, f) = h.dims4()?;
        let h = h.transpose(1, 2)?.contiguous()?.reshape((b, t, c * f))?;
        self.out.forward(&h)
    }
}

struct EncoderSelfAttn {
    linear_q: Linear,
    linear_k: Linear,
    linear_v: Linear,
    linear_out: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl EncoderSelfAttn {
    fn load(cfg: &EncoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let head_dim = h / num_heads;
        Ok(Self {
            linear_q: linear_no_bias(h, h, vb.pp("linear_q"))?,
            linear_k: linear_no_bias(h, h, vb.pp("linear_k"))?,
            linear_v: linear_no_bias(h, h, vb.pp("linear_v"))?,
            linear_out: linear(h, h, vb.pp("linear_out"))?,
            q_norm: RmsNorm::load(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::load(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.linear_q.forward(x)?.reshape((b, t, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.linear_k.forward(x)?.reshape((b, t, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .linear_v
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_rope(&q, cos, sin)?;
        let k = apply_rope(&k, cos, sin)?;

        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        let attn = ops::softmax_last_dim(&attn)?;
        let out = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.num_heads * self.head_dim))?;
        self.linear_out.forward(&out)
    }
}

struct EncoderConvModule {
    pointwise_conv1: Conv1d,
    depthwise_conv: DepthwiseConv1d,
    bn_scale: Tensor,
    bn_shift: Tensor,
    pointwise_conv2: Conv1d,
}

impl EncoderConvModule {
    fn load(cfg: &EncoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let c = cfg.hidden_size;
        let k = cfg.conv_kernel_size;

        let pointwise_conv1 = conv1d(c, 2 * c, 1, Conv1dConfig::default(), vb.pp("pointwise_conv1"))?;
        let depthwise_conv = DepthwiseConv1d::load(c, k, vb.pp("depthwise_conv"))?;

        // Pre-fold eval-mode BatchNorm1d: y = x * bn_scale + bn_shift
        let bn_vb = vb.pp("batch_norm");
        let weight = bn_vb.get(c, "weight")?.to_dtype(DType::F32)?;
        let bias = bn_vb.get(c, "bias")?.to_dtype(DType::F32)?;
        let mean = bn_vb.get(c, "running_mean")?.to_dtype(DType::F32)?;
        let var = bn_vb.get(c, "running_var")?.to_dtype(DType::F32)?;
        let inv_std = (var + 1e-5_f64)?.sqrt()?.recip()?;
        let bn_scale = (&weight * &inv_std)?.reshape((1, c, 1))?;
        let bn_shift = (&bias - (&mean * &bn_scale.reshape(c)?)?)?.reshape((1, c, 1))?;

        let pointwise_conv2 = conv1d(c, c, 1, Conv1dConfig::default(), vb.pp("pointwise_conv2"))?;

        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            bn_scale,
            bn_shift,
            pointwise_conv2,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        // [B, T, C] -> [B, C, T]
        let h = x.transpose(1, 2)?.contiguous()?;
        let h = self.pointwise_conv1.forward(&h)?;
        // GLU along channel dim (dim 1)
        let chunks = h.chunk(2, 1)?;
        let h = (chunks[0].contiguous()? * ops::sigmoid(&chunks[1].contiguous()?)?)?.contiguous()?;
        let h = self.depthwise_conv.forward(&h)?;
        let h = h
            .broadcast_mul(&self.bn_scale)?
            .broadcast_add(&self.bn_shift)?;
        let h = ops::silu(&h)?;
        let h = self.pointwise_conv2.forward(&h)?;
        h.transpose(1, 2)?.contiguous()
    }
}

struct EncoderBlock {
    norm_ff1: RmsNorm,
    ff1: SwiGlu,
    norm_self_att: RmsNorm,
    self_attn: EncoderSelfAttn,
    norm_conv: RmsNorm,
    conv: EncoderConvModule,
    norm_ff2: RmsNorm,
    ff2: SwiGlu,
    ff_scale: f64,
}

impl EncoderBlock {
    fn load(cfg: &EncoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            norm_ff1: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm_feed_forward1"))?,
            ff1: SwiGlu::load(cfg.hidden_size, cfg.intermediate_size, true, vb.pp("feed_forward1"))?,
            norm_self_att: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm_self_att"))?,
            self_attn: EncoderSelfAttn::load(cfg, vb.pp("self_attn"))?,
            norm_conv: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm_conv"))?,
            conv: EncoderConvModule::load(cfg, vb.pp("conv"))?,
            norm_ff2: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm_feed_forward2"))?,
            ff2: SwiGlu::load(cfg.hidden_size, cfg.intermediate_size, true, vb.pp("feed_forward2"))?,
            ff_scale: cfg.feed_forward_residual_scale,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.ff1.forward(&self.norm_ff1.forward(x)?)?;
        let x = (x + (h * self.ff_scale)?)?;

        let h = self.self_attn.forward(&self.norm_self_att.forward(&x)?, cos, sin)?;
        let x = (x + h)?;

        let h = self.conv.forward(&self.norm_conv.forward(&x)?)?;
        let x = (x + h)?;

        let h = self.ff2.forward(&self.norm_ff2.forward(&x)?)?;
        x + (h * self.ff_scale)?
    }
}

struct CohereEncoder {
    pre_encode: PreEncode,
    layers: Vec<EncoderBlock>,
    final_norm: RmsNorm,
    head_dim: usize,
}

impl CohereEncoder {
    fn load(cfg: &EncoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let pre_encode = PreEncode::load(cfg, vb.pp("pre_encode"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(EncoderBlock::load(cfg, vb.pp(format!("layers.{i}")))?);
        }
        let final_norm = RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("final_norm"))?;
        Ok(Self {
            pre_encode,
            layers,
            final_norm,
            head_dim: cfg.hidden_size / cfg.num_attention_heads,
        })
    }

    fn forward(&self, features: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = self.pre_encode.forward(features)?;
        let seq_len = h.dim(1)?;
        let (cos, sin) = compute_rope(0, seq_len, self.head_dim, 10000.0, h.device())?;
        for layer in &self.layers {
            h = layer.forward(&h, &cos, &sin)?;
        }
        self.final_norm.forward(&h)
    }
}

struct DecoderSelfAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl DecoderSelfAttn {
    fn load(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        Ok(Self {
            q_proj: linear_no_bias(h, q_out, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_out, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_out, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_out, h, vb.pp("o_proj"))?,
            q_norm: RmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f64).powf(-0.5),
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        kv_cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, t, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, t, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_rope(&q, cos, sin)?;
        let k = apply_rope(&k, cos, sin)?;

        let (k, v) = match kv_cache.take() {
            Some((prev_k, prev_v)) => (
                Tensor::cat(&[&prev_k, &k], 2)?,
                Tensor::cat(&[&prev_v, &v], 2)?,
            ),
            None => (k, v),
        };
        *kv_cache = Some((k.clone(), v.clone()));

        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(k, n_rep)?;
        let v = repeat_kv(v, n_rep)?;

        let mut attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if t > 1 {
            // Causal mask for multi-token prompt prefill
            let kv_len = k.dim(2)?;
            let mask = build_causal_mask(t, kv_len, x.device())?;
            attn = attn.broadcast_add(&mask)?;
        }
        let attn = ops::softmax_last_dim(&attn)?;
        let out = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct DecoderCrossAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl DecoderCrossAttn {
    fn load(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let proj = cfg.num_attention_heads * cfg.head_dim;
        Ok(Self {
            q_proj: linear_no_bias(h, proj, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, proj, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, proj, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(proj, h, vb.pp("o_proj"))?,
            q_norm: RmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::load(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f64).powf(-0.5),
        })
    }

    fn compute_kv(&self, enc: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, s, _) = enc.dims3()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(enc)?.reshape((b, s, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(enc)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((k, v))
    }

    fn forward(&self, x: &Tensor, cross_kv: &(Tensor, Tensor)) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, t, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let (ref k, ref v) = *cross_kv;
        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        let attn = ops::softmax_last_dim(&attn)?;
        let out = attn
            .matmul(v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct DecoderLayer {
    self_norm: RmsNorm,
    self_attn: DecoderSelfAttn,
    cross_norm: RmsNorm,
    cross_attn: DecoderCrossAttn,
    ffn_norm: RmsNorm,
    ffn: SwiGlu,
}

impl DecoderLayer {
    fn load(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            self_norm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("self_norm"))?,
            self_attn: DecoderSelfAttn::load(cfg, vb.pp("self_attention"))?,
            cross_norm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("cross_norm"))?,
            cross_attn: DecoderCrossAttn::load(cfg, vb.pp("cross_attention"))?,
            ffn_norm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("ffn_norm"))?,
            ffn: SwiGlu::load(cfg.hidden_size, cfg.intermediate_size, false, vb.pp("ffn"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        self_kv: &mut Option<(Tensor, Tensor)>,
        cross_kv: &(Tensor, Tensor),
    ) -> candle_core::Result<Tensor> {
        let h = self
            .self_attn
            .forward(&self.self_norm.forward(x)?, cos, sin, self_kv)?;
        let x = (x + h)?;

        let h = self
            .cross_attn
            .forward(&self.cross_norm.forward(&x)?, cross_kv)?;
        let x = (x + h)?;

        let h = self.ffn.forward(&self.ffn_norm.forward(&x)?)?;
        x + h
    }
}

struct CohereDecoder {
    token_embedding: Tensor,   // [vocab_size, hidden_size]
    token_embedding_t: Tensor, // [hidden_size, vocab_size] contiguous for tied lm_head matmul
    encoder_bridge: Linear,
    layers: Vec<DecoderLayer>,
    final_norm: RmsNorm,
    head_dim: usize,
}

impl CohereDecoder {
    fn load(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let token_embedding = vb
            .pp("embedding.token_embedding")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let token_embedding_t = token_embedding.t()?.contiguous()?;
        let encoder_bridge = linear_no_bias(
            cfg.encoder_hidden_size,
            cfg.hidden_size,
            vb.pp("encoder_bridge"),
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(cfg, vb.pp(format!("layers.{i}")))?);
        }
        let final_norm = RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("final_norm"))?;
        Ok(Self {
            token_embedding,
            token_embedding_t,
            encoder_bridge,
            layers,
            final_norm,
            head_dim: cfg.head_dim,
        })
    }

    fn prepare_cross_kv(&self, enc_hidden: &Tensor) -> candle_core::Result<Vec<(Tensor, Tensor)>> {
        let projected = self.encoder_bridge.forward(enc_hidden)?;
        self.layers
            .iter()
            .map(|l| l.cross_attn.compute_kv(&projected))
            .collect()
    }

    fn step(
        &self,
        token_ids: &[u32],
        offset: usize,
        self_caches: &mut [Option<(Tensor, Tensor)>],
        cross_kvs: &[(Tensor, Tensor)],
        device: &Device,
    ) -> candle_core::Result<u32> {
        let seq_len = token_ids.len();
        let idx = Tensor::new(token_ids, device)?;
        let mut h = self.token_embedding.index_select(&idx, 0)?.unsqueeze(0)?;
        let (cos, sin) = compute_rope(offset, seq_len, self.head_dim, 10000.0, device)?;

        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &cos, &sin, &mut self_caches[i], &cross_kvs[i])?;
        }
        let h = self.final_norm.forward(&h)?;
        // Take last token hidden state [1, hidden] -> logits [vocab]
        let last = h.i((0, seq_len - 1))?.unsqueeze(0)?.contiguous()?;
        let logits = last.matmul(&self.token_embedding_t)?.squeeze(0)?;
        let next_tok = logits.argmax(0)?.to_scalar::<u32>()?;
        Ok(next_tok)
    }
}

struct FrontendTables {
    window: Vec<f32>,     // 400
    mel_matrix_t: Tensor, // [257, 128] contiguous on device for fast matmul
}

struct LoadedCohereMetal {
    device: Device,
    eos_token_id: u32,
    frontend: FrontendTables,
    tokenizer: Tokenizer,
    encoder: CohereEncoder,
    decoder: CohereDecoder,
}

/// Embedded pure-Rust Candle (Apple Silicon Metal) provider for official
/// `CohereLabs/cohere-transcribe-2.0-nano` (`model.safetensors`).
pub struct EmbeddedCohereAsrProvider {
    cfg: AsrConfig,
    model_dir: PathBuf,
    loaded: Arc<Mutex<Option<LoadedCohereMetal>>>,
}

impl EmbeddedCohereAsrProvider {
    pub fn new(cfg: &AsrConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            model_dir: asr_model_dir(cfg),
            loaded: Arc::new(Mutex::new(None)),
        }
    }
}

#[async_trait]
impl AsrProvider for EmbeddedCohereAsrProvider {
    fn id(&self) -> &str {
        "embedded_cohere_nano"
    }

    fn display_name(&self) -> &str {
        "Cohere Transcribe 2 Nano (Official / Metal)"
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn health_check(&self) -> ProviderHealth {
        let downloaded = is_asr_model_ready(&self.cfg);
        let loaded = self.loaded.lock().map(|g| g.is_some()).unwrap_or(false);
        ProviderHealth {
            ready: downloaded,
            provider: self.display_name().to_string(),
            model: self.cfg.model.clone(),
            detail: if loaded {
                "Loaded on Metal GPU".to_string()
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

        tokio::task::spawn_blocking(move || {
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("ASR engine lock poisoned"))?;
            if guard.is_none() {
                anyhow::ensure!(
                    is_asr_model_ready(&cfg),
                    "Cohere Transcribe 2 Nano 公式モデルが未ダウンロードです。"
                );
                *guard = Some(load_cohere_metal(&dir)?);
            }
            let engine = guard.as_ref().unwrap();
            let text = run_inference(engine, &samples_owned, &opts_owned)?;
            Ok(TranscriptionResult {
                text,
                detected_language: opts_owned.language.clone(),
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

fn select_device() -> Device {
    match std::panic::catch_unwind(|| Device::new_metal(0)) {
        Ok(Ok(dev)) => dev,
        _ => Device::Cpu,
    }
}

fn load_cohere_metal(dir: &Path) -> Result<LoadedCohereMetal> {
    let device = select_device();
    info!(dir = %dir.display(), ?device, "Loading official Cohere Transcribe 2 Nano safetensors");

    let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
        .context("Missing config.json in Cohere model dir")?;
    let cfg: CohereV2Config = serde_json::from_str(&cfg_raw).context("Invalid config.json")?;

    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {e}"))?;

    let weights_path = dir.join(OFFICIAL_COHERE_WEIGHTS_FILE);
    // Load weights into F32 on Metal for exact rms_norm_eps (2.44e-10) and full kernel coverage
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)? };

    // Extract official Hann window [400] and mel filterbank [1, 128, 257] directly from safetensors
    let window = vb
        .get(WIN_SIZE, "preprocessor.featurizer.window")?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;
    let mel_matrix_t = vb
        .get(
            (1, cfg.encoder_config.num_mel_bins, FFT_SIZE / 2 + 1),
            "preprocessor.featurizer.fb",
        )?
        .squeeze(0)?
        .t()?
        .contiguous()?;

    let encoder = CohereEncoder::load(&cfg.encoder_config, vb.pp("encoder"))?;
    let decoder = CohereDecoder::load(&cfg.decoder_config, vb.pp("transf_decoder._decoder"))?;

    info!("Official Cohere Transcribe 2 Nano loaded cleanly");

    Ok(LoadedCohereMetal {
        device,
        eos_token_id: cfg.eos_token_id,
        frontend: FrontendTables {
            window,
            mel_matrix_t,
        },
        tokenizer,
        encoder,
        decoder,
    })
}

fn run_inference(
    engine: &LoadedCohereMetal,
    samples: &[f32],
    opts: &TranscribeOptions,
) -> Result<String> {
    if samples.len() < HOP_SIZE * 2 {
        return Ok(String::new());
    }

    let (feat_vec, total_frames) =
        extract_log_mel_features(samples, &engine.frontend, &engine.device)?;
    let features = Tensor::from_vec(feat_vec, (1, total_frames, 128), &engine.device)?;

    // 1. Run 24-layer FastConformer encoder
    let enc_hidden = engine.encoder.forward(&features)?;

    // 2. Project encoder output & precompute cross-attention KV for all 4 decoder layers
    let cross_kvs = engine.decoder.prepare_cross_kv(&enc_hidden)?;

    // 3. Build official CohereAsrV2 prompt token IDs from tokenizer.json
    let prompt_ids = build_prompt_ids(&engine.tokenizer, opts)?;

    // 4. Prefill prompt tokens in one pass + greedy decode loop
    let mut self_caches: Vec<Option<(Tensor, Tensor)>> = vec![None; engine.decoder.layers.len()];
    let mut offset = 0usize;
    let mut next_tok = engine.decoder.step(
        &prompt_ids,
        offset,
        &mut self_caches,
        &cross_kvs,
        &engine.device,
    )?;
    offset += prompt_ids.len();

    let max_new = MAX_DECODE_STEPS.saturating_sub(prompt_ids.len());
    let mut generated: Vec<u32> = Vec::new();
    for _ in 0..max_new {
        if next_tok == engine.eos_token_id {
            break;
        }
        generated.push(next_tok);
        next_tok = engine.decoder.step(
            &[next_tok],
            offset,
            &mut self_caches,
            &cross_kvs,
            &engine.device,
        )?;
        offset += 1;
    }

    let decoded = engine
        .tokenizer
        .decode(&generated, true)
        .map_err(|e| anyhow::anyhow!("Tokenizer decode failed: {e}"))?;
    Ok(decoded.trim().to_string())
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

fn extract_log_mel_features(
    samples: &[f32],
    frontend: &FrontendTables,
    device: &Device,
) -> candle_core::Result<(Vec<f32>, usize)> {
    let n = samples.len();
    let n_bins = FFT_SIZE / 2 + 1; // 257
    let n_mels = 128usize;
    let valid_frames = n / HOP_SIZE;
    let total_frames = valid_frames + 1;

    if valid_frames == 0 {
        return Ok((vec![0.0; n_mels], 1));
    }

    let mut pre = Vec::with_capacity(n);
    pre.push(samples[0]);
    for t in 1..n {
        pre.push(samples[t] - PREEMPHASIS * samples[t - 1]);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let pad_left = (FFT_SIZE - WIN_SIZE) / 2; // 56
    let half_win = (WIN_SIZE / 2) as isize; // 200
    let eps_log = 2.0_f32.powi(-24);

    let mut power_all = vec![0.0_f32; valid_frames * n_bins];
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];

    for f in 0..valid_frames {
        let center = (f * HOP_SIZE) as isize;
        fft_buf.fill(Complex::new(0.0, 0.0));

        for k in 0..WIN_SIZE {
            let src_idx = center - half_win + k as isize;
            if src_idx >= 0 && (src_idx as usize) < n {
                fft_buf[pad_left + k].re = pre[src_idx as usize] * frontend.window[k];
            }
        }

        fft.process(&mut fft_buf);

        let dst = &mut power_all[f * n_bins..(f + 1) * n_bins];
        for b in 0..n_bins {
            let c = fft_buf[b];
            dst[b] = c.re * c.re + c.im * c.im;
        }
    }

    // Project [valid_frames, 257] x [257, 128] on Metal GPU for <1ms Mel filterbank
    let power_t = Tensor::from_vec(power_all, (valid_frames, n_bins), device)?;
    let mel_energies = power_t
        .matmul(&frontend.mel_matrix_t)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let mut features = vec![0.0_f32; total_frames * n_mels];
    for i in 0..(valid_frames * n_mels) {
        features[i] = (mel_energies[i] + eps_log).ln();
    }

    let vf_f64 = valid_frames as f64;
    for m in 0..n_mels {
        let mut sum = 0.0_f64;
        for f in 0..valid_frames {
            sum += features[f * n_mels + m] as f64;
        }
        let mean = sum / vf_f64;

        let std = if valid_frames > 1 {
            let mut var_sum = 0.0_f64;
            for f in 0..valid_frames {
                let d = features[f * n_mels + m] as f64 - mean;
                var_sum += d * d;
            }
            (var_sum / (vf_f64 - 1.0)).sqrt()
        } else {
            0.0
        };

        let denom = (std + 1e-5) as f32;
        let mean_f32 = mean as f32;
        for f in 0..valid_frames {
            let idx = f * n_mels + m;
            features[idx] = (features[idx] - mean_f32) / denom;
        }
    }

    Ok((features, total_frames))
}

fn compute_rope(
    offset: usize,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos_vec = Vec::with_capacity(seq_len * head_dim);
    let mut sin_vec = Vec::with_capacity(seq_len * head_dim);

    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();

    for pos in offset..(offset + seq_len) {
        let p = pos as f64;
        let mut row_cos = Vec::with_capacity(head_dim);
        let mut row_sin = Vec::with_capacity(head_dim);
        for &f in &inv_freq {
            row_cos.push((p * f).cos() as f32);
            row_sin.push((p * f).sin() as f32);
        }
        // emb = cat(freqs, freqs) -> duplicate halves
        cos_vec.extend_from_slice(&row_cos);
        cos_vec.extend_from_slice(&row_cos);
        sin_vec.extend_from_slice(&row_sin);
        sin_vec.extend_from_slice(&row_sin);
    }

    let cos = Tensor::from_vec(cos_vec, (1, 1, seq_len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_vec, (1, 1, seq_len, head_dim), device)?;
    Ok((cos, sin))
}

fn rotate_half(x: &Tensor) -> candle_core::Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?.contiguous()?;
    let x2 = x.narrow(D::Minus1, half, half)?.contiguous()?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let x = x.contiguous()?;
    let rotated = rotate_half(&x)?;
    (x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?.contiguous()
}

fn repeat_kv(x: Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, s, d))?
        .contiguous()?
        .reshape((b, n_kv * n_rep, s, d))
}

fn build_causal_mask(q_len: usize, kv_len: usize, device: &Device) -> candle_core::Result<Tensor> {
    let past = kv_len.saturating_sub(q_len);
    let mut data = vec![0.0_f32; q_len * kv_len];
    for i in 0..q_len {
        for j in (past + i + 1)..kv_len {
            data[i * kv_len + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, kv_len), device)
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

    #[test]
    fn metal_supports_grouped_conv2d_and_conv1d() {
        let device = select_device();
        println!("Testing CohereAsrV2 grouped conv on device: {device:?}");
        // Test depthwise Conv2d (groups=256) matching PreEncode
        let x2 = Tensor::zeros((1, 256, 8, 8), DType::F32, &device).unwrap();
        let w2 = Tensor::zeros((256, 1, 3, 3), DType::F32, &device).unwrap();
        let b2 = Tensor::zeros(256, DType::F32, &device).unwrap();
        let c2 = Conv2d::new(
            w2,
            Some(b2),
            Conv2dConfig {
                padding: 1,
                stride: 2,
                groups: 256,
                ..Default::default()
            },
        );
        let y2 = c2.forward(&x2).unwrap();
        assert_eq!(y2.dims(), &[1, 256, 4, 4]);

        // Test depthwise Conv1d (groups=768) matching Conformer ConvModule
        let x1 = Tensor::zeros((1, 768, 12), DType::F32, &device).unwrap();
        let w1 = Tensor::zeros((768, 1, 9), DType::F32, &device).unwrap();
        let b1 = Tensor::zeros(768, DType::F32, &device).unwrap();
        let c1 = Conv1d::new(
            w1,
            Some(b1),
            Conv1dConfig {
                padding: 4,
                groups: 768,
                ..Default::default()
            },
        );
        let y1 = c1.forward(&x1).unwrap();
        assert_eq!(y1.dims(), &[1, 768, 12]);

        // Verify RoPE + GQA repeat_kv + causal mask + softmax + tied matmul on Metal
        let (cos, sin) = compute_rope(0, 6, 128, 10000.0, &device).unwrap();
        let q = Tensor::zeros((1, 8, 6, 128), DType::F32, &device).unwrap();
        let k = Tensor::zeros((1, 4, 6, 128), DType::F32, &device).unwrap();
        let q = apply_rope(&q, &cos, &sin).unwrap();
        let k = repeat_kv(apply_rope(&k, &cos, &sin).unwrap(), 2).unwrap();
        let mask = build_causal_mask(6, 6, &device).unwrap();
        let attn = q
            .matmul(&k.transpose(2, 3).unwrap().contiguous().unwrap())
            .unwrap()
            .broadcast_add(&mask)
            .unwrap();
        let probs = ops::softmax_last_dim(&attn).unwrap();
        assert_eq!(probs.dims(), &[1, 8, 6, 6]);
    }
}
