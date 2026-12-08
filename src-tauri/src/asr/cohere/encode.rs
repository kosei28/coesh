//! Encoder Metal 4 command encoding: FFT mel frontend, conv subsampler,
//! Conformer stack, and concurrent cross-attention KV projection.

use super::decode::encode_embed_range_norm0;
use super::engine::{
    GemmParams, GemmTileSet, Int8MatOffsets, LOG_EPS, CohereEngine, MelParams, NORM_EPS,
    NormParams, PREEMPHASIS, QkNormRopeParams,
};
use crate::metal::{MetalBuffer, MetalCommandBuffer, MetalComputeEncoder, MetalPipeline};
use anyhow::Result;

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gemm_i8(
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

#[allow(clippy::too_many_arguments)]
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
pub(crate) fn encode_encoder_pass(
    e: &CohereEngine,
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

        enc.set_pipeline(&e.pipes.mel_stats);
        enc.set_buffer(&e.mel_buf, 0, 0);
        enc.set_buffer(&e.mel_stats_buf, 0, 1);
        let t_i32 = valid_frames as i32;
        enc.set_bytes(&t_i32, 2);
        enc.set_bytes(&NORM_EPS, 3);
        enc.dispatch_threadgroups((128, 1, 1), (256, 1, 1));

        // Subsampler buffer aliasing:
        // pool_a = sub0 | sub1p | sub2p | qkv, pool_b = sub1 | sub2 | h | g, pool_c = xn | ah | g2 | enc
        enc.set_pipeline(&e.pipes.sub_conv0);
        enc.set_buffer(&e.mel_buf, 0, 0);
        enc.set_buffer(wb, off.sub_conv0_w, 1);
        enc.set_buffer(wb, off.sub_conv0_b, 2);
        enc.set_buffer(&e.pool_a, 0, 3);
        let d2: [i32; 2] = [valid_frames as i32, t1 as i32];
        enc.set_bytes(&d2, 4);
        enc.set_buffer(&e.mel_stats_buf, 0, 5);
        enc.dispatch_threadgroups((64, t1, 1), (256, 1, 1));

        enc.set_pipeline(&e.pipes.sub_dw);
        enc.set_buffer(&e.pool_a, 0, 0);
        enc.set_buffer(wb, off.sub_dw1_w, 1);
        enc.set_buffer(wb, off.sub_dw1_b, 2);
        enc.set_buffer(&e.pool_b, 0, 3);
        let d3_1: [i32; 4] = [t1 as i32, t2 as i32, 64, 0];
        enc.set_bytes(&d3_1, 4);
        enc.dispatch_threads((256, 32, t2), (256, 1, 1));

        encode_gemm_i8(
            &e.pipes.gemm_silu,
            wb,
            &enc,
            &e.pool_b,
            0,
            off.sub_pw1,
            &e.pool_a,
            0,
            t2 * 32,
            256,
            256,
            false,
            true,
            1.0,
        );

        enc.set_pipeline(&e.pipes.sub_dw);
        enc.set_buffer(&e.pool_a, 0, 0);
        enc.set_buffer(wb, off.sub_dw2_w, 1);
        enc.set_buffer(wb, off.sub_dw2_b, 2);
        enc.set_buffer(&e.pool_b, 0, 3);
        let d3_2: [i32; 4] = [t2 as i32, t3 as i32, 32, 0];
        enc.set_bytes(&d3_2, 4);
        enc.dispatch_threads((256, 16, t3), (256, 1, 1));

        encode_gemm_i8(
            &e.pipes.gemm_silu,
            wb,
            &enc,
            &e.pool_b,
            0,
            off.sub_pw2,
            &e.pool_a,
            0,
            t3 * 16,
            256,
            256,
            false,
            true,
            1.0,
        );

        encode_gemm_i8(
            &e.pipes.gemm_float,
            wb,
            &enc,
            &e.pool_a,
            0,
            off.sub_out,
            &e.x_buf,
            0,
            t3,
            d,
            4096,
            false,
            true,
            1.0,
        );

        let t3_i32 = t3 as i32;
        let td_dw: [i32; 2] = [t3 as i32, d as i32];
        for layer in &off.enc_layers {
            encode_rmsnorm(
                &e.pipes.rmsnorm_vec4,
                wb,
                &enc,
                &e.x_buf,
                layer.norm_ff1,
                &e.pool_c,
                t3,
                d,
                enc_eps,
            );
            encode_gemm_i8(
                &e.pipes.gemm_swiglu,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.ff1_gu,
                &e.pool_b,
                0,
                t3,
                f,
                d,
                true,
                true,
                1.0,
            );
            encode_gemm_i8(
                &e.pipes.gemm_residual,
                wb,
                &enc,
                &e.pool_b,
                0,
                layer.ff1_down,
                &e.x_buf,
                0,
                t3,
                d,
                f,
                false,
                true,
                ff_scale,
            );

            encode_rmsnorm(
                &e.pipes.rmsnorm_vec4,
                wb,
                &enc,
                &e.x_buf,
                layer.norm_attn,
                &e.pool_c,
                t3,
                d,
                enc_eps,
            );
            encode_gemm_i8(
                &e.pipes.gemm_store_nobias,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.attn_qkv,
                &e.pool_a,
                0,
                t3,
                3 * d,
                d,
                false,
                false,
                1.0,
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
                &e.pipes.gemm_residual,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.attn_o,
                &e.x_buf,
                0,
                t3,
                d,
                d,
                false,
                true,
                1.0,
            );

            encode_rmsnorm(
                &e.pipes.rmsnorm_vec4,
                wb,
                &enc,
                &e.x_buf,
                layer.norm_conv,
                &e.pool_c,
                t3,
                d,
                enc_eps,
            );
            encode_gemm_i8(
                &e.pipes.gemm_glu,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.conv_pw1,
                &e.pool_b,
                0,
                t3,
                d,
                d,
                true,
                true,
                1.0,
            );

            enc.set_pipeline(&e.pipes.dwconv_silu);
            enc.set_buffer(&e.pool_b, 0, 0);
            enc.set_buffer(wb, layer.conv_dw_w, 1);
            enc.set_buffer(wb, layer.conv_dw_b, 2);
            enc.set_buffer(&e.pool_c, 0, 3);
            enc.set_bytes(&td_dw, 4);
            enc.dispatch_threads((d, t3.div_ceil(4), 1), (256, 1, 1));

            encode_gemm_i8(
                &e.pipes.gemm_residual,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.conv_pw2,
                &e.x_buf,
                0,
                t3,
                d,
                d,
                false,
                true,
                1.0,
            );

            encode_rmsnorm(
                &e.pipes.rmsnorm_vec4,
                wb,
                &enc,
                &e.x_buf,
                layer.norm_ff2,
                &e.pool_c,
                t3,
                d,
                enc_eps,
            );
            encode_gemm_i8(
                &e.pipes.gemm_swiglu,
                wb,
                &enc,
                &e.pool_c,
                0,
                layer.ff2_gu,
                &e.pool_b,
                0,
                t3,
                f,
                d,
                true,
                true,
                1.0,
            );
            encode_gemm_i8(
                &e.pipes.gemm_residual,
                wb,
                &enc,
                &e.pool_b,
                0,
                layer.ff2_down,
                &e.x_buf,
                0,
                t3,
                d,
                f,
                false,
                true,
                ff_scale,
            );
        }

        encode_rmsnorm(
            &e.pipes.rmsnorm_vec4,
            wb,
            &enc,
            &e.x_buf,
            off.enc_final_norm,
            &e.pool_c,
            t3,
            d,
            enc_eps,
        );
        enc.end_encoding();
    }

    // Pass B (Concurrent): All decoder cross-KV projections and optional prompt embedding in parallel.
    {
        let cenc = cb.concurrent_compute_encoder()?;
        let dd = dc.hidden_size;
        let dec_heads = dc.num_attention_heads;
        let dec_eps = dc.rms_norm_eps as f32;

        for dl in &off.dec_layers {
            encode_gemm_i8(
                &e.pipes.gemm_store_nobias,
                wb,
                &cenc,
                &e.pool_c,
                0,
                dl.cross_kv,
                &e.cross_kv_buf,
                dl.cross_kv_byte_off,
                t3,
                2 * dd,
                d,
                false,
                false,
                1.0,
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
