//! Decoder Metal 4 command encoding: pipelined autoregressive decode and
//! 16-row parallel lossless prefix verification.

use super::engine::{
    CohereEngine, DecLayerRefs, DecState, GemvParams, HEAD_GV_ROWS, MAX_DECODE_STEPS,
    Q4MatOffsets,
};
use crate::metal::{MetalBuffer, MetalCommandBuffer, MetalComputeEncoder, MetalPipeline};
use anyhow::Result;
use std::collections::VecDeque;
use std::time::Instant;

/// Embed `rows` tokens starting at `pos0` into `xd_buf` and fuse Layer-0 `self_norm` into `xdn_buf`.
pub(crate) fn encode_embed_range_norm0(
    e: &CohereEngine,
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
fn encode_gemv_q4_single(
    pipe: &MetalPipeline,
    wb: &MetalBuffer,
    state_buf: &MetalBuffer,
    enc: &MetalComputeEncoder,
    mat: Q4MatOffsets,
    x_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    n: usize,
    k: usize,
    gv_rows: usize,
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
        m: 1,
        res_scale: 1.0,
        eps,
    };
    enc.set_bytes(&p, 4);
    enc.set_buffer(state_buf, 0, 5);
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

#[allow(clippy::too_many_arguments)]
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

fn encode_cross_attn(
    e: &CohereEngine,
    enc: &MetalComputeEncoder,
    layer_idx: usize,
    l: &DecLayerRefs,
    s_len: usize,
    rows: usize,
    align_pos0: i32,
) {
    let dc = &e.cfg.decoder_config;
    let eps = dc.rms_norm_eps as f32;
    let s_i32 = s_len as i32;
    let align_info: [i32; 4] = [
        layer_idx as i32,
        dc.num_hidden_layers as i32,
        align_pos0,
        0,
    ];
    enc.set_pipeline(&e.pipes.dec_cross_attn);
    enc.set_buffer(&e.dq_buf, 0, 0);
    enc.set_buffer(&e.weights.buffer, l.cross_qn, 1);
    enc.set_buffer(&e.cross_kv_buf, l.cross_kv_byte_off, 2);
    enc.set_buffer(&e.dah_buf, 0, 3);
    enc.set_buffer(&e.state_buf, 0, 4);
    enc.set_bytes(&s_i32, 5);
    enc.set_bytes(&eps, 6);
    enc.set_buffer(&e.align_buf, 0, 7);
    enc.set_bytes(&align_info, 8);
    enc.dispatch_threadgroups((dc.num_attention_heads, rows, 1), (512, 1, 1));
}

/// Run all decoder layers for either a multi-row block (`pos0_opt = Some(pos0), rows > 1`)
/// or a single autoregressive token (`pos0_opt = None, rows == 1`).
/// Assumes `xd_buf` and Layer-0 normed `xdn_buf` are already populated.
fn encode_decoder_layers(
    e: &CohereEngine,
    enc: &MetalComputeEncoder,
    s_len: usize,
    pos0_opt: Option<usize>,
    rows: usize,
) {
    let dc = &e.cfg.decoder_config;
    let dd = dc.hidden_size;
    let df = dc.intermediate_size;
    let qkv_n = (dc.num_attention_heads + 2 * dc.num_key_value_heads) * dc.head_dim;
    let eps = dc.rms_norm_eps as f32;
    let wb = &e.weights.buffer;
    let is_block = pos0_opt.is_some();

    for (layer_idx, l) in e.offsets.dec_layers.iter().enumerate() {
        // Layer 0 self_norm is fused inside `dec_embed_range_norm0` and `dec_next_reduced`.
        if layer_idx > 0 {
            encode_dec_rmsnorm(
                &e.pipes.dec_rmsnorm,
                wb,
                &e.state_buf,
                enc,
                &e.xd_buf,
                0,
                l.self_norm,
                &e.xdn_buf,
                rows,
                eps,
            );
        }

        if let Some(pos0) = pos0_opt {
            let pm: [i32; 2] = [pos0 as i32, rows as i32];
            encode_gemv_q4_block(
                &e.pipes.q4_block_store,
                wb,
                &e.state_buf,
                enc,
                l.self_qkv,
                &e.xdn_buf,
                &e.dqkv_buf,
                qkv_n,
                dd,
                rows,
                eps,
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
                &e.pipes.q4_block_res,
                wb,
                &e.state_buf,
                enc,
                l.self_o,
                &e.dah_buf,
                &e.xd_buf,
                dd,
                dd,
                rows,
                eps,
            );
        } else {
            encode_gemv_q4_single(
                &e.pipes.q4_store_r2,
                wb,
                &e.state_buf,
                enc,
                l.self_qkv,
                &e.xdn_buf,
                &e.dqkv_buf,
                qkv_n,
                dd,
                2,
                eps,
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

            encode_gemv_q4_single(
                &e.pipes.q4_res_r1,
                wb,
                &e.state_buf,
                enc,
                l.self_o,
                &e.dah_buf,
                &e.xd_buf,
                dd,
                dd,
                1,
                eps,
            );
        }

        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm,
            wb,
            &e.state_buf,
            enc,
            &e.xd_buf,
            0,
            l.cross_norm,
            &e.xdn_buf,
            rows,
            eps,
        );

        if is_block {
            encode_gemv_q4_block(
                &e.pipes.q4_block_store,
                wb,
                &e.state_buf,
                enc,
                l.cross_q,
                &e.xdn_buf,
                &e.dq_buf,
                dd,
                dd,
                rows,
                eps,
            );
        } else {
            encode_gemv_q4_single(
                &e.pipes.q4_store_r1,
                wb,
                &e.state_buf,
                enc,
                l.cross_q,
                &e.xdn_buf,
                &e.dq_buf,
                dd,
                dd,
                1,
                eps,
            );
        }

        encode_cross_attn(
            e,
            enc,
            layer_idx,
            l,
            s_len,
            rows,
            pos0_opt.map(|p| p as i32).unwrap_or(-1),
        );

        if is_block {
            encode_gemv_q4_block(
                &e.pipes.q4_block_res,
                wb,
                &e.state_buf,
                enc,
                l.cross_o,
                &e.dah_buf,
                &e.xd_buf,
                dd,
                dd,
                rows,
                eps,
            );
        } else {
            encode_gemv_q4_single(
                &e.pipes.q4_res_r1,
                wb,
                &e.state_buf,
                enc,
                l.cross_o,
                &e.dah_buf,
                &e.xd_buf,
                dd,
                dd,
                1,
                eps,
            );
        }

        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm,
            wb,
            &e.state_buf,
            enc,
            &e.xd_buf,
            0,
            l.ffn_norm,
            &e.xdn_buf,
            rows,
            eps,
        );

        if is_block {
            encode_gemv_q4_block(
                &e.pipes.q4_block_swiglu,
                wb,
                &e.state_buf,
                enc,
                l.ffn_gu,
                &e.xdn_buf,
                &e.dh_buf,
                df,
                dd,
                rows,
                eps,
            );
            encode_gemv_q4_block(
                &e.pipes.q4_block_res,
                wb,
                &e.state_buf,
                enc,
                l.ffn_down,
                &e.dh_buf,
                &e.xd_buf,
                dd,
                df,
                rows,
                eps,
            );
        } else {
            encode_gemv_q4_single(
                &e.pipes.q4_swiglu_r2,
                wb,
                &e.state_buf,
                enc,
                l.ffn_gu,
                &e.xdn_buf,
                &e.dh_buf,
                df,
                dd,
                2,
                eps,
            );
            encode_gemv_q4_single(
                &e.pipes.q4_res_r2,
                wb,
                &e.state_buf,
                enc,
                l.ffn_down,
                &e.dh_buf,
                &e.xd_buf,
                dd,
                df,
                2,
                eps,
            );
        }
    }
}

/// Encode a single parallel verification block (`rows <= VERIFY_BLOCK`) starting at `pos0`,
/// writing greedy argmax predictions into `pred_tokens_buf[pos0..pos0 + rows]`.
pub(crate) fn encode_verify_single_block(
    e: &CohereEngine,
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
    encode_decoder_layers(e, enc, s_len, Some(pos0), rows);

    encode_dec_rmsnorm(
        &e.pipes.dec_rmsnorm,
        wb,
        &e.state_buf,
        enc,
        &e.xd_buf,
        0,
        e.offsets.dec_final_norm,
        &e.xdn_buf,
        rows,
        eps,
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
    // Metal `int3` is 16-byte aligned.
    let ap: [i32; 4] = [num_head_blocks_i32, pos0 as i32, rows as i32, 0];
    enc.set_bytes(&ap, 2);
    enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
}

fn encode_decoder_steps(
    e: &CohereEngine,
    enc: &MetalComputeEncoder,
    count: usize,
    s_len: usize,
    first_rows: usize,
) {
    let dc = &e.cfg.decoder_config;
    let dd = dc.hidden_size;
    let eps = dc.rms_norm_eps as f32;
    let wb = &e.weights.buffer;
    let num_head_blocks = dc.vocab_size.div_ceil(8 * HEAD_GV_ROWS);
    let num_head_blocks_i32 = num_head_blocks as i32;

    for step in 0..count {
        let rows = if step == 0 { first_rows } else { 1 };
        if rows > 1 {
            encode_decoder_layers(e, enc, s_len, Some(0), rows);
        } else {
            encode_decoder_layers(e, enc, s_len, None, 1);
        }

        let last_row_off = (rows - 1) * dd * 4;
        encode_dec_rmsnorm(
            &e.pipes.dec_rmsnorm,
            wb,
            &e.state_buf,
            enc,
            &e.xd_buf,
            last_row_off,
            e.offsets.dec_final_norm,
            &e.xdn_buf,
            1,
            eps,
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

pub(crate) fn read_generated_tokens(engine: &CohereEngine, prompt_len: usize) -> Vec<u32> {
    let (final_pos, tok_slice) = unsafe {
        let st = &engine.state_buf.as_slice::<DecState>(1)[0];
        let count = ((st.pos + 2).max(0) as usize).min(MAX_DECODE_STEPS);
        let toks = engine.tokens_buf.as_slice::<i32>(count);
        (count, toks)
    };
    if final_pos <= prompt_len {
        return Vec::new();
    }
    let mut generated = Vec::with_capacity(final_pos - prompt_len);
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
pub(crate) fn run_autoregressive_loop(
    engine: &CohereEngine,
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
        if unsafe { std::ptr::read_volatile(&(*state_ptr).done) } != 0 {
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
            if unsafe { std::ptr::read_volatile(&(*state_ptr).done) } != 0 {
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
