// Koe LLM Metal 4.0 Compute Kernels for Gemma 4 E4B (GGUF Q4_0 / Q6_K / F16).
//
// Apple Silicon M-series tuned architecture:
// - Zero-copy direct-from-GGUF Q6_K embeddings & per-layer token embeddings.
// - Metal 4 mpp::tensor_ops::matmul2d for F16 per-layer model projection.
// - 4-row/simdgroup 2-lanes/block Q4_0 GEMV with factored `-8*sum(x)` for M=1 decode (~30 tok/s).
// - Fused `ffn_gate` + `ffn_up` GeGLU Q4_0 kernel (cuts input bandwidth & intermediate DRAM in half).
// - Compile-time specialized (VERIF_M = 2..4) dual-row Q4_0 GEMV for lossless Prompt Lookup verify.
// - <=16KB smem (2 TGs/core!) BK=32 hardware simdgroup_half8x8 tiled Q4_0 GEMM for fast prefill.
// - Dedicated zero-TG-mem 1-simdgroup/query vectorized half4 GQA prefill attention + Flash-Decoding.
// - TG-cached Q6_K LM head (5KB for M=1, <=15KB for M=2..3 single-pass -> 2+ TGs/core).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int  EPI         [[function_constant(0)]];
constant int  VERIF_M     [[function_constant(1)]];
constant bool FULL_LOGITS [[function_constant(2)]];

constant int  EPI_         = is_function_constant_defined(EPI)         ? EPI         : 0;
constant int  VERIF_M_     = is_function_constant_defined(VERIF_M)     ? VERIF_M     : 2;
constant bool FULL_LOGITS_ = is_function_constant_defined(FULL_LOGITS) ? FULL_LOGITS : false;

constant int EPI_STORE     = 0; // write half
constant int EPI_STORE_F32 = 1; // write float
constant int EPI_GEGLU     = 2; // gelu_tanh(x) * aux -> half
constant int EPI_GELU_PLE  = 3; // gelu_tanh(x) * ple -> half

struct block_q4_0 {
    half  d;
    uchar qs[16];
};

struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char  scales[16];
    half  d;
};

struct ArgmaxPair {
    float val;
    int   idx;
};

inline float gelu_tanh(float x) {
    const float u = clamp(0.7978845608028654f * x * (1.0f + 0.044715f * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(u));
}

// =================================================================================================
// 1. Q6_K Embedding + Per-Layer Token Embedding Lookup
// =================================================================================================

struct EmbedParams {
    int   M;
    int   n_embd;         // 2560 (10 Q6_K blocks)
    int   n_layer;        // 42
    int   n_embd_ple;     // 256 (1 Q6_K block per layer)
    float embd_scale;     // sqrt(2560)
    float ple_tok_scale;  // sqrt(256) = 16.0
};

// Grid: (n_embd/256 + n_layer*(n_embd_ple/256), M, 1) = (52, M, 1), TG: (32, 1, 1)
kernel void g4_embed_q6k(device const uint       *tokens       [[buffer(0)]],
                         device const block_q6_K *tok_embd     [[buffer(1)]],
                         device const block_q6_K *ple_tok_embd [[buffer(2)]],
                         device float            *x_out        [[buffer(3)]], // [M, n_embd]
                         device half             *x_f16_out    [[buffer(4)]], // [M, n_embd]
                         device half             *ple_tok_out  [[buffer(5)]], // [M, n_layer, n_embd_ple]
                         constant EmbedParams    &p            [[buffer(6)]],
                         uint2 tg   [[threadgroup_position_in_grid]],
                         uint  lane [[thread_index_in_simdgroup]])
{
    const int row = int(tg.y);
    if (row >= p.M) return;
    const uint tok = tokens[row];
    const int n_embd_blks = p.n_embd >> 8;
    const int blk_global  = int(tg.x);

    if (blk_global < n_embd_blks) {
        const device block_q6_K &blk = tok_embd[size_t(tok) * n_embd_blks + blk_global];
        const float d = float(blk.d) * p.embd_scale;
        const int base = row * p.n_embd + (blk_global << 8);
        for (int h = 0; h < 2; ++h) {
            const device uchar *ql = blk.ql + h * 64;
            const device uchar *qh = blk.qh + h * 32;
            const device char  *sc = blk.scales + h * 8;
            const int l  = int(lane);
            const int is = l >> 4;
            const int q1 = int((ql[l]      & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = int((ql[l]      >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;

            const float v1 = d * float(sc[is + 0]) * float(q1);
            const float v2 = d * float(sc[is + 2]) * float(q2);
            const float v3 = d * float(sc[is + 4]) * float(q3);
            const float v4 = d * float(sc[is + 6]) * float(q4);

            const int off = base + h * 128 + l;
            x_out[off +  0] = v1; x_f16_out[off +  0] = half(v1);
            x_out[off + 32] = v2; x_f16_out[off + 32] = half(v2);
            x_out[off + 64] = v3; x_f16_out[off + 64] = half(v3);
            x_out[off + 96] = v4; x_f16_out[off + 96] = half(v4);
        }
    } else {
        const int ple_blk = blk_global - n_embd_blks;
        const int ple_total_blks = (p.n_layer * p.n_embd_ple) >> 8;
        if (ple_blk >= ple_total_blks) return;
        const device block_q6_K &blk = ple_tok_embd[size_t(tok) * ple_total_blks + ple_blk];
        const float d = float(blk.d) * p.ple_tok_scale;
        const int base = row * (p.n_layer * p.n_embd_ple) + (ple_blk << 8);
        for (int h = 0; h < 2; ++h) {
            const device uchar *ql = blk.ql + h * 64;
            const device uchar *qh = blk.qh + h * 32;
            const device char  *sc = blk.scales + h * 8;
            const int l  = int(lane);
            const int is = l >> 4;
            const int q1 = int((ql[l]      & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = int((ql[l]      >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;

            const int off = base + h * 128 + l;
            ple_tok_out[off +  0] = half(d * float(sc[is + 0]) * float(q1));
            ple_tok_out[off + 32] = half(d * float(sc[is + 2]) * float(q2));
            ple_tok_out[off + 64] = half(d * float(sc[is + 4]) * float(q3));
            ple_tok_out[off + 96] = half(d * float(sc[is + 6]) * float(q4));
        }
    }
}

// =================================================================================================
// 2. Per-Layer Model Projection (F16) + RMSNorm + Combine with PLE Token Embeddings
// =================================================================================================

struct F16GemmParams {
    int   M;
    int   N;
    int   K;
    float scale;
};

// Metal 4 mpp::tensor_ops::matmul2d for F16 X[M, K] * W[N, K]^T -> float Y[M, N] (any M >= 2)
kernel void g4_f16_gemm_32x64(device const half      *X [[buffer(0)]],
                              device const half      *W [[buffer(1)]],
                              device float           *Y [[buffer(2)]],
                              constant F16GemmParams &p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]])
{
    const int m0 = int(tg.y) * 32;
    const int n0 = int(tg.x) * 64;
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(mX, mW, acc);

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (n < p.N && m < p.M) {
            Y[size_t(m) * p.N + n] = acc[i] * p.scale;
        }
    }
}

// 4-row/simdgroup F16 GEMV for M = 1: 2 simdgroups (64 threads) = 8 output rows per TG.
kernel void g4_f16_gemv_1(device const half      *X [[buffer(0)]],
                          device const half      *W [[buffer(1)]],
                          device float           *Y [[buffer(2)]],
                          constant F16GemmParams &p [[buffer(3)]],
                          uint tg_x [[threadgroup_position_in_grid]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]])
{
    const int n0 = int(tg_x) * 8 + int(sg) * 4;
    if (n0 >= p.N) return;
    const int K4 = p.K >> 2;
    device const half4 *x4 = (device const half4 *)X;
    device const half4 *w0 = (device const half4 *)(W + size_t(n0) * p.K);
    device const half4 *w1 = w0 + K4;
    device const half4 *w2 = w1 + K4;
    device const half4 *w3 = w2 + K4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = int(lane); k < K4; k += 32) {
        const float4 xv = float4(x4[k]);
        a0 += dot(float4(w0[k]), xv);
        a1 += dot(float4(w1[k]), xv);
        a2 += dot(float4(w2[k]), xv);
        a3 += dot(float4(w3[k]), xv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        Y[n0    ] = a0 * p.scale;
        Y[n0 + 1] = a1 * p.scale;
        Y[n0 + 2] = a2 * p.scale;
        Y[n0 + 3] = a3 * p.scale;
    }
}

struct PleCombineParams {
    int   M;
    int   n_layer;
    int   D;      // 256
    float eps;
    float inv_sqrt2;
};

// Grid: (n_layer_run, M, 1), TG: (256, 1, 1)
kernel void g4_ple_combine(device const float        *ple_proj  [[buffer(0)]],
                           device const half         *ple_tok   [[buffer(1)]],
                           device const float        *proj_norm [[buffer(2)]],
                           device half               *ple_out   [[buffer(3)]],
                           constant PleCombineParams &p         [[buffer(4)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint  tid  [[thread_index_in_threadgroup]],
                           uint  lane [[thread_index_in_simdgroup]],
                           uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const int layer = int(tg.x);
    const int row   = int(tg.y);
    if (layer >= p.n_layer || row >= p.M) return;

    threadgroup float part[8];
    const size_t src_off = (size_t(row) * p.n_layer + layer) * p.D + tid;
    const float v = ple_proj[src_off];
    float ss = simd_sum(v * v);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8u) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normed   = v * part[0] * proj_norm[tid];
    const float combined = (normed + float(ple_tok[src_off])) * p.inv_sqrt2;
    const size_t dst_off = (size_t(layer) * p.M + row) * p.D + tid;
    ple_out[dst_off] = half(combined);
}

// =================================================================================================
// 3. RMSNorm, Fused Post-Norm + Residual, and Raw FP32->FP16 Cast
// =================================================================================================

struct NormParams {
    int   D;
    float eps;
    int   has_layer_scale;
    int   pad;
};

kernel void g4_rmsnorm_f32_to_f16(device const float  *x [[buffer(0)]],
                                  device const float  *w [[buffer(1)]],
                                  device half         *y [[buffer(2)]],
                                  constant NormParams &p [[buffer(3)]],
                                  uint row  [[threadgroup_position_in_grid]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const int D4 = p.D >> 2;
    device const float4 *xr = (device const float4 *)(x + size_t(row) * p.D);
    device const float4 *wr = (device const float4 *)w;
    device half4        *yr = (device half4 *)(y + size_t(row) * p.D);

    float ss = 0.0f;
    for (int i = int(tid); i < D4; i += 256) {
        const float4 v = xr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8u) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    for (int i = int(tid); i < D4; i += 256) {
        yr[i] = half4(xr[i] * inv * wr[i]);
    }
}

kernel void g4_post_norm_res_f32(device const float  *res         [[buffer(0)]],
                                 device const float  *sub         [[buffer(1)]],
                                 device const float  *w           [[buffer(2)]],
                                 device const float  *layer_scale [[buffer(3)]],
                                 device float        *out         [[buffer(4)]],
                                 constant NormParams &p           [[buffer(5)]],
                                 uint row  [[threadgroup_position_in_grid]],
                                 uint tid  [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const int D4 = p.D >> 2;
    device const float4 *rr  = (device const float4 *)(res + size_t(row) * p.D);
    device const float4 *sr  = (device const float4 *)(sub + size_t(row) * p.D);
    device const float4 *wr  = (device const float4 *)w;
    device float4       *or_ = (device float4 *)(out + size_t(row) * p.D);

    float ss = 0.0f;
    for (int i = int(tid); i < D4; i += 256) {
        const float4 v = sr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8u) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    const float ls  = (p.has_layer_scale != 0) ? layer_scale[0] : 1.0f;
    for (int i = int(tid); i < D4; i += 256) {
        or_[i] = (rr[i] + sr[i] * inv * wr[i]) * ls;
    }
}

kernel void g4_cast_f32_to_f16(device const float *src [[buffer(0)]],
                               device half        *dst [[buffer(1)]],
                               constant int       &N   [[buffer(2)]],
                               uint gid [[thread_position_in_grid]])
{
    const int i4 = int(gid) * 4;
    if (i4 + 3 < N) {
        *(device half4 *)(dst + i4) = half4(*(device const float4 *)(src + i4));
    } else {
        for (int i = i4; i < N && i < i4 + 4; ++i) {
            dst[i] = half(src[i]);
        }
    }
}

// =================================================================================================
// 4. High-Bandwidth Q4_0 GEMV (4-row/sg M=1, Fused GeGLU, Specialized VERIF_M) + <=16KB Tiled GEMM
// =================================================================================================

struct Q4GemmParams {
    int M;
    int N;
    int K;
    int pad;
};

inline void store_epilogue(device void       *out,
                           device const half *aux,
                           size_t             off,
                           float              val)
{
    if (EPI_ == EPI_STORE_F32) {
        ((device float *)out)[off] = val;
    } else if (EPI_ == EPI_GEGLU || EPI_ == EPI_GELU_PLE) {
        ((device half *)out)[off] = half(gelu_tanh(val) * float(aux[off]));
    } else {
        ((device half *)out)[off] = half(val);
    }
}

// Unpack half of a Q4_0 block (4 ushorts = 8 lo + 8 hi nibbles, WITHOUT subtracting 8!)
// Caller passes precomputed `xsum = -8 * sum(x)` for zero per-nibble subtraction!
inline float q4_0_half_dot_u(const device block_q4_0 &blk,
                             int half_idx,
                             float4 xlo0, float4 xlo1,
                             float4 xhi0, float4 xhi1,
                             float xsum)
{
    device const ushort *qs16 = (device const ushort *)blk.qs + half_idx * 4;
    const ushort q0 = qs16[0];
    const ushort q1 = qs16[1];
    const ushort q2 = qs16[2];
    const ushort q3 = qs16[3];

    const float4 wlo0 = float4( q0        & 0xFu, (q0 >>  8) & 0xFu,  q1        & 0xFu, (q1 >>  8) & 0xFu);
    const float4 wlo1 = float4( q2        & 0xFu, (q2 >>  8) & 0xFu,  q3        & 0xFu, (q3 >>  8) & 0xFu);
    const float4 whi0 = float4((q0 >>  4) & 0xFu,  q0 >> 12,         (q1 >>  4) & 0xFu,  q1 >> 12        );
    const float4 whi1 = float4((q2 >>  4) & 0xFu,  q2 >> 12,         (q3 >>  4) & 0xFu,  q3 >> 12        );

    const float s = dot(wlo0, xlo0) + dot(wlo1, xlo1) + dot(whi0, xhi0) + dot(whi1, xhi1) + xsum;
    return float(blk.d) * s;
}

// 2-Row/Simdgroup 2-Lanes/Block Q4_0 GEMV for M = 1 decode (optimal register pressure & occupancy!).
// 2 simdgroups (64 threads) = 4 rows per TG -> 2x TG count + minimal register footprint!
// Grid: ((N + 3) / 4, 1, 1), TG: (64, 1, 1).
kernel void g4_q4_0_gemv_1(device const half       *X   [[buffer(0)]],
                           device const block_q4_0 *W   [[buffer(1)]],
                           device const half       *aux [[buffer(2)]],
                           device void             *out [[buffer(3)]],
                           constant Q4GemmParams   &p   [[buffer(4)]],
                           uint tg_x [[threadgroup_position_in_grid]],
                           uint sg   [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
    const int n0 = int(tg_x) * 4 + int(sg) * 2;
    if (n0 >= p.N) return;
    const int n_blks = p.K >> 5;
    device const block_q4_0 *w0 = W + size_t(n0) * n_blks;
    device const block_q4_0 *w1 = w0 + n_blks;

    float a0 = 0.0f, a1 = 0.0f;

    if (n_blks >= 16) {
        const int b_lane = int(lane >> 1);
        const int h_idx  = int(lane & 1u);
        const int k_off  = h_idx * 8;

        for (int b = b_lane; b < n_blks; b += 16) {
            const int xb = (b << 5) + k_off;
            const float4 xlo0 = float4(*(device const half4 *)(X + xb));
            const float4 xlo1 = float4(*(device const half4 *)(X + xb + 4));
            const float4 xhi0 = float4(*(device const half4 *)(X + xb + 16));
            const float4 xhi1 = float4(*(device const half4 *)(X + xb + 20));
            const float4 xall = xlo0 + xlo1 + xhi0 + xhi1;
            const float  xsum = -8.0f * (xall.x + xall.y + xall.z + xall.w);

            a0 += q4_0_half_dot_u(w0[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
            a1 += q4_0_half_dot_u(w1[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
        }
    } else {
        const int b   = int(lane >> 2);
        const int sub = int(lane & 3u);
        if (b < n_blks) {
            const int xb = (b << 5) + sub * 4;
            const float4 xlo = float4(*(device const half4 *)(X + xb));
            const float4 xhi = float4(*(device const half4 *)(X + xb + 16));
            const float4 xs  = xlo + xhi;
            const float xsum = -8.0f * (xs.x + xs.y + xs.z + xs.w);

            auto qdot = [&](const device block_q4_0 &blk) -> float {
                device const ushort *qs16 = (device const ushort *)blk.qs + sub * 2;
                const ushort q0 = qs16[0];
                const ushort q1 = qs16[1];
                const float4 wlo = float4( q0        & 0xFu, (q0 >>  8) & 0xFu,  q1        & 0xFu, (q1 >>  8) & 0xFu);
                const float4 whi = float4((q0 >>  4) & 0xFu,  q0 >> 12,         (q1 >>  4) & 0xFu,  q1 >> 12        );
                return float(blk.d) * (dot(wlo, xlo) + dot(whi, xhi) + xsum);
            };
            a0 = qdot(w0[b]);
            a1 = qdot(w1[b]);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        store_epilogue(out, aux, size_t(n0    ), a0);
        store_epilogue(out, aux, size_t(n0 + 1), a1);
    }
}

// FUSED FFN Gate + Up GeGLU Q4_0 GEMV for M = 1!
// Reads X ONCE for both W_gate and W_up (2 rows/sg x 2 matrices = 4 weight rows/sg), writes
// `gelu_tanh(gate) * up` directly with ZERO intermediate `ff_up_buf` traffic!
// Grid: ((N + 3) / 4, 1, 1), TG: (64, 1, 1) (2 simdgroups x 2 output elems = 4 outputs/TG).
kernel void g4_q4_0_geglu_1(device const half       *X      [[buffer(0)]],
                            device const block_q4_0 *W_gate [[buffer(1)]],
                            device const block_q4_0 *W_up   [[buffer(2)]],
                            device half             *out    [[buffer(3)]],
                            constant Q4GemmParams   &p      [[buffer(4)]],
                            uint tg_x [[threadgroup_position_in_grid]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]])
{
    const int n0 = int(tg_x) * 4 + int(sg) * 2;
    if (n0 >= p.N) return;
    const int n_blks = p.K >> 5;
    device const block_q4_0 *wg0 = W_gate + size_t(n0) * n_blks;
    device const block_q4_0 *wg1 = wg0 + n_blks;
    device const block_q4_0 *wu0 = W_up   + size_t(n0) * n_blks;
    device const block_q4_0 *wu1 = wu0 + n_blks;

    const int b_lane = int(lane >> 1); // 0..15
    const int h_idx  = int(lane & 1u);
    const int k_off  = h_idx * 8;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int b = b_lane; b < n_blks; b += 16) {
        const int xb = (b << 5) + k_off;
        const float4 xlo0 = float4(*(device const half4 *)(X + xb));
        const float4 xlo1 = float4(*(device const half4 *)(X + xb + 4));
        const float4 xhi0 = float4(*(device const half4 *)(X + xb + 16));
        const float4 xhi1 = float4(*(device const half4 *)(X + xb + 20));
        const float4 xall = xlo0 + xlo1 + xhi0 + xhi1;
        const float  xsum = -8.0f * (xall.x + xall.y + xall.z + xall.w);

        g0 += q4_0_half_dot_u(wg0[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
        u0 += q4_0_half_dot_u(wu0[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
        g1 += q4_0_half_dot_u(wg1[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
        u1 += q4_0_half_dot_u(wu1[b], h_idx, xlo0, xlo1, xhi0, xhi1, xsum);
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        out[n0    ] = half(gelu_tanh(g0) * u0);
        out[n0 + 1] = half(gelu_tanh(g1) * u1);
    }
}

// Compile-time specialized (VERIF_M_ in 2..4) Dual-Row 2-Lanes/Block Q4_0 GEMV for Prompt Lookup Verify!
// Zero runtime branches, 2 output rows per simdgroup (cuts X traffic in half!), zero TG memory/barriers!
// Grid: ((N + 3) / 4, 1, 1), TG: (64, 1, 1) (2 simdgroups x 2 rows = 4 output rows/TG).
kernel void g4_q4_0_gemv_m(device const half       *X   [[buffer(0)]],
                           device const block_q4_0 *W   [[buffer(1)]],
                           device const half       *aux [[buffer(2)]],
                           device void             *out [[buffer(3)]],
                           constant Q4GemmParams   &p   [[buffer(4)]],
                           uint tg_x [[threadgroup_position_in_grid]],
                           uint sg   [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
    const int n0 = int(tg_x) * 4 + int(sg) * 2;
    if (n0 >= p.N) return;
    const int n_blks = p.K >> 5;
    const size_t K   = size_t(p.K);
    device const block_q4_0 *w0 = W + size_t(n0) * n_blks;
    device const block_q4_0 *w1 = w0 + n_blks;

    float a0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n_blks >= 16) {
        const int b_lane = int(lane >> 1);
        const int h_idx  = int(lane & 1u);
        const int k_off  = h_idx * 8;

        for (int b = b_lane; b < n_blks; b += 16) {
            const device block_q4_0 &blk0 = w0[b];
            const device block_q4_0 &blk1 = w1[b];
            const float d0 = float(blk0.d);
            const float d1 = float(blk1.d);
            device const ushort *q0p = (device const ushort *)blk0.qs + h_idx * 4;
            device const ushort *q1p = (device const ushort *)blk1.qs + h_idx * 4;

            const ushort r0_0 = q0p[0], r0_1 = q0p[1], r0_2 = q0p[2], r0_3 = q0p[3];
            const float4 w0lo0 = float4( r0_0 & 0xFu, (r0_0 >> 8) & 0xFu,  r0_1 & 0xFu, (r0_1 >> 8) & 0xFu);
            const float4 w0lo1 = float4( r0_2 & 0xFu, (r0_2 >> 8) & 0xFu,  r0_3 & 0xFu, (r0_3 >> 8) & 0xFu);
            const float4 w0hi0 = float4((r0_0 >> 4) & 0xFu, r0_0 >> 12,   (r0_1 >> 4) & 0xFu, r0_1 >> 12);
            const float4 w0hi1 = float4((r0_2 >> 4) & 0xFu, r0_2 >> 12,   (r0_3 >> 4) & 0xFu, r0_3 >> 12);

            const ushort r1_0 = q1p[0], r1_1 = q1p[1], r1_2 = q1p[2], r1_3 = q1p[3];
            const float4 w1lo0 = float4( r1_0 & 0xFu, (r1_0 >> 8) & 0xFu,  r1_1 & 0xFu, (r1_1 >> 8) & 0xFu);
            const float4 w1lo1 = float4( r1_2 & 0xFu, (r1_2 >> 8) & 0xFu,  r1_3 & 0xFu, (r1_3 >> 8) & 0xFu);
            const float4 w1hi0 = float4((r1_0 >> 4) & 0xFu, r1_0 >> 12,   (r1_1 >> 4) & 0xFu, r1_1 >> 12);
            const float4 w1hi1 = float4((r1_2 >> 4) & 0xFu, r1_2 >> 12,   (r1_3 >> 4) & 0xFu, r1_3 >> 12);

            const size_t xoff = size_t((b << 5) + k_off);
            _Pragma("unroll")
            for (int m = 0; m < VERIF_M_; ++m) {
                device const half *xm = X + size_t(m) * K + xoff;
                const float4 xlo0 = float4(*(device const half4 *)(xm));
                const float4 xlo1 = float4(*(device const half4 *)(xm + 4));
                const float4 xhi0 = float4(*(device const half4 *)(xm + 16));
                const float4 xhi1 = float4(*(device const half4 *)(xm + 20));
                const float4 xall = xlo0 + xlo1 + xhi0 + xhi1;
                const float  xsum = -8.0f * (xall.x + xall.y + xall.z + xall.w);

                a0[m] = fma(d0, dot(w0lo0, xlo0) + dot(w0lo1, xlo1) + dot(w0hi0, xhi0) + dot(w0hi1, xhi1) + xsum, a0[m]);
                a1[m] = fma(d1, dot(w1lo0, xlo0) + dot(w1lo1, xlo1) + dot(w1hi0, xhi0) + dot(w1hi1, xhi1) + xsum, a1[m]);
            }
        }
    } else {
        const int b   = int(lane >> 2);
        const int sub = int(lane & 3u);
        if (b < n_blks) {
            const device block_q4_0 &blk0 = w0[b];
            const device block_q4_0 &blk1 = w1[b];
            const float d0 = float(blk0.d);
            const float d1 = float(blk1.d);
            device const ushort *q0p = (device const ushort *)blk0.qs + sub * 2;
            device const ushort *q1p = (device const ushort *)blk1.qs + sub * 2;
            const float4 w0lo = float4( q0p[0] & 0xFu, (q0p[0] >> 8) & 0xFu,  q0p[1] & 0xFu, (q0p[1] >> 8) & 0xFu);
            const float4 w0hi = float4((q0p[0] >> 4) & 0xFu, q0p[0] >> 12,   (q0p[1] >> 4) & 0xFu, q0p[1] >> 12);
            const float4 w1lo = float4( q1p[0] & 0xFu, (q1p[0] >> 8) & 0xFu,  q1p[1] & 0xFu, (q1p[1] >> 8) & 0xFu);
            const float4 w1hi = float4((q1p[0] >> 4) & 0xFu, q1p[0] >> 12,   (q1p[1] >> 4) & 0xFu, q1p[1] >> 12);

            const size_t xoff = size_t((b << 5) + sub * 4);
            _Pragma("unroll")
            for (int m = 0; m < VERIF_M_; ++m) {
                device const half *xm = X + size_t(m) * K + xoff;
                const float4 xlo = float4(*(device const half4 *)(xm));
                const float4 xhi = float4(*(device const half4 *)(xm + 16));
                const float4 xs  = xlo + xhi;
                const float xsum = -8.0f * (xs.x + xs.y + xs.z + xs.w);
                a0[m] = d0 * (dot(w0lo, xlo) + dot(w0hi, xhi) + xsum);
                a1[m] = d1 * (dot(w1lo, xlo) + dot(w1hi, xhi) + xsum);
            }
        }
    }

    const size_t N = size_t(p.N);
    _Pragma("unroll")
    for (int m = 0; m < VERIF_M_; ++m) {
        const float s0 = simd_sum(a0[m]);
        const float s1 = simd_sum(a1[m]);
        if (lane == 0) {
            store_epilogue(out, aux, size_t(m) * N + size_t(n0    ), s0);
            store_epilogue(out, aux, size_t(m) * N + size_t(n0 + 1), s1);
        }
    }
}

// FUSED FFN Gate + Up GeGLU Q4_0 GEMV for M = 2..4 (specialized VERIF_M_)!
// Grid: ((N + 1) / 2, 1, 1), TG: (64, 1, 1) (2 simdgroups = 2 output cols/TG, reading X once!).
kernel void g4_q4_0_geglu_m(device const half       *X      [[buffer(0)]],
                            device const block_q4_0 *W_gate [[buffer(1)]],
                            device const block_q4_0 *W_up   [[buffer(2)]],
                            device half             *out    [[buffer(3)]],
                            constant Q4GemmParams   &p      [[buffer(4)]],
                            uint tg_x [[threadgroup_position_in_grid]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tg_x) * 2 + int(sg);
    if (n >= p.N) return;
    const int n_blks = p.K >> 5;
    const size_t K   = size_t(p.K);
    device const block_q4_0 *wg = W_gate + size_t(n) * n_blks;
    device const block_q4_0 *wu = W_up   + size_t(n) * n_blks;

    const int b_lane = int(lane >> 1);
    const int h_idx  = int(lane & 1u);
    const int k_off  = h_idx * 8;

    float g[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = b_lane; b < n_blks; b += 16) {
        const device block_q4_0 &blkg = wg[b];
        const device block_q4_0 &blku = wu[b];
        const float dg = float(blkg.d);
        const float du = float(blku.d);
        device const ushort *qgp = (device const ushort *)blkg.qs + h_idx * 4;
        device const ushort *qup = (device const ushort *)blku.qs + h_idx * 4;

        const ushort g0 = qgp[0], g1 = qgp[1], g2 = qgp[2], g3 = qgp[3];
        const float4 wglo0 = float4( g0 & 0xFu, (g0 >> 8) & 0xFu,  g1 & 0xFu, (g1 >> 8) & 0xFu);
        const float4 wglo1 = float4( g2 & 0xFu, (g2 >> 8) & 0xFu,  g3 & 0xFu, (g3 >> 8) & 0xFu);
        const float4 wghi0 = float4((g0 >> 4) & 0xFu, g0 >> 12,   (g1 >> 4) & 0xFu, g1 >> 12);
        const float4 wghi1 = float4((g2 >> 4) & 0xFu, g2 >> 12,   (g3 >> 4) & 0xFu, g3 >> 12);

        const ushort u0 = qup[0], u1 = qup[1], u2 = qup[2], u3 = qup[3];
        const float4 wulo0 = float4( u0 & 0xFu, (u0 >> 8) & 0xFu,  u1 & 0xFu, (u1 >> 8) & 0xFu);
        const float4 wulo1 = float4( u2 & 0xFu, (u2 >> 8) & 0xFu,  u3 & 0xFu, (u3 >> 8) & 0xFu);
        const float4 wuhi0 = float4((u0 >> 4) & 0xFu, u0 >> 12,   (u1 >> 4) & 0xFu, u1 >> 12);
        const float4 wuhi1 = float4((u2 >> 4) & 0xFu, u2 >> 12,   (u3 >> 4) & 0xFu, u3 >> 12);

        const size_t xoff = size_t((b << 5) + k_off);
        _Pragma("unroll")
        for (int m = 0; m < VERIF_M_; ++m) {
            device const half *xm = X + size_t(m) * K + xoff;
            const float4 xlo0 = float4(*(device const half4 *)(xm));
            const float4 xlo1 = float4(*(device const half4 *)(xm + 4));
            const float4 xhi0 = float4(*(device const half4 *)(xm + 16));
            const float4 xhi1 = float4(*(device const half4 *)(xm + 20));
            const float4 xall = xlo0 + xlo1 + xhi0 + xhi1;
            const float  xsum = -8.0f * (xall.x + xall.y + xall.z + xall.w);

            g[m] = fma(dg, dot(wglo0, xlo0) + dot(wglo1, xlo1) + dot(wghi0, xhi0) + dot(wghi1, xhi1) + xsum, g[m]);
            u[m] = fma(du, dot(wulo0, xlo0) + dot(wulo1, xlo1) + dot(wuhi0, xhi0) + dot(wuhi1, xhi1) + xsum, u[m]);
        }
    }

    const size_t N = size_t(p.N);
    _Pragma("unroll")
    for (int m = 0; m < VERIF_M_; ++m) {
        const float sg_v = simd_sum(g[m]);
        const float su_v = simd_sum(u[m]);
        if (lane == 0) {
            out[size_t(m) * N + size_t(n)] = half(gelu_tanh(sg_v) * su_v);
        }
    }
}

// Low-padding Q4_0 Prefill GEMM for M = 5..24: BM = 16, BN = 64, BK = 32, 4 simdgroups (5.8 KB smem -> 4+ TGs/core!).
kernel void g4_q4_0_gemm_16x64(device const half       *X   [[buffer(0)]],
                               device const block_q4_0 *W   [[buffer(1)]],
                               device const half       *aux [[buffer(2)]],
                               device void             *out [[buffer(3)]],
                               constant Q4GemmParams   &p   [[buffer(4)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]],
                               uint  sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            half A[16][36];
            half B[32][72];
        } ab;
        float C[16][64];
    } smem;

    const int m0     = int(tg.y) * 16;
    const int n0     = int(tg.x) * 64;
    const int n_blks = p.K >> 5;

    simdgroup_float8x8 c[2][2];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 2; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row  = int(tid >> 3);
    const int a_col0 = int(tid & 7u) * 4;
    const int b_row  = int(tid >> 1);
    const int b_half = int(tid & 1u);
    const int sg_n   = int(sg) * 16;

    for (int b = 0; b < n_blks; ++b) {
        const int k0 = b << 5;
        const int gm = m0 + a_row;
        if (gm < p.M) {
            const half4 v = *(device const half4 *)(X + size_t(gm) * p.K + k0 + a_col0);
            smem.ab.A[a_row][a_col0    ] = v.x;
            smem.ab.A[a_row][a_col0 + 1] = v.y;
            smem.ab.A[a_row][a_col0 + 2] = v.z;
            smem.ab.A[a_row][a_col0 + 3] = v.w;
        } else {
            smem.ab.A[a_row][a_col0    ] = half(0.0h);
            smem.ab.A[a_row][a_col0 + 1] = half(0.0h);
            smem.ab.A[a_row][a_col0 + 2] = half(0.0h);
            smem.ab.A[a_row][a_col0 + 3] = half(0.0h);
        }

        const int gn = n0 + b_row;
        const int j0 = b_half * 4;
        if (gn < p.N) {
            const device block_q4_0 &blk = W[size_t(gn) * n_blks + b];
            const half d = blk.d;
            device const ushort *qs16 = (device const ushort *)blk.qs;
            _Pragma("unroll")
            for (int j = j0; j < j0 + 4; ++j) {
                const ushort q = qs16[j];
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = d * half(int( q        & 0xFu) - 8);
                smem.ab.B[k +  1][b_row] = d * half(int((q >>  8) & 0xFu) - 8);
                smem.ab.B[k + 16][b_row] = d * half(int((q >>  4) & 0xFu) - 8);
                smem.ab.B[k + 17][b_row] = d * half(int( q >> 12        ) - 8);
            }
        } else {
            _Pragma("unroll")
            for (int j = j0; j < j0 + 4; ++j) {
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = half(0.0h);
                smem.ab.B[k +  1][b_row] = half(0.0h);
                smem.ab.B[k + 16][b_row] = half(0.0h);
                smem.ab.B[k + 17][b_row] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, bm0, bm1;
            simdgroup_load(a0,  &smem.ab.A[0][ks],       36);
            simdgroup_load(a1,  &smem.ab.A[8][ks],       36);
            simdgroup_load(bm0, &smem.ab.B[ks][sg_n],    72);
            simdgroup_load(bm1, &smem.ab.B[ks][sg_n + 8],72);
            simdgroup_multiply_accumulate(c[0][0], a0, bm0, c[0][0]);
            simdgroup_multiply_accumulate(c[0][1], a0, bm1, c[0][1]);
            simdgroup_multiply_accumulate(c[1][0], a1, bm0, c[1][0]);
            simdgroup_multiply_accumulate(c[1][1], a1, bm1, c[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c[0][0], &smem.C[0][sg_n    ], 64);
    simdgroup_store(c[0][1], &smem.C[0][sg_n + 8], 64);
    simdgroup_store(c[1][0], &smem.C[8][sg_n    ], 64);
    simdgroup_store(c[1][1], &smem.C[8][sg_n + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 1024; idx += 128) {
        const int lm = idx >> 6;
        const int ln = idx & 63;
        const int gm = m0 + lm;
        const int gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            store_epilogue(out, aux, size_t(gm) * p.N + gn, smem.C[lm][ln]);
        }
    }
}

// Medium Q4_0 Prefill GEMM for M = 25..48: BM = 32, BN = 64, BK = 32, 4 simdgroups (8 KB smem -> 4 TGs/core!).
kernel void g4_q4_0_gemm_32x64(device const half       *X   [[buffer(0)]],
                               device const block_q4_0 *W   [[buffer(1)]],
                               device const half       *aux [[buffer(2)]],
                               device void             *out [[buffer(3)]],
                               constant Q4GemmParams   &p   [[buffer(4)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]],
                               uint  sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            half A[32][36];
            half B[32][72];
        } ab;
        float C[32][64];
    } smem;

    const int m0     = int(tg.y) * 32;
    const int n0     = int(tg.x) * 64;
    const int n_blks = p.K >> 5;

    simdgroup_float8x8 c[2][4];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row  = int(tid >> 2);
    const int a_col0 = int(tid & 3u) * 8;
    const int b_row  = int(tid >> 1);
    const int b_half = int(tid & 1u);
    const int sg_m   = int(sg >> 1) * 16;
    const int sg_n   = int(sg & 1u) * 32;

    for (int b = 0; b < n_blks; ++b) {
        const int k0 = b << 5;
        const int gm = m0 + a_row;
        if (gm < p.M) {
            device const half4 *src4 = (device const half4 *)(X + size_t(gm) * p.K + k0 + a_col0);
            const half4 v0 = src4[0], v1 = src4[1];
            smem.ab.A[a_row][a_col0    ] = v0.x; smem.ab.A[a_row][a_col0 + 1] = v0.y;
            smem.ab.A[a_row][a_col0 + 2] = v0.z; smem.ab.A[a_row][a_col0 + 3] = v0.w;
            smem.ab.A[a_row][a_col0 + 4] = v1.x; smem.ab.A[a_row][a_col0 + 5] = v1.y;
            smem.ab.A[a_row][a_col0 + 6] = v1.z; smem.ab.A[a_row][a_col0 + 7] = v1.w;
        } else {
            _Pragma("unroll")
            for (int u = 0; u < 8; ++u) smem.ab.A[a_row][a_col0 + u] = half(0.0h);
        }

        const int gn = n0 + b_row;
        const int j0 = b_half * 4;
        if (gn < p.N) {
            const device block_q4_0 &blk = W[size_t(gn) * n_blks + b];
            const half d = blk.d;
            device const ushort *qs16 = (device const ushort *)blk.qs;
            _Pragma("unroll")
            for (int j = j0; j < j0 + 4; ++j) {
                const ushort q = qs16[j];
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = d * half(int( q        & 0xFu) - 8);
                smem.ab.B[k +  1][b_row] = d * half(int((q >>  8) & 0xFu) - 8);
                smem.ab.B[k + 16][b_row] = d * half(int((q >>  4) & 0xFu) - 8);
                smem.ab.B[k + 17][b_row] = d * half(int( q >> 12        ) - 8);
            }
        } else {
            _Pragma("unroll")
            for (int j = j0; j < j0 + 4; ++j) {
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = half(0.0h);
                smem.ab.B[k +  1][b_row] = half(0.0h);
                smem.ab.B[k + 16][b_row] = half(0.0h);
                smem.ab.B[k + 17][b_row] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &smem.ab.A[sg_m    ][ks], 36);
            simdgroup_load(a1, &smem.ab.A[sg_m + 8][ks], 36);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 bm;
                simdgroup_load(bm, &smem.ab.B[ks][sg_n + j * 8], 72);
                simdgroup_multiply_accumulate(c[0][j], a0, bm, c[0][j]);
                simdgroup_multiply_accumulate(c[1][j], a1, bm, c[1][j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(c[i][j], &smem.C[sg_m + i * 8][sg_n + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 2048; idx += 128) {
        const int lm = idx >> 6;
        const int ln = idx & 63;
        const int gm = m0 + lm;
        const int gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            store_epilogue(out, aux, size_t(gm) * p.N + gn, smem.C[lm][ln]);
        }
    }
}

// High-intensity Q4_0 Prefill GEMM for M > 48: BM = 64, BN = 64, BK = 32, 8 simdgroups (256 threads).
// Union-aliased smem = EXACTLY 16 KB -> 2 TGs resident per Apple M2 GPU core!
kernel void g4_q4_0_gemm_64x64(device const half       *X   [[buffer(0)]],
                               device const block_q4_0 *W   [[buffer(1)]],
                               device const half       *aux [[buffer(2)]],
                               device void             *out [[buffer(3)]],
                               constant Q4GemmParams   &p   [[buffer(4)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]],
                               uint  sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            half A[64][36];
            half B[32][72];
        } ab;
        float C[64][64];
    } smem;

    const int m0     = int(tg.y) * 64;
    const int n0     = int(tg.x) * 64;
    const int n_blks = p.K >> 5;

    simdgroup_float8x8 c[4][2];
    _Pragma("unroll")
    for (int i = 0; i < 4; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 2; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row  = int(tid >> 2);
    const int a_col0 = int(tid & 3u) * 8;
    const int b_row  = int(tid >> 2);
    const int b_q    = int(tid & 3u);
    const int sg_m   = int(sg >> 2) * 32;
    const int sg_n   = int(sg & 3u) * 16;

    for (int b = 0; b < n_blks; ++b) {
        const int k0 = b << 5;

        const int gm = m0 + a_row;
        if (gm < p.M) {
            device const half4 *src4 = (device const half4 *)(X + size_t(gm) * p.K + k0 + a_col0);
            const half4 v0 = src4[0], v1 = src4[1];
            smem.ab.A[a_row][a_col0    ] = v0.x; smem.ab.A[a_row][a_col0 + 1] = v0.y;
            smem.ab.A[a_row][a_col0 + 2] = v0.z; smem.ab.A[a_row][a_col0 + 3] = v0.w;
            smem.ab.A[a_row][a_col0 + 4] = v1.x; smem.ab.A[a_row][a_col0 + 5] = v1.y;
            smem.ab.A[a_row][a_col0 + 6] = v1.z; smem.ab.A[a_row][a_col0 + 7] = v1.w;
        } else {
            _Pragma("unroll")
            for (int u = 0; u < 8; ++u) smem.ab.A[a_row][a_col0 + u] = half(0.0h);
        }

        const int gn = n0 + b_row;
        const int j0 = b_q * 2;
        if (gn < p.N) {
            const device block_q4_0 &blk = W[size_t(gn) * n_blks + b];
            const half d = blk.d;
            device const ushort *qs16 = (device const ushort *)blk.qs;
            _Pragma("unroll")
            for (int j = j0; j < j0 + 2; ++j) {
                const ushort q = qs16[j];
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = d * half(int( q        & 0xFu) - 8);
                smem.ab.B[k +  1][b_row] = d * half(int((q >>  8) & 0xFu) - 8);
                smem.ab.B[k + 16][b_row] = d * half(int((q >>  4) & 0xFu) - 8);
                smem.ab.B[k + 17][b_row] = d * half(int( q >> 12        ) - 8);
            }
        } else {
            _Pragma("unroll")
            for (int j = j0; j < j0 + 2; ++j) {
                const int k = j * 2;
                smem.ab.B[k     ][b_row] = half(0.0h);
                smem.ab.B[k +  1][b_row] = half(0.0h);
                smem.ab.B[k + 16][b_row] = half(0.0h);
                smem.ab.B[k + 17][b_row] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 bm0, bm1;
            simdgroup_load(bm0, &smem.ab.B[ks][sg_n    ], 72);
            simdgroup_load(bm1, &smem.ab.B[ks][sg_n + 8], 72);
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
                simdgroup_half8x8 am;
                simdgroup_load(am, &smem.ab.A[sg_m + i * 8][ks], 36);
                simdgroup_multiply_accumulate(c[i][0], am, bm0, c[i][0]);
                simdgroup_multiply_accumulate(c[i][1], am, bm1, c[i][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("unroll")
    for (int i = 0; i < 4; ++i) {
        simdgroup_store(c[i][0], &smem.C[sg_m + i * 8][sg_n    ], 64);
        simdgroup_store(c[i][1], &smem.C[sg_m + i * 8][sg_n + 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 4096; idx += 256) {
        const int lm = idx >> 6;
        const int ln = idx & 63;
        const int gm = m0 + lm;
        const int gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            store_epilogue(out, aux, size_t(gm) * p.N + gn, smem.C[lm][ln]);
        }
    }
}

// =================================================================================================
// 5. Q/K RMSNorm + NEOX / Proportional RoPE + Linear FP16 KV Cache Writers
// =================================================================================================

struct RopeNormParams {
    int   M;
    int   n_head;
    int   hd;       // 256 or 512
    int   pos0;
    int   max_ctx;
    float eps;
    int   is_kv_cache;
    int   apply_rope;
};

kernel void g4_head_norm_rope_store(device const half       *src      [[buffer(0)]],
                                    device const float      *norm_w   [[buffer(1)]],
                                    device const float      *inv_freq [[buffer(2)]],
                                    device half             *dst      [[buffer(3)]],
                                    constant RopeNormParams &p        [[buffer(4)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  tid  [[thread_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const int head = int(tg.x);
    const int row  = int(tg.y);
    if (head >= p.n_head || row >= p.M) return;

    const int half_hd = p.hd >> 1;
    const size_t in_base = (size_t(row) * p.n_head + head) * p.hd;
    const float v0 = float(src[in_base + tid]);
    const float v1 = float(src[in_base + tid + half_hd]);

    float ss = simd_sum(v0 * v0 + v1 * v1);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint nsg = uint(half_hd >> 5);
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / float(p.hd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = part[0];
    float x0 = v0 * inv;
    float x1 = v1 * inv;
    if (p.apply_rope != 0) {
        x0 *= norm_w[tid];
        x1 *= norm_w[tid + half_hd];
        const float freq = inv_freq[tid];
        if (freq != 0.0f) {
            const float angle = float(p.pos0 + row) * freq;
            float s, c;
            s = sincos(angle, c);
            const float r0 = x0 * c - x1 * s;
            const float r1 = x0 * s + x1 * c;
            x0 = r0;
            x1 = r1;
        }
    }

    const size_t out_base = (p.is_kv_cache != 0)
        ? (size_t(head) * p.max_ctx + size_t(p.pos0 + row)) * p.hd
        : in_base;
    dst[out_base + tid]           = half(x0);
    dst[out_base + tid + half_hd] = half(x1);
}

// =================================================================================================
// 6. GQA Causal / SWA-512 Attention (scale = 1.0): Decode (4-sg split) & Prefill (Zero-TG-Mem half4)
// =================================================================================================

struct AttnParams {
    int M;
    int n_head;     // 8
    int n_head_kv;  // 2
    int hd;         // 256 or 512
    int pos0;
    int max_ctx;
    int window;     // 512 for SWA, 0 for Global
    int pad;
};

// Flash-Decoding for small M (1..15): 4 simdgroups cooperate across KV time steps.
kernel void g4_gqa_attention(device const half   *Q       [[buffer(0)]],
                             device const half   *K_cache [[buffer(1)]],
                             device const half   *V_cache [[buffer(2)]],
                             device half         *O       [[buffer(3)]],
                             constant AttnParams &p       [[buffer(4)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint  tid  [[thread_index_in_threadgroup]],
                             uint  lane [[thread_index_in_simdgroup]],
                             uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const int qh  = int(tg.x);
    const int row = int(tg.y);
    if (qh >= p.n_head || row >= p.M) return;

    const int kvh     = qh / (p.n_head / p.n_head_kv);
    const int q_pos   = p.pos0 + row;
    const int t_start = (p.window > 0 && q_pos >= p.window) ? (q_pos - p.window + 1) : 0;
    const int t_end   = q_pos + 1;

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4][512];

    const int hd4 = p.hd >> 2;
    const int per_lane4 = hd4 >> 5; // 2 for hd=256, 4 for hd=512
    device const half4 *Q4 = (device const half4 *)(Q + (size_t(row) * p.n_head + qh) * p.hd);

    float4 q_reg[4];
    float4 o_reg[4];
    for (int u = 0; u < per_lane4; ++u) {
        q_reg[u] = float4(Q4[int(lane) + (u << 5)]);
        o_reg[u] = float4(0.0f);
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    device const half4 *K_head4 = (device const half4 *)(K_cache + size_t(kvh) * p.max_ctx * p.hd);
    device const half4 *V_head4 = (device const half4 *)(V_cache + size_t(kvh) * p.max_ctx * p.hd);

    for (int t = t_start + int(sg); t < t_end; t += 4) {
        device const half4 *kt4 = K_head4 + size_t(t) * hd4;
        float dot_q_k = 0.0f;
        for (int u = 0; u < per_lane4; ++u) {
            dot_q_k += dot(q_reg[u], float4(kt4[int(lane) + (u << 5)]));
        }
        const float score = simd_sum(dot_q_k);
        const float m_new = max(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp(m_val - m_new);
        const float prob  = fast::exp(score - m_new);
        l_val = l_val * alpha + prob;
        m_val = m_new;

        device const half4 *vt4 = V_head4 + size_t(t) * hd4;
        for (int u = 0; u < per_lane4; ++u) {
            o_reg[u] = fma(prob, float4(vt4[int(lane) + (u << 5)]), o_reg[u] * alpha);
        }
    }

    if (lane == 0) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
    for (int u = 0; u < per_lane4; ++u) {
        const int d4 = (int(lane) + (u << 5)) * 4;
        sg_o[sg][d4    ] = o_reg[u].x;
        sg_o[sg][d4 + 1] = o_reg[u].y;
        sg_o[sg][d4 + 2] = o_reg[u].z;
        sg_o[sg][d4 + 3] = o_reg[u].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_all = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
    float w_sg[4];
    float l_all = 0.0f;
    for (int s = 0; s < 4; ++s) {
        w_sg[s] = (sg_m[s] == -INFINITY) ? 0.0f : fast::exp(sg_m[s] - m_all);
        l_all  += sg_l[s] * w_sg[s];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    device half *O_row = O + (size_t(row) * p.n_head + qh) * p.hd;
    for (int d = int(tid); d < p.hd; d += 128) {
        const float val = (sg_o[0][d] * w_sg[0] +
                           sg_o[1][d] * w_sg[1] +
                           sg_o[2][d] * w_sg[2] +
                           sg_o[3][d] * w_sg[3]) * inv_l;
        O_row[d] = half(val);
    }
}

// Zero-TG-Memory Vectorized half4 GQA Prefill Attention for M >= 16!
// 1 simdgroup (32 threads) per (q_head, row): ZERO threadgroup memory, ZERO barriers, max occupancy!
// Grid: (n_head, (M + 3) / 4, 1), TG: (128, 1, 1) (4 simdgroups = 4 query rows per TG!).
kernel void g4_gqa_attn_prefill(device const half   *Q       [[buffer(0)]],
                                device const half   *K_cache [[buffer(1)]],
                                device const half   *V_cache [[buffer(2)]],
                                device half         *O       [[buffer(3)]],
                                constant AttnParams &p       [[buffer(4)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint  lane [[thread_index_in_simdgroup]],
                                uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const int qh  = int(tg.x);
    const int row = int(tg.y) * 4 + int(sg);
    if (qh >= p.n_head || row >= p.M) return;

    const int kvh     = qh / (p.n_head / p.n_head_kv);
    const int q_pos   = p.pos0 + row;
    const int t_start = (p.window > 0 && q_pos >= p.window) ? (q_pos - p.window + 1) : 0;
    const int t_end   = q_pos + 1;

    const int hd4 = p.hd >> 2;
    const int per_lane4 = hd4 >> 5; // 2 for hd=256, 4 for hd=512
    device const half4 *Q4 = (device const half4 *)(Q + (size_t(row) * p.n_head + qh) * p.hd);

    float4 q_reg[4];
    float4 o_reg[4];
    for (int u = 0; u < per_lane4; ++u) {
        q_reg[u] = float4(Q4[int(lane) + (u << 5)]);
        o_reg[u] = float4(0.0f);
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    device const half4 *K_head4 = (device const half4 *)(K_cache + size_t(kvh) * p.max_ctx * p.hd);
    device const half4 *V_head4 = (device const half4 *)(V_cache + size_t(kvh) * p.max_ctx * p.hd);

    for (int t = t_start; t < t_end; ++t) {
        device const half4 *kt4 = K_head4 + size_t(t) * hd4;
        float dot_q_k = 0.0f;
        for (int u = 0; u < per_lane4; ++u) {
            dot_q_k += dot(q_reg[u], float4(kt4[int(lane) + (u << 5)]));
        }
        const float score = simd_sum(dot_q_k);
        const float m_new = max(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp(m_val - m_new);
        const float prob  = fast::exp(score - m_new);
        l_val = l_val * alpha + prob;
        m_val = m_new;

        device const half4 *vt4 = V_head4 + size_t(t) * hd4;
        for (int u = 0; u < per_lane4; ++u) {
            o_reg[u] = fma(prob, float4(vt4[int(lane) + (u << 5)]), o_reg[u] * alpha);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device half4 *O4 = (device half4 *)(O + (size_t(row) * p.n_head + qh) * p.hd);
    for (int u = 0; u < per_lane4; ++u) {
        O4[int(lane) + (u << 5)] = half4(o_reg[u] * inv_l);
    }
}

// =================================================================================================
// 7. Tied Q6_K LM Head: TG-Cached Single-Row (5KB -> 6 TGs/core!) & Specialized Multi-Row (<=15KB!)
// =================================================================================================

struct LmHeadParams {
    int   M;
    int   n_vocab;  // 262144
    int   K;        // 2560 (10 Q6_K blocks)
    int   n_parts;  // 2048
    float softcap;  // 30.0
};

// Single-row Q6_K LM Head (M = 1): 5 KB TG cache -> 6 TGs/core, saturates 100 GB/s (~5.5 ms!).
kernel void g4_lm_head_q6k_1(device const half       *H        [[buffer(0)]],
                             device const block_q6_K *W        [[buffer(1)]],
                             device ArgmaxPair       *partials [[buffer(2)]],
                             device float            *logits   [[buffer(3)]],
                             constant LmHeadParams   &p        [[buffer(4)]],
                             uint tg_x [[threadgroup_position_in_grid]],
                             uint tid  [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup half xtg[2560];
    for (int k = int(tid); k < p.K; k += 128) xtg[k] = H[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_blks      = p.K >> 8;
    const int rows_per_tg = (p.n_vocab + p.n_parts - 1) / p.n_parts;
    const int v_start     = int(tg_x) * rows_per_tg;
    const int v_end       = min(v_start + rows_per_tg, p.n_vocab);
    const int l           = int(lane);
    const int is          = l >> 4;

    float best_val = -INFINITY;
    int   best_idx = 0;

    for (int v = v_start + int(sg); v < v_end; v += 4) {
        device const block_q6_K *w_row = W + size_t(v) * n_blks;
        float acc = 0.0f;
        for (int b = 0; b < n_blks; ++b) {
            const device block_q6_K &blk = w_row[b];
            const float d = float(blk.d);
            const int x_base = b << 8;
            float bs = 0.0f;
            _Pragma("unroll")
            for (int h = 0; h < 2; ++h) {
                const device uchar *ql = blk.ql + h * 64;
                const device uchar *qh = blk.qh + h * 32;
                const device char  *sc = blk.scales + h * 8;
                const float w1 = float(sc[is + 0]) * float(int((ql[l]      & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                const float w2 = float(sc[is + 2]) * float(int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                const float w3 = float(sc[is + 4]) * float(int((ql[l]      >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                const float w4 = float(sc[is + 6]) * float(int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);

                const int xb = x_base + h * 128 + l;
                bs = fma(w1, float(xtg[xb +  0]), bs);
                bs = fma(w2, float(xtg[xb + 32]), bs);
                bs = fma(w3, float(xtg[xb + 64]), bs);
                bs = fma(w4, float(xtg[xb + 96]), bs);
            }
            acc = fma(d, bs, acc);
        }
        const float logit = simd_sum(acc);
        if (lane == 0) {
            if (FULL_LOGITS_) {
                const float sc_val = (p.softcap > 0.0f)
                    ? (p.softcap * tanh(clamp(logit / p.softcap, -15.0f, 15.0f)))
                    : logit;
                logits[v] = sc_val;
            }
            if (logit > best_val) {
                best_val = logit;
                best_idx = v;
            }
        }
    }

    if (!FULL_LOGITS_) {
        threadgroup ArgmaxPair sg_best[4];
        if (lane == 0) sg_best[sg] = { best_val, best_idx };
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            ArgmaxPair winner = sg_best[0];
            for (int s = 1; s < 4; ++s) {
                if (sg_best[s].val > winner.val) winner = sg_best[s];
            }
            partials[tg_x] = winner;
        }
    }
}

// Block-Tiled Multi-Row Single-Pass Q6_K LM Head for ANY VERIF_M_ in 2..=6!
// Streams 1 Q6_K block (256 halfs) at a time into `x_blk[6][256]` = ONLY 3 KB TG memory (8 TGs/core!)
// while reading the 550 MB Q6_K embedding table ONLY ONCE across all M rows!
kernel void g4_lm_head_q6k_multi(device const half       *H        [[buffer(0)]],
                                 device const block_q6_K *W        [[buffer(1)]],
                                 device ArgmaxPair       *partials [[buffer(2)]],
                                 constant LmHeadParams   &p        [[buffer(3)]],
                                 uint tg_x [[threadgroup_position_in_grid]],
                                 uint tid  [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup half x_blk[6][256]; // ONLY 3 KB TG memory -> max GPU occupancy!

    const int n_blks      = p.K >> 8; // 10
    const int rows_per_tg = (p.n_vocab + p.n_parts - 1) / p.n_parts;
    const int v_start     = int(tg_x) * rows_per_tg;
    const int v_end       = min(v_start + rows_per_tg, p.n_vocab);
    const int l           = int(lane);
    const int is          = l >> 4;

    float bv[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int   bi[6] = {0, 0, 0, 0, 0, 0};

    // Process 16 vocab rows per outer tile (4 rows per simdgroup), streaming K in 256-elem Q6_K blocks.
    for (int v_base = v_start; v_base < v_end; v_base += 16) {
        float acc[4][6];
        _Pragma("unroll")
        for (int r = 0; r < 4; ++r)
            _Pragma("unroll")
            for (int m = 0; m < VERIF_M_; ++m)
                acc[r][m] = 0.0f;

        for (int b = 0; b < n_blks; ++b) {
            const int x_base = b << 8;
            _Pragma("unroll")
            for (int m = 0; m < VERIF_M_; ++m) {
                device const half *hr = H + size_t(m) * p.K + x_base;
                x_blk[m][tid      ] = hr[tid      ];
                x_blk[m][tid + 128] = hr[tid + 128];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (int r = 0; r < 4; ++r) {
                const int v = v_base + int(sg) * 4 + r;
                if (v < v_end) {
                    const device block_q6_K &blk = W[size_t(v) * n_blks + b];
                    const float d = float(blk.d);
                    float s[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    _Pragma("unroll")
                    for (int h = 0; h < 2; ++h) {
                        const device uchar *ql = blk.ql + h * 64;
                        const device uchar *qh = blk.qh + h * 32;
                        const device char  *sc = blk.scales + h * 8;
                        const float w1 = float(sc[is + 0]) * float(int((ql[l]      & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                        const float w2 = float(sc[is + 2]) * float(int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                        const float w3 = float(sc[is + 4]) * float(int((ql[l]      >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                        const float w4 = float(sc[is + 6]) * float(int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);

                        const int xb = h * 128 + l;
                        _Pragma("unroll")
                        for (int m = 0; m < VERIF_M_; ++m) {
                            s[m] = fma(w1, float(x_blk[m][xb]),
                                   fma(w2, float(x_blk[m][xb + 32]),
                                   fma(w3, float(x_blk[m][xb + 64]),
                                   fma(w4, float(x_blk[m][xb + 96]), s[m]))));
                        }
                    }
                    _Pragma("unroll")
                    for (int m = 0; m < VERIF_M_; ++m) acc[r][m] = fma(d, s[m], acc[r][m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        _Pragma("unroll")
        for (int r = 0; r < 4; ++r) {
            const int v = v_base + int(sg) * 4 + r;
            if (v < v_end) {
                _Pragma("unroll")
                for (int m = 0; m < VERIF_M_; ++m) {
                    const float logit = simd_sum(acc[r][m]);
                    if (lane == 0 && logit > bv[m]) {
                        bv[m] = logit;
                        bi[m] = v;
                    }
                }
            }
        }
    }

    threadgroup ArgmaxPair sg_best[6][4];
    if (lane == 0) {
        _Pragma("unroll")
        for (int m = 0; m < VERIF_M_; ++m) sg_best[m][sg] = { bv[m], bi[m] };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(VERIF_M_)) {
        const int m = int(tid);
        ArgmaxPair w = sg_best[m][0];
        for (int s = 1; s < 4; ++s) {
            if (sg_best[m][s].val > w.val) w = sg_best[m][s];
        }
        partials[size_t(m) * p.n_parts + tg_x] = w;
    }
}

// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void g4_lm_head_reduce(device const ArgmaxPair *partials [[buffer(0)]],
                              device uint             *out_toks [[buffer(1)]],
                              constant int            &n_parts  [[buffer(2)]],
                              uint row  [[threadgroup_position_in_grid]],
                              uint tid  [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]])
{
    device const ArgmaxPair *pr = partials + size_t(row) * n_parts;
    float best_val = -INFINITY;
    int   best_idx = 0;
    for (int i = int(tid); i < n_parts; i += 256) {
        const ArgmaxPair cand = pr[i];
        if (cand.val > best_val) {
            best_val = cand.val;
            best_idx = cand.idx;
        }
    }

    threadgroup ArgmaxPair sg_best[8];
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_val, off);
        const int   oi = simd_shuffle_down(best_idx, off);
        if (ov > best_val) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) sg_best[sg] = { best_val, best_idx };
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ArgmaxPair winner = sg_best[0];
        for (int s = 1; s < 8; ++s) {
            if (sg_best[s].val > winner.val) winner = sg_best[s];
        }
        out_toks[row] = uint(winner.idx);
    }
}
