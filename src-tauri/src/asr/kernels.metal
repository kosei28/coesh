// Koe ASR Metal 4.0 Compute Kernels for Cohere Transcribe 2 (Nano 450M & Full 2B).
//
// Architecture highlights:
// - GPU 512-point Radix-2 Cooley-Tukey FFT + sparse Slaney mel filterbank + standardization.
// - Per-row symmetric INT8 encoder linear weights multiplied via Metal 4 mpp::tensor_ops::matmul2d
//   (FP16 activations x INT8 weights -> FP32 accumulators) with fused register-level epilogues
//   (SwiGLU, GLU, SiLU, residual add, float store).
// - Generalized FlashAttention-2 bidirectional encoder attention (HD=96 for Nano, HD=160 for 2B)
//   using simdgroup_half8x8 and fast::exp2 online softmax.
// - Register-tiled 1D depthwise convolution (K=9, folded BatchNorm + SiLU).
// - Asymmetric Q4 group-32 quantized decoder with fused RMSNorm, fused SwiGLU, fused LM-head
//   partial argmax reduction, GPU-side token selection + embedding reload, and shared-memory
//   cancellation / early-stop flag so the CPU never stalls per token.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int EPI [[function_constant(0)]];
constant bool HAS_BIAS [[function_constant(1)]];
constant bool GATED [[function_constant(2)]];
constant bool FUSED_NORM [[function_constant(3)]];

constant bool GATED_ = is_function_constant_defined(GATED) ? GATED : false;
constant bool FUSED_NORM_ = is_function_constant_defined(FUSED_NORM) ? FUSED_NORM : false;

constant int EPI_STORE    = 0;
constant int EPI_SWIGLU   = 1;
constant int EPI_GLU      = 2;
constant int EPI_SILU     = 3;
constant int EPI_RESIDUAL = 4;
constant int EPI_FLOAT    = 5;
constant int EPI_ARGMAX   = 6;

constant int MAX_PROMPT_ROWS = 8;

inline float silu_f(float x) { return x / (1.0f + fast::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + fast::exp(-x)); }

struct DecState {
    int pos;        // index of last fed token
    int done;       // non-zero on EOS, maxLen, or cooperative CPU cancel
    int promptLen;
    int maxLen;
    int eos;
    int pad[3];
};

struct ArgmaxPair {
    float val;
    int idx;
};

inline bool is_stopped(device const DecState *st) {
    return GATED_ && (st->done != 0);
}

// =================================================================================================
// 1. GPU Log-Mel Spectrogram Frontend (512-pt Radix-2 FFT + Sparse Slaney Mel Filterbank)
// =================================================================================================

struct MelParams {
    int n_samples;
    int n_frames;
    float preemphasis;
    float log_eps;
};

inline float load_windowed_sample(device const float *audio,
                                  device const float *window,
                                  int center,
                                  int idx,
                                  int n_samples,
                                  float preemph)
{
    const int k = idx - 56; // pad_left = (512 - 400) / 2
    if (k < 0 || k >= 400) return 0.0f;
    const int src = center - 200 + k;
    if (src < 0 || src >= n_samples) return 0.0f;
    const float pre = (src == 0) ? audio[0] : (audio[src] - preemph * audio[src - 1]);
    return pre * window[k];
}

// 1 threadgroup (256 threads) per STFT frame.
kernel void fft_mel_frames(device const float *audio [[buffer(0)]],
                           device const float *window [[buffer(1)]],
                           device const float *mel_fb [[buffer(2)]],   // [128][257]
                           device const ushort2 *mel_span [[buffer(3)]], // [128] (start, end)
                           device float *mel_out [[buffer(4)]],        // [n_frames][128]
                           constant MelParams &p [[buffer(5)]],
                           uint f [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]])
{
    if (int(f) >= p.n_frames) return;
    threadgroup float re[512];
    threadgroup float im[512];

    const int center = int(f) * 160;
    const uint idx0 = tid;
    const uint idx1 = tid + 256u;
    const uint br0 = reverse_bits(idx0) >> 23;
    const uint br1 = reverse_bits(idx1) >> 23;

    re[br0] = load_windowed_sample(audio, window, center, int(idx0), p.n_samples, p.preemphasis);
    im[br0] = 0.0f;
    re[br1] = load_windowed_sample(audio, window, center, int(idx1), p.n_samples, p.preemphasis);
    im[br1] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9 radix-2 Cooley-Tukey butterfly stages (2^9 = 512)
    for (uint s = 0; s < 9; ++s) {
        const uint half_len = 1u << s;
        const uint group = tid >> s;
        const uint j = tid & (half_len - 1u);
        const uint i0 = (group << (s + 1)) + j;
        const uint i1 = i0 + half_len;

        const float angle = -M_PI_F * float(j) / float(half_len);
        float c;
        const float sn = sincos(angle, c);

        const float r0 = re[i0], m0 = im[i0];
        const float r1 = re[i1], m1 = im[i1];
        const float tr = fma(r1, c, -m1 * sn);
        const float ti = fma(r1, sn, m1 * c);

        re[i0] = r0 + tr;
        im[i0] = m0 + ti;
        re[i1] = r0 - tr;
        im[i1] = m0 - ti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Power spectrum bins 0..256 (stored back into re[0..256])
    const float p0 = fma(re[tid], re[tid], im[tid] * im[tid]);
    const float p256 = (tid == 0) ? fma(re[256], re[256], im[256] * im[256]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    re[tid] = p0;
    if (tid == 0) re[256] = p256;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sparse Slaney mel projection + log
    if (tid < 128u) {
        const ushort2 sp = mel_span[tid];
        device const float *row = mel_fb + tid * 257u;
        float acc = 0.0f;
        for (uint k = sp.x; k < sp.y; ++k) {
            acc = fma(re[k], row[k], acc);
        }
        mel_out[f * 128u + tid] = log(acc + p.log_eps);
    }
}

// Per-mel-bin mean and 1 / (unbiased_std + eps). 128 threadgroups x 256 threads.
kernel void mel_norm_stats(device const float *mel [[buffer(0)]],
                           device float2 *stats [[buffer(1)]],
                           constant int &T [[buffer(2)]],
                           constant float &eps [[buffer(3)]],
                           uint b [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    float s = 0.0f;
    for (int t = int(tid); t < T; t += 256) {
        s += mel[t * 128 + int(b)];
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (int g = 0; g < 8; ++g) total += part[g];
    const float mean = (T > 0) ? (total / float(T)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v = 0.0f;
    for (int t = int(tid); t < T; t += 256) {
        const float d = mel[t * 128 + int(b)] - mean;
        v = fma(d, d, v);
    }
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        if (T > 1) {
            float var = 0.0f;
            for (int g = 0; g < 8; ++g) var += part[g];
            stats[b] = float2(mean, 1.0f / (sqrt(var / float(T - 1)) + eps));
        } else {
            stats[b] = float2(mean, 1.0f);
        }
    }
}

// =================================================================================================
// 2. Subsampler (3x3 stride-2 convs, channel-last [T, F, 256])
// =================================================================================================

// Fused normalized mel + conv0 (1 -> 256, 3x3 s=2 p=1) + SiLU.
// 1 threadgroup (256 threads, one per output channel) per spatial (f, t) position:
// threads 0..8 load & normalize the 3x3 mel patch ONCE into threadgroup memory (256x less global mel traffic!).
kernel void sub_conv0(device const float *mel [[buffer(0)]],
                      device const float *w [[buffer(1)]],     // [256][9]
                      device const float *b [[buffer(2)]],     // [256]
                      device half *y [[buffer(3)]],            // [T1][64][256]
                      constant int2 &dims [[buffer(4)]],       // (valid_frames, T1)
                      device const float2 *stats [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]])
{
    const int f = int(tg.x);
    const int t = int(tg.y);
    if (f >= 64 || t >= dims.y) return;

    threadgroup float patch[9];
    if (tid < 9u) {
        const int dt = int(tid) / 3;
        const int df = int(tid) % 3;
        const int ti = 2 * t + dt - 1;
        const int fi = 2 * f + df - 1;
        float v = 0.0f;
        if (ti >= 0 && ti < dims.x && fi >= 0 && fi < 128) {
            const float2 st = stats[fi];
            v = (mel[ti * 128 + fi] - st.x) * st.y;
        }
        patch[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c = int(tid);
    device const float *wc = w + c * 9;
    float acc = b[c];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) {
        acc = fma(wc[k], patch[k], acc);
    }
    y[(t * 64 + f) * 256 + c] = half(silu_f(acc));
}

// Depthwise 3x3 stride-2 conv, no activation (pointwise conv after it applies SiLU).
// dims = (Ti, To, Fi).
kernel void sub_dw(device const half *x [[buffer(0)]],
                   device const float *w [[buffer(1)]],
                   device const float *b [[buffer(2)]],
                   device half *y [[buffer(3)]],
                   constant int3 &dims [[buffer(4)]],
                   uint3 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    const int Ti = dims.x, To = dims.y, Fi = dims.z, Fo = Fi / 2;
    if (c >= 256 || f >= Fo || t >= To) return;
    float acc = b[c];
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        if (ti < 0 || ti >= Ti) continue;
        for (int df = 0; df < 3; ++df) {
            const int fi = 2 * f + df - 1;
            if (fi < 0 || fi >= Fi) continue;
            acc = fma(w[c * 9 + dt * 3 + df], float(x[(ti * Fi + fi) * 256 + c]), acc);
        }
    }
    y[(t * Fo + f) * 256 + c] = half(acc);
}

// =================================================================================================
// 3. Vectorized FP32 -> FP16 RMSNorm (D must be a multiple of 4)
// =================================================================================================

struct NormParams {
    int D;
    float eps;
};

kernel void rmsnorm_vec4(device const float *x [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device half *y [[buffer(2)]],
                         constant NormParams &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    const int D4 = p.D >> 2;
    device const float4 *xr = (device const float4 *)(x + size_t(row) * p.D);
    device const float4 *wr = (device const float4 *)w;
    device half4 *yr = (device half4 *)(y + size_t(row) * p.D);

    float ss = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        const float4 v = xr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint nsg = (tpg + 31u) >> 5;
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(p.D) + p.eps);
    for (int i = int(tid); i < D4; i += int(tpg)) {
        yr[i] = half4(xr[i] * inv * wr[i]);
    }
}

// =================================================================================================
// 4. Metal 4 INT8-Weight Sequence GEMM with Fused Register Epilogues
//    Y[M, N] = X_f16[M, K] * (W_i8[N, K] * scale[N])^T + epilogue
// =================================================================================================

struct GemmParams {
    int M, N, K;
    float res_scale;
};

template <int TM, int TN, int NSG>
kernel void gemm_i8(device const half *X [[buffer(0)]],
                    device const int8_t *W [[buffer(1)]],
                    device const float *scale [[buffer(2)]],
                    device const float *bias [[buffer(3)]],
                    device void *out [[buffer(4)]],
                    constant GemmParams &p [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]])
{
    const bool paired = (EPI == EPI_SWIGLU || EPI == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(mX, mW, acc);

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i)
            if (acc2.is_valid_element(i)) acc2[i] = 0.0f;
        op.run(mX, mW2, acc2);

        device half *Y = (device half *)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (n >= p.N || m >= p.M) continue;
            float a = acc[i] * scale[n];
            float b = acc2[i] * scale[n + p.N];
            if (HAS_BIAS) {
                a += bias[n];
                b += bias[n + p.N];
            }
            Y[size_t(m) * p.N + n] = half(EPI == EPI_SWIGLU ? silu_f(a) * b : a * sigmoid_f(b));
        }
        return;
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (n >= p.N || m >= p.M) continue;
        float y = acc[i] * scale[n];
        if (HAS_BIAS) y += bias[n];
        const size_t off = size_t(m) * p.N + n;
        if (EPI == EPI_RESIDUAL) {
            ((device float *)out)[off] = fma(p.res_scale, y, ((device float *)out)[off]);
        } else if (EPI == EPI_FLOAT) {
            ((device float *)out)[off] = y;
        } else {
            ((device half *)out)[off] = half(EPI == EPI_SILU ? silu_f(y) : y);
        }
    }
}

template [[host_name("gemm_i8_16x32_2")]]  kernel void gemm_i8<16, 32, 2>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_16x64_4")]]  kernel void gemm_i8<16, 64, 4>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_32x32_2")]]  kernel void gemm_i8<32, 32, 2>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_32x64_4")]]  kernel void gemm_i8<32, 64, 4>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_64x32_4")]]  kernel void gemm_i8<64, 32, 4>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_64x64_4")]]  kernel void gemm_i8<64, 64, 4>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_32x128_4")]] kernel void gemm_i8<32, 128, 4>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);
template [[host_name("gemm_i8_64x64_8")]]  kernel void gemm_i8<64, 64, 8>(device const half *, device const int8_t *, device const float *, device const float *, device void *, constant GemmParams &, uint2);

// =================================================================================================
// 5. Encoder QK RMSNorm + RoPE (Templated for HD=96 Nano, HD=160 2B, HD=128 Cross-KV)
// =================================================================================================

struct QkNormRopeParams {
    int rowStride;
    int qHeads;
    int kHeads;
    int qOff;
    int kOff;
    int pos0;
    int applyRope;
    float eps;
};

template <int HD>
kernel void qk_norm_rope(device half *buf [[buffer(0)]],
                         device const float *qw [[buffer(1)]],
                         device const float *kw [[buffer(2)]],
                         device const float *cosT [[buffer(3)]],
                         device const float *sinT [[buffer(4)]],
                         constant QkNormRopeParams &p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]])
{
    constexpr int PER = HD / 32;
    constexpr int HALF = HD / 2;
    threadgroup float scratch[HD];

    const int row = int(tg.x);
    const int h = int(tg.y);
    const bool isQ = h < p.qHeads;
    device half *v = buf + size_t(row) * p.rowStride + (isQ ? p.qOff + h * HD : p.kOff + (h - p.qHeads) * HD);
    device const float *w = isQ ? qw : kw;

    float x[PER];
    float ss = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const float val = float(v[lane + 32 * i]);
        x[i] = val;
        ss = fma(val, val, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(HD) + p.eps);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        x[i] = x[i] * inv * w[d];
        scratch[d] = x[i];
    }
    if (p.applyRope != 0) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int pos = p.pos0 + row;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            const int f = (d < HALF) ? d : (d - HALF);
            const float c = cosT[pos * HALF + f];
            const float s = sinT[pos * HALF + f];
            const float partner = (d < HALF) ? -scratch[d + HALF] : scratch[d - HALF];
            x[i] = fma(x[i], c, partner * s);
        }
    }
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        v[lane + 32 * i] = half(x[i]);
    }
}

template [[host_name("qk_norm_rope_96")]]  kernel void qk_norm_rope<96>(device half *, device const float *, device const float *, device const float *, device const float *, constant QkNormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope_128")]] kernel void qk_norm_rope<128>(device half *, device const float *, device const float *, device const float *, device const float *, constant QkNormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope_160")]] kernel void qk_norm_rope<160>(device half *, device const float *, device const float *, device const float *, device const float *, constant QkNormRopeParams &, uint2, uint);

// =================================================================================================
// 6. Bidirectional Encoder FlashAttention-2 (Templated for Nano HD=96/BK=32 & 2B HD=160/BK=16)
// =================================================================================================

template <int HD, int D, int BK>
kernel void flash_attn_enc(device const half *qkv [[buffer(0)]], // [T(+32 pad), 3*D]
                           device half *out [[buffer(1)]],       // [T, D]
                           constant int &T [[buffer(2)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int ST = 3 * D;
    constexpr int DT = HD / 8;
    constexpr int KT = BK / 8;
    constexpr int COLS_PER_LANE = BK / 4; // 8 for BK=32, 4 for BK=16

    const int h = int(tg.y);
    const int q0 = int(tg.x) * 32 + int(sg) * 8;

    threadgroup half kv[2 * BK * HD];
    threadgroup float scores[4][8 * BK];
    threadgroup half probs[4][8 * BK];
    threadgroup float diag[4][64];
    threadgroup half *Ks = kv;
    threadgroup half *Vs = kv + BK * HD;

    simdgroup_half8x8 Q[DT];
    _Pragma("unroll")
    for (int d = 0; d < DT; ++d) {
        simdgroup_load(Q[d], qkv + size_t(q0) * ST + h * HD + d * 8, ST);
    }
    simdgroup_float8x8 O[DT];
    _Pragma("unroll")
    for (int d = 0; d < DT; ++d) {
        O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Pre-multiply scale by log2(e) so softmax uses hardware-fast exp2()
    const float scale_log2e = rsqrt(float(HD)) * M_LOG2E_F;
    const int r = int(lane) / 4;
    const int c0 = (int(lane) % 4) * COLS_PER_LANE;
    float m = -1e30f;
    float l = 0.0f;

    for (int k0 = 0; k0 < T; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < BK * (HD / 4); i += 128) {
            const int row = i / (HD / 4);
            const int col = (i % (HD / 4)) * 4;
            const int j = k0 + row;
            half4 kk = half4(0);
            half4 vv = half4(0);
            if (j < T) {
                kk = *(device const half4 *)(qkv + size_t(j) * ST + D + h * HD + col);
                vv = *(device const half4 *)(qkv + size_t(j) * ST + 2 * D + h * HD + col);
            }
            *(threadgroup half4 *)(Ks + row * HD + col) = kk;
            *(threadgroup half4 *)(Vs + row * HD + col) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S (8 x BK) = Q (8 x HD) * K^T (HD x BK)
        _Pragma("unroll")
        for (int jt = 0; jt < KT; ++jt) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (int d = 0; d < DT; ++d) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, Ks + jt * 8 * HD + d * 8, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, Q[d], kt, acc);
            }
            simdgroup_store(acc, scores[sg] + jt * 8, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online exp2 softmax across the 4 lanes owning row r
        float sv[COLS_PER_LANE];
        float mx = -1e30f;
        _Pragma("unroll")
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const bool valid = (k0 + c0 + c) < T;
            sv[c] = valid ? (scores[sg][r * BK + c0 + c] * scale_log2e) : -1e30f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);
        const float corr = fast::exp2(m - mn);

        float sum = 0.0f;
        _Pragma("unroll")
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const bool valid = (k0 + c0 + c) < T;
            const float pk = valid ? fast::exp2(sv[c] - mn) : 0.0f;
            probs[sg][r * BK + c0 + c] = half(pk);
            sum += pk;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = fma(l, corr, sum);
        m = mn;

        if ((lane & 3u) == 0u) {
            _Pragma("unroll")
            for (int c = 0; c < 8; ++c) diag[sg][r * 8 + c] = (c == r) ? corr : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(corr) * O + P (8 x BK) * V (BK x HD)
        simdgroup_float8x8 dm;
        simdgroup_load(dm, diag[sg], 8);
        simdgroup_half8x8 P[KT];
        _Pragma("unroll")
        for (int kt = 0; kt < KT; ++kt) {
            simdgroup_load(P[kt], probs[sg] + kt * 8, BK);
        }
        _Pragma("unroll")
        for (int d = 0; d < DT; ++d) {
            simdgroup_multiply(O[d], dm, O[d]);
            _Pragma("unroll")
            for (int kt = 0; kt < KT; ++kt) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, Vs + kt * 8 * HD + d * 8, HD);
                simdgroup_multiply_accumulate(O[d], P[kt], vt, O[d]);
            }
        }
    }

    // Final normalization O / l and writeback (reusing kv threadgroup storage)
    if ((lane & 3u) == 0u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        _Pragma("unroll")
        for (int c = 0; c < 8; ++c) diag[sg][r * 8 + c] = (c == r) ? inv_l : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, diag[sg], 8);

    if (BK >= 32) {
        threadgroup float *o = (threadgroup float *)kv + sg * 8 * HD;
        _Pragma("unroll")
        for (int d = 0; d < DT; ++d) {
            simdgroup_multiply(O[d], dm, O[d]);
            simdgroup_store(O[d], o + d * 8, HD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < 8 * HD; i += 32) {
            const int row = i / HD;
            const int col = i % HD;
            const int t = q0 + row;
            if (t < T) out[size_t(t) * D + h * HD + col] = half(o[i]);
        }
    } else {
        // BK == 16: kv holds 2 simdgroups of float[8*HD] at a time -> 2 half-passes
        for (uint pass = 0; pass < 2; ++pass) {
            const uint base_sg = pass * 2;
            if (sg >= base_sg && sg < base_sg + 2) {
                threadgroup float *o = (threadgroup float *)kv + (sg - base_sg) * 8 * HD;
                _Pragma("unroll")
                for (int d = 0; d < DT; ++d) {
                    simdgroup_multiply(O[d], dm, O[d]);
                    simdgroup_store(O[d], o + d * 8, HD);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = int(lane); i < 8 * HD; i += 32) {
                    const int row = i / HD;
                    const int col = i % HD;
                    const int t = q0 + row;
                    if (t < T) out[size_t(t) * D + h * HD + col] = half(o[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("flash_attn_enc_96")]]  kernel void flash_attn_enc<96, 768, 32>(device const half *, device half *, constant int &, uint2, uint, uint, uint);
template [[host_name("flash_attn_enc_160")]] kernel void flash_attn_enc<160, 1280, 32>(device const half *, device half *, constant int &, uint2, uint, uint, uint);

// =================================================================================================
// 7. Register-Tiled 1D Depthwise Convolution (K=9, pad=4, folded BatchNorm + SiLU)
// =================================================================================================

// Each thread handles 1 channel x 4 consecutive time frames using a 12-sample register window.
kernel void dwconv_silu_tiled(device const half *g [[buffer(0)]], // [T, D]
                              device const float *w [[buffer(1)]], // [D, 9]
                              device const float *b [[buffer(2)]], // [D]
                              device half *y [[buffer(3)]],        // [T, D]
                              constant int2 &td [[buffer(4)]],     // (T, D)
                              uint2 gid [[thread_position_in_grid]])
{
    const int T = td.x, D = td.y;
    const int c = int(gid.x);
    const int t0 = int(gid.y) * 4;
    if (c >= D || t0 >= T) return;

    float wt[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) wt[k] = w[c * 9 + k];
    const float bias = b[c];

    float win[12];
    _Pragma("unroll")
    for (int i = 0; i < 12; ++i) {
        const int s = t0 + i - 4;
        win[i] = (s >= 0 && s < T) ? float(g[size_t(s) * D + c]) : 0.0f;
    }

    _Pragma("unroll")
    for (int u = 0; u < 4; ++u) {
        const int t = t0 + u;
        if (t >= T) break;
        float acc = bias;
        _Pragma("unroll")
        for (int k = 0; k < 9; ++k) {
            acc = fma(wt[k], win[u + k], acc);
        }
        y[size_t(t) * D + c] = half(silu_f(acc));
    }
}

// =================================================================================================
// 8. Decoder Q4 Group-32 Matrix-Vector Product (Fused RMSNorm, SwiGLU, Residual, Partial Argmax)
// =================================================================================================

struct GemvParams {
    int N, K;
    int M;
    float res_scale;
    float eps;
};

template <int GV_ROWS, int NV>
kernel void gemv_q4(device const uint4 *W [[buffer(0)]],   // [N * (K/32)] or [2N * (K/32)]
                    device const void *xin [[buffer(1)]],  // float[M, K] if FUSED_NORM else half[M, K]
                    device const half2 *sm [[buffer(2)]],  // (scale, offset) per group of 32
                    device void *out [[buffer(3)]],
                    constant GemvParams &p [[buffer(4)]],
                    device const DecState *st [[buffer(5)]],
                    device const float *normW [[buffer(6)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]])
{
    if (is_stopped(st)) return;
    const bool paired = (EPI == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;

    const int G = p.K >> 5;
    const int M = (NV == 1) ? 1 : p.M;

    float acc[GV_ROWS][NV];
    float acc2[GV_ROWS][NV];
    float ss[NV];
    _Pragma("unroll")
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            acc[r][v] = 0.0f;
            acc2[r][v] = 0.0f;
        }
    }

    for (int g = int(lane); g < G; g += 32) {
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            if (FUSED_NORM_) {
                float4 xv[8];
                device const float4 *xf = (device const float4 *)((device const float *)xin + v * p.K + g * 32);
                device const float4 *nw = (device const float4 *)(normW + g * 32);
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xf[i];
                    ss[v] += dot(xv[i], xv[i]);
                    xv[i] *= nw[i];
                }
                float4 xs4 = xv[0] + xv[1] + xv[2] + xv[3] + xv[4] + xv[5] + xv[6] + xv[7];
                const float xsum = xs4.x + xs4.y + xs4.z + xs4.w;
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    const int row_a = row0 + r;
                    if (row_a >= p.N) break;
                    {
                        const uint4 w = W[size_t(row_a) * G + g];
                        const float2 m = float2(sm[size_t(row_a) * G + g]);
                        const uchar4 b0 = as_type<uchar4>(w.x);
                        const uchar4 b1 = as_type<uchar4>(w.y);
                        const uchar4 b2 = as_type<uchar4>(w.z);
                        const uchar4 b3 = as_type<uchar4>(w.w);
                        const float d = dot(float4(b0 & 15), xv[0]) + dot(float4(b1 & 15), xv[1])
                                      + dot(float4(b2 & 15), xv[2]) + dot(float4(b3 & 15), xv[3])
                                      + dot(float4(b0 >> 4), xv[4]) + dot(float4(b1 >> 4), xv[5])
                                      + dot(float4(b2 >> 4), xv[6]) + dot(float4(b3 >> 4), xv[7]);
                        acc[r][v] += fma(m.x, d, m.y * xsum);
                    }
                    if (paired) {
                        const int row_b = row_a + p.N;
                        const uint4 w = W[size_t(row_b) * G + g];
                        const float2 m = float2(sm[size_t(row_b) * G + g]);
                        const uchar4 b0 = as_type<uchar4>(w.x);
                        const uchar4 b1 = as_type<uchar4>(w.y);
                        const uchar4 b2 = as_type<uchar4>(w.z);
                        const uchar4 b3 = as_type<uchar4>(w.w);
                        const float d = dot(float4(b0 & 15), xv[0]) + dot(float4(b1 & 15), xv[1])
                                      + dot(float4(b2 & 15), xv[2]) + dot(float4(b3 & 15), xv[3])
                                      + dot(float4(b0 >> 4), xv[4]) + dot(float4(b1 >> 4), xv[5])
                                      + dot(float4(b2 >> 4), xv[6]) + dot(float4(b3 >> 4), xv[7]);
                        acc2[r][v] += fma(m.x, d, m.y * xsum);
                    }
                }
            } else {
                device const half4 *xh_ptr = (device const half4 *)((device const half *)xin + v * p.K + g * 32);
                half4 xv[8];
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i) xv[i] = xh_ptr[i];
                const half4 xs4 = xv[0] + xv[1] + xv[2] + xv[3] + xv[4] + xv[5] + xv[6] + xv[7];
                const float xsum = float(xs4.x + xs4.y) + float(xs4.z + xs4.w);

                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    const int row_a = row0 + r;
                    if (row_a >= p.N) break;
                    {
                        const uint4 w = W[size_t(row_a) * G + g];
                        const float2 m = float2(sm[size_t(row_a) * G + g]);
                        const uchar4 b0 = as_type<uchar4>(w.x);
                        const uchar4 b1 = as_type<uchar4>(w.y);
                        const uchar4 b2 = as_type<uchar4>(w.z);
                        const uchar4 b3 = as_type<uchar4>(w.w);
                        const half d_lo = dot(half4(b0 & 15), xv[0]) + dot(half4(b1 & 15), xv[1])
                                        + dot(half4(b2 & 15), xv[2]) + dot(half4(b3 & 15), xv[3]);
                        const half d_hi = dot(half4(b0 >> 4), xv[4]) + dot(half4(b1 >> 4), xv[5])
                                        + dot(half4(b2 >> 4), xv[6]) + dot(half4(b3 >> 4), xv[7]);
                        acc[r][v] += fma(m.x, float(d_lo) + float(d_hi), m.y * xsum);
                    }
                    if (paired) {
                        const int row_b = row_a + p.N;
                        const uint4 w = W[size_t(row_b) * G + g];
                        const float2 m = float2(sm[size_t(row_b) * G + g]);
                        const uchar4 b0 = as_type<uchar4>(w.x);
                        const uchar4 b1 = as_type<uchar4>(w.y);
                        const uchar4 b2 = as_type<uchar4>(w.z);
                        const uchar4 b3 = as_type<uchar4>(w.w);
                        const half d_lo = dot(half4(b0 & 15), xv[0]) + dot(half4(b1 & 15), xv[1])
                                        + dot(half4(b2 & 15), xv[2]) + dot(half4(b3 & 15), xv[3]);
                        const half d_hi = dot(half4(b0 >> 4), xv[4]) + dot(half4(b1 >> 4), xv[5])
                                        + dot(half4(b2 >> 4), xv[6]) + dot(half4(b3 >> 4), xv[7]);
                        acc2[r][v] += fma(m.x, float(d_lo) + float(d_hi), m.y * xsum);
                    }
                }
            }
        }
    }

    if (EPI == EPI_ARGMAX) {
        // Fused partial argmax reduction per threadgroup (NV == 1)
        threadgroup float sg_best_v[8];
        threadgroup int sg_best_i[8];
        const float inv = FUSED_NORM_ ? rsqrt(simd_sum(ss[0]) / float(p.K) + p.eps) : 1.0f;
        float best_v = -INFINITY;
        int best_i = row0;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            const float val = simd_sum(acc[r][0]) * inv;
            const int n = row0 + r;
            if (lane == 0 && n < p.N) {
                if (val > best_v || (val == best_v && n < best_i)) {
                    best_v = val;
                    best_i = n;
                }
            }
        }
        if (lane == 0) {
            sg_best_v[sg] = best_v;
            sg_best_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            float bv = sg_best_v[0];
            int bi = sg_best_i[0];
            for (uint s = 1; s < nsg; ++s) {
                const float ov = sg_best_v[s];
                const int oi = sg_best_i[s];
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            ((device ArgmaxPair *)out)[tg] = ArgmaxPair{bv, bi};
        }
        return;
    }

    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = FUSED_NORM_ ? rsqrt(simd_sum(ss[v]) / float(p.K) + p.eps) : 1.0f;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = simd_sum(acc[r][v]) * inv;
            const float b = paired ? (simd_sum(acc2[r][v]) * inv) : 0.0f;
            const int n = row0 + r;
            if (lane != 0 || n >= p.N) continue;
            const int o = v * p.N + n;
            if (EPI == EPI_SWIGLU) {
                ((device half *)out)[o] = half(silu_f(a) * b);
            } else if (EPI == EPI_RESIDUAL) {
                ((device float *)out)[o] = fma(p.res_scale, a, ((device float *)out)[o]);
            } else if (EPI == EPI_FLOAT) {
                ((device float *)out)[o] = a;
            } else {
                ((device half *)out)[o] = half(a);
            }
        }
    }
}

// Gated decoder RMSNorm (FP32 [M, 1024] -> FP16 [M, 1024]). Grid (M) x 256 threads.
kernel void dec_rmsnorm(device const float *x [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device half *y [[buffer(2)]],
                        device const DecState *st [[buffer(3)]],
                        constant float &eps [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    threadgroup float part[8];
    device const float4 *xr = (device const float4 *)(x + size_t(row) * 1024);
    device const float4 *wr = (device const float4 *)w;
    device half4 *yr = (device half4 *)(y + size_t(row) * 1024);

    // D == 1024 -> D4 == 256 -> exactly 1 float4 per thread!
    const float4 v = xr[tid];
    float ss = simd_sum(dot(v, v));
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8u) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    yr[tid] = half4(v * part[0] * wr[tid]);
}

// Dedicated TG-cached Q4 LM head with pre-normed FP16 input + partial argmax (K == 1024, only 4 KB TG memory).
template <int GV_ROWS>
kernel void gemv_q4_head(device const uint4 *W [[buffer(0)]],
                         device const half *xin [[buffer(1)]],
                         device const half2 *sm [[buffer(2)]],
                         device void *out [[buffer(3)]],
                         constant GemvParams &p [[buffer(4)]],
                         device const DecState *st [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]])
{
    if (is_stopped(st)) return;
    threadgroup half xtg[1024];

    device const half4 *xh = (device const half4 *)xin;
    *(threadgroup half4 *)(xtg + tid * 4) = xh[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row0 = int(tg * nsg + sg) * GV_ROWS;

    const int g = int(lane);
    threadgroup const half4 *xg = (threadgroup const half4 *)(xtg + g * 32);
    half4 xv[8];
    _Pragma("unroll")
    for (int i = 0; i < 8; ++i) xv[i] = xg[i];
    const half4 xs4 = xv[0] + xv[1] + xv[2] + xv[3] + xv[4] + xv[5] + xv[6] + xv[7];
    const float xsum = float(xs4.x + xs4.y) + float(xs4.z + xs4.w);

    threadgroup float sg_best_v[8];
    threadgroup int sg_best_i[8];
    float best_v = -INFINITY;
    int best_i = row0;

    _Pragma("unroll")
    for (int r = 0; r < GV_ROWS; ++r) {
        const int n = row0 + r;
        if (n >= p.N) break;
        const uint4 w = W[size_t(n) * 32 + g];
        const float2 m = float2(sm[size_t(n) * 32 + g]);
        const uchar4 b0 = as_type<uchar4>(w.x);
        const uchar4 b1 = as_type<uchar4>(w.y);
        const uchar4 b2 = as_type<uchar4>(w.z);
        const uchar4 b3 = as_type<uchar4>(w.w);
        const half d_lo = dot(half4(b0 & 15), xv[0]) + dot(half4(b1 & 15), xv[1])
                        + dot(half4(b2 & 15), xv[2]) + dot(half4(b3 & 15), xv[3]);
        const half d_hi = dot(half4(b0 >> 4), xv[4]) + dot(half4(b1 >> 4), xv[5])
                        + dot(half4(b2 >> 4), xv[6]) + dot(half4(b3 >> 4), xv[7]);
        const float val = simd_sum(fma(m.x, float(d_lo) + float(d_hi), m.y * xsum));
        if (lane == 0 && (val > best_v || (val == best_v && n < best_i))) {
            best_v = val;
            best_i = n;
        }
    }
    if (lane == 0) {
        sg_best_v[sg] = best_v;
        sg_best_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float bv = sg_best_v[0];
        int bi = sg_best_i[0];
        for (uint s = 1; s < nsg; ++s) {
            const float ov = sg_best_v[s];
            const int oi = sg_best_i[s];
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        ((device ArgmaxPair *)out)[tg] = ArgmaxPair{bv, bi};
    }
}

// Weight-reuse multi-row Q4 GEMM for prompt prefill & lossless prefix verification (up to NV=16 rows):
// loads & unpacks each Q4 weight block ONCE and multiplies across all M <= 16 rows (16x less weight bandwidth!).
template <int NV>
kernel void gemv_q4_block(device const uint4 *W [[buffer(0)]],
                          device const half *xin [[buffer(1)]],
                          device const half2 *sm [[buffer(2)]],
                          device void *out [[buffer(3)]],
                          constant GemvParams &p [[buffer(4)]],
                          device const DecState *st [[buffer(5)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]])
{
    if (is_stopped(st)) return;
    const bool paired = (EPI == EPI_SWIGLU);
    const int row = int(tg * nsg + sg);
    if (row >= p.N) return;

    const int G = p.K >> 5;
    const int M = min(p.M, NV);

    // Fast zero-spill path for K == 1024 (G == 32 -> 5 of 6 decoder matrices, including 8192-row SwiGLU!):
    // only 1 K-group per lane, so we reduce & write each row `v` immediately with ZERO acc[NV]/acc2[NV] arrays!
    if (G == 32) {
        const int g = int(lane);
        const uint4 w = W[size_t(row) * 32 + g];
        const float2 m = float2(sm[size_t(row) * 32 + g]);
        const uchar4 b0 = as_type<uchar4>(w.x);
        const uchar4 b1 = as_type<uchar4>(w.y);
        const uchar4 b2 = as_type<uchar4>(w.z);
        const uchar4 b3 = as_type<uchar4>(w.w);
        const half4 w0 = half4(b0 & 15), w1 = half4(b1 & 15), w2 = half4(b2 & 15), w3 = half4(b3 & 15);
        const half4 w4 = half4(b0 >> 4), w5 = half4(b1 >> 4), w6 = half4(b2 >> 4), w7 = half4(b3 >> 4);

        half4 u0, u1, u2, u3, u4, u5, u6, u7;
        float2 m2 = float2(0.0f);
        if (paired) {
            const int row_b = row + p.N;
            const uint4 wb = W[size_t(row_b) * 32 + g];
            m2 = float2(sm[size_t(row_b) * 32 + g]);
            const uchar4 c0 = as_type<uchar4>(wb.x);
            const uchar4 c1 = as_type<uchar4>(wb.y);
            const uchar4 c2 = as_type<uchar4>(wb.z);
            const uchar4 c3 = as_type<uchar4>(wb.w);
            u0 = half4(c0 & 15); u1 = half4(c1 & 15); u2 = half4(c2 & 15); u3 = half4(c3 & 15);
            u4 = half4(c0 >> 4); u5 = half4(c1 >> 4); u6 = half4(c2 >> 4); u7 = half4(c3 >> 4);
        }

        for (int v = 0; v < M; ++v) {
            device const half4 *xh = (device const half4 *)(xin + v * 1024 + g * 32);
            const half4 x0 = xh[0], x1 = xh[1], x2 = xh[2], x3 = xh[3];
            const half4 x4 = xh[4], x5 = xh[5], x6 = xh[6], x7 = xh[7];
            const half4 xs4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = float(xs4.x + xs4.y) + float(xs4.z + xs4.w);

            const half d_lo = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
            const half d_hi = dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7);
            const float a = simd_sum(fma(m.x, float(d_lo) + float(d_hi), m.y * xsum));

            float b = 0.0f;
            if (paired) {
                const half e_lo = dot(u0, x0) + dot(u1, x1) + dot(u2, x2) + dot(u3, x3);
                const half e_hi = dot(u4, x4) + dot(u5, x5) + dot(u6, x6) + dot(u7, x7);
                b = simd_sum(fma(m2.x, float(e_lo) + float(e_hi), m2.y * xsum));
            }

            if (lane == 0) {
                const int o = v * p.N + row;
                if (EPI == EPI_SWIGLU) {
                    ((device half *)out)[o] = half(silu_f(a) * b);
                } else if (EPI == EPI_RESIDUAL) {
                    ((device float *)out)[o] = fma(p.res_scale, a, ((device float *)out)[o]);
                } else if (EPI == EPI_FLOAT) {
                    ((device float *)out)[o] = a;
                } else {
                    ((device half *)out)[o] = half(a);
                }
            }
        }
        return;
    }

    float acc[NV];
    float acc2[NV];
    _Pragma("unroll")
    for (int v = 0; v < NV; ++v) {
        acc[v] = 0.0f;
        acc2[v] = 0.0f;
    }

    for (int g = int(lane); g < G; g += 32) {
        // Load & unpack Q4 weights ONCE for all M rows!
        const uint4 w = W[size_t(row) * G + g];
        const float2 m = float2(sm[size_t(row) * G + g]);
        const uchar4 b0 = as_type<uchar4>(w.x);
        const uchar4 b1 = as_type<uchar4>(w.y);
        const uchar4 b2 = as_type<uchar4>(w.z);
        const uchar4 b3 = as_type<uchar4>(w.w);
        const half4 w0 = half4(b0 & 15), w1 = half4(b1 & 15), w2 = half4(b2 & 15), w3 = half4(b3 & 15);
        const half4 w4 = half4(b0 >> 4), w5 = half4(b1 >> 4), w6 = half4(b2 >> 4), w7 = half4(b3 >> 4);

        half4 u0, u1, u2, u3, u4, u5, u6, u7;
        float2 m2 = float2(0.0f);
        if (paired) {
            const int row_b = row + p.N;
            const uint4 wb = W[size_t(row_b) * G + g];
            m2 = float2(sm[size_t(row_b) * G + g]);
            const uchar4 c0 = as_type<uchar4>(wb.x);
            const uchar4 c1 = as_type<uchar4>(wb.y);
            const uchar4 c2 = as_type<uchar4>(wb.z);
            const uchar4 c3 = as_type<uchar4>(wb.w);
            u0 = half4(c0 & 15); u1 = half4(c1 & 15); u2 = half4(c2 & 15); u3 = half4(c3 & 15);
            u4 = half4(c0 >> 4); u5 = half4(c1 >> 4); u6 = half4(c2 >> 4); u7 = half4(c3 >> 4);
        }

        for (int v = 0; v < M; ++v) {
            device const half4 *xh = (device const half4 *)(xin + v * p.K + g * 32);
            const half4 x0 = xh[0], x1 = xh[1], x2 = xh[2], x3 = xh[3];
            const half4 x4 = xh[4], x5 = xh[5], x6 = xh[6], x7 = xh[7];
            const half4 xs4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = float(xs4.x + xs4.y) + float(xs4.z + xs4.w);

            const half d_lo = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
            const half d_hi = dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7);
            acc[v] += fma(m.x, float(d_lo) + float(d_hi), m.y * xsum);

            if (paired) {
                const half e_lo = dot(u0, x0) + dot(u1, x1) + dot(u2, x2) + dot(u3, x3);
                const half e_hi = dot(u4, x4) + dot(u5, x5) + dot(u6, x6) + dot(u7, x7);
                acc2[v] += fma(m2.x, float(e_lo) + float(e_hi), m2.y * xsum);
            }
        }
    }

    for (int v = 0; v < M; ++v) {
        const float a = simd_sum(acc[v]);
        const float b = paired ? simd_sum(acc2[v]) : 0.0f;
        if (lane != 0) continue;
        const int o = v * p.N + row;
        if (EPI == EPI_SWIGLU) {
            ((device half *)out)[o] = half(silu_f(a) * b);
        } else if (EPI == EPI_RESIDUAL) {
            ((device float *)out)[o] = fma(p.res_scale, a, ((device float *)out)[o]);
        } else if (EPI == EPI_FLOAT) {
            ((device float *)out)[o] = a;
        } else {
            ((device half *)out)[o] = half(a);
        }
    }
}

// Multi-row LM head partial argmax for lossless prefix verification (M <= 16 rows).
// Loads each Q4 head row ONCE for all M rows! Output: ArgmaxPair[M][num_blocks].
template <int GV_ROWS, int NV>
kernel void gemv_q4_head_block(device const uint4 *W [[buffer(0)]],
                               device const half *xin [[buffer(1)]],
                               device const half2 *sm [[buffer(2)]],
                               device ArgmaxPair *out [[buffer(3)]],
                               constant GemvParams &p [[buffer(4)]],
                               constant int &num_blocks [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint nsg [[simdgroups_per_threadgroup]])
{
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    const int M = min(p.M, NV);
    const int g = int(lane);

    float best_v[NV];
    int best_i[NV];
    _Pragma("unroll")
    for (int v = 0; v < NV; ++v) {
        best_v[v] = -INFINITY;
        best_i[v] = row0;
    }

    for (int r = 0; r < GV_ROWS; ++r) {
        const int n = row0 + r;
        if (n >= p.N) break;
        const uint4 w = W[size_t(n) * 32 + g];
        const float2 m = float2(sm[size_t(n) * 32 + g]);
        const uchar4 b0 = as_type<uchar4>(w.x);
        const uchar4 b1 = as_type<uchar4>(w.y);
        const uchar4 b2 = as_type<uchar4>(w.z);
        const uchar4 b3 = as_type<uchar4>(w.w);
        const half4 w0 = half4(b0 & 15), w1 = half4(b1 & 15), w2 = half4(b2 & 15), w3 = half4(b3 & 15);
        const half4 w4 = half4(b0 >> 4), w5 = half4(b1 >> 4), w6 = half4(b2 >> 4), w7 = half4(b3 >> 4);

        for (int v = 0; v < M; ++v) {
            device const half4 *xh = (device const half4 *)(xin + v * 1024 + g * 32);
            const half4 x0 = xh[0], x1 = xh[1], x2 = xh[2], x3 = xh[3];
            const half4 x4 = xh[4], x5 = xh[5], x6 = xh[6], x7 = xh[7];
            const half4 xs4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = float(xs4.x + xs4.y) + float(xs4.z + xs4.w);
            const half d_lo = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
            const half d_hi = dot(w4, x4) + dot(w5, x5) + dot(w6, x6) + dot(w7, x7);
            const float val = simd_sum(fma(m.x, float(d_lo) + float(d_hi), m.y * xsum));
            if (lane == 0 && (val > best_v[v] || (val == best_v[v] && n < best_i[v]))) {
                best_v[v] = val;
                best_i[v] = n;
            }
        }
    }

    threadgroup float sg_v[8];
    threadgroup int sg_i[8];
    for (int v = 0; v < M; ++v) {
        if (lane == 0) {
            sg_v[sg] = best_v[v];
            sg_i[sg] = best_i[v];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            float bv = sg_v[0];
            int bi = sg_i[0];
            for (uint s = 1; s < nsg; ++s) {
                if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) {
                    bv = sg_v[s];
                    bi = sg_i[s];
                }
            }
            out[size_t(v) * num_blocks + tg] = ArgmaxPair{bv, bi};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("gemv_q4_r1")]]       kernel void gemv_q4<1, 1>(device const uint4 *, device const void *, device const half2 *, device void *, constant GemvParams &, device const DecState *, device const float *, uint, uint, uint, uint);
template [[host_name("gemv_q4_r2")]]       kernel void gemv_q4<2, 1>(device const uint4 *, device const void *, device const half2 *, device void *, constant GemvParams &, device const DecState *, device const float *, uint, uint, uint, uint);
template [[host_name("gemv_q4_r4")]]       kernel void gemv_q4<4, 1>(device const uint4 *, device const void *, device const half2 *, device void *, constant GemvParams &, device const DecState *, device const float *, uint, uint, uint, uint);
template [[host_name("gemv_q4_head_r8")]]  kernel void gemv_q4_head<8>(device const uint4 *, device const half *, device const half2 *, device void *, constant GemvParams &, device const DecState *, uint, uint, uint, uint, uint);
template [[host_name("gemv_q4_block16")]]  kernel void gemv_q4_block<16>(device const uint4 *, device const half *, device const half2 *, device void *, constant GemvParams &, device const DecState *, uint, uint, uint, uint);
template [[host_name("gemv_q4_head_b16")]] kernel void gemv_q4_head_block<8, 16>(device const uint4 *, device const half *, device const half2 *, device ArgmaxPair *, constant GemvParams &, constant int &, uint, uint, uint, uint);

// =================================================================================================
// 9. Decoder Attention, Embedding & Reduced Argmax Token Step
// =================================================================================================

inline void norm_rope128(device const half *v,
                         device const float *w,
                         device const float *cosT,
                         device const float *sinT,
                         int pos,
                         float eps,
                         uint lane,
                         threadgroup float *scratch,
                         thread float *x)
{
    constexpr int HD = 128;
    constexpr int PER = 4;
    constexpr int HALF = 64;
    float ss = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const float val = float(v[lane + 32 * i]);
        x[i] = val;
        ss = fma(val, val, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(HD) + eps);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        x[i] = x[i] * inv * w[d];
        scratch[d] = x[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        const int f = (d < HALF) ? d : (d - HALF);
        const float c = cosT[pos * HALF + f];
        const float s = sinT[pos * HALF + f];
        const float partner = (d < HALF) ? -scratch[d + HALF] : scratch[d - HALF];
        x[i] = fma(x[i], c, partner * s);
    }
}

// Flash-Decoding attention over `nkeys` for 1 head (HD=128) using NSG simdgroups + fast::exp2.
// `q` is pre-scaled by rsqrt(128) * log2(e).
template <int NSG>
inline float attend_dec(threadgroup const float *q,
                        device const half *K,
                        device const half *V,
                        int stride,
                        int nkeys,
                        uint tid,
                        uint lane,
                        uint sg,
                        threadgroup float *red)
{
    const float4 qv = *(threadgroup const float4 *)(q + lane * 4);
    float m = -1e30f;
    float l = 0.0f;
    float4 o = float4(0.0f);

    for (int j0 = int(sg) * 4; j0 < nkeys; j0 += NSG * 4) {
        float s[4];
        half4 v[4];
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            const int j = min(j0 + u, nkeys - 1);
            s[u] = dot(float4(*(device const half4 *)(K + size_t(j) * stride + lane * 4)), qv);
            v[u] = *(device const half4 *)(V + size_t(j) * stride + lane * 4);
        }
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            s[u] = (j0 + u < nkeys) ? simd_sum(s[u]) : -1e30f;
        }
        const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
        const float corr = fast::exp2(m - mn);
        l *= corr;
        o *= corr;
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            const float pk = (j0 + u < nkeys) ? fast::exp2(s[u] - mn) : 0.0f;
            l += pk;
            o += pk * float4(v[u]);
        }
        m = mn;
    }

    threadgroup float *rm = red + NSG * 128;
    threadgroup float *rl = rm + NSG;
    *(threadgroup float4 *)(red + sg * 128 + lane * 4) = o;
    if (lane == 0) {
        rm[sg] = m;
        rl[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128u) return 0.0f;

    float M = -1e30f;
    _Pragma("unroll")
    for (int g = 0; g < NSG; ++g) M = max(M, rm[g]);
    float acc = 0.0f;
    float L = 0.0f;
    _Pragma("unroll")
    for (int g = 0; g < NSG; ++g) {
        const float w = fast::exp2(rm[g] - M);
        acc = fma(w, red[g * 128 + tid], acc);
        L = fma(w, rl[g], L);
    }
    return (L > 0.0f) ? (acc / L) : 0.0f;
}

// Single-token fused Q/K norm + RoPE + KV-cache write + GQA self-attention.
// Grid 8 x 256 threads (8 simdgroups).
kernel void dec_self_attn_one(device const half *qkv [[buffer(0)]],
                              device const float *qw [[buffer(1)]],
                              device const float *kw [[buffer(2)]],
                              device const float *cosT [[buffer(3)]],
                              device const float *sinT [[buffer(4)]],
                              device half *cacheK [[buffer(5)]],
                              device half *cacheV [[buffer(6)]],
                              device const DecState *st [[buffer(7)]],
                              constant float &eps [[buffer(8)]],
                              device half *out [[buffer(9)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int HD = 128;
    constexpr int NSG = 8;
    threadgroup float q[HD], tq[HD], tk[HD];
    threadgroup float red[NSG * (HD + 2)];

    const int pos = st->pos;
    const int kvh = int(h) >> 1;
    device half *ck = cacheK + size_t(kvh) * st->maxLen * HD;
    device half *cv = cacheV + size_t(kvh) * st->maxLen * HD;
    const float scale_log2e = rsqrt(float(HD)) * M_LOG2E_F;

    float x[4];
    if (sg == 0) {
        norm_rope128(qkv + h * HD, qw, cosT, sinT, pos, eps, lane, tq, x);
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) q[lane + 32 * i] = x[i] * scale_log2e;
    } else if (sg == 1) {
        norm_rope128(qkv + 1024 + kvh * HD, kw, cosT, sinT, pos, eps, lane, tk, x);
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) ck[size_t(pos) * HD + lane + 32 * i] = half(x[i]);
    } else if (sg == 2) {
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) cv[size_t(pos) * HD + lane + 32 * i] = qkv[1536 + kvh * HD + lane + 32 * i];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float o = attend_dec<NSG>(q, ck, cv, HD, pos + 1, tid, lane, sg, red);
    if (tid < uint(HD)) out[h * HD + tid] = half(o);
}

// Decoder cross-attention: fused Q RMSNorm + Flash-Decoding over encoder K/V + lightweight
// peak audio frame alignment tracking (zero extra global reads!).
// Grid (8 heads, M rows) x 512 threads (16 simdgroups).
kernel void dec_cross_attn(device const half *qin [[buffer(0)]],
                           device const float *qw [[buffer(1)]],
                           device const half *kv [[buffer(2)]], // [S][2048]
                           device half *out [[buffer(3)]],
                           device const DecState *st [[buffer(4)]],
                           constant int &S [[buffer(5)]],
                           constant float &eps [[buffer(6)]],
                           device float2 *align_out [[buffer(7)]], // [MAX_DECODE_STEPS][num_layers][8] -> (peak_frame, peak_weight)
                           constant int4 &align_info [[buffer(8)]], // (layer_idx, num_layers, pos0_or_neg1, 0)
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int HD = 128;
    constexpr int NSG = 16;
    threadgroup float q[HD];
    threadgroup float red[NSG * (HD + 2)];
    threadgroup int rbj[NSG];

    const int h = int(tg.x);
    const int row = int(tg.y);
    if (sg == 0) {
        float x[4];
        float ss = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            const float val = float(qin[row * 1024 + h * HD + lane + 32 * i]);
            x[i] = val;
            ss = fma(val, val, ss);
        }
        const float inv = rsqrt(simd_sum(ss) / float(HD) + eps) * rsqrt(float(HD)) * M_LOG2E_F;
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            q[d] = x[i] * inv * qw[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half *K = kv + h * HD;
    device const half *V = kv + 1024 + h * HD;
    const float4 qv = *(threadgroup const float4 *)(q + lane * 4);
    float m = -1e30f;
    int best_j = 0;
    float l = 0.0f;
    float4 o = float4(0.0f);

    for (int j0 = int(sg) * 4; j0 < S; j0 += NSG * 4) {
        float s[4];
        half4 v[4];
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            const int j = min(j0 + u, S - 1);
            s[u] = dot(float4(*(device const half4 *)(K + size_t(j) * 2048 + lane * 4)), qv);
            v[u] = *(device const half4 *)(V + size_t(j) * 2048 + lane * 4);
        }
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            s[u] = (j0 + u < S) ? simd_sum(s[u]) : -1e30f;
        }
        float mn = m;
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            if (s[u] > mn) {
                mn = s[u];
                best_j = j0 + u;
            }
        }
        const float corr = fast::exp2(m - mn);
        l *= corr;
        o *= corr;
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            const float pk = (j0 + u < S) ? fast::exp2(s[u] - mn) : 0.0f;
            l += pk;
            o += pk * float4(v[u]);
        }
        m = mn;
    }

    threadgroup float *rm = red + NSG * 128;
    threadgroup float *rl = rm + NSG;
    *(threadgroup float4 *)(red + sg * 128 + lane * 4) = o;
    if (lane == 0) {
        rm[sg] = m;
        rl[sg] = l;
        rbj[sg] = best_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128u) return;

    float M = -1e30f;
    int g_best = 0;
    _Pragma("unroll")
    for (int g = 0; g < NSG; ++g) {
        if (rm[g] > M) {
            M = rm[g];
            g_best = g;
        }
    }
    float acc = 0.0f;
    float L = 0.0f;
    _Pragma("unroll")
    for (int g = 0; g < NSG; ++g) {
        const float w = fast::exp2(rm[g] - M);
        acc = fma(w, red[g * 128 + tid], acc);
        L = fma(w, rl[g], L);
    }
    out[row * 1024 + h * HD + tid] = half((L > 0.0f) ? (acc / L) : 0.0f);

    if (tid == 0) {
        const int tok_pos = (align_info.z >= 0) ? (align_info.z + row) : st->pos;
        if (tok_pos >= 0 && tok_pos < st->maxLen) {
            const int idx = (tok_pos * align_info.y + align_info.x) * 8 + h;
            align_out[idx] = float2(float(rbj[g_best]), (L > 0.0f) ? (1.0f / L) : 0.0f);
        }
    }
}

// Embed M tokens starting at pos0 into FP32 x[0..M, 1024] AND fuse Layer-0 self_norm into FP16 xdn[0..M, 1024].
// Grid (M) x 256 threads.
kernel void dec_embed_range_norm0(device const half *E [[buffer(0)]],
                                  device const int *tokens [[buffer(1)]],
                                  device const float *norm0 [[buffer(2)]],
                                  device float *x [[buffer(3)]],
                                  device half *xdn [[buffer(4)]],
                                  constant int2 &pm [[buffer(5)]], // (pos0, M)
                                  constant float &eps [[buffer(6)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= pm.y) return;
    threadgroup float part[8];
    const int tok = tokens[pm.x + int(row)];
    device const half4 *er = (device const half4 *)(E + size_t(tok) * 1024);
    device const float4 *nw = (device const float4 *)norm0;
    device float4 *xr = (device float4 *)(x + size_t(row) * 1024);
    device half4 *yr = (device half4 *)(xdn + size_t(row) * 1024);

    const float4 v = float4(er[tid]);
    xr[tid] = v;
    float ss = simd_sum(dot(v, v));
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8u) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = rsqrt(t / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    yr[tid] = half4(v * part[0] * nw[tid]);
}

// Explicit-pos0 prompt/verify prep: Q & K norm + RoPE at pos = pm.x + row, K & V written to cache.
// Grid (12, M) x 32.
kernel void dec_prep_range(device half *qkv [[buffer(0)]],
                           device const float *qw [[buffer(1)]],
                           device const float *kw [[buffer(2)]],
                           device const float *cosT [[buffer(3)]],
                           device const float *sinT [[buffer(4)]],
                           device half *cacheK [[buffer(5)]],
                           device half *cacheV [[buffer(6)]],
                           device const DecState *st [[buffer(7)]],
                           constant float &eps [[buffer(8)]],
                           constant int2 &pm [[buffer(9)]], // (pos0, M)
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]])
{
    if (st->done != 0) return;
    constexpr int HD = 128;
    threadgroup float scratch[HD];
    const int h = int(tg.x);
    const int row = int(tg.y);
    if (row >= pm.y) return;
    const int pos = pm.x + row;
    const bool isQ = h < 8;
    device half *base = qkv + row * 2048;
    device half *v = base + (isQ ? h * HD : 1024 + (h - 8) * HD);

    float x[4];
    norm_rope128(v, isQ ? qw : kw, cosT, sinT, pos, eps, lane, scratch, x);
    if (isQ) {
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) v[lane + 32 * i] = half(x[i]);
    } else {
        const int kvh = h - 8;
        device half *ck = cacheK + size_t(kvh * st->maxLen + pos) * HD;
        device half *cv = cacheV + size_t(kvh * st->maxLen + pos) * HD;
        device const half *vv = base + 1536 + kvh * HD;
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            ck[lane + 32 * i] = half(x[i]);
            cv[lane + 32 * i] = vv[lane + 32 * i];
        }
    }
}

// Explicit-pos0 multi-row causal self-attention: Grid (8, M) x 256 threads (8 simdgroups).
kernel void dec_self_attn_range(device const half *qkv [[buffer(0)]],
                                device const half *cacheK [[buffer(1)]],
                                device const half *cacheV [[buffer(2)]],
                                device half *out [[buffer(3)]],
                                device const DecState *st [[buffer(4)]],
                                constant int2 &pm [[buffer(5)]], // (pos0, M)
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int HD = 128;
    constexpr int NSG = 8;
    threadgroup float q[HD];
    threadgroup float red[NSG * (HD + 2)];
    const int h = int(tg.x);
    const int row = int(tg.y);
    if (row >= pm.y) return;
    const int pos = pm.x + row;
    const float scale_log2e = rsqrt(float(HD)) * M_LOG2E_F;
    if (tid < uint(HD)) {
        q[tid] = float(qkv[row * 2048 + h * HD + tid]) * scale_log2e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kvh = h >> 1;
    const float o = attend_dec<NSG>(q,
                                    cacheK + size_t(kvh) * st->maxLen * HD,
                                    cacheV + size_t(kvh) * st->maxLen * HD,
                                    HD, pos + 1, tid, lane, sg, red);
    if (tid < uint(HD)) out[row * 1024 + h * HD + tid] = half(o);
}

// Reduce partial argmax blocks for M verified rows in parallel. Grid (M) x 256 threads.
kernel void dec_argmax_rows(device const ArgmaxPair *partials [[buffer(0)]],
                            device int *pred_tokens [[buffer(1)]],
                            constant int3 &params [[buffer(2)]], // (num_blocks, pos0, M)
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= params.z) return;
    const int num_blocks = params.x;
    const int pos0 = params.y;
    threadgroup float bv[8];
    threadgroup int bi[8];

    device const ArgmaxPair *src = partials + size_t(row) * num_blocks;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = int(tid); i < num_blocks; i += 256) {
        const ArgmaxPair p = src[i];
        if (p.val > best || (p.val == best && p.idx < idx)) {
            best = p.val;
            idx = p.idx;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) {
            best = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        bv[sg] = best;
        bi[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gb = bv[0];
        int gi = bi[0];
        for (int s = 1; s < 8; ++s) {
            if (bv[s] > gb || (bv[s] == gb && bi[s] < gi)) {
                gb = bv[s];
                gi = bi[s];
            }
        }
        pred_tokens[pos0 + int(row)] = gi;
    }
}

// Finalize decode step from partial argmax blocks, write next token, check EOS/maxLen,
// reload next token's 1024-dim embedding into x[0..1024], AND fuse Layer-0 self_norm into xdn[0..1024]!
// Grid 1 x 1024 threads.
kernel void dec_next_reduced(device const ArgmaxPair *partials [[buffer(0)]],
                             device int *tokens [[buffer(1)]],
                             device DecState *st [[buffer(2)]],
                             constant int &num_partials [[buffer(3)]],
                             device const half *E [[buffer(4)]],
                             device float *x [[buffer(5)]],
                             device const float *norm0 [[buffer(6)]],
                             device half *xdn [[buffer(7)]],
                             constant float &eps [[buffer(8)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup int next_tok;
    threadgroup int finished;

    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = int(tid); i < num_partials; i += 1024) {
        const ArgmaxPair p = partials[i];
        if (p.val > best || (p.val == best && p.idx < idx)) {
            best = p.val;
            idx = p.idx;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) {
            best = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        bv[sg] = best;
        bi[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float gb = bv[0];
        int gi = bi[0];
        for (int s = 1; s < 32; ++s) {
            if (bv[s] > gb || (bv[s] == gb && bi[s] < gi)) {
                gb = bv[s];
                gi = bi[s];
            }
        }
        const int pos = st->pos;
        tokens[pos + 1] = gi;
        next_tok = gi;
        finished = (gi == st->eos || pos + 2 >= st->maxLen) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (finished != 0) {
        if (tid == 0) st->done = 1;
        return;
    }

    // Load embedding AND immediately compute Layer-0 self_norm into xdn[0..1024] (saves 1 dispatch/token!)
    const float val = float(E[size_t(next_tok) * 1024 + tid]);
    x[tid] = val;
    float ss = simd_sum(val * val);
    if (lane == 0) bv[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = bv[lane];
        t = simd_sum(t);
        if (lane == 0) bv[0] = rsqrt(t / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xdn[tid] = half(val * bv[0] * norm0[tid]);
    if (tid == 0) st->pos = st->pos + 1;
}

// =================================================================================================
// 10. One-Time GPU Weight Packing Kernels (BF16 safetensors -> INT8 / Q4 cache in ~1s even in debug)
// =================================================================================================

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Per-row symmetric INT8 quantization of BF16 matrix [rows, K]. Grid (rows) x 256 threads.
kernel void pack_bf16_to_i8(device const ushort *src [[buffer(0)]],
                            device int8_t *dst_q [[buffer(1)]],
                            device float *dst_s [[buffer(2)]],
                            constant int &K [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    device const ushort *srow = src + size_t(row) * K;
    device int8_t *qrow = dst_q + size_t(row) * K;
    float mx = 0.0f;
    for (int i = int(tid); i < K; i += 256) {
        mx = max(mx, abs(bf16_to_f32(srow[i])));
    }
    mx = simd_max(mx);
    if (lane == 0) part[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = 0.0f;
    for (int g = 0; g < 8; ++g) M = max(M, part[g]);
    const float inv = (M > 0.0f) ? (127.0f / M) : 0.0f;
    for (int i = int(tid); i < K; i += 256) {
        qrow[i] = int8_t(clamp(rint(bf16_to_f32(srow[i]) * inv), -127.0f, 127.0f));
    }
    if (tid == 0) dst_s[row] = M / 127.0f;
}

// Per-row symmetric INT8 quantization of FP32 matrix [rows, K]. Grid (rows) x 256 threads.
kernel void pack_f32_to_i8(device const float *src [[buffer(0)]],
                           device int8_t *dst_q [[buffer(1)]],
                           device float *dst_s [[buffer(2)]],
                           constant int &K [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    device const float *srow = src + size_t(row) * K;
    device int8_t *qrow = dst_q + size_t(row) * K;
    float mx = 0.0f;
    for (int i = int(tid); i < K; i += 256) {
        mx = max(mx, abs(srow[i]));
    }
    mx = simd_max(mx);
    if (lane == 0) part[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = 0.0f;
    for (int g = 0; g < 8; ++g) M = max(M, part[g]);
    const float inv = (M > 0.0f) ? (127.0f / M) : 0.0f;
    for (int i = int(tid); i < K; i += 256) {
        qrow[i] = int8_t(clamp(rint(srow[i] * inv), -127.0f, 127.0f));
    }
    if (tid == 0) dst_s[row] = M / 127.0f;
}

// Asymmetric Q4 group-32 quantization of BF16 matrix [rows, K]. 1 thread per (group, row).
kernel void pack_bf16_to_q4(device const ushort *src [[buffer(0)]],
                            device uchar *dst_q [[buffer(1)]],
                            device half2 *dst_sm [[buffer(2)]],
                            constant int &K [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]])
{
    const int G = K >> 5;
    const int g = int(gid.x);
    const int row = int(gid.y);
    if (g >= G) return;
    device const ushort *w = src + size_t(row) * K + g * 32;
    float vals[32];
    float lo = 65504.0f;
    float hi = -65504.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = bf16_to_f32(w[j]);
        vals[j] = v;
        lo = min(lo, v);
        hi = max(hi, v);
    }
    const half2 m = half2(half((hi - lo) / 15.0f), half(lo));
    const float scale = float(m.x);
    const float offset = float(m.y);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    device uchar *q = dst_q + (size_t(row) * G + g) * 16;
    for (int j = 0; j < 16; ++j) {
        const uchar a = uchar(clamp(rint((vals[j] - offset) * inv), 0.0f, 15.0f));
        const uchar b = uchar(clamp(rint((vals[j + 16] - offset) * inv), 0.0f, 15.0f));
        q[j] = a | (b << 4);
    }
    dst_sm[size_t(row) * G + g] = m;
}

// Exact F32 matmul C[M, N] = A_bf16[M, K] * B_bf16[K, N] for folding encoder_bridge into cross-KV.
kernel void pack_bf16_matmul_f32(device const ushort *A [[buffer(0)]],
                                 device const ushort *B [[buffer(1)]],
                                 device float *C [[buffer(2)]],
                                 constant int3 &dims [[buffer(3)]], // (M, N, K)
                                 uint2 gid [[thread_position_in_grid]])
{
    const int M = dims.x, N = dims.y, K = dims.z;
    const int col = int(gid.x), row = int(gid.y);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    device const ushort *arow = A + size_t(row) * K;
    for (int k = 0; k < K; ++k) {
        acc = fma(bf16_to_f32(arow[k]), bf16_to_f32(B[size_t(k) * N + col]), acc);
    }
    C[size_t(row) * N + col] = acc;
}
