#include "fermi/cuda_engine_ops.hpp"
#include "cuda_dev_load.hpp"
#include "fermi/cuda_quant.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace fermi {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float d_f16(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

__device__ __forceinline__ float d_bf16(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return (x > 20.0f) ? x : log1pf(__expf(x)); }

__device__ __forceinline__ void d_get_scale_min_k4_e(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// Quant GEMV kernels: F32, BF16, Q5_K, Q6_K (IQ4_XS, Q4_K, Q8_0 in cuda_quant.cu)
// ---------------------------------------------------------------------------

__global__ void f32_gemv_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const float* row = W + static_cast<size_t>(r) * n_cols;
    float acc = 0.0f;
    for (int i = lane; i < n_cols; i += 32) acc += row[i] * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const uint16_t* row = W + static_cast<size_t>(r) * n_cols;
    float acc = 0.0f;
    for (int i = lane; i < n_cols; i += 32) acc += d_bf16(row[i]) * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ---------------------------------------------------------------------------
// Fast Q8_1 quantization + __dp4a Q5_K & Q6_K GEMV (for attn_qkv_gate, hc_*_up, LM-Head)
// ---------------------------------------------------------------------------
struct alignas(4) BlockQ8_1_Ops {
    float d;
    float s;
    int8_t qs[32];
};

__global__ void q5_k_dp4a_gemv_kernel(const BlockQ5K* __restrict__ W, const BlockQ8_1_Ops* __restrict__ Xq, float* __restrict__ y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const int nb = n_cols >> 8;
    const BlockQ5K* row = W + static_cast<size_t>(r) * nb;
    const int c = lane >> 3; // 0..3
    const int w = lane & 7;  // 0..7 (4 bytes)
    const int j0 = 2 * c;
    const int j1 = 2 * c + 1;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ5K& blk = row[b];
        const float d = d_f16(blk.d);
        const float dmin = d_f16(blk.dmin);
        float sc0, m0, sc1, m1;
        dev::scale_min_pair(blk.scales, c, sc0, m0, sc1, m1);

        uint32_t q4, qh4;
        q4  = dev::ld32(blk.qs + c * 32 + w * 4);
        qh4 = dev::ld32(blk.qh + w * 4);
        const uint32_t hb0 = ((qh4 >> (2 * c))     & 0x01010101u) << 4;
        const uint32_t hb1 = ((qh4 >> (2 * c + 1)) & 0x01010101u) << 4;
        const int w_lo = static_cast<int>((q4 & 0x0F0F0F0Fu) | hb0);
        const int w_hi = static_cast<int>(((q4 >> 4) & 0x0F0F0F0Fu) | hb1);

        const BlockQ8_1_Ops& x0 = Xq[b * 8 + j0];
        const BlockQ8_1_Ops& x1 = Xq[b * 8 + j1];
        const int x0_4 = reinterpret_cast<const int*>(x0.qs)[w];
        const int x1_4 = reinterpret_cast<const int*>(x1.qs)[w];

        int d0 = __dp4a(w_lo, x0_4, 0);
        int d1 = __dp4a(w_hi, x1_4, 0);
        acc += d * (static_cast<float>(sc0) * x0.d * static_cast<float>(d0)
                  + static_cast<float>(sc1) * x1.d * static_cast<float>(d1));
        if (w == 0) {
            acc -= dmin * (static_cast<float>(m0) * x0.s + static_cast<float>(m1) * x1.s);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Four packed 6-bit values (0..63) to signed bytes (-32..31). The top bit keeps a borrow from leaking into the next byte.
__device__ __forceinline__ int q6_signed4(uint32_t v) {
    return static_cast<int>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__global__ void q6_k_dp4a_gemv_kernel(const BlockQ6K* __restrict__ W, const BlockQ8_1_Ops* __restrict__ Xq, float* __restrict__ y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const int nb = n_cols >> 8;
    const BlockQ6K* row = W + static_cast<size_t>(r) * nb;

    // 32 lanes cover both halves: half = lane >> 4 (0..1), q_idx = (lane & 15): 4 groups x 4 bytes = 16 bytes -> 32 weights
    // Even simpler & coalesced: half = lane >> 4 (0..1), sub = (lane >> 2) & 3 (0..3 -> 32-elem subblock), w = lane & 3 (0..3 -> 4 bytes? Wait: 32 weights = 8 words!)
    // Use 16 lanes per half: half = lane >> 4 (0..1), w = (lane & 7) (0..7 -> 4 bytes = 4 weights), part = (lane >> 3) & 1 (0: ql[0..31], 1: ql[32..63])
    const int half = lane >> 4;        // 0 or 1
    const int part = (lane >> 3) & 1;  // 0 (q1, q3) or 1 (q2, q4)
    const int w    = lane & 7;         // 0..7 (4 bytes)
    const int is   = w >> 2;           // 0 or 1 (which 16-elem scale inside 32-elem sub-block)

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ6K& blk = row[b];
        const float d = d_f16(blk.d);
        const uint8_t* ql = blk.ql + half * 64 + part * 32;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t*  sc = blk.scales + half * 8;

        uint32_t ql4, qh4;
        ql4 = dev::ld32_a2(ql + w * 4);
        qh4 = dev::ld32_a2(qh + w * 4);

        const uint32_t sh_lo = part ? 2u : 0u;
        const uint32_t sh_hi = part ? 6u : 4u;
        const uint32_t h_lo = ((qh4 >> sh_lo) & 0x03030303u) << 4;
        const uint32_t h_hi = ((qh4 >> sh_hi) & 0x03030303u) << 4;
        const int w_lo = q6_signed4((ql4 & 0x0F0F0F0Fu) | h_lo);
        const int w_hi = q6_signed4(((ql4 >> 4) & 0x0F0F0F0Fu) | h_hi);

        const int sb_lo = half * 4 + part;       // 32-elem subblock for q1/q2
        const int sb_hi = half * 4 + part + 2;   // 32-elem subblock for q3/q4
        const BlockQ8_1_Ops& x_lo = Xq[b * 8 + sb_lo];
        const BlockQ8_1_Ops& x_hi = Xq[b * 8 + sb_hi];

        int d_lo = __dp4a(w_lo, reinterpret_cast<const int*>(x_lo.qs)[w], 0);
        int d_hi = __dp4a(w_hi, reinterpret_cast<const int*>(x_hi.qs)[w], 0);

        const int sc_lo = sc[is + part * 2];
        const int sc_hi = sc[is + part * 2 + 4];
        acc += d * (static_cast<float>(sc_lo) * x_lo.d * static_cast<float>(d_lo)
                  + static_cast<float>(sc_hi) * x_hi.d * static_cast<float>(d_hi));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ---------------------------------------------------------------------------
// Hyper-Connections on GPU
// ---------------------------------------------------------------------------

__global__ void rms_norm_batched_kernel(const float* __restrict__ R, const float* __restrict__ w, float* __restrict__ out, int n_embd, float eps) {
    const int c = blockIdx.x;
    const float* rc = R + static_cast<size_t>(c) * n_embd;
    const float* wc = w + static_cast<size_t>(c) * n_embd;
    float* oc = out + static_cast<size_t>(c) * n_embd;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = rc[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_sum[k];
        s_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        oc[i] = rc[i] * inv * wc[i];
    }
}

__global__ void silu_scale_kernel(float* x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_silu(x[i] * scale);
}

__global__ void hc_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int hc, int n_embd) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int idx = c * n_embd + d;
        acc += xn[idx] * d_sigmoid(gate[idx]);
    }
    mixed[d] = acc / static_cast<float>(hc);
}

__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ block_out, const float* __restrict__ inject, int hc, int n_embd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * n_embd) return;
    int c = i / n_embd;
    int d = i - c * n_embd;
    float w = 2.0f * d_sigmoid(inject[c] / static_cast<float>(hc));
    R[i] += block_out[d] * w;
}

// ---------------------------------------------------------------------------
// GDN Recurrent Layer on GPU
// ---------------------------------------------------------------------------

__global__ void gdn_conv_silu_kernel(float* __restrict__ cstate, const float* __restrict__ x, const float* __restrict__ kw, float* __restrict__ out, int C, int dc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    // cstate layout: [dc-1, C] oldest first
    float s0 = cstate[0 * C + c];
    float s1 = cstate[1 * C + c];
    float s2 = cstate[2 * C + c];
    float x0 = x[c];
    float acc = kw[c * dc + 0] * s0 + kw[c * dc + 1] * s1 + kw[c * dc + 2] * s2 + kw[c * dc + 3] * x0;
    out[c] = d_silu(acc);
    cstate[0 * C + c] = s1;
    cstate[1 * C + c] = s2;
    cstate[2 * C + c] = x0;
}

__global__ void gdn_l2_norm_qk_kernel(float* __restrict__ h, int h_k, int S, float eps) {
    // blockIdx.x in [0, 2*h_k): first h_k are Q (scaled by 1/sqrt(S)), next h_k are K
    const int idx = blockIdx.x;
    const bool is_q = (idx < h_k);
    float* ptr = h + static_cast<size_t>(idx) * S;
    __shared__ float s_sum[4];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        float v = ptr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_sum[k];
        float inv = rsqrtf(tot + eps);
        if (is_q) inv *= rsqrtf(static_cast<float>(S));
        s_sum[0] = inv;
    }
    __syncthreads();
    const float sc = s_sum[0];
    for (int i = threadIdx.x; i < S; i += blockDim.x) ptr[i] *= sc;
}

// 1 block per V-head (32 blocks), 128 threads (1 thread per j column!) -> zero barriers inside recurrence!
__global__ void gdn_step_and_norm_kernel(
    float* __restrict__ state,
    const float* __restrict__ h,
    const float* __restrict__ z,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ o_out,
    int h_k,
    int S,
    float eps)
{
    const int vh = blockIdx.x;
    const int j = threadIdx.x; // 0..127
    const int kh = vh % h_k;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_o[128];
    __shared__ float s_rms[4];

    const float* qh = h + static_cast<size_t>(kh) * S;
    const float* khead = h + static_cast<size_t>(h_k + kh) * S;
    const float* vh_ptr = h + static_cast<size_t>(2 * h_k + vh) * S;

    s_q[j] = qh[j];
    s_k[j] = khead[j];
    __syncthreads();

    const float beta = d_sigmoid(ba[vh]);
    const float gate = ssm_a[vh] * d_softplus(ba[32 + vh] + dt_bias[vh]);
    const float dec = __expf(gate);

    float* st_h = state + static_cast<size_t>(vh) * S * S; // [i, j] with j fastest -> coalesced!
    float sk = 0.0f;
    for (int i = 0; i < S; ++i) {
        float v = st_h[i * S + j] * dec;
        st_h[i * S + j] = v;
        sk += v * s_k[i];
    }
    const float delta = (vh_ptr[j] - sk) * beta;
    float oj = 0.0f;
    for (int i = 0; i < S; ++i) {
        float v = st_h[i * S + j] + s_k[i] * delta;
        st_h[i * S + j] = v;
        oj += v * s_q[i];
    }
    s_o[j] = oj;

    // Per-head RMSNorm(ssm_norm) * sigmoid(z)
    float ss = warp_sum(oj * oj);
    if ((j & 31) == 0) s_rms[j >> 5] = ss;
    __syncthreads();
    if (j == 0) {
        float tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = rsqrtf(tot / static_cast<float>(S) + eps);
    }
    __syncthreads();
    o_out[static_cast<size_t>(vh) * S + j] = s_o[j] * s_rms[0] * ssm_norm[j] * d_sigmoid(z[static_cast<size_t>(vh) * S + j]);
}

// ---------------------------------------------------------------------------
// QSA Full Attention on GPU
// ---------------------------------------------------------------------------

__global__ void qsa_prep_q_kernel(
    const float* __restrict__ qg,
    const float* __restrict__ q_norm,
    float* __restrict__ q_out,
    float* __restrict__ g_out,
    int pos,
    int head_dim,
    int rope_dim,
    float rope_theta,
    float eps)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const float* src_q = qg + static_cast<size_t>(h) * 2 * head_dim;
    const float* src_g = src_q + head_dim;

    __shared__ float s_q[256];
    __shared__ float s_rms[8];
    float v = src_q[d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) s_rms[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_rms[k];
        s_rms[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    s_q[d] = v * s_rms[0] * q_norm[d];
    __syncthreads();

    float out_v = s_q[d];
    if (d < rope_dim) {
        int half = rope_dim >> 1;
        int pair = (d < half) ? d : (d - half);
        float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_dim));
        float ang = static_cast<float>(pos) * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = s_q[pair], x1 = s_q[pair + half];
        out_v = (d < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    q_out[static_cast<size_t>(h) * head_dim + d] = out_v;
    g_out[static_cast<size_t>(h) * head_dim + d] = src_g[d];
}

__global__ void qsa_prep_kv_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int pos,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float rope_theta,
    float eps)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const float* src_k = k_in + static_cast<size_t>(h) * head_dim;
    const float* src_v = v_in + static_cast<size_t>(h) * head_dim;

    __shared__ float s_k[256];
    __shared__ float s_rms[8];
    float v = src_k[d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) s_rms[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_rms[k];
        s_rms[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    s_k[d] = v * s_rms[0] * k_norm[d];
    __syncthreads();

    float out_k = s_k[d];
    if (d < rope_dim) {
        int half = rope_dim >> 1;
        int pair = (d < half) ? d : (d - half);
        float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_dim));
        float ang = static_cast<float>(pos) * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = s_k[pair], x1 = s_k[pair + half];
        out_k = (d < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    const size_t dst = (static_cast<size_t>(pos) * n_head_kv + h) * head_dim + d;
    k_cache[dst] = f32_to_f16_bits(out_k);
    v_cache[dst] = f32_to_f16_bits(src_v[d]);
}

// Split-K Flash-Decoding for GQA decode (grid = (n_head_kv=2, n_splits), 256 threads = 8 warps = 1 warp per Q head!)
// Eliminates the 8x redundant KV reads and 2 __syncthreads() per KV token (30x faster at 10K context!).
__global__ void qsa_splitk_decode_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ part_o, // [n_head, n_splits, head_dim]
    float* __restrict__ part_m, // [n_head, n_splits]
    float* __restrict__ part_l, // [n_head, n_splits]
    int n_kv,
    int n_splits,
    int n_head,
    int n_head_kv,
    int head_dim)
{
    const int kvh   = blockIdx.x;  // 0..1
    const int split = blockIdx.y;  // 0..n_splits-1
    const int tid   = threadIdx.x; // 0..255
    const int warp  = tid >> 5;    // 0..7 (Q head within GQA group)
    const int lane  = tid & 31;    // 0..31
    const int group = n_head / n_head_kv; // 8
    const int h     = kvh * group + warp;

    const int kv_per_split = (n_kv + n_splits - 1) / n_splits;
    const int kv_beg = split * kv_per_split;
    const int kv_end = min(n_kv, kv_beg + kv_per_split);

    const float* q_ptr = q + static_cast<size_t>(h) * head_dim;
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = q_ptr[k * 32 + lane];

    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const size_t stride = static_cast<size_t>(n_head_kv) * head_dim;
    for (int kv_base = kv_beg; kv_base < kv_end; kv_base += 4) {
        const int n_tile = min(4, kv_end - kv_base);
        for (int j = 0; j < n_tile; ++j) {
            const size_t off = static_cast<size_t>(kv_base + j) * stride + static_cast<size_t>(kvh) * head_dim + tid;
            s_k[j][tid] = d_f16(k_cache[off]);
            s_v[j][tid] = d_f16(v_cache[off]);
        }
        __syncthreads();

        for (int j = 0; j < n_tile; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot += q_reg[k] * s_k[j][k * 32 + lane];
            dot = warp_sum(dot);
            float sc = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = __expf(m_max - m_new);
            float p = __expf(sc - m_new);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = acc[k] * alpha + p * s_v[j][k * 32 + lane];
            m_max = m_new;
        }
        __syncthreads();
    }

    const size_t idx_hs = static_cast<size_t>(h) * n_splits + split;
    if (lane == 0) {
        part_m[idx_hs] = m_max;
        part_l[idx_hs] = l_sum;
    }
    float* dst = part_o + idx_hs * head_dim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k * 32 + lane] = acc[k];
}

__global__ void qsa_splitk_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ g,
    float* __restrict__ out,
    int n_splits,
    int head_dim)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const size_t base_hs = static_cast<size_t>(h) * n_splits;

    float m_global = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        float ms = part_m[base_hs + s];
        if (part_l[base_hs + s] > 0.0f) m_global = fmaxf(m_global, ms);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float ls = part_l[base_hs + s];
        if (ls <= 0.0f) continue;
        float w = __expf(part_m[base_hs + s] - m_global);
        l_tot += ls * w;
        o_tot += part_o[(base_hs + s) * head_dim + d] * w;
    }

    float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    out[static_cast<size_t>(h) * head_dim + d] = val * d_sigmoid(g[static_cast<size_t>(h) * head_dim + d]);
}

// Keep fast single-split kernel for very short n_kv <= 64
__global__ void qsa_gqa_attend_gate_kernel(
    const float* __restrict__ q,
    const float* __restrict__ g,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    int n_kv,
    int n_head,
    int n_head_kv,
    int head_dim)
{
    const int kvh  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = kvh * (n_head / n_head_kv) + warp;

    const float* q_ptr = q + static_cast<size_t>(h) * head_dim;
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = q_ptr[k * 32 + lane];

    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const size_t stride = static_cast<size_t>(n_head_kv) * head_dim;
    for (int kv_base = 0; kv_base < n_kv; kv_base += 4) {
        const int n_tile = min(4, n_kv - kv_base);
        for (int j = 0; j < n_tile; ++j) {
            const size_t off = static_cast<size_t>(kv_base + j) * stride + static_cast<size_t>(kvh) * head_dim + tid;
            s_k[j][tid] = d_f16(k_cache[off]);
            s_v[j][tid] = d_f16(v_cache[off]);
        }
        __syncthreads();
        for (int j = 0; j < n_tile; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot += q_reg[k] * s_k[j][k * 32 + lane];
            dot = warp_sum(dot);
            float sc = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = __expf(m_max - m_new);
            float p = __expf(sc - m_new);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = acc[k] * alpha + p * s_v[j][k * 32 + lane];
            m_max = m_new;
        }
        __syncthreads();
    }
    const float inv_l = 1.0f / l_sum;
    const float* g_ptr = g + static_cast<size_t>(h) * head_dim;
    float* dst = out + static_cast<size_t>(h) * head_dim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        dst[d] = (acc[k] * inv_l) * d_sigmoid(g_ptr[d]);
    }
}

// ---------------------------------------------------------------------------
// Elementwise + Argmax
// ---------------------------------------------------------------------------

__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(gate[i]) * up[i];
}

__global__ void vec_add_scaled_kernel(float* __restrict__ dst, const float* __restrict__ src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i] * scale;
}

__global__ void vec_add_sigmoid_dot_kernel(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ x, const float* __restrict__ w, int n) {
    __shared__ float s_dot[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += x[i] * w[i];
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s_dot[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_dot[k];
        s_dot[0] = d_sigmoid(tot);
    }
    __syncthreads();
    const float sc = s_dot[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] += src[i] * sc;
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits, int n, uint32_t* __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = static_cast<uint32_t>(i); }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_idx = s_idx[0];
}

} // namespace

bool cuda_gemv_any(
    GgmlType type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* d_x,
    float* d_y,
    void* stream,
    bool prequant)
{
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t tsz = ggml_type_byte_size(type);
    const uint64_t row_bytes = (static_cast<uint64_t>(n_cols) / bs) * tsz;
    const uint8_t* d_W = static_cast<const uint8_t*>(d_W_base) + static_cast<uint64_t>(row_offset) * row_bytes;
    auto st = static_cast<cudaStream_t>(stream);

    constexpr int kWarps = 8;
    const int blocks = (n_rows + kWarps - 1) / kWarps;

    switch (type) {
        case GgmlType::IQ4_XS: return cuda_iq4_xs_gemv(d_W, d_x, d_y, n_rows, n_cols, 1, stream, prequant);
        case GgmlType::Q4_K:   return cuda_q4_k_gemv  (d_W, d_x, d_y, n_rows, n_cols, 1, stream, prequant);
        case GgmlType::Q8_0:   return cuda_q8_0_gemv  (d_W, d_x, d_y, n_rows, n_cols, 1, stream, prequant);
        case GgmlType::F32:
            f32_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(reinterpret_cast<const float*>(d_W), d_x, d_y, n_rows, n_cols);
            return true;
        case GgmlType::BF16:
            bf16_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(reinterpret_cast<const uint16_t*>(d_W), d_x, d_y, n_rows, n_cols);
            return true;
        case GgmlType::Q5_K: {
            auto* d_q8 = static_cast<BlockQ8_1_Ops*>(prequant ? cuda_q8_1_buffer() : cuda_q8_1_prepare(d_x, n_cols, stream));
            q5_k_dp4a_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ5K*>(d_W), d_q8, d_y, n_rows, n_cols);
            return true;
        }
        case GgmlType::Q6_K: {
            auto* d_q8 = static_cast<BlockQ8_1_Ops*>(prequant ? cuda_q8_1_buffer() : cuda_q8_1_prepare(d_x, n_cols, stream));
            q6_k_dp4a_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ6K*>(d_W), d_q8, d_y, n_rows, n_cols);
            return true;
        }
        default:
            return false;
    }
}

namespace {

template <int NT>
__global__ void q5_k_dp4a_gemv_t_kernel(const BlockQ5K* __restrict__ W, const BlockQ8_1_Ops* __restrict__ Xq, float* __restrict__ Y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const int nb = n_cols >> 8;
    const int nb_x = n_cols >> 5;
    const BlockQ5K* row = W + static_cast<size_t>(r) * nb;
    const int c = lane >> 3;
    const int w = lane & 7;
    const int j0 = 2 * c, j1 = 2 * c + 1;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ5K& blk = row[b];
        const float d = d_f16(blk.d), dmin = d_f16(blk.dmin);
        float sc0, m0, sc1, m1;
        dev::scale_min_pair(blk.scales, c, sc0, m0, sc1, m1);

        uint32_t q4, qh4;
        q4  = dev::ld32(blk.qs + c * 32 + w * 4);
        qh4 = dev::ld32(blk.qh + w * 4);
        const int wlo4 = static_cast<int>((q4 & 0x0F0F0F0Fu)        | (((qh4 >> j0) & 0x01010101u) << 4));
        const int whi4 = static_cast<int>(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> j1) & 0x01010101u) << 4));

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1_Ops* xrow = Xq + static_cast<size_t>(t) * nb_x;
            const BlockQ8_1_Ops& x0 = xrow[b * 8 + j0];
            const BlockQ8_1_Ops& x1 = xrow[b * 8 + j1];
            const int x0_4 = reinterpret_cast<const int*>(x0.qs)[w];
            const int x1_4 = reinterpret_cast<const int*>(x1.qs)[w];
            int d0 = __dp4a(wlo4, x0_4, 0);
            int d1 = __dp4a(whi4, x1_4, 0);
            acc[t] += d * (static_cast<float>(sc0) * x0.d * static_cast<float>(d0)
                         + static_cast<float>(sc1) * x1.d * static_cast<float>(d1));
            if (w == 0) acc[t] -= dmin * (static_cast<float>(m0) * x0.s + static_cast<float>(m1) * x1.s);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

template <int NT>
__global__ void q6_k_dp4a_gemv_t_kernel(const BlockQ6K* __restrict__ W, const BlockQ8_1_Ops* __restrict__ Xq, float* __restrict__ Y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const int nb = n_cols >> 8;
    const int nb_x = n_cols >> 5;
    const BlockQ6K* row = W + static_cast<size_t>(r) * nb;
    const int half = lane >> 4;
    const int part = (lane >> 3) & 1;
    const int w    = lane & 7;
    const int is   = w >> 2;
    const uint32_t sh_lo = part ? 2u : 0u;
    const uint32_t sh_hi = part ? 6u : 4u;
    const int sb_lo = half * 4 + part;
    const int sb_hi = half * 4 + part + 2;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ6K& blk = row[b];
        const float d = d_f16(blk.d);
        const uint8_t* ql = blk.ql + half * 64 + part * 32;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t*  sc = blk.scales + half * 8;

        uint32_t ql4, qh4;
        ql4 = dev::ld32_a2(ql + w * 4);
        qh4 = dev::ld32_a2(qh + w * 4);
        const uint32_t h_lo = ((qh4 >> sh_lo) & 0x03030303u) << 4;
        const uint32_t h_hi = ((qh4 >> sh_hi) & 0x03030303u) << 4;
        const int w_lo = q6_signed4((ql4 & 0x0F0F0F0Fu) | h_lo);
        const int w_hi = q6_signed4(((ql4 >> 4) & 0x0F0F0F0Fu) | h_hi);

        const float d_sc_lo = d * static_cast<float>(sc[is + part * 2]);
        const float d_sc_hi = d * static_cast<float>(sc[is + part * 2 + 4]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1_Ops* xrow = Xq + static_cast<size_t>(t) * nb_x;
            const BlockQ8_1_Ops& x_lo = xrow[b * 8 + sb_lo];
            const BlockQ8_1_Ops& x_hi = xrow[b * 8 + sb_hi];
            int d_lo = __dp4a(w_lo, reinterpret_cast<const int*>(x_lo.qs)[w], 0);
            int d_hi = __dp4a(w_hi, reinterpret_cast<const int*>(x_hi.qs)[w], 0);
            acc[t] += d_sc_lo * x_lo.d * static_cast<float>(d_lo)
                    + d_sc_hi * x_hi.d * static_cast<float>(d_hi);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

template <int NT>
__global__ void bf16_gemv_t_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const uint16_t* row = W + static_cast<size_t>(r) * n_cols;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < n_cols; i += 32) {
        float w = d_bf16(row[i]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += w * X[static_cast<size_t>(t) * n_cols + i];
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

template <int NT>
__global__ void f32_gemv_t_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n_rows, int n_cols) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const float* row = W + static_cast<size_t>(r) * n_cols;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < n_cols; i += 32) {
        float w = row[i];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += w * X[static_cast<size_t>(t) * n_cols + i];
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

} // namespace

bool cuda_gemv_any_t(
    GgmlType type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* d_X,
    float* d_Y,
    int T,
    void* stream,
    bool prequant)
{
    if (T <= 1) return cuda_gemv_any(type, d_W_base, row_offset, n_rows, n_cols, d_X, d_Y, stream, prequant);
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t tsz = ggml_type_byte_size(type);
    const uint64_t row_bytes = (static_cast<uint64_t>(n_cols) / bs) * tsz;
    const uint8_t* d_W = static_cast<const uint8_t*>(d_W_base) + static_cast<uint64_t>(row_offset) * row_bytes;
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kWarps = 8;
    const int blocks = (n_rows + kWarps - 1) / kWarps;

    if (T <= 4) {
        switch (type) {
            case GgmlType::IQ4_XS: return cuda_iq4_xs_gemv(d_W, d_X, d_Y, n_rows, n_cols, T, stream, prequant);
            case GgmlType::Q4_K:   return cuda_q4_k_gemv  (d_W, d_X, d_Y, n_rows, n_cols, T, stream, prequant);
            case GgmlType::Q8_0:   return cuda_q8_0_gemv  (d_W, d_X, d_Y, n_rows, n_cols, T, stream, prequant);
            case GgmlType::Q5_K: {
                auto* d_q8 = static_cast<BlockQ8_1_Ops*>(prequant ? cuda_q8_1_buffer() : cuda_q8_1_prepare_t(d_X, n_cols, T, stream));
                auto w = reinterpret_cast<const BlockQ5K*>(d_W);
                if      (T == 2) q5_k_dp4a_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                else if (T == 3) q5_k_dp4a_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                else             q5_k_dp4a_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                return true;
            }
            case GgmlType::Q6_K: {
                auto* d_q8 = static_cast<BlockQ8_1_Ops*>(prequant ? cuda_q8_1_buffer() : cuda_q8_1_prepare_t(d_X, n_cols, T, stream));
                auto w = reinterpret_cast<const BlockQ6K*>(d_W);
                if      (T == 2) q6_k_dp4a_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                else if (T == 3) q6_k_dp4a_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                else             q6_k_dp4a_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
                return true;
            }
            case GgmlType::BF16: {
                auto w = reinterpret_cast<const uint16_t*>(d_W);
                if      (T == 2) bf16_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                else if (T == 3) bf16_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                else             bf16_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                return true;
            }
            case GgmlType::F32: {
                auto w = reinterpret_cast<const float*>(d_W);
                if      (T == 2) f32_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                else if (T == 3) f32_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                else             f32_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_X, d_Y, n_rows, n_cols);
                return true;
            }
            default: break;
        }
    }
    for (int t = 0; t < T; ++t) {
        if (!cuda_gemv_any(type, d_W_base, row_offset, n_rows, n_cols,
                           d_X + static_cast<size_t>(t) * n_cols,
                           d_Y + static_cast<size_t>(t) * n_rows, stream, false)) return false;
    }
    return true;
}

void cuda_rms_norm_batched(const float* d_R, const float* d_w, float* d_out, int n_streams, int n_embd, float eps, void* stream) {
    rms_norm_batched_kernel<<<n_streams, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_R, d_w, d_out, n_embd, eps);
}

void cuda_silu_scale(float* d_x, int n, float scale, void* stream) {
    silu_scale_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_x, n, scale);
}

void cuda_hc_gate_mean(const float* d_xn, const float* d_gate, float* d_mixed, int hc, int n_embd, void* stream) {
    hc_gate_mean_kernel<<<(n_embd + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_xn, d_gate, d_mixed, hc, n_embd);
}

void cuda_gr_write(float* d_R, const float* d_block_out, const float* d_inject, int hc, int n_embd, void* stream) {
    int n = hc * n_embd;
    gr_write_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_R, d_block_out, d_inject, hc, n_embd);
}

void cuda_gdn_conv_silu(float* d_conv_state, const float* d_qkv_in, const float* d_kw, float* d_h_out, int channels, int d_conv, void* stream) {
    gdn_conv_silu_kernel<<<(channels + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_conv_state, d_qkv_in, d_kw, d_h_out, channels, d_conv);
}

void cuda_gdn_l2_norm_qk(float* d_h, int h_k, int S, float eps, void* stream) {
    gdn_l2_norm_qk_kernel<<<2 * h_k, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_h, h_k, S, eps);
}

void cuda_gdn_step_and_norm(
    float* d_state, const float* d_h, const float* d_z, const float* d_ba,
    const float* d_ssm_a, const float* d_dt_bias, const float* d_ssm_norm,
    float* d_o_out, int h_k, int h_v, int S, float eps, void* stream)
{
    gdn_step_and_norm_kernel<<<h_v, S, 0, static_cast<cudaStream_t>(stream)>>>(
        d_state, d_h, d_z, d_ba, d_ssm_a, d_dt_bias, d_ssm_norm, d_o_out, h_k, S, eps);
}

void cuda_qsa_prep_qkv(
    const float* d_qg, const float* d_k_in, const float* d_v_in,
    const float* d_q_norm, const float* d_k_norm,
    float* d_q_out, float* d_g_out, uint16_t* d_k_cache, uint16_t* d_v_cache,
    int pos, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps, void* stream)
{
    auto st = static_cast<cudaStream_t>(stream);
    qsa_prep_q_kernel<<<n_head, head_dim, 0, st>>>(d_qg, d_q_norm, d_q_out, d_g_out, pos, head_dim, rope_dim, rope_theta, eps);
    qsa_prep_kv_kernel<<<n_head_kv, head_dim, 0, st>>>(d_k_in, d_v_in, d_k_norm, d_k_cache, d_v_cache, pos, n_head_kv, head_dim, rope_dim, rope_theta, eps);
}

void cuda_qsa_gqa_attend_gate(
    const float* d_q, const float* d_g, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out, int n_kv, int n_head, int n_head_kv, int head_dim, void* stream)
{
    auto st = static_cast<cudaStream_t>(stream);
    if (n_kv <= 64) {
        qsa_gqa_attend_gate_kernel<<<n_head_kv, 256, 0, st>>>(
            d_q, d_g, d_k_cache, d_v_cache, d_out, n_kv, n_head, n_head_kv, head_dim);
        return;
    }
    constexpr int kMaxSplits = 64;
    static float* d_part_o = nullptr;
    static float* d_part_m = nullptr;
    static float* d_part_l = nullptr;
    if (!d_part_o) {
        cudaMalloc(&d_part_o, static_cast<size_t>(16 * kMaxSplits * 256) * sizeof(float));
        cudaMalloc(&d_part_m, static_cast<size_t>(16 * kMaxSplits) * sizeof(float));
        cudaMalloc(&d_part_l, static_cast<size_t>(16 * kMaxSplits) * sizeof(float));
    }
    int n_splits = (n_kv + 63) / 64;
    if (n_splits > kMaxSplits) n_splits = kMaxSplits;
    dim3 g_sk(n_head_kv, n_splits);
    qsa_splitk_decode_kernel<<<g_sk, 256, 0, st>>>(
        d_q, d_k_cache, d_v_cache, d_part_o, d_part_m, d_part_l, n_kv, n_splits, n_head, n_head_kv, head_dim);
    qsa_splitk_combine_kernel<<<n_head, head_dim, 0, st>>>(
        d_part_o, d_part_m, d_part_l, d_g, d_out, n_splits, head_dim);
}

void cuda_silu_mul(const float* d_gate, const float* d_up, float* d_out, int n, void* stream) {
    silu_mul_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_gate, d_up, d_out, n);
}

void cuda_vec_add_scaled(float* d_dst, const float* d_src, float scale, int n, void* stream) {
    vec_add_scaled_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, scale, n);
}

void cuda_vec_add_sigmoid_dot(float* d_dst, const float* d_src, const float* d_x, const float* d_w, int n, void* stream) {
    vec_add_sigmoid_dot_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, d_x, d_w, n);
}

void cuda_argmax_f32(const float* d_logits, int n, uint32_t* d_out_idx, void* stream) {
    argmax_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_logits, n, d_out_idx);
}

// ---------------------------------------------------------------------------
// Fused T-token (T <= 4) GDN verify: conv1d+SiLU+snapshots + L2-norm + SRAM S-recurrence!
// ---------------------------------------------------------------------------
__global__ void gdn_conv_silu_verify_t_kernel(
    float* __restrict__ cstate,
    float* __restrict__ csnap0,
    float* __restrict__ csnap1,
    float* __restrict__ csnap2,
    const float* __restrict__ qkvz, // [T, 12288]
    const float* __restrict__ kw,   // [C, dc]
    float* __restrict__ h_out,      // [T, C]
    int T, int C, int dc)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = cstate[0 * C + c];
    float s1 = cstate[1 * C + c];
    float s2 = cstate[2 * C + c];
    const float w0 = kw[c * dc + 0];
    const float w1 = kw[c * dc + 1];
    const float w2 = kw[c * dc + 2];
    const float w3 = kw[c * dc + 3];

    for (int t = 0; t < T; ++t) {
        float x0 = qkvz[static_cast<size_t>(t) * 12288 + c];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0;
        h_out[static_cast<size_t>(t) * C + c] = d_silu(acc);
        s0 = s1; s1 = s2; s2 = x0;
        if (t < T - 1) {
            float* sn = (t == 0) ? csnap0 : (t == 1) ? csnap1 : csnap2;
            if (sn) {
                sn[0 * C + c] = s0;
                sn[1 * C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }
    cstate[0 * C + c] = s0;
    cstate[1 * C + c] = s1;
    cstate[2 * C + c] = s2;
}

__global__ void gdn_l2_norm_qk_verify_t_kernel(float* __restrict__ h_all, int T, int C, int h_k, int S, float eps) {
    const int idx = blockIdx.x; // 0 .. 2*h_k-1
    const int t = blockIdx.y;   // 0 .. T-1
    const bool is_q = (idx < h_k);
    float* ptr = h_all + static_cast<size_t>(t) * C + static_cast<size_t>(idx) * S;
    __shared__ float s_sum[4];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        float v = ptr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_sum[k];
        float inv = rsqrtf(tot + eps);
        if (is_q) inv *= rsqrtf(static_cast<float>(S));
        s_sum[0] = inv;
    }
    __syncthreads();
    const float sc = s_sum[0];
    for (int i = threadIdx.x; i < S; i += blockDim.x) ptr[i] *= sc;
}

// 128 blocks (32 v-heads x 4 j-splits of 32 cols), 32 threads/block (1 warp, 16 KiB SRAM)
__global__ void gdn_step_verify_t_kernel(
    float* __restrict__ state,
    float* __restrict__ ssnap0,
    float* __restrict__ ssnap1,
    float* __restrict__ ssnap2,
    const float* __restrict__ h_all, // [T, 8192]
    const float* __restrict__ ba_all,// [T, 64]
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ o_raw,       // [T, h_v * S]
    int T, int C, int h_k, int h_v, int S)
{
    const int vh = blockIdx.x;
    const int j0 = blockIdx.y * 32;
    const int lane = threadIdx.x;
    const int j = j0 + lane;
    const int kh = vh % h_k;

    __shared__ float s_st[128][32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const size_t vh_off = static_cast<size_t>(vh) * S * S;
    float* st_h = state + vh_off;
    for (int i = 0; i < S; ++i) {
        s_st[i][lane] = st_h[i * S + j];
    }

    const float a_val = ssm_a[vh];
    const float dt_b  = dt_bias[vh];

    for (int t = 0; t < T; ++t) {
        const float* ht = h_all + static_cast<size_t>(t) * C;
        const float* qh = ht + static_cast<size_t>(kh) * S;
        const float* kh_p = ht + static_cast<size_t>(h_k + kh) * S;
        const float* vh_p = ht + static_cast<size_t>(2 * h_k + vh) * S;
        for (int i = lane; i < S; i += 32) {
            s_q[i] = qh[i];
            s_k[i] = kh_p[i];
        }
        __syncwarp();

        const float* bat = ba_all + static_cast<size_t>(t) * 64;
        const float beta = d_sigmoid(bat[vh]);
        const float dec  = __expf(a_val * d_softplus(bat[32 + vh] + dt_b));

        float sk = 0.0f;
        for (int i = 0; i < S; ++i) {
            float v = s_st[i][lane] * dec;
            s_st[i][lane] = v;
            sk += v * s_k[i];
        }
        const float delta = (vh_p[j] - sk) * beta;
        float oj = 0.0f;
        for (int i = 0; i < S; ++i) {
            float v = s_st[i][lane] + s_k[i] * delta;
            s_st[i][lane] = v;
            oj += v * s_q[i];
        }
        o_raw[(static_cast<size_t>(t) * h_v + vh) * S + j] = oj;

        if (t < T - 1) {
            float* sn = (t == 0) ? ssnap0 : (t == 1) ? ssnap1 : ssnap2;
            if (sn) {
                float* sn_h = sn + vh_off;
                for (int i = 0; i < S; ++i) sn_h[i * S + j] = s_st[i][lane];
            }
        }
        __syncwarp();
    }

    for (int i = 0; i < S; ++i) {
        st_h[i * S + j] = s_st[i][lane];
    }
}

__global__ void gdn_rmsnorm_gate_verify_t_kernel(
    float* __restrict__ o_io,        // [T, h_v * S]
    const float* __restrict__ qkvz,  // [T, 12288] (z starts at offset C=8192)
    const float* __restrict__ ssm_norm,
    int C, int h_v, int S, float eps)
{
    const int vh = blockIdx.x;
    const int t  = blockIdx.y;
    const int j  = threadIdx.x; // 0..127
    float* o_ptr = o_io + (static_cast<size_t>(t) * h_v + vh) * S;
    const float* z_ptr = qkvz + static_cast<size_t>(t) * 12288 + C + static_cast<size_t>(vh) * S;

    float oj = o_ptr[j];
    __shared__ float s_rms[4];
    float ss = warp_sum(oj * oj);
    if ((j & 31) == 0) s_rms[j >> 5] = ss;
    __syncthreads();
    if (j == 0) {
        float tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = rsqrtf(tot / static_cast<float>(S) + eps);
    }
    __syncthreads();
    o_ptr[j] = oj * s_rms[0] * ssm_norm[j] * d_sigmoid(z_ptr[j]);
}

void cuda_gdn_verify_t(
    float* d_conv_state,
    float* d_ssm_state,
    float* d_conv_snap0, float* d_conv_snap1, float* d_conv_snap2,
    float* d_ssm_snap0,  float* d_ssm_snap1,  float* d_ssm_snap2,
    const float* d_qkvz,
    const float* d_ba,
    const float* d_conv_w,
    const float* d_ssm_a,
    const float* d_dt_bias,
    const float* d_ssm_norm,
    float* d_h_gdn_buf,
    float* d_o_out,
    int T, int conv_c, int conv_k, int h_k, int h_v, int S, float eps, void* stream)
{
    if (T <= 0) return;
    auto st = static_cast<cudaStream_t>(stream);
    gdn_conv_silu_verify_t_kernel<<<(conv_c + 255) / 256, 256, 0, st>>>(
        d_conv_state, d_conv_snap0, d_conv_snap1, d_conv_snap2,
        d_qkvz, d_conv_w, d_h_gdn_buf, T, conv_c, conv_k);
    dim3 g_l2(2 * h_k, T);
    gdn_l2_norm_qk_verify_t_kernel<<<g_l2, 128, 0, st>>>(d_h_gdn_buf, T, conv_c, h_k, S, eps);
    dim3 g_st(h_v, S / 32);
    gdn_step_verify_t_kernel<<<g_st, 32, 0, st>>>(
        d_ssm_state, d_ssm_snap0, d_ssm_snap1, d_ssm_snap2,
        d_h_gdn_buf, d_ba, d_ssm_a, d_dt_bias, d_o_out, T, conv_c, h_k, h_v, S);
    dim3 g_rn(h_v, T);
    gdn_rmsnorm_gate_verify_t_kernel<<<g_rn, S, 0, st>>>(d_o_out, d_qkvz, d_ssm_norm, conv_c, h_v, S, eps);
}

} // namespace fermi
