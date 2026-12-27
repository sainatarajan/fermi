#include "fermi/inkling2_hybrid.hpp"

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/cuda_engine_ops.hpp"
#include "fermi/cuda_quant.hpp"
#include "fermi/dense_ops.hpp"

#include <windows.h>
#include <nvml.h>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>

namespace fermi {

namespace {

// Fixed by the GPU kernels; init() refuses a file with other values
constexpr int N = 2304, H = 24, HK = 8, D = 128, R = 16, E = 128, F = 1152, CK = 4, RANK = 64, TOPK = 8;
constexpr int QK = H / HK;                   // query heads per KV head
constexpr int KV = HK * D, QN = H * D;
constexpr int kSwa = 1024, kRel = 1024;
constexpr int kRing = kSwa + 8;              // sliding-window KV positions kept; the 8 spare ones allow a rollback
constexpr int kRaw = 8;                      // convolution inputs kept per channel
constexpr int kRawRow = 2 * KV + 2 * N;      // K, V, attention, FFN
constexpr int kProj = 2 * QN + H * R + 2 * KV;
constexpr int kSub = 512;                    // tokens per attention batch when reading a prompt
constexpr int kMaxPrompt = 8192;             // tokens per pass over the layers
constexpr int kSlice = 1024;                 // tokens per expert multiplication
constexpr int kMaxSplit = 16;
constexpr int kPinGroup = 8, kPinGroups = 6; // staging for expert uploads
constexpr int kLoadSlots = 8;
constexpr size_t kPinSlot = 5632ull << 10;   // room for the largest expert (Q5_K / Q5_0)
constexpr float kMixEps = 1e-6f;
constexpr const char* kProfile = "fermi_inkling2_profile.bin";

using clock_t_ = std::chrono::steady_clock;
double ms_since(clock_t_::time_point t) { return std::chrono::duration<double, std::milli>(clock_t_::now() - t).count(); }

// ---------------------------------------------------------------------------
// Kernels. [T] is always the slowest dimension of a token buffer unless noted.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float from_half(uint16_t b) { __half h; memcpy(&h, &b, 2); return __half2float(h); }
__device__ __forceinline__ uint16_t to_half(float v) { __half h = __float2half(v); uint16_t b; memcpy(&b, &h, 2); return b; }
__device__ __forceinline__ float from_bf16(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ float warp_all(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Sum over a block of up to 256 threads; every thread gets the result
__device__ __forceinline__ float block_all(float v, float* shared8) {
    const float w = warp_all(v);
    if ((threadIdx.x & 31) == 0) shared8[threadIdx.x >> 5] = w;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < blockDim.x / 32; ++i) s += shared8[i];
    __syncthreads();
    return s;
}

// out = x / rms(x) * w
__global__ void norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, float eps) {
    __shared__ float sh[8];
    const size_t row = static_cast<size_t>(blockIdx.x) * N;
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += x[row + i] * x[row + i];
    const float inv = rsqrtf(block_all(s, sh) / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[row + i] = x[row + i] * inv * (w ? w[i] : 1.0f);
}

struct MixArgs {
    const float* st[5]; // normalized states, then optionally the raw current stream
    int n = 0;
    bool last_raw = false;
};

// Attention over depth. out is [query][stride][N].
__global__ void mix_kernel(const MixArgs a, const float* __restrict__ queries, int nq, float* __restrict__ out, int stride) {
    __shared__ float sh[8][20];
    __shared__ float shn[8];
    __shared__ float p[20];
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t row = static_cast<size_t>(t) * N;
    float inv = 1.0f;
    if (a.last_raw) {
        const float* c = a.st[a.n - 1] + row;
        float s = 0.0f;
        for (int i = tid; i < N; i += 256) s += c[i] * c[i];
        inv = rsqrtf(block_all(s, shn) / N + kMixEps);
    }
    for (int q = 0; q < nq; ++q) {
        for (int k = 0; k < a.n; ++k) {
            float s = 0.0f;
            for (int i = tid; i < N; i += 256) s += a.st[k][row + i] * queries[q * N + i];
            s = warp_all(s);
            if ((tid & 31) == 0) sh[tid >> 5][q * a.n + k] = s;
        }
    }
    __syncthreads();
    if (tid < nq) {
        float s[5], m = -1e30f, sum = 0.0f;
        for (int k = 0; k < a.n; ++k) {
            s[k] = 0.0f;
            for (int w = 0; w < 8; ++w) s[k] += sh[w][tid * a.n + k];
            s[k] *= (a.last_raw && k == a.n - 1 ? inv : 1.0f) / 48.0f; // sqrt(N)
            m = fmaxf(m, s[k]);
        }
        for (int k = 0; k < a.n; ++k) sum += s[k] = expf(s[k] - m);
        for (int k = 0; k < a.n; ++k) p[tid * a.n + k] = s[k] / sum * (a.last_raw && k == a.n - 1 ? inv : 1.0f);
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
        float* o = out + (static_cast<size_t>(q) * stride + t) * N;
        for (int i = tid; i < N; i += 256) {
            float v = 0.0f;
            for (int k = 0; k < a.n; ++k) v += p[q * a.n + k] * a.st[k][row + i];
            o[i] = v;
        }
    }
}

// both[c][t] = [norm(in[c][t]), norm(msg[c][t])]
__global__ void ctrl_norm_kernel(const float* __restrict__ in, const float* __restrict__ msg, float* __restrict__ both, int stride) {
    __shared__ float sh[8];
    const size_t row = static_cast<size_t>(blockIdx.y) * stride + blockIdx.x;
    for (int half = 0; half < 2; ++half) {
        const float* x = (half ? msg : in) + row * N;
        float* o = both + (row * 2 + half) * N;
        float s = 0.0f;
        for (int i = threadIdx.x; i < N; i += 256) s += x[i] * x[i];
        const float inv = rsqrtf(block_all(s, sh) / N + kMixEps);
        for (int i = threadIdx.x; i < N; i += 256) o[i] = x[i] * inv;
    }
}

// g[c][t][RANK] = down[c] * both[c][t], eight rows per block
__global__ void ctrl_down_kernel(const uint16_t* __restrict__ down, const float* __restrict__ both, float* __restrict__ g, int stride) {
    const int c = blockIdx.z, r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t row = static_cast<size_t>(c) * stride + blockIdx.y;
    const uint16_t* w = down + (static_cast<size_t>(c) * RANK + r) * 2 * N;
    const float* x = both + row * 2 * N;
    float s = 0.0f;
    for (int i = lane; i < 2 * N; i += 32) s += from_half(w[i]) * x[i];
    s = warp_all(s);
    if (lane == 0) g[row * RANK + r] = s;
}

// out[c][t] = norm(in - tanh(forget * g) * in + tanh(gain * g) * msg) * w[c]
__global__ void ctrl_apply_kernel(const uint16_t* __restrict__ gain, const uint16_t* __restrict__ forget, const float* __restrict__ in, const float* __restrict__ msg,
                                  const float* __restrict__ g, const float* __restrict__ w, int w_stride, float* __restrict__ out, int stride, float eps) {
    __shared__ float sh[8];
    __shared__ float sg[RANK];
    const int c = blockIdx.y;
    const size_t row = static_cast<size_t>(c) * stride + blockIdx.x;
    if (threadIdx.x < RANK) sg[threadIdx.x] = g[row * RANK + threadIdx.x];
    __syncthreads();
    float* o = out + row * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) {
        const uint16_t* a = gain + (static_cast<size_t>(c) * N + i) * RANK;
        const uint16_t* f = forget + (static_cast<size_t>(c) * N + i) * RANK;
        float sa = 0.0f, sf = 0.0f;
        for (int k = 0; k < RANK; ++k) { sa += from_half(a[k]) * sg[k]; sf += from_half(f[k]) * sg[k]; }
        const float x = in[row * N + i];
        const float v = x - tanhf(sf) * x + tanhf(sa) * msg[row * N + i];
        o[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_all(ss, sh) / N + eps);
    for (int i = threadIdx.x; i < N; i += 256) o[i] *= inv * w[c * w_stride + i];
}

struct QArgs {
    float *q, *r;               // in place
    int q_stride, r_stride;
    const float* in;            // normalized Q input
    const uint16_t* sink_w;
    const float *q_clip, *r_clip;
    float* sink;                // [T][H]
    float qk_clip, rel_clip, log_floor, log_alpha;
    int pos;
    bool swa;
};

__global__ void prep_q_kernel(const QArgs a) {
    __shared__ float sh[8];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x; // 128 threads
    const float tau = a.swa ? 1.0f : 1.0f + a.log_alpha * logf(fmaxf(1.0f, static_cast<float>(a.pos + t + 1) / a.log_floor));
    float* q = a.q + static_cast<size_t>(t) * a.q_stride + h * D + i;
    const float v = *q * a.q_clip[h * D + i];
    float n = sqrtf(block_all(v * v, sh));
    *q = v * (n > a.qk_clip ? a.qk_clip / n : 1.0f) * tau * rsqrtf(static_cast<float>(D)); // attention scores divide by sqrt(D)

    float* r = a.r + static_cast<size_t>(t) * a.r_stride + h * R + i;
    const float rv = i < R ? *r * a.r_clip[h * R + i] : 0.0f;
    n = sqrtf(block_all(rv * rv, sh));
    if (i < R) *r = rv * (n > a.rel_clip ? a.rel_clip / n : 1.0f) * tau;

    const float* x = a.in + static_cast<size_t>(t) * N;
    float s = 0.0f;
    for (int k = i; k < N; k += D) s += from_bf16(a.sink_w[h * N + k]) * x[k];
    s = block_all(s, sh);
    if (i == 0) a.sink[t * H + h] = s;
}

struct KvArgs {
    const float *k, *v;          // raw projections
    int k_stride, v_stride;
    const float *k_conv, *v_conv;
    const float* dyn;            // [2][T][HK * CK] or null
    int dyn_stride;
    float* raw;                  // convolution input ring of this slot
    uint16_t *kc, *vc;
    int pos, base, wrap;         // position p is stored at (p - base) % wrap
    float qk_clip, eps;
    bool store_raw;
};

// Convolution input of channel c at batch index t, which may lie before the batch
__device__ __forceinline__ float conv_in(const float* x, int stride, const float* raw, int raw_off, int c, int t, int pos) {
    if (t >= 0) return x[static_cast<size_t>(t) * stride + c];
    return pos + t < 0 ? 0.0f : raw[static_cast<size_t>((pos + t) % kRaw) * kRawRow + raw_off + c];
}

__global__ void prep_kv_kernel(const KvArgs a) {
    __shared__ float sh[8];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, c = h * D + i; // 128 threads
    const size_t dst = static_cast<size_t>((a.pos + t - a.base) % a.wrap) * KV + c;
    const float scale = rsqrtf(static_cast<float>((a.dyn ? 2 : 1) * CK + 1));
    for (int m = 0; m < 2; ++m) {
        const float* x = m ? a.v : a.k;
        const int stride = m ? a.v_stride : a.k_stride, off = m ? KV : 0;
        const float* w = (m ? a.v_conv : a.k_conv) + c * CK;
        const float now = x[static_cast<size_t>(t) * stride + c];
        float s = now;
        #pragma unroll
        for (int lag = 0; lag < CK; ++lag) {
            float tap = w[CK - 1 - lag];
            if (a.dyn) tap += a.dyn[(static_cast<size_t>(m) * a.dyn_stride + t) * HK * CK + h * CK + lag];
            s += tap * conv_in(x, stride, a.raw, off, c, t - lag, a.pos);
        }
        s *= scale;
        const float ss = block_all(s * s, sh);
        if (m == 0) {
            const float n = sqrtf(ss);
            a.kc[dst] = to_half(s * (n > a.qk_clip ? a.qk_clip / n : 1.0f));
        } else {
            a.vc[dst] = to_half(s * rsqrtf(ss / D + a.eps));
        }
        if (a.store_raw) a.raw[static_cast<size_t>((a.pos + t) % kRaw) * kRawRow + off + c] = now;
    }
}

// Saves the convolution inputs of the last kRaw tokens of a batch
__global__ void store_raw_kernel(const float* __restrict__ x, int stride, int cols, float* __restrict__ raw, int off, int pos, int T) {
    const int t = T - 1 - static_cast<int>(blockIdx.y);
    for (int c = blockIdx.x * 256 + threadIdx.x; c < cols; c += gridDim.x * 256) raw[static_cast<size_t>((pos + t) % kRaw) * kRawRow + off + c] = x[static_cast<size_t>(t) * stride + c];
}

struct AttnArgs {
    const float *q, *r;
    int q_stride, r_stride;
    const uint16_t *kc, *vc;
    const float* rel_bias;
    int pos, base, wrap;
    bool swa;
    int splits;
    float *po, *pm, *pl;         // [T][H][splits]([D])
    const float *sink, *gate;
    int gate_stride;
    float* out;                  // [T][H * D]
};

// One block per (KV head, split, token). Its 3 query heads share the K and V loads. Every warp takes every n-th position.
__global__ void attn_kernel(const AttnArgs a) {
    __shared__ float sm[QK][8], sl[QK][8], so[QK][8][D];
    const int g = blockIdx.x % HK, sp = blockIdx.x / HK, t = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int P = a.pos + t, first = a.swa && P >= kSwa ? P - kSwa + 1 : 0;
    const int step = a.splits * 8;

    float q[QK][4], r[QK], m[QK], l[QK], o[QK][4];
    #pragma unroll
    for (int j = 0; j < QK; ++j) {
        const float* qh = a.q + static_cast<size_t>(t) * a.q_stride + (g * QK + j) * D + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { q[j][i] = qh[i]; o[j][i] = 0.0f; }
        r[j] = lane < R ? a.r[static_cast<size_t>(t) * a.r_stride + (g * QK + j) * R + lane] : 0.0f;
        m[j] = -1e30f;
        l[j] = 0.0f;
    }
    for (int p = first + sp * 8 + w; p <= P; p += step) {
        const size_t idx = (static_cast<size_t>((p - a.base) % a.wrap) * HK + g) * D + lane * 4;
        const uint2 kb = *reinterpret_cast<const uint2*>(a.kc + idx), vb = *reinterpret_cast<const uint2*>(a.vc + idx);
        const float k0 = from_half(kb.x & 0xFFFF), k1 = from_half(kb.x >> 16), k2 = from_half(kb.y & 0xFFFF), k3 = from_half(kb.y >> 16);
        const float v0 = from_half(vb.x & 0xFFFF), v1 = from_half(vb.x >> 16), v2 = from_half(vb.y & 0xFFFF), v3 = from_half(vb.y >> 16);
        const int d = P - p;
        const float rb = d < kRel && lane < R ? a.rel_bias[d * R + lane] : 0.0f;
        #pragma unroll
        for (int j = 0; j < QK; ++j) {
            const float s = warp_all(q[j][0] * k0 + q[j][1] * k1 + q[j][2] * k2 + q[j][3] * k3 + rb * r[j]);
            const float nm = fmaxf(m[j], s), fo = expf(m[j] - nm), fn = expf(s - nm);
            m[j] = nm;
            l[j] = l[j] * fo + fn;
            o[j][0] = o[j][0] * fo + fn * v0;
            o[j][1] = o[j][1] * fo + fn * v1;
            o[j][2] = o[j][2] * fo + fn * v2;
            o[j][3] = o[j][3] * fo + fn * v3;
        }
    }
    #pragma unroll
    for (int j = 0; j < QK; ++j) {
        if (lane == 0) { sm[j][w] = m[j]; sl[j][w] = l[j]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) so[j][w][lane * 4 + i] = o[j][i];
    }
    __syncthreads();
    const int i = threadIdx.x;
    if (i >= D) return;
    #pragma unroll
    for (int j = 0; j < QK; ++j) {
        float mm = sm[j][0], ll = 0.0f, oo = 0.0f;
        for (int k = 1; k < 8; ++k) mm = fmaxf(mm, sm[j][k]);
        for (int k = 0; k < 8; ++k) { const float f = expf(sm[j][k] - mm); ll += sl[j][k] * f; oo += so[j][k][i] * f; }
        const size_t at = (static_cast<size_t>(t) * H + g * QK + j) * a.splits + sp;
        a.po[at * D + i] = oo;
        if (i == 0) { a.pm[at] = mm; a.pl[at] = ll; }
    }
}

// Joins the splits, adds the sink (it competes in the softmax but has no value) and applies the output gate
__global__ void attn_out_kernel(const AttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x; // 128 threads
    const size_t at = (static_cast<size_t>(t) * H + h) * a.splits;
    const float sink = a.sink[t * H + h];
    float m = sink, l = 0.0f, o = 0.0f;
    for (int s = 0; s < a.splits; ++s) m = fmaxf(m, a.pm[at + s]);
    for (int s = 0; s < a.splits; ++s) { const float f = expf(a.pm[at + s] - m); l += a.pl[at + s] * f; o += a.po[(at + s) * D + i] * f; }
    const float g = a.gate[static_cast<size_t>(t) * a.gate_stride + h * D + i];
    a.out[static_cast<size_t>(t) * QN + h * D + i] = o / (l + expf(sink - m)) / (1.0f + expf(-g));
}

// out = conv(y + y2) + base. y2 (CPU part of the experts) and base may be null.
__global__ void conv_add_kernel(const float* __restrict__ y, const float* __restrict__ y2, const float* __restrict__ w, float* __restrict__ raw, int raw_off,
                                const float* base, float* out, int pos, bool store) {
    const int t = blockIdx.y;
    const float scale = rsqrtf(static_cast<float>(CK + 1));
    for (int c = blockIdx.x * 256 + threadIdx.x; c < N; c += gridDim.x * 256) {
        const auto in = [&](int k) {
            return conv_in(y, N, raw, raw_off, c, k, pos) + (y2 && k >= 0 ? y2[static_cast<size_t>(k) * N + c] : 0.0f);
        };
        const float now = in(t);
        float s = now;
        #pragma unroll
        for (int lag = 0; lag < CK; ++lag) s += w[c * CK + CK - 1 - lag] * (lag ? in(t - lag) : now);
        const size_t at = static_cast<size_t>(t) * N + c;
        out[at] = s * scale + (base ? base[at] : 0.0f);
        if (store) raw[static_cast<size_t>((pos + t) % kRaw) * kRawRow + raw_off + c] = now;
    }
}

// Router logits, eight experts per block
__global__ void router_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out) {
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    float s = 0.0f;
    for (int i = lane; i < N; i += 32) s += w[static_cast<size_t>(e) * N + i] * x[static_cast<size_t>(t) * N + i];
    s = warp_all(s);
    if (lane == 0) out[static_cast<size_t>(t) * E + e] = s;
}

// Copies KV rows between a ring and linear memory: dst[(p - dst_base) % dst_wrap] = src[(p - src_base) % src_wrap]
__global__ void kv_copy_kernel(const uint16_t* __restrict__ src, int sb, int sw, uint16_t* __restrict__ dst, int db, int dw, int first) {
    const int p = first + blockIdx.x;
    const auto* s = reinterpret_cast<const uint2*>(src + static_cast<size_t>((p - sb) % sw) * KV);
    auto* d = reinterpret_cast<uint2*>(dst + static_cast<size_t>((p - db) % dw) * KV);
    d[threadIdx.x] = s[threadIdx.x]; // 256 threads x 4 values
}

// ---- Expert multiplication for prompts: unpack to fp16, then cuBLAS ----

__global__ void unpack_nvfp4_kernel(const BlockNvfp4* __restrict__ src, uint16_t* __restrict__ dst, size_t n, float scale) {
    const size_t b = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (b >= n) return;
    const int i = threadIdx.x & 31, grp = i >> 3;
    const uint32_t e = src[b].d[grp];
    const float s = e == 0x7F ? 0.0f : 128.0f * scale * from_half(static_cast<uint16_t>(e << 7));
    const uint8_t q = src[b].qs[i];
    const auto val = [](uint32_t c) {
        const int m = c & 7, v = m < 4 ? m : (2 + (m & 1)) << ((m >> 1) - 1);
        return static_cast<float>(c & 8 ? -v : v);
    };
    uint16_t* o = dst + b * 64 + grp * 16 + (i & 7);
    o[0] = to_half(s * val(q & 15));
    o[8] = to_half(s * val(q >> 4));
}

__device__ __constant__ int8_t d_iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Q5_0 and IQ4_NL: 32 weights per block, one thread per weight
template <typename Block>
__global__ void unpack_32_kernel(const Block* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t b = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (b >= n) return;
    const int i = threadIdx.x & 31;
    const uint8_t q = src[b].qs[i & 15];
    const int c = i < 16 ? q & 15 : q >> 4;
    int v;
    if constexpr (sizeof(Block) == sizeof(BlockQ5_0)) v = (c | (((src[b].qh[i >> 3] >> (i & 7)) & 1) << 4)) - 16;
    else v = d_iq4[c];
    dst[b * 32 + i] = to_half(from_half(src[b].d) * static_cast<float>(v));
}

__global__ void gather_kernel(const float* __restrict__ x, const int* __restrict__ idx, uint16_t* __restrict__ out) {
    const float* s = x + static_cast<size_t>(idx[blockIdx.x]) * N;
    for (int i = threadIdx.x; i < N; i += 256) out[static_cast<size_t>(blockIdx.x) * N + i] = to_half(s[i]);
}

__global__ void situ_kernel(const uint16_t* __restrict__ gu, uint16_t* __restrict__ h, float beta, float lin) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < F; i += 128) {
        const float g = from_half(gu[t * 2 * F + i]), u = from_half(gu[t * 2 * F + F + i]);
        h[t * F + i] = to_half(beta * tanhf(g / beta) / (1.0f + expf(-g)) * lin * tanhf(u / lin));
    }
}

// A token appears at most once per expert, so the additions of one launch never collide
__global__ void scatter_kernel(const uint16_t* __restrict__ y, const int* __restrict__ idx, const float* __restrict__ w, float* __restrict__ out) {
    float* o = out + static_cast<size_t>(idx[blockIdx.x]) * N;
    for (int i = threadIdx.x; i < N; i += 256) o[i] += w[blockIdx.x] * from_half(y[static_cast<size_t>(blockIdx.x) * N + i]);
}

cudaStream_t S(void* s) { return static_cast<cudaStream_t>(s); }
cudaEvent_t EV(void* e) { return static_cast<cudaEvent_t>(e); }

constexpr size_t kFloat = sizeof(float), kHalf = sizeof(uint16_t);
size_t pad(size_t n) { return (n + 255) & ~static_cast<size_t>(255); }

template <typename T>
T* carve(uint8_t*& p, size_t count) {
    T* r = reinterpret_cast<T*>(p);
    p += pad(count * sizeof(T));
    return r;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

} // namespace

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

Inkling2Engine::~Inkling2Engine() {
    if (stream_) cudaDeviceSynchronize();
    for (void* p : {static_cast<void*>(d_dense_), static_cast<void*>(d_state_), static_cast<void*>(d_step_), d_moe_scratch_, static_cast<void*>(d_logits_),
                    static_cast<void*>(d_argmax_), static_cast<void*>(d_arena_)}) if (p) cudaFree(p);
    for (void* p : {static_cast<void*>(h_x_), static_cast<void*>(h_y_), static_cast<void*>(h_probs_), static_cast<void*>(h_emb_), static_cast<void*>(h_argmax_),
                    static_cast<void*>(h_pin_)}) if (p) cudaFreeHost(p);
    for (auto* v : {&ev_pin_, &ev_loaded_, &ev_free_}) for (void* e : *v) cudaEventDestroy(EV(e));
    for (void* e : {ev_flush_, ev_route_, ev_swap_}) if (e) cudaEventDestroy(EV(e));
    if (stream_) cudaStreamDestroy(S(stream_));
    if (copy_stream_) cudaStreamDestroy(S(copy_stream_));
}

size_t Inkling2Engine::work_bytes(int cap, bool decode) {
    uint8_t* p = nullptr;
    carve_work(p, cap, decode);
    return reinterpret_cast<size_t>(p);
}

Inkling2Engine::Work Inkling2Engine::carve_work(uint8_t*& p, int cap, bool decode) {
    const size_t T = static_cast<size_t>(cap), splits = decode ? kMaxSplit : 1;
    Work w;
    w.cap = cap;
    w.mix    = carve<float>(p, 3 * T * N);
    w.msgs   = carve<float>(p, 4 * T * N);
    w.both   = carve<float>(p, 3 * T * 2 * N);
    w.g      = carve<float>(p, 3 * T * RANK);
    w.in     = carve<float>(p, 3 * T * N);
    w.proj   = carve<float>(p, T * kProj);
    w.sink   = carve<float>(p, T * H);
    w.dyn    = carve<float>(p, 2 * T * HK * CK);
    w.o      = carve<float>(p, T * QN);
    w.part_o = carve<float>(p, T * H * splits * D);
    w.part_m = carve<float>(p, T * H * splits);
    w.part_l = carve<float>(p, T * H * splits);
    if (!decode) {
        w.k_tmp = carve<uint16_t>(p, (kSwa + T) * KV);
        w.v_tmp = carve<uint16_t>(p, (kSwa + T) * KV);
    }
    return w;
}

// Graphics memory in use as nvidia-smi shows it. CUDA's own count adds what Windows holds back, about 0.5 GB.
static size_t card_memory_used(size_t fallback) {
    const HMODULE lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return fallback;
    const auto start = reinterpret_cast<decltype(&nvmlInit_v2)>(GetProcAddress(lib, "nvmlInit_v2"));
    const auto by_bus = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    const auto info = reinterpret_cast<decltype(&nvmlDeviceGetMemoryInfo_v2)>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo_v2"));
    const auto stop = reinterpret_cast<decltype(&nvmlShutdown)>(GetProcAddress(lib, "nvmlShutdown"));
    size_t used = fallback;
    if (start && by_bus && info && stop && start() == NVML_SUCCESS) {
        int cuda_dev = 0;
        char bus[32] = {};
        nvmlDevice_t dev{};
        nvmlMemory_v2_t m{};
        m.version = nvmlMemory_v2;
        cudaGetDevice(&cuda_dev);
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), cuda_dev) == cudaSuccess && by_bus(bus, &dev) == NVML_SUCCESS && info(dev, &m) == NVML_SUCCESS) used = m.used;
        stop();
    }
    FreeLibrary(lib);
    return used;
}

bool Inkling2Engine::init(const std::string& path, int max_ctx, int vram_limit_mib) {
    if (!gguf_.open(path) || !load_inkling2_config(gguf_, cfg_)) return false;
    const auto& c = cfg_;
    if (c.n_embd != N || c.n_head != H || c.n_head_kv != HK || c.head_dim != D || c.n_rel != R || c.n_expert != E || c.n_expert_used != TOPK || c.n_ff != F ||
        c.conv_k != CK || c.n_swa != kSwa || c.rel_extent != kRel || c.block_size != 6 || c.loop_start != 6 || c.loop_end != 18 || c.n_layer != 24 || c.loop_count != 3) {
        std::cerr << "[inkling2] This engine only runs Inkling 2 Mini\n";
        return false;
    }
    shape_ = {N, F, c.situ_beta, c.situ_linear_beta};
    max_ctx_ = max_ctx;

    cudaStream_t s1, s2;
    if (cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) != cudaSuccess) {
        std::cerr << "[inkling2] No usable CUDA device\n";
        return false;
    }
    stream_ = s1;
    copy_stream_ = s2;
    const auto event = [] { cudaEvent_t e; cudaEventCreateWithFlags(&e, cudaEventDisableTiming); return static_cast<void*>(e); };
    ev_flush_ = event(); ev_route_ = event(); ev_swap_ = event();
    for (int i = 0; i < kPinGroups; ++i) ev_pin_.push_back(event());
    for (int i = 0; i < kLoadSlots; ++i) { ev_loaded_.push_back(event()); ev_free_.push_back(event()); }
    pin_used_.assign(kPinGroups, 0);
    slot_used_.assign(kLoadSlots, 0);

    if (!upload(static_cast<uint64_t>(vram_limit_mib) << 20)) {
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) std::cerr << "[inkling2] CUDA: " << cudaGetErrorString(e) << "\n";
        return false;
    }
    return true;
}

bool Inkling2Engine::upload(uint64_t vram_limit) {
    bool ok = true;
    const auto find = [&](const std::string& name) {
        const GgufTensorInfo* t = gguf_.find_tensor(name);
        if (!t) { std::cerr << "[inkling2] Missing tensor: " << name << "\n"; ok = false; }
        return t;
    };

    // The dense weights share one allocation. Matrices are packed without gaps so that neighbours can be multiplied together.
    size_t total = 0;
    for (const auto& t : gguf_.tensors()) if (t.name.find("_exps.") == std::string::npos && t.name != "token_embd.weight") total += t.n_bytes + 256;
    if (cudaMalloc(&d_dense_, total) != cudaSuccess) return false;
    uint8_t* p = d_dense_;
    const auto align = [&](size_t a) { p = d_dense_ + ((static_cast<size_t>(p - d_dense_) + a - 1) & ~(a - 1)); };
    const auto put = [&](const void* src, size_t bytes) {
        align(16);
        cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
        uint8_t* at = p;
        p += bytes;
        return at;
    };
    const auto mat = [&](const std::string& name) -> Mat {
        const GgufTensorInfo* t = find(name);
        if (!t) return {};
        return {put(gguf_.tensor_data(*t), t->n_bytes), t->type, static_cast<int>(t->dims[1]), static_cast<int>(t->dims[0]), static_cast<size_t>(t->n_bytes)};
    };
    const auto vec = [&](const std::string& name) { return static_cast<const float*>(mat(name).ptr); };
    const auto host = [&](const std::string& name, bool required = true) -> const float* {
        const GgufTensorInfo* t = required ? find(name) : gguf_.find_tensor(name);
        return t ? reinterpret_cast<const float*>(gguf_.tensor_data(*t)) : nullptr;
    };
    // Several fp32 matrices as one fp16 block
    const auto halves = [&](const std::vector<std::string>& names) {
        std::vector<uint16_t> buf;
        for (const auto& n : names) {
            const GgufTensorInfo* t = find(n);
            if (!t) return static_cast<const uint16_t*>(nullptr);
            const auto* s = reinterpret_cast<const float*>(gguf_.tensor_data(*t));
            const size_t cnt = t->n_bytes / 4, at = buf.size();
            buf.resize(at + cnt);
            for (size_t i = 0; i + 16 <= cnt; i += 16)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf.data() + at + i), _mm512_cvtps_ph(_mm512_loadu_ps(s + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        return reinterpret_cast<const uint16_t*>(put(buf.data(), buf.size() * kHalf));
    };

    const GgufTensorInfo* emb = find("token_embd.weight");
    if (!emb) return false;
    h_embd_ = {gguf_.tensor_data(*emb), emb->type, static_cast<int>(emb->dims[1]), N, static_cast<size_t>(emb->n_bytes)};
    h_embd_norm_ = host("token_embd_norm.weight");
    out_ = mat("output.weight");
    out_norm_ = vec("output_norm.weight");
    out_query_ = vec("output_res_query.weight");

    layers_.resize(24);
    for (int i = 0; i < 24; ++i) {
        Layer& l = layers_[static_cast<size_t>(i)];
        const std::string b = "blk." + std::to_string(i) + ".";
        const auto W = [&](const char* n) { return b + n + ".weight"; };
        l.is_swa = gguf_.find_tensor(W("attn_norm")) != nullptr;
        l.q = mat(W("attn_q")); l.gate = mat(W("attn_gate")); l.rel = mat(W("attn_rel")); l.k = mat(W("attn_k")); l.v = mat(W("attn_v"));
        l.o = mat(W("attn_output"));
        l.sink = static_cast<const uint16_t*>(mat(W("attn_sink_proj")).ptr);
        l.q_clip = vec(W("attn_q_clip")); l.rel_clip = vec(W("attn_rel_clip")); l.rel_bias = vec(W("attn_rel_bias"));
        l.k_conv = vec(W("attn_k_conv")); l.v_conv = vec(W("attn_v_conv"));
        l.attn_conv = vec(W("attn_post_conv")); l.ffn_conv = vec(W("ffn_post_conv"));
        if (l.is_swa) {
            l.norm = vec(W("attn_norm"));
        } else {
            std::vector<float> n3;
            for (const char* n : {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"}) if (const float* h = host(W(n))) n3.insert(n3.end(), h, h + N);
            l.norm = reinterpret_cast<const float*>(put(n3.data(), n3.size() * kFloat));
            l.k_dyn = mat(W("attn_k_conv_proj")); l.v_dyn = mat(W("attn_v_conv_proj"));
        }
        if (i > 0) l.attn_query = vec(W("attn_res_query"));
        l.ffn_query = vec(W("ffn_res_query"));
        l.ffn_norm = vec(W("ffn_norm"));
        l.router = mat(W("ffn_gate_inp"));
        l.router_bias = host(b + "exp_probs_b.bias");
        if (i >= 6 && i < 18) {
            l.msg_query = vec(W("loop_msg_query"));
            const auto all = [&](const char* what) {
                std::vector<std::string> n;
                for (const char* s : {"q", "k", "v", "ffn"}) n.push_back(b + "loop_" + s + "_ctrl_" + what + ".weight");
                return halves(n);
            };
            l.ctrl_down = all("down"); l.ctrl_gain = all("gain"); l.ctrl_forget = all("forget");
        }
        const GgufTensorInfo *gu = find(W("ffn_gate_up_exps")), *dn = find(W("ffn_down_exps"));
        if (!gu || !dn) return false;
        l.h_gate_up = gguf_.tensor_data(*gu); l.h_down = gguf_.tensor_data(*dn);
        l.gate_up_bytes = gu->n_bytes / E; l.down_bytes = dn->n_bytes / E;
        l.t_gate_up = gu->type; l.t_down = dn->type;
        l.gate_up_scale = host(b + "ffn_gate_up_exps.scale", false); l.down_scale = host(b + "ffn_down_exps.scale", false);
        l.gpu_experts = l.t_gate_up == GgmlType::NVFP4 && l.t_down == GgmlType::NVFP4;
        if (l.gpu_experts) expert_bytes_ = l.gate_up_bytes + l.down_bytes;
        if (l.gate_up_bytes + l.down_bytes > kPinSlot || !ink_cpu_supports(l.t_gate_up) || !ink_cpu_supports(l.t_down)) { std::cerr << "[inkling2] Unsupported expert format in layer " << i << "\n"; return false; }
    }
    if (!ok) return false;
    dense_bytes_ = total;

    // Per-slot state
    const auto layer_of = [](int slot) { return slot < 24 ? slot : 6 + (slot - 24) % 12; };
    const int n = cfg_.n_slots();
    const auto rows = [&](int slot) { return static_cast<size_t>(layers_[static_cast<size_t>(layer_of(slot))].is_swa ? kRing : max_ctx_); };
    state_bytes_ = 0;
    for (int s = 0; s < n; ++s) state_bytes_ += 2 * pad(rows(s) * KV * kHalf) + pad(static_cast<size_t>(kRaw) * kRawRow * kFloat);
    if (cudaMalloc(&d_state_, state_bytes_) != cudaSuccess) return false;
    uint8_t* q = d_state_;
    slots_.resize(static_cast<size_t>(n));
    for (int s = 0; s < n; ++s) {
        slots_[static_cast<size_t>(s)].k = carve<uint16_t>(q, rows(s) * KV);
        slots_[static_cast<size_t>(s)].v = carve<uint16_t>(q, rows(s) * KV);
        slots_[static_cast<size_t>(s)].raw = carve<float>(q, static_cast<size_t>(kRaw) * kRawRow);
    }

    // Decode work space
    const size_t stream_bytes = pad(static_cast<size_t>(kMaxStep) * N * kFloat);
    if (cudaMalloc(&d_step_, 10 * stream_bytes + work_bytes(kMaxStep, true)) != cudaSuccess) return false;
    q = d_step_;
    for (float** f : {&step_streams_.cur, &step_streams_.prelude, &step_streams_.emb, &step_streams_.pre, &step_streams_.mid[0], &step_streams_.mid[1],
                      &step_streams_.lout, &step_streams_.bank, &step_streams_.x, &step_streams_.y}) *f = carve<float>(q, static_cast<size_t>(kMaxStep) * N);
    step_work_ = carve_work(q, kMaxStep, true);
    if (cudaMalloc(&d_moe_scratch_, ink_gpu_scratch_bytes(shape_)) != cudaSuccess || cudaMalloc(&d_logits_, static_cast<size_t>(kMaxStep) * cfg_.vocab * kFloat) != cudaSuccess ||
        cudaMalloc(&d_argmax_, kMaxStep * sizeof(uint32_t)) != cudaSuccess) return false;
    if (!gemm_.init(static_cast<size_t>(QN) * N, static_cast<size_t>(kSub) * 2 * N)) return false;
    cuda_q8_1_buffer();

    const auto pinned = [&](auto** ptr, size_t bytes, unsigned flags = cudaHostAllocDefault) { return cudaHostAlloc(reinterpret_cast<void**>(ptr), bytes, flags) == cudaSuccess; };
    h_probs_cap_ = kMaxStep;
    h_emb_cap_ = kMaxStep;
    if (!pinned(&h_x_, static_cast<size_t>(kMaxStep) * N * kFloat) || !pinned(&h_y_, static_cast<size_t>(kMaxStep) * N * kFloat, cudaHostAllocMapped) ||
        !pinned(&h_probs_, h_probs_cap_ * E * kFloat) || !pinned(&h_emb_, h_emb_cap_ * N * kFloat) || !pinned(&h_argmax_, kMaxStep * sizeof(uint32_t)) ||
        !pinned(&h_pin_, static_cast<size_t>(kPinGroups) * kPinGroup * kPinSlot)) return false;
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_h_y_), h_y_, 0);
    cudaDeviceSynchronize();

    // The rest of the allowance goes to experts. Whatever the card already holds counts, other programs included.
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const size_t used = card_memory_used(total_b - free_b), reserve = 60ull << 20; // cuBLAS and kernel code are loaded later
    const size_t room = std::min<size_t>(vram_limit > used + reserve ? vram_limit - used - reserve : 0, free_b > (300ull << 20) ? free_b - (300ull << 20) : 0);
    n_slots_ = static_cast<int>(room / expert_bytes_);
    if (n_slots_ < 200) { std::cerr << "[inkling2] Not enough free graphics memory: room for only " << n_slots_ << " experts\n"; return false; }
    if (cudaMalloc(&d_arena_, static_cast<size_t>(n_slots_) * expert_bytes_) != cudaSuccess) return false;

    stats_.dense_mib = static_cast<double>(dense_bytes_) / 1048576.0;
    stats_.state_mib = static_cast<double>(state_bytes_) / 1048576.0;
    stats_.experts_mib = static_cast<double>(n_slots_) * expert_bytes_ / 1048576.0;
    stats_.expert_slots = n_slots_;
    seed_experts();

    // Map every expert that runs on the CPU now. Otherwise each page costs a fault on first use, in the middle of an answer.
    std::atomic<int> next{0};
    cpu_parallel_items(8, [&](int, int) {
        for (int k = next++; k < 24 * E; k = next++) {
            if (slot_of_[static_cast<size_t>(k)] >= 0) continue;
            const Layer& l = layers_[static_cast<size_t>(k / E)];
            const auto touch = [](const uint8_t* b, size_t n) { for (size_t i = 0; i < n; i += 4096) (void)*static_cast<const volatile uint8_t*>(b + i); };
            touch(l.h_gate_up + static_cast<size_t>(k % E) * l.gate_up_bytes, l.gate_up_bytes);
            touch(l.h_down + static_cast<size_t>(k % E) * l.down_bytes, l.down_bytes);
        }
    });
    return cudaGetLastError() == cudaSuccess;
}

// ---------------------------------------------------------------------------
// Expert cache
// ---------------------------------------------------------------------------

void Inkling2Engine::copy_expert(int layer, int e, uint8_t* dst) const {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    std::memcpy(dst, l.h_gate_up + static_cast<size_t>(e) * l.gate_up_bytes, l.gate_up_bytes);
    std::memcpy(dst + l.gate_up_bytes, l.h_down + static_cast<size_t>(e) * l.down_bytes, l.down_bytes);
}

void Inkling2Engine::seed_experts() {
    heat_.assign(24 * E, 0.0f);
    std::ifstream f(kProfile, std::ios::binary);
    if (!f || !f.read(reinterpret_cast<char*>(heat_.data()), static_cast<std::streamsize>(heat_.size() * kFloat))) {
        for (int l = 0; l < 24; ++l) for (int e = 0; e < E; ++e) heat_[static_cast<size_t>(l) * E + e] = (l >= 6 && l < 18 ? 3.0f : 1.0f) * TOPK / E;
    }
    slot_of_.assign(heat_.size(), -1);
    owner_.assign(static_cast<size_t>(n_slots_), -1);
    refill_slots(0);
}

void Inkling2Engine::save_profile() const {
    std::ofstream f(kProfile, std::ios::binary);
    f.write(reinterpret_cast<const char*>(heat_.data()), static_cast<std::streamsize>(heat_.size() * kFloat));
}

// Loads the hottest experts that are not on the GPU into the slots from first_slot on
void Inkling2Engine::refill_slots(int first_slot) {
    std::vector<int> want;
    for (int k = 0; k < 24 * E; ++k) if (slot_of_[static_cast<size_t>(k)] < 0 && layers_[static_cast<size_t>(k / E)].gpu_experts) want.push_back(k);
    const size_t n = std::min(want.size(), static_cast<size_t>(n_slots_ - first_slot));
    std::partial_sort(want.begin(), want.begin() + static_cast<std::ptrdiff_t>(n), want.end(), [&](int a, int b) { return heat_[static_cast<size_t>(a)] > heat_[static_cast<size_t>(b)]; });
    for (size_t i = 0; i < n; i += kPinGroup) {
        const size_t g = i / kPinGroup % kPinGroups, cnt = std::min<size_t>(kPinGroup, n - i);
        if (pin_used_[g]) cudaEventSynchronize(EV(ev_pin_[g]));
        uint8_t* h = h_pin_ + g * kPinGroup * kPinSlot;
        cpu_parallel_items(static_cast<int>(cnt), [&](int a, int b) { for (int j = a; j < b; ++j) copy_expert(want[i + j] / E, want[i + j] % E, h + j * kPinSlot); });
        for (size_t j = 0; j < cnt; ++j) {
            const int slot = first_slot + static_cast<int>(i + j);
            cudaMemcpyAsync(d_arena_ + static_cast<size_t>(slot) * expert_bytes_, h + j * kPinSlot, expert_bytes_, cudaMemcpyHostToDevice, S(copy_stream_));
            slot_of_[static_cast<size_t>(want[i + j])] = slot;
            owner_[static_cast<size_t>(slot)] = want[i + j];
        }
        cudaEventRecord(EV(ev_pin_[g]), S(copy_stream_));
        cudaEventQuery(EV(ev_pin_[g]));
        pin_used_[g] = 1;
    }
    cudaStreamSynchronize(S(copy_stream_));
}

void Inkling2Engine::poll_swaps(bool wait) {
    if (pending_.empty()) return;
    if (wait) cudaEventSynchronize(EV(ev_swap_));
    else if (cudaEventQuery(EV(ev_swap_)) != cudaSuccess) return;
    for (const Swap& s : pending_) { slot_of_[static_cast<size_t>(s.key)] = s.slot; owner_[static_cast<size_t>(s.slot)] = s.key; }
    pending_.clear();
}

// Replaces the coldest experts on the GPU by hotter ones. The GPU must be idle, because the evicted slots are overwritten at once.
// Until the copy is confirmed, both the old and the new expert run on the CPU.
void Inkling2Engine::schedule_swaps(int max_swaps) {
    if (!pending_.empty()) return;
    std::vector<int> in, out;
    for (int k = 0; k < 24 * E; ++k) {
        if (!layers_[static_cast<size_t>(k / E)].gpu_experts) continue;
        (slot_of_[static_cast<size_t>(k)] >= 0 ? out : in).push_back(k);
    }
    const size_t n = std::min({static_cast<size_t>(std::min(max_swaps, kPinGroup)), in.size(), out.size()});
    const auto heat = [&](int k) { return heat_[static_cast<size_t>(k)]; };
    std::partial_sort(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(n), in.end(), [&](int a, int b) { return heat(a) > heat(b); });
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n), out.end(), [&](int a, int b) { return heat(a) < heat(b); });
    size_t cnt = 0;
    while (cnt < n && heat(in[cnt]) > heat(out[cnt]) + 0.1f) ++cnt;
    if (cnt == 0) return;
    if (pin_used_[0]) cudaEventSynchronize(EV(ev_pin_[0]));
    pin_used_[0] = 0;
    cpu_parallel_items(static_cast<int>(cnt), [&](int a, int b) { for (int j = a; j < b; ++j) copy_expert(in[j] / E, in[j] % E, h_pin_ + j * kPinSlot); });
    for (size_t j = 0; j < cnt; ++j) {
        const int slot = slot_of_[static_cast<size_t>(out[j])];
        slot_of_[static_cast<size_t>(out[j])] = -1;
        owner_[static_cast<size_t>(slot)] = -1;
        cudaMemcpyAsync(d_arena_ + static_cast<size_t>(slot) * expert_bytes_, h_pin_ + j * kPinSlot, expert_bytes_, cudaMemcpyHostToDevice, S(copy_stream_));
        pending_.push_back({in[j], slot});
    }
    cudaEventRecord(EV(ev_swap_), S(copy_stream_));
    cudaEventQuery(EV(ev_swap_)); // submits the copies now
    stats_.swaps += cnt;
}

// ---------------------------------------------------------------------------
// Dense part of a layer
// ---------------------------------------------------------------------------

void Inkling2Engine::matmul(const Mat& m, const float* x, float* y, int T, bool same_x) {
    if (T <= kMaxStep) cuda_gemv_any_t(m.type, m.ptr, 0, m.rows, m.cols, x, y, T, stream_, same_x);
    else gemm_.gemm_any(m.type, m.ptr, 0, m.rows, m.cols, x, y, T, stream_, same_x);
}

// out[j] = norm(controlled w.mix[j]) for n inputs; without messages just the norm
void Inkling2Engine::inputs(const Layer& l, const Work& w, const float* msgs, int first, int n, const float* norm, float* out, int T) {
    const auto st = S(stream_);
    if (!msgs) {
        for (int j = 0; j < n; ++j) norm_kernel<<<T, 256, 0, st>>>(w.mix + static_cast<size_t>(j) * w.cap * N, norm + (l.is_swa || first ? 0 : j * N), out + static_cast<size_t>(j) * w.cap * N, cfg_.rms_eps);
        return;
    }
    const float* msg = msgs + static_cast<size_t>(first) * w.cap * N;
    const uint16_t* down = l.ctrl_down + static_cast<size_t>(first) * RANK * 2 * N;
    ctrl_norm_kernel<<<dim3(T, n), 256, 0, st>>>(w.mix, msg, w.both, w.cap);
    if (T <= kMaxStep) {
        ctrl_down_kernel<<<dim3(RANK / 8, T, n), 256, 0, st>>>(down, w.both, w.g, w.cap);
    } else {
        for (int j = 0; j < n; ++j)
            gemm_.gemm_fp16_w(down + static_cast<size_t>(j) * RANK * 2 * N, RANK, 2 * N, w.both + static_cast<size_t>(j) * w.cap * 2 * N, w.g + static_cast<size_t>(j) * w.cap * RANK, T, stream_);
    }
    const size_t at = static_cast<size_t>(first) * N * RANK;
    ctrl_apply_kernel<<<dim3(T, n), 256, 0, st>>>(l.ctrl_gain + at, l.ctrl_forget + at, w.mix, msg, w.g, norm, l.is_swa || first ? 0 : N, out, w.cap, cfg_.rms_eps);
}

// Attention, then the FFN input s.x and the router logits, for tokens [off, off + T) of the batch
void Inkling2Engine::dense_half(int layer, int slot, int pass, const Streams& s, const Work& w, int off, int T) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    const Slot& sl = slots_[static_cast<size_t>(slot)];
    const auto st = S(stream_);
    const int pos = pos_ + off, block = layer / 6;
    const size_t o = static_cast<size_t>(off) * N;
    const bool small = T <= kMaxStep, first = layer % 6 == 0;
    float* cur = s.cur + o;

    const float* blocks[4] = {s.emb + o, s.pre + o, s.mid[pass & 1] + o, s.lout + o};
    const auto mix = [&](int n_blocks, const float* query, int nq) {
        MixArgs a;
        for (int i = 0; i < n_blocks; ++i) a.st[i] = blocks[i];
        a.st[n_blocks] = cur;
        a.n = n_blocks + 1;
        a.last_raw = true;
        mix_kernel<<<T, 256, 0, st>>>(a, query, nq, w.mix, w.cap);
    };

    const float* msgs = nullptr;
    if (pass > 0) {
        MixArgs a;
        a.st[0] = s.mid[(pass - 1) & 1] + o;
        a.st[1] = s.bank + o;
        a.n = 2;
        mix_kernel<<<T, 256, 0, st>>>(a, l.msg_query, 4, w.msgs, w.cap);
        msgs = w.msgs;
    }

    // Attention inputs: one for all of Q, K and V, or one each
    const int n_mix = l.is_swa ? 1 : 3, n_in = msgs ? 3 : n_mix;
    if (l.attn_query) {
        mix(first ? block : block + 1, l.attn_query, n_mix);
        if (n_mix < n_in) for (int j = 1; j < 3; ++j) cudaMemcpyAsync(w.mix + static_cast<size_t>(j) * w.cap * N, w.mix, static_cast<size_t>(T) * N * kFloat, cudaMemcpyDeviceToDevice, st);
    } else {
        cudaMemcpyAsync(w.mix, cur, static_cast<size_t>(T) * N * kFloat, cudaMemcpyDeviceToDevice, st);
    }
    inputs(l, w, msgs, 0, n_in, l.norm, w.in, T);

    // Projections. Matrices that share the input, the format and adjacent memory run as one.
    struct { const Mat* m; int in; float* y; int stride; } pr[5] = {{&l.q, 0}, {&l.gate, 0}, {&l.rel, 0}, {&l.k, n_in == 3 ? 1 : 0}, {&l.v, n_in == 3 ? 2 : 0}};
    float* y = w.proj;
    for (int i = 0; i < 5;) {
        Mat m = *pr[i].m;
        int j = i + 1;
        while (small && j < 5 && pr[j].in == pr[i].in && pr[j].m->type == m.type && pr[j].m->ptr == static_cast<const uint8_t*>(m.ptr) + m.bytes) {
            m.rows += pr[j].m->rows;
            m.bytes += pr[j].m->bytes;
            ++j;
        }
        matmul(m, w.in + static_cast<size_t>(pr[i].in) * w.cap * N, y, T, i > 0 && pr[i - 1].in == pr[i].in);
        float* at = y;
        for (int k = i; k < j; ++k) { pr[k].y = at; pr[k].stride = m.rows; at += pr[k].m->rows; }
        y += static_cast<size_t>(w.cap) * m.rows;
        i = j;
    }
    if (!l.is_swa) {
        matmul(l.k_dyn, w.in + static_cast<size_t>(w.cap) * N, w.dyn, T, false);
        matmul(l.v_dyn, w.in + static_cast<size_t>(2) * w.cap * N, w.dyn + static_cast<size_t>(w.cap) * HK * CK, T, false);
    }

    const QArgs qa{pr[0].y, pr[2].y, pr[0].stride, pr[2].stride, w.in, l.sink, l.q_clip, l.rel_clip, w.sink, cfg_.qk_clip, cfg_.rel_clip, cfg_.log_floor, cfg_.log_alpha, pos, l.is_swa};
    prep_q_kernel<<<dim3(H, T), D, 0, st>>>(qa);

    // A batch longer than the ring's spare room works on a linear copy of the window
    const bool linear = l.is_swa && !small;
    uint16_t *kc = linear ? w.k_tmp : sl.k, *vc = linear ? w.v_tmp : sl.v;
    const int base = linear ? pos - kSwa : 0, wrap = linear ? kSwa + w.cap : l.is_swa ? kRing : max_ctx_;
    const int have = std::min(pos, kSwa);
    if (linear && have > 0) {
        kv_copy_kernel<<<have, 256, 0, st>>>(sl.k, 0, kRing, kc, base, wrap, pos - have);
        kv_copy_kernel<<<have, 256, 0, st>>>(sl.v, 0, kRing, vc, base, wrap, pos - have);
    }
    const KvArgs ka{pr[3].y, pr[4].y, pr[3].stride, pr[4].stride, l.k_conv, l.v_conv, l.is_swa ? nullptr : w.dyn, w.cap, sl.raw, kc, vc, pos, base, wrap, cfg_.qk_clip, cfg_.rms_eps, small};
    prep_kv_kernel<<<dim3(HK, T), D, 0, st>>>(ka);
    const int keep = std::min(T, kRaw);
    if (!small) {
        store_raw_kernel<<<dim3(KV / 256, keep), 256, 0, st>>>(pr[3].y, pr[3].stride, KV, sl.raw, 0, pos, T);
        store_raw_kernel<<<dim3(KV / 256, keep), 256, 0, st>>>(pr[4].y, pr[4].stride, KV, sl.raw, KV, pos, T);
    }

    AttnArgs aa{pr[0].y, pr[2].y, pr[0].stride, pr[2].stride, kc, vc, l.rel_bias, pos, base, wrap, l.is_swa, 1, w.part_o, w.part_m, w.part_l, w.sink, pr[1].y, pr[1].stride, w.o};
    if (small) aa.splits = std::clamp((l.is_swa ? std::min(pos + T, kSwa) : pos + T) / 128, 1, kMaxSplit);
    attn_kernel<<<dim3(HK * aa.splits, T), 256, 0, st>>>(aa);
    attn_out_kernel<<<dim3(H, T), D, 0, st>>>(aa);
    if (linear) {
        const int back = std::min(T, kRing);
        kv_copy_kernel<<<back, 256, 0, st>>>(kc, base, wrap, sl.k, 0, kRing, pos + T - back);
        kv_copy_kernel<<<back, 256, 0, st>>>(vc, base, wrap, sl.v, 0, kRing, pos + T - back);
    }

    // The first layer of a block starts a new stream; the old one joins the blocks that later layers mix
    float* out = w.mix;
    matmul(l.o, w.o, out, T, false);
    if (first) {
        float* dst = const_cast<float*>(blocks[block]);
        if (layer != 6 || pass == 0) norm_kernel<<<T, 256, 0, st>>>(cur, nullptr, dst, kMixEps); // the loop always starts from the same prelude
    }
    conv_add_kernel<<<dim3(N / 256, T), 256, 0, st>>>(out, nullptr, l.attn_conv, sl.raw, 2 * KV, first ? nullptr : cur, cur, pos, small);
    if (!small) store_raw_kernel<<<dim3(N / 256, keep), 256, 0, st>>>(out, N, N, sl.raw, 2 * KV, pos, T);

    mix(block + 1, l.ffn_query, 1);
    inputs(l, w, msgs, 3, 1, l.ffn_norm, w.in, T);
    cudaMemcpyAsync(s.x + o, w.in, static_cast<size_t>(T) * N * kFloat, cudaMemcpyDeviceToDevice, st);
    router_kernel<<<dim3(E / 8, T), 256, 0, st>>>(static_cast<const float*>(l.router.ptr), s.x + o, w.g);
    cudaMemcpyAsync(h_probs_ + static_cast<size_t>(off) * E, w.g, static_cast<size_t>(T) * E * kFloat, cudaMemcpyDeviceToHost, st);
}

// ---------------------------------------------------------------------------
// Experts
// ---------------------------------------------------------------------------

void Inkling2Engine::wait_event(void* ev) const {
    while (cudaEventQuery(EV(ev)) == cudaErrorNotReady) _mm_pause();
}

// Fills r_id_ and r_w_ from the router logits
void Inkling2Engine::route(int layer, const float* logits, int T) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    r_id_.resize(static_cast<size_t>(T) * TOPK);
    r_w_.resize(r_id_.size());
    const auto run = [&](int a, int b) {
        for (int t = a; t < b; ++t) {
            float p[E], rank[E];
            int id[E];
            for (int e = 0; e < E; ++e) {
                p[e] = sigmoid(logits[static_cast<size_t>(t) * E + e]);
                rank[e] = p[e] + l.router_bias[e]; // the bias affects the choice only
                id[e] = e;
            }
            std::partial_sort(id, id + TOPK, id + E, [&](int x, int y) { return rank[x] > rank[y]; });
            float sum = 1e-20f;
            for (int k = 0; k < TOPK; ++k) sum += p[id[k]];
            for (int k = 0; k < TOPK; ++k) {
                r_id_[static_cast<size_t>(t) * TOPK + k] = id[k];
                r_w_[static_cast<size_t>(t) * TOPK + k] = p[id[k]] / sum * cfg_.expert_scale * (l.down_scale ? l.down_scale[id[k]] : 1.0f);
            }
        }
    };
    if (T < 64) run(0, T);
    else cpu_parallel_items(T, run);
}

void Inkling2Engine::step_experts(int layer, const Streams& s, int T) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    const auto st = S(stream_);
    const auto t0 = clock_t_::now();
    wait_event(ev_route_);
    stats_.ms_wait += ms_since(t0);
    route(layer, h_probs_, T);

    int tok[kMaxStep * TOPK];
    float wts[kMaxStep * TOPK];
    InkCpuJob cold[kMaxStep * TOPK];
    InkGpuBatch hot;
    hot.T = T;
    int n_cold = 0, used = 0;
    bool seen[E] = {};
    for (int i = 0; i < T * TOPK; ++i) {
        const int e = r_id_[static_cast<size_t>(i)];
        if (seen[e]) continue;
        seen[e] = true;
        const int from = used;
        for (int j = i; j < T * TOPK; ++j) if (r_id_[static_cast<size_t>(j)] == e) { tok[used] = j / TOPK; wts[used++] = r_w_[static_cast<size_t>(j)]; }
        const int cnt = used - from, key = layer * E + e, slot = slot_of_[static_cast<size_t>(key)];
        heat_[static_cast<size_t>(key)] += 0.02f * static_cast<float>(cnt);
        const float gs = l.gate_up_scale ? l.gate_up_scale[e] : 1.0f;
        if (slot >= 0) {
            InkGpuJob& j = hot.jobs[hot.n++];
            j.gate_up = d_arena_ + static_cast<size_t>(slot) * expert_bytes_;
            j.down = static_cast<const uint8_t*>(j.gate_up) + l.gate_up_bytes;
            j.gate_up_scale = gs;
            j.h_off = hot.n_pairs;
            j.cnt = cnt;
            std::copy(tok + from, tok + used, j.tok);
            std::copy(wts + from, wts + used, j.w);
            hot.n_pairs += cnt;
            stats_.expert_gpu += static_cast<uint64_t>(cnt);
        } else {
            cold[n_cold++] = {{l.h_gate_up + static_cast<size_t>(e) * l.gate_up_bytes, l.h_down + static_cast<size_t>(e) * l.down_bytes, l.t_gate_up, l.t_down, gs}, cnt, tok + from, wts + from};
            stats_.expert_cpu += static_cast<uint64_t>(cnt);
        }
    }
    if (hot.n) ink_gpu_experts(shape_, hot, s.x, s.y, d_moe_scratch_, stream_);
    else cudaMemsetAsync(s.y, 0, static_cast<size_t>(T) * N * kFloat, st);
    if (n_cold) {
        cudaEventRecord(EV(ev_flush_), st);
        cudaEventQuery(EV(ev_flush_)); // submits the GPU's share before the CPU starts on its own
        const auto t1 = clock_t_::now();
        ink_cpu_experts(shape_, cold, n_cold, h_x_, h_y_, T);
        stats_.ms_cold += ms_since(t1);
    }
    const Slot& sl = slots_[static_cast<size_t>(cur_slot_)];
    conv_add_kernel<<<dim3(N / 256, T), 256, 0, st>>>(s.y, n_cold ? d_h_y_ : nullptr, l.ffn_conv, sl.raw, 2 * KV + N, s.cur, s.cur, pos_, true);
}

void Inkling2Engine::prompt_experts(int layer, const Streams& s, int T) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    const auto st = S(stream_), cst = S(copy_stream_);

    // Stage experts that are not on the GPU while it is busy with the attention. A long prompt uses nearly all of them.
    std::vector<int> away;
    for (int e = 0; e < E; ++e) if (slot_of_[static_cast<size_t>(layer) * E + e] < 0) away.push_back(e);
    const auto stage = [&](size_t g) {
        const size_t i = g * kPinGroup, cnt = std::min<size_t>(kPinGroup, away.size() - i), pg = pin_cursor_++ % kPinGroups;
        if (pin_used_[pg]) cudaEventSynchronize(EV(ev_pin_[pg]));
        cpu_parallel_items(static_cast<int>(cnt), [&](int a, int b) { for (int j = a; j < b; ++j) copy_expert(layer, away[i + j], h_pin_ + (pg * kPinGroup + j) * kPinSlot); });
        return pg;
    };
    const size_t groups = (away.size() + kPinGroup - 1) / kPinGroup;
    std::vector<size_t> staged;
    cudaEventRecord(EV(ev_route_), st);
    cudaEventQuery(EV(ev_route_));
    while (staged.size() < std::min<size_t>(groups, kPinGroups)) staged.push_back(stage(staged.size()));
    wait_event(ev_route_);
    route(layer, h_probs_, T);

    std::vector<int> count(E + 1, 0), idx(static_cast<size_t>(T) * TOPK);
    std::vector<float> wts(idx.size());
    for (const int e : r_id_) ++count[static_cast<size_t>(e) + 1];
    for (int e = 0; e < E; ++e) count[static_cast<size_t>(e) + 1] += count[static_cast<size_t>(e)];
    std::vector<int> at(count.begin(), count.end() - 1);
    for (size_t i = 0; i < r_id_.size(); ++i) {
        const int k = at[static_cast<size_t>(r_id_[i])]++;
        idx[static_cast<size_t>(k)] = static_cast<int>(i / TOPK);
        wts[static_cast<size_t>(k)] = r_w_[i] / (l.down_scale ? l.down_scale[r_id_[i]] : 1.0f); // applied to the matrix instead
    }
    cudaMemcpyAsync(pb_.idx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(pb_.wts, wts.data(), wts.size() * kFloat, cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(s.y, 0, static_cast<size_t>(T) * N * kFloat, st);

    const auto h = static_cast<cublasHandle_t>(gemm_.cublas_handle());
    cublasSetStream(h, st);
    const auto run = [&](int e, const uint8_t* d) {
        const int from = count[static_cast<size_t>(e)], cnt = count[static_cast<size_t>(e) + 1] - from;
        const float gs = l.gate_up_scale ? l.gate_up_scale[e] : 1.0f;
        const size_t gw = static_cast<size_t>(2) * F * N, dw = static_cast<size_t>(N) * F;
        const auto unpack = [&](GgmlType t, const uint8_t* src, uint16_t* dst, size_t w, float scale) {
            const auto blocks = [&](size_t per) { return static_cast<int>((w / per + 7) / 8); };
            if (t == GgmlType::NVFP4)       unpack_nvfp4_kernel<<<blocks(64), 256, 0, st>>>(reinterpret_cast<const BlockNvfp4*>(src), dst, w / 64, scale);
            else if (t == GgmlType::Q5_0)   unpack_32_kernel<<<blocks(32), 256, 0, st>>>(reinterpret_cast<const BlockQ5_0*>(src), dst, w / 32);
            else if (t == GgmlType::IQ4_NL) unpack_32_kernel<<<blocks(32), 256, 0, st>>>(reinterpret_cast<const BlockIq4Nl*>(src), dst, w / 32);
            else gemm_.dequant_to_fp16(t, src, 0, static_cast<int>(w / N), N, dst, stream_);
        };
        // The scales are tiny, so fp16 would overflow without them.
        const float ds = l.down_scale ? l.down_scale[e] : 1.0f;
        unpack(l.t_gate_up, d, pb_.wg, gw, gs);
        unpack(l.t_down, d + l.gate_up_bytes, pb_.wd, dw, ds);
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        for (int i = 0; i < cnt; i += kSlice) {
            const int n = std::min(kSlice, cnt - i);
            gather_kernel<<<n, 256, 0, st>>>(s.x, pb_.idx + from + i, pb_.x);
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, n, N, &one, pb_.wg, CUDA_R_16F, N, pb_.x, CUDA_R_16F, N, &zero, pb_.gu, CUDA_R_16F, 2 * F, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            situ_kernel<<<n, 128, 0, st>>>(pb_.gu, pb_.h, cfg_.situ_beta, cfg_.situ_linear_beta);
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, F, &one, pb_.wd, CUDA_R_16F, F, pb_.h, CUDA_R_16F, F, &zero, pb_.y, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            scatter_kernel<<<n, 256, 0, st>>>(pb_.y, pb_.idx + from + i, pb_.wts + from + i, s.y);
        }
    };
    const auto uses = [&](int e) { return count[static_cast<size_t>(e) + 1] - count[static_cast<size_t>(e)]; };
    for (int e = 0; e < E; ++e) {
        const int slot = slot_of_[static_cast<size_t>(layer) * E + e];
        if (slot >= 0 && uses(e)) run(e, d_arena_ + static_cast<size_t>(slot) * expert_bytes_);
        // Blend in how often this prompt uses the expert; a longer prompt says more
        float& ht = prompt_heat_[static_cast<size_t>(layer) * E + e];
        ht += static_cast<float>(uses(e)) / static_cast<float>(T);
    }
    cudaEventRecord(EV(ev_flush_), st);
    cudaEventQuery(EV(ev_flush_));
    const size_t bytes = l.gate_up_bytes + l.down_bytes;
    for (size_t g = 0; g < groups; ++g) {
        if (g >= staged.size()) staged.push_back(stage(g));
        const size_t pg = staged[g];
        for (size_t j = 0; j < kPinGroup && g * kPinGroup + j < away.size(); ++j) {
            const int e = away[g * kPinGroup + j];
            if (!uses(e)) continue;
            const size_t ls = load_cursor_++ % kLoadSlots;
            uint8_t* d = pb_.load + ls * kPinSlot;
            if (slot_used_[ls]) cudaStreamWaitEvent(cst, EV(ev_free_[ls]), 0);
            cudaMemcpyAsync(d, h_pin_ + (pg * kPinGroup + j) * kPinSlot, bytes, cudaMemcpyHostToDevice, cst);
            cudaEventRecord(EV(ev_loaded_[ls]), cst);
            cudaStreamWaitEvent(st, EV(ev_loaded_[ls]), 0);
            run(e, d);
            cudaEventRecord(EV(ev_free_[ls]), st);
            slot_used_[ls] = 1;
        }
        cudaEventRecord(EV(ev_pin_[pg]), cst);
        pin_used_[pg] = 1;
        cudaEventQuery(EV(ev_pin_[pg]));
        cudaStreamQuery(st);
    }
    const Slot& sl = slots_[static_cast<size_t>(cur_slot_)];
    // In two steps, because the convolution reads the previous tokens' outputs
    conv_add_kernel<<<dim3(N / 256, T), 256, 0, st>>>(s.y, nullptr, l.ffn_conv, sl.raw, 2 * KV + N, s.cur, s.cur, pos_, false);
    store_raw_kernel<<<dim3(N / 256, std::min(T, kRaw)), 256, 0, st>>>(s.y, N, N, sl.raw, 2 * KV + N, pos_, T);
}

// ---------------------------------------------------------------------------
// Whole model
// ---------------------------------------------------------------------------

void Inkling2Engine::run_slot(int layer, int slot, int pass, const Streams& s, const Work& w, int T, bool prompt) {
    const auto st = S(stream_);
    cur_slot_ = slot;
    if (prompt) {
        for (int off = 0; off < T; off += kSub) dense_half(layer, slot, pass, s, w, off, std::min(kSub, T - off));
        prompt_experts(layer, s, T);
        return;
    }
    dense_half(layer, slot, pass, s, w, 0, T);
    cudaMemcpyAsync(h_x_, s.x, static_cast<size_t>(T) * N * kFloat, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(EV(ev_route_), st);
    cudaEventQuery(EV(ev_route_));
    step_experts(layer, s, T);
}

void Inkling2Engine::run(const Streams& s, const Work& w, int T, bool prompt) {
    const auto st = S(stream_);
    const size_t bytes = static_cast<size_t>(T) * N * kFloat;
    for (int i = 0; i < 6; ++i) run_slot(i, i, 0, s, w, T, prompt);
    cudaMemcpyAsync(s.prelude, s.cur, bytes, cudaMemcpyDeviceToDevice, st);
    for (int pass = 0; pass < 3; ++pass) {
        // Every pass starts again from the prelude, and hears about the previous pass only through its messages
        if (pass > 0) {
            norm_kernel<<<T, 256, 0, st>>>(s.cur, nullptr, s.bank, kMixEps);
            cudaMemcpyAsync(s.cur, s.prelude, bytes, cudaMemcpyDeviceToDevice, st);
        }
        for (int i = 6; i < 18; ++i) run_slot(i, pass == 0 ? i : 24 + (pass - 1) * 12 + (i - 6), pass, s, w, T, prompt);
    }
    // The last pass was number 2, so its middle block is mid[0], which is also what pass 0 stands for in dense_half
    for (int i = 18; i < 24; ++i) run_slot(i, i, 0, s, w, T, prompt);
}

// Logits for the T tokens from `first` on
void Inkling2Engine::logits(const Streams& s, const Work& w, int first, int T) {
    const auto st = S(stream_);
    const size_t o = static_cast<size_t>(first) * N;
    MixArgs a;
    const float* b[5] = {s.emb + o, s.pre + o, s.mid[0] + o, s.lout + o, s.cur + o};
    std::copy(b, b + 5, a.st);
    a.n = 5;
    a.last_raw = true;
    mix_kernel<<<T, 256, 0, st>>>(a, out_query_, 1, w.mix, w.cap);
    norm_kernel<<<T, 256, 0, st>>>(w.mix, out_norm_, w.in, cfg_.rms_eps);
    cuda_gemv_any_t(out_.type, out_.ptr, 0, cfg_.vocab, N, w.in, d_logits_, T, stream_, false);
    for (int t = 0; t < T; ++t) cuda_argmax_f32(d_logits_ + static_cast<size_t>(t) * cfg_.vocab, cfg_.vocab, d_argmax_ + t, stream_);
    cudaMemcpyAsync(h_argmax_, d_argmax_, static_cast<size_t>(T) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaEventRecord(EV(ev_flush_), st);
    wait_event(ev_flush_);
}

void Inkling2Engine::embed(const uint32_t* tokens, int T, float* d_dst) {
    const auto run = [&](int a, int b) {
        for (int t = a; t < b; ++t) {
            float* e = h_emb_ + static_cast<size_t>(t) * N;
            dequantize_row(h_embd_.type, h_embd_.ptr, tokens[t], N, e);
            float ss = 0.0f;
            for (int i = 0; i < N; ++i) ss += e[i] * e[i];
            const float inv = 1.0f / std::sqrt(ss / N + cfg_.rms_eps);
            for (int i = 0; i < N; ++i) e[i] *= inv * h_embd_norm_[i];
        }
    };
    if (T <= kMaxStep) run(0, T);
    else cpu_parallel_items(T, run);
    cudaMemcpyAsync(d_dst, h_emb_, static_cast<size_t>(T) * N * kFloat, cudaMemcpyHostToDevice, S(stream_));
}

std::vector<uint32_t> Inkling2Engine::step(const std::vector<uint32_t>& tokens) {
    const int T = static_cast<int>(tokens.size());
    if (T < 1 || T > kMaxStep || pos_ + T > max_ctx_) return {};
    const auto t0 = clock_t_::now();
    poll_swaps(false);
    schedule_swaps(4);
    for (float& h : heat_) h *= std::pow(0.98f, static_cast<float>(T));
    embed(tokens.data(), T, step_streams_.cur);
    run(step_streams_, step_work_, T, false);
    logits(step_streams_, step_work_, 0, T);
    pos_ += T;
    ++stats_.steps;
    stats_.step_tokens += static_cast<uint64_t>(T);
    stats_.ms_step += ms_since(t0);
    return {h_argmax_, h_argmax_ + T};
}

uint32_t Inkling2Engine::prefill(const uint32_t* tokens, size_t n) {
    if (n == 0 || pos_ + n > static_cast<size_t>(max_ctx_)) return 0;
    if (n <= 72) { // staging whole layers does not pay for a few tokens
        std::vector<uint32_t> next;
        for (size_t i = 0; i < n; i += kMaxStep) next = step({tokens + i, tokens + std::min(n, i + kMaxStep)});
        const int last = static_cast<int>(next.size()) - 1;
        if (last > 0) cudaMemcpy(d_logits_, d_logits_ + static_cast<size_t>(last) * cfg_.vocab, static_cast<size_t>(cfg_.vocab) * kFloat, cudaMemcpyDeviceToDevice);
        return next.back();
    }
    poll_swaps(true);
    const auto st = S(stream_);
    const int cap = static_cast<int>(std::min<size_t>(n, kMaxPrompt));

    // Borrow the end of the expert arena for the buffers
    const size_t need = 10 * pad(static_cast<size_t>(cap) * N * kFloat) + work_bytes(kSub, false) + kLoadSlots * kPinSlot + pad(static_cast<size_t>(cap) * TOPK * 4) * 2 +
                        pad(static_cast<size_t>(2) * F * N * kHalf) * 2 + pad(static_cast<size_t>(kSlice) * N * kHalf) * 4 + 256;
    const int first_slot = n_slots_ - static_cast<int>((need + expert_bytes_ - 1) / expert_bytes_);
    if (first_slot < 0) return 0;
    for (int i = first_slot; i < n_slots_; ++i) if (int& k = owner_[static_cast<size_t>(i)]; k >= 0) { slot_of_[static_cast<size_t>(k)] = -1; k = -1; }
    uint8_t* p = d_arena_ + pad(static_cast<size_t>(first_slot) * expert_bytes_);
    Streams s;
    for (float** f : {&s.cur, &s.prelude, &s.emb, &s.pre, &s.mid[0], &s.mid[1], &s.lout, &s.bank, &s.x, &s.y}) *f = carve<float>(p, static_cast<size_t>(cap) * N);
    const Work w = carve_work(p, kSub, false);
    pb_.load = p; p += kLoadSlots * kPinSlot;
    pb_.idx = carve<int>(p, static_cast<size_t>(cap) * TOPK);
    pb_.wts = carve<float>(p, static_cast<size_t>(cap) * TOPK);
    pb_.wg = carve<uint16_t>(p, static_cast<size_t>(2) * F * N);
    pb_.wd = carve<uint16_t>(p, static_cast<size_t>(F) * N);
    for (uint16_t** b : {&pb_.x, &pb_.gu, &pb_.h, &pb_.y}) *b = carve<uint16_t>(p, static_cast<size_t>(kSlice) * N);

    const auto grow = [](float*& h, size_t& have, size_t want, size_t cols) {
        if (have >= want) return;
        cudaFreeHost(h);
        cudaHostAlloc(reinterpret_cast<void**>(&h), want * cols * kFloat, cudaHostAllocDefault);
        have = want;
    };
    grow(h_probs_, h_probs_cap_, static_cast<size_t>(cap), E);
    grow(h_emb_, h_emb_cap_, static_cast<size_t>(cap), N);

    prompt_heat_.assign(heat_.size(), 0.0f);
    for (size_t i = 0; i < n; i += static_cast<size_t>(cap)) {
        const int T = static_cast<int>(std::min(n - i, static_cast<size_t>(cap)));
        embed(tokens + i, T, s.cur);
        run(s, w, T, true);
        if (i + T == n) {
            // The logits kernels work on the decode buffers' capacity, and one token is all that is needed
            logits(s, step_work_, T - 1, 1);
        } else {
            cudaStreamSynchronize(st); // the host buffers are about to be reused
        }
        pos_ += T;
    }
    const float chunks = std::ceil(static_cast<float>(n) / static_cast<float>(cap)), trust = static_cast<float>(n) / static_cast<float>(n + 64);
    for (size_t k = 0; k < heat_.size(); ++k) heat_[k] += trust * (prompt_heat_[k] / chunks - heat_[k]);
    const uint32_t next = h_argmax_[0];
    refill_slots(first_slot);
    return next;
}

void Inkling2Engine::copy_logits(int i, std::vector<float>& out) const {
    out.resize(static_cast<size_t>(cfg_.vocab));
    cudaMemcpy(out.data(), d_logits_ + static_cast<size_t>(i) * cfg_.vocab, out.size() * kFloat, cudaMemcpyDeviceToHost);
}

// ---------------------------------------------------------------------------
// Saved conversations: the used part of every KV buffer, plus the convolution inputs
// ---------------------------------------------------------------------------

size_t Inkling2Engine::state_bytes() const {
    size_t n = 0;
    for (size_t s = 0; s < slots_.size(); ++s) {
        const bool swa = layers_[s < 24 ? s : 6 + (s - 24) % 12].is_swa;
        n += 2 * static_cast<size_t>(std::min(pos_, swa ? kRing : max_ctx_)) * KV * kHalf + static_cast<size_t>(kRaw) * kRawRow * kFloat;
    }
    return n;
}

void Inkling2Engine::save_state(uint8_t* dst) const {
    for (size_t s = 0; s < slots_.size(); ++s) {
        const bool swa = layers_[s < 24 ? s : 6 + (s - 24) % 12].is_swa;
        const size_t kv = static_cast<size_t>(std::min(pos_, swa ? kRing : max_ctx_)) * KV * kHalf, raw = static_cast<size_t>(kRaw) * kRawRow * kFloat;
        cudaMemcpy(dst, slots_[s].k, kv, cudaMemcpyDeviceToHost); dst += kv;
        cudaMemcpy(dst, slots_[s].v, kv, cudaMemcpyDeviceToHost); dst += kv;
        cudaMemcpy(dst, slots_[s].raw, raw, cudaMemcpyDeviceToHost); dst += raw;
    }
}

void Inkling2Engine::load_state(const uint8_t* src, int pos) {
    pos_ = pos;
    for (size_t s = 0; s < slots_.size(); ++s) {
        const bool swa = layers_[s < 24 ? s : 6 + (s - 24) % 12].is_swa;
        const size_t kv = static_cast<size_t>(std::min(pos_, swa ? kRing : max_ctx_)) * KV * kHalf, raw = static_cast<size_t>(kRaw) * kRawRow * kFloat;
        cudaMemcpy(slots_[s].k, src, kv, cudaMemcpyHostToDevice); src += kv;
        cudaMemcpy(slots_[s].v, src, kv, cudaMemcpyHostToDevice); src += kv;
        cudaMemcpy(slots_[s].raw, src, raw, cudaMemcpyHostToDevice); src += raw;
    }
}

} // namespace fermi
