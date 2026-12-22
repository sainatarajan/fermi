#include "fermi/cuda_quant.hpp"
#include "cuda_dev_load.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace fermi {

namespace {

__device__ __constant__ int8_t d_kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float d_fp16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// Fast Q8_1 activation block for __dp4a GEMV (32 weights = 36 bytes)
// ---------------------------------------------------------------------------
struct alignas(4) BlockQ8_1_Dev {
    float d;       // scale
    float s;       // d * sum(qs[0..31])
    int8_t qs[32]; // 8 x int32 packed for __dp4a
};

__global__ void quantize_q8_1_kernel(const float* __restrict__ x, BlockQ8_1_Dev* __restrict__ q, int n_cols) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (b * 32 + lane >= n_cols) return;

    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(v * id);
    qv = max(-127, min(127, qv));
    q[b].qs[lane] = static_cast<int8_t>(qv);

    int sum = qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        q[b].d = d;
        q[b].s = d * static_cast<float>(sum);
    }
}

// ---------------------------------------------------------------------------
// SM 8.9 __dp4a Q8_0 GEMV: 8 threads per row (4 rows per warp -> 32 rows/block!)
// Each thread processes 1 int32 (4 int8 weights) per block with __dp4a -> ~180-210 GB/s!
// ---------------------------------------------------------------------------
__global__ void q8_0_dp4a_gemv_kernel(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    // 1 warp (32 threads) = 4 rows (8 threads per row, each thread handles 1 int32 of the 32-elem block!)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7 (4 bytes each -> 32 bytes!)
    const int r = (blockIdx.x * (blockDim.x >> 5) + warp_id) * 4 + sub_row;
    if (r >= n_rows) return;

    const int nb = n_cols >> 5;
    const BlockQ8_0* row_w = W + static_cast<size_t>(r) * nb;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_0& wb = row_w[b];
        const BlockQ8_1_Dev& xb = Xq[b];
        int w4;
        w4 = static_cast<int>(dev::ld32_a2(wb.qs + sub_lane * 4));
        int x4 = reinterpret_cast<const int*>(xb.qs)[sub_lane];
        int dot = __dp4a(w4, x4, 0);
        acc += d_fp16_to_f32(wb.d) * xb.d * static_cast<float>(dot);
    }

    // 8-lane sub-warp reduction
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        Y[r] = acc;
    }
}

// ---------------------------------------------------------------------------
// SM 8.9 __dp4a Q4_K GEMV: 1 warp per row, vectorized 4-byte loads + __dp4a!
// ---------------------------------------------------------------------------
__global__ void q4_k_dp4a_gemv_kernel(
    const BlockQ4K* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;

    const int nb = n_cols >> 8; // / 256
    const BlockQ4K* row_w = W + static_cast<size_t>(r) * nb;

    // lane 0..31 maps to chunk c = lane >> 3 (0..3), word w = lane & 7 (0..7 -> 4 bytes = 4 low + 4 high weights!)
    const int c = lane >> 3;
    const int w = lane & 7;
    const int j0 = 2 * c;
    const int j1 = 2 * c + 1;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ4K& blk = row_w[b];
        const float d = d_fp16_to_f32(blk.d);
        const float dmin = d_fp16_to_f32(blk.dmin);

        float sc0, m0, sc1, m1;
        dev::scale_min_pair(blk.scales, c, sc0, m0, sc1, m1);

        uint32_t q4;
        q4 = dev::ld32(blk.qs + c * 32 + w * 4);
        const int w_lo = static_cast<int>(q4 & 0x0F0F0F0Fu);
        const int w_hi = static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu);

        const BlockQ8_1_Dev& x0 = Xq[b * 8 + j0];
        const BlockQ8_1_Dev& x1 = Xq[b * 8 + j1];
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

    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[r] = acc;
}

// ---------------------------------------------------------------------------
// SM 8.9 __dp4a IQ4_XS GEMV: 1 warp per row, 4-byte LUT pack + __dp4a!
// ---------------------------------------------------------------------------
__global__ void iq4_xs_dp4a_gemv_kernel(
    const BlockIq4Xs* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;

    const int nb = n_cols >> 8;
    const BlockIq4Xs* row_w = W + static_cast<size_t>(r) * nb;

    // 8 sub-blocks per 256-elem block: ib = lane >> 2 (0..7), word w = lane & 3 (0..3 -> 4 bytes = 4 lo + 4 hi)
    const int ib = lane >> 2;
    const int w  = lane & 3;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockIq4Xs& blk = row_w[b];
        const float d = d_fp16_to_f32(blk.d);
        const int ls = (((dev::ld32(blk.scales_l) >> (4 * ib)) & 0x0F)
                     | (((blk.scales_h >> (2 * ib)) & 0x03) << 4)) - 32;

        uint32_t q4;
        memcpy(&q4, blk.qs + ib * 16 + w * 4, 4);

        // Pack 4 low + 4 high LUT values into two int32s for __dp4a
        int8_t wl[4], wh[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint8_t byte = static_cast<uint8_t>((q4 >> (8 * k)) & 0xFFu);
            wl[k] = d_kIq4NlLut[byte & 0x0Fu];
            wh[k] = d_kIq4NlLut[byte >> 4];
        }
        int wl4, wh4;
        memcpy(&wl4, wl, 4);
        memcpy(&wh4, wh, 4);

        const BlockQ8_1_Dev& xb = Xq[b * 8 + ib];
        const int xl4 = reinterpret_cast<const int*>(xb.qs)[w];
        const int xh4 = reinterpret_cast<const int*>(xb.qs)[w + 4];

        int dot = __dp4a(wl4, xl4, 0);
        dot = __dp4a(wh4, xh4, dot);
        acc += d * static_cast<float>(ls) * xb.d * static_cast<float>(dot);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[r] = acc;
}

__global__ void quantize_q8_1_t_kernel(const float* __restrict__ X, BlockQ8_1_Dev* __restrict__ q, int n_cols, int nb_x) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const float* x = X + static_cast<size_t>(t) * n_cols;
    if (b * 32 + lane >= n_cols) return;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(v * id)));
    BlockQ8_1_Dev& dst = q[static_cast<size_t>(t) * nb_x + b];
    dst.qs[lane] = static_cast<int8_t>(qv);
    int sum = qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) { dst.d = d; dst.s = d * static_cast<float>(sum); }
}

template <int NT>
__global__ void q8_0_dp4a_gemv_t_kernel(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int r = (blockIdx.x * (blockDim.x >> 5) + warp_id) * 4 + sub_row;
    if (r >= n_rows) return;

    const int nb = n_cols >> 5;
    const BlockQ8_0* row_w = W + static_cast<size_t>(r) * nb;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ8_0& wb = row_w[b];
        const float wd = d_fp16_to_f32(wb.d);
        int w4;
        w4 = static_cast<int>(dev::ld32_a2(wb.qs + sub_lane * 4));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1_Dev& xb = Xq[static_cast<size_t>(t) * nb + b];
            int x4 = reinterpret_cast<const int*>(xb.qs)[sub_lane];
            int dot = __dp4a(w4, x4, 0);
            acc[t] += wd * xb.d * static_cast<float>(dot);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 4);
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 2);
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 1);
        if (sub_lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

// Few, long rows (e.g. 260 x 8192): one block per 4 rows, its 8 warps each take 1/8 of the columns. With one warp per
// row group the GPU would run only n_rows / 4 warps, each walking n_cols / 32 blocks serially.
template <int NT>
__global__ void q8_0_dp4a_gemv_wide_kernel(
    const BlockQ8_0* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    constexpr int kSeg = 8;
    const int seg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int r = blockIdx.x * 4 + sub_row;
    const int nb = n_cols >> 5;
    const int b0 = (nb * seg) / kSeg, b1 = (nb * (seg + 1)) / kSeg;
    __shared__ float s_part[kSeg][4 * NT];

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (r < n_rows) {
        const BlockQ8_0* row_w = W + static_cast<size_t>(r) * nb;
        for (int b = b0; b < b1; ++b) {
            const BlockQ8_0& wb = row_w[b];
            const float wd = d_fp16_to_f32(wb.d);
            const int w4 = static_cast<int>(dev::ld32_a2(wb.qs + sub_lane * 4));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const BlockQ8_1_Dev& xb = Xq[static_cast<size_t>(t) * nb + b];
                acc[t] += wd * xb.d * static_cast<float>(__dp4a(w4, reinterpret_cast<const int*>(xb.qs)[sub_lane], 0));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 4);
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 2);
        acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], 1);
        if (sub_lane == 0) s_part[seg][sub_row * NT + t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x < 4 * NT) {
        const int row = blockIdx.x * 4 + threadIdx.x / NT, t = threadIdx.x % NT;
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < kSeg; ++s) v += s_part[s][threadIdx.x];
        if (row < n_rows) Y[static_cast<size_t>(t) * n_rows + row] = v;
    }
}

template <int NT>
__global__ void q4_k_dp4a_gemv_t_kernel(
    const BlockQ4K* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_x = n_cols >> 5;
    const BlockQ4K* row_w = W + static_cast<size_t>(r) * nb;
    const int c = lane >> 3;
    const int w = lane & 7;
    const int j0 = 2 * c;
    const int j1 = 2 * c + 1;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ4K& blk = row_w[b];
        const float d = d_fp16_to_f32(blk.d);
        const float dmin = d_fp16_to_f32(blk.dmin);
        float sc0, m0, sc1, m1;
        dev::scale_min_pair(blk.scales, c, sc0, m0, sc1, m1);

        uint32_t q4;
        q4 = dev::ld32(blk.qs + c * 32 + w * 4);
        const int w_lo = static_cast<int>(q4 & 0x0F0F0F0Fu);
        const int w_hi = static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1_Dev* xrow = Xq + static_cast<size_t>(t) * nb_x;
            const BlockQ8_1_Dev& x0 = xrow[b * 8 + j0];
            const BlockQ8_1_Dev& x1 = xrow[b * 8 + j1];
            const int x0_4 = reinterpret_cast<const int*>(x0.qs)[w];
            const int x1_4 = reinterpret_cast<const int*>(x1.qs)[w];
            int d0 = __dp4a(w_lo, x0_4, 0);
            int d1 = __dp4a(w_hi, x1_4, 0);
            acc[t] += d * (static_cast<float>(sc0) * x0.d * static_cast<float>(d0)
                         + static_cast<float>(sc1) * x1.d * static_cast<float>(d1));
            if (w == 0) {
                acc[t] -= dmin * (static_cast<float>(m0) * x0.s + static_cast<float>(m1) * x1.s);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

template <int NT>
__global__ void iq4_xs_dp4a_gemv_t_kernel(
    const BlockIq4Xs* __restrict__ W,
    const BlockQ8_1_Dev* __restrict__ Xq,
    float* __restrict__ Y,
    int n_rows,
    int n_cols)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_x = n_cols >> 5;
    const BlockIq4Xs* row_w = W + static_cast<size_t>(r) * nb;
    const int ib = lane >> 2;
    const int w  = lane & 3;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockIq4Xs& blk = row_w[b];
        const float d = d_fp16_to_f32(blk.d);
        const int ls = (((dev::ld32(blk.scales_l) >> (4 * ib)) & 0x0F)
                     | (((blk.scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
        const float ds = d * static_cast<float>(ls);

        uint32_t q4;
        q4 = dev::ld32(blk.qs + ib * 16 + w * 4);
        const int wl4 = dev::iq4_lut4(q4 & 0x0F0F0F0Fu);
        const int wh4 = dev::iq4_lut4((q4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_1_Dev& xb = Xq[static_cast<size_t>(t) * nb_x + b * 8 + ib];
            const int xl4 = reinterpret_cast<const int*>(xb.qs)[w];
            const int xh4 = reinterpret_cast<const int*>(xb.qs)[w + 4];
            int dot = __dp4a(wl4, xl4, 0);
            dot = __dp4a(wh4, xh4, dot);
            acc[t] += ds * xb.d * static_cast<float>(dot);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * n_rows + r] = acc[t];
    }
}

// Persistent device scratch for Q8_1 quantized input vectors (up to 4 tokens x 16384 floats = 2048 blocks)
BlockQ8_1_Dev* get_q8_1_scratch() {
    static BlockQ8_1_Dev* d_q8 = nullptr;
    if (!d_q8) {
        cudaMalloc(&d_q8, 2048 * sizeof(BlockQ8_1_Dev));
    }
    return d_q8;
}

// All hot experts of one MoE layer: out = silu(gate(x)) * up(x), one block row group per (rows, expert).
__global__ void hot_moe_gate_up_kernel(const HotMoeBatch b, const BlockQ8_1_Dev* __restrict__ Xq, float* __restrict__ H, int n_ff, int n_embd) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_ff) return;
    const HotMoeJob& job = b.jobs[blockIdx.y];
    const int nb = n_embd >> 8, nb_x = n_embd >> 5;
    const int ib = lane >> 2, w = lane & 3;

    float acc[2][4] = {};
    for (int m = 0; m < 2; ++m) {
        const BlockIq4Xs* row_w = static_cast<const BlockIq4Xs*>(m == 0 ? job.gate : job.up) + static_cast<size_t>(r) * nb;
        for (int blk_i = 0; blk_i < nb; ++blk_i) {
            const BlockIq4Xs& blk = row_w[blk_i];
            const int ls = (((dev::ld32(blk.scales_l) >> (4 * ib)) & 0x0F)
                         | (((blk.scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
            const float ds = d_fp16_to_f32(blk.d) * static_cast<float>(ls);
            uint32_t q4;
            q4 = dev::ld32(blk.qs + ib * 16 + w * 4);
            const int wl4 = dev::iq4_lut4(q4 & 0x0F0F0F0Fu);
            const int wh4 = dev::iq4_lut4((q4 >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= job.cnt) break;
                const BlockQ8_1_Dev& xb = Xq[static_cast<size_t>(job.tok[t]) * nb_x + blk_i * 8 + ib];
                int dot = __dp4a(wl4, reinterpret_cast<const int*>(xb.qs)[w], 0);
                dot = __dp4a(wh4, reinterpret_cast<const int*>(xb.qs)[w + 4], dot);
                acc[m][t] += ds * xb.d * static_cast<float>(dot);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= job.cnt) break;
        const float g = warp_reduce_sum(acc[0][t]);
        const float u = warp_reduce_sum(acc[1][t]);
        if (lane == 0) H[static_cast<size_t>(job.h_off + t) * n_ff + r] = (g / (1.0f + __expf(-g))) * u;
    }
}

// Down projection of every hot expert plus the routing-weighted sum, accumulated into Y[T, n_embd] without atomics.
__global__ void hot_moe_down_kernel(const HotMoeBatch b, const BlockQ8_1_Dev* __restrict__ Hq, float* __restrict__ Y, int n_ff, int n_embd) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_embd) return;
    const int nb = n_ff >> 8, nb_x = n_ff >> 5;
    const int c = lane >> 3, w = lane & 7;
    const int j0 = 2 * c, j1 = 2 * c + 1;

    float out[4] = {};
    for (int ji = 0; ji < b.n; ++ji) {
        const HotMoeJob& job = b.jobs[ji];
        const BlockQ4K* row_w = static_cast<const BlockQ4K*>(job.down) + static_cast<size_t>(r) * nb;
        float acc[4] = {};
        for (int blk_i = 0; blk_i < nb; ++blk_i) {
            const BlockQ4K& blk = row_w[blk_i];
            const float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
            float sc0, m0, sc1, m1;
            dev::scale_min_pair(blk.scales, c, sc0, m0, sc1, m1);
            uint32_t q4;
            q4 = dev::ld32(blk.qs + c * 32 + w * 4);
            const int w_lo = static_cast<int>(q4 & 0x0F0F0F0Fu);
            const int w_hi = static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= job.cnt) break;
                const BlockQ8_1_Dev* xrow = Hq + static_cast<size_t>(job.h_off + t) * nb_x + blk_i * 8;
                const BlockQ8_1_Dev& x0 = xrow[j0];
                const BlockQ8_1_Dev& x1 = xrow[j1];
                const int d0 = __dp4a(w_lo, reinterpret_cast<const int*>(x0.qs)[w], 0);
                const int d1 = __dp4a(w_hi, reinterpret_cast<const int*>(x1.qs)[w], 0);
                acc[t] += d * (static_cast<float>(sc0) * x0.d * static_cast<float>(d0)
                             + static_cast<float>(sc1) * x1.d * static_cast<float>(d1));
                if (w == 0) acc[t] -= dmin * (static_cast<float>(m0) * x0.s + static_cast<float>(m1) * x1.s);
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t >= job.cnt) break;
            const float v = job.w[t] * acc[t];
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (job.tok[t] == k) out[k] += v;
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= b.T) break;
        const float v = warp_reduce_sum(out[k]);
        if (lane == 0) Y[static_cast<size_t>(k) * n_embd + r] += v;
    }
}

} // namespace

void* cuda_q8_1_buffer() {
    return get_q8_1_scratch();
}

void* cuda_q8_1_prepare(const float* d_x, int n_cols, void* cuda_stream) {
    BlockQ8_1_Dev* d_q8 = get_q8_1_scratch();
    quantize_q8_1_kernel<<<n_cols / 32, 32, 0, static_cast<cudaStream_t>(cuda_stream)>>>(d_x, d_q8, n_cols);
    return d_q8;
}

void* cuda_q8_1_prepare_t(const float* d_X, int n_cols, int T, void* cuda_stream) {
    BlockQ8_1_Dev* d_q8 = get_q8_1_scratch();
    const int nb_x = n_cols / 32;
    dim3 g(nb_x, T);
    quantize_q8_1_t_kernel<<<g, 32, 0, static_cast<cudaStream_t>(cuda_stream)>>>(d_X, d_q8, n_cols, nb_x);
    return d_q8;
}

void cuda_hot_moe_batch(const HotMoeBatch& b, const float* d_X, float* d_H, float* d_Y, int n_ff, int n_embd, void* cuda_stream) {
    if (b.n <= 0) return;
    auto st = static_cast<cudaStream_t>(cuda_stream);
    constexpr int kWarps = 8;
    auto* xq = static_cast<BlockQ8_1_Dev*>(cuda_q8_1_prepare_t(d_X, n_embd, b.T, cuda_stream));
    dim3 g_gu((n_ff + kWarps - 1) / kWarps, b.n);
    hot_moe_gate_up_kernel<<<g_gu, kWarps * 32, 0, st>>>(b, xq, d_H, n_ff, n_embd);
    auto* hq = static_cast<BlockQ8_1_Dev*>(cuda_q8_1_prepare_t(d_H, n_ff, b.n_pairs, cuda_stream));
    hot_moe_down_kernel<<<(n_embd + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(b, hq, d_Y, n_ff, n_embd);
}

bool cuda_iq4_xs_gemv(const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream, bool prequant) {
    auto st = static_cast<cudaStream_t>(cuda_stream);
    BlockQ8_1_Dev* d_q8 = get_q8_1_scratch();
    constexpr int kWarps = 8;
    const int blocks = (n_rows + kWarps - 1) / kWarps;
    if (T >= 2 && T <= 4) {
        if (!prequant) cuda_q8_1_prepare_t(d_X, n_cols, T, cuda_stream);
        auto w = static_cast<const BlockIq4Xs*>(d_W);
        if      (T == 2) iq4_xs_dp4a_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else if (T == 3) iq4_xs_dp4a_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else             iq4_xs_dp4a_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        return cudaGetLastError() == cudaSuccess;
    }
    for (int t = 0; t < T; ++t) {
        if (!prequant || t > 0) {
            quantize_q8_1_kernel<<<n_cols / 32, 32, 0, st>>>(d_X + static_cast<size_t>(t) * n_cols, d_q8, n_cols);
        }
        iq4_xs_dp4a_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(
            static_cast<const BlockIq4Xs*>(d_W), d_q8, d_Y + static_cast<size_t>(t) * n_rows, n_rows, n_cols);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_q4_k_gemv(const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream, bool prequant) {
    auto st = static_cast<cudaStream_t>(cuda_stream);
    BlockQ8_1_Dev* d_q8 = get_q8_1_scratch();
    constexpr int kWarps = 8;
    const int blocks = (n_rows + kWarps - 1) / kWarps;
    if (T >= 2 && T <= 4) {
        if (!prequant) cuda_q8_1_prepare_t(d_X, n_cols, T, cuda_stream);
        auto w = static_cast<const BlockQ4K*>(d_W);
        if      (T == 2) q4_k_dp4a_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else if (T == 3) q4_k_dp4a_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else             q4_k_dp4a_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        return cudaGetLastError() == cudaSuccess;
    }
    for (int t = 0; t < T; ++t) {
        if (!prequant || t > 0) {
            quantize_q8_1_kernel<<<n_cols / 32, 32, 0, st>>>(d_X + static_cast<size_t>(t) * n_cols, d_q8, n_cols);
        }
        q4_k_dp4a_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(
            static_cast<const BlockQ4K*>(d_W), d_q8, d_Y + static_cast<size_t>(t) * n_rows, n_rows, n_cols);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_q8_0_gemv(const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream, bool prequant) {
    auto st = static_cast<cudaStream_t>(cuda_stream);
    BlockQ8_1_Dev* d_q8 = get_q8_1_scratch();
    constexpr int kWarps = 8;
    const int blocks = (n_rows + kWarps * 4 - 1) / (kWarps * 4);
    if (T >= 1 && T <= 4 && n_rows <= 4096 && n_cols >= 2048) {
        if (!prequant) cuda_q8_1_prepare_t(d_X, n_cols, T, cuda_stream);
        auto w = static_cast<const BlockQ8_0*>(d_W);
        const int wide = (n_rows + 3) / 4;
        if      (T == 1) q8_0_dp4a_gemv_wide_kernel<1><<<wide, 256, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else if (T == 2) q8_0_dp4a_gemv_wide_kernel<2><<<wide, 256, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else if (T == 3) q8_0_dp4a_gemv_wide_kernel<3><<<wide, 256, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else             q8_0_dp4a_gemv_wide_kernel<4><<<wide, 256, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        return cudaGetLastError() == cudaSuccess;
    }
    if (T >= 2 && T <= 4) {
        if (!prequant) cuda_q8_1_prepare_t(d_X, n_cols, T, cuda_stream);
        auto w = static_cast<const BlockQ8_0*>(d_W);
        if      (T == 2) q8_0_dp4a_gemv_t_kernel<2><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else if (T == 3) q8_0_dp4a_gemv_t_kernel<3><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        else             q8_0_dp4a_gemv_t_kernel<4><<<blocks, kWarps * 32, 0, st>>>(w, d_q8, d_Y, n_rows, n_cols);
        return cudaGetLastError() == cudaSuccess;
    }
    for (int t = 0; t < T; ++t) {
        if (!prequant || t > 0) {
            quantize_q8_1_kernel<<<n_cols / 32, 32, 0, st>>>(d_X + static_cast<size_t>(t) * n_cols, d_q8, n_cols);
        }
        q8_0_dp4a_gemv_kernel<<<blocks, kWarps * 32, 0, st>>>(
            static_cast<const BlockQ8_0*>(d_W), d_q8, d_Y + static_cast<size_t>(t) * n_rows, n_rows, n_cols);
    }
    return cudaGetLastError() == cudaSuccess;
}

CudaQuantTestResult test_cuda_quant_on_real_weights(
    GgmlType type,
    const void* h_W,
    int n_rows,
    int n_cols,
    int T)
{
    CudaQuantTestResult res{};
    res.name = ggml_type_name(type);
    const size_t bs = static_cast<size_t>(ggml_type_block_size(type));
    const size_t tsz = static_cast<size_t>(ggml_type_byte_size(type));
    const size_t w_bytes = (static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols) / bs) * tsz;

    std::vector<float> h_X(static_cast<size_t>(T) * n_cols);
    uint32_t rng = 0x55AA1234u;
    for (size_t i = 0; i < h_X.size(); ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        h_X[i] = static_cast<float>(static_cast<int>(rng % 200) - 100) * 0.005f;
    }

    std::vector<float> h_Y_ref(static_cast<size_t>(T) * n_rows, 0.0f);
    if (type == GgmlType::IQ4_XS) {
        iq4_xs_gemm_scalar(static_cast<const BlockIq4Xs*>(h_W), h_X.data(), h_Y_ref.data(), n_rows, n_cols, T);
    } else if (type == GgmlType::Q4_K) {
        q4_k_gemm_scalar(static_cast<const BlockQ4K*>(h_W), h_X.data(), h_Y_ref.data(), n_rows, n_cols, T);
    } else if (type == GgmlType::Q8_0) {
        const int nb = n_cols / 32;
        const auto* Wq = static_cast<const BlockQ8_0*>(h_W);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < n_rows; ++r) {
                float sum = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    const auto& blk = Wq[static_cast<size_t>(r) * nb + b];
                    __half hh;
                    std::memcpy(&hh, &blk.d, 2);
                    float d = __half2float(hh);
                    for (int j = 0; j < 32; ++j) {
                        sum += d * static_cast<float>(blk.qs[j]) * h_X[static_cast<size_t>(t) * n_cols + b * 32 + j];
                    }
                }
                h_Y_ref[static_cast<size_t>(t) * n_rows + r] = sum;
            }
        }
    } else {
        return res;
    }

    void* d_W = nullptr;
    float* d_X = nullptr;
    float* d_Y = nullptr;
    cudaMalloc(&d_W, w_bytes);
    cudaMalloc(&d_X, h_X.size() * sizeof(float));
    cudaMalloc(&d_Y, h_Y_ref.size() * sizeof(float));
    cudaMemcpy(d_W, h_W, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice);

    auto launch = [&]() {
        if (type == GgmlType::IQ4_XS) cuda_iq4_xs_gemv(d_W, d_X, d_Y, n_rows, n_cols, T);
        else if (type == GgmlType::Q4_K) cuda_q4_k_gemv(d_W, d_X, d_Y, n_rows, n_cols, T);
        else if (type == GgmlType::Q8_0) cuda_q8_0_gemv(d_W, d_X, d_Y, n_rows, n_cols, T);
    };

    launch();
    cudaDeviceSynchronize();

    std::vector<float> h_Y_gpu(h_Y_ref.size(), 0.0f);
    cudaMemcpy(h_Y_gpu.data(), d_Y, h_Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_err = 0.0f;
    for (size_t i = 0; i < h_Y_ref.size(); ++i) {
        dot += static_cast<double>(h_Y_ref[i]) * static_cast<double>(h_Y_gpu[i]);
        n1  += static_cast<double>(h_Y_ref[i]) * static_cast<double>(h_Y_ref[i]);
        n2  += static_cast<double>(h_Y_gpu[i]) * static_cast<double>(h_Y_gpu[i]);
        max_err = std::max(max_err, std::fabs(h_Y_ref[i] - h_Y_gpu[i]));
    }
    res.cosine_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
    res.max_abs_err = max_err;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    constexpr int kIters = 50;
    for (int i = 0; i < kIters; ++i) launch();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    res.effective_gb_s = (static_cast<double>(w_bytes) * kIters / 1e9) / (ms / 1000.0);
    res.ok = (res.cosine_sim > 0.9999);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_W);
    cudaFree(d_X);
    cudaFree(d_Y);
    return res;
}

} // namespace fermi
