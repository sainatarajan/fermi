#include "fermi/inkling2_kernels.hpp"

#include "cuda_dev_load.hpp"
#include "fermi/dense_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fermi {

namespace {

constexpr int kWarps = 8;

// 32 quantized activations with their own scale
struct ActBlock {
    float d;
    int   q[8]; // 4 x int8 each
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

__global__ void quantize_kernel(const float* __restrict__ x, ActBlock* __restrict__ q) {
    const int lane = threadIdx.x;
    const float v = x[blockIdx.x * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    reinterpret_cast<int8_t*>(q[blockIdx.x].q)[lane] = static_cast<int8_t>(amax > 0.0f ? __float2int_rn(v * (127.0f / amax)) : 0);
    if (lane == 0) q[blockIdx.x].d = amax / 127.0f;
}

// Four E2M1 weights at once, doubled: 0 1 2 3 4 6 8 12 and their negatives. x holds one 4-bit code per byte.
__device__ __forceinline__ int nvfp4_lut4(uint32_t x) {
    uint32_t s = (x | (x >> 4)) & 0x00FF00FFu;
    s = (s | (s >> 8)) & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, s);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, s);
    const uint32_t m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return static_cast<int>((pos & ~m) | (neg & m));
}

// Unsigned E4M3 group scale, halved because the weights are doubled. Shifted by 7 it is an fp16 that is 2^8 too small.
__device__ __forceinline__ float nvfp4_scale_dev(uint32_t e) {
    if (e == 0x7Fu) return 0.0f;
    __half h;
    const uint16_t bits = static_cast<uint16_t>(e << 7);
    memcpy(&h, &bits, sizeof(bits));
    return 128.0f * __half2float(h);
}

// Adds this lane's share of dot(row, x[t]) for cnt tokens. A lane reads every 32nd 4-byte word (8 weights) of the row.
template <typename XRow>
__device__ __forceinline__ void nvfp4_row(const BlockNvfp4* row, int n_cols, int lane, int cnt, XRow x_row, float* acc) {
    const int n_words = n_cols >> 3;
    for (int i = lane; i < n_words; i += 32) {
        const BlockNvfp4& k = row[i >> 3];
        const int word = i & 7, half = word & 1; // two words per 16-weight group
        const uint32_t q = dev::ld32(k.qs + word * 4);
        const float s = nvfp4_scale_dev((dev::ld32(k.d) >> (8 * (word >> 1))) & 0xFFu);
        // Low nibbles are weights 0-7 of the group and high nibbles 8-15
        const int lo = nvfp4_lut4(q & 0x0F0F0F0Fu), hi = nvfp4_lut4((q >> 4) & 0x0F0F0F0Fu);
        const int xb = i >> 2, xw = ((i >> 1) & 1) * 4 + half;
        #pragma unroll
        for (int t = 0; t < InkGpuJob::kMaxTok; ++t) {
            if (t >= cnt) break;
            const ActBlock& a = x_row(t)[xb];
            acc[t] += s * a.d * static_cast<float>(__dp4a(hi, a.q[xw + 2], __dp4a(lo, a.q[xw], 0)));
        }
    }
}

// One warp per (expert, hidden row): h = situ(gate(x), up(x))
__global__ void gate_up_kernel(const InkGpuBatch b, const InkShape s, const ActBlock* __restrict__ xq, float* __restrict__ H) {
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= s.n_ff) return;
    const InkGpuJob& job = b.jobs[blockIdx.y];
    const int nb = s.n_embd >> 6, nbx = s.n_embd >> 5;
    const auto x_row = [&](int t) { return xq + static_cast<size_t>(job.tok[t]) * nbx; };
    const BlockNvfp4* w = static_cast<const BlockNvfp4*>(job.gate_up);

    float g[InkGpuJob::kMaxTok] = {}, u[InkGpuJob::kMaxTok] = {};
    nvfp4_row(w + static_cast<size_t>(r) * nb, s.n_embd, lane, job.cnt, x_row, g);
    nvfp4_row(w + static_cast<size_t>(s.n_ff + r) * nb, s.n_embd, lane, job.cnt, x_row, u);
    for (int t = 0; t < job.cnt; ++t) {
        const float vg = warp_sum(g[t]) * job.gate_up_scale, vu = warp_sum(u[t]) * job.gate_up_scale;
        if (lane == 0)
            H[static_cast<size_t>(job.h_off + t) * s.n_ff + r] =
                s.situ_beta * tanhf(vg / s.situ_beta) / (1.0f + expf(-vg)) * s.situ_linear_beta * tanhf(vu / s.situ_linear_beta);
    }
}

// One warp per output row, over all experts, so the weighted sum needs no atomics
__global__ void down_kernel(const InkGpuBatch b, const InkShape s, const ActBlock* __restrict__ hq, float* __restrict__ Y) {
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= s.n_embd) return;
    const int nb = s.n_ff >> 6, nbh = s.n_ff >> 5;

    float out[InkGpuJob::kMaxTok] = {};
    for (int j = 0; j < b.n; ++j) {
        const InkGpuJob& job = b.jobs[j];
        const auto h_row = [&](int t) { return hq + static_cast<size_t>(job.h_off + t) * nbh; };
        float acc[InkGpuJob::kMaxTok] = {};
        nvfp4_row(static_cast<const BlockNvfp4*>(job.down) + static_cast<size_t>(r) * nb, s.n_ff, lane, job.cnt, h_row, acc);
        for (int t = 0; t < job.cnt; ++t) out[job.tok[t]] += job.w[t] * acc[t];
    }
    for (int t = 0; t < b.T; ++t) {
        const float v = warp_sum(out[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * s.n_embd + r] += v;
    }
}

constexpr size_t kMaxPairs = static_cast<size_t>(InkGpuBatch::kMaxJobs); // top 8 x 4 tokens, so also the most (expert, token) pairs

size_t act_bytes(size_t values) { return values / 32 * sizeof(ActBlock); }

} // namespace

size_t ink_gpu_scratch_bytes(const InkShape& s) {
    const size_t hidden = kMaxPairs * static_cast<size_t>(s.n_ff);
    return hidden * sizeof(float) + act_bytes(static_cast<size_t>(InkGpuJob::kMaxTok) * s.n_embd) + act_bytes(hidden);
}

void ink_gpu_experts(const InkShape& s, const InkGpuBatch& b, const float* d_X, float* d_Y, void* d_scratch, void* cuda_stream) {
    static_assert(sizeof(InkGpuBatch) + sizeof(InkShape) + 2 * sizeof(void*) <= 4096, "kernel parameters are limited to 4 KB");
    if (b.n <= 0) return;
    const auto st = static_cast<cudaStream_t>(cuda_stream);
    auto* H  = static_cast<float*>(d_scratch);
    auto* xq = reinterpret_cast<ActBlock*>(H + kMaxPairs * s.n_ff);
    auto* hq = reinterpret_cast<ActBlock*>(reinterpret_cast<char*>(xq) + act_bytes(static_cast<size_t>(InkGpuJob::kMaxTok) * s.n_embd));

    quantize_kernel<<<b.T * s.n_embd / 32, 32, 0, st>>>(d_X, xq);
    gate_up_kernel<<<dim3((s.n_ff + kWarps - 1) / kWarps, b.n), kWarps * 32, 0, st>>>(b, s, xq, H);
    quantize_kernel<<<b.n_pairs * s.n_ff / 32, 32, 0, st>>>(H, hq);
    down_kernel<<<(s.n_embd + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(b, s, hq, d_Y);
}

} // namespace fermi
