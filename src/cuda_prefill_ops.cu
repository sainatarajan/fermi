#include "fermi/cuda_prefill_ops.hpp"
#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/dense_ops.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>

namespace fermi {

namespace {

__device__ __constant__ int8_t d_kIq4NlLutPf[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float pf_f16(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ uint16_t pf_to_f16(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

__device__ __forceinline__ float pf_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float pf_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float pf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ void pf_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
           m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4)); }
}

// ---------------------------------------------------------------------------
// High-bandwidth dequantize-to-FP16 kernels (saturate 226 GB/s GDDR6)
// ---------------------------------------------------------------------------

__global__ void f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = pf_to_f16(src[i]);
}

__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = pf_to_f16(pf_bf16(src[i]));
}

__global__ void dequant_q8_0_to_f16_kernel(const BlockQ8_0* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    size_t b = blockIdx.x * static_cast<size_t>(blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = pf_f16(src[b].d);
    dst[b * 32 + lane] = pf_to_f16(d * static_cast<float>(src[b].qs[lane]));
}

__global__ void dequant_q4_k_to_f16_kernel(const BlockQ4K* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    size_t b = blockIdx.x * static_cast<size_t>(blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const BlockQ4K& blk = src[b];
    float d = pf_f16(blk.d), dmin = pf_f16(blk.dmin);
    uint16_t* out = dst + b * 256;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc1, m1, sc2, m2;
        pf_scale_min_k4(2 * c,     blk.scales, sc1, m1);
        pf_scale_min_k4(2 * c + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[c * 32 + lane];
        out[c * 64 + lane]      = pf_to_f16(d * sc1 * static_cast<float>(q & 0x0F) - dmin * m1);
        out[c * 64 + lane + 32] = pf_to_f16(d * sc2 * static_cast<float>(q >> 4)   - dmin * m2);
    }
}

__global__ void dequant_q5_k_to_f16_kernel(const BlockQ5K* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    size_t b = blockIdx.x * static_cast<size_t>(blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const BlockQ5K& blk = src[b];
    float d = pf_f16(blk.d), dmin = pf_f16(blk.dmin);
    uint8_t qh = blk.qh[lane];
    uint16_t* out = dst + b * 256;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc1, m1, sc2, m2;
        pf_scale_min_k4(2 * c,     blk.scales, sc1, m1);
        pf_scale_min_k4(2 * c + 1, blk.scales, sc2, m2);
        uint8_t q = blk.qs[c * 32 + lane];
        int v1 = (q & 0x0F) + (((qh >> (2 * c))     & 1) << 4);
        int v2 = (q >> 4)   + (((qh >> (2 * c + 1)) & 1) << 4);
        out[c * 64 + lane]      = pf_to_f16(d * sc1 * static_cast<float>(v1) - dmin * m1);
        out[c * 64 + lane + 32] = pf_to_f16(d * sc2 * static_cast<float>(v2) - dmin * m2);
    }
}

__global__ void dequant_q6_k_to_f16_kernel(const BlockQ6K* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    size_t b = blockIdx.x * static_cast<size_t>(blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const BlockQ6K& blk = src[b];
    float d = pf_f16(blk.d);
    int is = lane >> 4;
    uint16_t* out = dst + b * 256;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t*  sc = blk.scales + half * 8;
        uint8_t qhv = qh[lane];
        int q1 = ((ql[lane]      & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
        int q2 = ((ql[lane + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
        int q3 = ((ql[lane]      >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
        int q4 = ((ql[lane + 32] >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
        uint16_t* oh = out + half * 128;
        oh[lane]      = pf_to_f16(d * sc[is + 0] * q1);
        oh[lane + 32] = pf_to_f16(d * sc[is + 2] * q2);
        oh[lane + 64] = pf_to_f16(d * sc[is + 4] * q3);
        oh[lane + 96] = pf_to_f16(d * sc[is + 6] * q4);
    }
}

__global__ void dequant_iq4_xs_to_f16_kernel(const BlockIq4Xs* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    size_t b = blockIdx.x * static_cast<size_t>(blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const BlockIq4Xs& blk = src[b];
    float d = pf_f16(blk.d);
    int j = lane & 15;
    int ib_off = lane >> 4;
    uint16_t* out = dst + b * 256;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ib = k * 2 + ib_off;
        int ls = (((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
               | (((blk.scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
        float dl = d * static_cast<float>(ls);
        uint8_t q = blk.qs[ib * 16 + j];
        out[ib * 32 + j]      = pf_to_f16(dl * static_cast<float>(d_kIq4NlLutPf[q & 0x0F]));
        out[ib * 32 + j + 16] = pf_to_f16(dl * static_cast<float>(d_kIq4NlLutPf[q >> 4]));
    }
}

// ---------------------------------------------------------------------------
// Batched Prefill HC & Shared-Expert Helpers
// ---------------------------------------------------------------------------

__global__ void rms_norm_prefill_kernel(const float* __restrict__ R, const float* __restrict__ w, float* __restrict__ xn, int hc, int n_embd, float eps) {
    const int tok = blockIdx.y;
    const int c = blockIdx.x;
    const float* rc = R + (static_cast<size_t>(tok) * hc + c) * n_embd;
    const float* wc = w + static_cast<size_t>(c) * n_embd;
    float* oc = xn + (static_cast<size_t>(tok) * hc + c) * n_embd;
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) { float v = rc[i]; ss += v * v; }
    ss = pf_warp_sum(ss);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_sum[k];
        s_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) oc[i] = rc[i] * inv * wc[i];
}

__global__ void silu_scale_strided_kernel(float* d_di, int B, int stride, int n_lr, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / n_lr;
    int j = idx - t * n_lr;
    if (t < B) {
        float& v = d_di[static_cast<size_t>(t) * stride + j];
        v = pf_silu(v * scale);
    }
}

__global__ void hc_gate_mean_prefill_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int B, int hc, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / n_embd;
    int d = idx - t * n_embd;
    if (t >= B) return;
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(t) * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        size_t o = base + static_cast<size_t>(c) * n_embd + d;
        acc += xn[o] * pf_sigmoid(gate[o]);
    }
    mixed[static_cast<size_t>(t) * n_embd + d] = acc / static_cast<float>(hc);
}

__global__ void gr_write_prefill_kernel(float* __restrict__ R, const float* __restrict__ block_out, const float* __restrict__ di, int B, int di_stride, int hc_lr, int hc, int n_embd) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t hc_dim = static_cast<size_t>(hc) * n_embd;
    if (idx >= static_cast<size_t>(B) * hc_dim) return;
    size_t t = idx / hc_dim;
    size_t rem = idx - t * hc_dim;
    int c = static_cast<int>(rem / n_embd);
    int d = static_cast<int>(rem - static_cast<size_t>(c) * n_embd);
    float w = 2.0f * pf_sigmoid(di[t * di_stride + hc_lr + c] / static_cast<float>(hc));
    R[idx] += block_out[t * n_embd + d] * w;
}

__global__ void vec_add_sigmoid_dot_prefill_kernel(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ x, const float* __restrict__ w, int n_embd) {
    const int t = blockIdx.x;
    const float* xt = x + static_cast<size_t>(t) * n_embd;
    const float* st = src + static_cast<size_t>(t) * n_embd;
    float* dt = dst + static_cast<size_t>(t) * n_embd;
    __shared__ float s_dot[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) acc += xt[i] * w[i];
    acc = pf_warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s_dot[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += s_dot[k];
        s_dot[0] = pf_sigmoid(tot);
    }
    __syncthreads();
    float sc = s_dot[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dt[i] += st[i] * sc;
}

} // namespace

CudaBatchedGemm::~CudaBatchedGemm() {
    destroy();
}

bool CudaBatchedGemm::init(size_t max_w_elems, size_t max_x_elems) {
    destroy();
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
    cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
    cublas_handle_ = h;
    if (cudaMalloc(&d_W_fp16_, max_w_elems * sizeof(uint16_t)) != cudaSuccess) { destroy(); return false; }
    if (cudaMalloc(&d_X_fp16_, max_x_elems * sizeof(uint16_t)) != cudaSuccess) { destroy(); return false; }
    max_w_elems_ = max_w_elems;
    max_x_elems_ = max_x_elems;
    return true;
}

void CudaBatchedGemm::destroy() {
    if (d_W_fp16_) { cudaFree(d_W_fp16_); d_W_fp16_ = nullptr; }
    if (d_X_fp16_) { cudaFree(d_X_fp16_); d_X_fp16_ = nullptr; }
    if (cublas_handle_) { cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_)); cublas_handle_ = nullptr; }
    max_w_elems_ = 0;
    max_x_elems_ = 0;
}

__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        __half h;
        memcpy(&h, src + i, 2);
        dst[i] = __half2float(h);
    }
}

bool CudaBatchedGemm::dequant_to_fp16(
    GgmlType w_type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    uint16_t* d_W_fp16_dst,
    void* cuda_stream)
{
    const size_t w_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols);
    auto st = static_cast<cudaStream_t>(cuda_stream);
    const uint64_t bs = ggml_type_block_size(w_type);
    const uint64_t tsz = ggml_type_byte_size(w_type);
    const uint64_t row_bytes = (static_cast<uint64_t>(n_cols) / bs) * tsz;
    const uint8_t* d_W = static_cast<const uint8_t*>(d_W_base) + static_cast<uint64_t>(row_offset) * row_bytes;

    constexpr int kWarps = 8;
    switch (w_type) {
        case GgmlType::F32:
            f32_to_f16_kernel<<<(w_elems + 255) / 256, 256, 0, st>>>(reinterpret_cast<const float*>(d_W), d_W_fp16_dst, w_elems);
            return true;
        case GgmlType::BF16:
            bf16_to_f16_kernel<<<(w_elems + 255) / 256, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(d_W), d_W_fp16_dst, w_elems);
            return true;
        case GgmlType::Q8_0: {
            size_t nb = w_elems / 32;
            dequant_q8_0_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ8_0*>(d_W), d_W_fp16_dst, nb);
            return true;
        }
        case GgmlType::Q4_K: {
            size_t nb = w_elems / 256;
            dequant_q4_k_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ4K*>(d_W), d_W_fp16_dst, nb);
            return true;
        }
        case GgmlType::Q5_K: {
            size_t nb = w_elems / 256;
            dequant_q5_k_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ5K*>(d_W), d_W_fp16_dst, nb);
            return true;
        }
        case GgmlType::Q6_K: {
            size_t nb = w_elems / 256;
            dequant_q6_k_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ6K*>(d_W), d_W_fp16_dst, nb);
            return true;
        }
        case GgmlType::IQ4_XS: {
            size_t nb = w_elems / 256;
            dequant_iq4_xs_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockIq4Xs*>(d_W), d_W_fp16_dst, nb);
            return true;
        }
        default:
            return false;
    }
}

bool CudaBatchedGemm::gemm_fp16_w(
    const uint16_t* d_W_fp16,
    int n_rows,
    int n_cols,
    const float* d_X,
    float* d_Y,
    int B,
    void* cuda_stream,
    bool reuse_x_fp16)
{
    const size_t x_elems = static_cast<size_t>(B) * static_cast<size_t>(n_cols);
    const size_t y_elems = static_cast<size_t>(B) * static_cast<size_t>(n_rows);
    if (!cublas_handle_ || x_elems > max_x_elems_) return false;
    auto st = static_cast<cudaStream_t>(cuda_stream);

    if (!reuse_x_fp16) {
        f32_to_f16_kernel<<<(x_elems + 255) / 256, 256, 0, st>>>(d_X, d_X_fp16_, x_elems);
    }

    auto h = static_cast<cublasHandle_t>(cublas_handle_);
    if (last_stream_ != cuda_stream) {
        cublasSetStream(h, st);
        last_stream_ = cuda_stream;
    }

    // On consumer GeForce SM 8.9 Ada, CUBLAS_COMPUTE_16F runs at FULL 2x Tensor-Core rate!
    // Use CUBLAS_COMPUTE_16F for B >= 32 && y_elems <= 12.6M via a 24 MiB FP16 output scratch.
    constexpr size_t kMaxY16Elems = 1024ULL * 12288ULL;
    static uint16_t* d_Y_fp16 = nullptr;
    if (B >= 32 && y_elems <= kMaxY16Elems) {
        if (!d_Y_fp16) cudaMalloc(&d_Y_fp16, kMaxY16Elems * sizeof(uint16_t));
        if (d_Y_fp16) {
            const __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
            cublasStatus_t stat = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                n_rows, B, n_cols,
                &alpha_h,
                d_W_fp16, CUDA_R_16F, n_cols,
                d_X_fp16_, CUDA_R_16F, n_cols,
                &beta_h,
                d_Y_fp16, CUDA_R_16F, n_rows,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (stat == CUBLAS_STATUS_SUCCESS) {
                f16_to_f32_kernel<<<(y_elems + 255) / 256, 256, 0, st>>>(d_Y_fp16, d_Y, y_elems);
                return true;
            }
        }
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t stat = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n_rows, B, n_cols,
        &alpha,
        d_W_fp16, CUDA_R_16F, n_cols,
        d_X_fp16_, CUDA_R_16F, n_cols,
        &beta,
        d_Y, CUDA_R_32F, n_rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return stat == CUBLAS_STATUS_SUCCESS;
}

bool CudaBatchedGemm::gemm_any(
    GgmlType w_type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* d_X,
    float* d_Y,
    int B,
    void* cuda_stream,
    bool reuse_x_fp16)
{
    const size_t w_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols);
    if (!cublas_handle_ || w_elems > max_w_elems_) return false;
    if (!dequant_to_fp16(w_type, d_W_base, row_offset, n_rows, n_cols, d_W_fp16_, cuda_stream)) return false;
    return gemm_fp16_w(d_W_fp16_, n_rows, n_cols, d_X, d_Y, B, cuda_stream, reuse_x_fp16);
}

__global__ void silu_mul_split_gu_kernel(const float* __restrict__ gu, float* __restrict__ out, int B, int n_ff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * n_ff;
    if (idx >= total) return;
    int t = idx / n_ff;
    int f = idx % n_ff;
    const float* row = gu + static_cast<size_t>(t) * (2 * n_ff);
    float g = row[f];
    float u = row[n_ff + f];
    out[idx] = (g / (1.0f + __expf(-g))) * u;
}

__global__ void silu_mul_split_gu_f16_kernel(const uint16_t* __restrict__ gu, float* __restrict__ out, int B, int n_ff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * n_ff;
    if (idx >= total) return;
    int t = idx / n_ff;
    int f = idx % n_ff;
    const uint16_t* row = gu + static_cast<size_t>(t) * (2 * n_ff);
    __half hg, hu;
    memcpy(&hg, row + f, 2);
    memcpy(&hu, row + n_ff + f, 2);
    float g = __half2float(hg);
    float u = __half2float(hu);
    out[idx] = (g / (1.0f + __expf(-g))) * u;
}

bool CudaBatchedGemm::gemm_gate_up_silu(
    GgmlType t_gate, const void* d_W_gate,
    GgmlType t_up,   const void* d_W_up,
    int n_ff, int n_cols,
    const float* d_X,
    float* d_H,
    float* d_gu_tmp,
    int B,
    void* cuda_stream)
{
    if (!cublas_handle_ || B <= 0) return false;
    const size_t half_elems = static_cast<size_t>(n_ff) * static_cast<size_t>(n_cols);
    const size_t x_elems    = static_cast<size_t>(B) * static_cast<size_t>(n_cols);
    if (2 * half_elems > max_w_elems_ || x_elems > max_x_elems_) return false;
    auto st = static_cast<cudaStream_t>(cuda_stream);
    constexpr int kWarps = 8;

    auto deq_into = [&](GgmlType wt, const void* d_W, uint16_t* dst) -> bool {
        switch (wt) {
            case GgmlType::IQ4_XS: {
                size_t nb = half_elems / 256;
                dequant_iq4_xs_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockIq4Xs*>(d_W), dst, nb);
                return true;
            }
            case GgmlType::Q4_K: {
                size_t nb = half_elems / 256;
                dequant_q4_k_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ4K*>(d_W), dst, nb);
                return true;
            }
            case GgmlType::Q5_K: {
                size_t nb = half_elems / 256;
                dequant_q5_k_to_f16_kernel<<<(nb + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(reinterpret_cast<const BlockQ5K*>(d_W), dst, nb);
                return true;
            }
            case GgmlType::Q8_0: {
                size_t nb = half_elems / 32;
                dequant_q8_0_to_f16_kernel<<<(nb + 7) / 8, 256, 0, st>>>(reinterpret_cast<const BlockQ8_0*>(d_W), dst, nb);
                return true;
            }
            default: return false;
        }
    };

    if (!deq_into(t_gate, d_W_gate, d_W_fp16_)) return false;
    if (!deq_into(t_up,   d_W_up,   d_W_fp16_ + half_elems)) return false;
    f32_to_f16_kernel<<<(x_elems + 255) / 256, 256, 0, st>>>(d_X, d_X_fp16_, x_elems);

    auto h = static_cast<cublasHandle_t>(cublas_handle_);
    if (last_stream_ != cuda_stream) {
        cublasSetStream(h, st);
        last_stream_ = cuda_stream;
    }
    int total = B * n_ff;
    // Fast CUBLAS_COMPUTE_16F path for MoE gate+up (2x Tensor-Core rate on GeForce SM 8.9!)
    if (B >= 32) {
        const __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
        uint16_t* d_gu_f16 = reinterpret_cast<uint16_t*>(d_gu_tmp);
        cublasStatus_t stat = cublasGemmEx(
            h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            2 * n_ff, B, n_cols,
            &alpha_h,
            d_W_fp16_, CUDA_R_16F, n_cols,
            d_X_fp16_, CUDA_R_16F, n_cols,
            &beta_h,
            d_gu_f16, CUDA_R_16F, 2 * n_ff,
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (stat == CUBLAS_STATUS_SUCCESS) {
            silu_mul_split_gu_f16_kernel<<<(total + 255) / 256, 256, 0, st>>>(d_gu_f16, d_H, B, n_ff);
            return true;
        }
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t stat = cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        2 * n_ff, B, n_cols,
        &alpha,
        d_W_fp16_, CUDA_R_16F, n_cols,
        d_X_fp16_, CUDA_R_16F, n_cols,
        &beta,
        d_gu_tmp, CUDA_R_32F, 2 * n_ff,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (stat != CUBLAS_STATUS_SUCCESS) return false;
    silu_mul_split_gu_kernel<<<(total + 255) / 256, 256, 0, st>>>(d_gu_tmp, d_H, B, n_ff);
    return true;
}

void cuda_rms_norm_prefill(const float* d_R, const float* d_w, float* d_xn, int B, int hc, int n_embd, float eps, void* stream) {
    dim3 grid(hc, B);
    rms_norm_prefill_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_R, d_w, d_xn, hc, n_embd, eps);
}

void cuda_silu_scale_strided(float* d_di, int B, int stride, int n_lr, float scale, void* stream) {
    int total = B * n_lr;
    silu_scale_strided_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_di, B, stride, n_lr, scale);
}

void cuda_hc_gate_mean_prefill(const float* d_xn, const float* d_gate, float* d_mixed, int B, int hc, int n_embd, void* stream) {
    int total = B * n_embd;
    hc_gate_mean_prefill_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_xn, d_gate, d_mixed, B, hc, n_embd);
}

void cuda_gr_write_prefill(float* d_R, const float* d_block_out, const float* d_di, int B, int di_stride, int hc_lr, int hc, int n_embd, void* stream) {
    size_t total = static_cast<size_t>(B) * hc * n_embd;
    gr_write_prefill_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_R, d_block_out, d_di, B, di_stride, hc_lr, hc, n_embd);
}

void cuda_vec_add_sigmoid_dot_prefill(float* d_dst, const float* d_src, const float* d_x, const float* d_w, int B, int n_embd, void* stream) {
    vec_add_sigmoid_dot_prefill_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, d_x, d_w, n_embd);
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, const int* __restrict__ idx, float* __restrict__ dst, int cnt, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cnt || c >= cols) return;
    dst[static_cast<size_t>(r) * cols + c] = src[static_cast<size_t>(idx[r]) * cols + c];
}

__global__ void scatter_add_rows_f32_kernel(const float* __restrict__ src, const int* __restrict__ idx, const float* __restrict__ weights, float* __restrict__ dst, int cnt, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cnt || c >= cols) return;
    // All idx[0..cnt-1] for a single expert are distinct token positions in [0..B-1], so no atomicAdd needed!
    dst[static_cast<size_t>(idx[r]) * cols + c] += weights[r] * src[static_cast<size_t>(r) * cols + c];
}

void cuda_gather_rows_f32(const float* d_src, const int* d_idx, float* d_dst, int cnt, int cols, void* stream) {
    if (cnt <= 0) return;
    dim3 grid((cols + 255) / 256, cnt);
    gather_rows_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_idx, d_dst, cnt, cols);
}

void cuda_scatter_add_rows_f32(const float* d_src, const int* d_idx, const float* d_weights, float* d_dst, int cnt, int cols, void* stream) {
    if (cnt <= 0) return;
    dim3 grid((cols + 255) / 256, cnt);
    scatter_add_rows_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_idx, d_weights, d_dst, cnt, cols);
}

// ---------------------------------------------------------------------------
// Chunked GDN & QSA Prefill Kernels (eliminates 60,000+ per-token WDDM launches!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float pf_softplus(float x) { return (x > 20.0f) ? x : log1pf(__expf(x)); }
__device__ __forceinline__ float pf_f16_to_f32(uint16_t bits) { __half h; memcpy(&h, &bits, 2); return __half2float(h); }
__device__ __forceinline__ uint16_t pf_f32_to_f16(float v) { __half h = __float2half(v); uint16_t bits; memcpy(&bits, &h, 2); return bits; }

__global__ void gdn_conv_silu_prefill_kernel(
    float* __restrict__ conv_state, // [(d_conv-1), channels]
    const float* __restrict__ qkvz, // [B, 12288]
    const float* __restrict__ kw,   // [channels, d_conv]
    float* __restrict__ h_out,      // [B, channels]
    int B, int channels, int d_conv)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* krow = kw + static_cast<size_t>(c) * d_conv;
    const float k0 = krow[0], k1 = krow[1], k2 = krow[2], k3 = krow[3];
    float s0 = conv_state[0 * channels + c];
    float s1 = conv_state[1 * channels + c];
    float s2 = conv_state[2 * channels + c];

    for (int t = 0; t < B; ++t) {
        float x = qkvz[static_cast<size_t>(t) * 12288 + c];
        float acc = s0 * k0 + s1 * k1 + s2 * k2 + x * k3;
        h_out[static_cast<size_t>(t) * channels + c] = pf_silu(acc);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * channels + c] = s0;
    conv_state[1 * channels + c] = s1;
    conv_state[2 * channels + c] = s2;
}

__global__ void gdn_l2_norm_qk_prefill_kernel(float* __restrict__ h, int B, int conv_c, int h_k, int S, float eps) {
    const int head = blockIdx.x; // 0 .. 2*h_k - 1
    const int t    = blockIdx.y; // 0 .. B - 1
    const int tid  = threadIdx.x; // 0 .. 127
    if (t >= B) return;
    float* ptr = h + static_cast<size_t>(t) * conv_c + static_cast<size_t>(head) * S;
    float v = ptr[tid];
    float ss = pf_warp_sum(v * v);
    __shared__ float s_sum[4];
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        // Must match gdn_l2_norm_qk_kernel (decode/verify): Q heads carry an extra 1/sqrt(S). It does not cancel in the
        // later per-head RMSNorm, whose eps is comparable to the mean square of the raw GDN output.
        float inv = rsqrtf(tot + eps);
        if (head < h_k) inv *= rsqrtf(static_cast<float>(S));
        s_sum[0] = inv;
    }
    __syncthreads();
    ptr[tid] = v * s_sum[0];
}

// ---------------------------------------------------------------------------
// Blocked GDN recurrence. Exact FP32 reformulation of the per-token loop
//     S = dec_t*S;  delta_t = beta_t*(v_t - S^T k_t);  S += k_t delta_t^T;  o_t = S^T q_t
// that makes one pass over S per kGdnBlk tokens instead of two per token. With D_t = dec_1..dec_t and w_i = delta_i
// decayed to the current token:
//     S_{t-1}^T k_t (decayed) = D_t*(S_0^T k_t) + sum_{i<t}  (k_t.k_i) w_i
//     o_t                     = D_t*(S_0^T q_t) + sum_{i<=t} (q_t.k_i) w_i
//     S_end                   = D*S_0 + sum_i k_i w_i^T
// The k.k and q.k products do not depend on the state column, so the gram kernel computes them once per key head.
// ---------------------------------------------------------------------------
constexpr int kGdnBlk = 16;

__global__ void gdn_block_gram_kernel(
    const float* __restrict__ h_all, // [B, conv_c], q and k already L2-normalized
    float2* __restrict__ G,          // [n_blk, h_k, kGdnBlk, kGdnBlk]: (k_t.k_i, q_t.k_i) for i <= t
    int B, int conv_c, int h_k)
{
    constexpr int C = kGdnBlk, S = 128;
    const int kh = blockIdx.x, blk = blockIdx.y;
    const int t = threadIdx.x / C, i = threadIdx.x % C;
    const int tt = blk * C + t, ti = blk * C + i;
    float kk = 0.0f, qk = 0.0f;
    if (tt < B && i <= t) {
        const float* kt = h_all + static_cast<size_t>(tt) * conv_c + (h_k + kh) * S;
        const float* qt = h_all + static_cast<size_t>(tt) * conv_c + kh * S;
        const float* ki = h_all + static_cast<size_t>(ti) * conv_c + (h_k + kh) * S;
        #pragma unroll 8
        for (int d = 0; d < S; ++d) {
            const float x = ki[d];
            kk += kt[d] * x;
            qk += qt[d] * x;
        }
    }
    G[(static_cast<size_t>(blk) * h_k + kh) * (C * C) + t * C + i] = make_float2(kk, qk);
}

// One block per value head, one thread per state column (columns are independent given q, k and the gram matrices).
// Each pass over S applies the previous token block's rank-16 update and takes the dots for the current one.
__global__ void gdn_blocked_prefill_kernel(
    float* __restrict__ state,       // [h_v, 128, 128]
    const float* __restrict__ h_all, // [B, conv_c]
    const float* __restrict__ ba,    // [B, 64]
    const float2* __restrict__ G,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ o_raw,       // [B, h_v * 128]
    int B, int conv_c, int h_k, int h_v)
{
    constexpr int C = kGdnBlk, V = C / 4, S = 128;
    const int vh = blockIdx.x;
    const int j  = threadIdx.x; // 0..127
    const int kh = vh % h_k;
    __shared__ float4 s_K[2][S * V]; // k of the current and previous token block, [d][t]
    __shared__ float4 s_Q[S * V];
    float* sQ = reinterpret_cast<float*>(s_Q);

    const float a_val  = ssm_a[vh];
    const float dt_val = dt_bias[vh];
    float* st = state + static_cast<size_t>(vh) * S * S + j;

    float w[C];
    #pragma unroll
    for (int t = 0; t < C; ++t) w[t] = 0.0f;
    float D = 1.0f;
    int cur = 0;

    for (int t0 = 0; t0 < B; t0 += C, cur ^= 1) {
        const int n = min(C, B - t0);
        float* sK = reinterpret_cast<float*>(s_K[cur]);
        __syncthreads();
        for (int t = 0; t < C; ++t) {
            const float* ht = h_all + static_cast<size_t>(t0 + t) * conv_c;
            sQ[j * C + t] = t < n ? ht[kh * S + j] : 0.0f;
            sK[j * C + t] = t < n ? ht[(h_k + kh) * S + j] : 0.0f;
        }
        __syncthreads();

        float sk[C], so[C];
        #pragma unroll
        for (int t = 0; t < C; ++t) sk[t] = so[t] = 0.0f;
        const bool apply_prev = t0 > 0;
        #pragma unroll 8
        for (int i = 0; i < S; ++i) {
            float s = st[i * S];
            if (apply_prev) {
                s *= D;
                #pragma unroll
                for (int q = 0; q < V; ++q) {
                    const float4 p = s_K[cur ^ 1][i * V + q];
                    s += w[q * 4] * p.x + w[q * 4 + 1] * p.y + w[q * 4 + 2] * p.z + w[q * 4 + 3] * p.w;
                }
                st[i * S] = s;
            }
            #pragma unroll
            for (int q = 0; q < V; ++q) {
                const float4 k4 = s_K[cur][i * V + q];
                const float4 q4 = s_Q[i * V + q];
                sk[q * 4] += s * k4.x; sk[q * 4 + 1] += s * k4.y; sk[q * 4 + 2] += s * k4.z; sk[q * 4 + 3] += s * k4.w;
                so[q * 4] += s * q4.x; so[q * 4 + 1] += s * q4.y; so[q * 4 + 2] += s * q4.z; so[q * 4 + 3] += s * q4.w;
            }
        }

        const float2* g = G + (static_cast<size_t>(t0 / C) * h_k + kh) * (C * C);
        D = 1.0f;
        #pragma unroll
        for (int t = 0; t < C; ++t) {
            w[t] = 0.0f;
            if (t < n) {
                const float* bt  = ba + static_cast<size_t>(t0 + t) * 64;
                const float beta = pf_sigmoid(bt[vh]);
                const float dec  = __expf(a_val * pf_softplus(bt[32 + vh] + dt_val));
                const float v    = h_all[static_cast<size_t>(t0 + t) * conv_c + static_cast<size_t>(2 * h_k + vh) * S + j];
                D *= dec;
                float a = D * sk[t], o = D * so[t];
                #pragma unroll
                for (int i = 0; i < t; ++i) {
                    const float2 e = g[t * C + i];
                    w[i] *= dec;
                    a += e.x * w[i];
                    o += e.y * w[i];
                }
                w[t] = (v - a) * beta;
                o += g[t * C + t].y * w[t];
                o_raw[static_cast<size_t>(t0 + t) * (h_v * S) + static_cast<size_t>(vh) * S + j] = o;
            }
        }
    }

    #pragma unroll 8
    for (int i = 0; i < S; ++i) {
        float s = st[i * S] * D;
        #pragma unroll
        for (int q = 0; q < V; ++q) {
            const float4 p = s_K[cur ^ 1][i * V + q];
            s += w[q * 4] * p.x + w[q * 4 + 1] * p.y + w[q * 4 + 2] * p.z + w[q * 4 + 3] * p.w;
        }
        st[i * S] = s;
    }
}

__global__ void gdn_rms_sigmoid_prefill_kernel(
    float* __restrict__ o_all,
    const float* __restrict__ qkvz,
    const float* __restrict__ ssm_norm,
    int B, int conv_c, int h_v, int S, float eps)
{
    const int vh = blockIdx.x;
    const int t  = blockIdx.y;
    const int j  = threadIdx.x; // 0..127
    if (t >= B) return;
    float* op = o_all + static_cast<size_t>(t) * (h_v * S) + static_cast<size_t>(vh) * S;
    const float* zp = qkvz + static_cast<size_t>(t) * 12288 + conv_c + static_cast<size_t>(vh) * S;

    float oj = op[j];
    float ss = pf_warp_sum(oj * oj);
    __shared__ float s_rms[4];
    if ((j & 31) == 0) s_rms[j >> 5] = ss;
    __syncthreads();
    if (j == 0) {
        float tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = rsqrtf(tot / static_cast<float>(S) + eps);
    }
    __syncthreads();
    op[j] = oj * s_rms[0] * ssm_norm[j] * pf_sigmoid(zp[j]);
}

// ---------------------------------------------------------------------------
// Chunked-WY Parallel-Scan GDN Prefill (C = 64, Tensor-Core batched GEMMs!)
// Replaces 1,024 sequential token steps with 16 parallel chunks + 4 batched Tensor-Core GEMMs!
// ---------------------------------------------------------------------------

__global__ void gdn_wy_prep_kernel(
    const float* __restrict__ h_all,   // [B, conv_c]
    const float* __restrict__ ba,      // [B, 64]
    const float* __restrict__ ssm_a,   // [32]
    const float* __restrict__ dt_bias, // [32]
    uint16_t* __restrict__ W_fp16,     // [n_chunks, h_v, 64, 128]
    float*    __restrict__ U_fp32,     // [n_chunks, h_v, 64, 128]
    uint16_t* __restrict__ Qdec_fp16,  // [n_chunks, h_v, 64, 128]
    uint16_t* __restrict__ Kdec_fp16,  // [n_chunks, h_v, 64, 128]
    uint16_t* __restrict__ M_fp16,     // [n_chunks, h_v, 64, 64]
    float*    __restrict__ chunk_dec,  // [n_chunks, h_v]
    int B, int n_chunks, int conv_c, int h_k, int h_v)
{
    constexpr int C = 64;
    constexpr int S = 128;
    const int vh = blockIdx.x; // 0..31
    const int c  = blockIdx.y; // 0..n_chunks-1
    const int t  = threadIdx.x; // 0..63
    const int kh = vh % h_k;
    const int t_base = c * C;
    const int t_len  = min(C, B - t_base);
    const bool valid = (t < t_len);

    __shared__ float s_gamma[64];
    __shared__ float s_beta[64];
    __shared__ float s_T[64 * 64]; // 16 KiB: first holds A = strict_lower(beta * exp(g_i-g_j) * K_i.K_j), then T = (I+A)^{-1}
    __shared__ float s_M[64 * 64]; // 16 KiB: causal lower-tri exp(g_i-g_j) * Q_i.K_j

    const float a_val  = ssm_a[vh];
    const float dt_val = dt_bias[vh];

    // 1. Load per-token log-decay g_t and beta_t, then prefix-sum Gamma_t
    float g_t = 0.0f;
    float b_t = 0.0f;
    if (valid) {
        const float* bt = ba + static_cast<size_t>(t_base + t) * 64;
        b_t = pf_sigmoid(bt[vh]);
        g_t = a_val * pf_softplus(bt[32 + vh] + dt_val);
    }
    s_gamma[t] = g_t;
    s_beta[t]  = b_t;
    __syncthreads();
    if (t == 0) {
        float run = 0.0f;
        for (int i = 0; i < C; ++i) {
            run += s_gamma[i];
            s_gamma[i] = run;
        }
        chunk_dec[static_cast<size_t>(c) * h_v + vh] = __expf(s_gamma[t_len - 1]);
    }
    __syncthreads();

    const float g_i   = s_gamma[t];
    const float g_end = s_gamma[t_len - 1];
    const float b_i   = s_beta[t];

    const float* qi_ptr = valid ? (h_all + static_cast<size_t>(t_base + t) * conv_c + static_cast<size_t>(kh) * S) : nullptr;
    const float* ki_ptr = valid ? (h_all + static_cast<size_t>(t_base + t) * conv_c + static_cast<size_t>(h_k + kh) * S) : nullptr;

    // 2. Compute strictly lower-triangular A[t, j] (j < t) and lower-triangular M[t, j] (j <= t)
    for (int j = 0; j < C; ++j) {
        if (valid && j < t_len && j <= t) {
            const float* kj_ptr = h_all + static_cast<size_t>(t_base + j) * conv_c + static_cast<size_t>(h_k + kh) * S;
            float dot_kk = 0.0f, dot_qk = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < S; ++d) {
                float kjd = kj_ptr[d];
                dot_qk += qi_ptr[d] * kjd;
                if (j < t) dot_kk += ki_ptr[d] * kjd;
            }
            float dec_ij = __expf(g_i - s_gamma[j]);
            s_M[t * C + j] = dec_ij * dot_qk;
            s_T[t * C + j] = (j < t) ? (b_i * dec_ij * dot_kk) : 0.0f;
        } else {
            s_M[t * C + j] = 0.0f;
            s_T[t * C + j] = 0.0f;
        }
    }
    __syncthreads();

    // 3. Exact FP32 forward substitution: T = (I + A)^{-1} (unit lower-triangular)
    //    For each column j < t: T[t, j] = -A[t, j] - sum_{k=j+1}^{t-1} A[t, k] * T[k, j]
    //    Compute row-by-row i = 1..t_len-1 with all 64 threads updating columns j < i in parallel!
    if (t < C) s_T[t * C + t] = 1.0f;
    __syncthreads();
    for (int i = 1; i < t_len; ++i) {
        float my_val = 0.0f;
        if (t < i) {
            my_val = -s_T[i * C + t]; // -A[i, t]
            for (int k = t + 1; k < i; ++k) {
                my_val -= s_T[i * C + k] * s_T[k * C + t];
            }
        }
        __syncthreads();
        if (t < i) s_T[i * C + t] = my_val;
        __syncthreads();
    }

    // 4. Write M_fp16[c, vh, 64, 64]
    const size_t base_m = (static_cast<size_t>(c) * h_v + vh) * (C * C);
    for (int j = 0; j < C; ++j) {
        M_fp16[base_m + t * C + j] = pf_f32_to_f16(s_M[t * C + j]);
    }

    // 5. Write Qdec_fp16, Kdec_fp16, W_fp16 = T * (beta * e^Gamma * K), U_fp32 = T * (beta * V)
    const size_t base_cs = (static_cast<size_t>(c) * h_v + vh) * (C * S);
    const float e_gi   = valid ? __expf(g_i) : 0.0f;
    const float e_gend = valid ? __expf(g_end - g_i) : 0.0f;
    for (int d = 0; d < S; ++d) {
        Qdec_fp16[base_cs + t * S + d] = pf_f32_to_f16(valid ? (qi_ptr[d] * e_gi) : 0.0f);
        Kdec_fp16[base_cs + t * S + d] = pf_f32_to_f16(valid ? (ki_ptr[d] * e_gend) : 0.0f);

        float w_val = 0.0f, u_val = 0.0f;
        if (valid) {
            for (int j = 0; j <= t; ++j) {
                float tij = s_T[t * C + j];
                float bj  = s_beta[j];
                const float* hj = h_all + static_cast<size_t>(t_base + j) * conv_c;
                w_val += tij * (bj * __expf(s_gamma[j])) * hj[static_cast<size_t>(h_k + kh) * S + d];
                u_val += tij * bj * hj[static_cast<size_t>(2 * h_k + vh) * S + d];
            }
        }
        W_fp16[base_cs + t * S + d] = pf_f32_to_f16(w_val);
        U_fp32[base_cs + t * S + d] = u_val;
    }
}

__global__ void gdn_wy_scale_state_kernel(float* __restrict__ S_all, const float* __restrict__ dec_vh, int h_v) {
    const int vh = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 128 * 128) {
        S_all[static_cast<size_t>(vh) * (128 * 128) + idx] *= dec_vh[vh];
    }
}

__global__ void gdn_wy_scatter_o_kernel(
    const float* __restrict__ O_chunk, // [h_v, 64, 128]
    float* __restrict__ o_all,         // [B, h_v * 128]
    int t_base, int t_len, int h_v)
{
    const int vh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x; // 0..127
    if (t >= t_len) return;
    o_all[static_cast<size_t>(t_base + t) * (h_v * 128) + static_cast<size_t>(vh) * 128 + d] =
        O_chunk[(static_cast<size_t>(vh) * 64 + t) * 128 + d];
}

void cuda_gdn_prefill_chunk(
    float* d_conv_state, float* d_ssm_state,
    const float* d_qkvz, const float* d_ba,
    const float* d_conv_w, const float* d_ssm_a, const float* d_dt_bias, const float* d_ssm_norm,
    float* d_h_gdn_buf, float* d_o_out,
    int B, int conv_c, int conv_k, int h_k, int h_v, int S, float eps, void* stream,
    void* cublas_handle)
{
    auto st = static_cast<cudaStream_t>(stream);
    gdn_conv_silu_prefill_kernel<<<(conv_c + 255) / 256, 256, 0, st>>>(d_conv_state, d_qkvz, d_conv_w, d_h_gdn_buf, B, conv_c, conv_k);
    dim3 g_l2(2 * h_k, B);
    gdn_l2_norm_qk_prefill_kernel<<<g_l2, S, 0, st>>>(d_h_gdn_buf, B, conv_c, h_k, S, eps);

    // Use Chunked-WY Tensor-Core parallel scan for B >= 64 when cuBLAS is available!
    if (cublas_handle && B >= 64 && S == 128 && B <= 1024) {
        constexpr int C = 64;
        const int n_chunks = (B + C - 1) / C;
        constexpr int kMaxChunks = 16; // B <= 1024
        static uint16_t* d_W_fp16    = nullptr;
        static float*    d_U_fp32    = nullptr;
        static uint16_t* d_Qdec_fp16 = nullptr;
        static uint16_t* d_Kdec_fp16 = nullptr;
        static uint16_t* d_M_fp16    = nullptr;
        static float*    d_chunk_dec = nullptr;
        static uint16_t* d_S_fp16    = nullptr;
        static uint16_t* d_Ut_fp16   = nullptr;
        static float*    d_O_chunk   = nullptr;
        if (!d_W_fp16) {
            const size_t cs = static_cast<size_t>(kMaxChunks) * 32ULL * C * 128ULL;
            cudaMalloc(&d_W_fp16,    cs * sizeof(uint16_t));
            cudaMalloc(&d_U_fp32,    cs * sizeof(float));
            cudaMalloc(&d_Qdec_fp16, cs * sizeof(uint16_t));
            cudaMalloc(&d_Kdec_fp16, cs * sizeof(uint16_t));
            cudaMalloc(&d_M_fp16,    static_cast<size_t>(kMaxChunks) * 32ULL * C * C * sizeof(uint16_t));
            cudaMalloc(&d_chunk_dec, static_cast<size_t>(kMaxChunks) * 32ULL * sizeof(float));
            cudaMalloc(&d_S_fp16,    32ULL * 128ULL * 128ULL * sizeof(uint16_t));
            cudaMalloc(&d_Ut_fp16,   32ULL * C * 128ULL * sizeof(uint16_t));
            cudaMalloc(&d_O_chunk,   32ULL * C * 128ULL * sizeof(float));
        }

        dim3 g_prep(h_v, n_chunks);
        gdn_wy_prep_kernel<<<g_prep, C, 0, st>>>(
            d_h_gdn_buf, d_ba, d_ssm_a, d_dt_bias,
            d_W_fp16, d_U_fp32, d_Qdec_fp16, d_Kdec_fp16, d_M_fp16, d_chunk_dec,
            B, n_chunks, conv_c, h_k, h_v);

        auto h = static_cast<cublasHandle_t>(cublas_handle);
        cublasSetStream(h, st);
        const float one = 1.0f, neg_one = -1.0f, zero = 0.0f;
        const long long stride_cs = C * 128;
        const long long stride_ss = 128 * 128;
        const long long stride_cc = C * C;

        for (int c = 0; c < n_chunks; ++c) {
            const size_t off_cs = static_cast<size_t>(c) * h_v * stride_cs;
            const size_t off_cc = static_cast<size_t>(c) * h_v * stride_cc;
            const int t_base = c * C;
            const int t_len  = (t_base + C <= B) ? C : (B - t_base);

            // S_fp16 = fp16(S_prev)
            f32_to_f16_kernel<<<(32 * 128 * 128 + 255) / 256, 256, 0, st>>>(d_ssm_state, d_S_fp16, 32 * 128 * 128);

            // 1. U_tilde[64, 128] = U[c] - W[c] * S_prev (in col-major: U_cm[128,64] = -S_cm[128,128]*W_cm[128,64] + U_cm)
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N,
                128, C, 128,
                &neg_one,
                d_S_fp16, CUDA_R_16F, 128, stride_ss,
                d_W_fp16 + off_cs, CUDA_R_16F, 128, stride_cs,
                &one,
                d_U_fp32 + off_cs, CUDA_R_32F, 128, stride_cs,
                h_v, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // 2. O_chunk[64, 128] = Q_dec[c] * S_prev (col-major: O_cm[128,64] = S_cm[128,128] * Q_cm[128,64])
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N,
                128, C, 128,
                &one,
                d_S_fp16, CUDA_R_16F, 128, stride_ss,
                d_Qdec_fp16 + off_cs, CUDA_R_16F, 128, stride_cs,
                &zero,
                d_O_chunk, CUDA_R_32F, 128, stride_cs,
                h_v, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // Ut_fp16 = fp16(U_tilde)
            f32_to_f16_kernel<<<(32 * C * 128 + 255) / 256, 256, 0, st>>>(d_U_fp32 + off_cs, d_Ut_fp16, 32 * C * 128);

            // 3. O_chunk[64, 128] += M[c] * U_tilde (col-major: O_cm[128,64] += Ut_cm[128,64] * M_cm[64,64])
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N,
                128, C, C,
                &one,
                d_Ut_fp16, CUDA_R_16F, 128, stride_cs,
                d_M_fp16 + off_cc, CUDA_R_16F, C, stride_cc,
                &one,
                d_O_chunk, CUDA_R_32F, 128, stride_cs,
                h_v, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // Scatter O_chunk -> o_all[t_base..t_base+t_len-1]
            dim3 g_sc(h_v, t_len);
            gdn_wy_scatter_o_kernel<<<g_sc, 128, 0, st>>>(d_O_chunk, d_o_out, t_base, t_len, h_v);

            // 4. S_next = chunk_dec * S_prev + K_dec[c]^T * U_tilde
            //    In col-major: S_cm[128,128] += Ut_cm[128,64] * (Kdec_cm[128,64])^T
            dim3 g_dec((128 * 128 + 255) / 256, h_v);
            gdn_wy_scale_state_kernel<<<g_dec, 256, 0, st>>>(d_ssm_state, d_chunk_dec + static_cast<size_t>(c) * h_v, h_v);
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_T,
                128, 128, C,
                &one,
                d_Ut_fp16, CUDA_R_16F, 128, stride_cs,
                d_Kdec_fp16 + off_cs, CUDA_R_16F, 128, stride_cs,
                &one,
                d_ssm_state, CUDA_R_32F, 128, stride_ss,
                h_v, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        static float2* d_gram = nullptr;
        static int gram_blks = 0;
        const int n_blk = (B + kGdnBlk - 1) / kGdnBlk;
        if (n_blk > gram_blks) {
            if (d_gram) { cudaStreamSynchronize(st); cudaFree(d_gram); }
            gram_blks = n_blk < 64 ? 64 : n_blk; // 64 blocks = 1024 tokens = 2 MiB
            cudaMalloc(&d_gram, static_cast<size_t>(gram_blks) * h_k * kGdnBlk * kGdnBlk * sizeof(float2));
        }
        dim3 g_gram(h_k, n_blk);
        gdn_block_gram_kernel<<<g_gram, kGdnBlk * kGdnBlk, 0, st>>>(d_h_gdn_buf, d_gram, B, conv_c, h_k);
        gdn_blocked_prefill_kernel<<<h_v, S, 0, st>>>(d_ssm_state, d_h_gdn_buf, d_ba, d_gram, d_ssm_a, d_dt_bias, d_o_out, B, conv_c, h_k, h_v);
    }

    dim3 g_norm(h_v, B);
    gdn_rms_sigmoid_prefill_kernel<<<g_norm, S, 0, st>>>(d_o_out, d_qkvz, d_ssm_norm, B, conv_c, h_v, S, eps);
}

__global__ void qsa_prep_kv_prefill_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int base_pos, int B, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= B) return;
    const int pos = base_pos + t;
    const float* src_k = k_in + (static_cast<size_t>(t) * n_head_kv + h) * head_dim;
    const float* src_v = v_in + (static_cast<size_t>(t) * n_head_kv + h) * head_dim;

    __shared__ float s_k[256];
    __shared__ float s_rms[8];
    float v = src_k[d];
    float ss = pf_warp_sum(v * v);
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
    k_cache[dst] = pf_f32_to_f16(out_k);
    v_cache[dst] = pf_f32_to_f16(src_v[d]);
}

// Fast 8-warp GQA-shared tiled causal attention:
// 1 block per (kv_head, token t), 256 threads = 8 warps (1 warp per Q head sharing kv_head!).
// All 8 Q heads share K & V loaded once into shared memory (4 KV tokens/tile) -> 8x less GDDR6 traffic & 8x fewer barriers!
__global__ void qsa_prep_q_and_attend_prefill_kernel(
    const float* __restrict__ qg,
    const float* __restrict__ q_norm,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    int base_pos, int B, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps)
{
    const int kvh = blockIdx.x;        // 0..n_head_kv-1 (0..1)
    const int t   = blockIdx.y;        // 0..B-1
    if (t >= B) return;
    const int tid  = threadIdx.x;      // 0..255
    const int warp = tid >> 5;         // 0..7 (GQA group index!)
    const int lane = tid & 31;         // 0..31
    const int group = n_head / n_head_kv; // 8
    const int h = kvh * group + warp;
    const int pos = base_pos + t;
    const int n_kv = pos + 1;

    const float* src_q = qg + (static_cast<size_t>(t) * n_head + h) * (2 * head_dim);
    const float* src_g = src_q + head_dim;

    // 1. Load 8 elements per lane (256 dims total) in registers & compute per-head RMSNorm via warp_sum (ZERO __syncthreads!)
    float q_reg[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        float v = src_q[d];
        q_reg[k] = v;
        ss += v * v;
    }
    ss = pf_warp_sum(ss);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / static_cast<float>(head_dim) + eps);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        q_reg[k] = q_reg[k] * inv_rms * q_norm[d];
    }

    // 2. Apply RoPE to dims 0..63 (k=0 -> d=0..31 = pair, k=1 -> d=32..63 = pair+half, SAME lane holds BOTH!)
    if (rope_dim == 64) {
        float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / 64.0f);
        float ang = static_cast<float>(pos) * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = q_reg[0], x1 = q_reg[1];
        q_reg[0] = x0 * cs - x1 * sn;
        q_reg[1] = x0 * sn + x1 * cs;
    }

    // 3. Tiled FlashAttention over KV cache (4 KV tokens per shared-mem tile, shared by all 8 Q warps!)
    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const size_t stride = static_cast<size_t>(n_head_kv) * head_dim;
    for (int kv_base = 0; kv_base < n_kv; kv_base += 4) {
        const int n_tile = min(4, n_kv - kv_base);
        // All 256 threads cooperatively load n_tile K & V vectors (256 dims each)
        for (int j = 0; j < n_tile; ++j) {
            const size_t off = static_cast<size_t>(kv_base + j) * stride + static_cast<size_t>(kvh) * head_dim + tid;
            s_k[j][tid] = pf_f16_to_f32(k_cache[off]);
            s_v[j][tid] = pf_f16_to_f32(v_cache[off]);
        }
        __syncthreads();

        // Each warp computes dot product + online softmax for its own Q head (ZERO __syncthreads!)
        for (int j = 0; j < n_tile; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot += q_reg[k] * s_k[j][k * 32 + lane];
            }
            dot = pf_warp_sum(dot);
            float sc = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = __expf(m_max - m_new);
            float p = __expf(sc - m_new);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = acc[k] * alpha + p * s_v[j][k * 32 + lane];
            }
            m_max = m_new;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l_sum;
    float* dst = out + (static_cast<size_t>(t) * n_head + h) * head_dim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        dst[d] = (acc[k] * inv_l) * pf_sigmoid(src_g[d]);
    }
}

// Split-K Flash-Decoding for small-B (T=1..8) MTP verify at long context (10K+):
// Grid = (n_head_kv=2, n_splits=64, B) -> saturates all 24 SMs instead of only 6 blocks for T=3!
__global__ void qsa_splitk_verify_kernel(
    const float* __restrict__ qg,
    const float* __restrict__ q_norm,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ part_o, // [B, n_head, n_splits, head_dim]
    float* __restrict__ part_m, // [B, n_head, n_splits]
    float* __restrict__ part_l, // [B, n_head, n_splits]
    int base_pos, int B, int n_splits, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps)
{
    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int t     = blockIdx.z;
    if (t >= B) return;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = n_head / n_head_kv;
    const int h     = kvh * group + warp;
    const int pos   = base_pos + t;
    const int n_kv  = pos + 1;

    const int kv_per_split = (n_kv + n_splits - 1) / n_splits;
    const int kv_beg = split * kv_per_split;
    const int kv_end = min(n_kv, kv_beg + kv_per_split);

    const float* src_q = qg + (static_cast<size_t>(t) * n_head + h) * (2 * head_dim);
    float q_reg[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        float v = src_q[d];
        q_reg[k] = v;
        ss += v * v;
    }
    ss = pf_warp_sum(ss);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / static_cast<float>(head_dim) + eps);
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = q_reg[k] * inv_rms * q_norm[k * 32 + lane];
    if (rope_dim == 64) {
        float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / 64.0f);
        float ang = static_cast<float>(pos) * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = q_reg[0], x1 = q_reg[1];
        q_reg[0] = x0 * cs - x1 * sn;
        q_reg[1] = x0 * sn + x1 * cs;
    }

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
            s_k[j][tid] = pf_f16_to_f32(k_cache[off]);
            s_v[j][tid] = pf_f16_to_f32(v_cache[off]);
        }
        __syncthreads();
        for (int j = 0; j < n_tile; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot += q_reg[k] * s_k[j][k * 32 + lane];
            dot = pf_warp_sum(dot);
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

    const size_t idx_ths = (static_cast<size_t>(t) * n_head + h) * n_splits + split;
    if (lane == 0) {
        part_m[idx_ths] = m_max;
        part_l[idx_ths] = l_sum;
    }
    float* dst = part_o + idx_ths * head_dim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k * 32 + lane] = acc[k];
}

__global__ void qsa_splitk_verify_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ qg,
    float* __restrict__ out,
    int B, int n_splits, int n_head, int head_dim)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= B) return;
    const size_t base_ths = (static_cast<size_t>(t) * n_head + h) * n_splits;

    float m_global = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base_ths + s] > 0.0f) m_global = fmaxf(m_global, part_m[base_ths + s]);
    }
    float l_tot = 0.0f, o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float ls = part_l[base_ths + s];
        if (ls <= 0.0f) continue;
        float w = __expf(part_m[base_ths + s] - m_global);
        l_tot += ls * w;
        o_tot += part_o[(base_ths + s) * head_dim + d] * w;
    }
    const float* src_g = qg + (static_cast<size_t>(t) * n_head + h) * (2 * head_dim) + head_dim;
    float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    out[(static_cast<size_t>(t) * n_head + h) * head_dim + d] = val * pf_sigmoid(src_g[d]);
}

// ---------------------------------------------------------------------------
// cuBLAS Tensor-Core FlashAttention-2 GQA Prefill (TILE_KV = 512)
// All 8 Q heads x B tokens share K_tile & V_tile in 60-TFLOP/s Tensor-Core GEMMs!
// ---------------------------------------------------------------------------

__global__ void qsa_tc_prep_q_kernel(
    const float* __restrict__ qg,     // [B, 16, 512]
    const float* __restrict__ q_norm, // [256]
    uint16_t* __restrict__ Q_fp16,    // [kvh=2, M=B*8, 256]
    int base_pos, int B, int rope_dim, float rope_theta, float eps)
{
    const int kvh  = blockIdx.x; // 0..1
    const int t    = blockIdx.y; // 0..B-1
    if (t >= B) return;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int h    = kvh * 8 + warp;
    const int pos  = base_pos + t;

    const float* src_q = qg + (static_cast<size_t>(t) * 16 + h) * 512;
    float q_reg[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = src_q[k * 32 + lane];
        q_reg[k] = v;
        ss += v * v;
    }
    ss = pf_warp_sum(ss);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / 256.0f + eps);
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = q_reg[k] * inv_rms * q_norm[k * 32 + lane];
    if (rope_dim == 64) {
        float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / 64.0f);
        float ang = static_cast<float>(pos) * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x0 = q_reg[0], x1 = q_reg[1];
        q_reg[0] = x0 * cs - x1 * sn;
        q_reg[1] = x0 * sn + x1 * cs;
    }
    const size_t q_row = static_cast<size_t>(t) * 8 + warp;
    uint16_t* dst = Q_fp16 + (static_cast<size_t>(kvh) * (static_cast<size_t>(B) * 8) + q_row) * 256;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k * 32 + lane] = pf_f32_to_f16(q_reg[k]);
}

__global__ void qsa_tc_gather_kv_tile_kernel(
    const uint16_t* __restrict__ k_cache, // [max_seq, 2, 256]
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ K_tile,        // [2, tkv, 256]
    uint16_t* __restrict__ V_tile,
    int kv0, int tkv)
{
    const int kvh = blockIdx.x;
    const int j   = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    if (j >= tkv) return;
    const size_t src = (static_cast<size_t>(kv0 + j) * 2 + kvh) * 256 + d;
    const size_t dst = (static_cast<size_t>(kvh) * tkv + j) * 256 + d;
    K_tile[dst] = k_cache[src];
    V_tile[dst] = v_cache[src];
}

__global__ void qsa_tc_softmax_mask_kernel(
    const float* __restrict__ S_fp32, // [2, M, tkv]
    uint16_t* __restrict__ P_fp16,    // [2, M, tkv]
    float* __restrict__ m_buf,        // [2, M]
    float* __restrict__ l_buf,        // [2, M]
    float* __restrict__ alpha_buf,    // [2, M]
    int base_pos, int kv0, int tkv, int M, bool first_tile)
{
    const int q_row = blockIdx.x; // 0..M-1 (t = q_row / 8)
    const int kvh   = blockIdx.y; // 0..1
    const int tid   = threadIdx.x; // 0..255
    const int pos   = base_pos + (q_row >> 3);
    const size_t row_idx = static_cast<size_t>(kvh) * M + q_row;
    const float* s_row = S_fp32 + row_idx * tkv;
    uint16_t*    p_row = P_fp16 + row_idx * tkv;

    // 1. Find max over valid causal positions in [kv0 .. kv0+tkv)
    float local_m = -1e30f;
    for (int j = tid; j < tkv; j += 256) {
        if (kv0 + j <= pos) local_m = fmaxf(local_m, s_row[j]);
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xFFFFFFFFu, local_m, off));
    if ((tid & 31) == 0) sm[tid >> 5] = local_m;
    __syncthreads();
    if (tid == 0) {
        float mt = -1e30f;
        for (int w = 0; w < 8; ++w) mt = fmaxf(mt, sm[w]);
        float m_old = first_tile ? -1e30f : m_buf[row_idx];
        float m_new = fmaxf(m_old, mt);
        float alpha = (first_tile || m_old <= -1e29f) ? 0.0f : __expf(m_old - m_new);
        sm[0] = m_new;
        sm[1] = alpha;
    }
    __syncthreads();
    const float m_new = sm[0];
    const float alpha = sm[1];

    // 2. Compute exp(s - m_new), write P_fp16, and reduce sum l_tile
    float local_l = 0.0f;
    for (int j = tid; j < tkv; j += 256) {
        float p = (kv0 + j <= pos && m_new > -1e29f) ? __expf(s_row[j] - m_new) : 0.0f;
        p_row[j] = pf_f32_to_f16(p);
        local_l += p;
    }
    local_l = pf_warp_sum(local_l);
    if ((tid & 31) == 0) sm[tid >> 5] = local_l;
    __syncthreads();
    if (tid == 0) {
        float lt = 0.0f;
        for (int w = 0; w < 8; ++w) lt += sm[w];
        float l_old = first_tile ? 0.0f : l_buf[row_idx];
        m_buf[row_idx]     = m_new;
        l_buf[row_idx]     = l_old * alpha + lt;
        alpha_buf[row_idx] = alpha;
    }
}

__global__ void qsa_tc_accum_o_kernel(
    float* __restrict__ O_acc,        // [2, M, 256]
    const float* __restrict__ O_tile, // [2, M, 256]
    const float* __restrict__ alpha_buf,
    int M, bool first_tile)
{
    const int q_row = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int d     = threadIdx.x; // 0..255
    const size_t row_idx = static_cast<size_t>(kvh) * M + q_row;
    const size_t idx = row_idx * 256 + d;
    if (first_tile) {
        O_acc[idx] = O_tile[idx];
    } else {
        O_acc[idx] = O_acc[idx] * alpha_buf[row_idx] + O_tile[idx];
    }
}

__global__ void qsa_tc_finalize_kernel(
    const float* __restrict__ O_acc, // [2, M, 256]
    const float* __restrict__ l_buf, // [2, M]
    const float* __restrict__ qg,    // [B, 16, 512]
    float* __restrict__ out,         // [B, 16, 256]
    int B, int M)
{
    const int q_row = blockIdx.x; // t * 8 + g
    const int kvh   = blockIdx.y;
    const int d     = threadIdx.x;
    const int t     = q_row >> 3;
    const int g     = q_row & 7;
    const int h     = kvh * 8 + g;
    const size_t row_idx = static_cast<size_t>(kvh) * M + q_row;
    const float inv_l = (l_buf[row_idx] > 0.0f) ? (1.0f / l_buf[row_idx]) : 0.0f;
    const float* src_g = qg + (static_cast<size_t>(t) * 16 + h) * 512 + 256;
    out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = (O_acc[row_idx * 256 + d] * inv_l) * pf_sigmoid(src_g[d]);
}

void cuda_qsa_store_kv(
    const float* d_k_in, const float* d_v_in, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    int base_pos, int B, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps, void* stream)
{
    dim3 grid(n_head_kv, B);
    qsa_prep_kv_prefill_kernel<<<grid, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        d_k_in, d_v_in, d_k_norm, d_k_cache, d_v_cache, base_pos, B, n_head_kv, head_dim, rope_dim, rope_theta, eps);
}

void cuda_qsa_prefill_chunk(
    const float* d_qg, const float* d_k_in, const float* d_v_in,
    const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    float* d_attn_out,
    int base_pos, int B, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps, void* stream,
    void* cublas_handle)
{
    auto st = static_cast<cudaStream_t>(stream);
    dim3 g_kv(n_head_kv, B);
    qsa_prep_kv_prefill_kernel<<<g_kv, head_dim, 0, st>>>(d_k_in, d_v_in, d_k_norm, d_k_cache, d_v_cache, base_pos, B, n_head_kv, head_dim, rope_dim, rope_theta, eps);

    // Tensor-Core FlashAttention-2 path for large prefill chunks (B >= 64)!
    if (cublas_handle && B >= 64 && B <= 1024 && n_head == 16 && n_head_kv == 2 && head_dim == 256) {
        constexpr int kTileKv = 512;
        const int M = B * 8;
        static uint16_t* d_Q_fp16  = nullptr;
        static uint16_t* d_K_tile  = nullptr;
        static uint16_t* d_V_tile  = nullptr;
        static float*    d_S_fp32  = nullptr;
        static uint16_t* d_P_fp16  = nullptr;
        static float*    d_O_acc   = nullptr;
        static float*    d_O_tile  = nullptr;
        static float*    d_m_buf   = nullptr;
        static float*    d_l_buf   = nullptr;
        static float*    d_a_buf   = nullptr;
        if (!d_Q_fp16) {
            constexpr size_t kMaxM = 1024ULL * 8ULL;
            cudaMalloc(&d_Q_fp16, 2ULL * kMaxM * 256ULL * sizeof(uint16_t)); // 8 MiB
            cudaMalloc(&d_K_tile, 2ULL * kTileKv * 256ULL * sizeof(uint16_t)); // 0.5 MiB
            cudaMalloc(&d_V_tile, 2ULL * kTileKv * 256ULL * sizeof(uint16_t)); // 0.5 MiB
            cudaMalloc(&d_S_fp32, 2ULL * kMaxM * kTileKv * sizeof(float));     // 32 MiB
            cudaMalloc(&d_P_fp16, 2ULL * kMaxM * kTileKv * sizeof(uint16_t));  // 16 MiB
            cudaMalloc(&d_O_acc,  2ULL * kMaxM * 256ULL * sizeof(float));      // 16 MiB
            cudaMalloc(&d_O_tile, 2ULL * kMaxM * 256ULL * sizeof(float));      // 16 MiB
            cudaMalloc(&d_m_buf,  2ULL * kMaxM * sizeof(float));
            cudaMalloc(&d_l_buf,  2ULL * kMaxM * sizeof(float));
            cudaMalloc(&d_a_buf,  2ULL * kMaxM * sizeof(float));
        }

        dim3 g_pq(2, B);
        qsa_tc_prep_q_kernel<<<g_pq, 256, 0, st>>>(d_qg, d_q_norm, d_Q_fp16, base_pos, B, rope_dim, rope_theta, eps);

        auto h = static_cast<cublasHandle_t>(cublas_handle);
        cublasSetStream(h, st);
        const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
        const float one = 1.0f, zero = 0.0f;
        const int n_kv_total = base_pos + B;

        for (int kv0 = 0; kv0 < n_kv_total; kv0 += kTileKv) {
            const int tkv = (kv0 + kTileKv <= n_kv_total) ? kTileKv : (n_kv_total - kv0);
            const bool first_tile = (kv0 == 0);

            dim3 g_gkv(2, tkv);
            qsa_tc_gather_kv_tile_kernel<<<g_gkv, 256, 0, st>>>(d_k_cache, d_v_cache, d_K_tile, d_V_tile, kv0, tkv);

            // GEMM 1: S[2, M, tkv] = scale * Q[2, M, 256] * K_tile[2, tkv, 256]^T
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                tkv, M, 256,
                &scale,
                d_K_tile, CUDA_R_16F, 256, static_cast<long long>(tkv) * 256,
                d_Q_fp16, CUDA_R_16F, 256, static_cast<long long>(M) * 256,
                &zero,
                d_S_fp32, CUDA_R_32F, tkv, static_cast<long long>(M) * tkv,
                2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            dim3 g_sm(M, 2);
            qsa_tc_softmax_mask_kernel<<<g_sm, 256, 0, st>>>(
                d_S_fp32, d_P_fp16, d_m_buf, d_l_buf, d_a_buf, base_pos, kv0, tkv, M, first_tile);

            // GEMM 2: O_tile[2, M, 256] = P[2, M, tkv] * V_tile[2, tkv, 256]
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N,
                256, M, tkv,
                &one,
                d_V_tile, CUDA_R_16F, 256, static_cast<long long>(tkv) * 256,
                d_P_fp16, CUDA_R_16F, tkv, static_cast<long long>(M) * tkv,
                &zero,
                d_O_tile, CUDA_R_32F, 256, static_cast<long long>(M) * 256,
                2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            qsa_tc_accum_o_kernel<<<g_sm, 256, 0, st>>>(d_O_acc, d_O_tile, d_a_buf, M, first_tile);
        }

        dim3 g_fin(M, 2);
        qsa_tc_finalize_kernel<<<g_fin, 256, 0, st>>>(d_O_acc, d_l_buf, d_qg, d_attn_out, B, M);
        return;
    }

    if (B <= 8 && (base_pos + B) > 128) {
        constexpr int kMaxSplits = 64;
        static float* d_vo = nullptr;
        static float* d_vm = nullptr;
        static float* d_vl = nullptr;
        if (!d_vo) {
            cudaMalloc(&d_vo, static_cast<size_t>(8 * 16 * kMaxSplits * 256) * sizeof(float)); // 8 MiB
            cudaMalloc(&d_vm, static_cast<size_t>(8 * 16 * kMaxSplits) * sizeof(float));
            cudaMalloc(&d_vl, static_cast<size_t>(8 * 16 * kMaxSplits) * sizeof(float));
        }
        int n_splits = (base_pos + B + 63) / 64;
        if (n_splits > kMaxSplits) n_splits = kMaxSplits;
        dim3 g_sk(n_head_kv, n_splits, B);
        qsa_splitk_verify_kernel<<<g_sk, 256, 0, st>>>(
            d_qg, d_q_norm, d_k_cache, d_v_cache, d_vo, d_vm, d_vl,
            base_pos, B, n_splits, n_head, n_head_kv, head_dim, rope_dim, rope_theta, eps);
        dim3 g_cb(n_head, B);
        qsa_splitk_verify_combine_kernel<<<g_cb, head_dim, 0, st>>>(d_vo, d_vm, d_vl, d_qg, d_attn_out, B, n_splits, n_head, head_dim);
    } else {
        dim3 g_q(n_head_kv, B);
        qsa_prep_q_and_attend_prefill_kernel<<<g_q, 256, 0, st>>>(d_qg, d_q_norm, d_k_cache, d_v_cache, d_attn_out, base_pos, B, n_head, n_head_kv, head_dim, rope_dim, rope_theta, eps);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(src[i]);
        dst[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
    }
}

void cuda_f32_to_bf16(const float* d_src, uint16_t* d_dst, size_t n, void* stream) {
    if (n == 0) return;
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_dst, n);
}

void cuda_bf16_to_f32(const uint16_t* d_src, float* d_dst, size_t n, void* stream) {
    if (n == 0) return;
    bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_dst, n);
}

// ---------------------------------------------------------------------------
// On-GPU Layer-1 PLE norm + sigmoid-sqrt gate + causal 4-tap conv1d + add
// ---------------------------------------------------------------------------
__global__ void ple_gate_norm_prefill_kernel(
    const float* __restrict__ d_R,
    const float* __restrict__ d_K,
    const float* __restrict__ d_V,
    const float* __restrict__ d_nk,
    const float* __restrict__ d_nq,
    const float* __restrict__ d_nc,
    float* __restrict__ d_G,
    float* __restrict__ d_N,
    int hc, int n_embd, float eps)
{
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(t) * hc + c) * n_embd;
    const float* Rt = d_R + base;
    const float* Kt = d_K + base;
    const float* Vt = d_V + static_cast<size_t>(t) * n_embd;
    const float* nk = d_nk + static_cast<size_t>(c) * n_embd;
    const float* nq = d_nq + static_cast<size_t>(c) * n_embd;
    const float* nc = d_nc + static_cast<size_t>(c) * n_embd;
    float* Gt = d_G + base;
    float* Nt = d_N + base;

    __shared__ float s_buf[8];
    auto block_sum = [&](float val) -> float {
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if ((tid & 31) == 0) s_buf[tid >> 5] = val;
        __syncthreads();
        float total = 0.0f;
        if (tid < 8) {
            total = s_buf[tid];
            for (int off = 4; off > 0; off >>= 1) total += __shfl_down_sync(0xFFu, total, off);
            if (tid == 0) s_buf[0] = total;
        }
        __syncthreads();
        return s_buf[0];
    };

    float sk = 0.0f, sr = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float kv = Kt[d], rv = Rt[d];
        sk += kv * kv;
        sr += rv * rv;
    }
    float inv_k = rsqrtf(block_sum(sk) / static_cast<float>(n_embd) + eps);
    float inv_q = rsqrtf(block_sum(sr) / static_cast<float>(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        dot += (Kt[d] * inv_k * nk[d]) * (Rt[d] * inv_q * nq[d]);
    }
    float s = block_sum(dot) * rsqrtf(static_cast<float>(n_embd));
    float signed_sqrt = (s >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(s), 1e-6f));
    float g = 1.0f / (1.0f + __expf(-signed_sqrt));

    float sg = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float gv = Vt[d] * g;
        Gt[d] = gv;
        sg += gv * gv;
    }
    float inv_g = rsqrtf(block_sum(sg) / static_cast<float>(n_embd) + eps);
    for (int d = tid; d < n_embd; d += blockDim.x) {
        Nt[d] = Gt[d] * inv_g * nc[d];
    }
}

__global__ void ple_conv1d_add_prefill_kernel(
    float* __restrict__ d_R,
    const float* __restrict__ d_G,
    const float* __restrict__ d_N,
    const uint16_t* __restrict__ d_kw_f16,
    float* __restrict__ d_hist,
    int B, int hc_dim, int dil)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc_dim) return;
    // Causal 4-tap depthwise convolution with dilation dil. d_hist holds the inputs of the last 3*dil tokens, oldest first.
    __half hw[4];
    memcpy(hw, d_kw_f16 + static_cast<size_t>(i) * 4, 8);
    const float w0 = __half2float(hw[0]), w1 = __half2float(hw[1]), w2 = __half2float(hw[2]), w3 = __half2float(hw[3]);
    const int n_hist = 3 * dil;
    const auto x = [&](int t) { return t >= 0 ? d_N[static_cast<size_t>(t) * hc_dim + i] : d_hist[static_cast<size_t>(t + n_hist) * hc_dim + i]; };

    for (int t = 0; t < B; ++t) {
        const size_t idx = static_cast<size_t>(t) * hc_dim + i;
        const float acc = w0 * x(t - 3 * dil) + w1 * x(t - 2 * dil) + w2 * x(t - dil) + w3 * d_N[idx];
        d_R[idx] += d_G[idx] + acc / (1.0f + __expf(-acc));
    }
    // Oldest first, so each entry is read before it is overwritten
    for (int k = 0; k < n_hist; ++k) d_hist[static_cast<size_t>(k) * hc_dim + i] = x(B - n_hist + k);
}

void cuda_ple_gate_norm_prefill(
    const float* d_R, const float* d_K, const float* d_V,
    const float* d_nk, const float* d_nq, const float* d_nc,
    float* d_G, float* d_N,
    int B, int hc, int n_embd, float eps, void* stream)
{
    if (B <= 0) return;
    dim3 grid(B, hc);
    ple_gate_norm_prefill_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_R, d_K, d_V, d_nk, d_nq, d_nc, d_G, d_N, hc, n_embd, eps);
}

void cuda_ple_conv1d_add_prefill(
    float* d_R, const float* d_G, const float* d_N,
    const uint16_t* d_kw_f16, float* d_hist,
    int B, int hc_dim, int dil, void* stream)
{
    if (B <= 0) return;
    ple_conv1d_add_prefill_kernel<<<(hc_dim + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_R, d_G, d_N, d_kw_f16, d_hist, B, hc_dim, dil);
}

} // namespace fermi
