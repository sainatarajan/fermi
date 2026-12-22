#pragma once

#include "fermi/gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace fermi {

// SM 8.9 Ada Lovelace Tensor-Core Batched Linear (cuBLAS FP16 GEMM with FP32 accumulate):
// Computes Y[B, n_rows] = X[B, n_cols] * W[n_rows, n_cols]^T
// Dequantizes W on-the-fly into a reusable FP16 VRAM scratch buffer, then runs cublasGemmEx.
class CudaBatchedGemm {
public:
    CudaBatchedGemm() = default;
    ~CudaBatchedGemm();

    CudaBatchedGemm(const CudaBatchedGemm&) = delete;
    CudaBatchedGemm& operator=(const CudaBatchedGemm&) = delete;

    // Allocates reusable FP16 weight scratch (max_w_elems, e.g. 12288*2048 = 25M elems = 50 MiB)
    // and FP16 activation scratch (max_x_elems, e.g. 128*8192 = 1M elems = 2 MiB).
    bool init(size_t max_w_elems = 26ULL * 1024ULL * 1024ULL, size_t max_x_elems = 2ULL * 1024ULL * 1024ULL);
    void destroy();

    bool gemm_any(
        GgmlType w_type,
        const void* d_W_base,
        int row_offset,
        int n_rows,
        int n_cols,
        const float* d_X, // [B, n_cols] FP32
        float* d_Y,       // [B, n_rows] FP32
        int B,
        void* cuda_stream,
        bool reuse_x_fp16 = false);

    // Dequantize a quantized weight matrix ONCE into a caller-provided FP16 buffer
    bool dequant_to_fp16(
        GgmlType w_type,
        const void* d_W_base,
        int row_offset,
        int n_rows,
        int n_cols,
        uint16_t* d_W_fp16_dst,
        void* cuda_stream);

    // Run Tensor-Core GEMM directly against a pre-dequantized FP16 weight buffer (zero re-dequant across sub-chunks!)
    bool gemm_fp16_w(
        const uint16_t* d_W_fp16,
        int n_rows,
        int n_cols,
        const float* d_X,
        float* d_Y,
        int B,
        void* cuda_stream,
        bool reuse_x_fp16 = false);

    // Fused gate+up expert GEMM: dequants both [n_ff, n_embd] matrices into [2*n_ff, n_embd] FP16
    // and runs ONE cuBLAS Tensor-Core GEMM + fused SiLU(gate)*up into d_H[B, n_ff]!
    bool gemm_gate_up_silu(
        GgmlType t_gate, const void* d_W_gate,
        GgmlType t_up,   const void* d_W_up,
        int n_ff, int n_cols,
        const float* d_X, // [B, n_cols]
        float* d_H,       // [B, n_ff] output = SiLU(gate) * up
        float* d_gu_tmp,  // [B, 2 * n_ff] scratch
        int B,
        void* cuda_stream);

    void* cublas_handle() const noexcept { return cublas_handle_; }

private:
    void* cublas_handle_ = nullptr;
    void* last_stream_ = nullptr;
    uint16_t* d_W_fp16_ = nullptr;
    uint16_t* d_X_fp16_ = nullptr;
    size_t max_w_elems_ = 0;
    size_t max_x_elems_ = 0;
};

// Batched HC helpers over B tokens:
// d_R: [B, hc, n_embd], d_xn: [B, hc, n_embd], d_gate: [B, hc, n_embd], d_mixed: [B, n_embd]
void cuda_rms_norm_prefill(const float* d_R, const float* d_w, float* d_xn, int B, int hc, int n_embd, float eps, void* stream);
void cuda_silu_scale_strided(float* d_di, int B, int stride, int n_lr, float scale, void* stream);
void cuda_hc_gate_mean_prefill(const float* d_xn, const float* d_gate, float* d_mixed, int B, int hc, int n_embd, void* stream);
void cuda_gr_write_prefill(float* d_R, const float* d_block_out, const float* d_di, int B, int di_stride, int hc_lr, int hc, int n_embd, void* stream);
void cuda_vec_add_sigmoid_dot_prefill(float* d_dst, const float* d_src, const float* d_x, const float* d_w, int B, int n_embd, void* stream);

// On-GPU gather/scatter for zero-sync batched MoE hot experts
void cuda_gather_rows_f32(const float* d_src, const int* d_idx, float* d_dst, int cnt, int cols, void* stream);
void cuda_scatter_add_rows_f32(const float* d_src, const int* d_idx, const float* d_weights, float* d_dst, int cnt, int cols, void* stream);

// Chunked GDN & QSA prefill (uses Chunked-WY Tensor-Core parallel scan when B >= 64 & cublas_handle != nullptr!)
void cuda_gdn_prefill_chunk(
    float* d_conv_state, float* d_ssm_state,
    const float* d_qkvz, const float* d_ba,
    const float* d_conv_w, const float* d_ssm_a, const float* d_dt_bias, const float* d_ssm_norm,
    float* d_h_gdn_buf, float* d_o_out,
    int B, int conv_c, int conv_k, int h_k, int h_v, int S, float eps, void* stream,
    void* cublas_handle = nullptr);

void cuda_qsa_prefill_chunk(
    const float* d_qg, const float* d_k_in, const float* d_v_in,
    const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    float* d_attn_out,
    int base_pos, int B, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps, void* stream,
    void* cublas_handle = nullptr);

// Only the K/V half of the above: normalizes, rotates and stores B positions, without attending.
void cuda_qsa_store_kv(
    const float* d_k_in, const float* d_v_in, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    int base_pos, int B, int n_head_kv, int head_dim, int rope_dim, float rope_theta, float eps, void* stream);

// BF16 <-> FP32 conversion for compact layer-by-layer residual stream (170 MiB at 10K ctx)
void cuda_f32_to_bf16(const float* d_src, uint16_t* d_dst, size_t n, void* stream);
void cuda_bf16_to_f32(const uint16_t* d_src, float* d_dst, size_t n, void* stream);

// On-GPU Layer-1 PLE norm + sigmoid-sqrt gate + causal 4-tap conv1d + residual add
void cuda_ple_gate_norm_prefill(
    const float* d_R, const float* d_K, const float* d_V,
    const float* d_nk, const float* d_nq, const float* d_nc,
    float* d_G, float* d_N,
    int B, int hc, int n_embd, float eps, void* stream);

void cuda_ple_conv1d_add_prefill(
    float* d_R, const float* d_G, const float* d_N,
    const uint16_t* d_kw_f16, float* d_hist,
    int B, int hc_dim, int dil, void* stream);

} // namespace fermi
