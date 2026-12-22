#pragma once

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/gguf.hpp"

#include <cstdint>

namespace fermi {

// Shared Q8_1 activation quantizer (quantize d_x ONCE for T=1..4 tokens, reuse across multiple GEMVs!)
void* cuda_q8_1_prepare(const float* d_x, int n_cols, void* cuda_stream = nullptr);
void* cuda_q8_1_prepare_t(const float* d_X, int n_cols, int T, void* cuda_stream = nullptr);
void* cuda_q8_1_buffer();

// SM 8.9 Ada Lovelace warp-specialized GEMV kernels (device pointers, Y[T, n_rows] = W[n_rows, n_cols] * X[T, n_cols])
bool cuda_iq4_xs_gemv(const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream = nullptr, bool prequant = false);
bool cuda_q4_k_gemv  (const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream = nullptr, bool prequant = false);
bool cuda_q8_0_gemv  (const void* d_W, const float* d_X, float* d_Y, int n_rows, int n_cols, int T, void* cuda_stream = nullptr, bool prequant = false);

// Every hot (VRAM-resident) IQ4_XS/IQ4_XS/Q4_K expert of one MoE layer for T <= 4 tokens. Passed by value to the kernels.
struct HotMoeJob {
    const void* gate = nullptr;
    const void* up = nullptr;
    const void* down = nullptr;
    int h_off = 0;     // first row of this expert in the [n_pairs, n_ff] hidden scratch
    int cnt = 0;       // tokens routed here (1..4)
    int tok[4] = {};
    float w[4] = {};
};
struct HotMoeBatch {
    static constexpr int kMaxJobs = 32; // 4 tokens x top-8
    int n = 0;
    int n_pairs = 0;
    int T = 0;
    HotMoeJob jobs[kMaxJobs];
};
// 4 launches per layer regardless of expert count. d_H is [n_pairs, n_ff] scratch; results are added to d_Y [T, n_embd].
void cuda_hot_moe_batch(const HotMoeBatch& b, const float* d_X, float* d_H, float* d_Y, int n_ff, int n_embd, void* cuda_stream);

struct CudaQuantTestResult {
    const char* name = "";
    double cosine_sim = 0.0;
    float max_abs_err = 0.0f;
    double effective_gb_s = 0.0;
    bool ok = false;
};

// Tests a CUDA quant kernel directly on real host weight bytes from GGUF against fp32 scalar reference
CudaQuantTestResult test_cuda_quant_on_real_weights(
    GgmlType type,
    const void* h_W,
    int n_rows,
    int n_cols,
    int T = 1);

} // namespace fermi
