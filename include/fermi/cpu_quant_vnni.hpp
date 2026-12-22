#pragma once

#include "fermi/gguf.hpp"
#include "fermi/iq4_xs_avx512.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace fermi {

#pragma pack(push, 1)
struct BlockQ8K {
    float   d;          // fp32 scale
    int8_t  qs[256];    // quantized activations
    int16_t bsums[16];  // sums of 16-element groups
};

struct BlockQ4K {
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min
    uint8_t  scales[12]; // 6-bit packed scales & mins
    uint8_t  qs[128];    // 4-bit quants (4 chunks x 32 bytes)
};

struct BlockQ5K {
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min
    uint8_t  scales[12]; // 6-bit packed scales & mins
    uint8_t  qh[32];     // 5th high bit per weight
    uint8_t  qs[128];    // 4-bit low quants
};

struct BlockQ8_0 {
    uint16_t d;          // fp16 scale
    int8_t   qs[32];     // 32 int8 weights
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8K) == 292, "BlockQ8K must be 292 bytes");
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K must be 176 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// Quantize fp32 activations [T, n_cols] -> BlockQ8K [T, n_cols / 256]
void quantize_fp32_to_q8k(const float* X, BlockQ8K* Q, int T, int n_cols);

// Scalar fp32 references for exact parity testing on real GGUF tensors
void q4_k_gemm_scalar(const BlockQ4K* W, const float* X, float* Y, int n_rows, int n_cols, int T);
void q5_k_gemm_scalar(const BlockQ5K* W, const float* X, float* Y, int n_rows, int n_cols, int T);

// Zen 4 AVX-512 VNNI multi-token (T=1..8) kernels using _mm512_dpbusd_epi32
void iq4_xs_q8k_vnni(const BlockIq4Xs* W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads = 8);
void q4_k_q8k_vnni  (const BlockQ4K*   W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads = 8);
void q5_k_q8k_vnni  (const BlockQ5K*   W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads = 8);

// Unified dispatch for any routed expert matrix (IQ4_XS, Q4_K, Q5_K)
bool expert_gemm_vnni(
    GgmlType type,
    const void* W,
    const BlockQ8K* Xq,
    float* Y,
    int n_rows,
    int n_cols,
    int T,
    int n_threads = 8);

// Runs up to 8 cold MoE experts IN PARALLEL (1 Zen 4 core per expert, 1 barrier per layer!)
struct ColdExpertJob {
    const void* w_gate = nullptr;
    const void* w_up   = nullptr;
    const void* w_down = nullptr;
    GgmlType t_gate = GgmlType::IQ4_XS;
    GgmlType t_up   = GgmlType::IQ4_XS;
    GgmlType t_down = GgmlType::Q4_K;
    float weight = 0.0f;
};

void run_cold_experts_parallel_vnni(
    const ColdExpertJob* jobs,
    int n_jobs,
    const float* x,
    float* y_out,
    int n_embd,
    int n_ff);

// Batched prefill cold-expert dispatch: 1 single SpinPool barrier across all 8 cores!
struct BatchedColdExpertJob {
    const void* w_gate = nullptr;
    const void* w_up   = nullptr;
    const void* w_down = nullptr;
    GgmlType t_gate = GgmlType::IQ4_XS;
    GgmlType t_up   = GgmlType::IQ4_XS;
    GgmlType t_down = GgmlType::Q4_K;
    const int*   tok_ids = nullptr;
    const float* weights = nullptr;
    int cnt = 0;
};

void run_batched_cold_experts_vnni(
    const BatchedColdExpertJob* jobs,
    int n_jobs,
    const float* x_chunk, // [B, n_embd]
    float* y_accum,       // [B, n_embd] (zeroed and filled)
    int B,
    int n_embd,
    int n_ff,
    int n_threads = 8);

struct VnniBenchResult {
    const char* name = "";
    int T = 1;
    int n_threads = 8;
    double weight_gb_s = 0.0;
    double ms_per_40l_cold_step = 0.0;
    double projected_tok_s = 0.0;
    double cosine_sim = 0.0;
    float max_abs_err = 0.0f;
};

// Benchmarks VNNI kernel bandwidth (exceeding L3 cache) + accuracy vs scalar fp32 reference
VnniBenchResult benchmark_vnni_kernel(GgmlType type, int T, int n_threads, int iters = 25);

// Persistent zero-spawn SpinPool dispatch for host tasks (prefill packing, PLE RMSNorm, etc.)
void cpu_parallel_items(int n_items, const std::function<void(int, int)>& fn);

} // namespace fermi
