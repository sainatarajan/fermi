#pragma once

#include "fermi/gguf.hpp"

#include <cstddef>

namespace fermi {

// One Inkling 2 expert: h = situ(gate(x), up(x)), y = down(h).
// gate_up is [2 * n_ff, n_embd] (gate rows, then up rows) and down is [n_embd, n_ff].
struct InkExpert {
    const void* gate_up = nullptr;
    const void* down = nullptr;
    GgmlType t_gate_up = GgmlType::NVFP4;
    GgmlType t_down = GgmlType::NVFP4;
    float gate_up_scale = 1.0f; // the scale of `down` belongs in the routing weight
};

struct InkShape {
    int n_embd = 0, n_ff = 0;
    float situ_beta = 0, situ_linear_beta = 0;
};

// ---- CPU ----

struct InkCpuJob {
    InkExpert expert;
    int cnt = 0;                    // tokens routed to this expert
    const int* tok = nullptr;       // their rows in X and Y
    const float* weight = nullptr;  // their routing weights
};

// Formats: NVFP4, Q4_K, Q5_K, IQ4_XS, Q5_0, IQ4_NL
bool ink_cpu_supports(GgmlType type);

// Y[T, n_embd] = weighted sum of the experts' outputs for X[T, n_embd]. Uses the shared thread pool.
void ink_cpu_experts(const InkShape& s, const InkCpuJob* jobs, int n_jobs, const float* X, float* Y, int T);

// ---- GPU (NVFP4 experts only) ----

struct InkGpuJob {
    static constexpr int kMaxTok = 4;
    const void* gate_up = nullptr;
    const void* down = nullptr;
    float gate_up_scale = 1.0f;
    int h_off = 0; // this expert's first row in the hidden scratch
    int cnt = 0;
    int tok[kMaxTok] = {};
    float w[kMaxTok] = {};
};

// Passed by value to the kernels, so it must stay below the 4 KB kernel parameter limit
struct InkGpuBatch {
    static constexpr int kMaxJobs = 32; // 4 tokens x top 8
    int n = 0;
    int n_pairs = 0; // sum of cnt
    int T = 0;
    InkGpuJob jobs[kMaxJobs];
};

// Device bytes of scratch needed by ink_gpu_experts
size_t ink_gpu_scratch_bytes(const InkShape& s);

// d_Y[T, n_embd] = weighted sum of the experts' outputs for d_X[T, n_embd]. Needs at least one expert. Four launches, whatever the number of experts.
void ink_gpu_experts(const InkShape& s, const InkGpuBatch& b, const float* d_X, float* d_Y, void* d_scratch, void* cuda_stream);

} // namespace fermi
