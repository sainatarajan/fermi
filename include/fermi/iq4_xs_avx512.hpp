#pragma once

#include <cstddef>
#include <cstdint>

namespace fermi {

constexpr int kIq4XsBlockElems = 256;

#pragma pack(push, 1)
struct BlockIq4Xs {
    uint16_t d;           // fp16 super-block scale
    uint16_t scales_h;    // upper 2 bits of 8 sub-block scales
    uint8_t  scales_l[4]; // lower 4 bits of 8 sub-block scales
    uint8_t  qs[128];     // 8 sub-blocks x 16 bytes (32 4-bit indices each)
};
#pragma pack(pop)

static_assert(sizeof(BlockIq4Xs) == 136, "BlockIq4Xs must be exactly 136 bytes (GGML layout)");

// Exact GGML IQ4_NL 16-entry non-linear LUT
inline constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Scalar reference: computes Y[t, r] = dot(W_iq4xs[r, :], X[t, :])
// W has [n_rows, n_cols] where n_cols % 256 == 0.
// X has [T, n_cols], Y has [T, n_rows].
void iq4_xs_gemm_scalar(
    const BlockIq4Xs* W,
    const float* X,
    float* Y,
    int n_rows,
    int n_cols,
    int T);

// Zen 4 AVX-512 multi-token (T = 1..8) kernel:
// Reads each IQ4_XS weight block ONCE from LPDDR5X-6400 across all T tokens in ZMM registers.
void iq4_xs_gemm_avx512(
    const BlockIq4Xs* W,
    const float* X,
    float* Y,
    int n_rows,
    int n_cols,
    int T,
    int n_threads = 8);

struct Avx512BenchResult {
    int T = 1;
    int n_threads = 8;
    double ms_per_step = 0.0;
    double effective_gb_s = 0.0;
    double projected_cold_tok_s = 0.0;
    float max_abs_err = 0.0f;
};

// Runs correctness + bandwidth microbenchmark using real Qwen4-35B-A3B expert geometry
// (n_embd=2048, n_ff=512, 3 matrices per expert: gate+up+down, 8 active experts x 40 layers).
Avx512BenchResult benchmark_iq4_xs_avx512(int T, int n_threads, int iters = 30);

} // namespace fermi
