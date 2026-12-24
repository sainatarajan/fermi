#pragma once

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/gguf.hpp"

#include <cmath>
#include <cstdint>

namespace fermi {

#pragma pack(push, 1)
struct BlockQ6K {
    uint8_t  ql[128]; // lower 4 bits of quants
    uint8_t  qh[64];  // upper 2 bits of quants
    int8_t   scales[16];
    uint16_t d;       // fp16 super-block scale
};

struct BlockIq4Nl {
    uint16_t d;       // fp16 scale
    uint8_t  qs[16];  // 32 4-bit indices into kIq4NlLut
};

struct BlockQ5_0 {
    uint16_t d;       // fp16 scale
    uint8_t  qh[4];   // 5th bit of each weight
    uint8_t  qs[16];  // low 4 bits
};

struct BlockNvfp4 {
    uint8_t d[4];     // unsigned E4M3 scale per 16 weights
    uint8_t qs[32];   // E2M1 weights
};
#pragma pack(pop)

static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl must be 18 bytes");

static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");
static_assert(sizeof(BlockNvfp4) == 36, "BlockNvfp4 must be 36 bytes");

// Decodes an NVFP4 group scale, halved because the weight table holds doubled values
inline float nvfp4_scale(uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0x0F, m = x & 7;
    return 0.5f * (e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7));
}

inline float fp16_bits_to_f32(uint16_t h) noexcept;
inline float bf16_bits_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(&u);
    uint8_t* d = reinterpret_cast<uint8_t*>(&f);
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    return f;
}

// Dequantizes a single row `row_idx` (length `n_cols`) of any GGUF tensor into fp32 `out`
bool dequantize_row(GgmlType type, const void* W, uint64_t row_idx, int n_cols, float* out);

// Multi-threaded matrix-vector multiply: y[0..n_rows-1] = W[row_offset..row_offset+n_rows-1, :] * x
// Supports F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.
bool matvec_any(
    GgmlType type,
    const void* W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* x,
    float* y,
    int n_threads = 8);

// Per-vector RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]
void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps = 1e-6f) noexcept;

// L2 normalization: x[i] /= sqrt(sum(x^2) + eps)
void l2_norm_f32(float* x, int n, float eps = 1e-6f) noexcept;

} // namespace fermi
