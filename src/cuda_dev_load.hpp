#pragma once

// Device helpers for reading packed GGUF quant blocks. The block structs are pack(1), so memcpy(&u32, blk.qs, 4) compiles
// to four byte loads; these use the alignment the formats really have (tensors start 4-byte aligned).

#include <cstdint>
#include <cuda_runtime.h>

namespace fermi::dev {

// IQ4_XS (136 B), Q4_K (144 B) and Q5_K (176 B) blocks: every field below is 4-byte aligned.
__device__ __forceinline__ uint32_t ld32(const void* p) { return *static_cast<const uint32_t*>(p); }

// Q8_0 (34 B) and Q6_K (210 B) blocks: only 2-byte aligned.
__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    const uint16_t* h = static_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

// Four IQ4 codebook lookups at once from registers. x holds one 4-bit index per byte.
// Codebook: -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113
__device__ __forceinline__ int iq4_lut4(uint32_t x) {
    uint32_t s = (x | (x >> 4)) & 0x00FF00FFu;
    s = (s | (s >> 8)) & 0x7777u;
    const uint32_t neg = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, s);
    const uint32_t pos = __byte_perm(0x26190D01u, 0x71594535u, s);
    const uint32_t m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return static_cast<int>((neg & ~m) | (pos & m));
}

// 6-bit scales and mins of Q4_K / Q5_K for the sub-block pair (2c, 2c+1).
__device__ __forceinline__ void scale_min_pair(const uint8_t* scales, int c, float& sc0, float& m0, float& sc1, float& m1) {
    const uint32_t a = ld32(scales), b = ld32(scales + 4), h = ld32(scales + 8);
    uint32_t sc, mn;
    if (c < 2) {
        sc = a & 0x3F3F3F3Fu;
        mn = b & 0x3F3F3F3Fu;
    } else {
        sc = (h & 0x0F0F0F0Fu)        | (((a >> 6) & 0x03030303u) << 4);
        mn = ((h >> 4) & 0x0F0F0F0Fu) | (((b >> 6) & 0x03030303u) << 4);
    }
    const int sh = 16 * (c & 1);
    sc0 = static_cast<float>((sc >> sh) & 0xFFu);
    sc1 = static_cast<float>((sc >> (sh + 8)) & 0xFFu);
    m0  = static_cast<float>((mn >> sh) & 0xFFu);
    m1  = static_cast<float>((mn >> (sh + 8)) & 0xFFu);
}

} // namespace fermi::dev
