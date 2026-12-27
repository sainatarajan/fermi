#include "fermi/dense_ops.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace fermi {

namespace {

inline float f16_to_f32(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline void get_scale_min_k4_local(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

float dot_f32_avx512(const float* a, const float* b, int n) noexcept {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_bf16_avx512(const uint16_t* w, const float* x, int n) noexcept {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m512i wi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bh), 16);
        __m512 wf = _mm512_castsi512_ps(wi);
        acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

float dot_q8_0_avx512(const BlockQ8_0* row, const float* x, int n_cols) noexcept {
    const int nb = n_cols / 32;
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float d = f16_to_f32(row[b].d);
        const __m512 vd = _mm512_set1_ps(d);
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs + 16));
        const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd);
        const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd);
        acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + b * 32), acc);
        acc = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + b * 32 + 16), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

float dot_q6_k_scalar(const BlockQ6K* row, const float* x, int n_cols) noexcept {
    const int nb = n_cols / 256;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ6K& blk = row[b];
        const float d = f16_to_f32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t*  sc = blk.scales;
        const float* xb = x + b * 256;

        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32);
                int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32);
                sum += d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xb[n + l +  0];
                sum += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xb[n + l + 32];
                sum += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xb[n + l + 64];
                sum += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xb[n + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sum;
}

} // namespace

bool dequantize_row(GgmlType type, const void* W, uint64_t row_idx, int n_cols, float* out) {
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t tsz = ggml_type_byte_size(type);
    const uint64_t row_bytes = (static_cast<uint64_t>(n_cols) / bs) * tsz;
    const uint8_t* ptr = static_cast<const uint8_t*>(W) + row_idx * row_bytes;

    switch (type) {
        case GgmlType::F32:
            std::memcpy(out, ptr, static_cast<size_t>(n_cols) * sizeof(float));
            return true;
        case GgmlType::F16: {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int i = 0; i < n_cols; ++i) out[i] = f16_to_f32(src[i]);
            return true;
        }
        case GgmlType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int i = 0; i < n_cols; ++i) out[i] = bf16_to_f32(src[i]);
            return true;
        }
        case GgmlType::Q8_0: {
            const auto* blks = reinterpret_cast<const BlockQ8_0*>(ptr);
            int nb = n_cols / 32;
            for (int b = 0; b < nb; ++b) {
                float d = f16_to_f32(blks[b].d);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(blks[b].qs[j]);
            }
            return true;
        }
        case GgmlType::IQ4_NL: {
            const auto* blks = reinterpret_cast<const BlockIq4Nl*>(ptr);
            int nb = n_cols / 32;
            for (int b = 0; b < nb; ++b) {
                float d = f16_to_f32(blks[b].d);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = d * static_cast<float>(kIq4NlLut[blks[b].qs[j] & 0x0F]);
                    out[b * 32 + j + 16] = d * static_cast<float>(kIq4NlLut[blks[b].qs[j] >> 4]);
                }
            }
            return true;
        }
        case GgmlType::Q5_K: {
            const auto* blks = reinterpret_cast<const BlockQ5K*>(ptr);
            int nb = n_cols / 256;
            for (int b = 0; b < nb; ++b) {
                const BlockQ5K& blk = blks[b];
                float d = f16_to_f32(blk.d), dmin = f16_to_f32(blk.dmin);
                int is = 0;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_local(is++, blk.scales, sc1, m1);
                    get_scale_min_k4_local(is++, blk.scales, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    const uint8_t* q = blk.qs + c * 32;
                    uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                    uint8_t u2 = static_cast<uint8_t>(1u << (2 * c + 1));
                    for (int l = 0; l < 32; ++l) {
                        int v1 = (q[l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0);
                        int v2 = (q[l] >> 4)   + ((blk.qh[l] & u2) ? 16 : 0);
                        out[b * 256 + c * 64 + l]      = d1 * static_cast<float>(v1) - min1;
                        out[b * 256 + c * 64 + l + 32] = d2 * static_cast<float>(v2) - min2;
                    }
                }
            }
            return true;
        }
        case GgmlType::Q4_K: {
            const auto* blks = reinterpret_cast<const BlockQ4K*>(ptr);
            for (int b = 0; b < n_cols / 256; ++b) {
                const float d = f16_to_f32(blks[b].d), dmin = f16_to_f32(blks[b].dmin);
                for (int s = 0; s < 8; ++s) {
                    uint8_t sc, m;
                    get_scale_min_k4_local(s, blks[b].scales, sc, m);
                    const uint8_t* q = blks[b].qs + (s / 2) * 32;
                    for (int l = 0; l < 32; ++l) {
                        const int v = (s & 1) ? (q[l] >> 4) : (q[l] & 0x0F);
                        out[b * 256 + s * 32 + l] = d * sc * static_cast<float>(v) - dmin * m;
                    }
                }
            }
            return true;
        }
        case GgmlType::Q6_K: {
            const auto* blks = reinterpret_cast<const BlockQ6K*>(ptr);
            for (int b = 0; b < n_cols / 256; ++b) {
                const float d = f16_to_f32(blks[b].d);
                for (int i = 0; i < 256; ++i) {
                    const int half = i / 128, part = (i % 128) / 32, l = i % 32;
                    const uint8_t lo = blks[b].ql[half * 64 + (part & 1) * 32 + l];
                    const int hi = (blks[b].qh[half * 32 + l] >> (2 * part)) & 3;
                    const int q = (((part >= 2) ? (lo >> 4) : (lo & 0x0F)) | (hi << 4)) - 32;
                    out[b * 256 + i] = d * static_cast<float>(blks[b].scales[i / 16]) * static_cast<float>(q);
                }
            }
            return true;
        }
        case GgmlType::IQ4_XS: {
            const auto* blks = reinterpret_cast<const BlockIq4Xs*>(ptr);
            for (int b = 0; b < n_cols / 256; ++b) {
                const float d = f16_to_f32(blks[b].d);
                for (int s = 0; s < 8; ++s) {
                    const int lo = (blks[b].scales_l[s / 2] >> (4 * (s & 1))) & 0x0F;
                    const int hi = (blks[b].scales_h >> (2 * s)) & 3;
                    const float ds = d * static_cast<float>((lo | (hi << 4)) - 32);
                    for (int l = 0; l < 16; ++l) {
                        const uint8_t q = blks[b].qs[s * 16 + l];
                        out[b * 256 + s * 32 + l]      = ds * static_cast<float>(kIq4NlLut[q & 0x0F]);
                        out[b * 256 + s * 32 + l + 16] = ds * static_cast<float>(kIq4NlLut[q >> 4]);
                    }
                }
            }
            return true;
        }
        case GgmlType::Q5_0: {
            const auto* blks = reinterpret_cast<const BlockQ5_0*>(ptr);
            for (int b = 0; b < n_cols / 32; ++b) {
                const float d = f16_to_f32(blks[b].d);
                uint32_t qh = 0;
                std::memcpy(&qh, blks[b].qh, sizeof(qh));
                for (int j = 0; j < 32; ++j) {
                    const uint8_t q = blks[b].qs[j % 16];
                    const int v = ((j < 16) ? (q & 0x0F) : (q >> 4)) | (((qh >> j) & 1) << 4);
                    out[b * 32 + j] = d * static_cast<float>(v - 16);
                }
            }
            return true;
        }
        case GgmlType::NVFP4: {
            const auto* blks = reinterpret_cast<const BlockNvfp4*>(ptr);
            const __m512 lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, -0.0f, -1, -2, -3, -4, -6, -8, -12);
            for (int b = 0; b < n_cols / 64; ++b) {
                for (int s = 0; s < 4; ++s) { // 8 bytes: low nibbles are weights 0-7, high nibbles 8-15
                    const __m128i q  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blks[b].qs + s * 8));
                    const __m128i lo = _mm_and_si128(q, _mm_set1_epi8(0x0F));
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
                    const __m512i idx = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo, hi));
                    _mm512_storeu_ps(out + b * 64 + s * 16, _mm512_mul_ps(_mm512_permutexvar_ps(idx, lut), _mm512_set1_ps(nvfp4_scale(blks[b].d[s]))));
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool matvec_any(
    GgmlType type,
    const void* W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* x,
    float* y,
    int n_threads)
{
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t tsz = ggml_type_byte_size(type);
    const uint64_t row_bytes = (static_cast<uint64_t>(n_cols) / bs) * tsz;
    const uint8_t* W = static_cast<const uint8_t*>(W_base) + static_cast<uint64_t>(row_offset) * row_bytes;

    // Fast path: reuse our 512-bit ZMM VNNI + SpinPool for Q4_K / Q5_K / IQ4_XS!
    if ((type == GgmlType::IQ4_XS || type == GgmlType::Q4_K || type == GgmlType::Q5_K) && (n_cols % 256 == 0)) {
        std::vector<BlockQ8K> xq(static_cast<size_t>(n_cols / 256));
        quantize_fp32_to_q8k(x, xq.data(), 1, n_cols);
        return expert_gemm_vnni(type, W, xq.data(), y, n_rows, n_cols, 1, n_threads);
    }

    auto run_range = [&](int rb, int re) {
        switch (type) {
            case GgmlType::F32: {
                const auto* wf = reinterpret_cast<const float*>(W);
                for (int r = rb; r < re; ++r) y[r] = dot_f32_avx512(wf + static_cast<size_t>(r) * n_cols, x, n_cols);
                break;
            }
            case GgmlType::BF16: {
                const auto* wb = reinterpret_cast<const uint16_t*>(W);
                for (int r = rb; r < re; ++r) y[r] = dot_bf16_avx512(wb + static_cast<size_t>(r) * n_cols, x, n_cols);
                break;
            }
            case GgmlType::Q8_0: {
                const int nb = n_cols / 32;
                const auto* wq = reinterpret_cast<const BlockQ8_0*>(W);
                for (int r = rb; r < re; ++r) y[r] = dot_q8_0_avx512(wq + static_cast<size_t>(r) * nb, x, n_cols);
                break;
            }
            case GgmlType::Q6_K: {
                const int nb = n_cols / 256;
                const auto* wq = reinterpret_cast<const BlockQ6K*>(W);
                for (int r = rb; r < re; ++r) y[r] = dot_q6_k_scalar(wq + static_cast<size_t>(r) * nb, x, n_cols);
                break;
            }
            default:
                break;
        }
    };

    if (n_threads <= 1 || n_rows < 256) {
        run_range(0, n_rows);
    } else {
        int workers = std::min(n_threads, n_rows / 64);
        if (workers <= 1) {
            run_range(0, n_rows);
        } else {
            int chunk = (n_rows + workers - 1) / workers;
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(workers - 1));
            for (int w = 1; w < workers; ++w) {
                int rb = w * chunk;
                int re = std::min(n_rows, rb + chunk);
                if (rb < re) pool.emplace_back([&, rb, re]() { run_range(rb, re); });
            }
            run_range(0, std::min(n_rows, chunk));
            for (auto& th : pool) th.join();
        }
    }
    return true;
}

void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps) noexcept {
    float ss = dot_f32_avx512(x, x, n);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

void l2_norm_f32(float* x, int n, float eps) noexcept {
    float ss = dot_f32_avx512(x, x, n);
    float inv = 1.0f / std::sqrt(ss + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

} // namespace fermi
