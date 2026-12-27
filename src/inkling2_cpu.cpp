#include "fermi/inkling2_kernels.hpp"

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/dense_ops.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fermi {

namespace {

// 64 quantized activations with their own scale
struct alignas(64) ActBlock {
    int8_t  q[64];
    int32_t aux[16]; // per lane of 4: -offset * sum(q), or sum(q) for formats without an offset
    float   d;
};

// Each decoder unpacks 64 weights: weight = scale * (w - kOffset) - min.
// `w` is unsigned for vpdpbusd, and `scale` and `min` have one value per lane of 4 weights.

inline __m512 lanes_of_2(float a, float b) { // 32 weights each
    return _mm512_insertf32x8(_mm512_set1_ps(a), _mm256_set1_ps(b), 1);
}

inline float half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

inline __m512i lut16(__m128i t) { return _mm512_broadcast_i32x4(t); }

// Two groups of 16 bytes, each holding weights 0-15 in the low nibbles and 16-31 in the high ones
inline __m512i nibbles_16(const uint8_t* a, const uint8_t* b) {
    const __m128i qa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a)), qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    __m512i v = _mm512_castsi128_si512(qa);
    v = _mm512_inserti32x4(v, _mm_srli_epi16(qa, 4), 1);
    v = _mm512_inserti32x4(v, qb, 2);
    v = _mm512_inserti32x4(v, _mm_srli_epi16(qb, 4), 3);
    return _mm512_and_si512(v, _mm512_set1_epi8(0x0F));
}

inline __m512i iq4_values(__m512i idx) { // codebook + 128
    return _mm512_shuffle_epi8(lut16(_mm_setr_epi8(1, 24, 45, 63, 79, 93, 106, 118, static_cast<char>(129), static_cast<char>(141), static_cast<char>(153),
        static_cast<char>(166), static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241))), idx);
}

struct DecNvfp4 {
    static constexpr int kOffset = 12;
    static constexpr bool kMin = false;
    static void load(const void* row, int b, __m512i& w, __m512& scale, __m512&) {
        const BlockNvfp4& k = static_cast<const BlockNvfp4*>(row)[b];
        // Every 8 bytes hold weights 0-7 in the low nibbles and 8-15 in the high ones
        const __m512i q = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3),
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k.qs))));
        const __m512i idx = _mm512_and_si512(_mm512_srlv_epi64(q, _mm512_setr_epi64(0, 4, 0, 4, 0, 4, 0, 4)), _mm512_set1_epi8(0x0F));
        w = _mm512_shuffle_epi8(lut16(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)), idx);
        // An unsigned E4M3 shifted by 7 is an fp16 that is 2^8 too small. Halved because the weight table holds doubled values.
        int32_t d;
        std::memcpy(&d, k.d, 4);
        __m128i e = _mm_cvtsi32_si128(d);
        e = _mm_andnot_si128(_mm_cmpeq_epi8(e, _mm_set1_epi8(0x7F)), e);
        const __m128 s = _mm_mul_ps(_mm_cvtph_ps(_mm_slli_epi16(_mm_cvtepu8_epi16(e), 7)), _mm_set1_ps(128.0f));
        scale = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm512_castps128_ps512(s));
    }
};

// 6-bit scale and min of 32-weight sub-block j
inline void scale_min(const uint8_t* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <typename Block>
struct DecK { // Q4_K and Q5_K
    static constexpr int kOffset = 0;
    static constexpr bool kMin = true;
    static void load(const void* row, int b, __m512i& w, __m512& scale, __m512& min) {
        const Block& k = static_cast<const Block*>(row)[b / 4];
        const int c = b % 4;
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k.qs + c * 32));
        w = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1), _mm512_set1_epi8(0x0F));
        if constexpr (sizeof(Block) == sizeof(BlockQ5K)) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k.qh));
            const uint64_t lo = _mm256_test_epi8_mask(h, _mm256_set1_epi8(static_cast<char>(1 << (2 * c))));
            const uint64_t hi = _mm256_test_epi8_mask(h, _mm256_set1_epi8(static_cast<char>(2 << (2 * c))));
            w = _mm512_mask_add_epi8(w, lo | (hi << 32), w, _mm512_set1_epi8(16));
        }
        int s0, m0, s1, m1;
        scale_min(k.scales, 2 * c, s0, m0);
        scale_min(k.scales, 2 * c + 1, s1, m1);
        const float d = half(k.d), dm = half(k.dmin);
        scale = lanes_of_2(d * s0, d * s1);
        min = lanes_of_2(dm * m0, dm * m1);
    }
};

struct DecIq4Xs {
    static constexpr int kOffset = 128;
    static constexpr bool kMin = false;
    static void load(const void* row, int b, __m512i& w, __m512& scale, __m512&) {
        const BlockIq4Xs& k = static_cast<const BlockIq4Xs*>(row)[b / 4];
        const int c = b % 4;
        w = iq4_values(nibbles_16(k.qs + c * 32, k.qs + c * 32 + 16));
        const auto ls = [&](int j) { return static_cast<float>((((k.scales_l[j / 2] >> (4 * (j % 2))) & 15) | (((k.scales_h >> (2 * j)) & 3) << 4)) - 32); };
        const float d = half(k.d);
        scale = lanes_of_2(d * ls(2 * c), d * ls(2 * c + 1));
    }
};

struct DecIq4Nl {
    static constexpr int kOffset = 128;
    static constexpr bool kMin = false;
    static void load(const void* row, int b, __m512i& w, __m512& scale, __m512&) {
        const BlockIq4Nl* k = static_cast<const BlockIq4Nl*>(row) + b * 2;
        w = iq4_values(nibbles_16(k[0].qs, k[1].qs));
        scale = lanes_of_2(half(k[0].d), half(k[1].d));
    }
};

struct DecQ5_0 {
    static constexpr int kOffset = 16;
    static constexpr bool kMin = false;
    static void load(const void* row, int b, __m512i& w, __m512& scale, __m512&) {
        const BlockQ5_0* k = static_cast<const BlockQ5_0*>(row) + b * 2;
        uint32_t h0, h1;
        std::memcpy(&h0, k[0].qh, 4);
        std::memcpy(&h1, k[1].qh, 4);
        w = nibbles_16(k[0].qs, k[1].qs);
        w = _mm512_mask_add_epi8(w, h0 | (static_cast<uint64_t>(h1) << 32), w, _mm512_set1_epi8(16));
        scale = lanes_of_2(half(k[0].d), half(k[1].d));
    }
};

// out[t] = dot(row, x[t]) for N quantized vectors of nb blocks
template <typename Dec, int N>
void dot_row(const void* row, const ActBlock* const* x, int nb, float* out) {
    __m512 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m512i w;
        __m512 scale, min;
        Dec::load(row, b, w, scale, min);
        for (int t = 0; t < N; ++t) {
            const ActBlock& a = x[t][b];
            const __m512i aux = _mm512_load_si512(a.aux);
            const __m512 d = _mm512_set1_ps(a.d);
            const __m512i dot = _mm512_dpbusd_epi32(Dec::kMin ? _mm512_setzero_si512() : aux, w, _mm512_load_si512(a.q));
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_mul_ps(scale, d), acc[t]);
            if constexpr (Dec::kMin) acc[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(aux), _mm512_mul_ps(min, d), acc[t]);
        }
    }
    for (int t = 0; t < N; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template <typename Dec>
void dot_rows(const void* row, const ActBlock* const* x, int nb, float* out, int cnt) {
    int t = 0;
    for (; t + 8 <= cnt; t += 8) dot_row<Dec, 8>(row, x + t, nb, out + t);
    if (cnt - t >= 4) { dot_row<Dec, 4>(row, x + t, nb, out + t); t += 4; }
    if (cnt - t >= 2) { dot_row<Dec, 2>(row, x + t, nb, out + t); t += 2; }
    if (cnt - t >= 1) dot_row<Dec, 1>(row, x + t, nb, out + t);
}

struct Format {
    void (*dot)(const void* row, const ActBlock* const* x, int nb, float* out, int cnt) = nullptr;
    int offset = 0;
};

Format format_of(GgmlType type) {
    switch (type) {
        case GgmlType::NVFP4:  return {dot_rows<DecNvfp4>, DecNvfp4::kOffset};
        case GgmlType::Q4_K:   return {dot_rows<DecK<BlockQ4K>>, 0};
        case GgmlType::Q5_K:   return {dot_rows<DecK<BlockQ5K>>, 0};
        case GgmlType::IQ4_XS: return {dot_rows<DecIq4Xs>, DecIq4Xs::kOffset};
        case GgmlType::IQ4_NL: return {dot_rows<DecIq4Nl>, DecIq4Nl::kOffset};
        case GgmlType::Q5_0:   return {dot_rows<DecQ5_0>, DecQ5_0::kOffset};
        default:               return {};
    }
}

void quantize(const float* x, ActBlock* out, int nb, int offset) {
    for (int b = 0; b < nb; ++b, x += 64) {
        __m512 m = _mm512_setzero_ps();
        for (int i = 0; i < 64; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
        const float amax = _mm512_reduce_max_ps(m);
        const __m512 inv = _mm512_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        for (int i = 0; i < 64; i += 16)
            _mm_store_si128(reinterpret_cast<__m128i*>(out[b].q + i), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), inv))));
        const __m512i sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), _mm512_load_si512(out[b].q));
        _mm512_store_si512(out[b].aux, offset ? _mm512_mullo_epi32(sum, _mm512_set1_epi32(-offset)) : sum);
        out[b].d = amax / 127.0f;
    }
}

inline __m512 exp512(__m512 x) { // relative error ~2e-7
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    f = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), f);
    __m512 y = _mm512_set1_ps(1.0f / 720.0f);
    for (const float c : {1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(c));
    return _mm512_scalef_ps(y, n);
}

// 1 / (1 + exp(-x))
inline __m512 sigmoid512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

inline __m512 tanh512(__m512 x) { return _mm512_fmsub_ps(_mm512_set1_ps(2.0f), sigmoid512(_mm512_add_ps(x, x)), _mm512_set1_ps(1.0f)); }

// h = beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta), n <= 16
inline void situ(const InkShape& s, const float* g, const float* u, float scale, float* h, int n) {
    const __mmask16 k = static_cast<__mmask16>((1u << n) - 1u);
    const __m512 vs = _mm512_set1_ps(scale);
    const __m512 vg = _mm512_mul_ps(_mm512_maskz_loadu_ps(k, g), vs), vu = _mm512_mul_ps(_mm512_maskz_loadu_ps(k, u), vs);
    const __m512 a = _mm512_mul_ps(tanh512(_mm512_mul_ps(vg, _mm512_set1_ps(1.0f / s.situ_beta))), sigmoid512(vg));
    const __m512 b = tanh512(_mm512_mul_ps(vu, _mm512_set1_ps(1.0f / s.situ_linear_beta)));
    _mm512_mask_storeu_ps(h, k, _mm512_mul_ps(_mm512_mul_ps(a, b), _mm512_set1_ps(s.situ_beta * s.situ_linear_beta)));
}

size_t row_bytes(GgmlType t, int cols) {
    return static_cast<size_t>(cols) / static_cast<size_t>(ggml_type_block_size(t)) * static_cast<size_t>(ggml_type_byte_size(t));
}

// Buffers that keep their memory between calls
struct Scratch {
    std::vector<ActBlock> xq, hq;
    std::vector<float> h;
    std::vector<int> first;
};

} // namespace

bool ink_cpu_supports(GgmlType type) { return format_of(type).dot != nullptr; }

void ink_cpu_experts(const InkShape& s, const InkCpuJob* jobs, int n_jobs, const float* X, float* Y, int T) {
    const int N = s.n_embd, F = s.n_ff, nbx = N / 64, nbh = F / 64;
    std::memset(Y, 0, static_cast<size_t>(T) * N * sizeof(float));
    if (n_jobs <= 0) return;

    static Scratch sc;
    sc.first.resize(static_cast<size_t>(n_jobs));
    int pairs = 0;
    for (int j = 0; j < n_jobs; ++j) {
        sc.first[static_cast<size_t>(j)] = pairs;
        pairs += jobs[j].cnt;
    }
    const auto grow = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(sc.xq, static_cast<size_t>(T) * nbx);
    grow(sc.hq, static_cast<size_t>(pairs) * nbh);
    grow(sc.h, static_cast<size_t>(pairs) * F);

    // Experts of one layer share their formats
    const GgmlType t_gu = jobs[0].expert.t_gate_up, t_dn = jobs[0].expert.t_down;
    const Format gu = format_of(t_gu), dn = format_of(t_dn);
    const size_t gu_row = row_bytes(t_gu, N), dn_row = row_bytes(t_dn, F);

    const auto quantize_x = [&](int a, int b) { for (int t = a; t < b; ++t) quantize(X + static_cast<size_t>(t) * N, &sc.xq[static_cast<size_t>(t) * nbx], nbx, gu.offset); };
    const auto quantize_h = [&](int a, int b) { for (int p = a; p < b; ++p) quantize(&sc.h[static_cast<size_t>(p) * F], &sc.hq[static_cast<size_t>(p) * nbh], nbh, dn.offset); };

    if (T < 16) quantize_x(0, T);
    else cpu_parallel_items(T, quantize_x);

    // Both phases give each thread the same row range of every expert. That balances the load whatever the token counts
    // are, and lets the down phase add straight into Y because no two threads share an output element.
    cpu_parallel_items(F / 16, [&](int a, int b) {
        thread_local std::vector<const ActBlock*> x;
        thread_local std::vector<float> g, u;
        for (int j = 0; j < n_jobs; ++j) {
            const InkCpuJob& job = jobs[j];
            const size_t cnt = static_cast<size_t>(job.cnt);
            grow(x, cnt); grow(g, cnt); grow(u, cnt);
            for (size_t i = 0; i < cnt; ++i) x[i] = &sc.xq[static_cast<size_t>(job.tok[i]) * nbx];
            const auto* w = static_cast<const uint8_t*>(job.expert.gate_up);
            float* h = &sc.h[static_cast<size_t>(sc.first[static_cast<size_t>(j)]) * F];
            // Gate values wait in h until the matching up rows are done; reading each matrix in one run helps the prefetcher
            for (int r = a * 16; r < b * 16; ++r) {
                gu.dot(w + static_cast<size_t>(r) * gu_row, x.data(), nbx, g.data(), job.cnt);
                for (size_t i = 0; i < cnt; ++i) h[i * F + r] = g[i];
            }
            thread_local std::vector<float> ub;
            grow(ub, cnt * 16);
            for (int r0 = a * 16; r0 < b * 16; r0 += 16) {
                for (int k = 0; k < 16; ++k) {
                    gu.dot(w + static_cast<size_t>(F + r0 + k) * gu_row, x.data(), nbx, u.data(), job.cnt);
                    for (size_t i = 0; i < cnt; ++i) ub[i * 16 + k] = u[i];
                }
                for (size_t i = 0; i < cnt; ++i) situ(s, h + i * F + r0, ub.data() + i * 16, job.expert.gate_up_scale, h + i * F + r0, 16);
            }
        }
    });

    if (pairs < 16) quantize_h(0, pairs);
    else cpu_parallel_items(pairs, quantize_h);

    cpu_parallel_items(N / 16, [&](int a, int b) {
        thread_local std::vector<const ActBlock*> x;
        thread_local std::vector<float> y;
        for (int j = 0; j < n_jobs; ++j) {
            const InkCpuJob& job = jobs[j];
            const size_t cnt = static_cast<size_t>(job.cnt);
            grow(x, cnt); grow(y, cnt);
            for (size_t i = 0; i < cnt; ++i) x[i] = &sc.hq[(static_cast<size_t>(sc.first[static_cast<size_t>(j)]) + i) * nbh];
            const auto* w = static_cast<const uint8_t*>(job.expert.down);
            for (int r = a * 16; r < b * 16; ++r) {
                dn.dot(w + static_cast<size_t>(r) * dn_row, x.data(), nbh, y.data(), job.cnt);
                for (size_t i = 0; i < cnt; ++i) Y[static_cast<size_t>(job.tok[i]) * N + r] += job.weight[i] * y[i];
            }
        }
    });
}

} // namespace fermi
