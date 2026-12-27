#include "fermi/cpu_quant_vnni.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fermi {

namespace {

inline float fp16_to_fp32(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

// Shifted unsigned LUT: kIq4NlLut[i] + 128 in [1, 241] for AVX-512 VNNI vpdpbusd (u8 * s8 -> s32)
// Duplicated across all four 128-bit lanes of a 512-bit ZMM register for single-instruction _mm512_shuffle_epi8!
alignas(64) inline constexpr uint8_t kIq4NlLutU8_64[64] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
};

// Persistent low-latency spin-barrier thread pool (zero OS thread-spawn overhead per GEMM!)
class SpinPool {
public:
    explicit SpinPool(int max_workers) : max_workers_(std::max(1, max_workers)) {
#ifdef _WIN32
        // Windows 11 may put a windowless server in efficiency mode (low clocks). Opt out.
        PROCESS_POWER_THROTTLING_STATE pt{};
        pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt));
#endif
        workers_.reserve(static_cast<size_t>(max_workers_ - 1));
        for (int w = 1; w < max_workers_; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~SpinPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }
        for (auto& th : workers_) th.join();
    }

    template <typename Fn>
    void parallel_items(int n_items, Fn&& fn) {
        int active = std::min(std::max(1, n_items), max_workers_);
        if (active <= 1) {
            for (int i = 0; i < n_items; ++i) fn(i, i + 1);
            return;
        }
        active_workers_ = active;
        total_rows_ = n_items;
        current_fn_ = &fn;
        invoker_ = [](const void* f, int rb, int re) {
            (*static_cast<const Fn*>(f))(rb, re);
        };
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }

        const int chunk = (n_items + active - 1) / active;
        fn(0, std::min(n_items, chunk));

        while (done_.load(std::memory_order_acquire) < (max_workers_ - 1)) {
            _mm_pause();
        }
    }

    template <typename Fn>
    void parallel_for(int n_rows, int n_threads, Fn&& fn) {
        int active = std::min({std::max(1, n_threads), max_workers_, std::max(1, n_rows)});
        if (active <= 1 || n_rows < 64) {
            fn(0, n_rows);
            return;
        }
        active_workers_ = active;
        total_rows_ = n_rows;
        current_fn_ = &fn;
        invoker_ = [](const void* f, int rb, int re) {
            (*static_cast<const Fn*>(f))(rb, re);
        };
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }

        const int chunk = (n_rows + active - 1) / active;
        fn(0, std::min(n_rows, chunk));

        while (done_.load(std::memory_order_acquire) < (max_workers_ - 1)) {
            _mm_pause();
        }
    }

private:
    void worker_loop(int wid) {
#ifdef _WIN32
        // Every parallel section waits for its slowest worker, so one preempted worker stalls the whole decode step.
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        int last_ep = 0;
        while (true) {
            int spin = 0;
            int ep = epoch_.load(std::memory_order_acquire);
            while (ep == last_ep) {
                if (++spin < 50000) {
                    _mm_pause();
                } else {
                    std::unique_lock<std::mutex> lk(sleep_mtx_);
                    sleeping_.fetch_add(1, std::memory_order_release);
                    sleep_cv_.wait(lk, [&]() {
                        return epoch_.load(std::memory_order_acquire) != last_ep ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_.fetch_sub(1, std::memory_order_release);
                    spin = 0;
                }
                ep = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            last_ep = ep;
            if (wid < active_workers_) {
                const int chunk = (total_rows_ + active_workers_ - 1) / active_workers_;
                const int rb = wid * chunk;
                const int re = std::min(total_rows_, rb + chunk);
                if (rb < re) invoker_(current_fn_, rb, re);
            }
            // Idle workers report too. Otherwise one that wakes late could mistake the next job for this one and run it twice.
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    int max_workers_;
    int active_workers_ = 1;
    int total_rows_ = 0;
    const void* current_fn_ = nullptr;
    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
    std::atomic<int> sleeping_{0};
    void (*invoker_)(const void*, int, int) = nullptr;
    std::atomic<int> epoch_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;
};

SpinPool& global_pool() {
    static SpinPool pool(8); // 8 physical Zen 4 cores -> zero SMT contention or WDDM starvation
    return pool;
}

// i32 lanes {j, j, ... (8x), j+1, ... (8x)} for the sub-block pair (2p, 2p+1) held by one ZMM of 64 weights.
alignas(64) inline constexpr int32_t kPairIdx[4][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
};

inline __m512i pair_scales(__m512i sc8, int p) {
    return _mm512_permutexvar_epi32(_mm512_load_si512(kPairIdx[p]), sc8);
}

// Q4_K / Q5_K 6-bit scales and mins, 8 x i32 each.
inline void unpack_scales_k4(const uint8_t* q, __m512i& sc8, __m256i& mn8) {
    uint32_t a, b, h;
    std::memcpy(&a, q, 4);
    std::memcpy(&b, q + 4, 4);
    std::memcpy(&h, q + 8, 4);
    const uint32_t sc_hi = (h & 0x0F0F0F0Fu)        | (((a >> 6) & 0x03030303u) << 4);
    const uint32_t mn_hi = ((h >> 4) & 0x0F0F0F0Fu) | (((b >> 6) & 0x03030303u) << 4);
    const uint64_t sc = (a & 0x3F3F3F3Fu) | (static_cast<uint64_t>(sc_hi) << 32);
    const uint64_t mn = (b & 0x3F3F3F3Fu) | (static_cast<uint64_t>(mn_hi) << 32);
    sc8 = _mm512_castsi256_si512(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(sc))));
    mn8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(mn)));
}

// Sum of each 32-weight sub-block of a quantized input block, 8 x i32.
inline __m256i sub_block_sums(const BlockQ8K& xb) {
    return _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums)), _mm256_set1_epi16(1));
}

inline float reduce8(__m256 v) {
    return _mm512_reduce_add_ps(_mm512_insertf32x8(_mm512_setzero_ps(), v, 0));
}

// exp(x), relative error ~2e-7
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    f = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), f);
    __m512 y = _mm512_set1_ps(1.0f / 720.0f);
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(1.0f / 120.0f));
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(1.0f / 24.0f));
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(1.0f / 6.0f));
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(0.5f));
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(1.0f));
    y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(y, n);
}

// g[i] = silu(g[i]) * u[i]
inline void silu_mul_inplace(float* g, const float* u, int n) {
    for (int i = 0; i < n; i += 16) {
        const __mmask16 k = (n - i >= 16) ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << (n - i)) - 1u);
        const __m512 vg = _mm512_maskz_loadu_ps(k, g + i);
        const __m512 den = _mm512_add_ps(_mm512_set1_ps(1.0f), exp512(_mm512_sub_ps(_mm512_setzero_ps(), vg)));
        _mm512_mask_storeu_ps(g + i, k, _mm512_mul_ps(_mm512_div_ps(vg, den), _mm512_maskz_loadu_ps(k, u + i)));
    }
}

// ---------------------------------------------------------------------------
// 1. IQ4_XS x Q8_K TRUE 512-bit ZMM AVX-512 VNNI (2 sub-blocks / 64 weights per vpdpbusd!)
//    Zero horizontal reductions inside the inner loop!
// ---------------------------------------------------------------------------
template <int TFixed>
void iq4_xs_vnni_rows(
    const BlockIq4Xs* __restrict W,
    const BlockQ8K* __restrict Xq,
    float* __restrict Y,
    int row_begin,
    int row_end,
    int n_cols,
    int n_rows) noexcept
{
    const int nb = n_cols / 256;
    const __m512i lut64   = _mm512_load_si512(kIq4NlLutU8_64);
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);

    // The LUT stores weight + 128, so every dot is too large by 128 * sum(x). That excess is the same for all rows:
    // start each vpdpbusd from its negative instead of correcting per block.
    thread_local std::vector<__m512i> neg_corr;
    neg_corr.resize(static_cast<size_t>(TFixed) * nb * 4);
    for (int t = 0; t < TFixed; ++t) {
        for (int b = 0; b < nb; ++b) {
            for (int p = 0; p < 4; ++p) {
                const __m512i x64 = _mm512_loadu_si512(Xq[static_cast<size_t>(t) * nb + b].qs + p * 64);
                neg_corr[(static_cast<size_t>(t) * nb + b) * 4 + p] = _mm512_sub_epi32(
                    _mm512_setzero_si512(), _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(static_cast<char>(-128)), x64));
            }
        }
    }
    const __m512i* const corr = neg_corr.data();

    for (int r = row_begin; r < row_end; ++r) {
        const BlockIq4Xs* row_w = W + static_cast<size_t>(r) * nb;
        __m512 acc_f[TFixed];
        for (int t = 0; t < TFixed; ++t) acc_f[t] = _mm512_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const BlockIq4Xs& blk = row_w[b];
            const float dw = fp16_to_fp32(blk.d);
            const uint16_t sh = blk.scales_h;

            // 8 sub-block scales: 4 low bits from scales_l, 2 high bits from scales_h, biased by 32
            uint32_t sl;
            std::memcpy(&sl, blk.scales_l, 4);
            const uint64_t ls_u8 = _pdep_u64(sl, 0x0F0F0F0F0F0F0F0FULL) | _pdep_u64(sh, 0x3030303030303030ULL);
            const __m512i ls8 = _mm512_castsi256_si512(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(ls_u8))), _mm256_set1_epi32(32)));

            // Accumulate weighted int32 dot products in a ZMM register (no inner hsum!)
            __m512i sum_i32[TFixed];
            for (int t = 0; t < TFixed; ++t) sum_i32[t] = _mm512_setzero_si512();

            // Process 2 sub-blocks (64 weights = 32 packed bytes) at once in 512-bit ZMM!
            for (int p = 0; p < 4; ++p) {
                const int ib0 = 2 * p;
                const int ib1 = 2 * p + 1;

                // Load 32 bytes (16B for ib0, 16B for ib1) -> expand into 64 bytes:
                // lane0: ib0_lo (16B), lane1: ib0_hi (16B), lane2: ib1_lo (16B), lane3: ib1_hi (16B)
                const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + ib0 * 16));
                const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + ib1 * 16));
                const __m128i q0_hi = _mm_srli_epi16(q0, 4);
                const __m128i q1_hi = _mm_srli_epi16(q1, 4);

                __m512i idx = _mm512_castsi128_si512(q0);
                idx = _mm512_inserti32x4(idx, q0_hi, 1);
                idx = _mm512_inserti32x4(idx, q1,    2);
                idx = _mm512_inserti32x4(idx, q1_hi, 3);
                const __m512i w64 = _mm512_shuffle_epi8(lut64, _mm512_and_si512(idx, mask_lo));

                const __m512i vls = pair_scales(ls8, p);

                for (int t = 0; t < TFixed; ++t) {
                    const BlockQ8K& xb = Xq[static_cast<size_t>(t) * nb + b];
                    const __m512i x64 = _mm512_loadu_si512(xb.qs + p * 64);
                    const __m512i dot16 = _mm512_dpbusd_epi32(corr[(static_cast<size_t>(t) * nb + b) * 4 + p], w64, x64);
                    sum_i32[t] = _mm512_add_epi32(sum_i32[t], _mm512_mullo_epi32(dot16, vls));
                }
            }

            for (int t = 0; t < TFixed; ++t) {
                const float scale_b = dw * Xq[static_cast<size_t>(t) * nb + b].d;
                acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum_i32[t]), _mm512_set1_ps(scale_b), acc_f[t]);
            }
        }

        for (int t = 0; t < TFixed; ++t) {
            Y[static_cast<size_t>(t) * n_rows + r] += _mm512_reduce_add_ps(acc_f[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q4_K x Q8_K TRUE 512-bit ZMM AVX-512 VNNI (zero inner hsum!)
// ---------------------------------------------------------------------------
template <int TFixed>
void q4_k_vnni_rows(
    const BlockQ4K* __restrict W,
    const BlockQ8K* __restrict Xq,
    float* __restrict Y,
    int row_begin,
    int row_end,
    int n_cols,
    int n_rows) noexcept
{
    const int nb = n_cols / 256;
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);

    for (int r = row_begin; r < row_end; ++r) {
        const BlockQ4K* row_w = W + static_cast<size_t>(r) * nb;
        __m512 acc_f[TFixed];
        __m256 acc_min[TFixed];
        for (int t = 0; t < TFixed; ++t) {
            acc_f[t] = _mm512_setzero_ps();
            acc_min[t] = _mm256_setzero_ps();
        }

        for (int b = 0; b < nb; ++b) {
            const BlockQ4K& blk = row_w[b];
            const float dw = fp16_to_fp32(blk.d);
            const float dmin = fp16_to_fp32(blk.dmin);

            __m512i sc8;
            __m256i mn8;
            unpack_scales_k4(blk.scales, sc8, mn8);

            __m512i sum_pos[TFixed];
            for (int t = 0; t < TFixed; ++t) sum_pos[t] = _mm512_setzero_si512();

            // 4 chunks of 32 bytes -> 64 weights per ZMM vpdpbusd (low 32B = j0, high 32B = j1)
            for (int c = 0; c < 4; ++c) {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                const __m256i q32_hi = _mm256_srli_epi16(q32, 4);
                const __m512i w64 = _mm512_and_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(q32), q32_hi, 1),
                    mask_lo);

                const __m512i vsc = pair_scales(sc8, c);

                for (int t = 0; t < TFixed; ++t) {
                    const BlockQ8K& xb = Xq[static_cast<size_t>(t) * nb + b];
                    const __m512i x64 = _mm512_loadu_si512(xb.qs + c * 64);
                    const __m512i dot16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x64);
                    sum_pos[t] = _mm512_add_epi32(sum_pos[t], _mm512_mullo_epi32(dot16, vsc));
                }
            }

            for (int t = 0; t < TFixed; ++t) {
                const BlockQ8K& xb = Xq[static_cast<size_t>(t) * nb + b];
                const float dx = xb.d;
                acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum_pos[t]), _mm512_set1_ps(dx * dw), acc_f[t]);
                acc_min[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(mn8, sub_block_sums(xb))), _mm256_set1_ps(dx * dmin), acc_min[t]);
            }
        }

        for (int t = 0; t < TFixed; ++t) {
            Y[static_cast<size_t>(t) * n_rows + r] = _mm512_reduce_add_ps(acc_f[t]) - reduce8(acc_min[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Q5_K x Q8_K TRUE 512-bit ZMM AVX-512 VNNI (zero inner hsum!)
// ---------------------------------------------------------------------------
template <int TFixed>
void q5_k_vnni_rows(
    const BlockQ5K* __restrict W,
    const BlockQ8K* __restrict Xq,
    float* __restrict Y,
    int row_begin,
    int row_end,
    int n_cols,
    int n_rows) noexcept
{
    const int nb = n_cols / 256;
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);
    const __m256i bit16   = _mm256_set1_epi8(16);

    for (int r = row_begin; r < row_end; ++r) {
        const BlockQ5K* row_w = W + static_cast<size_t>(r) * nb;
        __m512 acc_f[TFixed];
        __m256 acc_min[TFixed];
        for (int t = 0; t < TFixed; ++t) {
            acc_f[t] = _mm512_setzero_ps();
            acc_min[t] = _mm256_setzero_ps();
        }

        for (int b = 0; b < nb; ++b) {
            const BlockQ5K& blk = row_w[b];
            const float dw = fp16_to_fp32(blk.d);
            const float dmin = fp16_to_fp32(blk.dmin);

            __m512i sc8;
            __m256i mn8;
            unpack_scales_k4(blk.scales, sc8, mn8);

            const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));

            __m512i sum_pos[TFixed];
            for (int t = 0; t < TFixed; ++t) sum_pos[t] = _mm512_setzero_si512();

            for (int c = 0; c < 4; ++c) {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                const __m256i m0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * c)));
                const __m256i m1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * c + 1)));
                const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, m0), m0), bit16);
                const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, m1), m1), bit16);

                const __m512i q64 = _mm512_and_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(q32), _mm256_srli_epi16(q32, 4), 1),
                    mask_lo);
                const __m512i h64 = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
                const __m512i w64 = _mm512_or_si512(q64, h64);

                const __m512i vsc = pair_scales(sc8, c);

                for (int t = 0; t < TFixed; ++t) {
                    const BlockQ8K& xb = Xq[static_cast<size_t>(t) * nb + b];
                    const __m512i x64 = _mm512_loadu_si512(xb.qs + c * 64);
                    const __m512i dot16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x64);
                    sum_pos[t] = _mm512_add_epi32(sum_pos[t], _mm512_mullo_epi32(dot16, vsc));
                }
            }

            for (int t = 0; t < TFixed; ++t) {
                const BlockQ8K& xb = Xq[static_cast<size_t>(t) * nb + b];
                const float dx = xb.d;
                acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum_pos[t]), _mm512_set1_ps(dx * dw), acc_f[t]);
                acc_min[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(mn8, sub_block_sums(xb))), _mm256_set1_ps(dx * dmin), acc_min[t]);
            }
        }

        for (int t = 0; t < TFixed; ++t) {
            Y[static_cast<size_t>(t) * n_rows + r] = _mm512_reduce_add_ps(acc_f[t]) - reduce8(acc_min[t]);
        }
    }
}

} // namespace

void quantize_fp32_to_q8k(const float* X, BlockQ8K* Q, int T, int n_cols) {
    const int nb = n_cols / 256;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * n_cols;
        BlockQ8K* qt = Q + static_cast<size_t>(t) * nb;
        for (int b = 0; b < nb; ++b) {
            const float* src = xt + b * 256;
            __m512 vmax = _mm512_setzero_ps();
            for (int i = 0; i < 256; i += 16) vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(src + i)));
            const float amax = _mm512_reduce_max_ps(vmax);
            if (amax == 0.0f) {
                qt[b].d = 0.0f;
                std::memset(qt[b].qs, 0, 256);
                std::memset(qt[b].bsums, 0, sizeof(qt[b].bsums));
                continue;
            }
            const float d = amax / 127.0f;
            const float id = 127.0f / amax;
            qt[b].d = d;
            for (int g = 0; g < 16; ++g) {
                __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src + g * 16), _mm512_set1_ps(id)));
                v = _mm512_max_epi32(_mm512_min_epi32(v, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(qt[b].qs + g * 16), _mm512_cvtepi32_epi8(v));
                qt[b].bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(v));
            }
        }
    }
}

void q4_k_gemm_scalar(const BlockQ4K* W, const float* X, float* Y, int n_rows, int n_cols, int T) {
    const int nb = n_cols / 256;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * n_cols;
        float* yt = Y + static_cast<size_t>(t) * n_rows;
        for (int r = 0; r < n_rows; ++r) {
            const BlockQ4K* rw = W + static_cast<size_t>(r) * nb;
            float sum = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const BlockQ4K& blk = rw[b];
                const float d = fp16_to_fp32(blk.d);
                const float dmin = fp16_to_fp32(blk.dmin);
                int is = 0;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is++, blk.scales, sc1, m1);
                    get_scale_min_k4(is++, blk.scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    const uint8_t* q = blk.qs + c * 32;
                    const float* x0 = xt + b * 256 + c * 64;
                    const float* x1 = x0 + 32;
                    for (int l = 0; l < 32; ++l) {
                        sum += (d1 * static_cast<float>(q[l] & 0x0F) - min1) * x0[l];
                        sum += (d2 * static_cast<float>(q[l] >> 4)   - min2) * x1[l];
                    }
                }
            }
            yt[r] = sum;
        }
    }
}

void q5_k_gemm_scalar(const BlockQ5K* W, const float* X, float* Y, int n_rows, int n_cols, int T) {
    const int nb = n_cols / 256;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * n_cols;
        float* yt = Y + static_cast<size_t>(t) * n_rows;
        for (int r = 0; r < n_rows; ++r) {
            const BlockQ5K* rw = W + static_cast<size_t>(r) * nb;
            float sum = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const BlockQ5K& blk = rw[b];
                const float d = fp16_to_fp32(blk.d);
                const float dmin = fp16_to_fp32(blk.dmin);
                int is = 0;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is++, blk.scales, sc1, m1);
                    get_scale_min_k4(is++, blk.scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    const uint8_t* q = blk.qs + c * 32;
                    const float* x0 = xt + b * 256 + c * 64;
                    const float* x1 = x0 + 32;
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                    const uint8_t u2 = static_cast<uint8_t>(1u << (2 * c + 1));
                    for (int l = 0; l < 32; ++l) {
                        int v1 = (q[l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0);
                        int v2 = (q[l] >> 4)   + ((blk.qh[l] & u2) ? 16 : 0);
                        sum += (d1 * static_cast<float>(v1) - min1) * x0[l];
                        sum += (d2 * static_cast<float>(v2) - min2) * x1[l];
                    }
                }
            }
            yt[r] = sum;
        }
    }
}

void iq4_xs_q8k_vnni(const BlockIq4Xs* W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads) {
    std::memset(Y, 0, static_cast<size_t>(T) * n_rows * sizeof(float));
    global_pool().parallel_for(n_rows, n_threads, [&](int rb, int re) {
        switch (T) {
            case 1: iq4_xs_vnni_rows<1>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 2: iq4_xs_vnni_rows<2>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 4: iq4_xs_vnni_rows<4>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 8: iq4_xs_vnni_rows<8>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            default: {
                const int nb = n_cols / 256;
                for (int off = 0; off < T; ) {
                    int ch = (T - off >= 4) ? 4 : 1;
                    if (ch == 4) iq4_xs_vnni_rows<4>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    else         iq4_xs_vnni_rows<1>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    off += ch;
                }
                break;
            }
        }
    });
}

void q4_k_q8k_vnni(const BlockQ4K* W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads) {
    global_pool().parallel_for(n_rows, n_threads, [&](int rb, int re) {
        switch (T) {
            case 1: q4_k_vnni_rows<1>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 2: q4_k_vnni_rows<2>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 4: q4_k_vnni_rows<4>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 8: q4_k_vnni_rows<8>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            default: {
                const int nb = n_cols / 256;
                for (int off = 0; off < T; ) {
                    int ch = (T - off >= 4) ? 4 : 1;
                    if (ch == 4) q4_k_vnni_rows<4>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    else         q4_k_vnni_rows<1>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    off += ch;
                }
                break;
            }
        }
    });
}

void q5_k_q8k_vnni(const BlockQ5K* W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T, int n_threads) {
    global_pool().parallel_for(n_rows, n_threads, [&](int rb, int re) {
        switch (T) {
            case 1: q5_k_vnni_rows<1>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 2: q5_k_vnni_rows<2>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 4: q5_k_vnni_rows<4>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            case 8: q5_k_vnni_rows<8>(W, Xq, Y, rb, re, n_cols, n_rows); break;
            default: {
                const int nb = n_cols / 256;
                for (int off = 0; off < T; ) {
                    int ch = (T - off >= 4) ? 4 : 1;
                    if (ch == 4) q5_k_vnni_rows<4>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    else         q5_k_vnni_rows<1>(W, Xq + static_cast<size_t>(off) * nb, Y + static_cast<size_t>(off) * n_rows, rb, re, n_cols, n_rows);
                    off += ch;
                }
                break;
            }
        }
    });
}

bool expert_gemm_vnni(
    GgmlType type,
    const void* W,
    const BlockQ8K* Xq,
    float* Y,
    int n_rows,
    int n_cols,
    int T,
    int n_threads)
{
    switch (type) {
        case GgmlType::IQ4_XS:
            iq4_xs_q8k_vnni(static_cast<const BlockIq4Xs*>(W), Xq, Y, n_rows, n_cols, T, n_threads);
            return true;
        case GgmlType::Q4_K:
            q4_k_q8k_vnni(static_cast<const BlockQ4K*>(W), Xq, Y, n_rows, n_cols, T, n_threads);
            return true;
        case GgmlType::Q5_K:
            q5_k_q8k_vnni(static_cast<const BlockQ5K*>(W), Xq, Y, n_rows, n_cols, T, n_threads);
            return true;
        default:
            return false;
    }
}

void run_cold_experts_parallel_vnni(
    const ColdExpertJob* jobs,
    int n_jobs,
    const float* x,
    float* y_out,
    int n_embd,
    int n_ff)
{
    std::memset(y_out, 0, static_cast<size_t>(n_embd) * sizeof(float));
    if (n_jobs <= 0) return;

    alignas(64) BlockQ8K xq[16];
    quantize_fp32_to_q8k(x, xq, 1, n_embd);

    const int capped = std::min(n_jobs, 8);
    alignas(64) float gates[8][512];
    alignas(64) float ups[8][512];
    alignas(64) BlockQ8K hqs[8][4];
    alignas(64) float partials[8][2048];

    // Phase A: Spread ALL (capped * n_ff) gate+up rows evenly across all 8 Zen 4 cores!
    // Even if only 1 or 2 experts miss VRAM, all 8 physical cores work at 100%!
    const int total_gu_rows = capped * n_ff;
    global_pool().parallel_for(total_gu_rows, 8, [&](int rb, int re) {
        int cur = rb;
        while (cur < re) {
            int e = cur / n_ff;
            int r0 = cur % n_ff;
            int r1 = std::min(n_ff, r0 + (re - cur));
            const auto& j = jobs[e];

            if (j.t_gate == GgmlType::IQ4_XS) {
                std::memset(gates[e] + r0, 0, static_cast<size_t>(r1 - r0) * sizeof(float));
                iq4_xs_vnni_rows<1>(static_cast<const BlockIq4Xs*>(j.w_gate), xq, gates[e], r0, r1, n_embd, n_ff);
            } else if (j.t_gate == GgmlType::Q4_K) {
                q4_k_vnni_rows<1>(static_cast<const BlockQ4K*>(j.w_gate), xq, gates[e], r0, r1, n_embd, n_ff);
            } else if (j.t_gate == GgmlType::Q5_K) {
                q5_k_vnni_rows<1>(static_cast<const BlockQ5K*>(j.w_gate), xq, gates[e], r0, r1, n_embd, n_ff);
            }

            if (j.t_up == GgmlType::IQ4_XS) {
                std::memset(ups[e] + r0, 0, static_cast<size_t>(r1 - r0) * sizeof(float));
                iq4_xs_vnni_rows<1>(static_cast<const BlockIq4Xs*>(j.w_up), xq, ups[e], r0, r1, n_embd, n_ff);
            } else if (j.t_up == GgmlType::Q4_K) {
                q4_k_vnni_rows<1>(static_cast<const BlockQ4K*>(j.w_up), xq, ups[e], r0, r1, n_embd, n_ff);
            } else if (j.t_up == GgmlType::Q5_K) {
                q5_k_vnni_rows<1>(static_cast<const BlockQ5K*>(j.w_up), xq, ups[e], r0, r1, n_embd, n_ff);
            }

            silu_mul_inplace(gates[e] + r0, ups[e] + r0, r1 - r0);
            cur += (r1 - r0);
        }
    });

    for (int e = 0; e < capped; ++e) {
        quantize_fp32_to_q8k(gates[e], hqs[e], 1, n_ff);
    }

    // Phase B: Spread ALL (capped * n_embd) down rows evenly across all 8 Zen 4 cores!
    const int total_d_rows = capped * n_embd;
    global_pool().parallel_for(total_d_rows, 8, [&](int rb, int re) {
        int cur = rb;
        while (cur < re) {
            int e = cur / n_embd;
            int r0 = cur % n_embd;
            int r1 = std::min(n_embd, r0 + (re - cur));
            const auto& j = jobs[e];
            if (j.t_down == GgmlType::Q4_K) {
                q4_k_vnni_rows<1>(static_cast<const BlockQ4K*>(j.w_down), hqs[e], partials[e], r0, r1, n_ff, n_embd);
            } else if (j.t_down == GgmlType::IQ4_XS) {
                std::memset(partials[e] + r0, 0, static_cast<size_t>(r1 - r0) * sizeof(float));
                iq4_xs_vnni_rows<1>(static_cast<const BlockIq4Xs*>(j.w_down), hqs[e], partials[e], r0, r1, n_ff, n_embd);
            } else if (j.t_down == GgmlType::Q5_K) {
                q5_k_vnni_rows<1>(static_cast<const BlockQ5K*>(j.w_down), hqs[e], partials[e], r0, r1, n_ff, n_embd);
            }
            cur += (r1 - r0);
        }
    });

    for (int idx = 0; idx < capped; ++idx) {
        const __m512 vw = _mm512_set1_ps(jobs[idx].weight);
        for (int i = 0; i < n_embd; i += 16) {
            __m512 dst = _mm512_loadu_ps(y_out + i);
            __m512 src = _mm512_load_ps(partials[idx] + i);
            _mm512_storeu_ps(y_out + i, _mm512_fmadd_ps(src, vw, dst));
        }
    }
}

static void vnni_rows_any_t(GgmlType type, const void* W, const BlockQ8K* Xq, float* Y, int n_rows, int n_cols, int T) {
    const int nb = n_cols / 256;
    if (type == GgmlType::IQ4_XS) {
        std::memset(Y, 0, static_cast<size_t>(T) * n_rows * sizeof(float));
    }
    for (int off = 0; off < T; ) {
        int rem = T - off;
        int ch = (rem >= 8) ? 8 : (rem >= 4) ? 4 : (rem >= 2) ? 2 : 1;
        const BlockQ8K* xq_off = Xq + static_cast<size_t>(off) * nb;
        float* y_off = Y + static_cast<size_t>(off) * n_rows;
        if (type == GgmlType::IQ4_XS) {
            auto w = static_cast<const BlockIq4Xs*>(W);
            if      (ch == 8) iq4_xs_vnni_rows<8>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 4) iq4_xs_vnni_rows<4>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 2) iq4_xs_vnni_rows<2>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else              iq4_xs_vnni_rows<1>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
        } else if (type == GgmlType::Q4_K) {
            auto w = static_cast<const BlockQ4K*>(W);
            if      (ch == 8) q4_k_vnni_rows<8>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 4) q4_k_vnni_rows<4>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 2) q4_k_vnni_rows<2>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else              q4_k_vnni_rows<1>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
        } else if (type == GgmlType::Q5_K) {
            auto w = static_cast<const BlockQ5K*>(W);
            if      (ch == 8) q5_k_vnni_rows<8>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 4) q5_k_vnni_rows<4>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else if (ch == 2) q5_k_vnni_rows<2>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
            else              q5_k_vnni_rows<1>(w, xq_off, y_off, 0, n_rows, n_cols, n_rows);
        }
        off += ch;
    }
}

static void vnni_rows_range_t(
    GgmlType type, const void* W, const BlockQ8K* Xq, float* Y,
    int row0, int row1, int n_rows, int n_cols, int T)
{
    if (type == GgmlType::IQ4_XS) {
        for (int t = 0; t < T; ++t) {
            std::memset(Y + static_cast<size_t>(t) * n_rows + row0, 0, static_cast<size_t>(row1 - row0) * sizeof(float));
        }
    }
    const int nb = n_cols / 256;
    for (int off = 0; off < T; ) {
        int rem = T - off;
        int ch = (rem >= 8) ? 8 : (rem >= 4) ? 4 : (rem >= 2) ? 2 : 1;
        const BlockQ8K* xq_off = Xq + static_cast<size_t>(off) * nb;
        float* y_off = Y + static_cast<size_t>(off) * n_rows;
        if (type == GgmlType::IQ4_XS) {
            auto w = static_cast<const BlockIq4Xs*>(W);
            if      (ch == 8) iq4_xs_vnni_rows<8>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 4) iq4_xs_vnni_rows<4>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 2) iq4_xs_vnni_rows<2>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else              iq4_xs_vnni_rows<1>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
        } else if (type == GgmlType::Q4_K) {
            auto w = static_cast<const BlockQ4K*>(W);
            if      (ch == 8) q4_k_vnni_rows<8>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 4) q4_k_vnni_rows<4>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 2) q4_k_vnni_rows<2>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else              q4_k_vnni_rows<1>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
        } else if (type == GgmlType::Q5_K) {
            auto w = static_cast<const BlockQ5K*>(W);
            if      (ch == 8) q5_k_vnni_rows<8>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 4) q5_k_vnni_rows<4>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else if (ch == 2) q5_k_vnni_rows<2>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
            else              q5_k_vnni_rows<1>(w, xq_off, y_off, row0, row1, n_cols, n_rows);
        }
        off += ch;
    }
}

void run_batched_cold_experts_vnni(
    const BatchedColdExpertJob* jobs,
    int n_jobs,
    const float* x_chunk,
    float* y_accum,
    int B,
    int n_embd,
    int n_ff,
    int n_threads)
{
    const size_t y_total = static_cast<size_t>(B) * n_embd;
    if (n_jobs <= 0 || B <= 0) {
        std::memset(y_accum, 0, y_total * sizeof(float));
        return;
    }

    const int nt = std::max(1, std::min(n_threads, 8));
    const int nb_e = n_embd / 256;
    const int nb_f = n_ff / 256;

    // 1. Quantize all B token vectors ONCE (instead of 8x per token!)
    static std::vector<BlockQ8K> xq_all;
    xq_all.resize(static_cast<size_t>(B) * nb_e);
    if (B <= 8) {
        quantize_fp32_to_q8k(x_chunk, xq_all.data(), B, n_embd);
        std::memset(y_accum, 0, y_total * sizeof(float));
    } else {
        global_pool().parallel_items(nt, [&](int tid, int) {
            const int t0 = B * tid / nt, t1 = B * (tid + 1) / nt;
            quantize_fp32_to_q8k(x_chunk + static_cast<size_t>(t0) * n_embd, xq_all.data() + static_cast<size_t>(t0) * nb_e, t1 - t0, n_embd);
        });
    }

    // 1b. Small-job row-tiled path (e.g. MTP T=3 verify with 1..15 cold experts):
    // Splits (expert, 64-row tile) across all 8 Zen 4 cores so even 1-5 cold experts saturate 100% of cores!
    if (n_jobs < nt * 2 && B <= 8) {
        static std::vector<BlockQ8K> xq_jobs, hq_jobs;
        static std::vector<float> g_jobs, u_jobs, y_jobs;
        static std::vector<int> job_tok_off;
        job_tok_off.resize(static_cast<size_t>(n_jobs) + 1);
        int total_cnt = 0;
        for (int j = 0; j < n_jobs; ++j) {
            job_tok_off[static_cast<size_t>(j)] = total_cnt;
            total_cnt += jobs[j].cnt;
        }
        job_tok_off[static_cast<size_t>(n_jobs)] = total_cnt;
        if (total_cnt <= 0) return;

        xq_jobs.resize(static_cast<size_t>(total_cnt) * nb_e);
        hq_jobs.resize(static_cast<size_t>(total_cnt) * nb_f);
        g_jobs.resize(static_cast<size_t>(total_cnt) * n_ff);
        u_jobs.resize(static_cast<size_t>(total_cnt) * n_ff);
        y_jobs.resize(static_cast<size_t>(total_cnt) * n_embd);

        for (int j = 0; j < n_jobs; ++j) {
            const int off = job_tok_off[static_cast<size_t>(j)];
            for (int i = 0; i < jobs[j].cnt; ++i) {
                std::memcpy(xq_jobs.data() + static_cast<size_t>(off + i) * nb_e,
                            xq_all.data()  + static_cast<size_t>(jobs[j].tok_ids[i]) * nb_e,
                            static_cast<size_t>(nb_e) * sizeof(BlockQ8K));
            }
        }

        // Phase A: Gate + Up in 64-row tiles across all 8 cores
        constexpr int kGuTile = 64;
        const int n_gu_tiles = (n_ff + kGuTile - 1) / kGuTile;
        const int total_gu_tasks = n_jobs * n_gu_tiles;
        std::atomic<int> next_gu{0};
        global_pool().parallel_items(nt, [&](int, int) {
            while (true) {
                int tidx = next_gu.fetch_add(1, std::memory_order_relaxed);
                if (tidx >= total_gu_tasks) break;
                int jidx = tidx / n_gu_tiles;
                int r0 = (tidx % n_gu_tiles) * kGuTile;
                int r1 = std::min(n_ff, r0 + kGuTile);
                const auto& j = jobs[jidx];
                const int off = job_tok_off[static_cast<size_t>(jidx)];
                const BlockQ8K* xq_ptr = xq_jobs.data() + static_cast<size_t>(off) * nb_e;
                float* g_ptr = g_jobs.data() + static_cast<size_t>(off) * n_ff;
                float* u_ptr = u_jobs.data() + static_cast<size_t>(off) * n_ff;
                vnni_rows_range_t(j.t_gate, j.w_gate, xq_ptr, g_ptr, r0, r1, n_ff, n_embd, j.cnt);
                vnni_rows_range_t(j.t_up,   j.w_up,   xq_ptr, u_ptr, r0, r1, n_ff, n_embd, j.cnt);
                for (int c = 0; c < j.cnt; ++c) {
                    float* gc = g_ptr + static_cast<size_t>(c) * n_ff;
                    const float* uc = u_ptr + static_cast<size_t>(c) * n_ff;
                    silu_mul_inplace(gc + r0, uc + r0, r1 - r0);
                }
            }
        });

        quantize_fp32_to_q8k(g_jobs.data(), hq_jobs.data(), total_cnt, n_ff);

        // Phase B: Down projection in 128-row tiles across all 8 cores
        constexpr int kDnTile = 128;
        const int n_dn_tiles = (n_embd + kDnTile - 1) / kDnTile;
        const int total_dn_tasks = n_jobs * n_dn_tiles;
        std::atomic<int> next_dn{0};
        global_pool().parallel_items(nt, [&](int, int) {
            while (true) {
                int tidx = next_dn.fetch_add(1, std::memory_order_relaxed);
                if (tidx >= total_dn_tasks) break;
                int jidx = tidx / n_dn_tiles;
                int r0 = (tidx % n_dn_tiles) * kDnTile;
                int r1 = std::min(n_embd, r0 + kDnTile);
                const auto& j = jobs[jidx];
                const int off = job_tok_off[static_cast<size_t>(jidx)];
                vnni_rows_range_t(j.t_down, j.w_down,
                                  hq_jobs.data() + static_cast<size_t>(off) * nb_f,
                                  y_jobs.data()  + static_cast<size_t>(off) * n_embd,
                                  r0, r1, n_embd, n_ff, j.cnt);
            }
        });

        // Weighted scatter-add into y_accum [B, n_embd]
        for (int jidx = 0; jidx < n_jobs; ++jidx) {
            const auto& j = jobs[jidx];
            const int off = job_tok_off[static_cast<size_t>(jidx)];
            for (int i = 0; i < j.cnt; ++i) {
                const __m512 vw = _mm512_set1_ps(j.weights[i]);
                float* dst = y_accum + static_cast<size_t>(j.tok_ids[i]) * n_embd;
                const float* src = y_jobs.data() + static_cast<size_t>(off + i) * n_embd;
                for (int d = 0; d < n_embd; d += 16) {
                    __m512 vd = _mm512_loadu_ps(dst + d);
                    __m512 vs = _mm512_loadu_ps(src + d);
                    _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(vs, vw, vd));
                }
            }
        }
        return;
    }

    // 2. Reusable per-thread accumulation & scratch buffers (zero heap churn per layer)
    static std::vector<float> y_tls[8];
    static std::vector<BlockQ8K> xq_tls[8], hq_tls[8];
    static std::vector<float> g_tls[8], u_tls[8], ye_tls[8];
    static std::vector<uint8_t> touched[8]; // which token rows each thread wrote: the rest are neither cleared nor summed
    for (int t = 0; t < nt; ++t) {
        if (y_tls[t].size() < y_total) y_tls[t].resize(y_total);
        touched[t].assign(static_cast<size_t>(B), 0);
    }

    // 3. Single SpinPool dispatch: all 8 Zen 4 cores dynamically steal cold experts!
    std::atomic<int> next_job{0};
    global_pool().parallel_items(nt, [&](int tid, int) {
        auto& y_loc = y_tls[tid];
        auto& xq_e  = xq_tls[tid];
        auto& hq_e  = hq_tls[tid];
        auto& g_e   = g_tls[tid];
        auto& u_e   = u_tls[tid];
        auto& y_e   = ye_tls[tid];

        while (true) {
            int jidx = next_job.fetch_add(1, std::memory_order_relaxed);
            if (jidx >= n_jobs) break;
            const auto& j = jobs[jidx];
            const int cnt = j.cnt;
            if (cnt <= 0) continue;

            xq_e.resize(static_cast<size_t>(cnt) * nb_e);
            for (int i = 0; i < cnt; ++i) {
                std::memcpy(xq_e.data() + static_cast<size_t>(i) * nb_e,
                            xq_all.data() + static_cast<size_t>(j.tok_ids[i]) * nb_e,
                            static_cast<size_t>(nb_e) * sizeof(BlockQ8K));
            }

            g_e.resize(static_cast<size_t>(cnt) * n_ff);
            u_e.resize(static_cast<size_t>(cnt) * n_ff);
            vnni_rows_any_t(j.t_gate, j.w_gate, xq_e.data(), g_e.data(), n_ff, n_embd, cnt);
            vnni_rows_any_t(j.t_up,   j.w_up,   xq_e.data(), u_e.data(), n_ff, n_embd, cnt);

            silu_mul_inplace(g_e.data(), u_e.data(), static_cast<int>(g_e.size()));

            hq_e.resize(static_cast<size_t>(cnt) * nb_f);
            quantize_fp32_to_q8k(g_e.data(), hq_e.data(), cnt, n_ff);

            y_e.resize(static_cast<size_t>(cnt) * n_embd);
            vnni_rows_any_t(j.t_down, j.w_down, hq_e.data(), y_e.data(), n_embd, n_ff, cnt);

            for (int i = 0; i < cnt; ++i) {
                const __m512 vw = _mm512_set1_ps(j.weights[i]);
                float* dst = y_loc.data() + static_cast<size_t>(j.tok_ids[i]) * n_embd;
                const float* src = y_e.data() + static_cast<size_t>(i) * n_embd;
                uint8_t& seen = touched[tid][static_cast<size_t>(j.tok_ids[i])];
                if (!seen) { seen = 1; std::memset(dst, 0, static_cast<size_t>(n_embd) * sizeof(float)); }
                for (int d = 0; d < n_embd; d += 16) {
                    __m512 vd = _mm512_loadu_ps(dst + d);
                    __m512 vs = _mm512_loadu_ps(src + d);
                    _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(vs, vw, vd));
                }
            }
        }
    });

    // 4. Reduce per-thread accumulators into y_accum using AVX-512
    global_pool().parallel_items(nt, [&](int tid, int) {
        for (int r = B * tid / nt; r < B * (tid + 1) / nt; ++r) {
            float* dst = y_accum + static_cast<size_t>(r) * n_embd;
            std::memset(dst, 0, static_cast<size_t>(n_embd) * sizeof(float));
            for (int t = 0; t < nt; ++t) {
                if (!touched[t][static_cast<size_t>(r)]) continue;
                const float* src = y_tls[t].data() + static_cast<size_t>(r) * n_embd;
                for (int d = 0; d < n_embd; d += 16) _mm512_storeu_ps(dst + d, _mm512_add_ps(_mm512_loadu_ps(dst + d), _mm512_loadu_ps(src + d)));
            }
        }
    });
}

VnniBenchResult benchmark_vnni_kernel(GgmlType type, int T, int n_threads, int iters) {
    constexpr int kCols = 2048;
    constexpr int kRows = 65536;
    const size_t n_blocks = static_cast<size_t>(kRows) * (kCols / 256);
    const size_t blk_bytes = static_cast<size_t>(ggml_type_byte_size(type));
    const size_t weight_bytes = n_blocks * blk_bytes;

    std::vector<uint8_t> W(weight_bytes);
    uint32_t rng = 0xCAFEBABEu;
    auto next_u32 = [&]() noexcept {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
    };
    for (size_t i = 0; i < weight_bytes; i += 4) {
        uint32_t v = next_u32();
        std::memcpy(W.data() + i, &v, std::min<size_t>(4, weight_bytes - i));
    }
    for (size_t i = 0; i < n_blocks; ++i) {
        uint16_t d = 0x3000;
        std::memcpy(W.data() + i * blk_bytes, &d, 2);
        if (type == GgmlType::Q4_K || type == GgmlType::Q5_K) {
            uint16_t dm = 0x2C00;
            std::memcpy(W.data() + i * blk_bytes + 2, &dm, 2);
        }
    }

    std::vector<float> X(static_cast<size_t>(T) * kCols);
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = static_cast<float>(static_cast<int>(next_u32() % 200) - 100) * 0.005f;
    }
    std::vector<BlockQ8K> Xq(static_cast<size_t>(T) * (kCols / 256));
    quantize_fp32_to_q8k(X.data(), Xq.data(), T, kCols);

    constexpr int kCheck = 128;
    std::vector<float> Y_ref(static_cast<size_t>(T) * kCheck, 0.0f);
    std::vector<float> Y_chk(static_cast<size_t>(T) * kCheck, 0.0f);
    if (type == GgmlType::IQ4_XS) iq4_xs_gemm_scalar(reinterpret_cast<const BlockIq4Xs*>(W.data()), X.data(), Y_ref.data(), kCheck, kCols, T);
    else if (type == GgmlType::Q4_K) q4_k_gemm_scalar(reinterpret_cast<const BlockQ4K*>(W.data()), X.data(), Y_ref.data(), kCheck, kCols, T);
    else if (type == GgmlType::Q5_K) q5_k_gemm_scalar(reinterpret_cast<const BlockQ5K*>(W.data()), X.data(), Y_ref.data(), kCheck, kCols, T);

    expert_gemm_vnni(type, W.data(), Xq.data(), Y_chk.data(), kCheck, kCols, T, n_threads);

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_err = 0.0f;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        dot += static_cast<double>(Y_ref[i]) * static_cast<double>(Y_chk[i]);
        n1  += static_cast<double>(Y_ref[i]) * static_cast<double>(Y_ref[i]);
        n2  += static_cast<double>(Y_chk[i]) * static_cast<double>(Y_chk[i]);
        max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_chk[i]));
    }
    double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;

    std::vector<float> Y_out(static_cast<size_t>(T) * kRows, 0.0f);
    for (int i = 0; i < 3; ++i) {
        expert_gemm_vnni(type, W.data(), Xq.data(), Y_out.data(), kRows, kCols, T, n_threads);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        expert_gemm_vnni(type, W.data(), Xq.data(), Y_out.data(), kRows, kCols, T, n_threads);
    }
    auto t1 = std::chrono::steady_clock::now();

    double ms_call = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
    double gb_s = (static_cast<double>(weight_bytes) / 1e9) / (ms_call / 1000.0);

    constexpr double kColdStepBytes = 240.0 * (8192.0 * 136.0 + 4096.0 * 144.0);
    double ms_40l = ms_call * (kColdStepBytes / static_cast<double>(weight_bytes));
    double accepted = 1.0 + 0.75 * static_cast<double>(T - 1);
    double proj_tps = (accepted * 1000.0) / ms_40l;

    return VnniBenchResult{ggml_type_name(type), T, n_threads, gb_s, ms_40l, proj_tps, cos_sim, max_err};
}

void cpu_parallel_items(int n_items, const std::function<void(int, int)>& fn) {
    global_pool().parallel_items(n_items, [&](int a, int b) { fn(a, b); });
}

} // namespace fermi
