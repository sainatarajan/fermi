#include "fermi/iq4_xs_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace fermi {

namespace {

inline float fp16_to_fp32(uint16_t h) noexcept {
    // Fast F16C conversion (always available on Zen 4)
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 f = _mm_cvtph_ps(v);
    return _mm_cvtss_f32(f);
}

template <int TFixed>
void iq4_xs_rows_avx512_impl(
    const BlockIq4Xs* __restrict W,
    const float* __restrict X,
    float* __restrict Y,
    int row_begin,
    int row_end,
    int n_cols,
    int n_rows) noexcept
{
    const int n_blocks = n_cols / kIq4XsBlockElems;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlLut));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int r = row_begin; r < row_end; ++r) {
        const BlockIq4Xs* row_blocks = W + static_cast<size_t>(r) * n_blocks;
        __m512 acc[TFixed];
        for (int t = 0; t < TFixed; ++t) {
            acc[t] = _mm512_setzero_ps();
        }

        for (int b = 0; b < n_blocks; ++b) {
            const BlockIq4Xs& blk = row_blocks[b];
            const float d = fp16_to_fp32(blk.d);
            const uint16_t sh = blk.scales_h;
            const int col_base = b * kIq4XsBlockElems;

            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                             | (((sh >> (2 * ib)) & 0x03) << 4);
                const __m512 vscale = _mm512_set1_ps(d * static_cast<float>(ls - 32));

                // Load 16 bytes -> 16 low-nibble + 16 high-nibble 4-bit indices
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + ib * 16));
                const __m128i idx_lo = _mm_and_si128(q16, mask_lo);
                const __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);

                // Non-linear LUT lookup via PSHUFB, sign-extend int8 -> int32 -> fp32 in ZMM
                const __m128i val_lo_i8 = _mm_shuffle_epi8(lut, idx_lo);
                const __m128i val_hi_i8 = _mm_shuffle_epi8(lut, idx_hi);

                const __m512 w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(val_lo_i8)), vscale);
                const __m512 w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(val_hi_i8)), vscale);

                const int c0 = col_base + ib * 32;
                const int c1 = c0 + 16;

                // Reuse dequantized weights in ZMM registers across all TFixed tokens!
                for (int t = 0; t < TFixed; ++t) {
                    const float* xt = X + static_cast<size_t>(t) * n_cols;
                    const __m512 x0 = _mm512_loadu_ps(xt + c0);
                    const __m512 x1 = _mm512_loadu_ps(xt + c1);
                    acc[t] = _mm512_fmadd_ps(w_lo, x0, acc[t]);
                    acc[t] = _mm512_fmadd_ps(w_hi, x1, acc[t]);
                }
            }
        }

        for (int t = 0; t < TFixed; ++t) {
            Y[static_cast<size_t>(t) * n_rows + r] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

void dispatch_rows_avx512(
    const BlockIq4Xs* W,
    const float* X,
    float* Y,
    int row_begin,
    int row_end,
    int n_cols,
    int n_rows,
    int T)
{
    switch (T) {
        case 1: iq4_xs_rows_avx512_impl<1>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        case 2: iq4_xs_rows_avx512_impl<2>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        case 3: iq4_xs_rows_avx512_impl<3>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        case 4: iq4_xs_rows_avx512_impl<4>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        case 6: iq4_xs_rows_avx512_impl<6>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        case 8: iq4_xs_rows_avx512_impl<8>(W, X, Y, row_begin, row_end, n_cols, n_rows); break;
        default: {
            // Process in chunks of 4 + remainder
            int offset = 0;
            while (offset < T) {
                int chunk = std::min(4, T - offset);
                dispatch_rows_avx512(
                    W,
                    X + static_cast<size_t>(offset) * n_cols,
                    Y + static_cast<size_t>(offset) * n_rows,
                    row_begin,
                    row_end,
                    n_cols,
                    n_rows,
                    chunk);
                offset += chunk;
            }
            break;
        }
    }
}

} // namespace

void iq4_xs_gemm_scalar(
    const BlockIq4Xs* W,
    const float* X,
    float* Y,
    int n_rows,
    int n_cols,
    int T)
{
    const int n_blocks = n_cols / kIq4XsBlockElems;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * n_cols;
        float* yt = Y + static_cast<size_t>(t) * n_rows;
        for (int r = 0; r < n_rows; ++r) {
            const BlockIq4Xs* row_blocks = W + static_cast<size_t>(r) * n_blocks;
            float sum = 0.0f;
            for (int b = 0; b < n_blocks; ++b) {
                const BlockIq4Xs& blk = row_blocks[b];
                const float d = fp16_to_fp32(blk.d);
                const uint16_t sh = blk.scales_h;
                const int col_base = b * kIq4XsBlockElems;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                                 | (((sh >> (2 * ib)) & 0x03) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = blk.qs + ib * 16;
                    const int c0 = col_base + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        sum += dl * static_cast<float>(kIq4NlLut[q[j] & 0x0F]) * xt[c0 + j];
                        sum += dl * static_cast<float>(kIq4NlLut[q[j] >> 4])   * xt[c0 + 16 + j];
                    }
                }
            }
            yt[r] = sum;
        }
    }
}

void iq4_xs_gemm_avx512(
    const BlockIq4Xs* W,
    const float* X,
    float* Y,
    int n_rows,
    int n_cols,
    int T,
    int n_threads)
{
    if (n_threads <= 1 || n_rows < 64) {
        dispatch_rows_avx512(W, X, Y, 0, n_rows, n_cols, n_rows, T);
        return;
    }

    int workers = std::min(n_threads, n_rows);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers - 1));

    const int chunk = (n_rows + workers - 1) / workers;
    for (int w = 1; w < workers; ++w) {
        int rb = w * chunk;
        int re = std::min(n_rows, rb + chunk);
        if (rb >= re) break;
        pool.emplace_back([=]() {
            dispatch_rows_avx512(W, X, Y, rb, re, n_cols, n_rows, T);
        });
    }
    dispatch_rows_avx512(W, X, Y, 0, std::min(n_rows, chunk), n_cols, n_rows, T);
    for (auto& th : pool) {
        th.join();
    }
}

Avx512BenchResult benchmark_iq4_xs_avx512(int T, int n_threads, int iters) {
    // Realistic cold-expert workload:
    // Qwen4-35B-A3B has n_embd=2048, n_ff=512, 3 matrices (gate, up, down) per expert.
    // 1 expert = 3 * 512 * 2048 = 3,145,728 weights = 12,288 IQ4_XS blocks = 1.671 MB.
    // Simulate a 128 MB cold-expert pool (exceeds Ryzen 9 8945HS 16 MB L3 by 8x -> true LPDDR5X-6400 read!)
    // Represented as n_rows = 65536, n_cols = 2048 (524,288 blocks = 71.3 MB per call; 2 calls = 142.6 MB).
    constexpr int kCols = 2048;
    constexpr int kRows = 65536;
    const size_t n_blocks = static_cast<size_t>(kRows) * (kCols / kIq4XsBlockElems);
    const size_t weight_bytes = n_blocks * sizeof(BlockIq4Xs);

    std::vector<BlockIq4Xs> W(n_blocks);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() noexcept {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (size_t i = 0; i < n_blocks; ++i) {
        W[i].d = 0x3400; // fp16 ~0.25
        W[i].scales_h = static_cast<uint16_t>(next_u32() & 0xFFFFu);
        for (int j = 0; j < 4; ++j) W[i].scales_l[j] = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (int j = 0; j < 128; ++j) W[i].qs[j] = static_cast<uint8_t>(next_u32() & 0xFFu);
    }

    std::vector<float> X(static_cast<size_t>(T) * kCols);
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = static_cast<float>(static_cast<int>(next_u32() % 200) - 100) * 0.005f;
    }
    std::vector<float> Y_avx(static_cast<size_t>(T) * kRows, 0.0f);

    // 1. Correctness check on first 128 rows vs scalar reference
    constexpr int kCheckRows = 128;
    std::vector<float> Y_ref(static_cast<size_t>(T) * kCheckRows, 0.0f);
    std::vector<float> Y_chk(static_cast<size_t>(T) * kCheckRows, 0.0f);
    iq4_xs_gemm_scalar(W.data(), X.data(), Y_ref.data(), kCheckRows, kCols, T);
    iq4_xs_gemm_avx512(W.data(), X.data(), Y_chk.data(), kCheckRows, kCols, T, n_threads);
    float max_err = 0.0f;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_chk[i]));
    }

    // 2. Persistent thread pool benchmark (zero thread-spawn overhead inside timed loop!)
    const int workers = std::max(1, n_threads);
    const int chunk = (kRows + workers - 1) / workers;
    std::atomic<int> epoch{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers - 1));
    for (int w = 1; w < workers; ++w) {
        const int rb = w * chunk;
        const int re = std::min(kRows, rb + chunk);
        pool.emplace_back([&, rb, re]() {
            int last_ep = 0;
            while (!stop.load(std::memory_order_acquire)) {
                int ep = epoch.load(std::memory_order_acquire);
                if (ep != last_ep) {
                    last_ep = ep;
                    if (rb < re) {
                        dispatch_rows_avx512(W.data(), X.data(), Y_avx.data(), rb, re, kCols, kRows, T);
                    }
                    done_count.fetch_add(1, std::memory_order_release);
                } else {
                    _mm_pause();
                }
            }
        });
    }

    auto run_once = [&]() {
        done_count.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        dispatch_rows_avx512(W.data(), X.data(), Y_avx.data(), 0, std::min(kRows, chunk), kCols, kRows, T);
        while (done_count.load(std::memory_order_acquire) < (workers - 1)) {
            _mm_pause();
        }
    };

    // Warmup
    for (int i = 0; i < 3; ++i) run_once();

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_once();
    auto t1 = std::chrono::steady_clock::now();

    stop.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_per_call = total_ms / static_cast<double>(iters);
    double gb_s = (static_cast<double>(weight_bytes) / 1e9) / (ms_per_call / 1000.0);

    // Project full 40-layer Qwen4-35B-A3B cold-expert time:
    // 40 layers * 8 active experts * 75% CPU miss rate = 240 cold experts * 1.671 MB = 401.1 MB per verify step
    constexpr double kColdStepBytes = 240.0 * 12288.0 * 136.0; // ~401.1 MB
    double ms_per_model_step = ms_per_call * (kColdStepBytes / static_cast<double>(weight_bytes));
    // Effective tok/s assuming ~75% acceptance on drafted tokens (1 + 0.75*(T-1) tokens accepted per step)
    double accepted_toks = 1.0 + 0.75 * static_cast<double>(T - 1);
    double proj_tok_s = (accepted_toks * 1000.0) / ms_per_model_step;

    return Avx512BenchResult{T, workers, ms_per_model_step, gb_s, proj_tok_s, max_err};
}

} // namespace fermi
