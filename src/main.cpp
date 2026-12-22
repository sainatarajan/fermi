#include "fermi/cuda_mailbox.hpp"
#include "fermi/gguf.hpp"
#include "fermi/iq4_xs_avx512.hpp"
#include "fermi/vram_slab.hpp"

#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultShard1 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)";
constexpr const char* kDefaultShard2 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf)";

void run_model_audit(const std::string& shard1, const std::string& shard2) {
    std::cout << "\n=== [1/3] Zero-Copy 2-Shard GGUF Audit & Direct-IO PLE Test ===\n";
    auto t0 = std::chrono::steady_clock::now();
    fermi::GgufMappedFile f1;
    if (!f1.open(shard1, /*map_entire_file=*/true)) {
        std::cerr << "  [ERROR] Could not open Shard 1: " << shard1 << "\n";
        return;
    }
    auto t1 = std::chrono::steady_clock::now();
    double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto& s = f1.summary();
    std::cout << "  Shard 1 mapped in " << std::fixed << std::setprecision(2) << open_ms << " ms (zero-copy mmap)\n"
              << "  File size      : " << (static_cast<double>(s.file_size_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n"
              << "  GGUF v" << s.version << " | arch=" << s.architecture
              << " | tensors=" << s.tensor_count << " | kv=" << s.kv_count << "\n"
              << "  Geometry       : layers=" << s.block_count
              << " | n_embd=" << s.embedding_length
              << " | experts=" << s.expert_count
              << " (top-" << s.expert_used_count << ")"
              << " | expert_ffn=" << s.expert_ffn_length
              << " | mtp_layers=" << s.nextn_predict_layers << "\n";

    std::cout << "  Quant breakdown (Shard 1):\n";
    auto by_type = f1.bytes_by_type();
    uint64_t total_expert_bytes = 0;
    uint64_t total_dense_bytes = 0;
    for (const auto& t : f1.tensors()) {
        if (t.name.find("exps") != std::string::npos) {
            total_expert_bytes += t.n_bytes;
        } else {
            total_dense_bytes += t.n_bytes;
        }
    }
    for (const auto& [tp, bytes] : by_type) {
        if (bytes < 1024ULL * 1024ULL) continue;
        std::cout << "    - " << std::left << std::setw(8) << fermi::ggml_type_name(tp)
                  << ": " << std::right << std::setw(8) << std::setprecision(2)
                  << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    }
    std::cout << "  Dense + Shared + MTP : "
              << (static_cast<double>(total_dense_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n"
              << "  Routed MoE Experts   : "
              << (static_cast<double>(total_expert_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";

    // Direct-IO Shard-2 PLE benchmark
    fermi::DirectIoPleTable ple(96ULL * 1024ULL * 1024ULL);
    if (ple.open(shard2)) {
        std::cout << "  Shard 2 PLE    : " << ple.ple_tensor()->name
                  << " | type=" << fermi::ggml_type_name(ple.ple_tensor()->type)
                  << " | vocab=" << ple.vocab_size()
                  << " | row_bytes=" << ple.row_bytes() << " B (Direct-IO, 96 MiB LRU)\n";
        std::vector<uint8_t> row;
        constexpr int kReads = 256;
        auto p0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReads; ++i) {
            uint32_t tid = static_cast<uint32_t>((i * 997) % ple.vocab_size());
            ple.read_token_row(tid, row);
        }
        auto p1 = std::chrono::steady_clock::now();
        // Repeat same 256 hot tokens to verify LRU hit path
        auto p2 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReads; ++i) {
            uint32_t tid = static_cast<uint32_t>((i * 997) % ple.vocab_size());
            ple.read_token_row(tid, row);
        }
        auto p3 = std::chrono::steady_clock::now();
        double cold_us = std::chrono::duration<double, std::micro>(p1 - p0).count() / kReads;
        double hot_us  = std::chrono::duration<double, std::micro>(p3 - p2).count() / kReads;
        std::cout << "  PLE Direct-IO  : cold_random=" << cold_us << " us/tok | hot_LRU=" << hot_us
                  << " us/tok (hits=" << ple.cache_hits() << ", misses=" << ple.cache_misses() << ")\n";
    } else {
        std::cout << "  [WARN] Shard 2 PLE not opened: " << shard2 << "\n";
    }
}

void run_avx512_bench(int n_threads) {
    std::cout << "\n=== [2/3] Zen 4 AVX-512 Multi-Token IQ4_XS Microbenchmark (" << n_threads << " threads) ===\n";
    std::cout << "  T | MaxAbsErr | Weight BW (GB/s) | 40L Cold Step (ms) | Projected Cold Decode (tok/s)\n";
    std::cout << "  --+-----------+------------------+--------------------+------------------------------\n";
    for (int T : {1, 2, 4, 8}) {
        auto r = fermi::benchmark_iq4_xs_avx512(T, n_threads, /*iters=*/20);
        std::printf("  %d | %.2e  | %12.2f     | %14.2f     | %14.2f tok/s\n",
                    r.T, r.max_abs_err, r.effective_gb_s, r.ms_per_step, r.projected_cold_tok_s);
    }
}

void run_gpu_bench() {
    std::cout << "\n=== [3/3] SM 8.9 RTX 4060 VRAM Slab Cache & WDDM CUDA Mailbox ===\n";
    auto vb = fermi::benchmark_vram_and_slab();
    std::cout << std::fixed << std::setprecision(2)
              << "  VRAM           : " << vb.free_vram_mib << " MiB free / " << vb.total_vram_mib << " MiB total\n"
              << "  GDDR6 D2D BW   : " << vb.measured_gddr6_gb_s << " GB/s\n"
              << "  PCIe H2D BW    : " << vb.measured_pcie_h2d_gb_s << " GB/s\n"
              << "  VramSlabCache  : " << (vb.slab_test_passed ? "PASS (LRU + pin + elastic KV borrow)" : "FAIL") << "\n";

    auto mb = fermi::benchmark_cuda_mailbox(/*n_layers=*/40, /*iters=*/25);
    if (mb.ok) {
        std::cout << "  CUDA Mailbox   : " << mb.avg_roundtrip_us << " us/layer avg | "
                  << mb.total_40layer_ms << " ms per 40-layer token (WDDM mapped-memory doorbell)\n";
    } else {
        std::cout << "  CUDA Mailbox   : FAILED\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_model = false;
    bool do_avx = false;
    bool do_gpu = false;
    int threads = 8;
    std::string shard1 = kDefaultShard1;
    std::string shard2 = kDefaultShard2;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--inspect-model") do_model = true;
        else if (arg == "--bench-avx512") do_avx = true;
        else if (arg == "--bench-gpu") do_gpu = true;
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--shard1" && i + 1 < argc) shard1 = argv[++i];
        else if (arg == "--shard2" && i + 1 < argc) shard2 = argv[++i];
    }

    if (!do_model && !do_avx && !do_gpu) {
        do_model = do_avx = do_gpu = true;
    }

    std::cout << "Fermi Phase 1 — Core Engine Verification & Hardware Microbenchmarks\n";
    if (do_model) run_model_audit(shard1, shard2);
    if (do_avx)   run_avx512_bench(threads);
    if (do_gpu)   run_gpu_bench();
    return 0;
}
