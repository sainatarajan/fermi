#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/cuda_quant.hpp"
#include "fermi/qwen4_model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr const char* kShard1 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)";
constexpr const char* kShard2 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf)";

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

} // namespace

int main() {
    std::cout << "Fermi Phase 2 — Real-Weight Quant Parity, VNNI Bandwidth & Qwen4 MoE Test\n";

    fermi::Qwen4Model model;
    if (!model.load(kShard1, kShard2)) {
        std::cerr << "[ERROR] Failed to load Qwen4 shards.\n";
        return 1;
    }

    int n_qsa = 0, n_gdn = 0;
    for (const auto& l : model.layers()) {
        if (l.is_full_attn) n_qsa++; else n_gdn++;
    }
    std::cout << "[model] Loaded " << model.layers().size() << " trunk layers ("
              << n_qsa << " QSA full-attn, " << n_gdn << " GDN recurrent) + blk.40 MTP (zero-copy)\n";

    // -----------------------------------------------------------------------
    // GATE 1: Real-Weight Parity (SM 8.9 CUDA + Zen 4 AVX-512 VNNI)
    // -----------------------------------------------------------------------
    std::cout << "\n=== [Gate 1/3] Real-Weight CUDA & VNNI Parity on Actual Qwen4 GGUF Tensors ===\n";
    const auto& l0 = model.layers()[0];
    const auto& l40 = model.mtp_layer();

    const uint8_t* w_iq4xs = model.expert_slice(l0.ffn_gate_exps, 0); // [2048, 512] IQ4_XS
    const uint8_t* w_q4k   = model.expert_slice(l0.ffn_down_exps, 0); // [512, 2048] Q4_K
    const uint8_t* w_q8_0  = model.shard1().tensor_data(*l0.ffn_gate_shexp); // [2048, 512] Q8_0
    const uint8_t* w_q5k   = model.expert_slice(l40.ffn_gate_exps, 0); // [2048, 512] Q5_K

    auto c_iq4 = fermi::test_cuda_quant_on_real_weights(fermi::GgmlType::IQ4_XS, w_iq4xs, 512, 2048, 1);
    auto c_q4k = fermi::test_cuda_quant_on_real_weights(fermi::GgmlType::Q4_K,   w_q4k,  2048,  512, 1);
    auto c_q8  = fermi::test_cuda_quant_on_real_weights(fermi::GgmlType::Q8_0,   w_q8_0,  512, 2048, 1);

    std::printf("  CUDA IQ4_XS (blk.0 gate exp 0) : cos=%.7f | max_err=%.2e | BW=%6.1f GB/s | %s\n",
                c_iq4.cosine_sim, c_iq4.max_abs_err, c_iq4.effective_gb_s, c_iq4.ok ? "PASS" : "FAIL");
    std::printf("  CUDA Q4_K   (blk.0 down exp 0) : cos=%.7f | max_err=%.2e | BW=%6.1f GB/s | %s\n",
                c_q4k.cosine_sim, c_q4k.max_abs_err, c_q4k.effective_gb_s, c_q4k.ok ? "PASS" : "FAIL");
    std::printf("  CUDA Q8_0   (blk.0 shexp gate) : cos=%.7f | max_err=%.2e | BW=%6.1f GB/s | %s\n",
                c_q8.cosine_sim, c_q8.max_abs_err, c_q8.effective_gb_s, c_q8.ok ? "PASS" : "FAIL");

    // VNNI parity on real blk.40 Q5_K tensor
    std::vector<float> x_test(2048);
    for (int i = 0; i < 2048; ++i) x_test[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
    std::vector<fermi::BlockQ8K> xq_test(2048 / 256);
    fermi::quantize_fp32_to_q8k(x_test.data(), xq_test.data(), 1, 2048);
    std::vector<float> y_q5_ref(512), y_q5_vnni(512);
    fermi::q5_k_gemm_scalar(reinterpret_cast<const fermi::BlockQ5K*>(w_q5k), x_test.data(), y_q5_ref.data(), 512, 2048, 1);
    fermi::q5_k_q8k_vnni(reinterpret_cast<const fermi::BlockQ5K*>(w_q5k), xq_test.data(), y_q5_vnni.data(), 512, 2048, 1, 8);
    double cos_q5 = cosine_similarity(y_q5_ref, y_q5_vnni);
    std::printf("  VNNI Q5_K   (blk.40 MTP exp 0) : cos=%.7f | %s\n", cos_q5, cos_q5 > 0.999 ? "PASS" : "FAIL");

    // -----------------------------------------------------------------------
    // GATE 2: Zen 4 AVX-512 VNNI Bandwidth Gate (8 vs 16 threads, T=1..8)
    // -----------------------------------------------------------------------
    std::cout << "\n=== [Gate 2/3] Zen 4 AVX-512 VNNI Bandwidth Gate (Exceeding L3 -> Pure LPDDR5X-6400) ===\n";
    std::cout << "  Quant  | Thr | T | CosSim    | Weight BW (GB/s) | 40L Cold (ms) | Projected Cold Decode\n";
    std::cout << "  -------+-----+---+-----------+------------------+---------------+----------------------\n";
    for (fermi::GgmlType tp : {fermi::GgmlType::IQ4_XS, fermi::GgmlType::Q4_K, fermi::GgmlType::Q5_K}) {
        for (int thr : {8, 16}) {
            for (int T : {1, 4}) {
                auto r = fermi::benchmark_vnni_kernel(tp, T, thr, /*iters=*/20);
                std::printf("  %-6s | %3d | %d | %.7f | %12.2f     | %9.2f     | %10.1f tok/s\n",
                            r.name, r.n_threads, r.T, r.cosine_sim, r.weight_gb_s, r.ms_per_40l_cold_step, r.projected_tok_s);
            }
        }
    }

    // -----------------------------------------------------------------------
    // GATE 3: Real blk.0 End-to-End Routed MoE Layer (Top-8 Softmax + SiLU)
    // -----------------------------------------------------------------------
    std::cout << "\n=== [Gate 3/3] Real blk.0 Qwen4 Top-8 MoE Layer Parity & Latency ===\n";
    auto routed = model.route_top_k(0, x_test.data(), 8);
    std::cout << "  Top-8 routed experts: ";
    for (const auto& r : routed) std::printf("e%d(%.3f) ", r.expert_id, r.weight);
    std::cout << "\n";

    std::vector<float> y_moe_ref(2048), y_moe_vnni(2048);
    model.run_moe_routed_scalar(0, x_test.data(), routed, y_moe_ref.data());
    model.run_moe_routed_vnni(0, x_test.data(), routed, y_moe_vnni.data(), 8);
    double moe_cos = cosine_similarity(y_moe_ref, y_moe_vnni);

    // Time 20 warm runs of blk.0 routed MoE on CPU VNNI
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) {
        model.run_moe_routed_vnni(0, x_test.data(), routed, y_moe_vnni.data(), 8);
    }
    auto t1 = std::chrono::steady_clock::now();
    double moe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    std::printf("  blk.0 Top-8 MoE (IQ4_XS gate/up + Q4_K down): cos=%.7f | latency=%.3f ms/layer | %s\n",
                moe_cos, moe_ms, moe_cos > 0.999 ? "PASS" : "FAIL");

    return 0;
}
