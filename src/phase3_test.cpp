#include "fermi/qwen4_engine.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr const char* kShard1 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)";
constexpr const char* kShard2 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf)";

} // namespace

int main() {
    std::cout << "Fermi Phase 3 — Full 40-Layer Qwen4 (qwen4exp) Greedy End-to-End Test\n";

    fermi::Qwen4Engine engine;
    if (!engine.init(kShard1, kShard2, /*max_seq_len=*/512)) {
        std::cerr << "[ERROR] Failed to initialize Qwen4Engine.\n";
        return 1;
    }

    // Build a deterministic prompt using exact GGUF vocab tokens:
    // "The capital of France is"
    std::vector<std::string> pieces = {"The", "\xC4\xA0" "capital", "\xC4\xA0" "of", "\xC4\xA0" "France", "\xC4\xA0" "is"};
    std::vector<uint32_t> prompt_ids;
    for (const auto& p : pieces) {
        int32_t id = engine.find_token_exact(p);
        if (id < 0) {
            std::cerr << "[ERROR] Token not found: " << p << "\n";
            return 1;
        }
        prompt_ids.push_back(static_cast<uint32_t>(id));
    }

    std::cout << "[prompt] \"The capital of France is\" -> token IDs: ";
    for (uint32_t id : prompt_ids) std::cout << id << " ";
    std::cout << "\n";

    // Prefill prompt tokens
    uint32_t next_tok = 0;
    fermi::Qwen4StepProfile prof{};
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        bool last = (i + 1 == prompt_ids.size());
        next_tok = engine.forward_token(prompt_ids[i], last, &prof, /*n_threads=*/8);
    }

    std::cout << "[greedy output] The capital of France is";
    std::cout << engine.decode_token(next_tok) << std::flush;

    double sum_ms = 0.0, sum_moe = 0.0, sum_gdn = 0.0, sum_qsa = 0.0, sum_hc = 0.0, sum_lm = 0.0, sum_ple = 0.0;
    constexpr int kGen = 12;
    for (int step = 1; step < kGen; ++step) {
        if (next_tok == engine.eos_token_id()) break;
        next_tok = engine.forward_token(next_tok, true, &prof, /*n_threads=*/8);
        std::cout << engine.decode_token(next_tok) << std::flush;
        sum_ms  += prof.total_ms;
        sum_moe += prof.moe_ms;
        sum_gdn += prof.gdn_ms;
        sum_qsa += prof.qsa_ms;
        sum_hc  += prof.hc_ms;
        sum_lm  += prof.lm_head_ms;
        sum_ple += prof.ple_ms;
    }
    std::cout << "\n\n";

    const double n = static_cast<double>(kGen - 1);
    std::printf("=== Phase 3 Per-Token CPU-Reference Profile (avg over %d tokens) ===\n", kGen - 1);
    std::printf("  Total   : %7.2f ms/tok (%.2f tok/s — all-CPU dense + VNNI MoE baseline)\n", sum_ms / n, 1000.0 / (sum_ms / n));
    std::printf("  MoE     : %7.2f ms | GDN: %6.2f ms | QSA: %6.2f ms | HC: %6.2f ms | LM-Head: %6.2f ms | PLE: %5.2f ms\n",
                sum_moe / n, sum_gdn / n, sum_qsa / n, sum_hc / n, sum_lm / n, sum_ple / n);
    return 0;
}
