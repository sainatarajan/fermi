#include "fermi/qwen4_hybrid.hpp"

#include <chrono>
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
    std::cout << "Fermi Phase 4 — Hybrid RTX 4060 (SM 8.9) + Ryzen 9 8945HS (AVX-512 VNNI) Engine\n";

    auto t_init0 = std::chrono::steady_clock::now();
    fermi::Qwen4HybridEngine engine;
    if (!engine.init(kShard1, kShard2, /*max_seq_len=*/2048, /*vram_expert_mib=*/4400)) {
        std::cerr << "[ERROR] Failed to initialize Qwen4HybridEngine.\n";
        return 1;
    }
    double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
    const auto& st = engine.stats();
    std::printf("[init] Ready in %.2fs | VRAM: dense=%.1f MiB, hot_experts=%.1f MiB (%zu slabs), state=%.1f MiB (total=%.1f MiB)\n",
                init_s, st.vram_dense_mib, st.vram_experts_mib, st.hot_experts_resident, st.vram_state_mib,
                st.vram_dense_mib + st.vram_experts_mib + st.vram_state_mib);

    std::vector<std::string> pieces = {"The", "\xC4\xA0" "capital", "\xC4\xA0" "of", "\xC4\xA0" "France", "\xC4\xA0" "is"};
    std::vector<uint32_t> prompt_ids;
    for (const auto& p : pieces) {
        int32_t id = engine.find_token_exact(p);
        if (id < 0) return 1;
        prompt_ids.push_back(static_cast<uint32_t>(id));
    }

    // Pass 1: warm OS page cache for cold experts (eliminates first-touch NVMe page faults)
    uint32_t next_tok = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        next_tok = engine.forward_token(prompt_ids[i], (i + 1 == prompt_ids.size()), /*cpu_threads=*/8);
    }
    for (int step = 1; step < 32; ++step) {
        if (next_tok == engine.eos_token_id()) break;
        next_tok = engine.forward_token(next_tok, true, /*cpu_threads=*/8);
    }

    // Pass 2: Steady-state warm benchmark (64 tokens)
    engine.reset_state();
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        next_tok = engine.forward_token(prompt_ids[i], (i + 1 == prompt_ids.size()), /*cpu_threads=*/8);
    }

    std::cout << "\n[greedy output] The capital of France is" << engine.decode_token(next_tok) << std::flush;

    constexpr int kGen = 64;
    auto t0 = std::chrono::steady_clock::now();
    int generated = 0;
    for (int step = 1; step < kGen; ++step) {
        if (next_tok == engine.eos_token_id()) break;
        next_tok = engine.forward_token(next_tok, true, /*cpu_threads=*/8);
        std::cout << engine.decode_token(next_tok) << std::flush;
        generated++;
    }
    double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\n\n";

    const auto& st2 = engine.stats();
    double hit_rate = (st2.expert_gpu_hits + st2.expert_cpu_misses > 0)
        ? (100.0 * static_cast<double>(st2.expert_gpu_hits) / static_cast<double>(st2.expert_gpu_hits + st2.expert_cpu_misses))
        : 0.0;

    std::printf("=== Phase 4B Hybrid Decode Benchmark (T=1, No MTP yet) ===\n");
    std::printf("  Generated      : %d tokens in %.2fs -> %.2f tok/s (%.2f ms/tok)\n",
                generated, gen_s, static_cast<double>(generated) / gen_s, (gen_s * 1000.0) / generated);
    std::printf("  VRAM Hit Rate  : %.1f%% (%llu GPU hits / %llu CPU VNNI misses)\n",
                hit_rate,
                static_cast<unsigned long long>(st2.expert_gpu_hits),
                static_cast<unsigned long long>(st2.expert_cpu_misses));
    if (st2.tokens_timed > 0) {
        double nt = static_cast<double>(st2.tokens_timed);
        std::printf("  Stage Profile  : GPU_Dense+Sync=%.2f ms | CPU_MoE=%.2f ms | LM_Head=%.2f ms | PLE=%.2f ms\n",
                    st2.ms_dense_sync / nt, st2.ms_cpu_moe / nt, st2.ms_lm_head / nt, st2.ms_ple / nt);
    }

    // -----------------------------------------------------------------------
    // Item #1: Batched GPU Prefill Parity + Throughput Benchmark
    // -----------------------------------------------------------------------
    std::printf("\n=== Item #1: Batched GPU Prefill Parity & Throughput (cuBLAS FP16 TC) ===\n");
    // 1. Parity check on the 5-token prompt + 16 generated tokens
    engine.reset_state();
    uint32_t ref_tok = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        ref_tok = engine.forward_token(prompt_ids[i], (i + 1 == prompt_ids.size()), /*cpu_threads=*/8);
    }
    std::string ref_out = engine.decode_token(ref_tok);
    for (int s = 1; s < 16; ++s) {
        ref_tok = engine.forward_token(ref_tok, true, 8);
        ref_out += engine.decode_token(ref_tok);
    }

    engine.reset_state();
    uint32_t bat_tok = engine.prefill_tokens_batched(prompt_ids, /*compute_last_logits=*/true, /*chunk_size=*/256, /*cpu_threads=*/8);
    std::string bat_out = engine.decode_token(bat_tok);
    for (int s = 1; s < 16; ++s) {
        bat_tok = engine.forward_token(bat_tok, true, 8);
        bat_out += engine.decode_token(bat_tok);
    }
    std::printf("  Parity (ref)   : \"%s\"\n", ref_out.c_str());
    std::printf("  Parity (batch) : \"%s\" [%s]\n", bat_out.c_str(), (ref_out == bat_out ? "EXACT MATCH" : "DIFF"));

    // 2. Throughput benchmarks at 512 and 1024 tokens (chunk_size=512)
    for (int n_toks : {512, 1024}) {
        std::vector<uint32_t> long_prompt;
        long_prompt.reserve(static_cast<size_t>(n_toks));
        for (int i = 0; i < n_toks; ++i) {
            long_prompt.push_back(prompt_ids[static_cast<size_t>(i) % prompt_ids.size()]);
        }
        engine.reset_state();
        auto tp0 = std::chrono::steady_clock::now();
        uint32_t last_t = engine.prefill_tokens_batched(long_prompt, /*compute_last_logits=*/true, /*chunk_size=*/512, /*cpu_threads=*/8);
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("  Prefill %4d tok: %.2f ms -> %.2f tok/s (next=\"%s\")\n",
                    n_toks, pf_s * 1000.0, static_cast<double>(n_toks) / pf_s,
                    engine.decode_token(last_t).c_str());
    }

    // -----------------------------------------------------------------------
    // Item #2: blk.40 Multi-Token MTP Speculative Decoding Benchmark (K=1, K=2)
    // -----------------------------------------------------------------------
    std::printf("\n=== Item #2: blk.40 Multi-Token MTP Speculative Decode ===\n");
    for (int k_draft : {1, 2}) {
        engine.reset_state();
        uint32_t cur = 0;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            cur = engine.forward_token(prompt_ids[i], (i + 1 == prompt_ids.size()), /*cpu_threads=*/8);
        }
        std::string mtp_out = engine.decode_token(cur);
        int gen = 0;
        auto tm0 = std::chrono::steady_clock::now();
        while (gen < 64 && cur != engine.eos_token_id()) {
            auto accepted = engine.decode_step_speculative(cur, {}, k_draft, /*cpu_threads=*/8);
            for (uint32_t t : accepted) {
                cur = t;
                if (cur == engine.eos_token_id()) break;
                mtp_out += engine.decode_token(cur);
                gen++;
                if (gen >= 64) break;
            }
        }
        double mtp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        const auto& sm = engine.stats();
        double acc_pct = (sm.mtp_drafted > 0) ? (100.0 * static_cast<double>(sm.mtp_accepted) / static_cast<double>(sm.mtp_drafted)) : 0.0;
        double avg_tok = (sm.mtp_verify_steps > 0) ? (static_cast<double>(gen) / static_cast<double>(sm.mtp_verify_steps)) : 1.0;
        std::printf("  MTP K=%d (T=%d) : %d tok in %.2fs -> %.2f tok/s | accept=%.1f%% (%llu/%llu, %.2f tok/step)\n",
                    k_draft, k_draft + 1, gen, mtp_s, static_cast<double>(gen) / mtp_s,
                    acc_pct, static_cast<unsigned long long>(sm.mtp_accepted),
                    static_cast<unsigned long long>(sm.mtp_drafted), avg_tok);
    }

    // Structured repetitive/code-like prompt where MTP acceptance is high (like multi_tool_turn)
    std::vector<uint32_t> struct_ids;
    for (int r = 0; r < 6; ++r) {
        for (uint32_t id : prompt_ids) struct_ids.push_back(id);
    }
    engine.reset_state();
    uint32_t cur_s = engine.prefill_tokens_batched(struct_ids, true, 512, 8);
    int gen_s2 = 0;
    auto ts0 = std::chrono::steady_clock::now();
    while (gen_s2 < 64 && cur_s != engine.eos_token_id()) {
        auto accepted = engine.decode_step_speculative(cur_s, {}, 2, /*cpu_threads=*/8);
        for (uint32_t t : accepted) {
            cur_s = t;
            if (cur_s == engine.eos_token_id()) break;
            gen_s2++;
            if (gen_s2 >= 64) break;
        }
    }
    double ts_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
    const auto& sm2 = engine.stats();
    double acc2 = (sm2.mtp_drafted > 0) ? (100.0 * static_cast<double>(sm2.mtp_accepted) / static_cast<double>(sm2.mtp_drafted)) : 0.0;
    double avg2 = (sm2.mtp_verify_steps > 0) ? (static_cast<double>(gen_s2) / static_cast<double>(sm2.mtp_verify_steps)) : 1.0;
    std::printf("  MTP K=2 (hi-acc): %d tok in %.2fs -> %.2f tok/s | accept=%.1f%% (%llu/%llu, %.2f tok/step)\n",
                gen_s2, ts_s, static_cast<double>(gen_s2) / ts_s,
                acc2, static_cast<unsigned long long>(sm2.mtp_accepted),
                static_cast<unsigned long long>(sm2.mtp_drafted), avg2);
    return 0;
}
