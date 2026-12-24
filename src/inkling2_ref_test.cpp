// Runs the Inkling 2 reference engine on token ids and prints the top 5 predictions at the end of the prompt and after each generated token.
// Usage: fermi_inkling2_ref <model.gguf> <n_generate> <id> <id> ...
#include "fermi/inkling2_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <model.gguf> <n_generate> <id>...\n", argv[0]);
        return 2;
    }
    using clock = std::chrono::steady_clock;
    const auto secs = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    fermi::Inkling2RefEngine engine;
    auto t0 = clock::now();
    if (!engine.load(argv[1])) return 1;
    std::printf("loaded in %.1f s, %d layer applications per token\n", secs(t0), engine.config().n_slots());

    t0 = clock::now();
    std::vector<float> logits;
    for (int i = 3; i < argc; ++i) logits = engine.forward(static_cast<uint32_t>(std::atoi(argv[i])), i + 1 == argc);
    const int n_gen = std::atoi(argv[2]);
    for (int g = 0; g < n_gen; ++g) {
        if (logits.empty()) return 1;
        std::vector<int> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        double sum = 0.0;
        for (float x : logits) sum += std::exp(static_cast<double>(x) - logits[ids[0]]);
        std::printf("step %d:", g);
        for (int k = 0; k < 5; ++k) std::printf(" %d %.4f", ids[k], static_cast<double>(logits[ids[k]]) - logits[ids[0]] - std::log(sum));
        std::printf("\n");
        std::fflush(stdout);
        if (g + 1 < n_gen) logits = engine.forward(static_cast<uint32_t>(ids[0]), true);
    }
    std::printf("%d tokens in %.1f s (%.2f s/token)\n", engine.pos(), secs(t0), secs(t0) / engine.pos());
    return 0;
}
