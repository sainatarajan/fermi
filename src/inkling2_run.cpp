// Runs the fast Inkling 2 engine on token ids: prints the top 5 predictions per step (same format as fermi_inkling2_ref) and the speed.
// fermi_inkling2_run <model.gguf> --tokenize FILE... prints one line of token ids per plain-text file.
// fermi_inkling2_run <model.gguf> --render EFFORT FILE... does so for chat requests ({"messages":[...],"tools":[...]}).
// Usage: fermi_inkling2_run <model.gguf> <n_generate> [--ctx N] [--vram MiB] [--by-step] [--quiet] [--score K --dump FILE [--ref]] <id>... | @file
//   --by-step feeds the prompt through step() instead of prefill(), which must give the same predictions.
//   --score K --dump FILE reads K tokens as the prompt and feeds the rest one by one; FILE gets the logits after each token from
//   the K-th on, as fp32. With --ref the slow fp32 reference engine does it.
#include "fermi/bpe_tokenizer.hpp"
#include "fermi/chat_format.hpp"
#include "fermi/inkling2_hybrid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>

int main(int argc, char** argv) {
    if (argc > 4 && std::string(argv[2]) == "--render") {
        fermi::BpeTokenizer tok;
        if (!tok.load_from_gguf(argv[1])) return 1;
        for (int i = 4; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            const fermi::Json j = fermi::Json::parse({std::istreambuf_iterator<char>(f), {}});
            for (uint32_t t : fermi::render_chat_inkling2(tok, *j.find("messages"), j.find("tools"), argv[3])) std::printf("%u ", t);
            std::printf("\n");
        }
        return 0;
    }
    if (argc > 3 && std::string(argv[2]) == "--tokenize") {
        fermi::BpeTokenizer tok;
        if (!tok.load_from_gguf(argv[1])) return 1;
        for (int i = 3; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            const std::string text{std::istreambuf_iterator<char>(f), {}};
            const auto ids = tok.encode(text);
            for (uint32_t t : ids) std::printf("%u ", t);
            std::printf("\n");
            if (tok.decode_all(ids) != text) std::fprintf(stderr, "%s: decoding does not give the text back\n", argv[i]);
        }
        return 0;
    }
    int ctx = 16384, vram = 7100, n_gen = argc > 2 ? std::atoi(argv[2]) : 0;
    bool by_step = false, quiet = false, ref = false;
    size_t score = 0;
    std::string dump;
    std::vector<uint32_t> ids;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctx") ctx = std::atoi(argv[++i]);
        else if (a == "--vram") vram = std::atoi(argv[++i]);
        else if (a == "--by-step") by_step = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--ref") ref = true;
        else if (a == "--score") score = static_cast<size_t>(std::atoi(argv[++i]));
        else if (a == "--dump") dump = argv[++i];
        else if (a[0] == '@') { std::ifstream f(a.substr(1)); for (uint32_t t; f >> t;) ids.push_back(t); }
        else ids.push_back(static_cast<uint32_t>(std::atoi(argv[i])));
    }
    if (ids.empty()) { std::printf("usage: %s <model.gguf> <n_generate> [--ctx N] [--vram MiB] [--by-step] [--quiet] [--score K --dump FILE [--ref]] <id>... | @file\n", argv[0]); return 2; }
    using clock = std::chrono::steady_clock;
    const auto secs = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    std::ofstream df;
    if (score) df.open(dump, std::ios::binary);
    const auto write = [&](const std::vector<float>& lg) { df.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * sizeof(float))); };
    if (score && ref) {
        fermi::Inkling2RefEngine r;
        if (!r.load(argv[1])) return 1;
        for (size_t i = 0; i < ids.size(); ++i) if (const auto lg = r.forward(ids[i], i + 1 >= score); !lg.empty()) write(lg);
        return 0;
    }

    fermi::Inkling2Engine e;
    auto t0 = clock::now();
    if (!e.init(argv[1], ctx, vram)) return 1;
    const auto& s = e.stats();
    std::printf("loaded in %.1f s: dense %.0f MiB, state %.0f MiB, %d experts %.0f MiB\n", secs(t0), s.dense_mib, s.state_mib, s.expert_slots, s.experts_mib);

    if (score) {
        std::vector<float> lg;
        const auto put = [&](int row) {
            e.copy_logits(row, lg);
            for (float& x : lg) x = 30.0f * std::tanh(x / 30.0f);
            write(lg);
        };
        if (by_step) for (size_t i = 0; i < score; ++i) e.step({ids[i]});
        else e.prefill(ids.data(), score);
        put(0);
        for (size_t i = score; i < ids.size(); ++i) { e.step({ids[i]}); put(0); }
        return 0;
    }

    t0 = clock::now();
    uint32_t next = 0;
    int row = 0;
    if (by_step) {
        for (size_t i = 0; i < ids.size(); i += 4) {
            const auto r = e.step({ids.begin() + i, ids.begin() + std::min(ids.size(), i + 4)});
            next = r.back();
            row = static_cast<int>(r.size()) - 1;
        }
    } else {
        next = e.prefill(ids.data(), ids.size());
    }
    const double pre = secs(t0);
    std::printf("prompt: %zu tokens in %.2f s (%.0f tok/s)\n", ids.size(), pre, ids.size() / pre);

    const auto s0 = s;
    std::vector<float> lg;
    std::vector<uint32_t> out;
    double dec = 0;
    for (int g = 0; g < n_gen; ++g) {
        out.push_back(next);
        if (!quiet) {
            e.copy_logits(row, lg);
            for (float& x : lg) x = 30.0f * std::tanh(x / 30.0f);
            std::vector<int> o(lg.size());
            std::iota(o.begin(), o.end(), 0);
            std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            double sum = 0;
            for (float x : lg) sum += std::exp(static_cast<double>(x) - lg[o[0]]);
            std::printf("step %d:", g);
            for (int k = 0; k < 5; ++k) std::printf(" %d %.4f", o[k], static_cast<double>(lg[o[k]]) - lg[o[0]] - std::log(sum));
            std::printf("\n");
        }
        if (g + 1 == n_gen) break;
        const auto t1 = clock::now();
        next = e.step({next})[0];
        dec += secs(t1);
        row = 0;
    }
    const double n = static_cast<double>(s.steps - s0.steps);
    if (n > 0) {
        const double g = static_cast<double>(s.expert_gpu - s0.expert_gpu), c = static_cast<double>(s.expert_cpu - s0.expert_cpu);
        std::printf("decode: %.0f tokens, %.1f tok/s | %.1f ms/step: gpu-wait %.1f, cpu experts %.1f | %.0f%% of experts on GPU | %.2f swaps/step\n", n, n / dec,
                    1000 * dec / n, (s.ms_wait - s0.ms_wait) / n, (s.ms_cold - s0.ms_cold) / n, 100 * g / (g + c), static_cast<double>(s.swaps - s0.swaps) / n);
    }
    std::printf("ids:");
    for (uint32_t t : out) std::printf(" %u", t);
    std::printf("\n");
    e.save_profile();
    return 0;
}
