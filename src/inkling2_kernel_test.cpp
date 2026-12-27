// Checks the Inkling 2 expert kernels against fp32 math on real weights, then measures their speed.
// Usage: fermi_inkling2_kernels <model.gguf>
#include "fermi/dense_ops.hpp"
#include "fermi/inkling2_engine.hpp"
#include "fermi/inkling2_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace fermi;

namespace {

struct LayerExperts {
    const uint8_t *gate_up, *down;
    GgmlType t_gate_up, t_down;
    size_t gate_up_bytes, down_bytes; // per expert
    const float* scale;
    InkExpert at(int e) const {
        return {gate_up + e * gate_up_bytes, down + e * down_bytes, t_gate_up, t_down, scale ? scale[e] : 1.0f};
    }
};

std::vector<float> matvec(GgmlType t, const void* w, int rows, int cols, const float* x) {
    std::vector<float> y(rows), row(cols);
    for (int r = 0; r < rows; ++r) {
        dequantize_row(t, w, r, cols, row.data());
        double s = 0;
        for (int c = 0; c < cols; ++c) s += static_cast<double>(row[c]) * x[c];
        y[r] = static_cast<float>(s);
    }
    return y;
}

void add_reference(const InkShape& s, const InkExpert& e, const float* x, float weight, float* y) {
    const auto gu = matvec(e.t_gate_up, e.gate_up, 2 * s.n_ff, s.n_embd, x);
    std::vector<float> h(s.n_ff);
    for (int i = 0; i < s.n_ff; ++i) {
        const float g = gu[i] * e.gate_up_scale, u = gu[s.n_ff + i] * e.gate_up_scale;
        h[i] = s.situ_beta * std::tanh(g / s.situ_beta) / (1 + std::exp(-g)) * s.situ_linear_beta * std::tanh(u / s.situ_linear_beta);
    }
    const auto d = matvec(e.t_down, e.down, s.n_embd, s.n_ff, h.data());
    for (int i = 0; i < s.n_embd; ++i) y[i] += weight * d[i];
}

// |a - b| / |b|
double rel_error(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += std::pow(double(a[i]) - b[i], 2); n += std::pow(double(b[i]), 2); }
    return std::sqrt(d / n);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("usage: %s <model.gguf>\n", argv[0]); return 2; }
    GgufMappedFile f;
    Inkling2Config c;
    if (!f.open(argv[1]) || !load_inkling2_config(f, c)) return 1;
    const InkShape s{c.n_embd, c.n_ff, c.situ_beta, c.situ_linear_beta};

    const auto layer = [&](int l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto *g = f.find_tensor(p + "ffn_gate_up_exps.weight"), *d = f.find_tensor(p + "ffn_down_exps.weight"), *k = f.find_tensor(p + "ffn_gate_up_exps.scale");
        const auto bytes = [](const GgufTensorInfo& t) { return static_cast<size_t>(t.dims[0] * t.dims[1] / ggml_type_block_size(t.type) * ggml_type_byte_size(t.type)); };
        return LayerExperts{f.tensor_data(*g), f.tensor_data(*d), g->type, d->type, bytes(*g), bytes(*d), k ? reinterpret_cast<const float*>(f.tensor_data(*k)) : nullptr};
    };

    std::mt19937 rng(1);
    std::normal_distribution<float> gauss;
    constexpr int T = 4, K = 8;
    std::vector<float> X(static_cast<size_t>(T) * s.n_embd);
    for (float& v : X) v = gauss(rng);

    void* d_scratch; float *d_X, *d_Y;
    cudaMalloc(&d_scratch, ink_gpu_scratch_bytes(s));
    cudaMalloc(&d_X, X.size() * 4);
    cudaMalloc(&d_Y, X.size() * 4);
    cudaMemcpy(d_X, X.data(), X.size() * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    std::printf("Accuracy vs fp32 (4 tokens, experts shared by 1 to 4 of them)\n");
    for (int l : {0, 10, 20, 21, 22, 23}) {
        const LayerExperts le = layer(l);
        const int toks[4][4] = {{0}, {1, 3}, {0, 1, 2}, {0, 1, 2, 3}};
        const float ws[4] = {0.9f, 1.3f, 0.4f, 2.0f};
        std::vector<InkCpuJob> jobs;
        std::vector<float> ref(X.size()), cpu(X.size()), gpu(X.size());
        for (int j = 0; j < 4; ++j) {
            jobs.push_back({le.at(j * 31 + 5), j + 1, toks[j], ws});
            for (int i = 0; i <= j; ++i) add_reference(s, jobs[j].expert, &X[static_cast<size_t>(toks[j][i]) * s.n_embd], ws[i], &ref[static_cast<size_t>(toks[j][i]) * s.n_embd]);
        }
        ink_cpu_experts(s, jobs.data(), 4, X.data(), cpu.data(), T);
        const double e_cpu = rel_error(cpu, ref);
        ok &= e_cpu < 0.02;
        std::printf("  layer %2d %-6s / %-6s CPU %.4f%%", l, ggml_type_name(le.t_gate_up), ggml_type_name(le.t_down), 100 * e_cpu);
        if (le.t_gate_up == GgmlType::NVFP4 && le.t_down == GgmlType::NVFP4) {
            InkGpuBatch b;
            b.n = 4; b.T = T;
            std::vector<void*> mem;
            const auto up = [&](const void* p, size_t n) { void* d; cudaMalloc(&d, n); cudaMemcpy(d, p, n, cudaMemcpyHostToDevice); mem.push_back(d); return d; };
            for (int j = 0; j < 4; ++j) {
                InkGpuJob& g = b.jobs[j];
                g.gate_up = up(jobs[j].expert.gate_up, le.gate_up_bytes);
                g.down = up(jobs[j].expert.down, le.down_bytes);
                g.gate_up_scale = jobs[j].expert.gate_up_scale;
                g.cnt = j + 1; g.h_off = b.n_pairs; b.n_pairs += g.cnt;
                std::copy(toks[j], toks[j] + 4, g.tok);
                std::copy(ws, ws + 4, g.w);
            }
            cudaMemset(d_Y, 0, X.size() * 4);
            ink_gpu_experts(s, b, d_X, d_Y, d_scratch, nullptr);
            cudaMemcpy(gpu.data(), d_Y, gpu.size() * 4, cudaMemcpyDeviceToHost);
            const double e_gpu = rel_error(gpu, ref);
            ok &= e_gpu < 0.02 && cudaGetLastError() == cudaSuccess;
            std::printf("  GPU %.4f%%", 100 * e_gpu);
            for (void* m : mem) cudaFree(m);
        }
        std::printf("\n");
    }

    // Speed of one decode step's worth of experts: 8 per layer, from the 12 looped layers, too much data for the CPU cache
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
    const int tok0[4] = {0, 1, 2, 3};
    const float w1[4] = {1, 1, 1, 1};
    const LayerExperts first = layer(c.loop_start);
    const double mb = (first.gate_up_bytes + first.down_bytes) / 1e6;
    std::printf("Speed (%.2f MB per expert)\n", mb);
    for (int cnt : {1, 4}) {
        std::vector<double> times;
        for (int rep = 0; rep < 6; ++rep) {
            double total = 0;
            for (int l = c.loop_start; l < c.loop_end; ++l) {
                const LayerExperts le = layer(l);
                std::vector<InkCpuJob> jobs;
                for (int k = 0; k < K; ++k) jobs.push_back({le.at(k * 16 + 3), cnt, tok0, w1});
                std::vector<float> y(X.size());
                const auto t0 = clock::now();
                ink_cpu_experts(s, jobs.data(), K, X.data(), y.data(), cnt);
                total += ms(t0);
            }
            if (rep) times.push_back(total); // the first pass reads the file
        }
        std::sort(times.begin(), times.end());
        const int n = K * (c.loop_end - c.loop_start);
        std::printf("  CPU, %d token(s): %.3f ms per expert, %.1f GB/s\n", cnt, times[2] / n, mb * n / times[2]);
    }
    {
        const int n = K * (c.loop_end - c.loop_start);
        const size_t one = first.gate_up_bytes + first.down_bytes;
        uint8_t* slab;
        cudaMalloc(&slab, one * n);
        for (int i = 0; i < n; ++i) {
            const LayerExperts le = layer(c.loop_start + i / K);
            const InkExpert e = le.at(i % K * 16 + 3);
            cudaMemcpy(slab + i * one, e.gate_up, le.gate_up_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(slab + i * one + le.gate_up_bytes, e.down, le.down_bytes, cudaMemcpyHostToDevice);
        }
        for (int cnt : {1, 4}) {
            std::vector<double> times;
            for (int rep = 0; rep < 12; ++rep) {
                cudaDeviceSynchronize();
                const auto t0 = clock::now();
                for (int l = 0; l < n / K; ++l) {
                    InkGpuBatch b;
                    b.n = K; b.T = cnt;
                    for (int k = 0; k < K; ++k) {
                        InkGpuJob& g = b.jobs[k];
                        g.gate_up = slab + (l * K + k) * one;
                        g.down = slab + (l * K + k) * one + first.gate_up_bytes;
                        g.cnt = cnt; g.h_off = b.n_pairs; b.n_pairs += cnt;
                        std::copy(tok0, tok0 + 4, g.tok);
                        std::copy(w1, w1 + 4, g.w);
                    }
                    ink_gpu_experts(s, b, d_X, d_Y, d_scratch, nullptr);
                }
                cudaDeviceSynchronize();
                if (rep >= 2) times.push_back(ms(t0));
            }
            std::sort(times.begin(), times.end());
            std::printf("  GPU, %d token(s): %.3f ms per expert, %.1f GB/s\n", cnt, times[5] / n, mb * n / times[5]);
        }
        ok &= cudaGetLastError() == cudaSuccess;
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
