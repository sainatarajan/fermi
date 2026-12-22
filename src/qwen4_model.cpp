#include "fermi/qwen4_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <atomic>
#include <iostream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fermi {

namespace {

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

Qwen4LayerTensors map_layer(const GgufMappedFile& f, int l) {
    Qwen4LayerTensors lt{};
    lt.layer_id = l;
    const std::string p = "blk." + std::to_string(l) + ".";
    lt.is_full_attn = (f.find_tensor(p + "attn_q.weight") != nullptr);
    lt.ffn_gate_inp       = f.find_tensor(p + "ffn_gate_inp.weight");
    lt.ffn_gate_exps      = f.find_tensor(p + "ffn_gate_exps.weight");
    lt.ffn_up_exps        = f.find_tensor(p + "ffn_up_exps.weight");
    lt.ffn_down_exps      = f.find_tensor(p + "ffn_down_exps.weight");
    lt.ffn_gate_shexp     = f.find_tensor(p + "ffn_gate_shexp.weight");
    lt.ffn_up_shexp       = f.find_tensor(p + "ffn_up_shexp.weight");
    lt.ffn_down_shexp     = f.find_tensor(p + "ffn_down_shexp.weight");
    lt.ffn_gate_inp_shexp = f.find_tensor(p + "ffn_gate_inp_shexp.weight");
    return lt;
}

} // namespace

bool Qwen4Model::load(const std::string& shard1_path, const std::string& shard2_path) {
    if (!shard1_.open(shard1_path, /*map_entire_file=*/true)) {
        return false;
    }
    const auto& s = shard1_.summary();
    const int n_trunk = static_cast<int>(s.block_count > s.nextn_predict_layers ? (s.block_count - s.nextn_predict_layers) : s.block_count);
    layers_.clear();
    layers_.reserve(static_cast<size_t>(n_trunk));
    for (int l = 0; l < n_trunk; ++l) {
        layers_.push_back(map_layer(shard1_, l));
    }
    if (s.nextn_predict_layers > 0) {
        mtp_layer_ = map_layer(shard1_, n_trunk);
    }
    ple_.open(shard2_path);
    return !layers_.empty();
}

const uint8_t* Qwen4Model::expert_slice(const GgufTensorInfo* tensor_3d, int expert_id) const noexcept {
    if (!tensor_3d || tensor_3d->n_dims < 3) return nullptr;
    const uint64_t n_experts = tensor_3d->dims[2];
    if (expert_id < 0 || static_cast<uint64_t>(expert_id) >= n_experts) return nullptr;
    const uint64_t bytes_per_expert = tensor_3d->n_bytes / n_experts;
    const uint8_t* base = shard1_.tensor_data(*tensor_3d);
    if (!base) return nullptr;
    return base + static_cast<size_t>(expert_id) * static_cast<size_t>(bytes_per_expert);
}

void Qwen4Model::release_pages(const void* p, uint64_t n_bytes) {
#ifdef _WIN32
    VirtualUnlock(const_cast<void*>(p), static_cast<SIZE_T>(n_bytes)); // on unlocked pages this just trims the working set
#else
    (void)p;
    (void)n_bytes;
#endif
}

uint64_t Qwen4Model::preload_experts(uint64_t keep_free_bytes, const std::function<bool(int, int)>& in_vram) const {
#ifdef _WIN32
    constexpr int kGroup = 16;
    const int n_trunk = static_cast<int>(layers_.size());
    const auto ranges = [&](int l, int e0, bool want_vram) {
        const Qwen4LayerTensors& lt = l < n_trunk ? layers_[static_cast<size_t>(l)] : mtp_layer_;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> out;
        for (int e = e0; e < e0 + kGroup; ++e) {
            if ((l < n_trunk && in_vram(l, e)) != want_vram) continue;
            for (const auto* t : {lt.ffn_gate_exps, lt.ffn_up_exps, lt.ffn_down_exps}) {
                if (const uint8_t* p = expert_slice(t, e)) out.push_back({const_cast<uint8_t*>(p), static_cast<SIZE_T>(t->n_bytes / t->dims[2])});
            }
        }
        return out;
    };
    const int n_items = (n_trunk + 1) * (256 / kGroup);

    // Uploading to VRAM faulted these pages in. Drop them first so the CPU-side experts get the RAM if it is short.
    for (int i = 0; i < n_items; ++i) {
        for (const auto& r : ranges(i / (256 / kGroup), (i % (256 / kGroup)) * kGroup, true)) release_pages(r.VirtualAddress, r.NumberOfBytes);
    }

    std::atomic<int> next{0};
    std::atomic<uint64_t> loaded{0};
    std::atomic<bool> stop{false};
    cpu_parallel_items(8, [&](int, int) {
        while (!stop.load()) {
            const int raw = next.fetch_add(1);
            if (raw >= 2 * n_items) return;
            const bool vram_pass = raw >= n_items;
            const int i = n_items - 1 - raw % n_items; // MTP experts first: every draft needs them
            auto rs = ranges(i / (256 / kGroup), (i % (256 / kGroup)) * kGroup, vram_pass);
            if (rs.empty()) continue;
            uint64_t bytes = 0;
            for (const auto& r : rs) bytes += r.NumberOfBytes;
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys < keep_free_bytes + bytes) { stop = true; return; }
            PrefetchVirtualMemory(GetCurrentProcess(), rs.size(), rs.data(), 0);
            volatile uint8_t sink = 0;
            for (const auto& r : rs) for (SIZE_T o = 0; o < r.NumberOfBytes; o += 4096) sink = static_cast<const uint8_t*>(r.VirtualAddress)[o];
            (void)sink;
            loaded += bytes;
        }
    });
    return loaded.load();
#else
    (void)keep_free_bytes;
    (void)in_vram;
    return 0;
#endif
}

std::vector<RoutedExpert> Qwen4Model::route_top_k(int layer_id, const float* x, int top_k) const {
    const auto& lt = layers_[static_cast<size_t>(layer_id)];
    const int n_embd = static_cast<int>(lt.ffn_gate_inp->dims[0]);
    const int n_exp  = static_cast<int>(lt.ffn_gate_inp->dims[1]);
    const float* W = reinterpret_cast<const float*>(shard1_.tensor_data(*lt.ffn_gate_inp));

    std::vector<std::pair<float, int>> logits(static_cast<size_t>(n_exp));
    float max_l = -1e30f;
    for (int e = 0; e < n_exp; ++e) {
        const float* row = W + static_cast<size_t>(e) * n_embd;
        float dot = 0.0f;
        for (int i = 0; i < n_embd; ++i) dot += row[i] * x[i];
        logits[static_cast<size_t>(e)] = {dot, e};
        if (dot > max_l) max_l = dot;
    }

    // Softmax over all experts, then select top-k and renormalize (Qwen MoE routing)
    std::partial_sort(
        logits.begin(),
        logits.begin() + top_k,
        logits.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<RoutedExpert> out(static_cast<size_t>(top_k));
    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float p = std::exp(logits[static_cast<size_t>(k)].first - max_l);
        out[static_cast<size_t>(k)] = RoutedExpert{logits[static_cast<size_t>(k)].second, p};
        sum_w += p;
    }
    for (auto& r : out) r.weight /= sum_w;
    return out;
}

void Qwen4Model::run_moe_routed_vnni(
    int layer_id,
    const float* x,
    const std::vector<RoutedExpert>& routed,
    float* y_out,
    int /*n_threads*/) const
{
    const auto& lt = layers_[static_cast<size_t>(layer_id)];
    const int n_embd = static_cast<int>(lt.ffn_gate_exps->dims[0]); // 2048
    const int n_ff   = static_cast<int>(lt.ffn_gate_exps->dims[1]); // 512

    ColdExpertJob jobs[8];
    int n_jobs = std::min<int>(static_cast<int>(routed.size()), 8);
    for (int i = 0; i < n_jobs; ++i) {
        jobs[i].w_gate = expert_slice(lt.ffn_gate_exps, routed[static_cast<size_t>(i)].expert_id);
        jobs[i].w_up   = expert_slice(lt.ffn_up_exps,   routed[static_cast<size_t>(i)].expert_id);
        jobs[i].w_down = expert_slice(lt.ffn_down_exps, routed[static_cast<size_t>(i)].expert_id);
        jobs[i].t_gate = lt.ffn_gate_exps->type;
        jobs[i].t_up   = lt.ffn_up_exps->type;
        jobs[i].t_down = lt.ffn_down_exps->type;
        jobs[i].weight = routed[static_cast<size_t>(i)].weight;
    }
    run_cold_experts_parallel_vnni(jobs, n_jobs, x, y_out, n_embd, n_ff);
}

void Qwen4Model::run_moe_routed_scalar(
    int layer_id,
    const float* x,
    const std::vector<RoutedExpert>& routed,
    float* y_out) const
{
    const auto& lt = layers_[static_cast<size_t>(layer_id)];
    const int n_embd = static_cast<int>(lt.ffn_gate_exps->dims[0]);
    const int n_ff   = static_cast<int>(lt.ffn_gate_exps->dims[1]);

    std::fill(y_out, y_out + n_embd, 0.0f);
    std::vector<float> gate(static_cast<size_t>(n_ff));
    std::vector<float> up(static_cast<size_t>(n_ff));
    std::vector<float> hidden(static_cast<size_t>(n_ff));
    std::vector<float> down(static_cast<size_t>(n_embd));

    for (const auto& r : routed) {
        const uint8_t* wg = expert_slice(lt.ffn_gate_exps, r.expert_id);
        const uint8_t* wu = expert_slice(lt.ffn_up_exps,   r.expert_id);
        const uint8_t* wd = expert_slice(lt.ffn_down_exps, r.expert_id);

        iq4_xs_gemm_scalar(reinterpret_cast<const BlockIq4Xs*>(wg), x, gate.data(), n_ff, n_embd, 1);
        iq4_xs_gemm_scalar(reinterpret_cast<const BlockIq4Xs*>(wu), x, up.data(),   n_ff, n_embd, 1);
        for (int i = 0; i < n_ff; ++i) {
            hidden[static_cast<size_t>(i)] = silu(gate[static_cast<size_t>(i)]) * up[static_cast<size_t>(i)];
        }
        q4_k_gemm_scalar(reinterpret_cast<const BlockQ4K*>(wd), hidden.data(), down.data(), n_embd, n_ff, 1);

        for (int i = 0; i < n_embd; ++i) {
            y_out[i] += r.weight * down[static_cast<size_t>(i)];
        }
    }
}

} // namespace fermi
