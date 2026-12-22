#pragma once

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/gguf.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace fermi {

struct Qwen4LayerTensors {
    int layer_id = 0;
    bool is_full_attn = false; // QSA vs GDN recurrent

    const GgufTensorInfo* ffn_gate_inp = nullptr;       // [2048, 256] F32 router
    const GgufTensorInfo* ffn_gate_exps = nullptr;      // [2048, 512, 256] IQ4_XS (or Q5_K on blk.40)
    const GgufTensorInfo* ffn_up_exps = nullptr;        // [2048, 512, 256] IQ4_XS
    const GgufTensorInfo* ffn_down_exps = nullptr;      // [512, 2048, 256] Q4_K
    const GgufTensorInfo* ffn_gate_shexp = nullptr;     // [2048, 512] Q8_0
    const GgufTensorInfo* ffn_up_shexp = nullptr;       // [2048, 512] Q8_0
    const GgufTensorInfo* ffn_down_shexp = nullptr;     // [512, 2048] Q8_0
    const GgufTensorInfo* ffn_gate_inp_shexp = nullptr; // [2048] F32
};

struct RoutedExpert {
    int expert_id = 0;
    float weight = 0.0f;
};

class Qwen4Model {
public:
    bool load(const std::string& shard1_path, const std::string& shard2_path);

    const GgufMappedFile& shard1() const noexcept { return shard1_; }
    DirectIoPleTable& ple() noexcept { return ple_; }
    const std::vector<Qwen4LayerTensors>& layers() const noexcept { return layers_; }
    const Qwen4LayerTensors& mtp_layer() const noexcept { return mtp_layer_; }

    // Exact zero-copy pointer to expert `e`'s matrix inside Shard 1 mmap
    const uint8_t* expert_slice(const GgufTensorInfo* tensor_3d, int expert_id) const noexcept;

    // Reads expert weights into the page cache and working set so no prompt pays for disk faults. The pages stay
    // file-backed and unlocked, so Windows can still reclaim them. Experts with in_vram(layer, expert) come last: decode
    // needs their RAM copy only once they are evicted. Stops when less than `keep_free_bytes` RAM is left. Returns bytes loaded.
    // Drops file-backed pages from the working set (e.g. weights that now live in VRAM). They re-fault if touched again.
    static void release_pages(const void* p, uint64_t n_bytes);
    uint64_t preload_experts(uint64_t keep_free_bytes, const std::function<bool(int, int)>& in_vram) const;

    // Top-k softmax router for a single token activation x[n_embd]
    std::vector<RoutedExpert> route_top_k(int layer_id, const float* x, int top_k = 8) const;

    // Executes one full MoE routed FFN layer (top-8 experts, SiLU(gate)*up -> down)
    // using Zen 4 AVX-512 VNNI on real GGUF weights.
    void run_moe_routed_vnni(
        int layer_id,
        const float* x,
        const std::vector<RoutedExpert>& routed,
        float* y_out,
        int n_threads = 8) const;

    // Scalar fp32 reference for exact parity verification on real GGUF weights
    void run_moe_routed_scalar(
        int layer_id,
        const float* x,
        const std::vector<RoutedExpert>& routed,
        float* y_out) const;

private:
    GgufMappedFile shard1_;
    DirectIoPleTable ple_;
    std::vector<Qwen4LayerTensors> layers_; // 40 trunk layers
    Qwen4LayerTensors mtp_layer_{};         // blk.40 MTP layer
};

} // namespace fermi
