#pragma once

#include "fermi/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace fermi {

struct Inkling2Config {
    int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_expert = 0, n_expert_used = 0, n_ff = 0;
    int loop_start = 0, loop_end = 0, loop_count = 0; // layers [start, end) run loop_count times
    int block_size = 0;                               // layers per attention-residual block
    int n_rel = 0, rel_extent = 0, n_swa = 0;
    int conv_k = 0;
    int vocab = 0, vocab_padded = 0;
    float rms_eps = 0, qk_clip = 0, rel_clip = 0;
    float log_floor = 0, log_alpha = 0;
    float situ_beta = 0, situ_linear_beta = 0, expert_scale = 0, logit_cap = 0;

    // Layer applications per token. Each has its own KV and convolution state.
    int n_slots() const { return n_layer + (loop_count - 1) * (loop_end - loop_start); }
};

// Reads the configuration of an `inkling2_loop` GGUF. Returns false and prints the reason if something is missing.
bool load_inkling2_config(const GgufMappedFile& gguf, Inkling2Config& cfg);

// Reference implementation of Inkling 2 Mini: CPU, fp32, one token at a time.
// It exists to be correct, so the fast engine can be checked against it.
class Inkling2RefEngine {
public:
    bool load(const std::string& gguf_path);
    void reset();

    // Runs one token. Returns the logits (unpadded vocabulary) if want_logits, else an empty vector.
    std::vector<float> forward(uint32_t token, bool want_logits);

    const Inkling2Config& config() const noexcept { return cfg_; }
    int pos() const noexcept { return pos_; }

    // Counts of (layer, expert) uses since load. Loop passes count separately.
    const std::vector<uint32_t>& expert_uses() const noexcept { return expert_uses_; }

private:
    using Vec = std::vector<float>;

    struct Tensor {
        const uint8_t* data = nullptr;
        GgmlType type = GgmlType::F32;
        int cols = 0, rows = 0;
        const float* f32() const { return reinterpret_cast<const float*>(data); }
    };

    enum Ctrl { kQ, kK, kV, kFfn, kCtrlCount };

    struct Layer {
        bool is_swa = false;
        Tensor q, k, v, o, gate, rel, sink;
        Tensor q_clip, rel_bias, rel_clip;
        Tensor k_conv, v_conv, attn_conv, ffn_conv;
        Tensor norm[3];                  // Q, K and V input norms; the same tensor in sliding-window layers
        Tensor k_dyn, v_dyn;             // full-attention layers only
        Tensor attn_query, ffn_query;    // attn_query is absent in layer 0
        Tensor ffn_norm, router, router_bias;
        Tensor gate_up, down, gate_up_scale, down_scale;
        Tensor msg_query, ctrl_down[kCtrlCount], ctrl_gain[kCtrlCount], ctrl_forget[kCtrlCount]; // looped layers only
    };

    struct Slot {
        Vec k, v;                                  // [pos][n_head_kv * head_dim]
        Vec k_hist, v_hist, attn_hist, ffn_hist;   // [conv_k - 1][channels], oldest first
    };

    Tensor get(const std::string& name, bool required = true);
    void matvec(const Tensor& w, const float* x, float* y, int row0 = 0, int n_rows = -1) const;
    Vec mix(const std::vector<Vec>& blocks, const Vec& cur, const float* queries, int n_queries) const;
    Vec control(const Vec& cur, const float* message, const Layer& l, int ctrl) const;
    void convolve(Vec& x, const Tensor& w, const Vec* taps, Vec& hist) const;
    Vec attention(const Layer& l, Slot& s, const Vec in[3]) const;
    Vec moe(int layer, const Vec& x);
    Vec run_layer(int layer, int slot, Vec cur, std::vector<Vec>& blocks, const Vec* messages);

    GgufMappedFile gguf_;
    Inkling2Config cfg_;
    std::vector<Layer> layers_;
    std::vector<Slot> slots_;
    Tensor tok_embd_, tok_norm_, out_, out_norm_, out_query_;
    std::vector<uint32_t> expert_uses_;
    bool missing_ = false;
    int pos_ = 0;
};

} // namespace fermi
