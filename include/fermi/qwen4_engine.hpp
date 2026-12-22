#pragma once

#include "fermi/dense_ops.hpp"
#include "fermi/gguf.hpp"
#include "fermi/qwen4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace fermi {

struct Qwen4StepProfile {
    double emb_ms = 0.0;
    double ple_ms = 0.0;
    double hc_ms = 0.0;
    double gdn_ms = 0.0;
    double qsa_ms = 0.0;
    double moe_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_ms = 0.0;
};

struct Qwen4FullLayer {
    int id = 0;
    bool is_full_attn = false;

    // Hyper-connections
    const GgufTensorInfo* hc_attn_norm = nullptr;
    const GgufTensorInfo* hc_attn_down_inject = nullptr; // [8192, 260]
    const GgufTensorInfo* hc_attn_up = nullptr;          // [256, 8192]
    const GgufTensorInfo* hc_ffn_norm = nullptr;
    const GgufTensorInfo* hc_ffn_down_inject = nullptr;
    const GgufTensorInfo* hc_ffn_up = nullptr;

    // GDN recurrent
    const GgufTensorInfo* attn_qkv_gate = nullptr;  // [2048, 12288] Q5_K
    const GgufTensorInfo* ssm_conv1d = nullptr;     // [4, 8192] F32
    const GgufTensorInfo* ssm_beta_alpha = nullptr; // [2048, 64] Q8_0
    const GgufTensorInfo* ssm_a = nullptr;          // [32] F32
    const GgufTensorInfo* ssm_dt_bias = nullptr;    // [32] F32
    const GgufTensorInfo* ssm_norm = nullptr;       // [128] F32
    const GgufTensorInfo* ssm_out = nullptr;        // [4096, 2048] Q8_0

    // QSA full attention
    const GgufTensorInfo* attn_q = nullptr;      // [2048, 8192] Q8_0
    const GgufTensorInfo* attn_k = nullptr;      // [2048, 512] Q8_0
    const GgufTensorInfo* attn_v = nullptr;      // [2048, 512] Q8_0
    const GgufTensorInfo* attn_q_norm = nullptr; // [256] F32
    const GgufTensorInfo* attn_k_norm = nullptr; // [256] F32
    const GgufTensorInfo* attn_output = nullptr; // [4096, 2048] Q8_0

    // Layer 1 PLE (optional)
    const GgufTensorInfo* ple_key = nullptr;
    const GgufTensorInfo* ple_value = nullptr;
    const GgufTensorInfo* ple_norm_key = nullptr;
    const GgufTensorInfo* ple_norm_query = nullptr;
    const GgufTensorInfo* ple_norm_conv = nullptr;
    const GgufTensorInfo* ple_conv1d = nullptr;
};

class Qwen4Engine {
public:
    bool init(const std::string& shard1_path, const std::string& shard2_path, int max_seq_len = 2048);
    void reset_state();

    // Runs one token through all 40 layers + LM head; returns greedy argmax token ID.
    uint32_t forward_token(uint32_t token_id, bool compute_logits, Qwen4StepProfile* prof = nullptr, int n_threads = 8);

    // Simple vocab lookup loaded from GGUF tokenizer.ggml.tokens
    std::string decode_token(uint32_t token_id) const;
    int32_t find_token_exact(const std::string& piece) const;
    uint32_t eos_token_id() const noexcept { return 248046; }

private:
    bool load_vocab_from_gguf(const std::string& shard1_path);

    void gr_read(
        const GgufTensorInfo* w_norm,
        const GgufTensorInfo* w_down_inject,
        const GgufTensorInfo* w_up,
        bool has_inject,
        float* mixed_out,
        float* inject_out,
        int n_threads);

    void gr_write(const float* block_out, const float* inject);
    void run_ple_layer1(uint32_t token_id, int n_threads);
    void run_gdn_layer(int l_idx, int gdn_idx, const float* mixed, float* block_out, int n_threads);
    void run_qsa_layer(int l_idx, int qsa_idx, const float* mixed, float* block_out, int n_threads);
    void run_shared_expert(int l_idx, const float* mixed, float* out, int n_threads);

    Qwen4Model model_;
    std::vector<Qwen4FullLayer> flayers_;

    const GgufTensorInfo* tok_embd_ = nullptr;
    const GgufTensorInfo* out_hc_norm_ = nullptr;
    const GgufTensorInfo* out_hc_down_ = nullptr;
    const GgufTensorInfo* out_hc_up_ = nullptr;
    const GgufTensorInfo* lm_head_ = nullptr;

    // Geometry constants for Qwen4-35B-A3B
    static constexpr int kEmbd = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHcDim = kEmbd * kHc; // 8192
    static constexpr int kHcLr = 256;
    static constexpr int kHeadQ = 16;
    static constexpr int kHeadKv = 2;
    static constexpr int kHeadDim = 256;
    static constexpr int kRopeDim = 64;
    static constexpr int kSsmState = 128;
    static constexpr int kSsmHk = 16;
    static constexpr int kSsmHv = 32;
    static constexpr int kSsmConvC = 8192;
    static constexpr int kSsmConvK = 4;
    static constexpr int kPleConvK = 4;
    static constexpr int kPleDil   = 3;  // the PLE convolution is dilated by the n-gram size
    static constexpr int kPleHist  = (kPleConvK - 1) * kPleDil;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 10000000.0f;

    // Runtime state
    int pos_ = 0;
    int max_seq_len_ = 2048;
    uint32_t prev_tok1_ = 248044;
    uint32_t prev_tok2_ = 248044;

    std::vector<float> R_; // [8192] residual stream stack
    std::vector<float> ple_conv_hist_; // [9 * 8192]

    // 30 GDN states
    std::vector<std::vector<float>> gdn_conv_state_; // each [3 * 8192]
    std::vector<std::vector<float>> gdn_ssm_state_;  // each [128 * 32 * 128]

    // 10 QSA KV caches (fp32 for Phase 3 correctness; Phase 4 moves to q8_0 VRAM)
    std::vector<std::vector<float>> qsa_k_cache_; // each [max_seq * 2 * 256]
    std::vector<std::vector<float>> qsa_v_cache_; // each [max_seq * 2 * 256]

    std::vector<int> layer_to_gdn_;
    std::vector<int> layer_to_qsa_;

    // Tokenizer vocabulary
    std::vector<std::string> vocab_;
};

} // namespace fermi
