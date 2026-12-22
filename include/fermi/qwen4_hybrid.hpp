#pragma once

#include "fermi/cuda_engine_ops.hpp"
#include "fermi/cuda_prefill_ops.hpp"
#include "fermi/qwen4_model.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fermi {

struct HybridStats {
    double vram_dense_mib = 0.0;
    double vram_experts_mib = 0.0;
    double vram_state_mib = 0.0;
    size_t hot_experts_resident = 0;
    uint64_t expert_gpu_hits = 0;
    uint64_t expert_cpu_misses = 0;
    // Cumulative per-stage wall ms for profiling
    double ms_dense_sync = 0.0;
    double ms_cpu_moe = 0.0;
    double ms_lm_head = 0.0;
    double ms_ple = 0.0;
    uint64_t tokens_timed = 0;
    // MTP speculative decoding telemetry
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_verify_steps = 0;
    // Speculative decode timing (cumulative since reset_state)
    double ms_draft = 0.0;
    double ms_verify = 0.0;
    double ms_verify_wait = 0.0;  // host blocked on per-layer router results
    double ms_verify_cold = 0.0;  // CPU expert compute
    double ms_swap = 0.0;         // host time spent choosing and staging swaps
    uint64_t expert_swaps = 0;
};

struct StateCheckpoint {
    int pos = 0;
    uint32_t prev_tok1 = 248044;
    uint32_t prev_tok2 = 248044;
    std::vector<uint32_t> token_history;
    std::vector<float> ple_conv_hist;
    std::vector<std::vector<float>> gdn_conv_host;
    std::vector<std::vector<float>> gdn_ssm_host;
    std::vector<float> trunk_h; // hidden state of the last token, input of the next MTP position
    size_t bytes() const noexcept {
        size_t n = token_history.size() * sizeof(uint32_t) + (ple_conv_hist.size() + trunk_h.size()) * sizeof(float);
        for (const auto& v : gdn_conv_host) n += v.size() * sizeof(float);
        for (const auto& v : gdn_ssm_host) n += v.size() * sizeof(float);
        return n;
    }
};

class Qwen4HybridEngine {
public:
    Qwen4HybridEngine() = default;
    ~Qwen4HybridEngine();

    Qwen4HybridEngine(const Qwen4HybridEngine&) = delete;
    Qwen4HybridEngine& operator=(const Qwen4HybridEngine&) = delete;

    // Loads Shard 1 (zero-copy mmap), Shard 2 (Direct-IO PLE), uploads all 2.33 GiB dense weights
    // to RTX 4060 VRAM, and pins up to `vram_expert_mib` of hot experts in VRAM.
    bool init(
        const std::string& shard1_path,
        const std::string& shard2_path,
        int max_seq_len = 2048,
        size_t vram_expert_mib = 3072);

    void destroy();
    void reset_state();

    // Executes 1 token through all 40 layers (GPU dense + parallel GPU/CPU MoE) + GPU LM head.
    uint32_t forward_token(uint32_t token_id, bool compute_logits, int cpu_threads = 8);

    // Batched chunked GPU Tensor-Core prefill (cuBLAS FP16 GEMM + expert-grouped multi-token MoE).
    // Returns greedy next token ID after the last token if `compute_last_logits` is true.
    uint32_t prefill_tokens_batched(
        const std::vector<uint32_t>& tokens,
        bool compute_last_logits = true,
        int chunk_size = 64,
        int cpu_threads = 8);

    // State checkpoint/restore for prefix KV+GDN reuse (warm agent turns) & speculative rollback
    StateCheckpoint save_checkpoint(const std::vector<uint32_t>& token_history) const;
    void restore_checkpoint(const StateCheckpoint& ckpt);

    // Copies the attention KV of positions [0, n_pos) to host memory of kv_bytes(n_pos) bytes, and back.
    size_t kv_bytes(int n_pos) const noexcept;
    void save_kv(int n_pos, uint8_t* dst) const;
    // saved_pos is the n_pos that src was saved with, which sets its layout; n_pos may be smaller.
    void restore_kv(int n_pos, const uint8_t* src, int saved_pos);

    // Logits of the last computed position (after a prefill or forward_token that asked for logits).
    void copy_last_logits(std::vector<float>& out) const;
    // Teacher-forces 3 given tokens through the batched verify path that decoding uses; out holds 3 rows of logits.
    void score_tokens3(const std::vector<uint32_t>& toks, std::vector<float>& out, int cpu_threads = 8);

    // Prompt-lookup speculative decoding step (verifies up to n_draft matched tokens with exact rollback)
    std::vector<uint32_t> decode_step_speculative(
        uint32_t last_tok,
        const std::vector<uint32_t>& context_tokens,
        int n_draft_max = 3,
        int cpu_threads = 8);

    int current_pos() const noexcept { return pos_; }
    int max_seq_len() const noexcept { return max_seq_len_; }

    std::string decode_token(uint32_t token_id) const;
    int32_t find_token_exact(const std::string& piece) const;
    uint32_t eos_token_id() const noexcept { return 248046; }
    const HybridStats& stats() const noexcept { return stats_; }

private:
    struct DevTensor {
        void* ptr = nullptr;
        GgmlType type = GgmlType::F32;
        uint64_t n_bytes = 0;
    };

    struct DevLayer {
        bool is_full_attn = false;
        DevTensor hc_attn_norm, hc_attn_di, hc_attn_up;
        DevTensor hc_ffn_norm, hc_ffn_di, hc_ffn_up;
        // GDN
        DevTensor attn_qkv_gate, ssm_conv1d, ssm_beta_alpha, ssm_a, ssm_dt_bias, ssm_norm, ssm_out;
        // QSA
        DevTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
        // MoE router + shared expert
        DevTensor ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    };

    struct HotExpertDev {
        void* d_gate = nullptr;
        void* d_up   = nullptr;
        void* d_down = nullptr;
        GgmlType t_gate = GgmlType::IQ4_XS;
        GgmlType t_up   = GgmlType::IQ4_XS;
        GgmlType t_down = GgmlType::Q4_K;
        int expert_id = -1;
    };

    // Decode-time hot-set adaptation: decaying per-step heat, uploads on copy_stream_ while the next step runs.
    void decay_decode_heat();
    void poll_expert_swaps(bool wait);
    void schedule_expert_swaps(int max_swaps);
    // Stores the MTP layer's K/V for n committed tokens at positions pos.. . Each token is paired with the trunk state of the token
    // before it: d_h_prev for the first, then the rows of d_h ([n - 1, 8192]).
    void mtp_store_kv(const uint32_t* toks, int n, int pos, const float* d_h_prev, const float* d_h);
    uint32_t mtp_forward_one(uint32_t emb_tok, const float* d_h_in, int mtp_pos, bool compute_logits, int cpu_threads);
    void verify_tokens_batch(
        const std::vector<uint32_t>& toks,
        std::vector<uint32_t>& pred_toks,
        std::vector<std::vector<float>>& ple_snaps,
        int cpu_threads);

    DevTensor upload_tensor(const GgufTensorInfo* t);
    bool load_vocab(const std::string& shard1_path);
    void gpu_gr_read(const DevTensor& wn, const DevTensor& wdi, const DevTensor& wup, bool has_inject);
    void run_ple_layer1_host(uint32_t token_id, int cpu_threads);

    Qwen4Model model_;
    std::vector<DevLayer> dlayers_;
    std::vector<void*> all_dev_allocs_;

    DevTensor d_out_hc_norm_, d_out_hc_down_, d_out_hc_up_, d_lm_head_;
    DevTensor d_ple_key_, d_ple_val_, d_ple_nk_, d_ple_nq_, d_ple_nc_, d_ple_conv_;
    float* d_ple_emb_ = nullptr;
    float* d_ple_key_out_ = nullptr;
    float* d_ple_val_out_ = nullptr;
    float* d_ple_hist_ = nullptr;
    const GgufTensorInfo* tok_embd_ = nullptr;
    const GgufTensorInfo* ple_key_ = nullptr;
    const GgufTensorInfo* ple_val_ = nullptr;
    const GgufTensorInfo* ple_nk_ = nullptr;
    const GgufTensorInfo* ple_nq_ = nullptr;
    const GgufTensorInfo* ple_nc_ = nullptr;
    const GgufTensorInfo* ple_conv_ = nullptr;

    // Hot VRAM expert table: key = (layer << 16) | expert_id
    std::unordered_map<uint32_t, HotExpertDev> hot_experts_;
    std::vector<std::vector<uint32_t>> layer_vram_experts_; // resident expert IDs per layer
    std::vector<std::array<uint32_t, 256>> expert_heat_;    // online routing heat per (layer, expert)
    void* copy_stream_ = nullptr;
    std::vector<std::array<float, 256>> decode_heat_;       // decode routing only; prefill counts would swamp it
    struct PendingSwap { int layer = 0; int expert = 0; HotExpertDev slot; };
    std::vector<PendingSwap> pending_swaps_;                // evicted slots whose new weights are still uploading
    void* ev_swap_ = nullptr;

    // GPU states & scratch
    void* stream_ = nullptr;
    void* ev_router_ = nullptr;
    void* ev_flush_ = nullptr;
    float* d_R_ = nullptr;          // [8192]
    float* d_xn_ = nullptr;         // [8192]
    float* d_di_ = nullptr;         // [260]
    float* d_gate_hc_ = nullptr;    // [8192]
    float* d_mixed_ = nullptr;      // [2048]
    float* d_block_out_ = nullptr;  // [2048]
    float* d_shexp_out_ = nullptr;  // [2048]
    float* d_qkvz_ = nullptr;       // [12288]
    float* d_h_gdn_ = nullptr;      // [8192]
    float* d_ba_ = nullptr;         // [64]
    float* d_o_gdn_ = nullptr;      // [4096]
    float* d_qg_ = nullptr;         // [8192]
    float* d_k_cur_ = nullptr;      // [512]
    float* d_v_cur_ = nullptr;      // [512]
    float* d_q_cur_ = nullptr;      // [4096]
    float* d_g_cur_ = nullptr;      // [4096]
    float* d_attn_out_ = nullptr;   // [4096]
    float* d_ff_g_ = nullptr;       // [512]
    float* d_ff_u_ = nullptr;       // [512]
    float* d_ff_h_ = nullptr;       // [512]
    float* d_exp_out_ = nullptr;    // [2048]
    float* d_router_logits_ = nullptr; // [256]
    float* d_logits_ = nullptr;     // [248320]
    uint32_t* d_argmax_ = nullptr;  // [1]

    // Mapped pinned host<->GPU handoff buffers (zero cudaMalloc in token loop!)
    float* h_mixed_pin_ = nullptr;
    float* h_router_pin_ = nullptr;
    float* h_cpu_moe_pin_ = nullptr;
    float* d_cpu_moe_pin_ = nullptr;
    uint32_t* h_argmax_pin_ = nullptr;
    float* h_verify_pin_ = nullptr;       // embeddings, PLE rows, PLE conv history + 4 snapshots for verify
    float* h_router_all_pin_ = nullptr;   // [N, 256] router logits for layer-by-layer prefill
    size_t router_all_cap_ = 0;
    float* h_chunk_pin_ = nullptr;        // staging for single-chunk prefill
    size_t chunk_pin_cap_ = 0;

    std::vector<float*> d_gdn_conv_;
    std::vector<float*> d_gdn_ssm_;
    std::vector<uint16_t*> d_qsa_k_;
    std::vector<uint16_t*> d_qsa_v_;
    std::vector<int> layer_to_gdn_;
    std::vector<int> layer_to_qsa_;

    // blk.40 Multi-Token Prediction (MTP) dense weights + QSA KV + in-VRAM GDN rollback snapshots
    bool has_mtp_ = false;
    DevLayer d_mtp_layer_{};
    DevTensor d_mtp_enorm_, d_mtp_hnorm_, d_mtp_eh_proj_;
    DevTensor d_mtp_hc_head_norm_, d_mtp_hc_head_down_, d_mtp_hc_head_up_;
    uint16_t* d_mtp_k_ = nullptr;
    uint16_t* d_mtp_v_ = nullptr;
    float* d_last_trunk_R_ = nullptr; // [8192] saved trunk hidden state after blk.39
    float* d_R_mtp_ = nullptr;        // [8192] saved MTP hidden state for chained drafts
    float* d_mtp_concat_ = nullptr;   // [4096] [enorm(e); hnorm(h[c])]
    std::vector<float*> d_gdn_conv_snap_[3]; // 3 in-VRAM snapshots for zero-replay rollback (T <= 4)
    std::vector<float*> d_gdn_ssm_snap_[3];

    // Host scratch for PLE + CPU cold MoE
    std::vector<float> ple_conv_hist_;
    std::vector<float> h_R_ple_;
    std::vector<std::string> vocab_;

    // Batched Tensor-Core prefill engine & scratch (allocated lazily on first prefill call)
    CudaBatchedGemm bgemm_;
    int pf_max_b_ = 0;
    float* d_pf_R_ = nullptr;         // [B, 8192]
    float* d_pf_xn_ = nullptr;        // [B, 8192]
    float* d_pf_di_ = nullptr;        // [B, 260]
    float* d_pf_lo_ = nullptr;        // [B, 256]
    float* d_pf_gate_hc_ = nullptr;   // [B, 8192]
    float* d_pf_mixed_ = nullptr;     // [B, 2048]
    float* d_pf_block_out_ = nullptr; // [B, 2048]
    float* d_pf_shexp_out_ = nullptr; // [B, 2048]
    float* d_pf_qkvz_ = nullptr;      // [B, 12288]
    float* d_pf_h_gdn_ = nullptr;     // [B, 8192]
    float* d_pf_o_gdn_ = nullptr;     // [B, 4096]
    float* d_pf_ba_ = nullptr;        // [B, 64]
    float* d_pf_qg_ = nullptr;        // [B, 8192]
    float* d_pf_k_ = nullptr;         // [B, 512]
    float* d_pf_v_ = nullptr;         // [B, 512]
    float* d_pf_attn_ = nullptr;      // [B, 4096]
    float* d_pf_ff_g_ = nullptr;      // [B, 512]
    float* d_pf_ff_u_ = nullptr;      // [B, 512]
    float* d_pf_router_ = nullptr;    // [B, 256]
    float* d_pf_exp_x_ = nullptr;     // [B, 2048]
    float* d_pf_exp_y_ = nullptr;     // [B, 2048]
    int*   d_pf_idx_ = nullptr;       // [B * 8]
    float* d_pf_wts_ = nullptr;       // [B * 8]
    void*    d_pf_cold_w_[4] = {};                 // 4-slot VRAM staging ring (8 MiB) for WDDM-safe async PCIe overlap
    void*    ev_pf_loaded_[4] = {};                // One-directional: recorded on copy_stream_, waited on stream_
    void*    ev_pf_free_[4] = {};                  // One-directional: recorded on stream_, waited on copy_stream_
    void*    ev_pin_done_[16] = {};                // Per-micro-batch pinned-host DMA completion events (zero cst sync!)
    uint8_t* h_pf_layer_pin_ = nullptr;            // up to 224-slot pinned host staging (448 MiB)
    size_t   pf_layer_pin_slots_ = 0;
    size_t   pf_cold_w_bytes_ = 0;
    float*   d_pf_gu_tmp_ = nullptr;               // [B, 1024] scratch for fused gate+up cuBLAS GEMM

    // Per-layer static CUDA Graphs for all 30 GDN layers (T=1 decode + T=3 verify dense+router+shared-expert)
    std::vector<void*> gdn_graph_t1_;              // [30] cudaGraphExec_t for forward_token
    std::vector<void*> gdn_graph_t3_;              // [30] verify T=3: GDN + FFN read + router + host copies
    std::vector<void*> shexp_graph_t3_;            // [40] verify T=3: shared expert
    void destroy_verify_graphs();
    bool ensure_prefill_buffers(int max_b);

    int pos_ = 0;
    int max_seq_len_ = 2048;
    uint32_t prev_tok1_ = 248044;
    uint32_t prev_tok2_ = 248044;
    HybridStats stats_{};

    static constexpr int kEmbd = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHcDim = 8192;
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
    static constexpr int kPleDil   = 3;   // the PLE convolution is dilated by the n-gram size: it reads t, t-3, t-6 and t-9
    static constexpr int kPleHist  = (kPleConvK - 1) * kPleDil;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 10000000.0f;
};

} // namespace fermi
