#pragma once

#include "fermi/cuda_prefill_ops.hpp"
#include "fermi/inkling2_engine.hpp"
#include "fermi/inkling2_kernels.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace fermi {

struct Inkling2Stats {
    double dense_mib = 0, state_mib = 0, experts_mib = 0;
    int expert_slots = 0;
    // Cumulative since init, for decode steps
    uint64_t steps = 0, step_tokens = 0;
    uint64_t expert_gpu = 0, expert_cpu = 0; // expert runs, one per token and expert
    uint64_t swaps = 0;
    double ms_wait = 0, ms_cold = 0, ms_step = 0;
};

// Inkling 2 Mini with the dense layers and the busiest experts on the GPU and the other experts on the CPU.
class Inkling2Engine {
public:
    static constexpr int kMaxStep = 4; // most tokens in one step()

    Inkling2Engine() = default;
    ~Inkling2Engine();
    Inkling2Engine(const Inkling2Engine&) = delete;
    Inkling2Engine& operator=(const Inkling2Engine&) = delete;

    // `vram_limit_mib` caps the graphics memory in use on the whole card, other programs included.
    bool init(const std::string& gguf_path, int max_ctx, int vram_limit_mib);

    void reset() { pos_ = 0; }
    int pos() const noexcept { return pos_; }
    int max_ctx() const noexcept { return max_ctx_; }
    int vocab() const noexcept { return cfg_.vocab; }

    // Reads a prompt of any length and returns the most likely next token.
    uint32_t prefill(const uint32_t* tokens, size_t n);

    // Feeds 1 to kMaxStep tokens and returns the most likely successor of each.
    std::vector<uint32_t> step(const std::vector<uint32_t>& tokens);

    // Forgets the newest `n` tokens, at most kMaxStep - 1 of those in the last step.
    void rollback(int n) { pos_ -= n; }

    // Logits after token `i` of the last step (or after the prompt, i = 0), before the soft cap.
    void copy_logits(int i, std::vector<float>& out) const;

    // Everything needed to continue from the current position.
    size_t state_bytes() const;
    void save_state(uint8_t* dst) const;
    void load_state(const uint8_t* src, int pos);

    const Inkling2Stats& stats() const noexcept { return stats_; }
    const Inkling2Config& config() const noexcept { return cfg_; }
    void save_profile() const;

private:
    struct Mat {
        const void* ptr = nullptr;
        GgmlType type = GgmlType::F32;
        int rows = 0, cols = 0;
        size_t bytes = 0;
    };
    enum { kCtrlSets = 4 }; // Q, K, V, FFN

    struct Layer {
        bool is_swa = false;
        Mat q, gate, rel, k, v, o, k_dyn, v_dyn, router;
        const uint16_t* sink = nullptr;          // bf16
        const float *q_clip = nullptr, *rel_clip = nullptr, *rel_bias = nullptr;
        const float *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr, *ffn_conv = nullptr;
        const float* norm = nullptr;             // [1 or 3][n_embd]
        const float *attn_query = nullptr, *ffn_query = nullptr, *ffn_norm = nullptr, *msg_query = nullptr;
        const uint16_t *ctrl_down = nullptr, *ctrl_gain = nullptr, *ctrl_forget = nullptr; // fp16, kCtrlSets matrices each
        // Host side of the experts
        const uint8_t *h_gate_up = nullptr, *h_down = nullptr;
        size_t gate_up_bytes = 0, down_bytes = 0;
        GgmlType t_gate_up = GgmlType::NVFP4, t_down = GgmlType::NVFP4;
        const float *gate_up_scale = nullptr, *down_scale = nullptr, *router_bias = nullptr;
        bool gpu_experts = false;                // small enough, and in the format of the GPU decode kernels
    };

    struct Slot { // one layer application
        uint16_t *k = nullptr, *v = nullptr;     // [ring or context][n_head_kv][head_dim] fp16
        float* raw = nullptr;                    // last kRaw inputs of the K, V, attention and FFN convolutions
    };

    // Residual streams of the tokens in flight, [T][n_embd] each
    struct Streams {
        float *cur = nullptr, *prelude = nullptr, *emb = nullptr, *pre = nullptr, *mid[2] = {}, *lout = nullptr, *bank = nullptr, *x = nullptr, *y = nullptr;
    };

    // Work space for up to `cap` tokens at a time
    struct Work {
        int cap = 0;
        float *mix = nullptr, *msgs = nullptr, *both = nullptr, *g = nullptr, *in = nullptr, *proj = nullptr, *sink = nullptr, *dyn = nullptr, *o = nullptr;
        float *part_o = nullptr, *part_m = nullptr, *part_l = nullptr;
        uint16_t *k_tmp = nullptr, *v_tmp = nullptr;
    };

    bool upload(uint64_t vram_limit);
    void run(const Streams& s, const Work& w, int T, bool prompt);
    void run_slot(int layer, int slot, int pass, const Streams& s, const Work& w, int T, bool prompt);
    void dense_half(int layer, int slot, int pass, const Streams& s, const Work& w, int off, int T);
    void matmul(const Mat& m, const float* x, float* y, int T, bool same_x);
    void inputs(const Layer& l, const Work& w, const float* msgs, int first_ctrl, int n, const float* norm, float* out, int T);
    void route(int layer, const float* probs, int T);
    void step_experts(int layer, const Streams& s, int T);
    void prompt_experts(int layer, const Streams& s, int T);
    void logits(const Streams& s, const Work& w, int last, int T);
    void wait_event(void* ev) const;
    void embed(const uint32_t* tokens, int T, float* d_dst);
    void seed_experts();
    void refill_slots(int first_slot);
    void poll_swaps(bool wait);
    void schedule_swaps(int max_swaps);
    void copy_expert(int layer, int e, uint8_t* dst) const;
    static size_t work_bytes(int cap, bool decode);
    static Work carve_work(uint8_t*& p, int cap, bool decode);

    GgufMappedFile gguf_;
    Inkling2Config cfg_;
    InkShape shape_;
    std::vector<Layer> layers_;
    std::vector<Slot> slots_;
    Mat h_embd_;
    const float* h_embd_norm_ = nullptr;
    Mat out_;
    const float *out_norm_ = nullptr, *out_query_ = nullptr;

    void *stream_ = nullptr, *copy_stream_ = nullptr;
    void *ev_flush_ = nullptr, *ev_route_ = nullptr, *ev_swap_ = nullptr;
    std::vector<void*> ev_pin_, ev_loaded_, ev_free_;
    std::vector<uint8_t> pin_used_, slot_used_;
    CudaBatchedGemm gemm_;

    uint8_t *d_dense_ = nullptr, *d_state_ = nullptr, *d_step_ = nullptr;
    size_t dense_bytes_ = 0, state_bytes_ = 0;
    Streams step_streams_;
    Work step_work_;
    void* d_moe_scratch_ = nullptr;
    float* d_logits_ = nullptr;
    uint32_t* d_argmax_ = nullptr;

    float *h_x_ = nullptr, *h_y_ = nullptr, *d_h_y_ = nullptr, *h_probs_ = nullptr, *h_emb_ = nullptr; // pinned
    size_t h_probs_cap_ = 0, h_emb_cap_ = 0;
    uint32_t* h_argmax_ = nullptr;
    uint8_t* h_pin_ = nullptr; // staging for expert uploads

    // Expert cache
    uint8_t* d_arena_ = nullptr;
    size_t expert_bytes_ = 0;
    int n_slots_ = 0;
    std::vector<int> slot_of_;    // [layer * n_expert + e] -> arena slot, or -1
    std::vector<int> owner_;      // arena slot -> layer * n_expert + e, or -1
    std::vector<float> heat_;     // expected uses per token
    struct Swap { int key, slot; };
    std::vector<Swap> pending_;

    // Routing of the tokens in flight
    std::vector<int> r_id_;       // [T][8]
    std::vector<float> r_w_;
    std::vector<float> prompt_heat_;
    size_t pin_cursor_ = 0, load_cursor_ = 0;
    int cur_slot_ = 0;

    // Prompt work space inside the arena
    struct PromptBufs {
        uint16_t *wg = nullptr, *wd = nullptr, *x = nullptr, *gu = nullptr, *h = nullptr, *y = nullptr;
        int* idx = nullptr; float* wts = nullptr;
        uint8_t* load = nullptr; // kLoadSlots experts
    } pb_;

    int max_ctx_ = 0, pos_ = 0;
    Inkling2Stats stats_;
};

} // namespace fermi
