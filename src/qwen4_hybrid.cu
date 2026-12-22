#include "fermi/qwen4_hybrid.hpp"
#include "fermi/cuda_quant.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>

namespace fermi {

namespace {

inline float sigmoid_h(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_h(float x) noexcept { return x / (1.0f + std::exp(-x)); }

inline float f16_h_to_f32(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { float v = std::ldexp(static_cast<float>(mant), -24); return sign ? -v : v; }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

constexpr uint64_t kPleMultH[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
constexpr uint64_t kPleOffH[16] = {
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
};
constexpr uint64_t kPleVocH[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
};

constexpr uint32_t kPleEos = 248044;

// The 16 PLE table rows of a token: 8 hashed from the last 2 tokens, 8 from the last 3. An end-of-text token hides what is before it.
template <typename Id>
void ple_row_ids(uint32_t tok, uint32_t prev1, uint32_t prev2, Id* rows) noexcept {
    if (prev1 == kPleEos) prev2 = kPleEos;
    const uint64_t h2 = (static_cast<uint64_t>(tok) * kPleMultH[0]) ^ (static_cast<uint64_t>(prev1) * kPleMultH[1]);
    const uint64_t h3 = h2 ^ (static_cast<uint64_t>(prev2) * kPleMultH[2]);
    for (int h = 0; h < 16; ++h) rows[h] = static_cast<Id>(kPleOffH[h] + (((h < 8) ? h2 : h3) % kPleVocH[h]));
}

template <typename T>
T* dev_alloc(size_t count, std::vector<void*>& tracker) {
    T* p = nullptr;
    if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) return nullptr;
    tracker.push_back(p);
    return p;
}

constexpr int   kSwapsPerStep    = 48;     // cap while the hot set warms up: ~80 MiB of PCIe, overlapped with the next step
constexpr float kDecodeHeatDecay = 0.98f;  // per step; half-life ~34 steps
constexpr float kSwapMinGain     = 0.4f;

// Up to this size, a prompt is read in one chunk and each cold expert runs on the CPU or is streamed to the GPU, whichever suits
// the number of tokens that use it. Longer prompts use nearly every expert, so all of them are streamed, one layer at a time.
constexpr int kLayerPrefillMinTokens = 1024;
constexpr const char* kExpertProfileFile = "fermi_expert_profile.bin";
constexpr uint32_t kExpertProfileMagic = 0x50584546u; // "FEXP"

bool load_expert_profile_file(const char* path, std::vector<std::array<uint32_t, 256>>& heat) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[4] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kExpertProfileMagic || hdr[1] != 1u ||
        hdr[2] != static_cast<uint32_t>(heat.size()) || hdr[3] != 256u) {
        return false;
    }
    for (auto& arr : heat) {
        f.read(reinterpret_cast<char*>(arr.data()), 256 * sizeof(uint32_t));
    }
    return static_cast<bool>(f);
}

void save_expert_profile_file(const char* path, const std::vector<std::array<uint32_t, 256>>& heat) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return;
    uint32_t hdr[4] = {kExpertProfileMagic, 1u, static_cast<uint32_t>(heat.size()), 256u};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (const auto& arr : heat) {
        f.write(reinterpret_cast<const char*>(arr.data()), 256 * sizeof(uint32_t));
    }
}

} // namespace

Qwen4HybridEngine::~Qwen4HybridEngine() {
    destroy();
}

void Qwen4HybridEngine::destroy() {
    bgemm_.destroy();
    pf_max_b_ = 0;
    for (void* p : all_dev_allocs_) cudaFree(p);
    all_dev_allocs_.clear();
    hot_experts_.clear();
    dlayers_.clear();
    d_gdn_conv_.clear();
    d_gdn_ssm_.clear();
    d_qsa_k_.clear();
    d_qsa_v_.clear();
    for (int s = 0; s < 3; ++s) {
        d_gdn_conv_snap_[s].clear();
        d_gdn_ssm_snap_[s].clear();
    }

    if (h_mixed_pin_) { cudaFreeHost(h_mixed_pin_); h_mixed_pin_ = nullptr; }
    if (h_router_pin_) { cudaFreeHost(h_router_pin_); h_router_pin_ = nullptr; }
    if (h_cpu_moe_pin_) { cudaFreeHost(h_cpu_moe_pin_); h_cpu_moe_pin_ = nullptr; d_cpu_moe_pin_ = nullptr; }
    if (h_argmax_pin_) { cudaFreeHost(h_argmax_pin_); h_argmax_pin_ = nullptr; }
    if (h_verify_pin_) { cudaFreeHost(h_verify_pin_); h_verify_pin_ = nullptr; }
    if (h_router_all_pin_) { cudaFreeHost(h_router_all_pin_); h_router_all_pin_ = nullptr; router_all_cap_ = 0; }
    if (h_chunk_pin_) { cudaFreeHost(h_chunk_pin_); h_chunk_pin_ = nullptr; chunk_pin_cap_ = 0; }
    pending_swaps_.clear();
    if (ev_swap_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_swap_)); ev_swap_ = nullptr; }
    if (h_pf_layer_pin_) { cudaFreeHost(h_pf_layer_pin_); h_pf_layer_pin_ = nullptr; pf_layer_pin_slots_ = 0; }
    for (int i = 0; i < 4; ++i) {
        if (ev_pf_loaded_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_pf_loaded_[i])); ev_pf_loaded_[i] = nullptr; }
        if (ev_pf_free_[i])   { cudaEventDestroy(static_cast<cudaEvent_t>(ev_pf_free_[i]));   ev_pf_free_[i]   = nullptr; }
    }
    for (int i = 0; i < 16; ++i) {
        if (ev_pin_done_[i])  { cudaEventDestroy(static_cast<cudaEvent_t>(ev_pin_done_[i]));  ev_pin_done_[i]  = nullptr; }
    }
    for (void* g : gdn_graph_t1_) if (g) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
    destroy_verify_graphs();
    gdn_graph_t1_.clear();
    if (ev_router_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_router_)); ev_router_ = nullptr; }
    if (ev_flush_)  { cudaEventDestroy(static_cast<cudaEvent_t>(ev_flush_));  ev_flush_  = nullptr; }
    if (copy_stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(copy_stream_)); copy_stream_ = nullptr; }
    if (stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(stream_)); stream_ = nullptr; }
    layer_vram_experts_.clear();
    expert_heat_.clear();
    decode_heat_.clear();
}

void Qwen4HybridEngine::destroy_verify_graphs() {
    for (auto* v : {&gdn_graph_t3_, &shexp_graph_t3_}) {
        for (void*& g : *v) {
            if (g) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
            g = nullptr;
        }
    }
}

Qwen4HybridEngine::DevTensor Qwen4HybridEngine::upload_tensor(const GgufTensorInfo* t) {
    DevTensor dt{};
    if (!t) return dt;
    const uint8_t* src = model_.shard1().tensor_data(*t);
    if (!src) return dt;
    void* dptr = nullptr;
    if (cudaMalloc(&dptr, static_cast<size_t>(t->n_bytes)) != cudaSuccess) return dt;
    cudaMemcpy(dptr, src, static_cast<size_t>(t->n_bytes), cudaMemcpyHostToDevice);
    Qwen4Model::release_pages(src, t->n_bytes); // ~2 GB of dense weights that would otherwise crowd out experts
    all_dev_allocs_.push_back(dptr);
    dt.ptr = dptr;
    dt.type = t->type;
    dt.n_bytes = t->n_bytes;
    return dt;
}

bool Qwen4HybridEngine::load_vocab(const std::string& shard1_path) {
    std::ifstream f(shard1_path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, ver = 0; uint64_t nt = 0, nkv = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&nt), 8);
    f.read(reinterpret_cast<char*>(&nkv), 8);
    auto rstr = [&]() -> std::string {
        uint64_t n = 0; f.read(reinterpret_cast<char*>(&n), 8);
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
        return s;
    };
    auto skip = [&](auto& self, uint32_t vt) -> void {
        if (vt <= 1 || vt == 7) f.seekg(1, std::ios::cur);
        else if (vt <= 3) f.seekg(2, std::ios::cur);
        else if (vt <= 6) f.seekg(4, std::ios::cur);
        else if (vt >= 10 && vt <= 12) f.seekg(8, std::ios::cur);
        else if (vt == 8) (void)rstr();
        else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            if (et == 8 || et == 9) { for (uint64_t i = 0; i < cnt; ++i) self(self, et); }
            else { size_t sz = (et <= 1 || et == 7) ? 1 : (et <= 3 ? 2 : (et <= 6 ? 4 : 8)); f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur); }
        }
    };
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = rstr(); uint32_t vt = 0; f.read(reinterpret_cast<char*>(&vt), 4);
        if (k == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            vocab_.resize(static_cast<size_t>(cnt));
            for (uint64_t t = 0; t < cnt; ++t) vocab_[static_cast<size_t>(t)] = rstr();
            return true;
        } else skip(skip, vt);
    }
    return false;
}

bool Qwen4HybridEngine::init(
    const std::string& shard1_path,
    const std::string& shard2_path,
    int max_seq_len,
    size_t vram_expert_mib)
{
    destroy();
    if (!model_.load(shard1_path, shard2_path)) return false;
    load_vocab(shard1_path);
    max_seq_len_ = max_seq_len;

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    stream_ = st;
    cudaStream_t cst = nullptr;
    cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking);
    copy_stream_ = cst;
    cudaEvent_t er = nullptr, ef = nullptr;
    cudaEventCreateWithFlags(&er, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ef, cudaEventDisableTiming);
    ev_router_ = er;
    ev_flush_ = ef;

    const auto& f = model_.shard1();
    tok_embd_ = f.find_tensor("token_embd.weight");
    d_out_hc_norm_ = upload_tensor(f.find_tensor("output_hc_norm.weight"));
    d_out_hc_down_ = upload_tensor(f.find_tensor("output_hc_down.weight"));
    d_out_hc_up_   = upload_tensor(f.find_tensor("output_hc_up.weight"));
    d_lm_head_     = upload_tensor(f.find_tensor("output.weight"));

    size_t dense_bytes = d_out_hc_norm_.n_bytes + d_out_hc_down_.n_bytes + d_out_hc_up_.n_bytes + d_lm_head_.n_bytes;

    const int n_layers = static_cast<int>(model_.layers().size());
    dlayers_.resize(static_cast<size_t>(n_layers));
    layer_to_gdn_.assign(static_cast<size_t>(n_layers), -1);
    layer_to_qsa_.assign(static_cast<size_t>(n_layers), -1);

    int gdn_cnt = 0, qsa_cnt = 0;
    for (int l = 0; l < n_layers; ++l) {
        auto& dl = dlayers_[static_cast<size_t>(l)];
        dl.is_full_attn = model_.layers()[static_cast<size_t>(l)].is_full_attn;
        const std::string p = "blk." + std::to_string(l) + ".";

        auto up = [&](const std::string& name) {
            DevTensor dt = upload_tensor(f.find_tensor(name));
            dense_bytes += dt.n_bytes;
            return dt;
        };

        dl.hc_attn_norm = up(p + "hc_attn_norm.weight");
        dl.hc_attn_di   = up(p + "hc_attn_down_inject.weight");
        dl.hc_attn_up   = up(p + "hc_attn_up.weight");
        dl.hc_ffn_norm  = up(p + "hc_ffn_norm.weight");
        dl.hc_ffn_di    = up(p + "hc_ffn_down_inject.weight");
        dl.hc_ffn_up    = up(p + "hc_ffn_up.weight");

        if (dl.is_full_attn) {
            layer_to_qsa_[static_cast<size_t>(l)] = qsa_cnt++;
            dl.attn_q      = up(p + "attn_q.weight");
            dl.attn_k      = up(p + "attn_k.weight");
            dl.attn_v      = up(p + "attn_v.weight");
            dl.attn_q_norm = up(p + "attn_q_norm.weight");
            dl.attn_k_norm = up(p + "attn_k_norm.weight");
            dl.attn_output = up(p + "attn_output.weight");
        } else {
            layer_to_gdn_[static_cast<size_t>(l)] = gdn_cnt++;
            dl.attn_qkv_gate  = up(p + "attn_qkv_gate.weight");
            dl.ssm_conv1d     = up(p + "ssm_conv1d.weight");
            dl.ssm_beta_alpha = up(p + "ssm_beta_alpha.weight");
            dl.ssm_a          = up(p + "ssm_a");
            dl.ssm_dt_bias    = up(p + "ssm_dt.bias");
            dl.ssm_norm       = up(p + "ssm_norm.weight");
            dl.ssm_out        = up(p + "ssm_out.weight");
        }

        dl.ffn_gate_inp       = up(p + "ffn_gate_inp.weight");
        dl.ffn_gate_inp_shexp = up(p + "ffn_gate_inp_shexp.weight");
        dl.ffn_gate_shexp     = up(p + "ffn_gate_shexp.weight");
        dl.ffn_up_shexp       = up(p + "ffn_up_shexp.weight");
        dl.ffn_down_shexp     = up(p + "ffn_down_shexp.weight");

        if (l == 1) {
            ple_key_  = f.find_tensor(p + "ple_key.weight");
            ple_val_  = f.find_tensor(p + "ple_value.weight");
            ple_nk_   = f.find_tensor(p + "ple_norm_key.weight");
            ple_nq_   = f.find_tensor(p + "ple_norm_query.weight");
            ple_nc_   = f.find_tensor(p + "ple_norm_conv.weight");
            ple_conv_ = f.find_tensor(p + "ple_conv1d.weight");
            d_ple_key_  = up(p + "ple_key.weight");
            d_ple_val_  = up(p + "ple_value.weight");
            d_ple_nk_   = up(p + "ple_norm_key.weight");
            d_ple_nq_   = up(p + "ple_norm_query.weight");
            d_ple_nc_   = up(p + "ple_norm_conv.weight");
            d_ple_conv_ = up(p + "ple_conv1d.weight");
        }
    }
    // Load blk.40 MTP (Multi-Token Prediction) dense weights into VRAM (~45 MiB)
    if (f.find_tensor("blk.40.nextn.eh_proj.weight") && model_.mtp_layer().ffn_gate_exps) {
        auto up_m = [&](const std::string& name) {
            DevTensor dt = upload_tensor(f.find_tensor(name));
            dense_bytes += dt.n_bytes;
            return dt;
        };
        const std::string pm = "blk.40.";
        d_mtp_enorm_        = up_m(pm + "nextn.enorm.weight");
        d_mtp_hnorm_        = up_m(pm + "nextn.hnorm.weight");
        d_mtp_eh_proj_      = up_m(pm + "nextn.eh_proj.weight");
        d_mtp_hc_head_norm_ = up_m(pm + "nextn.hc_head_norm.weight");
        d_mtp_hc_head_down_ = up_m(pm + "nextn.hc_head_down.weight");
        d_mtp_hc_head_up_   = up_m(pm + "nextn.hc_head_up.weight");

        d_mtp_layer_.is_full_attn       = true;
        d_mtp_layer_.hc_attn_norm       = up_m(pm + "hc_attn_norm.weight");
        d_mtp_layer_.hc_attn_di         = up_m(pm + "hc_attn_down_inject.weight");
        d_mtp_layer_.hc_attn_up         = up_m(pm + "hc_attn_up.weight");
        d_mtp_layer_.attn_q             = up_m(pm + "attn_q.weight");
        d_mtp_layer_.attn_k             = up_m(pm + "attn_k.weight");
        d_mtp_layer_.attn_v             = up_m(pm + "attn_v.weight");
        d_mtp_layer_.attn_q_norm        = up_m(pm + "attn_q_norm.weight");
        d_mtp_layer_.attn_k_norm        = up_m(pm + "attn_k_norm.weight");
        d_mtp_layer_.attn_output        = up_m(pm + "attn_output.weight");
        d_mtp_layer_.hc_ffn_norm        = up_m(pm + "hc_ffn_norm.weight");
        d_mtp_layer_.hc_ffn_di          = up_m(pm + "hc_ffn_down_inject.weight");
        d_mtp_layer_.hc_ffn_up          = up_m(pm + "hc_ffn_up.weight");
        d_mtp_layer_.ffn_gate_inp       = up_m(pm + "ffn_gate_inp.weight");
        d_mtp_layer_.ffn_gate_inp_shexp = up_m(pm + "ffn_gate_inp_shexp.weight");
        d_mtp_layer_.ffn_gate_shexp     = up_m(pm + "ffn_gate_shexp.weight");
        d_mtp_layer_.ffn_up_shexp       = up_m(pm + "ffn_up_shexp.weight");
        d_mtp_layer_.ffn_down_shexp     = up_m(pm + "ffn_down_shexp.weight");
        has_mtp_ = (d_mtp_eh_proj_.ptr != nullptr && d_mtp_hc_head_up_.ptr != nullptr);
    }
    stats_.vram_dense_mib = static_cast<double>(dense_bytes) / (1024.0 * 1024.0);

    // Allocate GPU states (30 GDN + 10 QSA fp16 KV) + scratch
    size_t state_bytes = 0;
    d_R_             = dev_alloc<float>(kHcDim, all_dev_allocs_);
    d_xn_            = dev_alloc<float>(kHcDim, all_dev_allocs_);
    d_di_            = dev_alloc<float>(kHcLr + kHc, all_dev_allocs_);
    d_gate_hc_       = dev_alloc<float>(kHcDim, all_dev_allocs_);
    d_mixed_         = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_block_out_     = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_shexp_out_     = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_qkvz_          = dev_alloc<float>(12288, all_dev_allocs_);
    d_h_gdn_         = dev_alloc<float>(kSsmConvC, all_dev_allocs_);
    d_ba_            = dev_alloc<float>(64, all_dev_allocs_);
    d_o_gdn_         = dev_alloc<float>(kSsmHv * kSsmState, all_dev_allocs_);
    d_qg_            = dev_alloc<float>(kHeadQ * kHeadDim * 2, all_dev_allocs_);
    d_k_cur_         = dev_alloc<float>(kHeadKv * kHeadDim, all_dev_allocs_);
    d_v_cur_         = dev_alloc<float>(kHeadKv * kHeadDim, all_dev_allocs_);
    d_q_cur_         = dev_alloc<float>(kHeadQ * kHeadDim, all_dev_allocs_);
    d_g_cur_         = dev_alloc<float>(kHeadQ * kHeadDim, all_dev_allocs_);
    d_attn_out_      = dev_alloc<float>(kHeadQ * kHeadDim, all_dev_allocs_);
    d_ff_g_          = dev_alloc<float>(512, all_dev_allocs_);
    d_ff_u_          = dev_alloc<float>(512, all_dev_allocs_);
    d_ff_h_          = dev_alloc<float>(512, all_dev_allocs_);
    d_exp_out_       = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_router_logits_ = dev_alloc<float>(256, all_dev_allocs_);
    d_logits_        = dev_alloc<float>(4ULL * 248320ULL, all_dev_allocs_); // holds up to T=4 fused LM-Head logits (3.8 MiB)
    d_argmax_        = dev_alloc<uint32_t>(4, all_dev_allocs_);
    d_ple_emb_       = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_ple_key_out_   = dev_alloc<float>(kHcDim, all_dev_allocs_);
    d_ple_val_out_   = dev_alloc<float>(kEmbd, all_dev_allocs_);
    d_ple_hist_      = dev_alloc<float>(kPleHist * kHcDim, all_dev_allocs_);

    d_gdn_conv_.resize(static_cast<size_t>(gdn_cnt));
    d_gdn_ssm_.resize(static_cast<size_t>(gdn_cnt));
    gdn_graph_t1_.assign(static_cast<size_t>(gdn_cnt), nullptr);
    gdn_graph_t3_.assign(static_cast<size_t>(gdn_cnt), nullptr);
    shexp_graph_t3_.assign(static_cast<size_t>(n_layers), nullptr);
    for (int i = 0; i < gdn_cnt; ++i) {
        d_gdn_conv_[static_cast<size_t>(i)] = dev_alloc<float>((kSsmConvK - 1) * kSsmConvC, all_dev_allocs_);
        d_gdn_ssm_[static_cast<size_t>(i)]  = dev_alloc<float>(kSsmHv * kSsmState * kSsmState, all_dev_allocs_);
        state_bytes += ((kSsmConvK - 1) * kSsmConvC + kSsmHv * kSsmState * kSsmState) * sizeof(float);
    }
    d_qsa_k_.resize(static_cast<size_t>(qsa_cnt));
    d_qsa_v_.resize(static_cast<size_t>(qsa_cnt));
    for (int i = 0; i < qsa_cnt; ++i) {
        size_t kv_elems = static_cast<size_t>(max_seq_len_) * kHeadKv * kHeadDim;
        d_qsa_k_[static_cast<size_t>(i)] = dev_alloc<uint16_t>(kv_elems, all_dev_allocs_);
        d_qsa_v_[static_cast<size_t>(i)] = dev_alloc<uint16_t>(kv_elems, all_dev_allocs_);
        state_bytes += 2 * kv_elems * sizeof(uint16_t);
    }
    if (has_mtp_) {
        size_t kv_elems = static_cast<size_t>(max_seq_len_) * kHeadKv * kHeadDim;
        d_mtp_k_        = dev_alloc<uint16_t>(kv_elems, all_dev_allocs_);
        d_mtp_v_        = dev_alloc<uint16_t>(kv_elems, all_dev_allocs_);
        d_last_trunk_R_ = dev_alloc<float>(kHcDim, all_dev_allocs_);
        d_R_mtp_        = dev_alloc<float>(kHcDim, all_dev_allocs_);
        d_mtp_concat_   = dev_alloc<float>(2 * kEmbd, all_dev_allocs_);
        state_bytes += 2 * kv_elems * sizeof(uint16_t);
        for (int s = 0; s < 3; ++s) {
            d_gdn_conv_snap_[s].resize(static_cast<size_t>(gdn_cnt));
            d_gdn_ssm_snap_[s].resize(static_cast<size_t>(gdn_cnt));
            for (int i = 0; i < gdn_cnt; ++i) {
                d_gdn_conv_snap_[s][static_cast<size_t>(i)] = dev_alloc<float>((kSsmConvK - 1) * kSsmConvC, all_dev_allocs_);
                d_gdn_ssm_snap_[s][static_cast<size_t>(i)]  = dev_alloc<float>(kSsmHv * kSsmState * kSsmState, all_dev_allocs_);
                state_bytes += ((kSsmConvK - 1) * kSsmConvC + kSsmHv * kSsmState * kSsmState) * sizeof(float);
            }
        }
    }
    stats_.vram_state_mib = static_cast<double>(state_bytes) / (1024.0 * 1024.0);

    // Pinned host-mapped handoff buffers (sized for T <= 4 so MTP verify uses 100% pinned/zero-copy!)
    cudaHostAlloc(&h_mixed_pin_,   4 * kEmbd * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&h_router_pin_,  4 * 256   * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&h_cpu_moe_pin_, 4 * kEmbd * sizeof(float), cudaHostAllocMapped);
    cudaHostGetDevicePointer(&d_cpu_moe_pin_, h_cpu_moe_pin_, 0);
    cudaHostAlloc(&h_argmax_pin_,  4 * sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&h_verify_pin_, (4 * kHcDim + 4 * kEmbd + 5 * kPleHist * kHcDim) * sizeof(float), cudaHostAllocDefault);
    { cudaEvent_t ev = nullptr; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); ev_swap_ = ev; }

    // Pre-populate hot experts in remaining VRAM. The headroom covers the desktop and prefill scratch, which grows by ~33 KB per
    // prompt token: 900 MiB is enough for 10K tokens, and longer contexts need more to keep the same peak.
    constexpr size_t kPrefillBytesPerToken = kHcDim * 2 + 2 * kEmbd * 4 + (kHcLr + kHc) * 4 + 8 * 8;
    const size_t headroom = 900ULL * 1024ULL * 1024ULL + static_cast<size_t>(std::max(0, max_seq_len_ - 10240)) * kPrefillBytesPerToken;
    size_t free_v = 0, tot_v = 0;
    cudaMemGetInfo(&free_v, &tot_v);
    size_t max_budget = (free_v > headroom) ? (free_v - headroom) : 0;
    size_t target_exp_bytes = std::min(vram_expert_mib * 1024ULL * 1024ULL, max_budget);
    size_t loaded_exp_bytes = 0;

    // Seed hot experts across all 40 layers:
    // If fermi_expert_profile.bin exists, use global-optimal non-uniform allocation by normalized routing frequency!
    const size_t exp_bytes_each = (model_.layers()[0].ffn_gate_exps->n_bytes +
                                   model_.layers()[0].ffn_up_exps->n_bytes +
                                   model_.layers()[0].ffn_down_exps->n_bytes) / 256ULL;
    const size_t total_slabs = (exp_bytes_each > 0) ? (target_exp_bytes / exp_bytes_each) : 0;
    const size_t cap_per_layer = std::min<size_t>(total_slabs / static_cast<size_t>(std::max(1, n_layers)), 256ULL);

    layer_vram_experts_.assign(static_cast<size_t>(n_layers), {});
    expert_heat_.assign(static_cast<size_t>(n_layers), {});
    decode_heat_.assign(static_cast<size_t>(n_layers), {});

    std::vector<std::vector<int>> layer_picks(static_cast<size_t>(n_layers));
    std::vector<std::array<uint32_t, 256>> prof_heat(static_cast<size_t>(n_layers));
    const bool has_profile = (total_slabs >= static_cast<size_t>(n_layers) * 8ULL) &&
                             load_expert_profile_file(kExpertProfileFile, prof_heat);

    if (has_profile) {
        constexpr size_t kMinPerLayer = 8;
        std::vector<std::array<bool, 256>> picked(static_cast<size_t>(n_layers));
        for (auto& a : picked) a.fill(false);

        struct Cand { double prob; int l; int e; };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(n_layers) * 256ULL);

        for (int l = 0; l < n_layers; ++l) {
            double sum_l = 0.0;
            for (int e = 0; e < 256; ++e) {
                sum_l += static_cast<double>(prof_heat[static_cast<size_t>(l)][static_cast<size_t>(e)]);
                // Soft prior (0..4) so boot starts with profiled experts but online LRU adapts within a few tokens
                uint32_t c = prof_heat[static_cast<size_t>(l)][static_cast<size_t>(e)];
                expert_heat_[static_cast<size_t>(l)][static_cast<size_t>(e)] = (c > 0) ? std::min<uint32_t>(4u, 1u + (c / 256u)) : 0u;
            }
            if (sum_l <= 0.0) sum_l = 1.0;

            std::vector<std::pair<uint32_t, int>> lsort;
            lsort.reserve(256);
            for (int e = 0; e < 256; ++e) lsort.push_back({prof_heat[static_cast<size_t>(l)][static_cast<size_t>(e)], e});
            std::sort(lsort.begin(), lsort.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

            for (size_t k = 0; k < kMinPerLayer; ++k) {
                int eid = lsort[k].second;
                layer_picks[static_cast<size_t>(l)].push_back(eid);
                picked[static_cast<size_t>(l)][static_cast<size_t>(eid)] = true;
            }
            for (size_t k = kMinPerLayer; k < 256; ++k) {
                int eid = lsort[k].second;
                double p = static_cast<double>(lsort[k].first) / sum_l;
                cands.push_back(Cand{p, l, eid});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.prob > b.prob; });
        size_t rem_slabs = (total_slabs > static_cast<size_t>(n_layers) * kMinPerLayer)
            ? (total_slabs - static_cast<size_t>(n_layers) * kMinPerLayer) : 0;
        size_t take = std::min(rem_slabs, cands.size());
        for (size_t i = 0; i < take; ++i) {
            layer_picks[static_cast<size_t>(cands[i].l)].push_back(cands[i].e);
        }
        size_t min_p = 256, max_p = 0;
        for (int l = 0; l < n_layers; ++l) {
            min_p = std::min(min_p, layer_picks[static_cast<size_t>(l)].size());
            max_p = std::max(max_p, layer_picks[static_cast<size_t>(l)].size());
        }
        std::printf("[init] Profiled global-optimal VRAM seeding (%s): %zu..%zu experts/layer (%zu total)\n",
                    kExpertProfileFile, min_p, max_p, static_cast<size_t>(n_layers) * kMinPerLayer + take);
    } else {
        for (int l = 0; l < n_layers; ++l) {
            layer_picks[static_cast<size_t>(l)].reserve(cap_per_layer);
            for (size_t e = 0; e < cap_per_layer; ++e) {
                layer_picks[static_cast<size_t>(l)].push_back(static_cast<int>(e));
            }
        }
    }

    for (int l = 0; l < n_layers; ++l) {
        const auto& picks = layer_picks[static_cast<size_t>(l)];
        if (picks.empty()) continue;
        const auto& lt = model_.layers()[static_cast<size_t>(l)];
        const size_t g_sz = static_cast<size_t>(lt.ffn_gate_exps->n_bytes / 256ULL);
        const size_t u_sz = static_cast<size_t>(lt.ffn_up_exps->n_bytes   / 256ULL);
        const size_t d_sz = static_cast<size_t>(lt.ffn_down_exps->n_bytes / 256ULL);
        uint8_t* slab = nullptr;
        if (cudaMalloc(&slab, picks.size() * (g_sz + u_sz + d_sz)) != cudaSuccess) break;
        all_dev_allocs_.push_back(slab);
        for (size_t idx = 0; idx < picks.size(); ++idx) {
            const int e = picks[idx];
            uint8_t* base = slab + idx * (g_sz + u_sz + d_sz);
            HotExpertDev he{};
            he.d_gate = base;
            he.d_up   = base + g_sz;
            he.d_down = base + g_sz + u_sz;
            he.t_gate = lt.ffn_gate_exps->type;
            he.t_up   = lt.ffn_up_exps->type;
            he.t_down = lt.ffn_down_exps->type;
            he.expert_id = e;
            cudaMemcpy(he.d_gate, model_.expert_slice(lt.ffn_gate_exps, e), g_sz, cudaMemcpyHostToDevice);
            cudaMemcpy(he.d_up,   model_.expert_slice(lt.ffn_up_exps,   e), u_sz, cudaMemcpyHostToDevice);
            cudaMemcpy(he.d_down, model_.expert_slice(lt.ffn_down_exps, e), d_sz, cudaMemcpyHostToDevice);
            hot_experts_[(static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e)] = he;
            layer_vram_experts_[static_cast<size_t>(l)].push_back(static_cast<uint32_t>(e));
            loaded_exp_bytes += (g_sz + u_sz + d_sz);
        }
    }
    stats_.vram_experts_mib = static_cast<double>(loaded_exp_bytes) / (1024.0 * 1024.0);
    stats_.hot_experts_resident = hot_experts_.size();

    {
        auto tl0 = std::chrono::steady_clock::now();
        const uint64_t got = model_.preload_experts(/*keep_free_bytes=*/5ULL << 29, [&](int l, int e) {
            return hot_experts_.count((static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e)) != 0;
        });
        std::printf("[init] Experts in RAM: %.1f GiB in %.1f s\n", static_cast<double>(got) / (1024.0 * 1024.0 * 1024.0),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count());
    }

    ple_conv_hist_.resize(kPleHist * kHcDim, 0.0f);
    h_R_ple_.resize(kHcDim, 0.0f);
    reset_state();
    return true;
}

void Qwen4HybridEngine::reset_state() {
    pos_ = 0;
    prev_tok1_ = 248044;
    prev_tok2_ = 248044;
    std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
    if (d_last_trunk_R_) cudaMemset(d_last_trunk_R_, 0, kHcDim * sizeof(float));
    for (float* p : d_gdn_conv_) cudaMemset(p, 0, (kSsmConvK - 1) * kSsmConvC * sizeof(float));
    for (float* p : d_gdn_ssm_)  cudaMemset(p, 0, kSsmHv * kSsmState * kSsmState * sizeof(float));
    stats_.expert_gpu_hits = 0;
    stats_.expert_cpu_misses = 0;
    stats_.ms_dense_sync = 0.0;
    stats_.ms_cpu_moe = 0.0;
    stats_.ms_lm_head = 0.0;
    stats_.ms_ple = 0.0;
    stats_.tokens_timed = 0;
    stats_.mtp_drafted = 0;
    stats_.mtp_accepted = 0;
    stats_.mtp_verify_steps = 0;
    stats_.ms_draft = stats_.ms_verify = stats_.ms_verify_wait = stats_.ms_verify_cold = stats_.ms_swap = 0.0;
    stats_.expert_swaps = 0;
}

void Qwen4HybridEngine::gpu_gr_read(const DevTensor& wn, const DevTensor& wdi, const DevTensor& wup, bool has_inject) {
    cuda_rms_norm_batched(d_R_, static_cast<const float*>(wn.ptr), d_xn_, kHc, kEmbd, kRmsEps, stream_);
    const int n_di = has_inject ? (kHcLr + kHc) : kHcLr;
    cuda_gemv_any(wdi.type, wdi.ptr, 0, n_di, kHcDim, d_xn_, d_di_, stream_);
    cuda_silu_scale(d_di_, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
    cuda_gemv_any(wup.type, wup.ptr, 0, kHcDim, kHcLr, d_di_, d_gate_hc_, stream_);
    cuda_hc_gate_mean(d_xn_, d_gate_hc_, d_mixed_, kHc, kEmbd, stream_);
}

void Qwen4HybridEngine::run_ple_layer1_host(uint32_t token_id, int /*cpu_threads*/) {
    if (!d_ple_key_.ptr || !d_ple_val_.ptr || !model_.ple().ple_tensor()) return;
    auto st = static_cast<cudaStream_t>(stream_);

    // 1. Direct-IO + 96 MiB LRU lookup of 16 IQ4_NL rows (0.03 us/row when hot!)
    alignas(64) float emb[kEmbd];
    std::memset(emb, 0, sizeof(emb));
    std::vector<uint8_t> raw_row;
    uint32_t rows[16];
    ple_row_ids(token_id, prev_tok1_, prev_tok2_, rows);
    for (int h = 0; h < 16; ++h) {
        if (model_.ple().read_token_row(rows[h], raw_row)) {
            dequantize_row(GgmlType::IQ4_NL, raw_row.data(), 0, 128, emb + h * 128);
        }
    }

    // 2. Run BF16 ple_key & ple_value on RTX 4060 VRAM (40 MB -> ~0.2 ms instead of 3.2 ms on CPU!)
    cudaMemcpyAsync(d_ple_emb_, emb, kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
    cuda_gemv_any(d_ple_key_.type, d_ple_key_.ptr, 0, kHcDim, kEmbd, d_ple_emb_, d_ple_key_out_, stream_);
    cuda_gemv_any(d_ple_val_.type, d_ple_val_.ptr, 0, kEmbd,  kEmbd, d_ple_emb_, d_ple_val_out_, stream_);

    alignas(64) float key[kHcDim], value[kEmbd], query[kHcDim], gated[kHcDim], normed[kHcDim], conv_out[kHcDim];
    cudaMemcpyAsync(h_R_ple_.data(), d_R_,           kHcDim * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(key,             d_ple_key_out_, kHcDim * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(value,           d_ple_val_out_, kEmbd  * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    const auto& s1 = model_.shard1();
    const float* nk = reinterpret_cast<const float*>(s1.tensor_data(*ple_nk_));
    const float* nq = reinterpret_cast<const float*>(s1.tensor_data(*ple_nq_));
    const float* nc = reinterpret_cast<const float*>(s1.tensor_data(*ple_nc_));
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kEmbd));
    for (int c = 0; c < kHc; ++c) {
        rms_norm_f32(key + c * kEmbd, nk + c * kEmbd, key + c * kEmbd, kEmbd, kRmsEps);
        rms_norm_f32(h_R_ple_.data() + c * kEmbd, nq + c * kEmbd, query + c * kEmbd, kEmbd, kRmsEps);
        float s = 0.0f;
        for (int d = 0; d < kEmbd; ++d) s += key[c * kEmbd + d] * query[c * kEmbd + d];
        s *= inv_sqrt_d;
        float g = sigmoid_h((s >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::fabs(s), 1e-6f)));
        for (int d = 0; d < kEmbd; ++d) gated[c * kEmbd + d] = value[d] * g;
        rms_norm_f32(gated + c * kEmbd, nc + c * kEmbd, normed + c * kEmbd, kEmbd, kRmsEps);
    }

    const uint16_t* kw = reinterpret_cast<const uint16_t*>(s1.tensor_data(*ple_conv_));
    for (int i = 0; i < kHcDim; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < kPleConvK - 1; ++k) acc += f16_h_to_f32(kw[i * kPleConvK + k]) * ple_conv_hist_[static_cast<size_t>(k * kPleDil * kHcDim + i)];
        acc += f16_h_to_f32(kw[i * kPleConvK + (kPleConvK - 1)]) * normed[i];
        conv_out[i] = acc;
    }
    std::memmove(ple_conv_hist_.data(), ple_conv_hist_.data() + kHcDim, static_cast<size_t>((kPleHist - 1) * kHcDim) * sizeof(float));
    std::memcpy(ple_conv_hist_.data() + (kPleHist - 1) * kHcDim, normed, kHcDim * sizeof(float));

    for (int i = 0; i < kHcDim; ++i) h_R_ple_[static_cast<size_t>(i)] += gated[i] + silu_h(conv_out[i]);
    cudaMemcpyAsync(d_R_, h_R_ple_.data(), kHcDim * sizeof(float), cudaMemcpyHostToDevice, st);
}

uint32_t Qwen4HybridEngine::forward_token(uint32_t token_id, bool compute_logits, int cpu_threads) {
    auto st = static_cast<cudaStream_t>(stream_);

    // 1. Token embedding gather -> broadcast across 4 streams in VRAM
    std::vector<float> emb(kEmbd);
    dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), token_id, kEmbd, emb.data());
    for (int c = 0; c < kHc; ++c) {
        cudaMemcpyAsync(d_R_ + c * kEmbd, emb.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    const int n_layers = static_cast<int>(dlayers_.size());
    std::vector<RoutedExpert> cold_list;
    cold_list.reserve(8);

    for (int l = 0; l < n_layers; ++l) {
        if (l == 1) {
            auto tp0 = std::chrono::steady_clock::now();
            run_ple_layer1_host(token_id, cpu_threads);
            stats_.ms_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }

        const auto& dl = dlayers_[static_cast<size_t>(l)];
        auto td0 = std::chrono::steady_clock::now();

        // --- Attention / GDN half + FFN Read + Router (CUDA Graph captured for all 30 GDN layers!) ---
        auto ev_r = static_cast<cudaEvent_t>(ev_router_);
        auto ev_f = static_cast<cudaEvent_t>(ev_flush_);

        if (dl.is_full_attn) {
            gpu_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up, true);
            const int qi = layer_to_qsa_[static_cast<size_t>(l)];
            cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
            cuda_gemv_any(dl.attn_q.type, dl.attn_q.ptr, 0, kHeadQ * kHeadDim * 2, kEmbd, d_mixed_, d_qg_, stream_, true);
            cuda_gemv_any(dl.attn_k.type, dl.attn_k.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_mixed_, d_k_cur_, stream_, true);
            cuda_gemv_any(dl.attn_v.type, dl.attn_v.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_mixed_, d_v_cur_, stream_, true);
            cuda_qsa_prep_qkv(
                d_qg_, d_k_cur_, d_v_cur_,
                static_cast<const float*>(dl.attn_q_norm.ptr),
                static_cast<const float*>(dl.attn_k_norm.ptr),
                d_q_cur_, d_g_cur_, d_qsa_k_[static_cast<size_t>(qi)], d_qsa_v_[static_cast<size_t>(qi)],
                pos_, kHeadQ, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_);
            cuda_qsa_gqa_attend_gate(
                d_q_cur_, d_g_cur_, d_qsa_k_[static_cast<size_t>(qi)], d_qsa_v_[static_cast<size_t>(qi)],
                d_attn_out_, pos_ + 1, kHeadQ, kHeadKv, kHeadDim, stream_);
            cuda_gemv_any(dl.attn_output.type, dl.attn_output.ptr, 0, kEmbd, kHeadQ * kHeadDim, d_attn_out_, d_block_out_, stream_);
            cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);

            gpu_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up, true);
            cuda_gemv_any(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_mixed_, d_router_logits_, stream_);
            cudaMemcpyAsync(h_mixed_pin_,  d_mixed_,         kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_router_pin_, d_router_logits_, 256   * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaEventRecord(ev_r, st);
        } else {
            const int gi = layer_to_gdn_[static_cast<size_t>(l)];
            if (!gdn_graph_t1_[static_cast<size_t>(gi)]) {
                // Ensure static Q8_1 scratch is initialized before graph capture
                cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
                cudaStreamSynchronize(st);
                cudaGraph_t gr = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    gpu_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up, true);
                    cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
                    cuda_gemv_any(dl.attn_qkv_gate.type, dl.attn_qkv_gate.ptr, 0, 12288, kEmbd, d_mixed_, d_qkvz_, stream_, true);
                    cuda_gdn_conv_silu(d_gdn_conv_[static_cast<size_t>(gi)], d_qkvz_, static_cast<const float*>(dl.ssm_conv1d.ptr), d_h_gdn_, kSsmConvC, kSsmConvK, stream_);
                    cuda_gdn_l2_norm_qk(d_h_gdn_, kSsmHk, kSsmState, kRmsEps, stream_);
                    cuda_gemv_any(dl.ssm_beta_alpha.type, dl.ssm_beta_alpha.ptr, 0, 64, kEmbd, d_mixed_, d_ba_, stream_, true);
                    cuda_gdn_step_and_norm(
                        d_gdn_ssm_[static_cast<size_t>(gi)], d_h_gdn_, d_qkvz_ + kSsmConvC, d_ba_,
                        static_cast<const float*>(dl.ssm_a.ptr), static_cast<const float*>(dl.ssm_dt_bias.ptr),
                        static_cast<const float*>(dl.ssm_norm.ptr), d_o_gdn_, kSsmHk, kSsmHv, kSsmState, kRmsEps, stream_);
                    cuda_gemv_any(dl.ssm_out.type, dl.ssm_out.ptr, 0, kEmbd, kSsmHv * kSsmState, d_o_gdn_, d_block_out_, stream_);
                    cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);

                    gpu_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up, true);
                    cuda_gemv_any(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_mixed_, d_router_logits_, stream_);
                    cudaMemcpyAsync(h_mixed_pin_,  d_mixed_,         kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
                    cudaMemcpyAsync(h_router_pin_, d_router_logits_, 256   * sizeof(float), cudaMemcpyDeviceToHost, st);

                    if (cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr) {
                        cudaGraphExec_t exec = nullptr;
                        if (cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) == cudaSuccess) {
                            gdn_graph_t1_[static_cast<size_t>(gi)] = exec;
                        }
                        cudaGraphDestroy(gr);
                    }
                }
            }
            if (gdn_graph_t1_[static_cast<size_t>(gi)]) {
                cudaGraphLaunch(static_cast<cudaGraphExec_t>(gdn_graph_t1_[static_cast<size_t>(gi)]), st);
                cudaEventRecord(ev_r, st);
                cudaStreamQuery(st);
            } else {
                gpu_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up, true);
                cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
                cuda_gemv_any(dl.attn_qkv_gate.type, dl.attn_qkv_gate.ptr, 0, 12288, kEmbd, d_mixed_, d_qkvz_, stream_, true);
                cuda_gdn_conv_silu(d_gdn_conv_[static_cast<size_t>(gi)], d_qkvz_, static_cast<const float*>(dl.ssm_conv1d.ptr), d_h_gdn_, kSsmConvC, kSsmConvK, stream_);
                cuda_gdn_l2_norm_qk(d_h_gdn_, kSsmHk, kSsmState, kRmsEps, stream_);
                cuda_gemv_any(dl.ssm_beta_alpha.type, dl.ssm_beta_alpha.ptr, 0, 64, kEmbd, d_mixed_, d_ba_, stream_, true);
                cuda_gdn_step_and_norm(
                    d_gdn_ssm_[static_cast<size_t>(gi)], d_h_gdn_, d_qkvz_ + kSsmConvC, d_ba_,
                    static_cast<const float*>(dl.ssm_a.ptr), static_cast<const float*>(dl.ssm_dt_bias.ptr),
                    static_cast<const float*>(dl.ssm_norm.ptr), d_o_gdn_, kSsmHk, kSsmHv, kSsmState, kRmsEps, stream_);
                cuda_gemv_any(dl.ssm_out.type, dl.ssm_out.ptr, 0, kEmbd, kSsmHv * kSsmState, d_o_gdn_, d_block_out_, stream_);
                cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);
                gpu_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up, true);
                cuda_gemv_any(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_mixed_, d_router_logits_, stream_);
                cudaMemcpyAsync(h_mixed_pin_,  d_mixed_,         kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_router_pin_, d_router_logits_, 256   * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaEventRecord(ev_r, st);
            }
        }

        // Immediately queue Shared Expert on GPU (executes IN PARALLEL while host routes & runs cold VNNI!)
        cudaMemsetAsync(d_block_out_, 0, kEmbd * sizeof(float), st);
        cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
        cuda_gemv_any(dl.ffn_gate_shexp.type, dl.ffn_gate_shexp.ptr, 0, 512, kEmbd, d_mixed_, d_ff_g_, stream_, true);
        cuda_gemv_any(dl.ffn_up_shexp.type,   dl.ffn_up_shexp.ptr,   0, 512, kEmbd, d_mixed_, d_ff_u_, stream_, true);
        cuda_silu_mul(d_ff_g_, d_ff_u_, d_ff_h_, 512, stream_);
        cuda_gemv_any(dl.ffn_down_shexp.type, dl.ffn_down_shexp.ptr, 0, kEmbd, 512, d_ff_h_, d_shexp_out_, stream_);
        cuda_vec_add_sigmoid_dot(d_block_out_, d_shexp_out_, d_mixed_, static_cast<const float*>(dl.ffn_gate_inp_shexp.ptr), kEmbd, stream_);

        // WDDM non-blocking spin-poll on ev_r (flushes WDDM queue + wakes CPU BEFORE Shared Expert finishes!)
        while (cudaEventQuery(ev_r) == cudaErrorNotReady) {
            _mm_pause();
        }
        stats_.ms_dense_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        // Top-8 softmax routing on host
        std::pair<float, int> logits[256];
        float max_l = -1e30f;
        for (int e = 0; e < 256; ++e) {
            logits[e] = {h_router_pin_[e], e};
            if (h_router_pin_[e] > max_l) max_l = h_router_pin_[e];
        }
        std::partial_sort(logits, logits + 8, logits + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
        float sum_w = 0.0f;
        RoutedExpert top8[8];
        for (int k = 0; k < 8; ++k) {
            float p = std::exp(logits[k].first - max_l);
            top8[k] = RoutedExpert{logits[k].second, p};
            sum_w += p;
        }
        cold_list.clear();
        for (int k = 0; k < 8; ++k) {
            top8[k].weight /= sum_w;
            decode_heat_[static_cast<size_t>(l)][static_cast<size_t>(top8[k].expert_id)] += 1.0f;
            uint32_t key = (static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(top8[k].expert_id);
            auto it = hot_experts_.find(key);
            if (it != hot_experts_.end()) {
                // Queue hot expert on GPU (executes IN PARALLEL while CPU computes cold_list!)
                const auto& he = it->second;
                cuda_gemv_any(he.t_gate, he.d_gate, 0, 512,   kEmbd, d_mixed_, d_ff_g_, stream_);
                cuda_gemv_any(he.t_up,   he.d_up,   0, 512,   kEmbd, d_mixed_, d_ff_u_, stream_);
                cuda_silu_mul(d_ff_g_, d_ff_u_, d_ff_h_, 512, stream_);
                cuda_gemv_any(he.t_down, he.d_down, 0, kEmbd, 512,   d_ff_h_,  d_exp_out_, stream_);
                cuda_vec_add_scaled(d_block_out_, d_exp_out_, top8[k].weight, kEmbd, stream_);
                stats_.expert_gpu_hits++;
            } else {
                cold_list.push_back(top8[k]);
                stats_.expert_cpu_misses++;
            }
        }
        // Flush WDDM batch so GPU immediately begins executing hot experts while CPU runs cold VNNI!
        cudaEventRecord(ev_f, st);
        cudaEventQuery(ev_f);

        // Compute cold misses on Ryzen 9 8945HS AVX-512 VNNI SpinPool IN PARALLEL with GPU hot experts!
        auto tc0 = std::chrono::steady_clock::now();
        if (!cold_list.empty()) {
            model_.run_moe_routed_vnni(l, h_mixed_pin_, cold_list, h_cpu_moe_pin_, cpu_threads);
            cuda_vec_add_scaled(d_block_out_, d_cpu_moe_pin_, 1.0f, kEmbd, stream_);
        }
        stats_.ms_cpu_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

        cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);
    }

    if (has_mtp_) mtp_store_kv(&token_id, 1, pos_, d_last_trunk_R_, nullptr);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;
    pos_++;

    if (d_last_trunk_R_) {
        cudaMemcpyAsync(d_last_trunk_R_, d_R_, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    uint32_t next_tok = 0;
    if (compute_logits) {
        auto tl0 = std::chrono::steady_clock::now();
        gpu_gr_read(d_out_hc_norm_, d_out_hc_down_, d_out_hc_up_, false);
        cuda_gemv_any(d_lm_head_.type, d_lm_head_.ptr, 0, 248320, kEmbd, d_mixed_, d_logits_, stream_);
        cuda_argmax_f32(d_logits_, 248320, d_argmax_, stream_);
        cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        next_tok = *h_argmax_pin_;
        stats_.ms_lm_head += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    } else {
        cudaStreamSynchronize(st);
    }
    stats_.tokens_timed++;
    decay_decode_heat();
    poll_expert_swaps(/*wait=*/false);
    schedule_expert_swaps(kSwapsPerStep);
    return next_tok;
}

void Qwen4HybridEngine::decay_decode_heat() {
    for (auto& arr : decode_heat_) for (float& h : arr) h *= kDecodeHeatDecay;
}

void Qwen4HybridEngine::poll_expert_swaps(bool wait) {
    if (pending_swaps_.empty()) return;
    auto ev = static_cast<cudaEvent_t>(ev_swap_);
    if (wait) cudaEventSynchronize(ev);
    else if (cudaEventQuery(ev) != cudaSuccess) return;
    for (const auto& p : pending_swaps_) {
        hot_experts_[(static_cast<uint32_t>(p.layer) << 16) | static_cast<uint32_t>(p.expert)] = p.slot;
        layer_vram_experts_[static_cast<size_t>(p.layer)].push_back(static_cast<uint32_t>(p.expert));
    }
    pending_swaps_.clear();
}

// Must be called with stream_ idle: evicted slots are overwritten by copy_stream_ straight away. Until the upload is
// confirmed by poll_expert_swaps, neither the old nor the new expert is in hot_experts_, so both run on the CPU.
void Qwen4HybridEngine::schedule_expert_swaps(int max_swaps) {
    if (!pending_swaps_.empty() || !h_pf_layer_pin_ || !ev_swap_) return;
    max_swaps = std::min<int>(max_swaps, static_cast<int>(pf_layer_pin_slots_));
    auto t0 = std::chrono::steady_clock::now();

    struct Swap { float gain; int layer; int in; uint32_t out; };
    std::vector<Swap> cand;
    std::vector<std::pair<float, uint32_t>> res, cold;
    for (size_t l = 0; l < layer_vram_experts_.size(); ++l) {
        const auto& ids = layer_vram_experts_[l];
        if (ids.empty()) continue;
        const auto& dh = decode_heat_[l];
        const auto& ph = expert_heat_[l];
        // Prefill popularity only breaks ties between experts decode has not used recently.
        const float ph_scale = 0.5f / static_cast<float>(std::max<uint32_t>(1u, *std::max_element(ph.begin(), ph.end())));
        bool resident[256] = {};
        res.clear();
        cold.clear();
        for (uint32_t e : ids) { resident[e] = true; res.push_back({dh[e] + ph_scale * static_cast<float>(ph[e]), e}); }
        for (uint32_t e = 0; e < 256; ++e) if (!resident[e] && dh[e] > kSwapMinGain) cold.push_back({dh[e], e});
        std::sort(res.begin(), res.end());
        std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t k = 0; k < std::min(res.size(), cold.size()); ++k) {
            const float gain = cold[k].first - res[k].first;
            if (gain <= kSwapMinGain) break;
            cand.push_back(Swap{gain, static_cast<int>(l), static_cast<int>(cold[k].second), res[k].second});
        }
    }
    if (static_cast<int>(cand.size()) > max_swaps) {
        std::partial_sort(cand.begin(), cand.begin() + max_swaps, cand.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        cand.resize(static_cast<size_t>(max_swaps));
    }
    if (cand.empty()) return;

    for (const auto& c : cand) {
        auto it = hot_experts_.find((static_cast<uint32_t>(c.layer) << 16) | c.out);
        PendingSwap p;
        p.layer = c.layer;
        p.expert = c.in;
        p.slot = it->second;
        p.slot.expert_id = c.in;
        hot_experts_.erase(it);
        auto& ids = layer_vram_experts_[static_cast<size_t>(c.layer)];
        ids.erase(std::find(ids.begin(), ids.end(), c.out));
        pending_swaps_.push_back(p);
    }
    const auto sizes = [&](int l) {
        const auto& lt = model_.layers()[static_cast<size_t>(l)];
        return std::array<size_t, 3>{lt.ffn_gate_exps->n_bytes / 256ULL, lt.ffn_up_exps->n_bytes / 256ULL, lt.ffn_down_exps->n_bytes / 256ULL};
    };
    std::atomic<size_t> next{0};
    cpu_parallel_items(8, [&](int, int) {
        for (size_t i = next.fetch_add(1); i < pending_swaps_.size(); i = next.fetch_add(1)) {
            const auto& p = pending_swaps_[i];
            const auto& lt = model_.layers()[static_cast<size_t>(p.layer)];
            const auto sz = sizes(p.layer);
            uint8_t* hp = h_pf_layer_pin_ + i * pf_cold_w_bytes_;
            std::memcpy(hp,                 model_.expert_slice(lt.ffn_gate_exps, p.expert), sz[0]);
            std::memcpy(hp + sz[0],         model_.expert_slice(lt.ffn_up_exps,   p.expert), sz[1]);
            std::memcpy(hp + sz[0] + sz[1], model_.expert_slice(lt.ffn_down_exps, p.expert), sz[2]);
        }
    });
    auto cst = static_cast<cudaStream_t>(copy_stream_);
    for (size_t i = 0; i < pending_swaps_.size(); ++i) {
        const auto& p = pending_swaps_[i];
        const auto sz = sizes(p.layer);
        const uint8_t* hp = h_pf_layer_pin_ + i * pf_cold_w_bytes_;
        // Each slot is one contiguous gate|up|down allocation (see hot-expert seeding in init).
        cudaMemcpyAsync(p.slot.d_gate, hp, sz[0] + sz[1] + sz[2], cudaMemcpyHostToDevice, cst);
    }
    cudaEventRecord(static_cast<cudaEvent_t>(ev_swap_), cst);
    cudaStreamQuery(cst); // flush the WDDM queue
    stats_.expert_swaps += pending_swaps_.size();
    stats_.ms_swap += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string Qwen4HybridEngine::decode_token(uint32_t token_id) const {
    if (token_id >= vocab_.size()) return "<unk>";
    const std::string& s = vocab_[token_id];
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i + 1 < s.size() && static_cast<uint8_t>(s[i]) == 0xC4 && static_cast<uint8_t>(s[i + 1]) == 0xA0) {
            out.push_back(' '); ++i;
        } else if (i + 1 < s.size() && static_cast<uint8_t>(s[i]) == 0xC4 && static_cast<uint8_t>(s[i + 1]) == 0x8A) {
            out.push_back('\n'); ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

int32_t Qwen4HybridEngine::find_token_exact(const std::string& piece) const {
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (vocab_[i] == piece) return static_cast<int32_t>(i);
    }
    return -1;
}

StateCheckpoint Qwen4HybridEngine::save_checkpoint(const std::vector<uint32_t>& token_history) const {
    StateCheckpoint ckpt{};
    ckpt.pos = pos_;
    ckpt.prev_tok1 = prev_tok1_;
    ckpt.prev_tok2 = prev_tok2_;
    ckpt.token_history = token_history;
    ckpt.ple_conv_hist = ple_conv_hist_;

    const size_t n_gdn = d_gdn_conv_.size();
    ckpt.gdn_conv_host.resize(n_gdn);
    ckpt.gdn_ssm_host.resize(n_gdn);
    const size_t c_elems = static_cast<size_t>((kSsmConvK - 1) * kSsmConvC);
    const size_t s_elems = static_cast<size_t>(kSsmHv * kSsmState * kSsmState);
    for (size_t i = 0; i < n_gdn; ++i) {
        ckpt.gdn_conv_host[i].resize(c_elems);
        ckpt.gdn_ssm_host[i].resize(s_elems);
        cudaMemcpy(ckpt.gdn_conv_host[i].data(), d_gdn_conv_[i], c_elems * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(ckpt.gdn_ssm_host[i].data(),  d_gdn_ssm_[i],  s_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (d_last_trunk_R_) {
        ckpt.trunk_h.resize(kHcDim);
        cudaMemcpy(ckpt.trunk_h.data(), d_last_trunk_R_, kHcDim * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return ckpt;
}

void Qwen4HybridEngine::restore_checkpoint(const StateCheckpoint& ckpt) {
    pos_ = ckpt.pos;
    prev_tok1_ = ckpt.prev_tok1;
    prev_tok2_ = ckpt.prev_tok2;
    ple_conv_hist_ = ckpt.ple_conv_hist;
    const size_t n_gdn = std::min(d_gdn_conv_.size(), ckpt.gdn_conv_host.size());
    for (size_t i = 0; i < n_gdn; ++i) {
        cudaMemcpy(d_gdn_conv_[i], ckpt.gdn_conv_host[i].data(), ckpt.gdn_conv_host[i].size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gdn_ssm_[i],  ckpt.gdn_ssm_host[i].data(),  ckpt.gdn_ssm_host[i].size() * sizeof(float),  cudaMemcpyHostToDevice);
    }
    if (d_last_trunk_R_ && !ckpt.trunk_h.empty()) cudaMemcpy(d_last_trunk_R_, ckpt.trunk_h.data(), kHcDim * sizeof(float), cudaMemcpyHostToDevice);
}

size_t Qwen4HybridEngine::kv_bytes(int n_pos) const noexcept {
    return 2 * (d_qsa_k_.size() + (has_mtp_ ? 1 : 0)) * static_cast<size_t>(n_pos) * kHeadKv * kHeadDim * sizeof(uint16_t);
}

void Qwen4HybridEngine::save_kv(int n_pos, uint8_t* dst) const {
    const size_t n = static_cast<size_t>(n_pos) * kHeadKv * kHeadDim * sizeof(uint16_t);
    for (size_t i = 0; i < d_qsa_k_.size(); ++i, dst += 2 * n) {
        cudaMemcpy(dst,     d_qsa_k_[i], n, cudaMemcpyDeviceToHost);
        cudaMemcpy(dst + n, d_qsa_v_[i], n, cudaMemcpyDeviceToHost);
    }
    if (has_mtp_) {
        cudaMemcpy(dst,     d_mtp_k_, n, cudaMemcpyDeviceToHost);
        cudaMemcpy(dst + n, d_mtp_v_, n, cudaMemcpyDeviceToHost);
    }
}

void Qwen4HybridEngine::restore_kv(int n_pos, const uint8_t* src, int saved_pos) {
    const size_t n = static_cast<size_t>(n_pos) * kHeadKv * kHeadDim * sizeof(uint16_t);
    const size_t stride = static_cast<size_t>(saved_pos) * kHeadKv * kHeadDim * sizeof(uint16_t);
    for (size_t i = 0; i < d_qsa_k_.size(); ++i, src += 2 * stride) {
        cudaMemcpy(d_qsa_k_[i], src,          n, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qsa_v_[i], src + stride, n, cudaMemcpyHostToDevice);
    }
    if (has_mtp_) {
        cudaMemcpy(d_mtp_k_, src,          n, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mtp_v_, src + stride, n, cudaMemcpyHostToDevice);
    }
}

void Qwen4HybridEngine::copy_last_logits(std::vector<float>& out) const {
    out.resize(248320);
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    cudaMemcpy(out.data(), d_logits_, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
}

void Qwen4HybridEngine::score_tokens3(const std::vector<uint32_t>& toks, std::vector<float>& out, int cpu_threads) {
    std::vector<uint32_t> pred;
    std::vector<std::vector<float>> ple_snaps;
    poll_expert_swaps(/*wait=*/false);
    verify_tokens_batch(toks, pred, ple_snaps, cpu_threads);
    pos_ += 3;
    prev_tok2_ = toks[1];
    prev_tok1_ = toks[2];
    out.resize(3 * 248320);
    cudaMemcpy(out.data(), d_logits_, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    decay_decode_heat();
    schedule_expert_swaps(kSwapsPerStep);
}

void Qwen4HybridEngine::mtp_store_kv(const uint32_t* toks, int n, int pos, const float* d_h_prev, const float* d_h) {
    if (!has_mtp_ || n <= 0) return;
    if (!ensure_prefill_buffers(std::max(pf_max_b_, 4 * 8))) return;
    auto st = static_cast<cudaStream_t>(stream_);
    const auto& dl = d_mtp_layer_;
    // A few rows go through the integer GEMV that decoding uses; more are worth dequantizing the weights for.
    const auto gemm = [&](const DevTensor& w, int n_rows, int n_cols, const float* x, float* y, int rows) {
        if (rows > 8) { bgemm_.gemm_any(w.type, w.ptr, 0, n_rows, n_cols, x, y, rows, stream_); return; }
        for (int r = 0; r < rows; r += 4) {
            cuda_gemv_any_t(w.type, w.ptr, 0, n_rows, n_cols, x + static_cast<size_t>(r) * n_cols, y + static_cast<size_t>(r) * n_rows,
                            std::min(4, rows - r), stream_, false);
        }
    };
    const auto hnorm = [&](const float* h, float* out, int rows) {
        cuda_rms_norm_prefill(h, static_cast<const float*>(d_mtp_hnorm_.ptr), out, rows, 1, kHcDim, kRmsEps, stream_); // one RMS over all 4 streams
    };
    const int max_n = pf_max_b_ / 2; // the [4n, 4096] projection input has to fit a [pf_max_b_, 8192] buffer
    std::vector<float> h_emb;
    for (int off = 0; off < n; off += max_n) {
        const int B = std::min(max_n, n - off);
        h_emb.resize(static_cast<size_t>(B) * kEmbd);
        for (int t = 0; t < B; ++t) {
            dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), toks[off + t], kEmbd, h_emb.data() + static_cast<size_t>(t) * kEmbd);
        }
        // [enorm(e); hnorm(h)] for each of the 4 streams of each token
        cudaMemcpyAsync(d_pf_block_out_, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        cuda_rms_norm_prefill(d_pf_block_out_, static_cast<const float*>(d_mtp_enorm_.ptr), d_pf_mixed_, B, 1, kEmbd, kRmsEps, stream_);
        hnorm(off == 0 ? d_h_prev : d_h + static_cast<size_t>(off - 1) * kHcDim, d_pf_xn_, 1);
        if (B > 1) hnorm(d_h + static_cast<size_t>(off) * kHcDim, d_pf_xn_ + kHcDim, B - 1);
        constexpr size_t kRow = kEmbd * sizeof(float);
        for (int c = 0; c < kHc; ++c) {
            cudaMemcpy2DAsync(d_pf_gate_hc_ + static_cast<size_t>(c) * 2 * kEmbd, kHc * 2 * kRow, d_pf_mixed_, kRow, kRow, B, cudaMemcpyDeviceToDevice, st);
        }
        cudaMemcpy2DAsync(d_pf_gate_hc_ + kEmbd, 2 * kRow, d_pf_xn_, kRow, kRow, static_cast<size_t>(B) * kHc, cudaMemcpyDeviceToDevice, st);
        gemm(d_mtp_eh_proj_, kEmbd, 2 * kEmbd, d_pf_gate_hc_, d_pf_qkvz_, B * kHc);

        // Read half of the attention block, then K and V only
        const int di_stride = kHcLr + kHc;
        cuda_rms_norm_prefill(d_pf_qkvz_, static_cast<const float*>(dl.hc_attn_norm.ptr), d_pf_xn_, B, kHc, kEmbd, kRmsEps, stream_);
        gemm(dl.hc_attn_di, di_stride, kHcDim, d_pf_xn_, d_pf_di_, B);
        cuda_silu_scale_strided(d_pf_di_, B, di_stride, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
        cudaMemcpy2DAsync(d_pf_lo_, kHcLr * sizeof(float), d_pf_di_, di_stride * sizeof(float), kHcLr * sizeof(float), B, cudaMemcpyDeviceToDevice, st);
        gemm(dl.hc_attn_up, kHcDim, kHcLr, d_pf_lo_, d_pf_gate_hc_, B);
        cuda_hc_gate_mean_prefill(d_pf_xn_, d_pf_gate_hc_, d_pf_mixed_, B, kHc, kEmbd, stream_);
        gemm(dl.attn_k, kHeadKv * kHeadDim, kEmbd, d_pf_mixed_, d_pf_k_, B);
        gemm(dl.attn_v, kHeadKv * kHeadDim, kEmbd, d_pf_mixed_, d_pf_v_, B);
        cuda_qsa_store_kv(d_pf_k_, d_pf_v_, static_cast<const float*>(dl.attn_k_norm.ptr), d_mtp_k_, d_mtp_v_,
                          pos + off, B, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_);
    }
}

uint32_t Qwen4HybridEngine::mtp_forward_one(
    uint32_t emb_tok,
    const float* d_h_in,
    int mtp_pos,
    bool compute_logits,
    int cpu_threads)
{
    auto st = static_cast<cudaStream_t>(stream_);
    auto ev_r = static_cast<cudaEvent_t>(ev_router_);
    auto ev_f = static_cast<cudaEvent_t>(ev_flush_);

    // 1. Embedding + nextn.enorm -> d_mtp_concat_[0..2047]
    alignas(64) float row_e[kEmbd];
    dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), emb_tok, kEmbd, row_e);
    cudaMemcpyAsync(d_mtp_concat_, row_e, kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
    cuda_rms_norm_batched(d_mtp_concat_, static_cast<const float*>(d_mtp_enorm_.ptr), d_mtp_concat_, 1, kEmbd, kRmsEps, stream_);

    // 2. nextn.hnorm (one RMS over all 4 streams), then nextn.eh_proj([enorm(e); h_norm[c]]) -> d_R_[c]
    cuda_rms_norm_batched(d_h_in, static_cast<const float*>(d_mtp_hnorm_.ptr), d_xn_, 1, kHcDim, kRmsEps, stream_);
    for (int c = 0; c < kHc; ++c) {
        cudaMemcpyAsync(d_mtp_concat_ + kEmbd, d_xn_ + static_cast<size_t>(c) * kEmbd, kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cuda_gemv_any(d_mtp_eh_proj_.type, d_mtp_eh_proj_.ptr, 0, kEmbd, 2 * kEmbd,
                      d_mtp_concat_, d_R_ + static_cast<size_t>(c) * kEmbd, stream_);
    }

    // 3. blk.40 QSA Full Attention
    const auto& dl = d_mtp_layer_;
    gpu_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up, true);
    cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
    cuda_gemv_any(dl.attn_q.type, dl.attn_q.ptr, 0, kHeadQ * kHeadDim * 2, kEmbd, d_mixed_, d_qg_, stream_, true);
    cuda_gemv_any(dl.attn_k.type, dl.attn_k.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_mixed_, d_k_cur_, stream_, true);
    cuda_gemv_any(dl.attn_v.type, dl.attn_v.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_mixed_, d_v_cur_, stream_, true);
    cuda_qsa_prep_qkv(
        d_qg_, d_k_cur_, d_v_cur_,
        static_cast<const float*>(dl.attn_q_norm.ptr),
        static_cast<const float*>(dl.attn_k_norm.ptr),
        d_q_cur_, d_g_cur_, d_mtp_k_, d_mtp_v_,
        mtp_pos, kHeadQ, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_);
    cuda_qsa_gqa_attend_gate(
        d_q_cur_, d_g_cur_, d_mtp_k_, d_mtp_v_,
        d_attn_out_, mtp_pos + 1, kHeadQ, kHeadKv, kHeadDim, stream_);
    cuda_gemv_any(dl.attn_output.type, dl.attn_output.ptr, 0, kEmbd, kHeadQ * kHeadDim, d_attn_out_, d_block_out_, stream_);
    cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);

    // 4. blk.40 MoE (GPU Shared Expert + 8-core Ryzen AVX-512 VNNI Top-8 Q5_K experts)
    gpu_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up, true);
    cuda_gemv_any(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_mixed_, d_router_logits_, stream_);
    cudaMemcpyAsync(h_mixed_pin_,  d_mixed_,         kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_router_pin_, d_router_logits_, 256   * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaEventRecord(ev_r, st);

    cudaMemsetAsync(d_block_out_, 0, kEmbd * sizeof(float), st);
    cuda_q8_1_prepare(d_mixed_, kEmbd, stream_);
    cuda_gemv_any(dl.ffn_gate_shexp.type, dl.ffn_gate_shexp.ptr, 0, 512, kEmbd, d_mixed_, d_ff_g_, stream_, true);
    cuda_gemv_any(dl.ffn_up_shexp.type,   dl.ffn_up_shexp.ptr,   0, 512, kEmbd, d_mixed_, d_ff_u_, stream_, true);
    cuda_silu_mul(d_ff_g_, d_ff_u_, d_ff_h_, 512, stream_);
    cuda_gemv_any(dl.ffn_down_shexp.type, dl.ffn_down_shexp.ptr, 0, kEmbd, 512, d_ff_h_, d_shexp_out_, stream_);
    cuda_vec_add_sigmoid_dot(d_block_out_, d_shexp_out_, d_mixed_, static_cast<const float*>(dl.ffn_gate_inp_shexp.ptr), kEmbd, stream_);
    cudaEventRecord(ev_f, st);
    cudaEventQuery(ev_f);

    cudaEventSynchronize(ev_r);
    std::pair<float, int> lg[256];
    float max_l = -1e30f;
    for (int e = 0; e < 256; ++e) { lg[e] = {h_router_pin_[e], e}; if (h_router_pin_[e] > max_l) max_l = h_router_pin_[e]; }
    std::partial_sort(lg, lg + 8, lg + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
    float sw = 0.0f;
    float pw[8];
    for (int k = 0; k < 8; ++k) { pw[k] = std::exp(lg[k].first - max_l); sw += pw[k]; }

    const auto& ml = model_.mtp_layer();
    ColdExpertJob jobs[8];
    for (int k = 0; k < 8; ++k) {
        int eid = lg[k].second;
        jobs[k].w_gate = model_.expert_slice(ml.ffn_gate_exps, eid);
        jobs[k].w_up   = model_.expert_slice(ml.ffn_up_exps,   eid);
        jobs[k].w_down = model_.expert_slice(ml.ffn_down_exps, eid);
        jobs[k].t_gate = ml.ffn_gate_exps->type;
        jobs[k].t_up   = ml.ffn_up_exps->type;
        jobs[k].t_down = ml.ffn_down_exps->type;
        jobs[k].weight = pw[k] / sw;
    }
    (void)cpu_threads;
    run_cold_experts_parallel_vnni(jobs, 8, h_mixed_pin_, h_cpu_moe_pin_, kEmbd, 512);
    cuda_vec_add_scaled(d_block_out_, d_cpu_moe_pin_, 1.0f, kEmbd, stream_);
    cuda_gr_write(d_R_, d_block_out_, d_di_ + kHcLr, kHc, kEmbd, stream_);

    // Save MTP output hidden state for chaining next draft step
    cudaMemcpyAsync(d_R_mtp_, d_R_, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);

    uint32_t draft_tok = 0;
    if (compute_logits) {
        gpu_gr_read(d_mtp_hc_head_norm_, d_mtp_hc_head_down_, d_mtp_hc_head_up_, false);
        cuda_gemv_any(d_lm_head_.type, d_lm_head_.ptr, 0, 248320, kEmbd, d_mixed_, d_logits_, stream_);
        cuda_argmax_f32(d_logits_, 248320, d_argmax_, stream_);
        cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        draft_tok = *h_argmax_pin_;
    }
    return draft_tok;
}

void Qwen4HybridEngine::verify_tokens_batch(
    const std::vector<uint32_t>& toks,
    std::vector<uint32_t>& pred_toks,
    std::vector<std::vector<float>>& ple_snaps,
    int cpu_threads)
{
    const int T = static_cast<int>(toks.size());
    ensure_prefill_buffers(std::max(pf_max_b_, 4 * 8));
    auto st = static_cast<cudaStream_t>(stream_);
    auto ev_f = static_cast<cudaEvent_t>(ev_flush_);
    const int n_layers = static_cast<int>(dlayers_.size());
    const int base_pos = pos_;

    // True fused multi-token (T=1..4) weight-reuse __dp4a GEMV (reads each weight block ONCE for all T tokens!)
    auto gemm_small_t = [&](GgmlType type, const void* d_W, int row_off, int n_rows, int n_cols, const float* d_X, float* d_Y, int n_t) {
        cuda_gemv_any_t(type, d_W, row_off, n_rows, n_cols, d_X, d_Y, n_t, stream_, false);
    };

    auto pf_gr_read = [&](const DevTensor& wn, const DevTensor& wdi, const DevTensor& wup) {
        cuda_rms_norm_prefill(d_pf_R_, static_cast<const float*>(wn.ptr), d_pf_xn_, T, kHc, kEmbd, kRmsEps, stream_);
        const int di_stride = kHcLr + kHc;
        gemm_small_t(wdi.type, wdi.ptr, 0, di_stride, kHcDim, d_pf_xn_, d_pf_di_, T);
        cuda_silu_scale_strided(d_pf_di_, T, di_stride, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
        cudaMemcpy2DAsync(d_pf_lo_, kHcLr * sizeof(float), d_pf_di_, di_stride * sizeof(float),
                          kHcLr * sizeof(float), T, cudaMemcpyDeviceToDevice, st);
        gemm_small_t(wup.type, wup.ptr, 0, kHcDim, kHcLr, d_pf_lo_, d_pf_gate_hc_, T);
        cuda_hc_gate_mean_prefill(d_pf_xn_, d_pf_gate_hc_, d_pf_mixed_, T, kHc, kEmbd, stream_);
    };

    static std::vector<float> h_mixed, h_router, h_moe_accum;
    const size_t hist_n = ple_conv_hist_.size();
    float* const h_emb      = h_verify_pin_;
    float* const h_vple_emb = h_emb + 4 * kHcDim;
    float* const h_hist_in  = h_vple_emb + 4 * kEmbd;
    float* const h_snaps    = h_hist_in + hist_n; // [T, hist_n]
    alignas(64) float row_e[kEmbd];
    for (int t = 0; t < T; ++t) {
        dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), toks[static_cast<size_t>(t)], kEmbd, row_e);
        for (int c = 0; c < kHc; ++c) {
            std::memcpy(h_emb + (static_cast<size_t>(t) * kHc + c) * kEmbd, row_e, kEmbd * sizeof(float));
        }
    }
    cudaMemcpyAsync(d_pf_R_, h_emb, static_cast<size_t>(T) * kHcDim * sizeof(float), cudaMemcpyHostToDevice, st);

    ple_snaps.assign(static_cast<size_t>(T), ple_conv_hist_);
    bool ple_snapped = false;

    // T = 3 (the normal K = 2 draft) replays captured CUDA graphs: one submission instead of ~25 launches.
    auto run_graphed = [&](void*& slot, auto&& fn) {
        if (T != 3) { fn(); return; }
        if (!slot) {
            cuda_q8_1_buffer(); // lazily allocated scratch must exist before capture
            cudaStreamSynchronize(st);
            cudaGraph_t gr = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                fn();
                cudaGraphExec_t exec = nullptr;
                if (cudaStreamEndCapture(st, &gr) == cudaSuccess && gr &&
                    cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) == cudaSuccess) slot = exec;
                if (gr) cudaGraphDestroy(gr);
            }
        }
        if (!slot || cudaGraphLaunch(static_cast<cudaGraphExec_t>(slot), st) != cudaSuccess) fn();
    };
    for (int l = 0; l < n_layers; ++l) {
        if (l == 1 && d_ple_key_.ptr && d_ple_val_.ptr && d_ple_nk_.ptr && d_ple_conv_.ptr && model_.ple().ple_tensor()) {
            // Fast IOCP QD=64 batch read + 100% GPU PLE norm/gate/conv1d (ZERO host sync at Layer 1!)
            std::fill(h_vple_emb, h_vple_emb + static_cast<size_t>(T) * kEmbd, 0.0f);
            std::vector<uint32_t> all_rids(static_cast<size_t>(T) * 16);
            uint32_t pt1 = prev_tok1_, pt2 = prev_tok2_;
            for (int t = 0; t < T; ++t) {
                uint32_t tid_t = toks[static_cast<size_t>(t)];
                ple_row_ids(tid_t, pt1, pt2, all_rids.data() + static_cast<size_t>(t) * 16);
                pt2 = pt1; pt1 = tid_t;
            }
            std::vector<uint32_t> uniq_ids = all_rids;
            std::sort(uniq_ids.begin(), uniq_ids.end());
            uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());
            std::vector<uint8_t> uniq_raw, uniq_ok;
            model_.ple().read_token_rows_batch(uniq_ids, uniq_raw, uniq_ok);
            const size_t rbytes = static_cast<size_t>(model_.ple().row_bytes());
            for (int t = 0; t < T; ++t) {
                float* emb_t = h_vple_emb + static_cast<size_t>(t) * kEmbd;
                for (int h = 0; h < 16; ++h) {
                    uint32_t rid = all_rids[static_cast<size_t>(t) * 16 + h];
                    auto it = std::lower_bound(uniq_ids.begin(), uniq_ids.end(), rid);
                    size_t ui = static_cast<size_t>(it - uniq_ids.begin());
                    if (ui < uniq_ok.size() && uniq_ok[ui]) {
                        dequantize_row(GgmlType::IQ4_NL, uniq_raw.data() + ui * rbytes, 0, 128, emb_t + h * 128);
                    }
                }
            }

            cudaMemcpyAsync(d_pf_mixed_, h_vple_emb, static_cast<size_t>(T) * kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
            cuda_gemv_any_t(d_ple_key_.type, d_ple_key_.ptr, 0, kHcDim, kEmbd, d_pf_mixed_, d_pf_xn_, T, stream_);
            cuda_gemv_any_t(d_ple_val_.type, d_ple_val_.ptr, 0, kEmbd,  kEmbd, d_pf_mixed_, d_pf_block_out_, T, stream_);
            cuda_ple_gate_norm_prefill(
                d_pf_R_, d_pf_xn_, d_pf_block_out_,
                static_cast<const float*>(d_ple_nk_.ptr),
                static_cast<const float*>(d_ple_nq_.ptr),
                static_cast<const float*>(d_ple_nc_.ptr),
                d_pf_gate_hc_, d_pf_qkvz_,
                T, kHc, kEmbd, kRmsEps, stream_);
            std::copy(ple_conv_hist_.begin(), ple_conv_hist_.end(), h_hist_in);
            cudaMemcpyAsync(d_ple_hist_, h_hist_in, hist_n * sizeof(float), cudaMemcpyHostToDevice, st);
            for (int t = 0; t < T; ++t) {
                cuda_ple_conv1d_add_prefill(
                    d_pf_R_       + static_cast<size_t>(t) * kHcDim,
                    d_pf_gate_hc_ + static_cast<size_t>(t) * kHcDim,
                    d_pf_qkvz_    + static_cast<size_t>(t) * kHcDim,
                    static_cast<const uint16_t*>(d_ple_conv_.ptr),
                    d_ple_hist_, 1, kHcDim, kPleDil, stream_);
                cudaMemcpyAsync(h_snaps + static_cast<size_t>(t) * hist_n, d_ple_hist_, hist_n * sizeof(float), cudaMemcpyDeviceToHost, st);
            }
            ple_snapped = true;
        }

        const auto& dl = dlayers_[static_cast<size_t>(l)];
        float* h_mix_ptr = (T <= 4 && h_mixed_pin_) ? h_mixed_pin_ : (h_mixed.resize(static_cast<size_t>(T) * kEmbd), h_mixed.data());
        float* h_rtr_ptr = (T <= 4 && h_router_pin_) ? h_router_pin_ : (h_router.resize(static_cast<size_t>(T) * 256), h_router.data());
        auto dense_half = [&] {
            pf_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up);

            if (dl.is_full_attn) {
                const int qi = layer_to_qsa_[static_cast<size_t>(l)];
                gemm_small_t(dl.attn_q.type, dl.attn_q.ptr, 0, kHeadQ * kHeadDim * 2, kEmbd, d_pf_mixed_, d_pf_qg_, T);
                gemm_small_t(dl.attn_k.type, dl.attn_k.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_k_,  T);
                gemm_small_t(dl.attn_v.type, dl.attn_v.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_v_,  T);
                cuda_qsa_prefill_chunk(
                    d_pf_qg_, d_pf_k_, d_pf_v_,
                    static_cast<const float*>(dl.attn_q_norm.ptr),
                    static_cast<const float*>(dl.attn_k_norm.ptr),
                    d_qsa_k_[static_cast<size_t>(qi)], d_qsa_v_[static_cast<size_t>(qi)],
                    d_pf_attn_, base_pos, T, kHeadQ, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_);
                gemm_small_t(dl.attn_output.type, dl.attn_output.ptr, 0, kEmbd, kHeadQ * kHeadDim, d_pf_attn_, d_pf_block_out_, T);
            } else {
                const int gi = layer_to_gdn_[static_cast<size_t>(l)];
                gemm_small_t(dl.attn_qkv_gate.type,  dl.attn_qkv_gate.ptr,  0, 12288, kEmbd, d_pf_mixed_, d_pf_qkvz_, T);
                gemm_small_t(dl.ssm_beta_alpha.type, dl.ssm_beta_alpha.ptr, 0, 64,    kEmbd, d_pf_mixed_, d_pf_ba_,   T);
                // Fused T-token GDN verify: 1x VRAM load of S + inline snapshots (eliminates 5x S traffic & 210 launches!)
                cuda_gdn_verify_t(
                    d_gdn_conv_[static_cast<size_t>(gi)],
                    d_gdn_ssm_[static_cast<size_t>(gi)],
                    d_gdn_conv_snap_[0][static_cast<size_t>(gi)],
                    d_gdn_conv_snap_[1][static_cast<size_t>(gi)],
                    d_gdn_conv_snap_[2][static_cast<size_t>(gi)],
                    d_gdn_ssm_snap_[0][static_cast<size_t>(gi)],
                    d_gdn_ssm_snap_[1][static_cast<size_t>(gi)],
                    d_gdn_ssm_snap_[2][static_cast<size_t>(gi)],
                    d_pf_qkvz_, d_pf_ba_,
                    static_cast<const float*>(dl.ssm_conv1d.ptr),
                    static_cast<const float*>(dl.ssm_a.ptr),
                    static_cast<const float*>(dl.ssm_dt_bias.ptr),
                    static_cast<const float*>(dl.ssm_norm.ptr),
                    d_pf_h_gdn_, d_pf_o_gdn_,
                    T, kSsmConvC, kSsmConvK, kSsmHk, kSsmHv, kSsmState, kRmsEps, stream_);
                gemm_small_t(dl.ssm_out.type, dl.ssm_out.ptr, 0, kEmbd, kSsmHv * kSsmState, d_pf_o_gdn_, d_pf_block_out_, T);
            }
            cuda_gr_write_prefill(d_pf_R_, d_pf_block_out_, d_pf_di_, T, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);

            // FFN Half: Shared Expert + Overlapped Hot(GPU) / Cold(8-core AVX-512 VNNI T=1..4) MoE
            pf_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up);
            gemm_small_t(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_pf_mixed_, d_pf_router_, T);

            cudaMemcpyAsync(h_mix_ptr, d_pf_mixed_,  static_cast<size_t>(T) * kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_rtr_ptr, d_pf_router_, static_cast<size_t>(T) * 256   * sizeof(float), cudaMemcpyDeviceToHost, st);
        };
        if (dl.is_full_attn) dense_half(); // KV position changes every step, so this half cannot be a static graph
        else run_graphed(gdn_graph_t3_[static_cast<size_t>(layer_to_gdn_[static_cast<size_t>(l)])], dense_half);
        auto ev_r = static_cast<cudaEvent_t>(ev_router_);
        cudaEventRecord(ev_r, st);

        run_graphed(shexp_graph_t3_[static_cast<size_t>(l)], [&] {
            cudaMemsetAsync(d_pf_block_out_, 0, static_cast<size_t>(T) * kEmbd * sizeof(float), st);
            gemm_small_t(dl.ffn_gate_shexp.type, dl.ffn_gate_shexp.ptr, 0, 512, kEmbd, d_pf_mixed_, d_pf_ff_g_, T);
            gemm_small_t(dl.ffn_up_shexp.type,   dl.ffn_up_shexp.ptr,   0, 512, kEmbd, d_pf_mixed_, d_pf_ff_u_, T);
            cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, T * 512, stream_);
            gemm_small_t(dl.ffn_down_shexp.type, dl.ffn_down_shexp.ptr, 0, kEmbd, 512, d_pf_ff_g_, d_pf_shexp_out_, T);
            cuda_vec_add_sigmoid_dot_prefill(d_pf_block_out_, d_pf_shexp_out_, d_pf_mixed_, static_cast<const float*>(dl.ffn_gate_inp_shexp.ptr), T, kEmbd, stream_);
        });
        cudaEventRecord(ev_f, st);
        cudaEventQuery(ev_f);
        {
            auto tw0 = std::chrono::steady_clock::now();
            while (cudaEventQuery(ev_r) == cudaErrorNotReady) _mm_pause();
            stats_.ms_verify_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        }

        struct TokAssign { int tok; float w; };
        std::vector<TokAssign> buckets[256];
        for (int t = 0; t < T; ++t) {
            const float* rl = h_rtr_ptr + static_cast<size_t>(t) * 256;
            std::pair<float, int> lg[256];
            float max_l = -1e30f;
            for (int e = 0; e < 256; ++e) { lg[e] = {rl[e], e}; if (rl[e] > max_l) max_l = rl[e]; }
            std::partial_sort(lg, lg + 8, lg + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
            float sw = 0.0f;
            float pw[8];
            for (int k = 0; k < 8; ++k) { pw[k] = std::exp(lg[k].first - max_l); sw += pw[k]; }
            for (int k = 0; k < 8; ++k) {
                int eid = lg[k].second;
                decode_heat_[static_cast<size_t>(l)][static_cast<size_t>(eid)] += 1.0f;
                buckets[eid].push_back(TokAssign{t, pw[k] / sw});
            }
        }

        const auto& lt = model_.layers()[static_cast<size_t>(l)];
        std::vector<int>   h_hot_idx, h_cold_idx;
        std::vector<float> h_hot_wts, h_cold_wts;
        struct HotLaunch { const HotExpertDev* he; int off; int cnt; };
        struct ColdMeta  { int off; int cnt; int e; };
        std::vector<HotLaunch> hot_launches;
        std::vector<ColdMeta>  cold_meta;

        for (int e = 0; e < 256; ++e) {
            const int cnt = static_cast<int>(buckets[e].size());
            if (cnt == 0) continue;
            uint32_t key = (static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e);
            auto it = hot_experts_.find(key);
            if (it != hot_experts_.end()) {
                int off_h = static_cast<int>(h_hot_idx.size());
                for (const auto& ta : buckets[e]) { h_hot_idx.push_back(ta.tok); h_hot_wts.push_back(ta.w); }
                hot_launches.push_back(HotLaunch{&it->second, off_h, cnt});
                stats_.expert_gpu_hits += static_cast<uint64_t>(cnt);
            } else {
                int off_c = static_cast<int>(h_cold_idx.size());
                for (const auto& ta : buckets[e]) { h_cold_idx.push_back(ta.tok); h_cold_wts.push_back(ta.w); }
                cold_meta.push_back(ColdMeta{off_c, cnt, e});
                stats_.expert_cpu_misses += static_cast<uint64_t>(cnt);
            }
        }

        // Enqueue ALL hot VRAM experts async on GPU + flush WDDM batch
        const bool fused = T <= 4 && static_cast<int>(hot_launches.size()) <= HotMoeBatch::kMaxJobs &&
                           lt.ffn_gate_exps->type == GgmlType::IQ4_XS && lt.ffn_up_exps->type == GgmlType::IQ4_XS &&
                           lt.ffn_down_exps->type == GgmlType::Q4_K;
        if (!hot_launches.empty() && fused) {
            HotMoeBatch hb;
            hb.T = T;
            for (const auto& hl : hot_launches) {
                HotMoeJob& j = hb.jobs[hb.n++];
                j.gate = hl.he->d_gate;
                j.up   = hl.he->d_up;
                j.down = hl.he->d_down;
                j.h_off = hb.n_pairs;
                j.cnt = hl.cnt;
                for (int i = 0; i < hl.cnt; ++i) { j.tok[i] = h_hot_idx[static_cast<size_t>(hl.off + i)]; j.w[i] = h_hot_wts[static_cast<size_t>(hl.off + i)]; }
                hb.n_pairs += hl.cnt;
            }
            // d_pf_ff_g_ holds [pf_max_b_, 512]; verify needs up to 4 x 8 rows.
            cuda_hot_moe_batch(hb, d_pf_mixed_, d_pf_ff_g_, d_pf_block_out_, 512, kEmbd, stream_);
            cudaEventRecord(ev_f, st);
            cudaEventQuery(ev_f);
        } else if (!h_hot_idx.empty()) {
            cudaMemcpyAsync(d_pf_idx_, h_hot_idx.data(), h_hot_idx.size() * sizeof(int),   cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_pf_wts_, h_hot_wts.data(), h_hot_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st);
            for (const auto& hl : hot_launches) {
                const int*   idx_ptr = d_pf_idx_ + hl.off;
                const float* wts_ptr = d_pf_wts_ + hl.off;
                cuda_gather_rows_f32(d_pf_mixed_, idx_ptr, d_pf_exp_x_, hl.cnt, kEmbd, stream_);
                gemm_small_t(hl.he->t_gate, hl.he->d_gate, 0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_g_, hl.cnt);
                gemm_small_t(hl.he->t_up,   hl.he->d_up,   0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_u_, hl.cnt);
                cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, hl.cnt * 512, stream_);
                gemm_small_t(hl.he->t_down, hl.he->d_down, 0, kEmbd, 512,   d_pf_ff_g_,  d_pf_exp_y_, hl.cnt);
                cuda_scatter_add_rows_f32(d_pf_exp_y_, idx_ptr, wts_ptr, d_pf_block_out_, hl.cnt, kEmbd, stream_);
            }
            cudaEventRecord(ev_f, st);
            cudaEventQuery(ev_f);
        }

        // Simultaneously run ALL cold RAM experts on 8-core Ryzen AVX-512 VNNI (row-tiled + zero-copy mapped output!)
        if (!cold_meta.empty()) {
            auto tc0 = std::chrono::steady_clock::now();
            std::vector<BatchedColdExpertJob> cold_jobs;
            cold_jobs.reserve(cold_meta.size());
            for (const auto& cm : cold_meta) {
                BatchedColdExpertJob j;
                j.w_gate  = model_.expert_slice(lt.ffn_gate_exps, cm.e);
                j.w_up    = model_.expert_slice(lt.ffn_up_exps,   cm.e);
                j.w_down  = model_.expert_slice(lt.ffn_down_exps, cm.e);
                j.t_gate  = lt.ffn_gate_exps->type;
                j.t_up    = lt.ffn_up_exps->type;
                j.t_down  = lt.ffn_down_exps->type;
                j.tok_ids = h_cold_idx.data() + cm.off;
                j.weights = h_cold_wts.data() + cm.off;
                j.cnt     = cm.cnt;
                cold_jobs.push_back(j);
            }
            if (T <= 4 && h_cpu_moe_pin_ && d_cpu_moe_pin_) {
                run_batched_cold_experts_vnni(cold_jobs.data(), static_cast<int>(cold_jobs.size()),
                                              h_mix_ptr, h_cpu_moe_pin_, T, kEmbd, 512, cpu_threads);
                cuda_vec_add_scaled(d_pf_block_out_, d_cpu_moe_pin_, 1.0f, T * kEmbd, stream_);
            } else {
                h_moe_accum.resize(static_cast<size_t>(T) * kEmbd);
                run_batched_cold_experts_vnni(cold_jobs.data(), static_cast<int>(cold_jobs.size()),
                                              h_mix_ptr, h_moe_accum.data(), T, kEmbd, 512, cpu_threads);
                cudaMemcpyAsync(d_pf_exp_y_, h_moe_accum.data(), h_moe_accum.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                cuda_vec_add_scaled(d_pf_block_out_, d_pf_exp_y_, 1.0f, T * kEmbd, stream_);
            }
            stats_.ms_verify_cold += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        }
        cuda_gr_write_prefill(d_pf_R_, d_pf_block_out_, d_pf_di_, T, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);
    }

    // Compute greedy next token for all T positions via ONE fused T-token Q6_K LM-Head + 1 sync!
    pred_toks.resize(static_cast<size_t>(T));
    cuda_rms_norm_prefill(d_pf_R_, static_cast<const float*>(d_out_hc_norm_.ptr), d_pf_xn_, T, kHc, kEmbd, kRmsEps, stream_);
    gemm_small_t(d_out_hc_down_.type, d_out_hc_down_.ptr, 0, kHcLr, kHcDim, d_pf_xn_, d_pf_lo_, T);
    cuda_silu_scale_strided(d_pf_lo_, T, kHcLr, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
    gemm_small_t(d_out_hc_up_.type, d_out_hc_up_.ptr, 0, kHcDim, kHcLr, d_pf_lo_, d_pf_gate_hc_, T);
    cuda_hc_gate_mean_prefill(d_pf_xn_, d_pf_gate_hc_, d_pf_mixed_, T, kHc, kEmbd, stream_);
    cuda_gemv_any_t(d_lm_head_.type, d_lm_head_.ptr, 0, 248320, kEmbd, d_pf_mixed_, d_logits_, T, stream_, false);
    for (int t = 0; t < T; ++t) {
        cuda_argmax_f32(d_logits_ + static_cast<size_t>(t) * 248320ULL, 248320, d_argmax_ + t, stream_);
    }
    cudaMemcpyAsync(h_argmax_pin_, d_argmax_, static_cast<size_t>(T) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    for (int t = 0; t < T; ++t) {
        pred_toks[static_cast<size_t>(t)] = h_argmax_pin_[t];
    }
    if (ple_snapped) {
        for (int t = 0; t < T; ++t) {
            const float* src = h_snaps + static_cast<size_t>(t) * hist_n;
            ple_snaps[static_cast<size_t>(t)].assign(src, src + hist_n);
        }
        ple_conv_hist_ = ple_snaps.back();
    }
}

std::vector<uint32_t> Qwen4HybridEngine::decode_step_speculative(
    uint32_t last_tok,
    const std::vector<uint32_t>& context_tokens,
    int n_draft_max,
    int cpu_threads)
{
    (void)context_tokens;
    if (!has_mtp_ || n_draft_max <= 0 || pos_ <= 0 || pos_ + n_draft_max + 2 >= max_seq_len_) {
        uint32_t nxt = forward_token(last_tok, true, cpu_threads);
        return {nxt};
    }

    const int K = std::min(n_draft_max, 3);
    const int base_pos = pos_;
    const uint32_t base_pt1 = prev_tok1_;

    poll_expert_swaps(/*wait=*/false);
    auto t_draft0 = std::chrono::steady_clock::now();
    // 1. Autoregressively draft K tokens using blk.40 MTP
    std::vector<uint32_t> toks;
    toks.reserve(static_cast<size_t>(K + 1));
    toks.push_back(last_tok);

    uint32_t cur_in = last_tok;
    for (int k = 0; k < K; ++k) {
        const float* h_in = (k == 0) ? d_last_trunk_R_ : d_R_mtp_;
        uint32_t dt = mtp_forward_one(cur_in, h_in, base_pos + k, true, cpu_threads);
        toks.push_back(dt);
        cur_in = dt;
    }

    // 2. Verify all T = K + 1 tokens in ONE batched trunk pass!
    std::vector<uint32_t> pred_toks;
    std::vector<std::vector<float>> ple_snaps;
    auto t_verify0 = std::chrono::steady_clock::now();
    stats_.ms_draft += std::chrono::duration<double, std::milli>(t_verify0 - t_draft0).count();
    poll_expert_swaps(/*wait=*/false);
    verify_tokens_batch(toks, pred_toks, ple_snaps, cpu_threads);
    stats_.ms_verify += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_verify0).count();

    // 3. Exact greedy acceptance check
    std::vector<uint32_t> out;
    out.reserve(static_cast<size_t>(K + 1));
    out.push_back(pred_toks[0]);
    int n_acc = 1;
    for (int k = 0; k < K; ++k) {
        if (out.back() == 248046 || out.back() == 248044) break; // end of reply: leave the state exactly there, so the next turn can resume it
        if (toks[static_cast<size_t>(k + 1)] == pred_toks[static_cast<size_t>(k)]) {
            out.push_back(pred_toks[static_cast<size_t>(k + 1)]);
            n_acc++;
        } else {
            break;
        }
    }

    // 4. Zero-replay in-VRAM GDN rollback if partial acceptance (0.28 ms D2D!)
    auto st = static_cast<cudaStream_t>(stream_);
    const int T = K + 1;
    if (n_acc < T) {
        const int snap_idx = n_acc - 1;
        const size_t conv_bytes = static_cast<size_t>((kSsmConvK - 1) * kSsmConvC) * sizeof(float);
        const size_t ssm_bytes  = static_cast<size_t>(kSsmHv * kSsmState * kSsmState) * sizeof(float);
        for (size_t gi = 0; gi < d_gdn_conv_.size(); ++gi) {
            cudaMemcpyAsync(d_gdn_conv_[gi], d_gdn_conv_snap_[snap_idx][gi], conv_bytes, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_gdn_ssm_[gi],  d_gdn_ssm_snap_[snap_idx][gi],  ssm_bytes,  cudaMemcpyDeviceToDevice, st);
        }
        ple_conv_hist_ = ple_snaps[static_cast<size_t>(snap_idx)];
    }

    // 5. Commit accepted position, PLE token history, and trunk hidden state for next MTP draft
    pos_ = base_pos + n_acc;
    if (n_acc == 1) {
        prev_tok2_ = base_pt1;
        prev_tok1_ = toks[0];
    } else {
        prev_tok2_ = toks[static_cast<size_t>(n_acc - 2)];
        prev_tok1_ = toks[static_cast<size_t>(n_acc - 1)];
    }
    // The accepted drafts' MTP entries were made from drafted states, or not at all for the last one: redo them from the trunk's
    mtp_store_kv(toks.data() + 1, n_acc - 1, base_pos + 1, d_pf_R_, d_pf_R_ + kHcDim);
    cudaMemcpyAsync(d_last_trunk_R_, d_pf_R_ + static_cast<size_t>(n_acc - 1) * kHcDim,
                    kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    cudaStreamSynchronize(st);

    stats_.mtp_drafted += static_cast<uint64_t>(K);
    stats_.mtp_accepted += static_cast<uint64_t>(n_acc - 1);
    stats_.mtp_verify_steps++;
    decay_decode_heat();
    schedule_expert_swaps(kSwapsPerStep);
    return out;
}

bool Qwen4HybridEngine::ensure_prefill_buffers(int max_b) {
    if (pf_max_b_ >= max_b) return true;
    destroy_verify_graphs(); // they capture the d_pf_* pointers replaced below
    // Max linear input width is kHcDim = 8192 (not 12288)
    if (!bgemm_.init(26ULL * 1024ULL * 1024ULL, static_cast<size_t>(max_b) * 8192ULL)) return false;

    const size_t B = static_cast<size_t>(max_b);
    d_pf_R_         = dev_alloc<float>(B * kHcDim, all_dev_allocs_);
    d_pf_xn_        = dev_alloc<float>(B * kHcDim, all_dev_allocs_);
    d_pf_di_        = dev_alloc<float>(B * (kHcLr + kHc), all_dev_allocs_);
    d_pf_lo_        = dev_alloc<float>(B * kHcLr, all_dev_allocs_);
    d_pf_gate_hc_   = dev_alloc<float>(B * kHcDim, all_dev_allocs_);
    d_pf_mixed_     = dev_alloc<float>(B * kEmbd, all_dev_allocs_);
    d_pf_block_out_ = dev_alloc<float>(B * kEmbd, all_dev_allocs_);
    d_pf_qkvz_      = dev_alloc<float>(B * 12288, all_dev_allocs_);
    d_pf_ba_        = dev_alloc<float>(B * 64, all_dev_allocs_);
    d_pf_ff_g_      = dev_alloc<float>(B * 512, all_dev_allocs_);
    d_pf_ff_u_      = dev_alloc<float>(B * 512, all_dev_allocs_);
    d_pf_gu_tmp_    = dev_alloc<float>(B * 1024, all_dev_allocs_);
    d_pf_router_    = dev_alloc<float>(B * 256, all_dev_allocs_);
    d_pf_exp_x_     = dev_alloc<float>(B * kEmbd, all_dev_allocs_);
    d_pf_exp_y_     = dev_alloc<float>(B * kEmbd, all_dev_allocs_);
    d_pf_idx_       = dev_alloc<int>(B * 8, all_dev_allocs_);
    d_pf_wts_       = dev_alloc<float>(B * 8, all_dev_allocs_);

    // Zero-cost memory aliasing across disjoint pipeline stages (saves ~250 MiB at B=2048!)
    d_pf_shexp_out_ = d_pf_exp_x_;                 // [B, 2048] (used before MoE gather)
    d_pf_qg_        = d_pf_gate_hc_;               // [B, 8192] (QSA only, after pf_gr_read)
    d_pf_h_gdn_     = d_pf_gate_hc_;               // [B, 8192] (GDN only, after pf_gr_read)
    d_pf_o_gdn_     = d_pf_xn_;                    // [B, 4096] (GDN only, after pf_gr_read)
    d_pf_attn_      = d_pf_xn_;                    // [B, 4096] (QSA only, after pf_gr_read)
    d_pf_k_         = d_pf_qkvz_;                  // [B, 512]  (QSA only)
    d_pf_v_         = d_pf_qkvz_ + B * 512;        // [B, 512]  (QSA only)

    // 4-slot VRAM staging ring (8 MiB) + one-directional events for WDDM-safe async PCIe DMA overlap!
    pf_cold_w_bytes_ = 2ULL * 1024ULL * 1024ULL;
    for (int i = 0; i < 4; ++i) {
        d_pf_cold_w_[i] = dev_alloc<uint8_t>(pf_cold_w_bytes_, all_dev_allocs_);
        if (!ev_pf_loaded_[i]) { cudaEvent_t ev = nullptr; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); ev_pf_loaded_[i] = ev; }
        if (!ev_pf_free_[i])   { cudaEvent_t ev = nullptr; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); ev_pf_free_[i]   = ev; }
    }
    for (int i = 0; i < 16; ++i) {
        if (!ev_pin_done_[i])  { cudaEvent_t ev = nullptr; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); ev_pin_done_[i]  = ev; }
    }
    if (!h_pf_layer_pin_) {
        for (size_t try_slots : {224ULL, 128ULL, 64ULL, 32ULL, 8ULL}) {
            if (cudaHostAlloc(&h_pf_layer_pin_, try_slots * pf_cold_w_bytes_, cudaHostAllocWriteCombined) == cudaSuccess) {
                pf_layer_pin_slots_ = try_slots;
                break;
            }
        }
    }

    pf_max_b_ = max_b;
    return (d_pf_R_ != nullptr && d_pf_cold_w_[3] != nullptr && h_pf_layer_pin_ != nullptr);
}

uint32_t Qwen4HybridEngine::prefill_tokens_batched(
    const std::vector<uint32_t>& tokens,
    bool compute_last_logits,
    int chunk_size,
    int cpu_threads)
{
    if (tokens.empty()) return 0;
    poll_expert_swaps(/*wait=*/true); // prefill reuses the staging buffer and rewrites the hot set

    // -----------------------------------------------------------------------
    // Layer-by-Layer Prefill Fast Path (N > kLayerPrefillMinTokens):
    // Streams every cold expert ONCE across the ENTIRE prompt (~14 GB total instead of 42+ GB!),
    // uses a compact temporary BF16 residual stream (162 MiB at 10K) freed right after prefill!
    // -----------------------------------------------------------------------
    if (tokens.size() > kLayerPrefillMinTokens) {
        constexpr int kSub = 1024;
        const size_t N = tokens.size();
        if (ensure_prefill_buffers(kSub)) {
            uint16_t* d_R_full       = nullptr; // [N, 8192] BF16
            float*    d_mixed_full   = nullptr; // [N, 2048] FP32
            float*    d_ffn_out_full = nullptr; // [N, 2048] FP32
            float*    d_di_full      = nullptr; // [N, 260]  FP32
            int*      d_idx_full     = nullptr; // [N * 8]
            float*    d_wts_full     = nullptr; // [N * 8]
            uint16_t* d_lw_fp16      = nullptr; // 90 MiB temporary per-layer dequant-once FP16 dense weights

            // Total max FP16 dense weights for one layer:
            // 4x HC (4 * 2.13M = 8.52M) + GDN (12288*2048 + 2048*4096 = 33.55M) + ShExp+Router (3.67M) = ~45.8M elems = 87.4 MiB
            constexpr size_t kLayerWMaxElems = 47ULL * 1024ULL * 1024ULL;
            bool ok_alloc =
                cudaMalloc(&d_R_full,       N * kHcDim * sizeof(uint16_t)) == cudaSuccess &&
                cudaMalloc(&d_mixed_full,   N * kEmbd  * sizeof(float))    == cudaSuccess &&
                cudaMalloc(&d_ffn_out_full, N * kEmbd  * sizeof(float))    == cudaSuccess &&
                cudaMalloc(&d_di_full,      N * (kHcLr + kHc) * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_idx_full,     N * 8 * sizeof(int))           == cudaSuccess &&
                cudaMalloc(&d_wts_full,     N * 8 * sizeof(float))         == cudaSuccess &&
                cudaMalloc(&d_lw_fp16,      kLayerWMaxElems * sizeof(uint16_t)) == cudaSuccess;

            if (ok_alloc) {
                auto st = static_cast<cudaStream_t>(stream_);
                const int n_layers = static_cast<int>(dlayers_.size());
                const int base_pos_all = pos_;
                double ms_pf_ple = 0.0, ms_pf_qsa = 0.0, ms_pf_gdn = 0.0, ms_pf_moe = 0.0;

                auto pf_gr_read_fp16 = [&](const DevTensor& wn, const uint16_t* wdi_16, const uint16_t* wup_16, int B) {
                    cuda_rms_norm_prefill(d_pf_R_, static_cast<const float*>(wn.ptr), d_pf_xn_, B, kHc, kEmbd, kRmsEps, stream_);
                    const int di_stride = kHcLr + kHc;
                    bgemm_.gemm_fp16_w(wdi_16, di_stride, kHcDim, d_pf_xn_, d_pf_di_, B, stream_, false);
                    cuda_silu_scale_strided(d_pf_di_, B, di_stride, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
                    cudaMemcpy2DAsync(d_pf_lo_, kHcLr * sizeof(float), d_pf_di_, di_stride * sizeof(float),
                                      kHcLr * sizeof(float), B, cudaMemcpyDeviceToDevice, st);
                    bgemm_.gemm_fp16_w(wup_16, kHcDim, kHcLr, d_pf_lo_, d_pf_gate_hc_, B, stream_, false);
                    cuda_hc_gate_mean_prefill(d_pf_xn_, d_pf_gate_hc_, d_pf_mixed_, B, kHc, kEmbd, stream_);
                };

                // 1. Embed all N tokens in sub-chunks -> store into d_R_full (BF16)
                std::vector<float> h_emb_sub;
                alignas(64) float row_e[kEmbd];
                for (size_t off = 0; off < N; off += kSub) {
                    const int B = static_cast<int>(std::min<size_t>(kSub, N - off));
                    h_emb_sub.resize(static_cast<size_t>(B) * kHcDim);
                    for (int t = 0; t < B; ++t) {
                        dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), tokens[off + t], kEmbd, row_e);
                        for (int c = 0; c < kHc; ++c) {
                            std::memcpy(h_emb_sub.data() + (static_cast<size_t>(t) * kHc + c) * kEmbd, row_e, kEmbd * sizeof(float));
                        }
                    }
                    cudaMemcpyAsync(d_pf_R_, h_emb_sub.data(), h_emb_sub.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                    cuda_f32_to_bf16(d_pf_R_, d_R_full + off * kHcDim, static_cast<size_t>(B) * kHcDim, stream_);
                }

                // Pinned: a pageable destination would block the host on every sub-chunk instead of leaving it free to pack experts.
                if (router_all_cap_ < N) {
                    if (h_router_all_pin_) cudaFreeHost(h_router_all_pin_);
                    h_router_all_pin_ = nullptr;
                    router_all_cap_ = 0;
                    if (cudaHostAlloc(&h_router_all_pin_, N * 256 * sizeof(float), cudaHostAllocDefault) == cudaSuccess) router_all_cap_ = N;
                }
                std::vector<float> h_router_fallback(h_router_all_pin_ ? 0 : N * 256);
                float* const h_router_all = h_router_all_pin_ ? h_router_all_pin_ : h_router_fallback.data();
                std::vector<int>   h_all_idx;
                std::vector<float> h_all_wts;
                h_all_idx.reserve(N * 8);
                h_all_wts.reserve(N * 8);
                std::vector<int>   tok_eids(N * 8);
                std::vector<float> tok_ws(N * 8);

                // Persistent ring state across all 40 layers (eliminates per-batch & per-layer copy_stream_ syncs!)
                auto cst = static_cast<cudaStream_t>(copy_stream_);
                bool slot_used[4] = {false, false, false, false};
                bool pin_group_used[16] = {};
                constexpr size_t kMicro = 16;
                const size_t n_pin_groups = std::min<size_t>(16ULL, std::max<size_t>(1ULL, pf_layer_pin_slots_ / kMicro));
                size_t pin_group_cursor = 0;
                size_t vram_slot_cursor = 0;

                // 2. Process ONE LAYER AT A TIME across ALL N tokens!
                for (int l = 0; l < n_layers; ++l) {
                    // Layer-1 PLE: deduped QD=64 IOCP batch read + 8-thread dequant + 100% GPU norm/gate/conv1d!
                    if (l == 1 && d_ple_key_.ptr && d_ple_val_.ptr && d_ple_nk_.ptr && d_ple_conv_.ptr && model_.ple().ple_tensor()) {
                        auto tp0 = std::chrono::steady_clock::now();
                        uint32_t pt1 = prev_tok1_, pt2 = prev_tok2_;
                        std::vector<uint32_t> all_row_ids(N * 16);
                        for (size_t t = 0; t < N; ++t) {
                            uint32_t tid_t = tokens[t];
                            ple_row_ids(tid_t, pt1, pt2, all_row_ids.data() + t * 16);
                            pt2 = pt1; pt1 = tid_t;
                        }

                        // Sort & deduplicate all N*16 row IDs -> single QD=64 IOCP batch read in ascending LBA order!
                        std::vector<uint32_t> uniq_ids = all_row_ids;
                        std::sort(uniq_ids.begin(), uniq_ids.end());
                        uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());

                        std::vector<uint8_t> uniq_raw, uniq_ok;
                        model_.ple().read_token_rows_batch(uniq_ids, uniq_raw, uniq_ok);
                        const size_t rbytes = static_cast<size_t>(model_.ple().row_bytes());

                        // Parallel 8-thread IQ4_NL dequantization into h_ple_emb [N, 2048]
                        std::vector<float> h_ple_emb(N * kEmbd, 0.0f);
                        cpu_parallel_items(8, [&](int tid, int) {
                            size_t t0 = (N * static_cast<size_t>(tid)) / 8ULL;
                            size_t t1 = (N * static_cast<size_t>(tid + 1)) / 8ULL;
                            for (size_t t = t0; t < t1; ++t) {
                                float* emb_t = h_ple_emb.data() + t * kEmbd;
                                for (int h = 0; h < 16; ++h) {
                                    uint32_t rid = all_row_ids[t * 16 + h];
                                    auto it = std::lower_bound(uniq_ids.begin(), uniq_ids.end(), rid);
                                    size_t ui = static_cast<size_t>(it - uniq_ids.begin());
                                    if (ui < uniq_ok.size() && uniq_ok[ui]) {
                                        dequantize_row(GgmlType::IQ4_NL, uniq_raw.data() + ui * rbytes, 0, 128, emb_t + h * 128);
                                    }
                                }
                            }
                        });

                        // Pre-dequantize ple_key [8192, 2048] & ple_val [2048, 2048] ONCE into d_lw_fp16 (40 MiB)
                        uint16_t* w_ple_k = d_lw_fp16;
                        uint16_t* w_ple_v = d_lw_fp16 + static_cast<size_t>(kHcDim) * kEmbd;
                        bgemm_.dequant_to_fp16(d_ple_key_.type, d_ple_key_.ptr, 0, kHcDim, kEmbd, w_ple_k, stream_);
                        bgemm_.dequant_to_fp16(d_ple_val_.type, d_ple_val_.ptr, 0, kEmbd,  kEmbd, w_ple_v, stream_);

                        // Upload 96 KiB conv1d history once, run 100% of PLE projections + norm + gate + conv1d on GPU!
                        cudaMemcpyAsync(d_ple_hist_, ple_conv_hist_.data(), ple_conv_hist_.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                        for (size_t off = 0; off < N; off += kSub) {
                            const int B = static_cast<int>(std::min<size_t>(kSub, N - off));
                            cuda_bf16_to_f32(d_R_full + off * kHcDim, d_pf_R_, static_cast<size_t>(B) * kHcDim, stream_);
                            cudaMemcpyAsync(d_pf_mixed_, h_ple_emb.data() + off * kEmbd, static_cast<size_t>(B) * kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
                            bgemm_.gemm_fp16_w(w_ple_k, kHcDim, kEmbd, d_pf_mixed_, d_pf_xn_,        B, stream_, false);
                            bgemm_.gemm_fp16_w(w_ple_v, kEmbd,  kEmbd, d_pf_mixed_, d_pf_block_out_, B, stream_, true);
                            cuda_ple_gate_norm_prefill(
                                d_pf_R_, d_pf_xn_, d_pf_block_out_,
                                static_cast<const float*>(d_ple_nk_.ptr),
                                static_cast<const float*>(d_ple_nq_.ptr),
                                static_cast<const float*>(d_ple_nc_.ptr),
                                d_pf_gate_hc_, d_pf_qkvz_,
                                B, kHc, kEmbd, kRmsEps, stream_);
                            cuda_ple_conv1d_add_prefill(
                                d_pf_R_, d_pf_gate_hc_, d_pf_qkvz_,
                                static_cast<const uint16_t*>(d_ple_conv_.ptr),
                                d_ple_hist_, B, kHcDim, kPleDil, stream_);
                            cuda_f32_to_bf16(d_pf_R_, d_R_full + off * kHcDim, static_cast<size_t>(B) * kHcDim, stream_);
                        }
                        cudaMemcpyAsync(ple_conv_hist_.data(), d_ple_hist_, ple_conv_hist_.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
                        cudaStreamSynchronize(st);
                        ms_pf_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                    }

                    const auto& dl = dlayers_[static_cast<size_t>(l)];
                    auto ta0 = std::chrono::steady_clock::now();

                    // Dequantize ALL dense weights of layer l ONCE into d_lw_fp16 (reused across all 11 sub-chunks!)
                    size_t lw_off = 0;
                    auto deq_lw = [&](const DevTensor& dt, int nr, int nc) -> uint16_t* {
                        uint16_t* ptr = d_lw_fp16 + lw_off;
                        bgemm_.dequant_to_fp16(dt.type, dt.ptr, 0, nr, nc, ptr, stream_);
                        lw_off += static_cast<size_t>(nr) * static_cast<size_t>(nc);
                        return ptr;
                    };
                    const int di_stride = kHcLr + kHc;
                    uint16_t* w_hc_attn_di = deq_lw(dl.hc_attn_di, di_stride, kHcDim);
                    uint16_t* w_hc_attn_up = deq_lw(dl.hc_attn_up, kHcDim, kHcLr);
                    uint16_t* w_hc_ffn_di  = deq_lw(dl.hc_ffn_di,  di_stride, kHcDim);
                    uint16_t* w_hc_ffn_up  = deq_lw(dl.hc_ffn_up,  kHcDim, kHcLr);
                    uint16_t* w_router     = deq_lw(dl.ffn_gate_inp,   256, kEmbd);
                    uint16_t* w_sh_g       = deq_lw(dl.ffn_gate_shexp, 512, kEmbd);
                    uint16_t* w_sh_u       = deq_lw(dl.ffn_up_shexp,   512, kEmbd);
                    uint16_t* w_sh_d       = deq_lw(dl.ffn_down_shexp, kEmbd, 512);

                    uint16_t *w_q = nullptr, *w_k = nullptr, *w_v = nullptr, *w_o = nullptr;
                    uint16_t *w_qkvz = nullptr, *w_ba = nullptr, *w_ssm_out = nullptr;
                    if (dl.is_full_attn) {
                        w_q = deq_lw(dl.attn_q,      kHeadQ * kHeadDim * 2, kEmbd);
                        w_k = deq_lw(dl.attn_k,      kHeadKv * kHeadDim,    kEmbd);
                        w_v = deq_lw(dl.attn_v,      kHeadKv * kHeadDim,    kEmbd);
                        w_o = deq_lw(dl.attn_output, kEmbd, kHeadQ * kHeadDim);
                    } else {
                        w_qkvz    = deq_lw(dl.attn_qkv_gate,  12288, kEmbd);
                        w_ba      = deq_lw(dl.ssm_beta_alpha, 64,    kEmbd);
                        w_ssm_out = deq_lw(dl.ssm_out,        kEmbd, kSsmHv * kSsmState);
                    }

                    // A. Attn/GDN + FFN Router + Shared Expert across all N tokens in sub-chunks of kSub
                    for (size_t off = 0; off < N; off += kSub) {
                        const int B = static_cast<int>(std::min<size_t>(kSub, N - off));
                        const int base_pos = base_pos_all + static_cast<int>(off);
                        cuda_bf16_to_f32(d_R_full + off * kHcDim, d_pf_R_, static_cast<size_t>(B) * kHcDim, stream_);

                        pf_gr_read_fp16(dl.hc_attn_norm, w_hc_attn_di, w_hc_attn_up, B);
                        if (dl.is_full_attn) {
                            const int qi = layer_to_qsa_[static_cast<size_t>(l)];
                            bgemm_.gemm_fp16_w(w_q, kHeadQ * kHeadDim * 2, kEmbd, d_pf_mixed_, d_pf_qg_, B, stream_, false);
                            bgemm_.gemm_fp16_w(w_k, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_k_,  B, stream_, true);
                            bgemm_.gemm_fp16_w(w_v, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_v_,  B, stream_, true);
                            cuda_qsa_prefill_chunk(
                                d_pf_qg_, d_pf_k_, d_pf_v_,
                                static_cast<const float*>(dl.attn_q_norm.ptr),
                                static_cast<const float*>(dl.attn_k_norm.ptr),
                                d_qsa_k_[static_cast<size_t>(qi)], d_qsa_v_[static_cast<size_t>(qi)],
                                d_pf_attn_, base_pos, B, kHeadQ, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_, bgemm_.cublas_handle());
                            bgemm_.gemm_fp16_w(w_o, kEmbd, kHeadQ * kHeadDim, d_pf_attn_, d_pf_block_out_, B, stream_, false);
                        } else {
                            const int gi = layer_to_gdn_[static_cast<size_t>(l)];
                            bgemm_.gemm_fp16_w(w_qkvz, 12288, kEmbd, d_pf_mixed_, d_pf_qkvz_, B, stream_, false);
                            bgemm_.gemm_fp16_w(w_ba,   64,    kEmbd, d_pf_mixed_, d_pf_ba_,   B, stream_, true);
                            cuda_gdn_prefill_chunk(
                                d_gdn_conv_[static_cast<size_t>(gi)], d_gdn_ssm_[static_cast<size_t>(gi)],
                                d_pf_qkvz_, d_pf_ba_,
                                static_cast<const float*>(dl.ssm_conv1d.ptr),
                                static_cast<const float*>(dl.ssm_a.ptr),
                                static_cast<const float*>(dl.ssm_dt_bias.ptr),
                                static_cast<const float*>(dl.ssm_norm.ptr),
                                d_pf_h_gdn_, d_pf_o_gdn_,
                                B, kSsmConvC, kSsmConvK, kSsmHk, kSsmHv, kSsmState, kRmsEps, stream_, nullptr);
                            bgemm_.gemm_fp16_w(w_ssm_out, kEmbd, kSsmHv * kSsmState, d_pf_o_gdn_, d_pf_block_out_, B, stream_, false);
                        }
                        cuda_gr_write_prefill(d_pf_R_, d_pf_block_out_, d_pf_di_, B, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);
                        cuda_f32_to_bf16(d_pf_R_, d_R_full + off * kHcDim, static_cast<size_t>(B) * kHcDim, stream_);

                        // FFN Read + Router + Shared Expert (all pre-dequantized FP16 weights!)
                        pf_gr_read_fp16(dl.hc_ffn_norm, w_hc_ffn_di, w_hc_ffn_up, B);
                        cudaMemcpyAsync(d_di_full + off * (kHcLr + kHc), d_pf_di_, static_cast<size_t>(B) * (kHcLr + kHc) * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(d_mixed_full + off * kEmbd, d_pf_mixed_, static_cast<size_t>(B) * kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, st);

                        bgemm_.gemm_fp16_w(w_router, 256, kEmbd, d_pf_mixed_, d_pf_router_, B, stream_, false);
                        cudaMemcpyAsync(h_router_all + off * 256, d_pf_router_, static_cast<size_t>(B) * 256 * sizeof(float), cudaMemcpyDeviceToHost, st);

                        cudaMemsetAsync(d_pf_block_out_, 0, static_cast<size_t>(B) * kEmbd * sizeof(float), st);
                        bgemm_.gemm_fp16_w(w_sh_g, 512, kEmbd, d_pf_mixed_, d_pf_ff_g_, B, stream_, true);
                        bgemm_.gemm_fp16_w(w_sh_u, 512, kEmbd, d_pf_mixed_, d_pf_ff_u_, B, stream_, true);
                        cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, B * 512, stream_);
                        bgemm_.gemm_fp16_w(w_sh_d, kEmbd, 512, d_pf_ff_g_, d_pf_shexp_out_, B, stream_, false);
                        cuda_vec_add_sigmoid_dot_prefill(d_pf_block_out_, d_pf_shexp_out_, d_pf_mixed_, static_cast<const float*>(dl.ffn_gate_inp_shexp.ptr), B, kEmbd, stream_);
                        cudaMemcpyAsync(d_ffn_out_full + off * kEmbd, d_pf_block_out_, static_cast<size_t>(B) * kEmbd * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                    const auto& lt = model_.layers()[static_cast<size_t>(l)];
                    const size_t g_bytes = lt.ffn_gate_exps->n_bytes / 256ULL;
                    const size_t u_bytes = lt.ffn_up_exps->n_bytes / 256ULL;
                    const size_t d_bytes = lt.ffn_down_exps->n_bytes / 256ULL;
                    const size_t g_off = 0;
                    const size_t u_off = (g_bytes + 255ULL) & ~255ULL;
                    const size_t d_off = (u_off + u_bytes + 255ULL) & ~255ULL;

                    // Pack this layer's non-resident experts into pinned memory while the GPU runs the attention half. A long
                    // prompt routes to nearly all 256 experts, so the few packed but unused ones cost only a memcpy.
                    struct PinGroup { size_t g; std::vector<int> es; };
                    auto pack_group = [&](PinGroup& pg) {
                        pg.g = pin_group_cursor++ % n_pin_groups;
                        if (pin_group_used[pg.g]) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_pin_done_[pg.g]));
                        uint8_t* base = h_pf_layer_pin_ + (pg.g * kMicro) * pf_cold_w_bytes_;
                        std::atomic<size_t> next{0};
                        cpu_parallel_items(8, [&](int, int) {
                            for (size_t i = next.fetch_add(1); i < pg.es.size(); i = next.fetch_add(1)) {
                                uint8_t* h_pin = base + i * pf_cold_w_bytes_;
                                std::memcpy(h_pin + g_off, model_.expert_slice(lt.ffn_gate_exps, pg.es[i]), g_bytes);
                                std::memcpy(h_pin + u_off, model_.expert_slice(lt.ffn_up_exps,   pg.es[i]), u_bytes);
                                std::memcpy(h_pin + d_off, model_.expert_slice(lt.ffn_down_exps, pg.es[i]), d_bytes);
                            }
                        });
                    };
                    std::vector<PinGroup> pin_groups;
                    bool packed[256] = {};
                    cudaStreamQuery(st);
                    {
                        PinGroup pg{};
                        for (int e = 0; e < 256 && pin_groups.size() < n_pin_groups; ++e) {
                            if (!hot_experts_.count((static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e))) {
                                pg.es.push_back(e);
                                packed[e] = true;
                            }
                            if (pg.es.size() == kMicro || (e == 255 && !pg.es.empty())) {
                                pack_group(pg);
                                pin_groups.push_back(std::move(pg));
                                pg = PinGroup{};
                            }
                        }
                    }
                    cudaStreamSynchronize(st);
                    auto tm0 = std::chrono::steady_clock::now();
                    if (dl.is_full_attn) ms_pf_qsa += std::chrono::duration<double, std::milli>(tm0 - ta0).count();
                    else                 ms_pf_gdn += std::chrono::duration<double, std::milli>(tm0 - ta0).count();

                    // B. Parallel 8-thread CPU top-8 softmax routing + bucketing across ALL N tokens!
                    struct TokAssign { int tok; float w; };
                    std::vector<TokAssign> buckets[256];
                    cpu_parallel_items(8, [&](int tid, int) {
                        size_t t0 = (N * static_cast<size_t>(tid)) / 8ULL;
                        size_t t1 = (N * static_cast<size_t>(tid + 1)) / 8ULL;
                        for (size_t t = t0; t < t1; ++t) {
                            const float* rl = h_router_all + t * 256;
                            std::pair<float, int> lg[256];
                            float max_l = -1e30f;
                            for (int e = 0; e < 256; ++e) { lg[e] = {rl[e], e}; if (rl[e] > max_l) max_l = rl[e]; }
                            std::partial_sort(lg, lg + 8, lg + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
                            float sw = 0.0f;
                            float pw[8];
                            for (int k = 0; k < 8; ++k) { pw[k] = std::exp(lg[k].first - max_l); sw += pw[k]; }
                            for (int k = 0; k < 8; ++k) {
                                tok_eids[t * 8 + k] = lg[k].second;
                                tok_ws[t * 8 + k]   = pw[k] / sw;
                            }
                        }
                    });
                    for (size_t t = 0; t < N; ++t) {
                        for (int k = 0; k < 8; ++k) {
                            int eid = tok_eids[t * 8 + k];
                            expert_heat_[static_cast<size_t>(l)][static_cast<size_t>(eid)] += 1;
                            buckets[eid].push_back(TokAssign{static_cast<int>(t), tok_ws[t * 8 + k]});
                        }
                    }

                    h_all_idx.clear();
                    h_all_wts.clear();
                    struct HotLaunch  { const HotExpertDev* he; int off; int cnt; };
                    struct ColdLaunch { int e; int off; int cnt; };
                    std::vector<HotLaunch>  hot_launches;
                    std::vector<ColdLaunch> cold_launches;

                    for (int e = 0; e < 256; ++e) {
                        const int cnt = static_cast<int>(buckets[e].size());
                        if (cnt == 0) continue;
                        int off_e = static_cast<int>(h_all_idx.size());
                        for (const auto& ta : buckets[e]) {
                            h_all_idx.push_back(ta.tok);
                            h_all_wts.push_back(ta.w);
                        }
                        uint32_t key = (static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e);
                        auto it = hot_experts_.find(key);
                        if (it != hot_experts_.end()) {
                            hot_launches.push_back(HotLaunch{&it->second, off_e, cnt});
                            stats_.expert_gpu_hits += static_cast<uint64_t>(cnt);
                        } else {
                            cold_launches.push_back(ColdLaunch{e, off_e, cnt});
                            stats_.expert_cpu_misses += static_cast<uint64_t>(cnt);
                        }
                    }

                    if (!h_all_idx.empty()) {
                        cudaMemcpyAsync(d_idx_full, h_all_idx.data(), h_all_idx.size() * sizeof(int),   cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(d_wts_full, h_all_wts.data(), h_all_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                    }

                    auto run_expert_slices = [&](GgmlType tg, const void* dg, GgmlType tu, const void* du, GgmlType td, const void* dd, int off_e, int cnt) {
                        for (int s0 = 0; s0 < cnt; s0 += kSub) {
                            const int sc = std::min(kSub, cnt - s0);
                            const int*   idx_ptr = d_idx_full + off_e + s0;
                            const float* wts_ptr = d_wts_full + off_e + s0;
                            cuda_gather_rows_f32(d_mixed_full, idx_ptr, d_pf_exp_x_, sc, kEmbd, stream_);
                            if (!bgemm_.gemm_gate_up_silu(tg, dg, tu, du, 512, kEmbd, d_pf_exp_x_, d_pf_ff_g_, d_pf_gu_tmp_, sc, stream_)) {
                                bgemm_.gemm_any(tg, dg, 0, 512, kEmbd, d_pf_exp_x_, d_pf_ff_g_, sc, stream_, false);
                                bgemm_.gemm_any(tu, du, 0, 512, kEmbd, d_pf_exp_x_, d_pf_ff_u_, sc, stream_, true);
                                cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, sc * 512, stream_);
                            }
                            bgemm_.gemm_any(td, dd, 0, kEmbd, 512, d_pf_ff_g_, d_pf_exp_y_, sc, stream_, false);
                            cuda_scatter_add_rows_f32(d_pf_exp_y_, idx_ptr, wts_ptr, d_ffn_out_full, sc, kEmbd, stream_);
                        }
                    };

                    // 1. Hot VRAM experts
                    for (const auto& hl : hot_launches) {
                        run_expert_slices(hl.he->t_gate, hl.he->d_gate, hl.he->t_up, hl.he->d_up, hl.he->t_down, hl.he->d_down, hl.off, hl.cnt);
                    }

                    // Plan zero-PCIe D2D hot-expert promotions for this layer BEFORE streaming cold experts!
                    // Any cold expert hotter than the coldest resident expert gets D2D-copied from d_slot (~8 us) right after compute!
                    std::unordered_map<int, uint32_t> promo_victim; // cold_eid -> resident_victim_eid
                    auto& vram_ids_l = layer_vram_experts_[static_cast<size_t>(l)];
                    if (!vram_ids_l.empty() && !cold_launches.empty()) {
                        std::vector<std::pair<uint32_t, uint32_t>> res_sorted;
                        res_sorted.reserve(vram_ids_l.size());
                        for (uint32_t eid : vram_ids_l) res_sorted.push_back({expert_heat_[static_cast<size_t>(l)][eid], eid});
                        std::sort(res_sorted.begin(), res_sorted.end()); // coldest resident first

                        std::vector<std::pair<uint32_t, int>> cold_sorted;
                        cold_sorted.reserve(cold_launches.size());
                        for (const auto& cl : cold_launches) cold_sorted.push_back({expert_heat_[static_cast<size_t>(l)][static_cast<size_t>(cl.e)], cl.e});
                        std::sort(cold_sorted.begin(), cold_sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

                        size_t n_swaps = std::min(res_sorted.size(), cold_sorted.size());
                        for (size_t k = 0; k < n_swaps; ++k) {
                            if (cold_sorted[k].first > res_sorted[k].first) {
                                promo_victim[cold_sorted[k].second] = res_sorted[k].second;
                            } else {
                                break;
                            }
                        }
                    }

                    // 2. Cold RAM experts -> Continuous 16-expert micro-batch ring on copy_stream_ (ZERO cudaStreamSynchronize(cst)!)
                    const size_t total_exp_bytes = d_off + d_bytes;
                    const ColdLaunch* cold_by_e[256] = {};
                    for (const auto& cl : cold_launches) cold_by_e[cl.e] = &cl;
                    const size_t n_prepacked = pin_groups.size();
                    for (const auto& cl : cold_launches) { // only if the staging buffer was too small to pre-pack everything
                        if (packed[cl.e]) continue;
                        if (pin_groups.size() == n_prepacked || pin_groups.back().es.size() == kMicro) pin_groups.push_back(PinGroup{});
                        pin_groups.back().es.push_back(cl.e);
                    }
                    for (size_t gi_pack = 0; gi_pack < pin_groups.size(); ++gi_pack) {
                        if (gi_pack >= n_prepacked) pack_group(pin_groups[gi_pack]);
                        const size_t g = pin_groups[gi_pack].g;
                        const uint8_t* h_pin_base = h_pf_layer_pin_ + (g * kMicro) * pf_cold_w_bytes_;
                        for (size_t slot_i = 0; slot_i < pin_groups[gi_pack].es.size(); ++slot_i) {
                            if (!cold_by_e[pin_groups[gi_pack].es[slot_i]]) continue;
                            const auto& cl = *cold_by_e[pin_groups[gi_pack].es[slot_i]];
                            const int s = static_cast<int>(vram_slot_cursor & 3);
                            vram_slot_cursor++;
                            const uint8_t* h_pin = h_pin_base + slot_i * pf_cold_w_bytes_;
                            uint8_t* d_slot = static_cast<uint8_t*>(d_pf_cold_w_[s]);
                            // One-directional WDDM-safe dependency: cst waits for ev_free[s], records ev_loaded[s]
                            if (slot_used[s]) {
                                cudaStreamWaitEvent(cst, static_cast<cudaEvent_t>(ev_pf_free_[s]), 0);
                            }
                            cudaMemcpyAsync(d_slot, h_pin, total_exp_bytes, cudaMemcpyHostToDevice, cst);
                            cudaEventRecord(static_cast<cudaEvent_t>(ev_pf_loaded_[s]), cst);

                            // st waits for ev_loaded[s], computes, optionally D2D-promotes (~8 us, ZERO PCIe!), records ev_free[s]
                            cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_pf_loaded_[s]), 0);
                            run_expert_slices(lt.ffn_gate_exps->type, d_slot + g_off,
                                              lt.ffn_up_exps->type,   d_slot + u_off,
                                              lt.ffn_down_exps->type, d_slot + d_off,
                                              cl.off, cl.cnt);
                            auto pit = promo_victim.find(cl.e);
                            if (pit != promo_victim.end()) {
                                uint32_t old_eid = pit->second;
                                uint32_t old_key = (static_cast<uint32_t>(l) << 16) | old_eid;
                                auto hit = hot_experts_.find(old_key);
                                if (hit != hot_experts_.end()) {
                                    HotExpertDev he = hit->second;
                                    hot_experts_.erase(hit);
                                    cudaMemcpyAsync(he.d_gate, d_slot + g_off, g_bytes, cudaMemcpyDeviceToDevice, st);
                                    cudaMemcpyAsync(he.d_up,   d_slot + u_off, u_bytes, cudaMemcpyDeviceToDevice, st);
                                    cudaMemcpyAsync(he.d_down, d_slot + d_off, d_bytes, cudaMemcpyDeviceToDevice, st);
                                    he.expert_id = cl.e;
                                    hot_experts_[(static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(cl.e)] = he;
                                    for (auto& ve : vram_ids_l) {
                                        if (ve == old_eid) { ve = static_cast<uint32_t>(cl.e); break; }
                                    }
                                }
                            }
                            cudaEventRecord(static_cast<cudaEvent_t>(ev_pf_free_[s]), st);
                            slot_used[s] = true;
                        }
                        cudaEventRecord(static_cast<cudaEvent_t>(ev_pin_done_[g]), cst);
                        pin_group_used[g] = true;
                        cudaStreamQuery(cst);
                        cudaStreamQuery(st);
                    }

                    // C. FFN Residual Write across all N tokens
                    for (size_t off = 0; off < N; off += kSub) {
                        const int B = static_cast<int>(std::min<size_t>(kSub, N - off));
                        cuda_bf16_to_f32(d_R_full + off * kHcDim, d_pf_R_, static_cast<size_t>(B) * kHcDim, stream_);
                        cuda_gr_write_prefill(d_pf_R_, d_ffn_out_full + off * kEmbd, d_di_full + off * (kHcLr + kHc), B, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);
                        cuda_f32_to_bf16(d_pf_R_, d_R_full + off * kHcDim, static_cast<size_t>(B) * kHcDim, stream_);
                    }
                    ms_pf_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                }
                cudaStreamSynchronize(cst);

                // 3. Advance state, extract last token's hidden state, compute logits, free temporary VRAM!
                if (N >= 2) { prev_tok2_ = tokens[N - 2]; prev_tok1_ = tokens[N - 1]; }
                else        { prev_tok2_ = prev_tok1_;    prev_tok1_ = tokens[0]; }
                pos_ += static_cast<int>(N);
                if (has_mtp_) {
                    for (size_t off = 0; off < N; off += kSub) {
                        const int B = static_cast<int>(std::min<size_t>(kSub, N - off));
                        cuda_bf16_to_f32(d_R_full + off * kHcDim, d_pf_R_, static_cast<size_t>(B) * kHcDim, stream_);
                        mtp_store_kv(tokens.data() + off, B, base_pos_all + static_cast<int>(off), d_last_trunk_R_, d_pf_R_);
                        cudaMemcpyAsync(d_last_trunk_R_, d_pf_R_ + static_cast<size_t>(B - 1) * kHcDim, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                }

                uint32_t next_tok = 0;
                if (compute_last_logits) {
                    cuda_bf16_to_f32(d_R_full + (N - 1) * kHcDim, d_R_, kHcDim, stream_);
                    gpu_gr_read(d_out_hc_norm_, d_out_hc_down_, d_out_hc_up_, false);
                    cuda_gemv_any(d_lm_head_.type, d_lm_head_.ptr, 0, 248320, kEmbd, d_mixed_, d_logits_, stream_);
                    cuda_argmax_f32(d_logits_, 248320, d_argmax_, stream_);
                    cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    next_tok = *h_argmax_pin_;
                } else {
                    cudaStreamSynchronize(st);
                }

                cudaFree(d_R_full);
                cudaFree(d_mixed_full);
                cudaFree(d_ffn_out_full);
                cudaFree(d_di_full);
                cudaFree(d_idx_full);
                cudaFree(d_wts_full);
                cudaFree(d_lw_fp16);

                // Save updated expert routing frequency profile for instant warm boot seeding!
                save_expert_profile_file(kExpertProfileFile, expert_heat_);

                // Hot experts were already D2D-promoted for FREE during the layer loop (ZERO post-prefill PCIe stall!)
                std::printf("  [prefill layer-by-layer] n=%zu | PLE=%.1f ms | QSA(10L)=%.1f ms | GDN(30L)=%.1f ms | MoE(Hot+Cold)=%.1f ms\n",
                            N, ms_pf_ple, ms_pf_qsa, ms_pf_gdn, ms_pf_moe);
                std::fflush(stdout);
                return next_tok;
            }
            if (d_R_full) cudaFree(d_R_full);
            if (d_mixed_full) cudaFree(d_mixed_full);
            if (d_ffn_out_full) cudaFree(d_ffn_out_full);
            if (d_di_full) cudaFree(d_di_full);
            if (d_idx_full) cudaFree(d_idx_full);
            if (d_wts_full) cudaFree(d_wts_full);
            if (d_lw_fp16) cudaFree(d_lw_fp16);
        }
    }

    if (tokens.size() <= 4 || !ensure_prefill_buffers(chunk_size)) {
        uint32_t nxt = 0;
        for (size_t i = 0; i < tokens.size(); ++i) {
            nxt = forward_token(tokens[i], compute_last_logits && (i + 1 == tokens.size()), cpu_threads);
        }
        return nxt;
    }

    auto st = static_cast<cudaStream_t>(stream_);
    const int n_layers = static_cast<int>(dlayers_.size());
    double ms_pf_ple = 0.0, ms_pf_attn = 0.0, ms_pf_moe = 0.0;

    auto pf_gr_read = [&](const DevTensor& wn, const DevTensor& wdi, const DevTensor& wup, int B) {
        cuda_rms_norm_prefill(d_pf_R_, static_cast<const float*>(wn.ptr), d_pf_xn_, B, kHc, kEmbd, kRmsEps, stream_);
        const int di_stride = kHcLr + kHc;
        bgemm_.gemm_any(wdi.type, wdi.ptr, 0, di_stride, kHcDim, d_pf_xn_, d_pf_di_, B, stream_);
        cuda_silu_scale_strided(d_pf_di_, B, di_stride, kHcLr, 1.0f / static_cast<float>(kHc), stream_);
        // Copy compact [B, kHcLr] slice into d_pf_lo_ via 2D D2D copy
        cudaMemcpy2DAsync(
            d_pf_lo_, kHcLr * sizeof(float),
            d_pf_di_, di_stride * sizeof(float),
            kHcLr * sizeof(float), static_cast<size_t>(B),
            cudaMemcpyDeviceToDevice, st);
        bgemm_.gemm_any(wup.type, wup.ptr, 0, kHcDim, kHcLr, d_pf_lo_, d_pf_gate_hc_, B, stream_);
        cuda_hc_gate_mean_prefill(d_pf_xn_, d_pf_gate_hc_, d_pf_mixed_, B, kHc, kEmbd, stream_);
    };

    // Measured on this machine: packing ahead costs little because the CPU is idle then. Larger chunks keep the GPU busier, so an
    // expert needs more tokens before streaming it pays off.
    constexpr size_t kTokensPerPrepack = 8, kMaxPrepack = 100;
    const size_t pin_half = pf_layer_pin_slots_ / 2;
    auto cst = static_cast<cudaStream_t>(copy_stream_);
    std::vector<float> h_emb_chunk;
    // Pinned staging per chunk: router logits, FFN inputs, and two CPU expert outputs (the previous layer's may still be uploading)
    const size_t chunk_cap = std::min(tokens.size(), static_cast<size_t>(chunk_size));
    if (!h_chunk_pin_ || chunk_pin_cap_ < chunk_cap) {
        if (h_chunk_pin_) cudaFreeHost(h_chunk_pin_);
        h_chunk_pin_ = nullptr;
        chunk_pin_cap_ = std::max<size_t>(chunk_cap, 1024);
        if (cudaHostAlloc(&h_chunk_pin_, chunk_pin_cap_ * (256 + 3 * kEmbd) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[ERROR] out of pinned memory for prefill\n");
            std::exit(1);
        }
    }
    float* const h_router_chunk = h_chunk_pin_;
    float* const h_mixed_chunk = h_router_chunk + chunk_pin_cap_ * 256;

    for (size_t off = 0; off < tokens.size(); off += static_cast<size_t>(chunk_size)) {
        const int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk_size), tokens.size() - off));
        const int base_pos = pos_;

        // 1. Gather embeddings for chunk [B, 4, 2048]
        h_emb_chunk.resize(static_cast<size_t>(B) * kHcDim);
        alignas(64) float row_e[kEmbd];
        for (int t = 0; t < B; ++t) {
            dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), tokens[off + t], kEmbd, row_e);
            for (int c = 0; c < kHc; ++c) {
                std::memcpy(h_emb_chunk.data() + (static_cast<size_t>(t) * kHc + c) * kEmbd, row_e, kEmbd * sizeof(float));
            }
        }
        cudaMemcpyAsync(d_pf_R_, h_emb_chunk.data(), h_emb_chunk.size() * sizeof(float), cudaMemcpyHostToDevice, st);

        for (int l = 0; l < n_layers; ++l) {
            if (l == 1 && d_ple_key_.ptr && d_ple_val_.ptr && model_.ple().ple_tensor()) {
                // Batched Layer-1 PLE: 1 GPU Tensor-Core GEMM for all B tokens + 1 sync (50x faster than per-token!)
                auto tp0 = std::chrono::steady_clock::now();
                static std::vector<float> h_ple_emb, h_ple_key, h_ple_val, h_ple_R;
                h_ple_emb.assign(static_cast<size_t>(B) * kEmbd, 0.0f);
                std::vector<uint32_t> row_ids(static_cast<size_t>(B) * 16);
                uint32_t pt1 = prev_tok1_, pt2 = prev_tok2_;
                for (int t = 0; t < B; ++t) {
                    const uint32_t tid_t = tokens[off + t];
                    ple_row_ids(tid_t, pt1, pt2, row_ids.data() + static_cast<size_t>(t) * 16);
                    pt2 = pt1; pt1 = tid_t;
                }
                // One batched, overlapped read of the distinct rows
                std::vector<uint32_t> uniq_ids = row_ids;
                std::sort(uniq_ids.begin(), uniq_ids.end());
                uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());
                std::vector<uint8_t> uniq_raw, uniq_ok;
                model_.ple().read_token_rows_batch(uniq_ids, uniq_raw, uniq_ok);
                const size_t rbytes = static_cast<size_t>(model_.ple().row_bytes());
                for (size_t i = 0; i < row_ids.size(); ++i) {
                    const size_t u = static_cast<size_t>(std::lower_bound(uniq_ids.begin(), uniq_ids.end(), row_ids[i]) - uniq_ids.begin());
                    if (uniq_ok[u]) dequantize_row(GgmlType::IQ4_NL, uniq_raw.data() + u * rbytes, 0, 128, h_ple_emb.data() + i * 128);
                }
                cudaMemcpyAsync(d_pf_mixed_, h_ple_emb.data(), h_ple_emb.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                bgemm_.gemm_any(d_ple_key_.type, d_ple_key_.ptr, 0, kHcDim, kEmbd, d_pf_mixed_, d_pf_xn_, B, stream_);
                bgemm_.gemm_any(d_ple_val_.type, d_ple_val_.ptr, 0, kEmbd,  kEmbd, d_pf_mixed_, d_pf_block_out_, B, stream_);

                h_ple_R.resize(static_cast<size_t>(B) * kHcDim);
                h_ple_key.resize(static_cast<size_t>(B) * kHcDim);
                h_ple_val.resize(static_cast<size_t>(B) * kEmbd);
                cudaMemcpyAsync(h_ple_R.data(),   d_pf_R_,         h_ple_R.size()   * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_ple_key.data(), d_pf_xn_,        h_ple_key.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_ple_val.data(), d_pf_block_out_, h_ple_val.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);

                const auto& s1 = model_.shard1();
                const float* nk = reinterpret_cast<const float*>(s1.tensor_data(*ple_nk_));
                const float* nq = reinterpret_cast<const float*>(s1.tensor_data(*ple_nq_));
                const float* nc = reinterpret_cast<const float*>(s1.tensor_data(*ple_nc_));
                const uint16_t* kw = reinterpret_cast<const uint16_t*>(s1.tensor_data(*ple_conv_));
                const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kEmbd));
                static std::vector<float> h_ple_gated, h_ple_normed;
                h_ple_gated.resize(static_cast<size_t>(B) * kHcDim);
                h_ple_normed.resize(static_cast<size_t>(B) * kHcDim);
                // Parallelize per-token RMSNorm + dot + gate across all 8 Zen 4 cores via persistent SpinPool!
                cpu_parallel_items(8, [&](int tid, int) {
                    int t0 = (B * tid) / 8;
                    int t1 = (B * (tid + 1)) / 8;
                    alignas(64) float query[kHcDim];
                    for (int t = t0; t < t1; ++t) {
                        float* Rt = h_ple_R.data() + static_cast<size_t>(t) * kHcDim;
                        float* Kt = h_ple_key.data() + static_cast<size_t>(t) * kHcDim;
                        const float* Vt = h_ple_val.data() + static_cast<size_t>(t) * kEmbd;
                        float* Gt = h_ple_gated.data() + static_cast<size_t>(t) * kHcDim;
                        float* Nt = h_ple_normed.data() + static_cast<size_t>(t) * kHcDim;
                        for (int c = 0; c < kHc; ++c) {
                            rms_norm_f32(Kt + c * kEmbd, nk + c * kEmbd, Kt + c * kEmbd, kEmbd, kRmsEps);
                            rms_norm_f32(Rt + c * kEmbd, nq + c * kEmbd, query + c * kEmbd, kEmbd, kRmsEps);
                            float s = 0.0f;
                            for (int d = 0; d < kEmbd; ++d) s += Kt[c * kEmbd + d] * query[c * kEmbd + d];
                            s *= inv_sqrt_d;
                            float g = sigmoid_h((s >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::fabs(s), 1e-6f)));
                            for (int d = 0; d < kEmbd; ++d) Gt[c * kEmbd + d] = Vt[d] * g;
                            rms_norm_f32(Gt + c * kEmbd, nc + c * kEmbd, Nt + c * kEmbd, kEmbd, kRmsEps);
                        }
                    }
                });
                // Dilated 4-tap depthwise conv1d over [history, normed[0..B-1]], split by channel
                constexpr int kTaps = kPleConvK;
                const auto normed_at = [&](int t) { // t < 0 reads the carried history
                    return t >= 0 ? h_ple_normed.data() + static_cast<size_t>(t) * kHcDim : ple_conv_hist_.data() + static_cast<size_t>(t + kPleHist) * kHcDim;
                };
                cpu_parallel_items(8, [&](int tid, int) {
                    const int i0 = kHcDim / 8 * tid, i1 = i0 + kHcDim / 8;
                    alignas(64) float w[kTaps][kHcDim / 8];
                    for (int i = i0; i < i1; ++i) for (int k = 0; k < kTaps; ++k) w[k][i - i0] = f16_h_to_f32(kw[i * kTaps + k]);
                    for (int t = 0; t < B; ++t) {
                        float* Rt = h_ple_R.data() + static_cast<size_t>(t) * kHcDim;
                        const float* Gt = h_ple_gated.data() + static_cast<size_t>(t) * kHcDim;
                        const float *x0 = normed_at(t - 3 * kPleDil), *x1 = normed_at(t - 2 * kPleDil), *x2 = normed_at(t - kPleDil), *x3 = normed_at(t);
                        for (int i = i0; i < i1; ++i) {
                            float acc = 0.0f;
                            acc += w[0][i - i0] * x0[i];
                            acc += w[1][i - i0] * x1[i];
                            acc += w[2][i - i0] * x2[i];
                            acc += w[3][i - i0] * x3[i];
                            Rt[i] += Gt[i] + silu_h(acc);
                        }
                    }
                });
                std::vector<float> new_hist(ple_conv_hist_.size());
                for (int k = 0; k < kPleHist; ++k) std::memcpy(new_hist.data() + static_cast<size_t>(k) * kHcDim, normed_at(B - kPleHist + k), kHcDim * sizeof(float));
                ple_conv_hist_ = std::move(new_hist);
                cudaMemcpyAsync(d_pf_R_, h_ple_R.data(), h_ple_R.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                ms_pf_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            }

            const auto& dl = dlayers_[static_cast<size_t>(l)];
            auto ta0 = std::chrono::steady_clock::now();

            // --- Attention / GDN Half (cuBLAS Tensor Cores for all linear projections!) ---
            pf_gr_read(dl.hc_attn_norm, dl.hc_attn_di, dl.hc_attn_up, B);

            if (dl.is_full_attn) {
                const int qi = layer_to_qsa_[static_cast<size_t>(l)];
                bgemm_.gemm_any(dl.attn_q.type, dl.attn_q.ptr, 0, kHeadQ * kHeadDim * 2, kEmbd, d_pf_mixed_, d_pf_qg_, B, stream_, false);
                bgemm_.gemm_any(dl.attn_k.type, dl.attn_k.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_k_,  B, stream_, true);
                bgemm_.gemm_any(dl.attn_v.type, dl.attn_v.ptr, 0, kHeadKv * kHeadDim,    kEmbd, d_pf_mixed_, d_pf_v_,  B, stream_, true);
                cuda_qsa_prefill_chunk(
                    d_pf_qg_, d_pf_k_, d_pf_v_,
                    static_cast<const float*>(dl.attn_q_norm.ptr),
                    static_cast<const float*>(dl.attn_k_norm.ptr),
                    d_qsa_k_[static_cast<size_t>(qi)], d_qsa_v_[static_cast<size_t>(qi)],
                    d_pf_attn_, base_pos, B, kHeadQ, kHeadKv, kHeadDim, kRopeDim, kRopeTheta, kRmsEps, stream_, bgemm_.cublas_handle());
                bgemm_.gemm_any(dl.attn_output.type, dl.attn_output.ptr, 0, kEmbd, kHeadQ * kHeadDim, d_pf_attn_, d_pf_block_out_, B, stream_);
            } else {
                const int gi = layer_to_gdn_[static_cast<size_t>(l)];
                bgemm_.gemm_any(dl.attn_qkv_gate.type,  dl.attn_qkv_gate.ptr,  0, 12288, kEmbd, d_pf_mixed_, d_pf_qkvz_, B, stream_, false);
                bgemm_.gemm_any(dl.ssm_beta_alpha.type, dl.ssm_beta_alpha.ptr, 0, 64,    kEmbd, d_pf_mixed_, d_pf_ba_,   B, stream_, true);
                cuda_gdn_prefill_chunk(
                    d_gdn_conv_[static_cast<size_t>(gi)], d_gdn_ssm_[static_cast<size_t>(gi)],
                    d_pf_qkvz_, d_pf_ba_,
                    static_cast<const float*>(dl.ssm_conv1d.ptr),
                    static_cast<const float*>(dl.ssm_a.ptr),
                    static_cast<const float*>(dl.ssm_dt_bias.ptr),
                    static_cast<const float*>(dl.ssm_norm.ptr),
                    d_pf_h_gdn_, d_pf_o_gdn_,
                    B, kSsmConvC, kSsmConvK, kSsmHk, kSsmHv, kSsmState, kRmsEps, stream_);
                bgemm_.gemm_any(dl.ssm_out.type, dl.ssm_out.ptr, 0, kEmbd, kSsmHv * kSsmState, d_pf_o_gdn_, d_pf_block_out_, B, stream_);
            }
            cuda_gr_write_prefill(d_pf_R_, d_pf_block_out_, d_pf_di_, B, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);

            // --- FFN Half: Batched Shared Expert + Expert-Grouped Routed MoE ---
            pf_gr_read(dl.hc_ffn_norm, dl.hc_ffn_di, dl.hc_ffn_up, B);
            bgemm_.gemm_any(dl.ffn_gate_inp.type, dl.ffn_gate_inp.ptr, 0, 256, kEmbd, d_pf_mixed_, d_pf_router_, B, stream_);

            // Shared expert for all B tokens via cuBLAS Tensor Cores (reuse FP16 d_pf_mixed_ across router + gate + up!)
            cudaMemsetAsync(d_pf_block_out_, 0, static_cast<size_t>(B) * kEmbd * sizeof(float), st);
            bgemm_.gemm_any(dl.ffn_gate_shexp.type, dl.ffn_gate_shexp.ptr, 0, 512, kEmbd, d_pf_mixed_, d_pf_ff_g_, B, stream_, true);
            bgemm_.gemm_any(dl.ffn_up_shexp.type,   dl.ffn_up_shexp.ptr,   0, 512, kEmbd, d_pf_mixed_, d_pf_ff_u_, B, stream_, true);
            cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, B * 512, stream_);
            bgemm_.gemm_any(dl.ffn_down_shexp.type, dl.ffn_down_shexp.ptr, 0, kEmbd, 512, d_pf_ff_g_, d_pf_shexp_out_, B, stream_);
            cuda_vec_add_sigmoid_dot_prefill(d_pf_block_out_, d_pf_shexp_out_, d_pf_mixed_, static_cast<const float*>(dl.ffn_gate_inp_shexp.ptr), B, kEmbd, stream_);

            const auto& lt = model_.layers()[static_cast<size_t>(l)];
            const size_t g_bytes = lt.ffn_gate_exps->n_bytes / 256ULL;
            const size_t u_bytes = lt.ffn_up_exps->n_bytes / 256ULL;
            const size_t d_bytes = lt.ffn_down_exps->n_bytes / 256ULL;
            const size_t g_off = 0;
            const size_t u_off = (g_bytes + 255ULL) & ~255ULL;
            const size_t d_off = (u_off + u_bytes + 255ULL) & ~255ULL;

            // While the GPU runs the attention half, pack the non-resident experts this conversation uses most. The staging buffer
            // has one half per layer parity, because the previous layer's copies may still be reading the other half.
            float* const h_moe_accum = h_mixed_chunk + chunk_pin_cap_ * kEmbd * (1 + (static_cast<size_t>(l) & 1));
            uint8_t* const pin_base = h_pf_layer_pin_ + (static_cast<size_t>(l) & 1) * pin_half * pf_cold_w_bytes_;
            size_t n_pinned = 0;
            int pin_slot_of[256];
            std::fill(std::begin(pin_slot_of), std::end(pin_slot_of), -1);
            const auto pack_experts = [&](const std::vector<int>& ids) {
                const size_t first = n_pinned;
                std::atomic<size_t> next{0};
                cpu_parallel_items(8, [&](int, int) {
                    for (size_t i = next.fetch_add(1); i < ids.size(); i = next.fetch_add(1)) {
                        uint8_t* h_pin = pin_base + (first + i) * pf_cold_w_bytes_;
                        std::memcpy(h_pin + g_off, model_.expert_slice(lt.ffn_gate_exps, ids[i]), g_bytes);
                        std::memcpy(h_pin + u_off, model_.expert_slice(lt.ffn_up_exps,   ids[i]), u_bytes);
                        std::memcpy(h_pin + d_off, model_.expert_slice(lt.ffn_down_exps, ids[i]), d_bytes);
                    }
                });
                for (int e : ids) pin_slot_of[e] = static_cast<int>(n_pinned++);
            };
            cudaStreamQuery(st);
            if (const size_t want = std::min<size_t>({static_cast<size_t>(B) / kTokensPerPrepack, kMaxPrepack, pin_half})) {
                std::vector<std::pair<uint32_t, int>> cand;
                for (int e = 0; e < 256; ++e) {
                    if (!hot_experts_.count((static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e))) cand.push_back({expert_heat_[static_cast<size_t>(l)][static_cast<size_t>(e)], e});
                }
                const size_t k = std::min(want, cand.size());
                std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(), std::greater<>());
                std::vector<int> ids;
                for (size_t i = 0; i < k; ++i) ids.push_back(cand[i].second);
                pack_experts(ids);
            }

            cudaMemcpyAsync(h_mixed_chunk, d_pf_mixed_, static_cast<size_t>(B) * kEmbd * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_router_chunk, d_pf_router_, static_cast<size_t>(B) * 256 * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            auto tm0 = std::chrono::steady_clock::now();
            ms_pf_attn += std::chrono::duration<double, std::milli>(tm0 - ta0).count();

            // Group all B x 8 token-expert assignments by expert_id -> reads each expert weight ONCE per chunk!
            struct TokAssign { int tok; float w; };
            std::vector<TokAssign> buckets[256];
            std::vector<int> tok_e(static_cast<size_t>(B) * 8);
            std::vector<float> tok_w(static_cast<size_t>(B) * 8);
            cpu_parallel_items(8, [&](int tid, int) {
                for (int t = B * tid / 8; t < B * (tid + 1) / 8; ++t) {
                    const float* rl = h_router_chunk + static_cast<size_t>(t) * 256;
                    std::pair<float, int> lg[256];
                    float max_l = -1e30f;
                    for (int e = 0; e < 256; ++e) { lg[e] = {rl[e], e}; if (rl[e] > max_l) max_l = rl[e]; }
                    std::partial_sort(lg, lg + 8, lg + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
                    float sw = 0.0f;
                    float pw[8];
                    for (int k = 0; k < 8; ++k) { pw[k] = std::exp(lg[k].first - max_l); sw += pw[k]; }
                    for (int k = 0; k < 8; ++k) {
                        tok_e[static_cast<size_t>(t) * 8 + k] = lg[k].second;
                        tok_w[static_cast<size_t>(t) * 8 + k] = pw[k] / sw;
                    }
                }
            });
            for (size_t i = 0; i < tok_e.size(); ++i) {
                expert_heat_[static_cast<size_t>(l)][static_cast<size_t>(tok_e[i])] += 1;
                buckets[tok_e[i]].push_back(TokAssign{static_cast<int>(i / 8), tok_w[i]});
            }

            // Pack ALL active experts' token indices & weights ONCE into d_pf_idx_ / d_pf_wts_
            std::vector<int>   h_all_idx;
            std::vector<float> h_all_wts;
            h_all_idx.reserve(static_cast<size_t>(B) * 8);
            h_all_wts.reserve(static_cast<size_t>(B) * 8);

            using HotExpT = decltype(hot_experts_)::mapped_type;
            struct HotLaunch  { const HotExpT* he; int off; int cnt; };
            struct ColdLaunch { int e; int off; int cnt; };
            std::vector<HotLaunch>  hot_launches;
            std::vector<ColdLaunch> cold_launches;

            for (int e = 0; e < 256; ++e) {
                const int cnt = static_cast<int>(buckets[e].size());
                if (cnt == 0) continue;
                int off_e = static_cast<int>(h_all_idx.size());
                for (const auto& ta : buckets[e]) {
                    h_all_idx.push_back(ta.tok);
                    h_all_wts.push_back(ta.w);
                }
                uint32_t key = (static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e);
                auto it = hot_experts_.find(key);
                if (it != hot_experts_.end()) {
                    hot_launches.push_back(HotLaunch{&it->second, off_e, cnt});
                    stats_.expert_gpu_hits += static_cast<uint64_t>(cnt);
                } else {
                    cold_launches.push_back(ColdLaunch{e, off_e, cnt});
                    stats_.expert_cpu_misses += static_cast<uint64_t>(cnt);
                }
            }

            if (!h_all_idx.empty()) {
                cudaMemcpyAsync(d_pf_idx_, h_all_idx.data(), h_all_idx.size() * sizeof(int),   cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_pf_wts_, h_all_wts.data(), h_all_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st);
            }

            // 1. Hot VRAM experts -> 100% on-GPU Tensor-Core GEMM (ZERO sync, ZERO PCIe, reuse FP16 x across gate+up!)
            for (const auto& hl : hot_launches) {
                const int*   idx_ptr = d_pf_idx_ + hl.off;
                const float* wts_ptr = d_pf_wts_ + hl.off;
                cuda_gather_rows_f32(d_pf_mixed_, idx_ptr, d_pf_exp_x_, hl.cnt, kEmbd, stream_);
                bgemm_.gemm_any(hl.he->t_gate, hl.he->d_gate, 0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_g_, hl.cnt, stream_, false);
                bgemm_.gemm_any(hl.he->t_up,   hl.he->d_up,   0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_u_, hl.cnt, stream_, true);
                cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, hl.cnt * 512, stream_);
                bgemm_.gemm_any(hl.he->t_down, hl.he->d_down, 0, kEmbd, 512,   d_pf_ff_g_,  d_pf_exp_y_, hl.cnt, stream_, false);
                cuda_scatter_add_rows_f32(d_pf_exp_y_, idx_ptr, wts_ptr, d_pf_block_out_, hl.cnt, kEmbd, stream_);
            }

            // 2. Cold experts, split by how many tokens use them: busy ones are streamed to the GPU, the rest run on the CPU meanwhile.
            std::sort(cold_launches.begin(), cold_launches.end(), [](const ColdLaunch& a, const ColdLaunch& b) { return a.cnt > b.cnt; });
            const int stream_min_ready = std::max(8, B / 28), stream_min_unpacked = stream_min_ready + 8;
            std::vector<ColdLaunch> streamed, on_cpu, to_pack;
            for (const auto& cl : cold_launches) {
                const bool ready = pin_slot_of[cl.e] >= 0;
                if (cl.cnt >= (ready ? stream_min_ready : stream_min_unpacked) && (ready || n_pinned + to_pack.size() < pin_half)) {
                    if (!ready) to_pack.push_back(cl);
                    streamed.push_back(cl);
                } else {
                    on_cpu.push_back(cl);
                }
            }
            if (!to_pack.empty()) {
                std::vector<int> ids;
                for (const auto& cl : to_pack) ids.push_back(cl.e);
                pack_experts(ids);
            }
            const size_t total_exp_bytes = d_off + d_bytes;
            for (size_t i = 0; i < streamed.size(); ++i) {
                const auto& cl = streamed[i];
                const size_t s = i & 3;
                uint8_t* d_slot = static_cast<uint8_t*>(d_pf_cold_w_[s]);
                if (i >= 4) cudaStreamWaitEvent(cst, static_cast<cudaEvent_t>(ev_pf_free_[s]), 0);
                cudaMemcpyAsync(d_slot, pin_base + static_cast<size_t>(pin_slot_of[cl.e]) * pf_cold_w_bytes_, total_exp_bytes, cudaMemcpyHostToDevice, cst);
                cudaEventRecord(static_cast<cudaEvent_t>(ev_pf_loaded_[s]), cst);
                cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_pf_loaded_[s]), 0);
                const int*   idx_ptr = d_pf_idx_ + cl.off;
                const float* wts_ptr = d_pf_wts_ + cl.off;
                cuda_gather_rows_f32(d_pf_mixed_, idx_ptr, d_pf_exp_x_, cl.cnt, kEmbd, stream_);
                bgemm_.gemm_any(lt.ffn_gate_exps->type, d_slot + g_off, 0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_g_, cl.cnt, stream_, false);
                bgemm_.gemm_any(lt.ffn_up_exps->type,   d_slot + u_off, 0, 512,   kEmbd, d_pf_exp_x_, d_pf_ff_u_, cl.cnt, stream_, true);
                cuda_silu_mul(d_pf_ff_g_, d_pf_ff_u_, d_pf_ff_g_, cl.cnt * 512, stream_);
                bgemm_.gemm_any(lt.ffn_down_exps->type, d_slot + d_off, 0, kEmbd, 512,   d_pf_ff_g_,  d_pf_exp_y_, cl.cnt, stream_, false);
                cuda_scatter_add_rows_f32(d_pf_exp_y_, idx_ptr, wts_ptr, d_pf_block_out_, cl.cnt, kEmbd, stream_);
                cudaEventRecord(static_cast<cudaEvent_t>(ev_pf_free_[s]), st);
            }
            cudaStreamQuery(cst); // submit now, so the GPU works while the CPU does
            cudaStreamQuery(st);
            if (!on_cpu.empty()) {
                std::vector<BatchedColdExpertJob> cold_jobs;
                cold_jobs.reserve(on_cpu.size());
                for (const auto& cl : on_cpu) {
                    BatchedColdExpertJob j;
                    j.w_gate  = model_.expert_slice(lt.ffn_gate_exps, cl.e);
                    j.w_up    = model_.expert_slice(lt.ffn_up_exps,   cl.e);
                    j.w_down  = model_.expert_slice(lt.ffn_down_exps, cl.e);
                    j.t_gate  = lt.ffn_gate_exps->type;
                    j.t_up    = lt.ffn_up_exps->type;
                    j.t_down  = lt.ffn_down_exps->type;
                    j.tok_ids = h_all_idx.data() + cl.off;
                    j.weights = h_all_wts.data() + cl.off;
                    j.cnt     = cl.cnt;
                    cold_jobs.push_back(j);
                }
                run_batched_cold_experts_vnni(cold_jobs.data(), static_cast<int>(cold_jobs.size()),
                                              h_mixed_chunk, h_moe_accum, B, kEmbd, 512, cpu_threads);
                cudaMemcpyAsync(d_pf_exp_y_, h_moe_accum, static_cast<size_t>(B) * kEmbd * sizeof(float), cudaMemcpyHostToDevice, st);
                cuda_vec_add_scaled(d_pf_block_out_, d_pf_exp_y_, 1.0f, B * kEmbd, stream_);
            }
            cuda_gr_write_prefill(d_pf_R_, d_pf_block_out_, d_pf_di_, B, kHcLr + kHc, kHcLr, kHc, kEmbd, stream_);
            ms_pf_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        }

        if (has_mtp_) {
            mtp_store_kv(tokens.data() + off, B, base_pos, d_last_trunk_R_, d_pf_R_);
            cudaMemcpyAsync(d_last_trunk_R_, d_pf_R_ + static_cast<size_t>(B - 1) * kHcDim, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        // Advance sequence position & PLE token history
        for (int t = 0; t < B; ++t) {
            prev_tok2_ = prev_tok1_;
            prev_tok1_ = tokens[off + t];
        }
        pos_ += B;
    }

    uint32_t next_tok = 0;
    if (compute_last_logits) {
        const int last_b = static_cast<int>((tokens.size() - 1) % static_cast<size_t>(chunk_size));
        cudaMemcpyAsync(d_R_, d_pf_R_ + static_cast<size_t>(last_b) * kHcDim, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        gpu_gr_read(d_out_hc_norm_, d_out_hc_down_, d_out_hc_up_, false);
        cuda_gemv_any(d_lm_head_.type, d_lm_head_.ptr, 0, 248320, kEmbd, d_mixed_, d_logits_, stream_);
        cuda_argmax_f32(d_logits_, 248320, d_argmax_, stream_);
        cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        next_tok = *h_argmax_pin_;
    } else {
        cudaStreamSynchronize(st);
    }
    if (tokens.size() >= 64) {
        std::printf("  [prefill profile] n=%zu | PLE=%.1f ms | Attn+GDN+ShExp=%.1f ms | MoE(Hot+Cold)=%.1f ms\n",
                    tokens.size(), ms_pf_ple, ms_pf_attn, ms_pf_moe);
        std::fflush(stdout);
    }
    return next_tok;
}

} // namespace fermi
