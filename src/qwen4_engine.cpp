#include "fermi/qwen4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

namespace fermi {

namespace {

inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline float f16_u16_to_f32(uint16_t h) noexcept {
    // Portable IEEE 754 fp16 -> fp32 fallback
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Qwen4 PLE exact GGUF hashing constants
constexpr uint64_t kPleMult[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
constexpr uint64_t kPleHeadOffsets[16] = {
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
};
constexpr uint64_t kPleHeadVocab[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
};

} // namespace

bool Qwen4Engine::load_vocab_from_gguf(const std::string& shard1_path) {
    std::ifstream f(shard1_path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nkv = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&nt), 8);
    f.read(reinterpret_cast<char*>(&nkv), 8);
    if (magic != 0x46554747u) return false;

    auto read_str = [&]() -> std::string {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
        return s;
    };
    auto skip_val = [&](auto& self, uint32_t vt) -> void {
        if (vt == 0 || vt == 1 || vt == 7) f.seekg(1, std::ios::cur);
        else if (vt == 2 || vt == 3) f.seekg(2, std::ios::cur);
        else if (vt == 4 || vt == 5 || vt == 6) f.seekg(4, std::ios::cur);
        else if (vt == 10 || vt == 11 || vt == 12) f.seekg(8, std::ios::cur);
        else if (vt == 8) { (void)read_str(); }
        else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < cnt; ++i) self(self, et);
            } else {
                size_t sz = (et <= 1 || et == 7) ? 1 : (et <= 3 ? 2 : (et <= 6 ? 4 : 8));
                f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur);
            }
        }
    };

    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = read_str();
        uint32_t vt = 0;
        f.read(reinterpret_cast<char*>(&vt), 4);
        if (k == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            vocab_.resize(static_cast<size_t>(cnt));
            for (uint64_t t = 0; t < cnt; ++t) {
                vocab_[static_cast<size_t>(t)] = read_str();
            }
            return true;
        } else {
            skip_val(skip_val, vt);
        }
    }
    return false;
}

bool Qwen4Engine::init(const std::string& shard1_path, const std::string& shard2_path, int max_seq_len) {
    if (!model_.load(shard1_path, shard2_path)) return false;
    load_vocab_from_gguf(shard1_path);
    max_seq_len_ = max_seq_len;

    const auto& f = model_.shard1();
    tok_embd_    = f.find_tensor("token_embd.weight");
    out_hc_norm_ = f.find_tensor("output_hc_norm.weight");
    out_hc_down_ = f.find_tensor("output_hc_down.weight");
    out_hc_up_   = f.find_tensor("output_hc_up.weight");
    lm_head_     = f.find_tensor("output.weight");
    if (!tok_embd_ || !out_hc_norm_ || !out_hc_down_ || !out_hc_up_ || !lm_head_) return false;

    const int n_layers = static_cast<int>(model_.layers().size());
    flayers_.resize(static_cast<size_t>(n_layers));
    layer_to_gdn_.assign(static_cast<size_t>(n_layers), -1);
    layer_to_qsa_.assign(static_cast<size_t>(n_layers), -1);

    int gdn_cnt = 0, qsa_cnt = 0;
    for (int l = 0; l < n_layers; ++l) {
        auto& fl = flayers_[static_cast<size_t>(l)];
        fl.id = l;
        fl.is_full_attn = model_.layers()[static_cast<size_t>(l)].is_full_attn;
        const std::string p = "blk." + std::to_string(l) + ".";

        fl.hc_attn_norm        = f.find_tensor(p + "hc_attn_norm.weight");
        fl.hc_attn_down_inject = f.find_tensor(p + "hc_attn_down_inject.weight");
        fl.hc_attn_up          = f.find_tensor(p + "hc_attn_up.weight");
        fl.hc_ffn_norm         = f.find_tensor(p + "hc_ffn_norm.weight");
        fl.hc_ffn_down_inject  = f.find_tensor(p + "hc_ffn_down_inject.weight");
        fl.hc_ffn_up           = f.find_tensor(p + "hc_ffn_up.weight");

        if (fl.is_full_attn) {
            layer_to_qsa_[static_cast<size_t>(l)] = qsa_cnt++;
            fl.attn_q      = f.find_tensor(p + "attn_q.weight");
            fl.attn_k      = f.find_tensor(p + "attn_k.weight");
            fl.attn_v      = f.find_tensor(p + "attn_v.weight");
            fl.attn_q_norm = f.find_tensor(p + "attn_q_norm.weight");
            fl.attn_k_norm = f.find_tensor(p + "attn_k_norm.weight");
            fl.attn_output = f.find_tensor(p + "attn_output.weight");
        } else {
            layer_to_gdn_[static_cast<size_t>(l)] = gdn_cnt++;
            fl.attn_qkv_gate  = f.find_tensor(p + "attn_qkv_gate.weight");
            fl.ssm_conv1d     = f.find_tensor(p + "ssm_conv1d.weight");
            fl.ssm_beta_alpha = f.find_tensor(p + "ssm_beta_alpha.weight");
            fl.ssm_a          = f.find_tensor(p + "ssm_a");
            fl.ssm_dt_bias    = f.find_tensor(p + "ssm_dt.bias");
            fl.ssm_norm       = f.find_tensor(p + "ssm_norm.weight");
            fl.ssm_out        = f.find_tensor(p + "ssm_out.weight");
        }

        if (l == 1) {
            fl.ple_key        = f.find_tensor(p + "ple_key.weight");
            fl.ple_value      = f.find_tensor(p + "ple_value.weight");
            fl.ple_norm_key   = f.find_tensor(p + "ple_norm_key.weight");
            fl.ple_norm_query = f.find_tensor(p + "ple_norm_query.weight");
            fl.ple_norm_conv  = f.find_tensor(p + "ple_norm_conv.weight");
            fl.ple_conv1d     = f.find_tensor(p + "ple_conv1d.weight");
        }
    }

    R_.resize(kHcDim, 0.0f);
    ple_conv_hist_.resize(kPleHist * kHcDim, 0.0f);
    gdn_conv_state_.resize(static_cast<size_t>(gdn_cnt));
    gdn_ssm_state_.resize(static_cast<size_t>(gdn_cnt));
    for (int i = 0; i < gdn_cnt; ++i) {
        gdn_conv_state_[static_cast<size_t>(i)].resize((kSsmConvK - 1) * kSsmConvC, 0.0f);
        gdn_ssm_state_[static_cast<size_t>(i)].resize(static_cast<size_t>(kSsmState) * kSsmHv * kSsmState, 0.0f);
    }
    qsa_k_cache_.resize(static_cast<size_t>(qsa_cnt));
    qsa_v_cache_.resize(static_cast<size_t>(qsa_cnt));
    for (int i = 0; i < qsa_cnt; ++i) {
        qsa_k_cache_[static_cast<size_t>(i)].resize(static_cast<size_t>(max_seq_len_) * kHeadKv * kHeadDim, 0.0f);
        qsa_v_cache_[static_cast<size_t>(i)].resize(static_cast<size_t>(max_seq_len_) * kHeadKv * kHeadDim, 0.0f);
    }

    reset_state();
    return true;
}

void Qwen4Engine::reset_state() {
    pos_ = 0;
    prev_tok1_ = 248044;
    prev_tok2_ = 248044;
    std::fill(R_.begin(), R_.end(), 0.0f);
    std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
    for (auto& v : gdn_conv_state_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_ssm_state_)  std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_k_cache_)    std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_v_cache_)    std::fill(v.begin(), v.end(), 0.0f);
}

void Qwen4Engine::gr_read(
    const GgufTensorInfo* w_norm,
    const GgufTensorInfo* w_down_inject,
    const GgufTensorInfo* w_up,
    bool has_inject,
    float* mixed_out,
    float* inject_out,
    int n_threads)
{
    const auto& s1 = model_.shard1();
    const float* wn = reinterpret_cast<const float*>(s1.tensor_data(*w_norm));

    std::vector<float> xn(kHcDim);
    for (int c = 0; c < kHc; ++c) {
        rms_norm_f32(R_.data() + c * kEmbd, wn + c * kEmbd, xn.data() + c * kEmbd, kEmbd, kRmsEps);
    }

    const int n_di = has_inject ? (kHcLr + kHc) : kHcLr;
    std::vector<float> di(static_cast<size_t>(n_di));
    matvec_any(w_down_inject->type, s1.tensor_data(*w_down_inject), 0, n_di, kHcDim, xn.data(), di.data(), n_threads);

    std::vector<float> lo(kHcLr);
    for (int i = 0; i < kHcLr; ++i) {
        lo[static_cast<size_t>(i)] = silu_f(di[static_cast<size_t>(i)] / static_cast<float>(kHc));
    }
    if (has_inject && inject_out) {
        for (int c = 0; c < kHc; ++c) inject_out[c] = di[static_cast<size_t>(kHcLr + c)];
    }

    std::vector<float> gate(kHcDim);
    matvec_any(w_up->type, s1.tensor_data(*w_up), 0, kHcDim, kHcLr, lo.data(), gate.data(), n_threads);

    std::fill(mixed_out, mixed_out + kEmbd, 0.0f);
    for (int c = 0; c < kHc; ++c) {
        for (int d = 0; d < kEmbd; ++d) {
            int idx = c * kEmbd + d;
            mixed_out[d] += xn[static_cast<size_t>(idx)] * sigmoid_f(gate[static_cast<size_t>(idx)]);
        }
    }
    const float inv_hc = 1.0f / static_cast<float>(kHc);
    for (int d = 0; d < kEmbd; ++d) mixed_out[d] *= inv_hc;
}

void Qwen4Engine::gr_write(const float* block_out, const float* inject) {
    float w[kHc];
    for (int c = 0; c < kHc; ++c) {
        w[c] = 2.0f * sigmoid_f(inject[c] / static_cast<float>(kHc));
    }
    for (int c = 0; c < kHc; ++c) {
        float wc = w[c];
        float* rc = R_.data() + c * kEmbd;
        for (int d = 0; d < kEmbd; ++d) {
            rc[d] += block_out[d] * wc;
        }
    }
}

void Qwen4Engine::run_ple_layer1(uint32_t token_id, int n_threads) {
    const auto& fl = flayers_[1];
    if (!fl.ple_key || !fl.ple_value || !model_.ple().ple_tensor()) return;

    // 1. Hash 2-gram (heads 0..7) and 3-gram (heads 8..15) into 16 Direct-IO IQ4_NL row reads (128 floats each -> 2048)
    std::vector<float> emb(kEmbd, 0.0f);
    std::vector<uint8_t> raw_row;
    const uint64_t t0 = token_id;
    const uint64_t t1 = prev_tok1_;
    const uint64_t t2 = prev_tok1_ == 248044 ? 248044 : prev_tok2_; // end-of-text hides what is before it
    const uint64_t h2 = (t0 * kPleMult[0]) ^ (t1 * kPleMult[1]);
    const uint64_t h3 = h2 ^ (t2 * kPleMult[2]);

    for (int h = 0; h < 16; ++h) {
        uint64_t base_h = (h < 8) ? h2 : h3;
        uint64_t row_id = kPleHeadOffsets[h] + (base_h % kPleHeadVocab[h]);
        if (model_.ple().read_token_row(static_cast<uint32_t>(row_id), raw_row)) {
            dequantize_row(GgmlType::IQ4_NL, raw_row.data(), 0, 128, emb.data() + h * 128);
        }
    }

    const auto& s1 = model_.shard1();
    std::vector<float> key(kHcDim), query(kHcDim), value(kEmbd), gated(kHcDim), normed(kHcDim), conv_out(kHcDim);
    matvec_any(fl.ple_key->type, s1.tensor_data(*fl.ple_key), 0, kHcDim, kEmbd, emb.data(), key.data(), n_threads);
    matvec_any(fl.ple_value->type, s1.tensor_data(*fl.ple_value), 0, kEmbd, kEmbd, emb.data(), value.data(), n_threads);

    const float* nk = reinterpret_cast<const float*>(s1.tensor_data(*fl.ple_norm_key));
    const float* nq = reinterpret_cast<const float*>(s1.tensor_data(*fl.ple_norm_query));
    const float* nc = reinterpret_cast<const float*>(s1.tensor_data(*fl.ple_norm_conv));

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kEmbd));
    for (int c = 0; c < kHc; ++c) {
        rms_norm_f32(key.data() + c * kEmbd, nk + c * kEmbd, key.data() + c * kEmbd, kEmbd, kRmsEps);
        rms_norm_f32(R_.data()  + c * kEmbd, nq + c * kEmbd, query.data() + c * kEmbd, kEmbd, kRmsEps);
        float s = 0.0f;
        for (int d = 0; d < kEmbd; ++d) s += key[static_cast<size_t>(c * kEmbd + d)] * query[static_cast<size_t>(c * kEmbd + d)];
        s *= inv_sqrt_d;
        float sg = (s >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::fabs(s), 1e-6f));
        float g = sigmoid_f(sg);
        for (int d = 0; d < kEmbd; ++d) {
            gated[static_cast<size_t>(c * kEmbd + d)] = value[static_cast<size_t>(d)] * g;
        }
        rms_norm_f32(gated.data() + c * kEmbd, nc + c * kEmbd, normed.data() + c * kEmbd, kEmbd, kRmsEps);
    }

    // Depthwise conv1d (kernel=4, F16 weights [4, 8192] with k fastest)
    const uint16_t* kw = reinterpret_cast<const uint16_t*>(s1.tensor_data(*fl.ple_conv1d));
    for (int i = 0; i < kHcDim; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < kPleConvK - 1; ++k) {
            acc += f16_u16_to_f32(kw[i * kPleConvK + k]) * ple_conv_hist_[static_cast<size_t>(k * kPleDil * kHcDim + i)];
        }
        acc += f16_u16_to_f32(kw[i * kPleConvK + (kPleConvK - 1)]) * normed[static_cast<size_t>(i)];
        conv_out[static_cast<size_t>(i)] = acc;
    }
    // Shift history
    std::memmove(ple_conv_hist_.data(), ple_conv_hist_.data() + kHcDim, static_cast<size_t>((kPleHist - 1) * kHcDim) * sizeof(float));
    std::memcpy(ple_conv_hist_.data() + (kPleHist - 1) * kHcDim, normed.data(), kHcDim * sizeof(float));

    for (int i = 0; i < kHcDim; ++i) {
        R_[static_cast<size_t>(i)] += gated[static_cast<size_t>(i)] + silu_f(conv_out[static_cast<size_t>(i)]);
    }
}

void Qwen4Engine::run_gdn_layer(int l_idx, int gdn_idx, const float* mixed, float* block_out, int n_threads) {
    const auto& fl = flayers_[static_cast<size_t>(l_idx)];
    const auto& s1 = model_.shard1();

    // 1. attn_qkv_gate [2048, 12288] -> qkv[8192] + z[4096]
    std::vector<float> qkvz(12288);
    matvec_any(fl.attn_qkv_gate->type, s1.tensor_data(*fl.attn_qkv_gate), 0, 12288, kEmbd, mixed, qkvz.data(), n_threads);
    const float* qkv_in = qkvz.data();
    const float* z_gate = qkvz.data() + kSsmConvC;

    // 2. Depthwise conv1d (kernel=4, F32 weights [4, 8192] k fastest) + SiLU
    auto& cstate = gdn_conv_state_[static_cast<size_t>(gdn_idx)];
    const float* kw = reinterpret_cast<const float*>(s1.tensor_data(*fl.ssm_conv1d));
    std::vector<float> h(kSsmConvC);
    for (int c = 0; c < kSsmConvC; ++c) {
        float acc = kw[c * kSsmConvK + 0] * cstate[static_cast<size_t>(0 * kSsmConvC + c)]
                  + kw[c * kSsmConvK + 1] * cstate[static_cast<size_t>(1 * kSsmConvC + c)]
                  + kw[c * kSsmConvK + 2] * cstate[static_cast<size_t>(2 * kSsmConvC + c)]
                  + kw[c * kSsmConvK + 3] * qkv_in[c];
        h[static_cast<size_t>(c)] = silu_f(acc);
    }
    std::memmove(cstate.data(), cstate.data() + kSsmConvC, static_cast<size_t>((kSsmConvK - 2) * kSsmConvC) * sizeof(float));
    std::memcpy(cstate.data() + (kSsmConvK - 2) * kSsmConvC, qkv_in, kSsmConvC * sizeof(float));

    // Split Q(2048), K(2048), V(4096) -> L2 norm Q & K per 128-dim head, scale Q by 1/sqrt(128)
    float* q_ptr = h.data();
    float* k_ptr = h.data() + kSsmHk * kSsmState;
    const float* v_ptr = h.data() + 2 * kSsmHk * kSsmState;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kSsmState));
    for (int kh = 0; kh < kSsmHk; ++kh) {
        l2_norm_f32(q_ptr + kh * kSsmState, kSsmState, kRmsEps);
        l2_norm_f32(k_ptr + kh * kSsmState, kSsmState, kRmsEps);
        for (int i = 0; i < kSsmState; ++i) q_ptr[kh * kSsmState + i] *= q_scale;
    }

    // 3. ssm_beta_alpha [2048, 64] -> beta[32], alpha[32]
    float ba[64];
    matvec_any(fl.ssm_beta_alpha->type, s1.tensor_data(*fl.ssm_beta_alpha), 0, 64, kEmbd, mixed, ba, 1);
    const float* ssm_a  = reinterpret_cast<const float*>(s1.tensor_data(*fl.ssm_a));
    const float* dt_b   = reinterpret_cast<const float*>(s1.tensor_data(*fl.ssm_dt_bias));
    const float* snorm  = reinterpret_cast<const float*>(s1.tensor_data(*fl.ssm_norm));

    // 4. Delta-rule recurrence per V-head (h = 0..31, modulo pairing kh = h % 16)
    auto& state = gdn_ssm_state_[static_cast<size_t>(gdn_idx)];
    std::vector<float> o_all(kSsmHv * kSsmState);

    for (int vh = 0; vh < kSsmHv; ++vh) {
        const int kh = vh % kSsmHk;
        const float beta = sigmoid_f(ba[vh]);
        const float gate = ssm_a[vh] * softplus_f(ba[32 + vh] + dt_b[vh]);
        const float dec  = std::exp(gate);

        const float* qh = q_ptr + kh * kSsmState;
        const float* khead = k_ptr + kh * kSsmState;
        const float* vh_ptr = v_ptr + vh * kSsmState;
        float* oh = o_all.data() + vh * kSsmState;
        float* st_h = state.data() + static_cast<size_t>(vh) * kSsmState * kSsmState; // [i, j]

        float sk[kSsmState] = {};
        for (int i = 0; i < kSsmState; ++i) {
            float* row = st_h + i * kSsmState;
            const float ki = khead[i];
            for (int j = 0; j < kSsmState; ++j) {
                row[j] *= dec;
                sk[j]  += row[j] * ki;
            }
        }
        float delta[kSsmState];
        for (int j = 0; j < kSsmState; ++j) {
            delta[j] = (vh_ptr[j] - sk[j]) * beta;
        }
        std::fill(oh, oh + kSsmState, 0.0f);
        for (int i = 0; i < kSsmState; ++i) {
            float* row = st_h + i * kSsmState;
            const float ki = khead[i];
            const float qi = qh[i];
            for (int j = 0; j < kSsmState; ++j) {
                row[j] += ki * delta[j];
                oh[j]  += row[j] * qi;
            }
        }

        // Per-head RMSNorm(ssm_norm) * sigmoid(z) (SIGMOID, not SiLU!)
        rms_norm_f32(oh, snorm, oh, kSsmState, kRmsEps);
        const float* zh = z_gate + vh * kSsmState;
        for (int j = 0; j < kSsmState; ++j) oh[j] *= sigmoid_f(zh[j]);
    }

    // 5. ssm_out [4096, 2048]
    matvec_any(fl.ssm_out->type, s1.tensor_data(*fl.ssm_out), 0, kEmbd, kSsmHv * kSsmState, o_all.data(), block_out, n_threads);
}

void Qwen4Engine::run_qsa_layer(int l_idx, int qsa_idx, const float* mixed, float* block_out, int n_threads) {
    const auto& fl = flayers_[static_cast<size_t>(l_idx)];
    const auto& s1 = model_.shard1();

    std::vector<float> qg(kHeadQ * kHeadDim * 2); // 8192
    std::vector<float> k_cur(kHeadKv * kHeadDim); // 512
    std::vector<float> v_cur(kHeadKv * kHeadDim); // 512

    matvec_any(fl.attn_q->type, s1.tensor_data(*fl.attn_q), 0, kHeadQ * kHeadDim * 2, kEmbd, mixed, qg.data(), n_threads);
    matvec_any(fl.attn_k->type, s1.tensor_data(*fl.attn_k), 0, kHeadKv * kHeadDim, kEmbd, mixed, k_cur.data(), 1);
    matvec_any(fl.attn_v->type, s1.tensor_data(*fl.attn_v), 0, kHeadKv * kHeadDim, kEmbd, mixed, v_cur.data(), 1);

    const float* qnorm = reinterpret_cast<const float*>(s1.tensor_data(*fl.attn_q_norm));
    const float* knorm = reinterpret_cast<const float*>(s1.tensor_data(*fl.attn_k_norm));

    // Deinterleave Q & gate per head [head][q(256), gate(256)] + RMSNorm + Partial RoPE (64 dims)
    std::vector<float> q_cur(kHeadQ * kHeadDim);
    std::vector<float> g_cur(kHeadQ * kHeadDim);
    for (int h = 0; h < kHeadQ; ++h) {
        const float* src_q = qg.data() + h * (2 * kHeadDim);
        const float* src_g = src_q + kHeadDim;
        float* dst_q = q_cur.data() + h * kHeadDim;
        rms_norm_f32(src_q, qnorm, dst_q, kHeadDim, kRmsEps);
        std::memcpy(g_cur.data() + h * kHeadDim, src_g, kHeadDim * sizeof(float));
        // Partial NeoX RoPE on first 64 dims
        for (int i = 0; i < kRopeDim / 2; ++i) {
            float freq = std::pow(kRopeTheta, -2.0f * static_cast<float>(i) / static_cast<float>(kRopeDim));
            float ang = static_cast<float>(pos_) * freq;
            float cs = std::cos(ang), sn = std::sin(ang);
            float x0 = dst_q[i], x1 = dst_q[i + kRopeDim / 2];
            dst_q[i]                = x0 * cs - x1 * sn;
            dst_q[i + kRopeDim / 2] = x0 * sn + x1 * cs;
        }
    }
    for (int h = 0; h < kHeadKv; ++h) {
        float* dst_k = k_cur.data() + h * kHeadDim;
        rms_norm_f32(dst_k, knorm, dst_k, kHeadDim, kRmsEps);
        for (int i = 0; i < kRopeDim / 2; ++i) {
            float freq = std::pow(kRopeTheta, -2.0f * static_cast<float>(i) / static_cast<float>(kRopeDim));
            float ang = static_cast<float>(pos_) * freq;
            float cs = std::cos(ang), sn = std::sin(ang);
            float x0 = dst_k[i], x1 = dst_k[i + kRopeDim / 2];
            dst_k[i]                = x0 * cs - x1 * sn;
            dst_k[i + kRopeDim / 2] = x0 * sn + x1 * cs;
        }
    }

    // Store K, V in cache at pos_
    auto& kc = qsa_k_cache_[static_cast<size_t>(qsa_idx)];
    auto& vc = qsa_v_cache_[static_cast<size_t>(qsa_idx)];
    const size_t stride = kHeadKv * kHeadDim;
    std::memcpy(kc.data() + static_cast<size_t>(pos_) * stride, k_cur.data(), stride * sizeof(float));
    std::memcpy(vc.data() + static_cast<size_t>(pos_) * stride, v_cur.data(), stride * sizeof(float));

    // GQA causal attention (16 Q heads : 2 KV heads -> group=8)
    const int n_kv = pos_ + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> attn_out(kHeadQ * kHeadDim, 0.0f);
    std::vector<float> scores(static_cast<size_t>(n_kv));

    for (int h = 0; h < kHeadQ; ++h) {
        const int kvh = h / (kHeadQ / kHeadKv);
        const float* qh = q_cur.data() + h * kHeadDim;
        float max_s = -1e30f;
        for (int t = 0; t < n_kv; ++t) {
            const float* kh = kc.data() + static_cast<size_t>(t) * stride + kvh * kHeadDim;
            float dot = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kh[d];
            float sc = dot * scale;
            scores[static_cast<size_t>(t)] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int t = 0; t < n_kv; ++t) {
            scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - max_s);
            sum_e += scores[static_cast<size_t>(t)];
        }
        float* oh = attn_out.data() + h * kHeadDim;
        for (int t = 0; t < n_kv; ++t) {
            float w = scores[static_cast<size_t>(t)] / sum_e;
            const float* vh = vc.data() + static_cast<size_t>(t) * stride + kvh * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) oh[d] += w * vh[d];
        }
        // Apply sigmoid gate
        const float* gh = g_cur.data() + h * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) oh[d] *= sigmoid_f(gh[d]);
    }

    matvec_any(fl.attn_output->type, s1.tensor_data(*fl.attn_output), 0, kEmbd, kHeadQ * kHeadDim, attn_out.data(), block_out, n_threads);
}

void Qwen4Engine::run_shared_expert(int l_idx, const float* mixed, float* out, int n_threads) {
    const auto& lt = model_.layers()[static_cast<size_t>(l_idx)];
    const auto& s1 = model_.shard1();
    const int n_ff = 512;

    const float* wg_inp = reinterpret_cast<const float*>(s1.tensor_data(*lt.ffn_gate_inp_shexp));
    float gdot = 0.0f;
    for (int i = 0; i < kEmbd; ++i) gdot += wg_inp[i] * mixed[i];
    const float shexp_scale = sigmoid_f(gdot);

    std::vector<float> gate(n_ff), up(n_ff), hid(n_ff);
    matvec_any(lt.ffn_gate_shexp->type, s1.tensor_data(*lt.ffn_gate_shexp), 0, n_ff, kEmbd, mixed, gate.data(), n_threads);
    matvec_any(lt.ffn_up_shexp->type,   s1.tensor_data(*lt.ffn_up_shexp),   0, n_ff, kEmbd, mixed, up.data(),   n_threads);
    for (int i = 0; i < n_ff; ++i) hid[static_cast<size_t>(i)] = silu_f(gate[static_cast<size_t>(i)]) * up[static_cast<size_t>(i)];
    matvec_any(lt.ffn_down_shexp->type, s1.tensor_data(*lt.ffn_down_shexp), 0, kEmbd, n_ff, hid.data(), out, n_threads);
    for (int i = 0; i < kEmbd; ++i) out[i] *= shexp_scale;
}

uint32_t Qwen4Engine::forward_token(uint32_t token_id, bool compute_logits, Qwen4StepProfile* prof, int n_threads) {
    using clk = std::chrono::steady_clock;
    auto t_start = clk::now();
    Qwen4StepProfile p{};

    // 1. Token embedding -> broadcast to all 4 residual streams
    auto t0 = clk::now();
    std::vector<float> emb(kEmbd);
    dequantize_row(tok_embd_->type, model_.shard1().tensor_data(*tok_embd_), token_id, kEmbd, emb.data());
    for (int c = 0; c < kHc; ++c) {
        std::memcpy(R_.data() + c * kEmbd, emb.data(), kEmbd * sizeof(float));
    }
    p.emb_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    std::vector<float> mixed(kEmbd), block_out(kEmbd), shexp_out(kEmbd);
    float inject[kHc];

    const int n_layers = static_cast<int>(flayers_.size());
    for (int l = 0; l < n_layers; ++l) {
        if (l == 1) {
            auto tp0 = clk::now();
            run_ple_layer1(token_id, n_threads);
            p.ple_ms += std::chrono::duration<double, std::milli>(clk::now() - tp0).count();
        }

        const auto& fl = flayers_[static_cast<size_t>(l)];

        // Attention / GDN half
        auto th0 = clk::now();
        gr_read(fl.hc_attn_norm, fl.hc_attn_down_inject, fl.hc_attn_up, true, mixed.data(), inject, n_threads);
        p.hc_ms += std::chrono::duration<double, std::milli>(clk::now() - th0).count();

        auto ta0 = clk::now();
        if (fl.is_full_attn) {
            run_qsa_layer(l, layer_to_qsa_[static_cast<size_t>(l)], mixed.data(), block_out.data(), n_threads);
            p.qsa_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();
        } else {
            run_gdn_layer(l, layer_to_gdn_[static_cast<size_t>(l)], mixed.data(), block_out.data(), n_threads);
            p.gdn_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();
        }
        gr_write(block_out.data(), inject);

        // FFN (Shared + Top-8 Routed MoE) half
        th0 = clk::now();
        gr_read(fl.hc_ffn_norm, fl.hc_ffn_down_inject, fl.hc_ffn_up, true, mixed.data(), inject, n_threads);
        p.hc_ms += std::chrono::duration<double, std::milli>(clk::now() - th0).count();

        auto tm0 = clk::now();
        auto routed = model_.route_top_k(l, mixed.data(), 8);
        model_.run_moe_routed_vnni(l, mixed.data(), routed, block_out.data(), n_threads);
        run_shared_expert(l, mixed.data(), shexp_out.data(), n_threads);
        for (int i = 0; i < kEmbd; ++i) block_out[static_cast<size_t>(i)] += shexp_out[static_cast<size_t>(i)];
        p.moe_ms += std::chrono::duration<double, std::milli>(clk::now() - tm0).count();

        gr_write(block_out.data(), inject);
    }

    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;
    pos_++;

    uint32_t next_tok = 0;
    if (compute_logits) {
        auto tl0 = clk::now();
        gr_read(out_hc_norm_, out_hc_down_, out_hc_up_, false, mixed.data(), nullptr, n_threads);
        const int vocab_n = static_cast<int>(lm_head_->dims[1]);
        std::vector<float> logits(static_cast<size_t>(vocab_n));
        matvec_any(lm_head_->type, model_.shard1().tensor_data(*lm_head_), 0, vocab_n, kEmbd, mixed.data(), logits.data(), n_threads);
        float best = -1e30f;
        for (int i = 0; i < vocab_n; ++i) {
            if (logits[static_cast<size_t>(i)] > best) {
                best = logits[static_cast<size_t>(i)];
                next_tok = static_cast<uint32_t>(i);
            }
        }
        p.lm_head_ms = std::chrono::duration<double, std::milli>(clk::now() - tl0).count();
    }

    p.total_ms = std::chrono::duration<double, std::milli>(clk::now() - t_start).count();
    if (prof) *prof = p;
    return next_tok;
}

std::string Qwen4Engine::decode_token(uint32_t token_id) const {
    if (token_id >= vocab_.size()) return "<unk>";
    std::string s = vocab_[token_id];
    // GPT-2 BPE space marker U+0120 (0xC4 0xA0) -> ' ', U+010A (0xC4 0x8A) -> '\n'
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i + 1 < s.size() && static_cast<uint8_t>(s[i]) == 0xC4 && static_cast<uint8_t>(s[i + 1]) == 0xA0) {
            out.push_back(' ');
            ++i;
        } else if (i + 1 < s.size() && static_cast<uint8_t>(s[i]) == 0xC4 && static_cast<uint8_t>(s[i + 1]) == 0x8A) {
            out.push_back('\n');
            ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

int32_t Qwen4Engine::find_token_exact(const std::string& piece) const {
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (vocab_[i] == piece) return static_cast<int32_t>(i);
    }
    return -1;
}

} // namespace fermi
