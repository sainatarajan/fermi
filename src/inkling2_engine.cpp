#include "fermi/inkling2_engine.hpp"

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/dense_ops.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

namespace fermi {

namespace {

constexpr float kMixEps = 1e-6f;

float dot(const float* a, const float* b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// x / sqrt(mean(x^2) + eps), times w if given
void rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    const float inv = 1.0f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// Scales x down to an L2 norm of at most `limit`
void clip_norm(float* x, int n, float limit) {
    const float norm = std::sqrt(dot(x, x, n));
    if (norm <= limit) return;
    for (int i = 0; i < n; ++i) x[i] *= limit / norm;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

} // namespace

bool load_inkling2_config(const GgufMappedFile& gguf, Inkling2Config& c) {
    const GgufSummary& s = gguf.summary();
    if (s.architecture != "inkling2_loop") {
        std::cerr << "[inkling2] Unsupported architecture: " << s.architecture << "\n";
        return false;
    }
    bool ok = true;
    const auto num = [&](const char* key) {
        const auto it = s.numbers.find("inkling2_loop." + std::string(key));
        if (it == s.numbers.end()) {
            std::cerr << "[inkling2] Missing metadata: " << key << "\n";
            ok = false;
            return 0.0;
        }
        return it->second;
    };
    const auto i = [&](const char* key) { return static_cast<int>(num(key)); };
    const auto f = [&](const char* key) { return static_cast<float>(num(key)); };

    c.n_layer          = static_cast<int>(s.block_count);
    c.n_embd           = static_cast<int>(s.embedding_length);
    c.n_expert         = static_cast<int>(s.expert_count);
    c.n_expert_used    = static_cast<int>(s.expert_used_count);
    c.n_ff             = static_cast<int>(s.expert_ffn_length);
    c.head_dim         = i("attention.key_length");
    c.loop_start       = i("loop.start");
    c.loop_end         = i("loop.end");
    c.loop_count       = i("loop.count");
    c.block_size       = i("attn_res.block_size");
    c.n_rel            = i("attention.relative_length");
    c.rel_extent       = i("attention.relative_extent");
    c.n_swa            = i("attention.sliding_window");
    c.conv_k           = i("shortconv.l_cache");
    c.vocab            = i("vocab_size_unpadded");
    c.vocab_padded     = i("vocab_size");
    c.rms_eps          = f("attention.layer_norm_rms_epsilon");
    c.qk_clip          = f("attention.qk_clip");
    c.rel_clip         = f("attention.relative_clip");
    c.log_floor        = f("attention.log_scale_floor");
    c.log_alpha        = f("attention.log_scale_alpha");
    c.situ_beta        = f("activation.situ_beta");
    c.situ_linear_beta = f("activation.situ_linear_beta");
    c.expert_scale     = f("expert_weights_scale");
    c.logit_cap        = f("final_logit_softcapping");

    // Head counts are stored as per-layer arrays, so take them from the tensor shapes.
    const GgufTensorInfo* q = gguf.find_tensor("blk.0.attn_q.weight");
    const GgufTensorInfo* k = gguf.find_tensor("blk.0.attn_k.weight");
    if (!ok || !q || !k || c.head_dim <= 0) return false;
    c.n_head    = static_cast<int>(q->dims[1]) / c.head_dim;
    c.n_head_kv = static_cast<int>(k->dims[1]) / c.head_dim;

    if (c.block_size <= 0 || c.loop_start % c.block_size || c.loop_end % c.block_size || c.loop_start >= c.loop_end ||
        c.loop_end > c.n_layer || c.loop_count < 1) {
        std::cerr << "[inkling2] Unsupported loop layout\n";
        return false;
    }
    return true;
}

Inkling2RefEngine::Tensor Inkling2RefEngine::get(const std::string& name, bool required) {
    const GgufTensorInfo* t = gguf_.find_tensor(name);
    const uint8_t* data = t ? gguf_.tensor_data(*t) : nullptr;
    if (!data) {
        if (required) {
            std::cerr << "[inkling2] Missing tensor: " << name << "\n";
            missing_ = true;
        }
        return {};
    }
    // 3D expert tensors become one tall matrix: expert e owns rows [e * dims[1], (e + 1) * dims[1])
    return {data, t->type, static_cast<int>(t->dims[0]), static_cast<int>(t->dims[1] * t->dims[2])};
}

bool Inkling2RefEngine::load(const std::string& gguf_path) {
    if (!gguf_.open(gguf_path) || !load_inkling2_config(gguf_, cfg_)) return false;
    missing_ = false;

    tok_embd_  = get("token_embd.weight");
    tok_norm_  = get("token_embd_norm.weight");
    out_       = get("output.weight");
    out_norm_  = get("output_norm.weight");
    out_query_ = get("output_res_query.weight");

    layers_.assign(static_cast<size_t>(cfg_.n_layer), {});
    for (int i = 0; i < cfg_.n_layer; ++i) {
        Layer& l = layers_[static_cast<size_t>(i)];
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto w = [&](const char* n, bool required = true) { return get(p + n + ".weight", required); };

        l.q = w("attn_q"); l.k = w("attn_k"); l.v = w("attn_v"); l.o = w("attn_output"); l.gate = w("attn_gate");
        l.rel = w("attn_rel"); l.sink = w("attn_sink_proj");
        l.q_clip = w("attn_q_clip"); l.rel_bias = w("attn_rel_bias"); l.rel_clip = w("attn_rel_clip");
        l.k_conv = w("attn_k_conv"); l.v_conv = w("attn_v_conv");
        l.attn_conv = w("attn_post_conv"); l.ffn_conv = w("ffn_post_conv");

        l.norm[0] = w("attn_norm", false);
        l.is_swa = l.norm[0].data != nullptr;
        if (l.is_swa) {
            l.norm[1] = l.norm[2] = l.norm[0];
        } else {
            l.norm[0] = w("attn_q_inp_norm"); l.norm[1] = w("attn_k_inp_norm"); l.norm[2] = w("attn_v_inp_norm");
            l.k_dyn = w("attn_k_conv_proj"); l.v_dyn = w("attn_v_conv_proj");
        }
        if (i > 0) l.attn_query = w("attn_res_query");
        l.ffn_query = w("ffn_res_query");

        l.ffn_norm = w("ffn_norm"); l.router = w("ffn_gate_inp");
        l.router_bias = get(p + "exp_probs_b.bias");
        l.gate_up = w("ffn_gate_up_exps"); l.down = w("ffn_down_exps");
        l.gate_up_scale = get(p + "ffn_gate_up_exps.scale", false);
        l.down_scale = get(p + "ffn_down_exps.scale", false);

        if (i >= cfg_.loop_start && i < cfg_.loop_end && cfg_.loop_count > 1) {
            static const char* const kNames[kCtrlCount] = {"q", "k", "v", "ffn"};
            l.msg_query = w("loop_msg_query");
            for (int c = 0; c < kCtrlCount; ++c) {
                const std::string n = std::string("loop_") + kNames[c] + "_ctrl_";
                l.ctrl_down[c] = w((n + "down").c_str());
                l.ctrl_gain[c] = w((n + "gain").c_str());
                l.ctrl_forget[c] = w((n + "forget").c_str());
            }
        }
    }
    if (missing_) return false;

    // Refuse a file with a weight format that can't be decoded, rather than computing garbage
    for (const auto& t : gguf_.tensors()) {
        Vec row(static_cast<size_t>(t.dims[0]));
        if (!dequantize_row(t.type, gguf_.tensor_data(t), 0, static_cast<int>(t.dims[0]), row.data())) {
            std::cerr << "[inkling2] Unsupported weight format " << ggml_type_name(t.type) << " in " << t.name << "\n";
            return false;
        }
    }

    expert_uses_.assign(static_cast<size_t>(cfg_.n_layer) * cfg_.n_expert, 0);
    reset();
    return true;
}

void Inkling2RefEngine::reset() {
    pos_ = 0;
    slots_.assign(static_cast<size_t>(cfg_.n_slots()), {});
    const size_t h = static_cast<size_t>(cfg_.conv_k - 1);
    for (Slot& s : slots_) {
        s.k_hist.assign(h * cfg_.n_head_kv * cfg_.head_dim, 0.0f);
        s.v_hist = s.k_hist;
        s.attn_hist.assign(h * cfg_.n_embd, 0.0f);
        s.ffn_hist = s.attn_hist;
    }
}

void Inkling2RefEngine::matvec(const Tensor& w, const float* x, float* y, int row0, int n_rows) const {
    if (n_rows < 0) n_rows = w.rows;
    const auto run = [&](int rb, int re) {
        thread_local Vec row;
        row.resize(static_cast<size_t>(w.cols));
        for (int r = rb; r < re; ++r) {
            dequantize_row(w.type, w.data, static_cast<uint64_t>(row0) + r, w.cols, row.data());
            y[r] = dot(row.data(), x, w.cols);
        }
    };
    if (n_rows < 64) run(0, n_rows);
    else cpu_parallel_items(n_rows, run);
}

// Attention over depth: each query mixes the normalized earlier block outputs and the current stream
Inkling2RefEngine::Vec Inkling2RefEngine::mix(const std::vector<Vec>& blocks, const Vec& cur, const float* queries, int n_queries) const {
    const int n = cfg_.n_embd;
    const size_t n_states = blocks.size() + 1;
    std::vector<Vec> states(n_states, Vec(static_cast<size_t>(n)));
    for (size_t i = 0; i < n_states; ++i) rms_norm((i < blocks.size() ? blocks[i] : cur).data(), nullptr, states[i].data(), n, kMixEps);

    Vec out(static_cast<size_t>(n_queries) * n, 0.0f);
    for (int q = 0; q < n_queries; ++q) {
        Vec s(n_states);
        for (size_t i = 0; i < n_states; ++i) s[i] = dot(states[i].data(), queries + static_cast<size_t>(q) * n, n) / std::sqrt(static_cast<float>(n));
        const float m = *std::max_element(s.begin(), s.end());
        float sum = 0.0f;
        for (float& v : s) sum += v = std::exp(v - m);
        float* o = out.data() + static_cast<size_t>(q) * n;
        for (size_t i = 0; i < n_states; ++i)
            for (int j = 0; j < n; ++j) o[j] += s[i] / sum * states[i][static_cast<size_t>(j)];
    }
    return out;
}

// Mixes a message from the previous loop pass into a layer input
Inkling2RefEngine::Vec Inkling2RefEngine::control(const Vec& cur, const float* message, const Layer& l, int ctrl) const {
    const int n = cfg_.n_embd;
    Vec both(static_cast<size_t>(n) * 2);
    rms_norm(cur.data(), nullptr, both.data(), n, kMixEps);
    rms_norm(message, nullptr, both.data() + n, n, kMixEps);
    Vec g(static_cast<size_t>(l.ctrl_down[ctrl].rows)), gain(static_cast<size_t>(n)), forget(static_cast<size_t>(n)), out(static_cast<size_t>(n));
    matvec(l.ctrl_down[ctrl], both.data(), g.data());
    matvec(l.ctrl_gain[ctrl], g.data(), gain.data());
    matvec(l.ctrl_forget[ctrl], g.data(), forget.data());
    for (size_t i = 0; i < out.size(); ++i) out[i] = cur[i] - std::tanh(forget[i]) * cur[i] + std::tanh(gain[i]) * message[i];
    return out;
}

// Causal depthwise convolution with a residual. `taps` adds input-dependent taps, [conv_k] per head.
void Inkling2RefEngine::convolve(Vec& x, const Tensor& w, const Vec* taps, Vec& hist) const {
    const int k = cfg_.conv_k;
    const size_t n = x.size();
    const size_t head = taps ? n / (taps->size() / k) : 0;
    const float scale = 1.0f / std::sqrt(static_cast<float>((taps ? 2 : 1) * k + 1));
    Vec out(n);
    for (size_t c = 0; c < n; ++c) {
        float s = x[c];
        for (int j = 0; j < k; ++j) { // j = 0 is the oldest input
            const float v = j == k - 1 ? x[c] : hist[static_cast<size_t>(j) * n + c];
            s += v * w.f32()[c * k + j];
            if (taps) s += v * (*taps)[c / head * k + (k - 1 - j)]; // dynamic taps are ordered by lag
        }
        out[c] = s * scale;
    }
    std::copy(hist.begin() + static_cast<std::ptrdiff_t>(n), hist.end(), hist.begin());
    std::copy(x.begin(), x.end(), hist.end() - static_cast<std::ptrdiff_t>(n));
    x = std::move(out);
}

Inkling2RefEngine::Vec Inkling2RefEngine::attention(const Layer& l, Slot& s, const Vec in[3]) const {
    const int H = cfg_.n_head, HK = cfg_.n_head_kv, D = cfg_.head_dim, R = cfg_.n_rel;
    Vec q(static_cast<size_t>(H) * D), k(static_cast<size_t>(HK) * D), v(k.size()), r(static_cast<size_t>(H) * R), sink(static_cast<size_t>(H)), gate(q.size());
    matvec(l.q, in[0].data(), q.data());
    matvec(l.k, in[1].data(), k.data());
    matvec(l.v, in[2].data(), v.data());
    matvec(l.rel, in[0].data(), r.data());
    matvec(l.sink, in[0].data(), sink.data());
    matvec(l.gate, in[0].data(), gate.data());

    Vec kt, vt;
    if (!l.is_swa) {
        kt.resize(static_cast<size_t>(l.k_dyn.rows));
        vt.resize(static_cast<size_t>(l.v_dyn.rows));
        matvec(l.k_dyn, in[1].data(), kt.data());
        matvec(l.v_dyn, in[2].data(), vt.data());
    }
    convolve(k, l.k_conv, l.is_swa ? nullptr : &kt, s.k_hist);
    convolve(v, l.v_conv, l.is_swa ? nullptr : &vt, s.v_hist);

    const float tau = l.is_swa ? 1.0f : 1.0f + cfg_.log_alpha * std::log(std::max(1.0f, static_cast<float>(pos_ + 1) / cfg_.log_floor));
    for (int h = 0; h < H; ++h) {
        float* qh = q.data() + static_cast<size_t>(h) * D;
        float* rh = r.data() + static_cast<size_t>(h) * R;
        for (int i = 0; i < D; ++i) qh[i] *= l.q_clip.f32()[h * D + i];
        for (int i = 0; i < R; ++i) rh[i] *= l.rel_clip.f32()[h * R + i];
        clip_norm(qh, D, cfg_.qk_clip);
        clip_norm(rh, R, cfg_.rel_clip);
        for (int i = 0; i < D; ++i) qh[i] *= tau;
        for (int i = 0; i < R; ++i) rh[i] *= tau;
    }
    for (int h = 0; h < HK; ++h) {
        clip_norm(k.data() + static_cast<size_t>(h) * D, D, cfg_.qk_clip);
        Vec t(v.begin() + h * D, v.begin() + (h + 1) * D);
        rms_norm(t.data(), nullptr, v.data() + static_cast<size_t>(h) * D, D, cfg_.rms_eps);
    }
    s.k.insert(s.k.end(), k.begin(), k.end());
    s.v.insert(s.v.end(), v.begin(), v.end());

    const int extent = l.is_swa ? cfg_.n_swa : cfg_.rel_extent;
    const int first = l.is_swa ? std::max(0, pos_ - cfg_.n_swa + 1) : 0;
    Vec o(q.size(), 0.0f);
    cpu_parallel_items(H, [&](int hb, int he) {
        Vec score(static_cast<size_t>(pos_ - first + 1));
        for (int h = hb; h < he; ++h) {
            const size_t kv = static_cast<size_t>(h / (H / HK)) * D;
            float m = sink[static_cast<size_t>(h)]; // the sink competes in the softmax but contributes no value
            for (int p = first; p <= pos_; ++p) {
                const int d = pos_ - p;
                float x = dot(q.data() + static_cast<size_t>(h) * D, s.k.data() + static_cast<size_t>(p) * HK * D + kv, D) / std::sqrt(static_cast<float>(D));
                if (d < extent) x += dot(l.rel_bias.f32() + static_cast<size_t>(d) * R, r.data() + static_cast<size_t>(h) * R, R);
                score[static_cast<size_t>(p - first)] = x;
                m = std::max(m, x);
            }
            float sum = std::exp(sink[static_cast<size_t>(h)] - m);
            for (float& x : score) sum += x = std::exp(x - m);
            float* oh = o.data() + static_cast<size_t>(h) * D;
            for (int p = first; p <= pos_; ++p) {
                const float a = score[static_cast<size_t>(p - first)] / sum;
                const float* vp = s.v.data() + static_cast<size_t>(p) * HK * D + kv;
                for (int i = 0; i < D; ++i) oh[i] += a * vp[i];
            }
        }
    });

    for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoid(gate[i]);
    Vec out(static_cast<size_t>(cfg_.n_embd));
    matvec(l.o, o.data(), out.data());
    convolve(out, l.attn_conv, nullptr, s.attn_hist);
    return out;
}

Inkling2RefEngine::Vec Inkling2RefEngine::moe(int layer, const Vec& x) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    const int E = cfg_.n_expert, F = cfg_.n_ff, N = cfg_.n_embd;
    Vec p(static_cast<size_t>(E)), rank(static_cast<size_t>(E));
    matvec(l.router, x.data(), p.data());
    for (int e = 0; e < E; ++e) {
        p[static_cast<size_t>(e)] = sigmoid(p[static_cast<size_t>(e)]);
        rank[static_cast<size_t>(e)] = p[static_cast<size_t>(e)] + l.router_bias.f32()[e]; // the bias affects selection only
    }
    std::vector<int> ids(static_cast<size_t>(E));
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + cfg_.n_expert_used, ids.end(), [&](int a, int b) { return rank[static_cast<size_t>(a)] > rank[static_cast<size_t>(b)]; });
    ids.resize(static_cast<size_t>(cfg_.n_expert_used));
    float sum = 1e-20f;
    for (int e : ids) sum += p[static_cast<size_t>(e)];

    Vec out(static_cast<size_t>(N), 0.0f), gu(static_cast<size_t>(F) * 2), h(static_cast<size_t>(F)), y(static_cast<size_t>(N));
    for (int e : ids) {
        ++expert_uses_[static_cast<size_t>(layer) * E + e];
        const float s1 = l.gate_up_scale.data ? l.gate_up_scale.f32()[e] : 1.0f;
        const float s2 = l.down_scale.data ? l.down_scale.f32()[e] : 1.0f;
        const float w = p[static_cast<size_t>(e)] / sum * cfg_.expert_scale * s2;
        matvec(l.gate_up, x.data(), gu.data(), e * 2 * F, 2 * F);
        for (int i = 0; i < F; ++i) {
            const float g = gu[static_cast<size_t>(i)] * s1, u = gu[static_cast<size_t>(F + i)] * s1;
            h[static_cast<size_t>(i)] = cfg_.situ_beta * std::tanh(g / cfg_.situ_beta) * sigmoid(g) * cfg_.situ_linear_beta * std::tanh(u / cfg_.situ_linear_beta);
        }
        matvec(l.down, h.data(), y.data(), e * N, N);
        for (int i = 0; i < N; ++i) out[static_cast<size_t>(i)] += w * y[static_cast<size_t>(i)];
    }
    return out;
}

Inkling2RefEngine::Vec Inkling2RefEngine::run_layer(int layer, int slot, Vec cur, std::vector<Vec>& blocks, const Vec* messages) {
    const Layer& l = layers_[static_cast<size_t>(layer)];
    Slot& s = slots_[static_cast<size_t>(slot)];
    const int n = cfg_.n_embd;
    const auto message = [&](int c) { return messages->data() + static_cast<size_t>(c) * n; };

    // Sliding-window layers mix one attention input, full-attention layers one each for Q, K and V
    Vec in[3] = {cur, cur, cur};
    if (l.attn_query.data) {
        const int nq = l.is_swa ? 1 : 3;
        const Vec m = mix(blocks, cur, l.attn_query.f32(), nq);
        for (int j = 0; j < 3; ++j) {
            const auto b = m.begin() + static_cast<std::ptrdiff_t>(nq == 1 ? 0 : j) * n;
            in[j].assign(b, b + n);
        }
    }
    for (int j = 0; j < 3; ++j) {
        if (messages) in[j] = control(in[j], message(j), l, j);
        const Vec t = in[j];
        rms_norm(t.data(), l.norm[j].f32(), in[j].data(), n, cfg_.rms_eps);
    }

    Vec h = attention(l, s, in);
    // The first layer of a block starts a new stream; the old one joins the blocks that later layers mix
    if (layer % cfg_.block_size == 0) blocks.push_back(std::move(cur));
    else for (size_t i = 0; i < h.size(); ++i) h[i] += cur[i];

    Vec x = mix(blocks, h, l.ffn_query.f32(), 1);
    if (messages) x = control(x, message(kFfn), l, kFfn);
    Vec xn(x.size());
    rms_norm(x.data(), l.ffn_norm.f32(), xn.data(), n, cfg_.rms_eps);
    Vec y = moe(layer, xn);
    convolve(y, l.ffn_conv, nullptr, s.ffn_hist);
    for (size_t i = 0; i < h.size(); ++i) h[i] += y[i];
    return h;
}

std::vector<float> Inkling2RefEngine::forward(uint32_t token, bool want_logits) {
    const int n = cfg_.n_embd;
    if (token >= static_cast<uint32_t>(cfg_.vocab)) return {};
    Vec e(static_cast<size_t>(n)), cur(static_cast<size_t>(n));
    dequantize_row(tok_embd_.type, tok_embd_.data, token, n, e.data());
    rms_norm(e.data(), tok_norm_.f32(), cur.data(), n, cfg_.rms_eps);

    std::vector<Vec> blocks;
    for (int i = 0; i < cfg_.loop_start; ++i) cur = run_layer(i, i, std::move(cur), blocks, nullptr);

    // Every pass starts again from the prelude, and hears about the previous pass only through its messages
    const Vec prelude = cur;
    const std::vector<Vec> prelude_blocks = blocks;
    const int core = cfg_.loop_end - cfg_.loop_start;
    for (int pass = 0; pass < cfg_.loop_count; ++pass) {
        std::vector<Vec> bank;
        Vec bank_out;
        if (pass > 0) {
            bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size() + 1), blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int i = cfg_.loop_start; i < cfg_.loop_end; ++i) {
            const int slot = pass == 0 ? i : cfg_.n_layer + (pass - 1) * core + (i - cfg_.loop_start);
            Vec messages;
            if (pass > 0) messages = mix(bank, bank_out, layers_[static_cast<size_t>(i)].msg_query.f32(), kCtrlCount);
            cur = run_layer(i, slot, std::move(cur), blocks, pass > 0 ? &messages : nullptr);
        }
    }
    for (int i = cfg_.loop_end; i < cfg_.n_layer; ++i) cur = run_layer(i, i, std::move(cur), blocks, nullptr);
    ++pos_;
    if (!want_logits) return {};

    const Vec m = mix(blocks, cur, out_query_.f32(), 1);
    rms_norm(m.data(), out_norm_.f32(), cur.data(), n, cfg_.rms_eps);
    Vec logits(static_cast<size_t>(cfg_.vocab));
    matvec(out_, cur.data(), logits.data(), 0, cfg_.vocab);
    if (cfg_.logit_cap > 0.0f) for (float& x : logits) x = cfg_.logit_cap * std::tanh(x / cfg_.logit_cap);
    return logits;
}

} // namespace fermi
