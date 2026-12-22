#pragma once

#include "fermi/cpu_quant_vnni.hpp"
#include "fermi/dense_ops.hpp"
#include "fermi/gguf.hpp"

#include <cstdint>

namespace fermi {

// SM 8.9 CUDA GEMV dispatch for all Qwen4 dense & expert quant types (T=1 decode fast path)
bool cuda_gemv_any(
    GgmlType type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* d_x,
    float* d_y,
    void* stream = nullptr,
    bool prequant = false);

// Fused multi-token (T=1..4) weight-reuse CUDA GEMV (reads each weight block ONCE for all T tokens!)
bool cuda_gemv_any_t(
    GgmlType type,
    const void* d_W_base,
    int row_offset,
    int n_rows,
    int n_cols,
    const float* d_X,
    float* d_Y,
    int T,
    void* stream = nullptr,
    bool prequant = false);

// Hyper-Connection ops on GPU
void cuda_rms_norm_batched(const float* d_R, const float* d_w, float* d_out, int n_streams, int n_embd, float eps, void* stream);
void cuda_silu_scale(float* d_x, int n, float scale, void* stream);
void cuda_hc_gate_mean(const float* d_xn, const float* d_gate, float* d_mixed, int hc, int n_embd, void* stream);
void cuda_gr_write(float* d_R, const float* d_block_out, const float* d_inject, int hc, int n_embd, void* stream);

// GDN recurrent layer ops on GPU (30 layers)
void cuda_gdn_conv_silu(
    float* d_conv_state,
    const float* d_qkv_in,
    const float* d_kw,
    float* d_h_out,
    int channels,
    int d_conv,
    void* stream);

void cuda_gdn_l2_norm_qk(float* d_h, int h_k, int S, float eps, void* stream);

void cuda_gdn_step_and_norm(
    float* d_state,         // [h_v, S, S]
    const float* d_h,       // [q(h_k*S), k(h_k*S), v(h_v*S)]
    const float* d_z,       // [h_v*S]
    const float* d_ba,      // [beta_raw(32), alpha_raw(32)]
    const float* d_ssm_a,   // [32]
    const float* d_dt_bias, // [32]
    const float* d_ssm_norm,// [128]
    float* d_o_out,         // [h_v*S]
    int h_k,
    int h_v,
    int S,
    float eps,
    void* stream);

// QSA full-attention layer ops on GPU (10 layers, fp16 KV cache in VRAM)
void cuda_qsa_prep_qkv(
    const float* d_qg,      // [16 * 512]
    const float* d_k_in,    // [2 * 256]
    const float* d_v_in,    // [2 * 256]
    const float* d_q_norm,  // [256]
    const float* d_k_norm,  // [256]
    float* d_q_out,         // [16 * 256]
    float* d_g_out,         // [16 * 256]
    uint16_t* d_k_cache,    // [max_seq, 2, 256] fp16
    uint16_t* d_v_cache,    // [max_seq, 2, 256] fp16
    int pos,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float rope_theta,
    float eps,
    void* stream);

void cuda_qsa_gqa_attend_gate(
    const float* d_q,
    const float* d_g,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_out,
    int n_kv,
    int n_head,
    int n_head_kv,
    int head_dim,
    void* stream);

// Elementwise / MoE helpers on GPU
void cuda_silu_mul(const float* d_gate, const float* d_up, float* d_out, int n, void* stream);
void cuda_vec_add_scaled(float* d_dst, const float* d_src, float scale, int n, void* stream);
void cuda_vec_add_sigmoid_dot(float* d_dst, const float* d_src, const float* d_x, const float* d_w, int n, void* stream);
void cuda_argmax_f32(const float* d_logits, int n, uint32_t* d_out_idx, void* stream);

// Fused T-token (T <= 4) GDN verify step with inline state snapshots (1x VRAM load of S instead of 5x!)
void cuda_gdn_verify_t(
    float* d_conv_state,
    float* d_ssm_state,
    float* d_conv_snap0, float* d_conv_snap1, float* d_conv_snap2,
    float* d_ssm_snap0,  float* d_ssm_snap1,  float* d_ssm_snap2,
    const float* d_qkvz,      // [T, 12288]
    const float* d_ba,        // [T, 64]
    const float* d_conv_w,    // [8192, 4]
    const float* d_ssm_a,     // [32]
    const float* d_dt_bias,   // [32]
    const float* d_ssm_norm,  // [128]
    float* d_h_gdn_buf,       // [T, 8192]
    float* d_o_out,           // [T, 4096]
    int T, int conv_c, int conv_k, int h_k, int h_v, int S, float eps, void* stream);

} // namespace fermi
