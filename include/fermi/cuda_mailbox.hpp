#pragma once

#include <cstdint>

namespace fermi {

struct alignas(64) MailboxState {
    volatile uint32_t gpu_seq;
    uint32_t pad0[15];
    volatile uint32_t host_seq;
    uint32_t pad1[15];
    volatile uint32_t layer_id;
    volatile uint32_t n_tokens;
    volatile uint32_t routed_experts[8 * 8]; // up to T=8 tokens x top-8 experts
};

struct MailboxBenchResult {
    int n_layers = 40;
    int iters = 50;
    double avg_roundtrip_us = 0.0;
    double total_40layer_ms = 0.0;
    bool ok = false;
};

// Benchmarks Windows WDDM GPU -> Host -> GPU mapped-memory doorbell latency
// across 40 simulated MoE layers without cudaStreamSynchronize() in the loop.
MailboxBenchResult benchmark_cuda_mailbox(int n_layers = 40, int iters = 25);

} // namespace fermi
