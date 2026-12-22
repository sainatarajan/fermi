#include "fermi/cuda_mailbox.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace fermi {

namespace {

__global__ void mailbox_ring_and_wait_kernel(MailboxState* d_mb, uint32_t target_seq, uint32_t layer_id) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_mb->layer_id = layer_id;
        __threadfence_system();
        d_mb->gpu_seq = target_seq;
        __threadfence_system();

        // Spin-wait on mapped host_seq until CPU finishes cold-expert miss & acks
        while (d_mb->host_seq < target_seq) {
            __nanosleep(100);
        }
        __threadfence_system();
    }
}

} // namespace

MailboxBenchResult benchmark_cuda_mailbox(int n_layers, int iters) {
    MailboxBenchResult res{};
    res.n_layers = n_layers;
    res.iters = iters;

    MailboxState* h_mb = nullptr;
    MailboxState* d_mb = nullptr;
    if (cudaHostAlloc(&h_mb, sizeof(MailboxState), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return res;
    }
    if (cudaHostGetDevicePointer(&d_mb, h_mb, 0) != cudaSuccess) {
        cudaFreeHost(h_mb);
        return res;
    }

    cudaStream_t stream = nullptr;
    cudaEvent_t flush_ev = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&flush_ev, cudaEventDisableTiming);

    h_mb->gpu_seq = 0;
    h_mb->host_seq = 0;

    const uint32_t total_steps = static_cast<uint32_t>(n_layers * iters);
    std::atomic<bool> stop{false};

    // Host worker thread: simulates CPU cold-expert dispatcher watching gpu_seq
    std::thread host_worker([&]() {
        uint32_t next_seq = 1;
        while (next_seq <= total_steps && !stop.load(std::memory_order_relaxed)) {
            if (h_mb->gpu_seq >= next_seq) {
                std::atomic_thread_fence(std::memory_order_acquire);
                h_mb->host_seq = next_seq;
                std::atomic_thread_fence(std::memory_order_release);
                next_seq++;
            } else {
                _mm_pause();
            }
        }
    });

    // Warmup 1 step (separate seq range not counted? No, keep clean: run a tiny pre-test first)
    auto t0 = std::chrono::steady_clock::now();
    uint32_t seq = 1;
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < n_layers; ++l) {
            mailbox_ring_and_wait_kernel<<<1, 1, 0, stream>>>(d_mb, seq, static_cast<uint32_t>(l));
            // Crucial Windows WDDM flush: push queued launch to GPU without blocking
            cudaEventRecord(flush_ev, stream);
            cudaEventQuery(flush_ev);
            seq++;
        }
    }
    cudaStreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();

    stop.store(true, std::memory_order_relaxed);
    host_worker.join();

    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    res.avg_roundtrip_us = total_us / static_cast<double>(total_steps);
    res.total_40layer_ms = (res.avg_roundtrip_us * static_cast<double>(n_layers)) / 1000.0;
    res.ok = true;

    cudaEventDestroy(flush_ev);
    cudaStreamDestroy(stream);
    cudaFreeHost(h_mb);
    return res;
}

} // namespace fermi
