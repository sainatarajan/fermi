#include "fermi/vram_slab.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace fermi {

VramSlabCache::~VramSlabCache() {
    destroy();
}

bool VramSlabCache::init(size_t n_slabs, size_t slab_bytes) {
    destroy();
    const size_t total_bytes = n_slabs * slab_bytes;
    if (cudaMalloc(&d_arena_, total_bytes) != cudaSuccess) {
        d_arena_ = nullptr;
        return false;
    }
    total_slabs_ = n_slabs;
    slab_bytes_ = slab_bytes;
    borrowed_kv_slabs_ = 0;
    slots_.resize(n_slabs);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n_slabs); ++i) {
        slots_[i].slot_id = i;
        lru_.push_back(i);
        slot_to_lru_[i] = std::prev(lru_.end());
    }
    return true;
}

void VramSlabCache::destroy() {
    if (d_arena_) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    slots_.clear();
    lru_.clear();
    slot_to_lru_.clear();
    key_to_slot_.clear();
    total_slabs_ = 0;
    borrowed_kv_slabs_ = 0;
    slab_bytes_ = 0;
}

void* VramSlabCache::lookup_and_pin(ExpertKey key) {
    auto it = key_to_slot_.find(key);
    if (it == key_to_slot_.end()) {
        misses_++;
        return nullptr;
    }
    uint32_t sid = it->second;
    if (slots_[sid].borrowed_for_kv) {
        misses_++;
        return nullptr;
    }
    hits_++;
    slots_[sid].ref_count++;
    lru_.splice(lru_.begin(), lru_, slot_to_lru_[sid]);
    return d_arena_ + static_cast<size_t>(sid) * slab_bytes_;
}

void VramSlabCache::unpin(ExpertKey key) {
    auto it = key_to_slot_.find(key);
    if (it == key_to_slot_.end()) return;
    auto& slot = slots_[it->second];
    if (slot.ref_count > 0) slot.ref_count--;
}

void* VramSlabCache::insert_and_pin(ExpertKey key) {
    if (void* existing = lookup_and_pin(key)) {
        return existing;
    }
    // Scan from LRU back for an unpinned, non-borrowed slab
    for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
        uint32_t sid = *rit;
        auto& slot = slots_[sid];
        if (!slot.borrowed_for_kv && slot.ref_count == 0) {
            if (slot.occupant.has_value()) {
                key_to_slot_.erase(*slot.occupant);
                evictions_++;
            }
            slot.occupant = key;
            slot.ref_count = 1;
            key_to_slot_[key] = sid;
            lru_.splice(lru_.begin(), lru_, slot_to_lru_[sid]);
            return d_arena_ + static_cast<size_t>(sid) * slab_bytes_;
        }
    }
    return nullptr; // all active slabs pinned
}

void* VramSlabCache::borrow_tail_for_kv(size_t n_slabs) {
    if (borrowed_kv_slabs_ + n_slabs > total_slabs_) return nullptr;
    const size_t new_tail_start = total_slabs_ - (borrowed_kv_slabs_ + n_slabs);
    const size_t old_tail_start = total_slabs_ - borrowed_kv_slabs_;

    for (size_t i = new_tail_start; i < old_tail_start; ++i) {
        if (slots_[i].ref_count > 0) return nullptr;
    }
    for (size_t i = new_tail_start; i < old_tail_start; ++i) {
        auto& slot = slots_[i];
        if (slot.occupant.has_value()) {
            key_to_slot_.erase(*slot.occupant);
            slot.occupant.reset();
            evictions_++;
        }
        slot.borrowed_for_kv = true;
    }
    borrowed_kv_slabs_ += n_slabs;
    return d_arena_ + new_tail_start * slab_bytes_;
}

void VramSlabCache::return_tail_from_kv(size_t n_slabs) {
    size_t to_return = (n_slabs > borrowed_kv_slabs_) ? borrowed_kv_slabs_ : n_slabs;
    const size_t start = total_slabs_ - borrowed_kv_slabs_;
    for (size_t i = start; i < start + to_return; ++i) {
        slots_[i].borrowed_for_kv = false;
    }
    borrowed_kv_slabs_ -= to_return;
}

VramSlabStats VramSlabCache::stats() const noexcept {
    return VramSlabStats{
        total_slabs_,
        borrowed_kv_slabs_,
        key_to_slot_.size(),
        slab_bytes_,
        hits_,
        misses_,
        evictions_,
    };
}

VramBenchResult benchmark_vram_and_slab() {
    VramBenchResult res{};
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return res;
    }
    res.free_vram_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
    res.total_vram_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);

    // 1. Measure GDDR6 device-to-device bandwidth (256 MiB copy = 512 MiB traffic)
    constexpr size_t kCopyBytes = 256ULL * 1024ULL * 1024ULL;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    if (cudaMalloc(&d_src, kCopyBytes) == cudaSuccess && cudaMalloc(&d_dst, kCopyBytes) == cudaSuccess) {
        cudaMemset(d_src, 1, kCopyBytes);
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaMemcpy(d_dst, d_src, kCopyBytes, cudaMemcpyDeviceToDevice); // warmup
        cudaDeviceSynchronize();
        cudaEventRecord(ev0);
        constexpr int kIters = 20;
        for (int i = 0; i < kIters; ++i) {
            cudaMemcpy(d_dst, d_src, kCopyBytes, cudaMemcpyDeviceToDevice);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        // D2D memcpy reads + writes kCopyBytes => 2 * kCopyBytes total DRAM traffic
        res.measured_gddr6_gb_s = (2.0 * static_cast<double>(kCopyBytes) * kIters / 1e9) / (ms / 1000.0);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    if (d_src) cudaFree(d_src);
    if (d_dst) cudaFree(d_dst);

    // 2. Measure PCIe Gen 4 x8 pinned H2D bandwidth (256 MiB)
    void* h_pin = nullptr;
    void* d_buf = nullptr;
    if (cudaHostAlloc(&h_pin, kCopyBytes, cudaHostAllocDefault) == cudaSuccess &&
        cudaMalloc(&d_buf, kCopyBytes) == cudaSuccess) {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaMemcpy(d_buf, h_pin, kCopyBytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        cudaEventRecord(ev0);
        constexpr int kIters = 10;
        for (int i = 0; i < kIters; ++i) {
            cudaMemcpy(d_buf, h_pin, kCopyBytes, cudaMemcpyHostToDevice);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        res.measured_pcie_h2d_gb_s = (static_cast<double>(kCopyBytes) * kIters / 1e9) / (ms / 1000.0);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    if (h_pin) cudaFreeHost(h_pin);
    if (d_buf) cudaFree(d_buf);

    // 3. Functional test of VramSlabCache (LRU + pin + elastic KV borrowing)
    VramSlabCache cache;
    constexpr size_t kSlabBytes = 12288ULL * 136ULL; // exact Qwen4 IQ4_XS expert size (~1.671 MB)
    if (cache.init(128, kSlabBytes)) {
        void* p0 = cache.insert_and_pin(ExpertKey{0, 1});
        void* p1 = cache.insert_and_pin(ExpertKey{0, 2});
        void* p0_hit = cache.lookup_and_pin(ExpertKey{0, 1});
        cache.unpin(ExpertKey{0, 1});
        cache.unpin(ExpertKey{0, 1});
        cache.unpin(ExpertKey{0, 2});
        void* kv_ptr = cache.borrow_tail_for_kv(16);
        auto st = cache.stats();
        cache.return_tail_from_kv(16);
        res.slab_test_passed = (p0 != nullptr && p1 != nullptr && p0_hit == p0 &&
                                kv_ptr != nullptr && st.borrowed_kv_slabs == 16 && st.hits >= 1);
    }
    return res;
}

} // namespace fermi
