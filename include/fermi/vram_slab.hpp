#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace fermi {

struct ExpertKey {
    uint16_t layer_id;
    uint16_t expert_id;

    bool operator==(const ExpertKey& o) const noexcept {
        return layer_id == o.layer_id && expert_id == o.expert_id;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const noexcept {
        return (static_cast<size_t>(k.layer_id) << 16) | static_cast<size_t>(k.expert_id);
    }
};

struct VramSlabStats {
    size_t total_slabs = 0;
    size_t borrowed_kv_slabs = 0;
    size_t resident_experts = 0;
    size_t slab_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
};

// Unified VRAM Expert Slab Cache with O(1) LRU, ref-counting, and elastic tail borrowing for KV pages.
class VramSlabCache {
public:
    VramSlabCache() = default;
    ~VramSlabCache();

    VramSlabCache(const VramSlabCache&) = delete;
    VramSlabCache& operator=(const VramSlabCache&) = delete;

    // Allocates a contiguous VRAM arena for `n_slabs` of `slab_bytes` each.
    bool init(size_t n_slabs, size_t slab_bytes);
    void destroy();

    // Lookup + pin (increments ref_count so in-flight GPU kernels cannot have their expert evicted).
    void* lookup_and_pin(ExpertKey key);
    void unpin(ExpertKey key);

    // Allocates/evicts an LRU unpinned slab for `key` (returns device pointer, pinned with ref_count=1).
    void* insert_and_pin(ExpertKey key);

    // Elastic VRAM sharing: borrow `n` tail slabs for KV cache (evicting unpinned experts if needed).
    void* borrow_tail_for_kv(size_t n_slabs);
    void return_tail_from_kv(size_t n_slabs);

    VramSlabStats stats() const noexcept;

private:
    struct SlabSlot {
        uint32_t slot_id = 0;
        uint32_t ref_count = 0;
        bool borrowed_for_kv = false;
        std::optional<ExpertKey> occupant;
    };

    uint8_t* d_arena_ = nullptr;
    size_t total_slabs_ = 0;
    size_t borrowed_kv_slabs_ = 0;
    size_t slab_bytes_ = 0;

    std::vector<SlabSlot> slots_;
    std::list<uint32_t> lru_; // front = MRU, back = LRU
    std::unordered_map<uint32_t, std::list<uint32_t>::iterator> slot_to_lru_;
    std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> key_to_slot_;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

struct VramBenchResult {
    double free_vram_mib = 0.0;
    double total_vram_mib = 0.0;
    double measured_gddr6_gb_s = 0.0;
    double measured_pcie_h2d_gb_s = 0.0;
    bool slab_test_passed = false;
};

VramBenchResult benchmark_vram_and_slab();

} // namespace fermi
