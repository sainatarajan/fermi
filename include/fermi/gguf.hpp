#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace fermi {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    NVFP4   = 40,
};

const char* ggml_type_name(GgmlType t) noexcept;
uint64_t ggml_type_block_size(GgmlType t) noexcept;
uint64_t ggml_type_byte_size(GgmlType t) noexcept;

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    std::array<uint64_t, 4> dims{1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t rel_offset = 0;   // offset from data_offset
    uint64_t abs_offset = 0;   // offset from file start
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;
};

struct GgufSummary {
    uint32_t version = 0;
    uint64_t file_size_bytes = 0;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    std::string architecture;
    uint64_t block_count = 0;
    uint64_t embedding_length = 0;
    uint64_t expert_count = 0;
    uint64_t expert_used_count = 0;
    uint64_t expert_ffn_length = 0;
    uint64_t nextn_predict_layers = 0;
    std::unordered_map<std::string, double> numbers; // every other scalar number or bool, by full key
};

class GgufMappedFile {
public:
    GgufMappedFile() = default;
    ~GgufMappedFile();

    GgufMappedFile(const GgufMappedFile&) = delete;
    GgufMappedFile& operator=(const GgufMappedFile&) = delete;

    // Zero-copy mmap of a GGUF shard (pageable on Windows, zero disk duplication)
    bool open(const std::string& path, bool map_entire_file = true);
    void close();

    const GgufSummary& summary() const noexcept { return summary_; }
    const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }
    const GgufTensorInfo* find_tensor(const std::string& name) const noexcept;
    const uint8_t* tensor_data(const GgufTensorInfo& t) const noexcept;

    std::unordered_map<GgmlType, uint64_t> bytes_by_type() const;

private:
    bool parse_header(const uint8_t* base, size_t max_bytes);

    std::string path_;
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
    const uint8_t* mapped_base_ = nullptr;
    size_t mapped_size_ = 0;

    GgufSummary summary_{};
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

// Native Windows FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS Direct-IO reader
// for Qwen4 Shard-2 PLE/Engram (per_layer_token_embd.weight) with bounded hot-row LRU.
class DirectIoPleTable {
public:
    explicit DirectIoPleTable(size_t max_cache_bytes = 96ULL * 1024ULL * 1024ULL);
    ~DirectIoPleTable();

    DirectIoPleTable(const DirectIoPleTable&) = delete;
    DirectIoPleTable& operator=(const DirectIoPleTable&) = delete;

    bool open(const std::string& shard2_path);
    void close();

    // Reads raw quantized bytes for one token row (from LRU cache or 4 KiB-aligned Direct-IO)
    bool read_token_row(uint32_t token_id, std::vector<uint8_t>& out_row);

    // High-throughput IOCP overlapped Direct-IO batch read (QD=64) for sorted unique token IDs.
    // Writes unique_ids.size() * row_bytes_ bytes into out_flat; out_ok[i] is 1 on success.
    bool read_token_rows_batch(
        const std::vector<uint32_t>& unique_ids,
        std::vector<uint8_t>& out_flat,
        std::vector<uint8_t>& out_ok);

    uint64_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t vocab_size() const noexcept { return vocab_size_; }
    uint64_t cache_hits() const noexcept { return cache_hits_; }
    uint64_t cache_misses() const noexcept { return cache_misses_; }
    const GgufTensorInfo* ple_tensor() const noexcept { return ple_tensor_ ? &(*ple_tensor_) : nullptr; }

private:
    size_t max_cache_bytes_;
    size_t current_cache_bytes_ = 0;

    void* direct_handle_ = nullptr;
    void* direct_ov_handle_ = nullptr;
    void* iocp_handle_ = nullptr;
    uint8_t* aligned_buf_ = nullptr;
    size_t aligned_buf_size_ = 0;
    uint64_t file_size_ = 0;

    std::optional<GgufTensorInfo> ple_tensor_;
    uint64_t row_bytes_ = 0;
    uint64_t vocab_size_ = 0;

    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;

    struct LruEntry {
        uint32_t token_id;
        std::vector<uint8_t> data;
    };
    std::list<LruEntry> lru_;
    std::unordered_map<uint32_t, std::list<LruEntry>::iterator> index_;
};

} // namespace fermi
