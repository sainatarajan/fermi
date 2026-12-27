#include "fermi/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#endif

namespace fermi {

const char* ggml_type_name(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S: return "IQ1_S";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ2_S: return "IQ2_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";
        case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";
        case GgmlType::F64: return "F64";
        case GgmlType::IQ1_M: return "IQ1_M";
        case GgmlType::BF16: return "BF16";
        case GgmlType::NVFP4: return "NVFP4";
        default: return "UNKNOWN";
    }
}

uint64_t ggml_type_block_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:
            return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
            return 32;
        case GgmlType::NVFP4:
            return 64;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:
            return 256;
        default:
            return 1;
    }
}

uint64_t ggml_type_byte_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q4_1:    return 20;
        case GgmlType::Q5_0:    return 22;
        case GgmlType::Q5_1:    return 24;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q8_1:    return 36;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::IQ1_M:   return 56;
        case GgmlType::NVFP4:   return 36;
        default:                return 0;
    }
}

namespace {

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    bool ok(size_t n) const noexcept { return static_cast<size_t>(end - ptr) >= n; }

    template <typename T>
    bool read(T& out) noexcept {
        if (!ok(sizeof(T))) return false;
        std::memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !ok(static_cast<size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return true;
    }

    bool skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: { uint8_t x; return read(x); }
            case 2: case 3:         { uint16_t x; return read(x); }
            case 4: case 5: case 6: { uint32_t x; return read(x); }
            case 10: case 11: case 12: { uint64_t x; return read(x); }
            case 8: { std::string s; return read_string(s); }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read(elem_type) || !read(count)) return false;
                if (elem_type == 8 || elem_type == 9) {
                    for (uint64_t i = 0; i < count; ++i) {
                        if (!skip_value(elem_type)) return false;
                    }
                    return true;
                }
                size_t elem_sz = 0;
                if (elem_type == 0 || elem_type == 1 || elem_type == 7) elem_sz = 1;
                else if (elem_type == 2 || elem_type == 3) elem_sz = 2;
                else if (elem_type == 4 || elem_type == 5 || elem_type == 6) elem_sz = 4;
                else if (elem_type == 10 || elem_type == 11 || elem_type == 12) elem_sz = 8;
                else return false;
                size_t total = static_cast<size_t>(count) * elem_sz;
                if (!ok(total)) return false;
                ptr += total;
                return true;
            }
            default:
                return false;
        }
    }

    bool read_uint_scalar(uint32_t vtype, uint64_t& out) {
        switch (vtype) {
            case 0: { uint8_t v; if (!read(v)) return false; out = v; return true; }
            case 2: { uint16_t v; if (!read(v)) return false; out = v; return true; }
            case 4: { uint32_t v; if (!read(v)) return false; out = v; return true; }
            case 5: { int32_t v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            case 10: { return read(out); }
            case 11: { int64_t v; if (!read(v)) return false; out = static_cast<uint64_t>(v); return true; }
            default: return skip_value(vtype);
        }
    }
};

static std::wstring utf8_to_wide(const std::string& s) {
#ifdef _WIN32
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), len);
    return w;
#else
    return {};
#endif
}

} // namespace

GgufMappedFile::~GgufMappedFile() {
    close();
}

bool GgufMappedFile::open(const std::string& path, bool map_entire_file) {
    close();
    path_ = path;
#ifdef _WIN32
    std::wstring wpath = utf8_to_wide(path);
    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        std::cerr << "[gguf] Failed to open: " << path << "\n";
        return false;
    }
    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(hf, &fsize) || fsize.QuadPart <= 0) {
        CloseHandle(hf);
        return false;
    }
    summary_.file_size_bytes = static_cast<uint64_t>(fsize.QuadPart);

    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        return false;
    }
    size_t to_map = map_entire_file
        ? static_cast<size_t>(summary_.file_size_bytes)
        : static_cast<size_t>(std::min<uint64_t>(summary_.file_size_bytes, 64ULL * 1024ULL * 1024ULL));

    void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, to_map);
    if (!view) {
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }

    file_handle_ = hf;
    mapping_handle_ = hm;
    mapped_base_ = static_cast<const uint8_t*>(view);
    mapped_size_ = to_map;
    return parse_header(mapped_base_, mapped_size_);
#else
    return false;
#endif
}

void GgufMappedFile::close() {
#ifdef _WIN32
    if (mapped_base_) {
        UnmapViewOfFile(mapped_base_);
        mapped_base_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#endif
    mapped_size_ = 0;
    tensors_.clear();
    name_to_idx_.clear();
    summary_ = GgufSummary{};
}

bool GgufMappedFile::parse_header(const uint8_t* base, size_t max_bytes) {
    Cursor c{base, base + max_bytes};
    uint32_t magic = 0;
    if (!c.read(magic) || magic != 0x46554747U) { // "GGUF"
        std::cerr << "[gguf] Invalid magic in " << path_ << "\n";
        return false;
    }
    if (!c.read(summary_.version) || summary_.version < 2 || summary_.version > 3) {
        std::cerr << "[gguf] Unsupported GGUF version: " << summary_.version << "\n";
        return false;
    }
    if (!c.read(summary_.tensor_count) || !c.read(summary_.kv_count)) return false;

    summary_.alignment = 32;
    for (uint64_t i = 0; i < summary_.kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!c.read_string(key) || !c.read(vtype)) return false;

        if (key == "general.architecture" && vtype == 8) {
            if (!c.read_string(summary_.architecture)) return false;
        } else if (key == "general.alignment") {
            if (!c.read_uint_scalar(vtype, summary_.alignment)) return false;
        } else if (key.ends_with(".block_count")) {
            if (!c.read_uint_scalar(vtype, summary_.block_count)) return false;
        } else if (key.ends_with(".embedding_length")) {
            if (!c.read_uint_scalar(vtype, summary_.embedding_length)) return false;
        } else if (key.ends_with(".expert_count")) {
            if (!c.read_uint_scalar(vtype, summary_.expert_count)) return false;
        } else if (key.ends_with(".expert_used_count")) {
            if (!c.read_uint_scalar(vtype, summary_.expert_used_count)) return false;
        } else if (key.ends_with(".expert_feed_forward_length")) {
            if (!c.read_uint_scalar(vtype, summary_.expert_ffn_length)) return false;
        } else if (key.ends_with(".nextn_predict_layers")) {
            if (!c.read_uint_scalar(vtype, summary_.nextn_predict_layers)) return false;
        } else if (vtype == 6) {
            float v = 0.0f;
            if (!c.read(v)) return false;
            summary_.numbers[key] = v;
        } else if (vtype == 7) {
            uint8_t v = 0;
            if (!c.read(v)) return false;
            summary_.numbers[key] = v;
        } else if (vtype == 0 || vtype == 2 || vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11) {
            uint64_t v = 0;
            if (!c.read_uint_scalar(vtype, v)) return false;
            summary_.numbers[key] = static_cast<double>(static_cast<int64_t>(v));
        } else {
            if (!c.skip_value(vtype)) return false;
        }
    }

    tensors_.reserve(static_cast<size_t>(summary_.tensor_count));
    for (uint64_t i = 0; i < summary_.tensor_count; ++i) {
        GgufTensorInfo info{};
        if (!c.read_string(info.name) || !c.read(info.n_dims)) return false;
        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < info.n_dims; ++d) {
            uint64_t dim = 1;
            if (!c.read(dim)) return false;
            if (d < 4) info.dims[d] = dim;
            n_elems *= dim;
        }
        uint32_t raw_type = 0;
        if (!c.read(raw_type) || !c.read(info.rel_offset)) return false;
        info.type = static_cast<GgmlType>(raw_type);
        info.n_elements = n_elems;
        uint64_t bs = ggml_type_block_size(info.type);
        uint64_t tsz = ggml_type_byte_size(info.type);
        info.n_bytes = (bs > 0) ? ((n_elems / bs) * tsz) : 0;

        name_to_idx_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    uint64_t header_end = static_cast<uint64_t>(c.ptr - base);
    uint64_t align = std::max<uint64_t>(summary_.alignment, 1);
    summary_.data_offset = ((header_end + align - 1) / align) * align;
    for (auto& t : tensors_) {
        t.abs_offset = summary_.data_offset + t.rel_offset;
    }
    return true;
}

const GgufTensorInfo* GgufMappedFile::find_tensor(const std::string& name) const noexcept {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* GgufMappedFile::tensor_data(const GgufTensorInfo& t) const noexcept {
    if (!mapped_base_ || t.abs_offset + t.n_bytes > mapped_size_) return nullptr;
    return mapped_base_ + t.abs_offset;
}

std::unordered_map<GgmlType, uint64_t> GgufMappedFile::bytes_by_type() const {
    std::unordered_map<GgmlType, uint64_t> m;
    for (const auto& t : tensors_) {
        m[t.type] += t.n_bytes;
    }
    return m;
}

// ---------------------------------------------------------------------------
// DirectIoPleTable (Windows FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
// ---------------------------------------------------------------------------

DirectIoPleTable::DirectIoPleTable(size_t max_cache_bytes)
    : max_cache_bytes_(max_cache_bytes) {}

DirectIoPleTable::~DirectIoPleTable() {
    close();
}

bool DirectIoPleTable::open(const std::string& shard2_path) {
    close();
    GgufMappedFile header_reader;
    if (!header_reader.open(shard2_path, /*map_entire_file=*/false)) {
        return false;
    }
    const GgufTensorInfo* ple = header_reader.find_tensor("per_layer_token_embd.weight");
    if (!ple) {
        // Fallback: pick the largest tensor in shard 2
        for (const auto& t : header_reader.tensors()) {
            if (!ple || t.n_bytes > ple->n_bytes) ple = &t;
        }
    }
    if (!ple || ple->n_dims < 2) {
        std::cerr << "[ple] No PLE tensor found in " << shard2_path << "\n";
        return false;
    }
    ple_tensor_ = *ple;
    // In GGUF, dims[0] is contiguous row width (or dims[0]*dims[1] per token for 3D [d_ple, n_layers, vocab])
    uint64_t vocab = ple->dims[ple->n_dims - 1];
    vocab_size_ = vocab;
    row_bytes_ = (vocab > 0) ? (ple->n_bytes / vocab) : 0;
    file_size_ = header_reader.summary().file_size_bytes;
    header_reader.close();

#ifdef _WIN32
    std::wstring wpath = utf8_to_wide(shard2_path);
    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        std::cerr << "[ple] Failed to open Direct-IO handle on " << shard2_path << "\n";
        return false;
    }
    direct_handle_ = hf;

    // Also open an overlapped Direct-IO handle + IOCP for QD=64 batch reads during prefill
    HANDLE hov = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
        nullptr);
    if (hov != INVALID_HANDLE_VALUE) {
        direct_ov_handle_ = hov;
        iocp_handle_ = CreateIoCompletionPort(hov, nullptr, 1, 1);
    }

    // Allocate 4 KiB-aligned scratch buffer large enough for any unaligned row span
    constexpr size_t kSector = 4096;
    aligned_buf_size_ = ((static_cast<size_t>(row_bytes_) + 2 * kSector) / kSector) * kSector;
    aligned_buf_ = static_cast<uint8_t*>(_aligned_malloc(aligned_buf_size_, kSector));
    return aligned_buf_ != nullptr;
#else
    return false;
#endif
}

void DirectIoPleTable::close() {
#ifdef _WIN32
    if (iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(iocp_handle_));
        iocp_handle_ = nullptr;
    }
    if (direct_ov_handle_) {
        CloseHandle(static_cast<HANDLE>(direct_ov_handle_));
        direct_ov_handle_ = nullptr;
    }
    if (direct_handle_) {
        CloseHandle(static_cast<HANDLE>(direct_handle_));
        direct_handle_ = nullptr;
    }
    if (aligned_buf_) {
        _aligned_free(aligned_buf_);
        aligned_buf_ = nullptr;
    }
#endif
    aligned_buf_size_ = 0;
    lru_.clear();
    index_.clear();
    current_cache_bytes_ = 0;
    ple_tensor_.reset();
}

bool DirectIoPleTable::read_token_rows_batch(
    const std::vector<uint32_t>& unique_ids,
    std::vector<uint8_t>& out_flat,
    std::vector<uint8_t>& out_ok)
{
    if (!ple_tensor_ || !direct_handle_ || row_bytes_ == 0) return false;
    const size_t n = unique_ids.size();
    out_flat.resize(n * static_cast<size_t>(row_bytes_));
    out_ok.assign(n, 0);
    if (n == 0) return true;

    // 1. Serve hits from LRU cache first and collect misses
    std::vector<size_t> misses;
    misses.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t tid = unique_ids[i];
        if (tid >= vocab_size_) continue;
        auto it = index_.find(tid);
        if (it != index_.end()) {
            cache_hits_++;
            std::memcpy(out_flat.data() + i * static_cast<size_t>(row_bytes_), it->second->data.data(), static_cast<size_t>(row_bytes_));
            out_ok[i] = 1;
        } else {
            misses.push_back(i);
        }
    }
    if (misses.empty()) return true;

#ifdef _WIN32
    if (!direct_ov_handle_ || !iocp_handle_) {
        std::vector<uint8_t> tmp;
        for (size_t idx : misses) {
            if (read_token_row(unique_ids[idx], tmp)) {
                std::memcpy(out_flat.data() + idx * static_cast<size_t>(row_bytes_), tmp.data(), static_cast<size_t>(row_bytes_));
                out_ok[idx] = 1;
            }
        }
        return true;
    }

    // 2. Issue up to 64 concurrent 4 KiB-aligned overlapped Direct-IO reads via Windows IOCP!
    constexpr size_t kMaxInFlight = 64;
    constexpr uint64_t kSector = 4096;
    const size_t slot_stride = aligned_buf_size_;
    uint8_t* pool = static_cast<uint8_t*>(_aligned_malloc(kMaxInFlight * slot_stride, kSector));
    if (!pool) return false;

    struct IoSlot {
        OVERLAPPED ov{};
        size_t req_idx = 0;
        size_t intra_off = 0;
        uint32_t tid = 0;
        uint8_t* buf = nullptr;
    };
    IoSlot slots[kMaxInFlight];
    for (size_t s = 0; s < kMaxInFlight; ++s) slots[s].buf = pool + s * slot_stride;

    auto submit_slot = [&](size_t s, size_t req_idx) -> bool {
        uint32_t tid = unique_ids[req_idx];
        const uint64_t exact_off = ple_tensor_->abs_offset + static_cast<uint64_t>(tid) * row_bytes_;
        const uint64_t aligned_off = (exact_off / kSector) * kSector;
        const uint64_t intra_off = exact_off - aligned_off;
        uint64_t read_len = ((intra_off + row_bytes_ + kSector - 1) / kSector) * kSector;
        if (aligned_off + read_len > file_size_) {
            read_len = ((file_size_ - aligned_off + kSector - 1) / kSector) * kSector;
        }
        if (read_len > slot_stride) return false;

        IoSlot& sl = slots[s];
        std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
        sl.ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        sl.ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        sl.req_idx = req_idx;
        sl.intra_off = static_cast<size_t>(intra_off);
        sl.tid = tid;

        BOOL ok = ReadFile(
            static_cast<HANDLE>(direct_ov_handle_),
            sl.buf,
            static_cast<DWORD>(read_len),
            nullptr,
            &sl.ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
        }
        return true;
    };

    size_t next_miss = 0;
    size_t in_flight = 0;
    for (size_t s = 0; s < kMaxInFlight && next_miss < misses.size(); ++s) {
        if (submit_slot(s, misses[next_miss++])) {
            in_flight++;
            cache_misses_++;
        }
    }

    while (in_flight > 0) {
        DWORD bytes_xfer = 0;
        ULONG_PTR comp_key = 0;
        LPOVERLAPPED ov_done = nullptr;
        BOOL gok = GetQueuedCompletionStatus(
            static_cast<HANDLE>(iocp_handle_),
            &bytes_xfer,
            &comp_key,
            &ov_done,
            INFINITE);
        if (!ov_done) break;
        in_flight--;

        IoSlot* sl = reinterpret_cast<IoSlot*>(ov_done);
        size_t s = static_cast<size_t>(sl - slots);
        if (gok && bytes_xfer >= sl->intra_off + row_bytes_) {
            uint8_t* dst = out_flat.data() + sl->req_idx * static_cast<size_t>(row_bytes_);
            std::memcpy(dst, sl->buf + sl->intra_off, static_cast<size_t>(row_bytes_));
            out_ok[sl->req_idx] = 1;

            // Populate bounded LRU cache
            if (index_.find(sl->tid) == index_.end()) {
                while (current_cache_bytes_ + row_bytes_ > max_cache_bytes_ && !lru_.empty()) {
                    auto& back = lru_.back();
                    current_cache_bytes_ -= back.data.size();
                    index_.erase(back.token_id);
                    lru_.pop_back();
                }
                lru_.push_front(LruEntry{sl->tid, std::vector<uint8_t>(dst, dst + row_bytes_)});
                index_[sl->tid] = lru_.begin();
                current_cache_bytes_ += row_bytes_;
            }
        }

        while (next_miss < misses.size()) {
            if (submit_slot(s, misses[next_miss++])) {
                in_flight++;
                cache_misses_++;
                break;
            }
        }
    }

    _aligned_free(pool);
    return true;
#else
    return false;
#endif
}

bool DirectIoPleTable::read_token_row(uint32_t token_id, std::vector<uint8_t>& out_row) {
    if (!ple_tensor_ || !direct_handle_ || token_id >= vocab_size_) return false;

    auto it = index_.find(token_id);
    if (it != index_.end()) {
        cache_hits_++;
        lru_.splice(lru_.begin(), lru_, it->second);
        out_row = it->second->data;
        return true;
    }
    cache_misses_++;

#ifdef _WIN32
    constexpr uint64_t kSector = 4096;
    const uint64_t exact_off = ple_tensor_->abs_offset + static_cast<uint64_t>(token_id) * row_bytes_;
    const uint64_t aligned_off = (exact_off / kSector) * kSector;
    const uint64_t intra_off = exact_off - aligned_off;
    uint64_t read_len = ((intra_off + row_bytes_ + kSector - 1) / kSector) * kSector;
    if (aligned_off + read_len > file_size_) {
        read_len = ((file_size_ - aligned_off + kSector - 1) / kSector) * kSector;
    }
    if (read_len > aligned_buf_size_) return false;

    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
    DWORD bytes_read = 0;
    BOOL ok = ReadFile(
        static_cast<HANDLE>(direct_handle_),
        aligned_buf_,
        static_cast<DWORD>(read_len),
        &bytes_read,
        &ov);
    if (!ok || bytes_read < intra_off + row_bytes_) {
        return false;
    }

    out_row.assign(aligned_buf_ + intra_off, aligned_buf_ + intra_off + row_bytes_);

    // Insert into bounded 96 MiB LRU
    while (current_cache_bytes_ + row_bytes_ > max_cache_bytes_ && !lru_.empty()) {
        auto& back = lru_.back();
        current_cache_bytes_ -= back.data.size();
        index_.erase(back.token_id);
        lru_.pop_back();
    }
    lru_.push_front(LruEntry{token_id, out_row});
    index_[token_id] = lru_.begin();
    current_cache_bytes_ += row_bytes_;
    return true;
#else
    return false;
#endif
}

} // namespace fermi
