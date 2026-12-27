#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fermi {

// GPT-2 byte-level BPE tokenizer loaded from GGUF metadata, with the word splitting of Qwen4 or GPT-4o (Inkling 2).
class BpeTokenizer {
public:
    bool load_from_gguf(const std::string& gguf_path);

    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(uint32_t token_id) const;
    std::string decode_all(const std::vector<uint32_t>& ids) const;

    // ID of a control token such as "<think>". Throws if the vocabulary has no such token.
    uint32_t special_id(const std::string& name) const { return token_to_id_.at(name); }

    uint32_t eos_id() const noexcept { return eos_id_; }
    uint32_t im_start_id() const noexcept { return im_start_id_; }
    uint32_t im_end_id() const noexcept { return im_end_id_; }
    bool is_inkling2() const noexcept { return gpt4o_words_; }
    size_t vocab_size() const noexcept { return id_to_token_.size(); }

private:
    std::string bytes_to_bpe_unicode(const std::string& raw) const;
    std::string bpe_unicode_to_bytes(const std::string& bpe) const;
    void encode_word(const std::string& word_bpe, std::vector<uint32_t>& out) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_rank_; // "a b" -> rank (lower = higher priority)

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    bool gpt4o_words_ = false;
    uint32_t first_special_ = 248044; // control tokens follow the ordinary vocabulary
    uint32_t eos_id_ = 248046;
    uint32_t im_start_id_ = 248045;
    uint32_t im_end_id_ = 248046;
};

} // namespace fermi
