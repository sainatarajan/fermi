#include "fermi/bpe_tokenizer.hpp"
#include "unicode_ranges.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>

namespace fermi {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

enum class CharClass : uint8_t { Letter, Mark, Number, Newline, Space, Other };

template <size_t N>
bool in_ranges(const unicode::Range (&r)[N], uint32_t cp) {
    auto it = std::upper_bound(std::begin(r), std::end(r), cp,
                               [](uint32_t v, const unicode::Range& x) { return v < x.lo; });
    return it != std::begin(r) && cp <= (it - 1)->hi;
}

CharClass classify(uint32_t cp) {
    if (cp == '\n' || cp == '\r') return CharClass::Newline;
    if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return CharClass::Space;
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return CharClass::Letter;
        if (cp >= '0' && cp <= '9') return CharClass::Number;
        return CharClass::Other;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return CharClass::Space;
    if (in_ranges(unicode::kLetter, cp)) return CharClass::Letter;
    if (in_ranges(unicode::kMark, cp)) return CharClass::Mark;
    if (in_ranges(unicode::kNumber, cp)) return CharClass::Number;
    return CharClass::Other;
}

// Decodes one codepoint and returns its byte length. Malformed bytes yield U+FFFD with length 1.
size_t decode_utf8(const std::string& s, size_t i, uint32_t& cp) {
    const auto b = [&](size_t k) { return static_cast<uint8_t>(s[i + k]); };
    const uint8_t c = b(0);
    if (c < 0x80) { cp = c; return 1; }
    const size_t len = (c >= 0xC2 && c <= 0xDF) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
    cp = 0xFFFD;
    if (len == 0 || i + len > s.size()) return 1;
    uint32_t v = c & (0xFFu >> (len + 1));
    for (size_t k = 1; k < len; ++k) {
        if ((b(k) & 0xC0) != 0x80) return 1;
        v = (v << 6) | (b(k) & 0x3Fu);
    }
    cp = v;
    return len;
}

} // namespace

bool BpeTokenizer::load_from_gguf(const std::string& gguf_path) {
    // Initialize GPT-2 byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    uint32_t next_cp = 256;
    utf8_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_utf8_[b] = codepoint_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }

    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nkv = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&nt), 8);
    f.read(reinterpret_cast<char*>(&nkv), 8);
    if (magic != 0x46554747u) return false;

    auto rstr = [&]() -> std::string {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
        return s;
    };
    auto skip = [&](auto& self, uint32_t vt) -> void {
        if (vt <= 1 || vt == 7) f.seekg(1, std::ios::cur);
        else if (vt <= 3) f.seekg(2, std::ios::cur);
        else if (vt <= 6) f.seekg(4, std::ios::cur);
        else if (vt >= 10 && vt <= 12) f.seekg(8, std::ios::cur);
        else if (vt == 8) (void)rstr();
        else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            if (et == 8 || et == 9) { for (uint64_t i = 0; i < cnt; ++i) self(self, et); }
            else {
                size_t sz = (et <= 1 || et == 7) ? 1 : (et <= 3 ? 2 : (et <= 6 ? 4 : 8));
                f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur);
            }
        }
    };

    id_to_token_.clear();
    token_to_id_.clear();
    merge_rank_.clear();

    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = rstr();
        uint32_t vt = 0;
        f.read(reinterpret_cast<char*>(&vt), 4);
        if (k == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            id_to_token_.resize(static_cast<size_t>(cnt));
            token_to_id_.reserve(static_cast<size_t>(cnt));
            for (uint64_t t = 0; t < cnt; ++t) {
                std::string tok = rstr();
                token_to_id_[tok] = static_cast<uint32_t>(t);
                id_to_token_[static_cast<size_t>(t)] = std::move(tok);
            }
        } else if (k == "tokenizer.ggml.merges" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            merge_rank_.reserve(static_cast<size_t>(cnt));
            for (uint64_t m = 0; m < cnt; ++m) {
                std::string rule = rstr();
                merge_rank_[std::move(rule)] = static_cast<uint32_t>(m);
            }
        } else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) {
            f.read(reinterpret_cast<char*>(&eos_id_), 4);
        } else {
            skip(skip, vt);
        }
    }

    auto it_f = token_to_id_.find("<|endoftext|>");
    if (it_f != token_to_id_.end()) first_special_ = it_f->second;
    auto it_s = token_to_id_.find("<|im_start|>");
    if (it_s != token_to_id_.end()) im_start_id_ = it_s->second;
    auto it_e = token_to_id_.find("<|im_end|>");
    if (it_e != token_to_id_.end()) im_end_id_ = it_e->second;

    return !id_to_token_.empty();
}

std::string BpeTokenizer::bytes_to_bpe_unicode(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += byte_to_utf8_[c];
    return out;
}

std::string BpeTokenizer::bpe_unicode_to_bytes(const std::string& bpe) const {
    std::string out;
    size_t i = 0;
    while (i < bpe.size()) {
        unsigned char c = static_cast<unsigned char>(bpe[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        if (i + len > bpe.size()) len = bpe.size() - i;
        std::string ch = bpe.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += len;
    }
    return out;
}

void BpeTokenizer::encode_word(const std::string& word_bpe, std::vector<uint32_t>& out) const {
    if (word_bpe.empty()) return;
    // Fast path: whole word already in vocab
    auto direct = token_to_id_.find(word_bpe);
    if (direct != token_to_id_.end()) {
        out.push_back(direct->second);
        return;
    }

    // Split into UTF-8 codepoint pieces
    std::vector<std::string> syms;
    size_t i = 0;
    while (i < word_bpe.size()) {
        unsigned char c = static_cast<unsigned char>(word_bpe[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        if (i + len > word_bpe.size()) len = word_bpe.size() - i;
        syms.push_back(word_bpe.substr(i, len));
        i += len;
    }

    // Standard BPE greedy merge loop
    while (syms.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::string::npos;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            std::string pair = syms[k] + " " + syms[k + 1];
            auto it = merge_rank_.find(pair);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = k;
            }
        }
        if (best_idx == std::string::npos) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
    }
}

// Hand-written equivalent of the Qwen pre-tokenizer regex (alternatives tried in order):
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<uint32_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<CharClass> cls;
    std::vector<size_t> pos; // byte offset of each codepoint, plus end sentinel
    cls.reserve(text.size());
    pos.reserve(text.size() + 1);
    for (size_t b = 0; b < text.size(); ) {
        uint32_t cp = 0;
        pos.push_back(b);
        b += decode_utf8(text, b, cp);
        cls.push_back(classify(cp));
    }
    const size_t n = cls.size();
    pos.push_back(text.size());

    const auto is_word  = [&](size_t k) { return k < n && (cls[k] == CharClass::Letter || cls[k] == CharClass::Mark); };
    const auto is_space = [&](size_t k) { return k < n && (cls[k] == CharClass::Space || cls[k] == CharClass::Newline); };
    const auto is_nl    = [&](size_t k) { return k < n && cls[k] == CharClass::Newline; };
    const auto is_other = [&](size_t k) { return k < n && cls[k] == CharClass::Other; };
    const auto lower    = [&](size_t k) -> char {
        if (k >= n || pos[k + 1] - pos[k] != 1) return '\0';
        const char c = text[pos[k]];
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
    };

    const auto match_end = [&](size_t i) -> size_t {
        if (text[pos[i]] == '\'') {
            const char a = lower(i + 1), b = lower(i + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        }
        const bool can_prefix = cls[i] != CharClass::Newline && cls[i] != CharClass::Letter && cls[i] != CharClass::Number;
        if (is_word(i) || (can_prefix && is_word(i + 1))) {
            size_t e = i + 1;
            while (is_word(e)) ++e;
            return e;
        }
        if (cls[i] == CharClass::Number) return i + 1;
        if (is_other(i) || (text[pos[i]] == ' ' && is_other(i + 1))) {
            size_t e = i + 1;
            while (is_other(e)) ++e;
            while (is_nl(e)) ++e;
            return e;
        }
        // Whitespace run: up to its last newline, else all but the final char if text follows.
        size_t e = i, after_nl = i;
        while (is_space(e)) {
            ++e;
            if (is_nl(e - 1)) after_nl = e;
        }
        if (after_nl > i) return after_nl;
        return (e < n && e - i > 1) ? e - 1 : e;
    };

    std::vector<uint32_t> ids;
    for (size_t i = 0; i < n; ) {
        const size_t e = match_end(i);
        encode_word(bytes_to_bpe_unicode(text.substr(pos[i], pos[e] - pos[i])), ids);
        i = e;
    }
    return ids;
}

std::string BpeTokenizer::decode(uint32_t token_id) const {
    if (token_id >= id_to_token_.size()) return "";
    if (token_id >= first_special_) return "";
    return bpe_unicode_to_bytes(id_to_token_[token_id]);
}

std::string BpeTokenizer::decode_all(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) out += decode(id);
    return out;
}

} // namespace fermi
