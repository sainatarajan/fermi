#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fermi {

// Small JSON document model. Objects keep their key order and numbers keep their source text, so a value
// can be written back into a prompt exactly as the client sent it.
struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    std::string s;                                   // string value, or number text
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    // Last duplicate wins, as in other JSON readers. nullptr if absent.
    const Json* find(const std::string& key) const {
        for (size_t i = obj.size(); i-- > 0; ) if (obj[i].first == key) return &obj[i].second;
        return nullptr;
    }
    std::string str(const std::string& key, const std::string& def = {}) const {
        const Json* v = find(key);
        return (v && v->is_string()) ? v->s : def;
    }
    bool boolean(const std::string& key, bool def) const {
        const Json* v = find(key);
        return (v && v->type == Type::Bool) ? v->b : def;
    }
    long long integer(const std::string& key, long long def) const {
        const Json* v = find(key);
        return (v && v->type == Type::Number) ? static_cast<long long>(std::stod(v->s)) : def;
    }

    static std::string quote(const std::string& in) {
        std::string out = "\"";
        for (unsigned char c : in) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        return out + "\"";
    }

    // Same layout as Python's json.dumps(ensure_ascii=False), which the chat template's `tojson` uses.
    std::string dump() const {
        switch (type) {
            case Type::Null:   return "null";
            case Type::Bool:   return b ? "true" : "false";
            case Type::Number: return s;
            case Type::String: return quote(s);
            case Type::Array: {
                std::string out = "[";
                for (size_t i = 0; i < arr.size(); ++i) out += (i ? ", " : "") + arr[i].dump();
                return out + "]";
            }
            case Type::Object: {
                std::string out = "{";
                for (size_t i = 0; i < obj.size(); ++i) out += (i ? ", " : "") + quote(obj[i].first) + ": " + obj[i].second.dump();
                return out + "}";
            }
        }
        return "null";
    }

    // Throws std::runtime_error on malformed input.
    static Json parse(const std::string& text) {
        Parser p{text};
        Json v = p.value(0);
        p.ws();
        if (p.i != text.size()) p.fail("trailing characters");
        return v;
    }

private:
    struct Parser {
        const std::string& t;
        size_t i = 0;

        [[noreturn]] void fail(const char* why) const {
            throw std::runtime_error("invalid JSON at byte " + std::to_string(i) + ": " + why);
        }
        void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i; }
        bool eat(const char* lit) {
            const size_t n = std::char_traits<char>::length(lit);
            if (t.compare(i, n, lit) != 0) return false;
            i += n;
            return true;
        }
        bool digit() const { return i < t.size() && t[i] >= '0' && t[i] <= '9'; }

        Json value(int depth) {
            if (depth > 128) fail("nested too deeply");
            ws();
            if (i >= t.size()) fail("unexpected end");
            Json v;
            const char c = t[i];
            if (c == '{') {
                v.type = Type::Object;
                ++i; ws();
                if (i < t.size() && t[i] == '}') { ++i; return v; }
                while (true) {
                    ws();
                    std::string key = string();
                    ws();
                    if (i >= t.size() || t[i++] != ':') fail("expected ':'");
                    v.obj.emplace_back(std::move(key), value(depth + 1));
                    ws();
                    if (i >= t.size()) fail("unexpected end");
                    const char d = t[i++];
                    if (d == '}') return v;
                    if (d != ',') fail("expected ',' or '}'");
                }
            }
            if (c == '[') {
                v.type = Type::Array;
                ++i; ws();
                if (i < t.size() && t[i] == ']') { ++i; return v; }
                while (true) {
                    v.arr.push_back(value(depth + 1));
                    ws();
                    if (i >= t.size()) fail("unexpected end");
                    const char d = t[i++];
                    if (d == ']') return v;
                    if (d != ',') fail("expected ',' or ']'");
                }
            }
            if (c == '"') { v.type = Type::String; v.s = string(); return v; }
            if (eat("true"))  { v.type = Type::Bool; v.b = true; return v; }
            if (eat("false")) { v.type = Type::Bool; return v; }
            if (eat("null"))  return v;
            const size_t start = i;
            if (t[i] == '-') ++i;
            if (!digit()) fail("unexpected character");
            while (digit()) ++i;
            if (i < t.size() && t[i] == '.') { ++i; if (!digit()) fail("bad number"); while (digit()) ++i; }
            if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
                ++i;
                if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
                if (!digit()) fail("bad number");
                while (digit()) ++i;
            }
            v.type = Type::Number;
            v.s = t.substr(start, i - start);
            return v;
        }

        uint32_t hex4() {
            if (i + 4 > t.size()) fail("bad \\u escape");
            uint32_t v = 0;
            for (int k = 0; k < 4; ++k) {
                const unsigned char c = static_cast<unsigned char>(t[i++]);
                if (!std::isxdigit(c)) fail("bad \\u escape");
                v = v * 16 + static_cast<uint32_t>(c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
            }
            return v;
        }

        std::string string() {
            if (i >= t.size() || t[i] != '"') fail("expected a string");
            ++i;
            std::string out;
            while (i < t.size()) {
                const char c = t[i++];
                if (c == '"') return out;
                if (static_cast<unsigned char>(c) < 0x20) fail("unescaped control character");
                if (c != '\\') { out.push_back(c); continue; }
                if (i >= t.size()) break;
                switch (t[i++]) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp < 0xDC00 && t.compare(i, 2, "\\u") == 0) {
                            const size_t save = i;
                            i += 2;
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            else i = save;
                        }
                        if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD; // lone surrogate
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 63)));
                        } else if (cp < 0x10000) {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
                            out.push_back(static_cast<char>(0x80 | (cp & 63)));
                        } else {
                            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
                            out.push_back(static_cast<char>(0x80 | (cp & 63)));
                        }
                        break;
                    }
                    default: fail("bad escape");
                }
            }
            fail("unterminated string");
        }
    };
};

} // namespace fermi
