#include "fermi/chat_format.hpp"

#include <algorithm>
#include <stdexcept>

namespace fermi {
namespace {

std::string trim(const std::string& s) {
    const char* ws = " \t\r\n\v\f";
    const size_t b = s.find_first_not_of(ws);
    return b == std::string::npos ? std::string() : s.substr(b, s.find_last_not_of(ws) - b + 1);
}

std::string content_text(const Json* c) {
    if (!c || c->is_null()) return {};
    if (c->is_string()) return c->s;
    if (!c->is_array()) return c->dump();
    std::string out;
    for (const Json& part : c->arr) {
        if (part.is_string()) out += part.s;
        else if (part.str("type") == "text") out += part.str("text");
        else throw std::runtime_error("only text content parts are supported");
    }
    return out;
}

// Adjacent text is joined before encoding, because BPE merges across the pieces.
class PromptBuilder {
public:
    explicit PromptBuilder(const BpeTokenizer& tok) : tok_(tok) {}
    void text(const std::string& s) { pending_ += s; }
    void special(const char* name) {
        flush();
        ids_.push_back(tok_.special_id(name));
    }
    std::vector<uint32_t> finish() { flush(); return std::move(ids_); }

private:
    void flush() {
        if (pending_.empty()) return;
        const auto enc = tok_.encode(pending_);
        ids_.insert(ids_.end(), enc.begin(), enc.end());
        pending_.clear();
    }
    const BpeTokenizer& tok_;
    std::string pending_;
    std::vector<uint32_t> ids_;
};

void render_tools(PromptBuilder& p, const Json& tools) {
    p.text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const Json& t : tools.arr) {
        if (!t.is_object()) throw std::runtime_error("each tool must be an object");
        const Json* fn = t.find("function");
        if (fn && t.str("type") == "function") p.text(t.dump() + "\n");
        else p.text("{\"type\": \"function\", \"function\": " + (fn ? *fn : t).dump() + "}\n");
    }
    p.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    p.special("<tool_call>");
    p.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    p.special("</tool_call>");
}

void render_tool_calls(PromptBuilder& p, const Json& calls) {
    for (const Json& call : calls.arr) {
        const Json* fn = call.find("function");
        const Json& src = (fn && fn->is_object()) ? *fn : call;
        p.special("<tool_call>");
        p.text("\n<function=" + src.str("name") + ">\n");
        const Json* a = src.find("arguments");
        Json parsed;
        if (a && a->is_string()) {
            if (!trim(a->s).empty()) {
                try { parsed = Json::parse(a->s); }
                catch (const std::exception&) { throw std::runtime_error("tool call arguments are not valid JSON"); }
            }
            a = &parsed;
        }
        if (a && a->is_object()) {
            for (const auto& [k, v] : a->obj) p.text("<parameter=" + k + ">\n" + (v.is_string() ? v.s : v.dump()) + "\n</parameter>\n");
        } else if (a && !a->is_null()) {
            throw std::runtime_error("tool call arguments must be a JSON object");
        }
        p.text("</function>\n");
        p.special("</tool_call>");
    }
}

// Parallel tool results are put in the order of the calls they answer, if every tool_call_id matches one.
std::vector<const Json*> order_messages(const Json& messages) {
    std::vector<const Json*> out;
    std::vector<std::string> call_ids;
    std::vector<std::pair<size_t, const Json*>> pending;
    bool unresolved = false;
    const auto flush = [&] {
        if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& item : pending) out.push_back(item.second);
        pending.clear();
        unresolved = false;
    };
    for (const Json& m : messages.arr) {
        if (!m.is_object()) throw std::runtime_error("each message must be an object");
        if (m.str("role") != "tool") {
            flush();
            if (m.str("role") == "assistant") {
                call_ids.clear();
                const Json* calls = m.find("tool_calls");
                if (calls) for (const Json& c : calls->arr) if (c.find("id")) call_ids.push_back(c.str("id"));
            }
            out.push_back(&m);
            continue;
        }
        const Json* id = m.find("tool_call_id");
        const auto it = (id && id->is_string()) ? std::find(call_ids.begin(), call_ids.end(), id->s) : call_ids.end();
        if (it == call_ids.end()) unresolved = true;
        pending.emplace_back(static_cast<size_t>(it - call_ids.begin()), &m);
    }
    flush();
    return out;
}

const Json* param_schema(const Json* tools, const std::string& fn_name, const std::string& param) {
    if (!tools) return nullptr;
    for (const Json& t : tools->arr) {
        const Json* fn = t.find("function");
        if (!fn) fn = &t;
        if (fn->str("name") != fn_name) continue;
        const Json* ps = fn->find("parameters");
        const Json* props = ps ? ps->find("properties") : nullptr;
        return props ? props->find(param) : nullptr;
    }
    return nullptr;
}

std::string argument_json(const std::string& raw, const Json* schema) {
    const Json* type = schema ? schema->find("type") : nullptr;
    bool textual = !type; // unknown type: keep the text
    if (type && type->is_string()) textual = type->s == "string";
    if (type && type->is_array()) for (const Json& t : type->arr) if (t.s == "string") textual = true;
    if (!textual) {
        std::string v = trim(raw);
        if (v == "True" || v == "False") v[0] = static_cast<char>(v[0] + 32);
        if (v == "None") v = "null";
        try { return Json::parse(v).dump(); } catch (const std::exception&) {}
    }
    return Json::quote(raw);
}

} // namespace

std::vector<uint32_t> render_chat(const BpeTokenizer& tok, const Json& messages, const Json* tools, const std::string& effort) {
    if (!messages.is_array() || messages.arr.empty()) throw std::runtime_error("messages must be a non-empty array");
    PromptBuilder p(tok);
    p.special("<|im_start|>");
    p.text("system\nReasoning effort is set to " + effort + ".");
    if (tools && !tools->arr.empty()) render_tools(p, *tools);
    p.special("<|im_end|>");
    p.text("\n");
    for (const Json* m : order_messages(messages)) {
        std::string role = m->str("role");
        if (role == "developer") role = "system";
        const std::string content = content_text(m->find("content"));
        p.special("<|im_start|>");
        if (role == "assistant") {
            const Json* r = m->find("reasoning_content");
            if (!r) r = m->find("reasoning");
            p.text("assistant\n");
            p.special("<think>");
            p.text(trim(content_text(r)));
            p.special("</think>");
            p.text(trim(content));
            const Json* calls = m->find("tool_calls");
            if (calls && calls->is_array()) render_tool_calls(p, *calls);
        } else if (role == "tool") {
            p.text("tool\n" + content + "\n");
        } else if (role == "system" || role == "user") {
            p.text(role + "\n" + content);
        } else {
            throw std::runtime_error("unexpected message role '" + role + "'");
        }
        p.special("<|im_end|>");
        p.text("\n");
    }
    p.special("<|im_start|>");
    p.text("assistant\n");
    p.special("<think>");
    if (effort == "off") p.special("</think>");
    return p.finish();
}

bool parse_tool_call(const std::string& text, const Json* tools, std::vector<ToolCall>& out) {
    const std::string kFn = "<function=", kFnEnd = "</function>", kParam = "<parameter=", kParamEnd = "</parameter>";
    std::vector<ToolCall> calls;
    size_t i = text.find(kFn);
    if (i == std::string::npos || !trim(text.substr(0, i)).empty()) return false;
    while (i != std::string::npos) {
        i += kFn.size();
        const size_t gt = text.find('>', i);
        if (gt == std::string::npos) return false;
        ToolCall call;
        call.name = trim(text.substr(i, gt - i));
        if (call.name.empty()) return false;
        i = gt + 1;
        std::string args;
        while (true) {
            i = text.find_first_not_of(" \t\r\n", i);
            if (i == std::string::npos) return false;
            if (text.compare(i, kFnEnd.size(), kFnEnd) == 0) { i += kFnEnd.size(); break; }
            if (text.compare(i, kParam.size(), kParam) != 0) return false;
            i += kParam.size();
            const size_t kend = text.find('>', i);
            if (kend == std::string::npos) return false;
            const std::string key = trim(text.substr(i, kend - i));
            size_t v0 = kend + 1;
            if (text.compare(v0, 2, "\r\n") == 0) v0 += 2;
            else if (text.compare(v0, 1, "\n") == 0) v0 += 1;
            // The closing tag sits on its own line; this lets a value mention "</parameter>" inline.
            const bool own_line = v0 > kend + 1;
            size_t v1 = !own_line ? std::string::npos
                      : text.compare(v0, kParamEnd.size(), kParamEnd) == 0 ? v0 : text.find("\n" + kParamEnd, v0);
            size_t after = v1 == std::string::npos ? v1 : v1 + (v1 == v0 && text[v0] == '<' ? 0 : 1) + kParamEnd.size();
            if (v1 == std::string::npos) {
                v1 = text.find(kParamEnd, v0);
                if (v1 == std::string::npos) return false;
                after = v1 + kParamEnd.size();
            }
            args += (args.empty() ? "" : ", ") + Json::quote(key) + ": " +
                    argument_json(text.substr(v0, v1 - v0), param_schema(tools, call.name, key));
            i = after;
        }
        call.arguments = "{" + args + "}";
        calls.push_back(std::move(call));
        i = text.find(kFn, i);
    }
    out.insert(out.end(), calls.begin(), calls.end());
    return true;
}

} // namespace fermi
