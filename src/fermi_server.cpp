#include "fermi/bpe_tokenizer.hpp"
#include "fermi/chat_format.hpp"
#include "fermi/json.hpp"
#include "fermi/qwen4_hybrid.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace {

constexpr const char* kDefaultShard1 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)";
constexpr const char* kDefaultShard2 =
    R"(C:\models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf)";

struct ChatRequest {
    std::vector<uint32_t> prompt_ids;
    fermi::Json tools;
    bool has_tools = false;
    int max_tokens = -1; // -1: up to the end of the context
    bool stream = false;
    bool thinking = false;
};

// Throws std::runtime_error with a message for the client if the request is not usable.
ChatRequest parse_chat_request(const std::string& body, const fermi::BpeTokenizer& tok) {
    const fermi::Json j = fermi::Json::parse(body);
    if (!j.is_object()) throw std::runtime_error("the request body must be a JSON object");
    ChatRequest req{};
    req.max_tokens = static_cast<int>(std::clamp<long long>(j.integer("max_completion_tokens", j.integer("max_tokens", -1)), -1, 1 << 30));
    req.stream = j.boolean("stream", false);

    // Thinking is off unless the client asks for it. Clients spell that in several ways.
    std::string effort = j.str("reasoning_effort");
    const fermi::Json* kw = j.find("chat_template_kwargs");
    const fermi::Json* think = j.find("enable_thinking");
    if (kw && kw->is_object()) {
        if (effort.empty()) effort = kw->str("reasoning_effort");
        if (!think) think = kw->find("enable_thinking");
    }
    const bool think_set = think && think->type == fermi::Json::Type::Bool;
    if (effort == "max") effort = "xhigh";
    if (effort == "medium") effort = "high";
    if (effort != "low" && effort != "high" && effort != "xhigh") effort = (think_set && think->b) ? "high" : "off";
    if (think_set && !think->b) effort = "off";
    req.thinking = effort != "off";

    const fermi::Json* tools = j.find("tools");
    if (tools && tools->is_array() && !tools->arr.empty() && j.str("tool_choice") != "none") {
        req.tools = *tools;
        req.has_tools = true;
    }
    const fermi::Json* messages = j.find("messages");
    if (!messages) throw std::runtime_error("messages is required");
    req.prompt_ids = fermi::render_chat(tok, *messages, req.has_tools ? &req.tools : nullptr, effort);
    return req;
}

// Splits generated tokens into reasoning, content and tool calls, and never emits a partial UTF-8 character.
class OutputParser {
public:
    struct Event { enum Kind { Reasoning, Content, Tool } kind; std::string text; fermi::ToolCall call; };

    OutputParser(const fermi::BpeTokenizer& tok, const fermi::Json* tools, bool thinking)
        : tok_(tok), tools_(tools), think_end_(tok.special_id("</think>")),
          call_begin_(tok.special_id("<tool_call>")), call_end_(tok.special_id("</tool_call>")), reasoning_(thinking) {}

    std::vector<Event> push(uint32_t id) {
        std::vector<Event> ev;
        if (id == think_end_ && reasoning_) { flush_text(ev, true); reasoning_ = false; return ev; }
        if (id == call_begin_ && !reasoning_ && !in_call_) {
            flush_text(ev, true);
            in_call_ = true;
            return ev;
        }
        if (id == call_end_ && in_call_) { end_call(ev, true); return ev; }
        buf_ += tok_.decode(id);
        if (!in_call_) flush_text(ev, false);
        return ev;
    }
    std::vector<Event> finish() {
        std::vector<Event> ev;
        if (in_call_) end_call(ev, false);
        else flush_text(ev, true);
        return ev;
    }
    int calls() const noexcept { return calls_; }

private:
    void end_call(std::vector<Event>& ev, bool closed) {
        std::vector<fermi::ToolCall> parsed;
        if (tools_ && fermi::parse_tool_call(buf_, tools_, parsed)) {
            for (auto& c : parsed) { ev.push_back({Event::Tool, {}, std::move(c)}); ++calls_; }
        } else { // show a malformed call to the client instead of hiding it
            ev.push_back({Event::Content, "<tool_call>" + buf_ + (closed ? "</tool_call>" : ""), {}});
        }
        buf_.clear();
        in_call_ = false;
    }
    void flush_text(std::vector<Event>& ev, bool all) {
        size_t n = buf_.size();
        if (!all) {
            for (size_t back = 1; back <= 3 && back <= buf_.size(); ++back) {
                const unsigned char c = static_cast<unsigned char>(buf_[buf_.size() - back]);
                if ((c & 0xC0) == 0x80) continue;
                const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
                if (need > back) n = buf_.size() - back;
                break;
            }
        }
        if (n == 0) return;
        ev.push_back({reasoning_ ? Event::Reasoning : Event::Content, buf_.substr(0, n), {}});
        buf_.erase(0, n);
    }
    const fermi::BpeTokenizer& tok_;
    const fermi::Json* tools_;
    uint32_t think_end_, call_begin_, call_end_;
    bool reasoning_, in_call_ = false;
    int calls_ = 0;
    std::string buf_;
};

// Keeps the state of several conversations. The live one is in VRAM; others are parked in RAM (KV + GDN state).
class ConversationCache {
public:
    ConversationCache(fermi::Qwen4HybridEngine& engine, size_t budget_bytes) : engine_(engine), budget_(budget_bytes) {}

    // Puts the engine in the longest cached state that is a prefix of `prompt`; returns how many tokens it covers.
    size_t resume(const std::vector<uint32_t>& prompt) {
        Hit best = find(live_, prompt);
        auto best_it = parked_.end();
        for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            const Hit h = find(it->ckpts, prompt);
            if (h.tokens > best.tokens) { best = h; best_it = it; }
        }
        if (best_it == parked_.end() && best.tokens > 0) {
            engine_.restore_checkpoint(live_[best.index]);
            live_.resize(best.index + 1); // later positions are about to be overwritten
            return best.tokens;
        }
        std::optional<Parked> hit;
        if (best_it != parked_.end()) { hit = std::move(*best_it); parked_.erase(best_it); }
        park_live();
        if (!hit) {
            engine_.reset_state();
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        live_ = std::move(hit->ckpts);
        const int saved_pos = live_.back().pos; // the KV was saved up to the newest checkpoint
        live_.resize(best.index + 1);
        engine_.restore_kv(live_.back().pos, hit->kv.get(), saved_pos);
        engine_.restore_checkpoint(live_.back());
        std::printf("  [cache] restored a %zu-token conversation in %.0f ms\n", best.tokens, ms_since(t0));
        return best.tokens;
    }
    // Adds a checkpoint of the live conversation. The newest three are kept.
    void add_live(fermi::StateCheckpoint ckpt) {
        live_.push_back(std::move(ckpt));
        if (live_.size() > 3) live_.erase(live_.begin());
    }
    void park_live() {
        if (!live_.empty() && live_.back().pos >= kMinTokens) park(std::move(live_));
        live_.clear();
    }

private:
    static constexpr int kMinTokens = 1024;                 // shorter prompts are quick to read again
    static constexpr uint64_t kMinFreeRam = 2ULL << 30;    // left for other programs
    using Checkpoints = std::vector<fermi::StateCheckpoint>; // of one conversation, oldest first
    struct Parked { Checkpoints ckpts; std::unique_ptr<uint8_t[]> kv; size_t bytes = 0; };
    struct Hit { size_t tokens = 0, index = 0; };

    static double ms_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
    static size_t match(const std::vector<uint32_t>& have, const std::vector<uint32_t>& prompt) {
        // One token must be left to evaluate, because the logits are not cached.
        return have.size() < prompt.size() && std::equal(have.begin(), have.end(), prompt.begin()) ? have.size() : 0;
    }
    static Hit find(const Checkpoints& ckpts, const std::vector<uint32_t>& prompt) {
        Hit h;
        for (size_t i = 0; i < ckpts.size(); ++i) {
            const size_t n = match(ckpts[i].token_history, prompt);
            if (n > h.tokens) h = {n, i};
        }
        return h;
    }
    static uint64_t free_ram() {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
    }
    void park(Checkpoints&& c) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto& hist = c.back().token_history;
        const size_t n = hist.size();
        const int pos = c.back().pos;
        // An older copy of the same conversation is of no more use.
        std::erase_if(parked_, [&](const Parked& p) {
            const auto& h = p.ckpts.back().token_history;
            return h.size() <= n && std::equal(h.begin(), h.end(), hist.begin());
        });
        const size_t kv = engine_.kv_bytes(pos);
        size_t bytes = kv;
        for (const auto& k : c) bytes += k.bytes();
        size_t used = 0;
        for (const Parked& p : parked_) used += p.bytes;
        while (!parked_.empty() && (used + bytes > budget_ || free_ram() < kMinFreeRam + kv)) {
            used -= parked_.front().bytes; // oldest first
            parked_.erase(parked_.begin());
        }
        if (bytes > budget_ || free_ram() < kMinFreeRam + kv) {
            std::printf("  [cache] no room to park a %zu-token conversation (%.0f MiB)\n", n, bytes / 1048576.0);
            return;
        }
        Parked p{std::move(c), std::make_unique_for_overwrite<uint8_t[]>(kv), bytes};
        engine_.save_kv(pos, p.kv.get());
        parked_.push_back(std::move(p));
        std::printf("  [cache] parked a %zu-token conversation (%.0f MiB) in %.0f ms; %zu parked\n",
                    n, bytes / 1048576.0, ms_since(t0), parked_.size());
    }

    fermi::Qwen4HybridEngine& engine_;
    size_t budget_;
    Checkpoints live_;
    std::vector<Parked> parked_; // oldest first
};

bool send_all(SOCKET sock, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(sock, data.data() + sent, static_cast<int>(data.size() - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool read_http_request(SOCKET sock, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_length = 0;

    while (header_end == std::string::npos) {
        int n = recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
    }

    std::string headers = raw.substr(0, header_end);
    body = raw.substr(header_end + 4);

    // Parse request line
    size_t line_end = headers.find("\r\n");
    std::istringstream rl(headers.substr(0, line_end));
    rl >> method >> path;

    // Parse Content-Length (case-insensitive)
    std::string lower = headers;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    auto cl = lower.find("content-length:");
    if (cl != std::string::npos) {
        size_t eol = lower.find("\r\n", cl);
        content_length = std::stoull(lower.substr(cl + 15, eol - (cl + 15)));
    }

    while (body.size() < content_length) {
        int n = recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    return true;
}

void send_json(SOCKET sock, int status, const std::string& json) {
    const char* reason = status == 200 ? "OK" : status == 404 ? "Not Found" : "Bad Request";
    send_all(sock, "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json);
}

std::string error_json(const std::string& message, const char* code) {
    return "{\"error\":{\"message\":" + fermi::Json::quote(message) + ",\"type\":\"invalid_request_error\",\"code\":\"" + code + "\"}}";
}

} // namespace

int main(int argc, char** argv) {
    int port = 8095;
    int max_ctx = 4096;
    int cpu_threads = 8;
    int cache_mib = 1024; // RAM for parked conversations
    std::string shard1 = kDefaultShard1;
    std::string shard2 = kDefaultShard2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cpu_threads = std::stoi(argv[++i]);
        else if (a == "--cache-mib" && i + 1 < argc) cache_mib = std::stoi(argv[++i]);
        else if (a == "--shard1" && i + 1 < argc) shard1 = argv[++i];
        else if (a == "--shard2" && i + 1 < argc) shard2 = argv[++i];
    }

    std::cout << "[fermi-server] Loading tokenizer & model (ctx=" << max_ctx << ")...\n";
    fermi::BpeTokenizer tok;
    if (!tok.load_from_gguf(shard1)) {
        std::cerr << "[ERROR] Failed to load BPE tokenizer from " << shard1 << "\n";
        return 1;
    }

    fermi::Qwen4HybridEngine engine;
    if (!engine.init(shard1, shard2, max_ctx, /*vram_expert_mib=*/4400)) {
        std::cerr << "[ERROR] Failed to initialize Qwen4HybridEngine.\n";
        return 1;
    }
    const auto& st = engine.stats();
    std::printf("[fermi-server] Ready! vocab=%zu | VRAM: dense=%.1f MiB, hot_experts=%.1f MiB (%zu slabs), state=%.1f MiB\n",
                tok.vocab_size(), st.vram_dense_mib, st.vram_experts_mib, st.hot_experts_resident, st.vram_state_mib);

    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;

    SOCKET listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    int opt = 1;
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR ||
        listen(listen_sock, SOMAXCONN) == SOCKET_ERROR) {
        std::cerr << "[ERROR] Failed to bind 127.0.0.1:" << port << "\n";
        WSACleanup();
        return 1;
    }

    std::cout << "[fermi-server] Listening on http://127.0.0.1:" << port << " (OpenAI API)\n" << std::flush;

    ConversationCache cache(engine, static_cast<size_t>(std::max(cache_mib, 0)) << 20);

    const auto handle_chat = [&](SOCKET client, const std::string& body) {
        const ChatRequest req = parse_chat_request(body, tok);
        const auto& prompt_ids = req.prompt_ids;
        const size_t limit = static_cast<size_t>(max_ctx - 4);
        if (prompt_ids.size() >= limit) {
            send_json(client, 400, error_json("the prompt has " + std::to_string(prompt_ids.size()) + " tokens but this server's context holds " +
                                              std::to_string(limit) + " (--ctx)", "context_length_exceeded"));
            return;
        }

        const auto t_prefill0 = std::chrono::steady_clock::now();
        const size_t start_idx = cache.resume(prompt_ids);

        // The follow-up turn re-renders this prompt unchanged up to and including "<think></think>", so checkpoint
        // everything but the last token. With thinking on, the reasoning comes next and clients may drop it from
        // history, so stop before the assistant header instead.
        size_t ckpt_pos = prompt_ids.size() - 1;
        if (req.thinking) while (ckpt_pos > 0 && prompt_ids[ckpt_pos] != tok.im_start_id()) --ckpt_pos;
        const auto at = [&](size_t i) { return prompt_ids.begin() + static_cast<std::ptrdiff_t>(i); };
        size_t done = start_idx;
        const auto read_to = [&](size_t end) {
            if (end <= done) return;
            engine.prefill_tokens_batched({at(done), at(end)}, /*compute_last_logits=*/false, /*chunk_size=*/1024, cpu_threads);
            cache.add_live(engine.save_checkpoint({at(0), at(end)}));
            done = end;
        };
        // If most of the new text comes before the last message, checkpoint there too: another question about the same
        // material can then start from it.
        size_t last_msg = prompt_ids.size() - 1;
        for (int headers = 0; last_msg > 0; --last_msg) if (prompt_ids[last_msg] == tok.im_start_id() && ++headers == 2) break;
        if (last_msg >= start_idx + 1024) read_to(last_msg);
        read_to(ckpt_pos);
        uint32_t next_tok = engine.prefill_tokens_batched({at(done), prompt_ids.end()}, /*compute_last_logits=*/true, /*chunk_size=*/1024, cpu_threads);
        const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill0).count();
        const int eval_prompt_n = static_cast<int>(prompt_ids.size() - start_idx);

        static uint64_t n_requests = 0;
        const std::string id = "chatcmpl-fermi-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(++n_requests);
        const std::string head = "{\"id\":\"" + id + "\",\"created\":" + std::to_string(std::time(nullptr)) + ",\"model\":\"fermi-qwen4-35b-a3b-ud-iq4_xs\",";
        bool connected = true;
        const auto send_chunk = [&](const std::string& delta) {
            connected = connected && send_all(client, "data: " + head + "\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":" +
                                                          delta + ",\"finish_reason\":null}]}\n\n");
        };
        if (req.stream) {
            connected = send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            send_chunk("{\"role\":\"assistant\"}");
        }

        OutputParser parser(tok, req.has_tools ? &req.tools : nullptr, req.thinking);
        std::string content, reasoning, calls_json;
        int n_calls = 0;
        const auto emit = [&](std::vector<OutputParser::Event> events) {
            for (const auto& e : events) {
                if (e.kind == OutputParser::Event::Tool) {
                    const std::string call = "\"id\":\"call_" + id.substr(9) + "_" + std::to_string(n_calls) + "\",\"type\":\"function\",\"function\":{\"name\":" +
                                             fermi::Json::quote(e.call.name) + ",\"arguments\":" + fermi::Json::quote(e.call.arguments) + "}}";
                    if (req.stream) send_chunk("{\"tool_calls\":[{\"index\":" + std::to_string(n_calls) + "," + call + "]}");
                    else calls_json += (n_calls ? ",{" : "{") + call;
                    ++n_calls;
                } else {
                    const bool r = e.kind == OutputParser::Event::Reasoning;
                    if (req.stream) send_chunk(std::string(r ? "{\"reasoning_content\":" : "{\"content\":") + fermi::Json::quote(e.text) + "}");
                    else (r ? reasoning : content) += e.text;
                }
            }
        };

        const fermi::HybridStats s0 = engine.stats();
        const auto t_dec0 = std::chrono::steady_clock::now();
        const auto is_stop = [&](uint32_t t) { return t == tok.eos_id() || t == tok.im_end_id() || t == tok.special_id("<|endoftext|>"); };
        const int max_new = req.max_tokens < 0 ? max_ctx : req.max_tokens;
        int generated = 0;
        bool stopped = is_stop(next_tok);
        std::vector<uint32_t> seq = prompt_ids; // everything the engine has been given or has produced
        seq.push_back(next_tok);
        if (!stopped && max_new > 0) { emit(parser.push(next_tok)); generated = 1; }
        while (!stopped && connected && generated < max_new && engine.current_pos() < max_ctx - 4) {
            const auto batch = engine.decode_step_speculative(next_tok, {}, /*n_draft_max=*/2, cpu_threads);
            seq.insert(seq.end(), batch.begin(), batch.end());
            for (uint32_t t : batch) {
                next_tok = t;
                if (is_stop(t)) { stopped = true; break; }
                emit(parser.push(t));
                if (++generated >= max_new) break;
            }
        }
        emit(parser.finish());
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();

        const char* finish = !stopped ? "length" : parser.calls() ? "tool_calls" : "stop";
        char tail[512];
        std::snprintf(tail, sizeof(tail),
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,\"cached_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
            "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}}",
            prompt_ids.size(), generated, prompt_ids.size() + static_cast<size_t>(generated), start_idx, start_idx,
            eval_prompt_n, prefill_ms, eval_prompt_n * 1000.0 / std::max(prefill_ms, 1e-3), generated, dec_ms,
            generated > 1 ? (generated - 1) * 1000.0 / std::max(dec_ms, 1e-3) : 0.0);
        if (req.stream) {
            if (connected) send_all(client, "data: " + head + "\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                                                finish + "\"}]," + tail + "\n\ndata: [DONE]\n\n");
        } else {
            std::string msg = "{\"role\":\"assistant\",\"content\":" + (content.empty() && n_calls ? std::string("null") : fermi::Json::quote(content));
            if (!reasoning.empty()) msg += ",\"reasoning_content\":" + fermi::Json::quote(reasoning);
            if (n_calls) msg += ",\"tool_calls\":[" + calls_json + "]";
            send_json(client, 200, head + "\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":" + msg + "},\"finish_reason\":\"" + finish + "\"}]," + tail);
        }

        // The next turn usually repeats this reply, so it can resume from here instead of reading it again. The last token was
        // produced but not processed.
        seq.pop_back();
        if (seq.size() > prompt_ids.size() && static_cast<int>(seq.size()) == engine.current_pos()) cache.add_live(engine.save_checkpoint(seq));

        std::printf("  [prompt] %zu tok (%zu cached) in %.0f ms\n", prompt_ids.size(), start_idx, prefill_ms);
        const fermi::HybridStats& s1 = engine.stats();
        const double steps = static_cast<double>(s1.mtp_verify_steps - s0.mtp_verify_steps);
        if (steps < 1.0) return;
        const double hits = static_cast<double>(s1.expert_gpu_hits - s0.expert_gpu_hits);
        const double miss = static_cast<double>(s1.expert_cpu_misses - s0.expert_cpu_misses);
        std::printf("  [decode] %d tok %.1f tok/s | %.2f tok/step accept=%.1f%% | expert hit=%.1f%% | ms/step: draft=%.1f verify=%.1f "
                    "(gpu-wait=%.1f cpu-experts=%.1f) swap=%.1f | %.1f swaps/step\n",
                    generated, generated * 1000.0 / dec_ms, generated / steps,
                    100.0 * static_cast<double>(s1.mtp_accepted - s0.mtp_accepted) / std::max<double>(1.0, static_cast<double>(s1.mtp_drafted - s0.mtp_drafted)),
                    100.0 * hits / std::max(1.0, hits + miss),
                    (s1.ms_draft - s0.ms_draft) / steps, (s1.ms_verify - s0.ms_verify) / steps,
                    (s1.ms_verify_wait - s0.ms_verify_wait) / steps, (s1.ms_verify_cold - s0.ms_verify_cold) / steps,
                    (s1.ms_swap - s0.ms_swap) / steps, static_cast<double>(s1.expert_swaps - s0.expert_swaps) / steps);
    };

    // Accuracy check: prefills tokens[0, start), then feeds the rest as given and reports how the model scored each one.
    // {"tokens":[ids], "start":N, "top_k":20, "path":"step"|"verify"}; "verify" is the 3-token path that decoding uses.
    const auto handle_score = [&](SOCKET client, const std::string& body) {
        const fermi::Json j = fermi::Json::parse(body);
        const fermi::Json* jt = j.find("tokens");
        if (!jt || !jt->is_array()) throw std::runtime_error("tokens must be an array of token IDs");
        std::vector<uint32_t> ids;
        for (const auto& v : jt->arr) {
            const long id = v.type == fermi::Json::Type::Number ? std::stol(v.s) : -1;
            if (id < 0 || id >= static_cast<long>(tok.vocab_size())) throw std::runtime_error("token ID out of range");
            ids.push_back(static_cast<uint32_t>(id));
        }
        const long long start_ll = j.integer("start", 1);
        const int top_k = static_cast<int>(std::clamp<long long>(j.integer("top_k", 20), 1, 1000));
        if (start_ll < 1 || start_ll >= static_cast<long long>(ids.size()) || ids.size() >= static_cast<size_t>(max_ctx - 4))
            throw std::runtime_error("need 1 <= start < token count < context size");
        const size_t start = static_cast<size_t>(start_ll);
        const bool verify = j.str("path") == "verify";

        cache.park_live();
        engine.reset_state();
        std::string out = "{\"positions\":[";
        std::vector<int> order;
        size_t pos = start;
        const auto report = [&](const float* lg) {
            const int n_vocab = static_cast<int>(tok.vocab_size());
            const float mx = *std::max_element(lg, lg + n_vocab);
            double z = 0.0;
            for (int i = 0; i < n_vocab; ++i) z += std::exp(static_cast<double>(lg[i] - mx));
            const double lz = std::log(z) + mx;
            order.resize(static_cast<size_t>(n_vocab));
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            out += (pos == start ? "{" : ",{") + std::string("\"token\":") + std::to_string(ids[pos]) + ",\"logprob\":" + std::to_string(lg[ids[pos]] - lz) + ",\"top\":[";
            for (int k = 0; k < top_k; ++k)
                out += (k ? ",[" : "[") + std::to_string(order[static_cast<size_t>(k)]) + "," + std::to_string(lg[order[static_cast<size_t>(k)]] - lz) + "]";
            out += "]}";
            ++pos;
        };
        std::vector<float> logits;
        engine.prefill_tokens_batched({ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(start)}, true, 1024, cpu_threads);
        engine.copy_last_logits(logits);
        report(logits.data());
        for (size_t fed = start; pos < ids.size(); ) {
            if (verify && fed + 3 <= ids.size()) {
                engine.score_tokens3({ids[fed], ids[fed + 1], ids[fed + 2]}, logits, cpu_threads);
                fed += 3;
                for (size_t t = 0; t < 3 && pos < ids.size(); ++t) report(logits.data() + t * 248320);
            } else {
                engine.forward_token(ids[fed++], true, cpu_threads);
                engine.copy_last_logits(logits);
                report(logits.data());
            }
        }
        send_json(client, 200, out + "]}");
    };

    while (true) {
        SOCKET client = accept(listen_sock, nullptr, nullptr);
        if (client == INVALID_SOCKET) continue;

        std::string method, path, body;
        try {
            if (read_http_request(client, method, path, body)) {
                if (method == "GET" && path == "/health") send_json(client, 200, "{\"status\":\"ok\"}");
                else if (method == "GET" && path == "/v1/models")
                    send_json(client, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"fermi-qwen4-35b-a3b-ud-iq4_xs\",\"object\":\"model\",\"owned_by\":\"fermi\"}]}");
                else if (method == "POST" && path == "/v1/chat/completions") handle_chat(client, body);
                else if (method == "POST" && path == "/fermi/score") handle_score(client, body);
                else send_json(client, 404, error_json("no such endpoint", "not_found"));
            }
        } catch (const std::exception& e) {
            std::printf("  [error] %s\n", e.what());
            send_json(client, 400, error_json(e.what(), "invalid_request"));
        }
        std::fflush(stdout);
        closesocket(client);
    }
}
