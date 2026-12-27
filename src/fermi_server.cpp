#include "fermi/bpe_tokenizer.hpp"
#include "fermi/json.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>

#include "server_models.hpp"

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

// Throws std::runtime_error with a message for the client if the request is not usable.
ChatRequest parse_chat_request(const std::string& body, const Model& model) {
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
    std::optional<bool> on;
    if (think && think->type == fermi::Json::Type::Bool) on = think->b;

    const fermi::Json* tools = j.find("tools");
    if (tools && tools->is_array() && !tools->arr.empty() && j.str("tool_choice") != "none") {
        req.tools = *tools;
        req.has_tools = true;
    }
    const fermi::Json* messages = j.find("messages");
    if (!messages) throw std::runtime_error("messages is required");
    model.render(req, *messages, effort, on);
    return req;
}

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
    int vram_mib = 7100;  // Inkling 2 only: most graphics memory in use on the card, other programs included

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cpu_threads = std::stoi(argv[++i]);
        else if (a == "--cache-mib" && i + 1 < argc) cache_mib = std::stoi(argv[++i]);
        else if (a == "--shard1" && i + 1 < argc) shard1 = argv[++i];
        else if (a == "--shard2" && i + 1 < argc) shard2 = argv[++i];
        else if (a == "--model" && i + 1 < argc) shard1 = argv[++i]; // a single-file model, which is Inkling 2 Mini
        else if (a == "--vram" && i + 1 < argc) vram_mib = std::stoi(argv[++i]);
    }

    std::cout << "[fermi-server] Loading tokenizer & model (ctx=" << max_ctx << ")...\n";
    fermi::BpeTokenizer tok;
    if (!tok.load_from_gguf(shard1)) {
        std::cerr << "[ERROR] Failed to load BPE tokenizer from " << shard1 << "\n";
        return 1;
    }

    const size_t cache_bytes = static_cast<size_t>(std::max(cache_mib, 0)) << 20;
    std::unique_ptr<Model> model;
    if (tok.is_inkling2()) {
        auto m = std::make_unique<Inkling2Model>(tok, cache_bytes);
        if (m->init(shard1, max_ctx, vram_mib)) model = std::move(m);
    } else {
        auto m = std::make_unique<Qwen4Model>(tok, cpu_threads, cache_bytes);
        if (m->init(shard1, shard2, max_ctx)) model = std::move(m);
    }
    if (!model) {
        std::cerr << "[ERROR] Failed to initialize the engine.\n";
        return 1;
    }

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

    const auto handle_chat = [&](SOCKET client, const std::string& body) {
        const ChatRequest req = parse_chat_request(body, *model);
        const auto& prompt_ids = req.prompt_ids;
        const size_t limit = static_cast<size_t>(max_ctx - 4);
        if (prompt_ids.size() >= limit) {
            send_json(client, 400, error_json("the prompt has " + std::to_string(prompt_ids.size()) + " tokens but this server's context holds " +
                                              std::to_string(limit) + " (--ctx)", "context_length_exceeded"));
            return;
        }

        const auto t_prefill0 = std::chrono::steady_clock::now();
        const size_t start_idx = model->resume(prompt_ids);
        uint32_t next_tok = model->read_prompt(prompt_ids, start_idx, req.thinking);
        const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill0).count();
        const int eval_prompt_n = static_cast<int>(prompt_ids.size() - start_idx);

        static uint64_t n_requests = 0;
        const std::string id = "chatcmpl-fermi-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(++n_requests);
        const std::string head = "{\"id\":\"" + id + "\",\"created\":" + std::to_string(std::time(nullptr)) + ",\"model\":\"" + model->id() + "\",";
        bool connected = true;
        const auto send_chunk = [&](const std::string& delta) {
            connected = connected && send_all(client, "data: " + head + "\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":" +
                                                          delta + ",\"finish_reason\":null}]}\n\n");
        };
        if (req.stream) {
            connected = send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            send_chunk("{\"role\":\"assistant\"}");
        }

        const auto parser = model->parser(req);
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

        const auto t_dec0 = std::chrono::steady_clock::now();
        const int max_new = req.max_tokens < 0 ? max_ctx : req.max_tokens;
        int generated = 0;
        bool stopped = model->is_stop(next_tok);
        std::vector<uint32_t> seq = prompt_ids; // everything the engine has been given or has produced
        seq.push_back(next_tok);
        if (!stopped && max_new > 0) { emit(parser->push(next_tok)); generated = 1; }
        while (!stopped && connected && generated < max_new && model->pos() < max_ctx - 4) {
            const auto batch = model->next(seq);
            seq.insert(seq.end(), batch.begin(), batch.end());
            for (uint32_t t : batch) {
                next_tok = t;
                if (model->is_stop(t)) { stopped = true; break; }
                emit(parser->push(t));
                if (++generated >= max_new) break;
            }
        }
        emit(parser->finish());
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();

        const char* finish = !stopped ? "length" : parser->calls() ? "tool_calls" : "stop";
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

        model->end_turn(seq, prompt_ids.size());

        std::printf("  [prompt] %zu tok (%zu cached) in %.0f ms\n", prompt_ids.size(), start_idx, prefill_ms);
        model->print_stats(generated, dec_ms);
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
        model->score(ids, start, verify, report);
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
                    send_json(client, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + std::string(model->id()) + "\",\"object\":\"model\",\"owned_by\":\"fermi\"}]}");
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
