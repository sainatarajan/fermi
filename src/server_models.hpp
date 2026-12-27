#pragma once

// What the HTTP server needs from a model: prompt format, output parser, engine and conversation cache.
#include "fermi/bpe_tokenizer.hpp"
#include "fermi/chat_format.hpp"
#include "fermi/inkling2_hybrid.hpp"
#include "fermi/json.hpp"
#include "fermi/qwen4_hybrid.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct ChatRequest {
    std::vector<uint32_t> prompt_ids;
    fermi::Json tools;
    bool has_tools = false;
    int max_tokens = -1; // -1: up to the end of the context
    bool stream = false;
    bool thinking = false;
};

inline uint64_t free_ram() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
}

// Splits generated tokens into reasoning, content and tool calls, and never emits a partial UTF-8 character.
class OutputParser {
public:
    struct Event { enum Kind { Reasoning, Content, Tool } kind; std::string text; fermi::ToolCall call; };
    virtual ~OutputParser() = default;
    virtual std::vector<Event> push(uint32_t id) = 0;
    virtual std::vector<Event> finish() = 0;
    int calls() const noexcept { return calls_; }

protected:
    OutputParser(const fermi::BpeTokenizer& tok, bool reasoning) : tok_(tok), reasoning_(reasoning) {}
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
    bool reasoning_;
    int calls_ = 0;
    std::string buf_;
};

// One conversation is live in the engine at a time. A turn is resume, read_prompt, next until a stop token, end_turn.
class Model {
public:
    using Tokens = std::vector<uint32_t>;
    virtual ~Model() = default;
    virtual const char* id() const = 0;
    // Fills in `thinking` and `prompt_ids`. `effort` is what the client sent, or empty; `think` its on/off switch, if any.
    virtual void render(ChatRequest& req, const fermi::Json& messages, std::string effort, std::optional<bool> think) const = 0;
    virtual std::unique_ptr<OutputParser> parser(const ChatRequest& req) const = 0;
    virtual bool is_stop(uint32_t token) const = 0;
    // Puts the engine in the longest known state that is a prefix of `prompt`; returns how many tokens it covers.
    virtual size_t resume(const Tokens& prompt) = 0;
    // Reads the prompt from token `start` on and returns the first token of the reply.
    virtual uint32_t read_prompt(const Tokens& prompt, size_t start, bool thinking) = 0;
    // Given all tokens so far, the last of which the engine has not seen, returns one or more new ones.
    virtual Tokens next(const Tokens& seq) = 0;
    virtual int pos() const = 0;
    virtual void end_turn(const Tokens& seq, size_t prompt_n) = 0;
    virtual void print_stats(int generated, double ms) const = 0;
    // Reads ids[0, start), then the rest as given, and hands `report` the logits before each of ids[start...].
    virtual void score(const Tokens& ids, size_t start, bool verify, const std::function<void(const float*)>& report) = 0;
};

class Qwen4Parser final : public OutputParser {
public:
    Qwen4Parser(const fermi::BpeTokenizer& tok, const fermi::Json* tools, bool thinking)
        : OutputParser(tok, thinking), tools_(tools), think_end_(tok.special_id("</think>")),
          call_begin_(tok.special_id("<tool_call>")), call_end_(tok.special_id("</tool_call>")) {}

    std::vector<Event> push(uint32_t id) override {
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
    std::vector<Event> finish() override {
        std::vector<Event> ev;
        if (in_call_) end_call(ev, false);
        else flush_text(ev, true);
        return ev;
    }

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
    const fermi::Json* tools_;
    uint32_t think_end_, call_begin_, call_end_;
    bool in_call_ = false;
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
class Qwen4Model final : public Model {
public:
    Qwen4Model(const fermi::BpeTokenizer& tok, int cpu_threads, size_t cache_bytes)
        : tok_(tok), cpu_threads_(cpu_threads), cache_(engine_, cache_bytes), endoftext_(tok.special_id("<|endoftext|>")) {}

    bool init(const std::string& shard1, const std::string& shard2, int max_ctx) {
        if (!engine_.init(shard1, shard2, max_ctx, /*vram_expert_mib=*/4400)) return false;
        const auto& st = engine_.stats();
        std::printf("[fermi-server] Ready! vocab=%zu | VRAM: dense=%.1f MiB, hot_experts=%.1f MiB (%zu slabs), state=%.1f MiB\n",
                    tok_.vocab_size(), st.vram_dense_mib, st.vram_experts_mib, st.hot_experts_resident, st.vram_state_mib);
        return true;
    }

    const char* id() const override { return "fermi-qwen4-35b-a3b-ud-iq4_xs"; }
    void render(ChatRequest& req, const fermi::Json& messages, std::string effort, std::optional<bool> think) const override {
        if (effort == "max") effort = "xhigh";
        if (effort == "medium") effort = "high";
        if (effort != "low" && effort != "high" && effort != "xhigh") effort = think.value_or(false) ? "high" : "off";
        if (!think.value_or(true)) effort = "off";
        req.thinking = effort != "off";
        req.prompt_ids = fermi::render_chat(tok_, messages, req.has_tools ? &req.tools : nullptr, effort);
    }
    std::unique_ptr<OutputParser> parser(const ChatRequest& req) const override {
        return std::make_unique<Qwen4Parser>(tok_, req.has_tools ? &req.tools : nullptr, req.thinking);
    }
    bool is_stop(uint32_t t) const override { return t == tok_.eos_id() || t == tok_.im_end_id() || t == endoftext_; }
    size_t resume(const Tokens& prompt) override { return cache_.resume(prompt); }

    uint32_t read_prompt(const Tokens& prompt_ids, size_t start_idx, bool thinking) override {
        // The follow-up turn re-renders this prompt unchanged up to and including "<think></think>", so checkpoint
        // everything but the last token. With thinking on, the reasoning comes next and clients may drop it from
        // history, so stop before the assistant header instead.
        size_t ckpt_pos = prompt_ids.size() - 1;
        if (thinking) while (ckpt_pos > 0 && prompt_ids[ckpt_pos] != tok_.im_start_id()) --ckpt_pos;
        const auto at = [&](size_t i) { return prompt_ids.begin() + static_cast<std::ptrdiff_t>(i); };
        size_t done = start_idx;
        const auto read_to = [&](size_t end) {
            if (end <= done) return;
            engine_.prefill_tokens_batched({at(done), at(end)}, /*compute_last_logits=*/false, /*chunk_size=*/1024, cpu_threads_);
            cache_.add_live(engine_.save_checkpoint({at(0), at(end)}));
            done = end;
        };
        // If most of the new text comes before the last message, checkpoint there too: another question about the same
        // material can then start from it.
        size_t last_msg = prompt_ids.size() - 1;
        for (int headers = 0; last_msg > 0; --last_msg) if (prompt_ids[last_msg] == tok_.im_start_id() && ++headers == 2) break;
        if (last_msg >= start_idx + 1024) read_to(last_msg);
        read_to(ckpt_pos);
        const uint32_t next = engine_.prefill_tokens_batched({at(done), prompt_ids.end()}, /*compute_last_logits=*/true, /*chunk_size=*/1024, cpu_threads_);
        s0_ = engine_.stats();
        return next;
    }
    Tokens next(const Tokens& seq) override { return engine_.decode_step_speculative(seq.back(), {}, /*n_draft_max=*/2, cpu_threads_); }
    int pos() const override { return engine_.current_pos(); }
    // The next turn usually repeats this reply, so it can resume from here instead of reading it again.
    void end_turn(const Tokens& all, size_t prompt_n) override {
        const Tokens seq(all.begin(), all.end() - 1); // the last token was produced but not processed
        if (seq.size() > prompt_n && static_cast<int>(seq.size()) == engine_.current_pos()) cache_.add_live(engine_.save_checkpoint(seq));
    }
    void print_stats(int generated, double ms) const override {
        const fermi::HybridStats& s1 = engine_.stats();
        const double steps = static_cast<double>(s1.mtp_verify_steps - s0_.mtp_verify_steps);
        if (steps < 1.0) return;
        const double hits = static_cast<double>(s1.expert_gpu_hits - s0_.expert_gpu_hits);
        const double miss = static_cast<double>(s1.expert_cpu_misses - s0_.expert_cpu_misses);
        std::printf("  [decode] %d tok %.1f tok/s | %.2f tok/step accept=%.1f%% | expert hit=%.1f%% | ms/step: draft=%.1f verify=%.1f "
                    "(gpu-wait=%.1f cpu-experts=%.1f) swap=%.1f | %.1f swaps/step\n",
                    generated, generated * 1000.0 / ms, generated / steps,
                    100.0 * static_cast<double>(s1.mtp_accepted - s0_.mtp_accepted) / std::max<double>(1.0, static_cast<double>(s1.mtp_drafted - s0_.mtp_drafted)),
                    100.0 * hits / std::max(1.0, hits + miss),
                    (s1.ms_draft - s0_.ms_draft) / steps, (s1.ms_verify - s0_.ms_verify) / steps,
                    (s1.ms_verify_wait - s0_.ms_verify_wait) / steps, (s1.ms_verify_cold - s0_.ms_verify_cold) / steps,
                    (s1.ms_swap - s0_.ms_swap) / steps, static_cast<double>(s1.expert_swaps - s0_.expert_swaps) / steps);
    }
    void score(const Tokens& ids, size_t start, bool verify, const std::function<void(const float*)>& report) override {
        cache_.park_live();
        engine_.reset_state();
        std::vector<float> logits;
        engine_.prefill_tokens_batched({ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(start)}, true, 1024, cpu_threads_);
        engine_.copy_last_logits(logits);
        report(logits.data());
        for (size_t fed = start; fed + 1 < ids.size(); ) {
            if (verify && fed + 3 <= ids.size()) {
                engine_.score_tokens3({ids[fed], ids[fed + 1], ids[fed + 2]}, logits, cpu_threads_);
                fed += 3;
                for (size_t t = 0; t < 3 && fed - 2 + t < ids.size(); ++t) report(logits.data() + t * 248320);
            } else {
                engine_.forward_token(ids[fed++], true, cpu_threads_);
                engine_.copy_last_logits(logits);
                report(logits.data());
            }
        }
    }

private:
    const fermi::BpeTokenizer& tok_;
    int cpu_threads_;
    fermi::Qwen4HybridEngine engine_;
    ConversationCache cache_;
    uint32_t endoftext_;
    fermi::HybridStats s0_; // when the reply began
};

// Inkling 2 writes a reply as sections: <|message_model|>name<|content_...|>text<|end_message|>
class Inkling2Parser final : public OutputParser {
public:
    Inkling2Parser(const fermi::BpeTokenizer& tok, bool in_text)
        : OutputParser(tok, false), model_(tok.special_id("<|message_model|>")), text_(tok.special_id("<|content_text|>")),
          think_(tok.special_id("<|content_thinking|>")), call_(tok.special_id("<|content_invoke_tool_json|>")),
          end_(tok.special_id("<|end_message|>")), in_(in_text ? In::Text : In::Header) {}

    std::vector<Event> push(uint32_t id) override {
        std::vector<Event> ev;
        if (id == model_ || id == end_ || id == text_ || id == think_ || id == call_) {
            close(ev);
            in_ = id == text_ ? In::Text : id == think_ ? In::Thinking : id == call_ ? In::Call : In::Header;
            reasoning_ = in_ == In::Thinking;
        } else if (in_ != In::Header) { // a header only repeats the tool's name
            buf_ += tok_.decode(id);
            if (in_ != In::Call) flush_text(ev, false);
        }
        return ev;
    }
    std::vector<Event> finish() override {
        std::vector<Event> ev;
        close(ev);
        return ev;
    }

private:
    enum class In { Header, Text, Thinking, Call };
    void close(std::vector<Event>& ev) {
        fermi::ToolCall call;
        if (in_ == In::Call && fermi::parse_tool_call_inkling2(buf_, call)) {
            ev.push_back({Event::Tool, {}, std::move(call)});
            ++calls_;
            buf_.clear();
        } else {
            flush_text(ev, true); // a malformed call is shown to the client instead of hidden
        }
    }
    uint32_t model_, text_, think_, call_, end_;
    In in_;
};

// Finds the longest earlier copy of the last few tokens; what followed it is a free guess at what comes next.
inline std::vector<uint32_t> repeat_draft(const std::vector<uint32_t>& seq, size_t min_match, size_t n_max) {
    constexpr size_t kLongest = 16;
    const size_t n = seq.size();
    size_t best = 0, from = 0;
    for (size_t e = n - 1; e > 0 && best < kLongest; --e) { // e: end of the earlier copy; newest first
        size_t m = 0;
        while (m < kLongest && m < e && seq[e - 1 - m] == seq[n - 1 - m]) ++m;
        if (m > best) { best = m; from = e; }
    }
    if (best < min_match) return {};
    const auto b = seq.begin() + static_cast<std::ptrdiff_t>(from);
    n_max = std::min({n_max, n - from, best - min_match + 1}); // a short match is a weak sign, and wrong guesses cost time
    return {b, b + static_cast<std::ptrdiff_t>(n_max)};
}

class Inkling2Model final : public Model {
public:
    Inkling2Model(const fermi::BpeTokenizer& tok, size_t cache_bytes)
        : tok_(tok), budget_(cache_bytes), user_(tok.special_id("<|message_user|>")), endoftext_(tok.special_id("<|endoftext|>")) {}
    ~Inkling2Model() override { engine_.save_profile(); }

    bool init(const std::string& path, int max_ctx, int vram_mib) {
        if (!engine_.init(path, max_ctx, vram_mib)) return false;
        const auto& st = engine_.stats();
        std::printf("[fermi-server] Ready! vocab=%zu | VRAM: dense=%.0f MiB, hot experts=%.0f MiB (%d), state=%.0f MiB\n",
                    tok_.vocab_size(), st.dense_mib, st.experts_mib, st.expert_slots, st.state_mib);
        return true;
    }

    const char* id() const override { return "fermi-inkling-2-mini-ud-iq4_xs"; }
    void render(ChatRequest& req, const fermi::Json& messages, std::string effort, std::optional<bool> think) const override {
        static const std::pair<const char*, const char*> kLevels[] = {{"none", "0"}, {"off", "0"}, {"minimal", "0.1"}, {"low", "0.2"},
                                                                      {"medium", "0.7"}, {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}};
        std::string level = think.value_or(false) ? "0.9" : "0";
        for (const auto& [name, value] : kLevels) if (effort == name) level = value;
        if (!think.value_or(true)) level = "0";
        req.thinking = level != "0";
        req.prompt_ids = fermi::render_chat_inkling2(tok_, messages, req.has_tools ? &req.tools : nullptr, level);
    }
    std::unique_ptr<OutputParser> parser(const ChatRequest& req) const override {
        return std::make_unique<Inkling2Parser>(tok_, !req.thinking && !req.has_tools);
    }
    bool is_stop(uint32_t t) const override { return t == tok_.eos_id() || t == endoftext_; }

    size_t resume(const Tokens& prompt) override {
        // The live state can also drop the end of its last step, for example tokens past the reply's length limit.
        const auto mis = std::mismatch(seen_.begin(), seen_.end(), prompt.begin(), prompt.end());
        const size_t common = static_cast<size_t>(mis.first - seen_.begin());
        const size_t keep = std::min(common, prompt.size() - 1); // one token must be left to evaluate
        const size_t live = seen_.size() - keep <= undo_ ? keep : 0;
        auto best = snaps_.end();
        for (auto it = snaps_.begin(); it != snaps_.end(); ++it)
            if (it->tokens.size() > live && it->tokens.size() < prompt.size() && std::equal(it->tokens.begin(), it->tokens.end(), prompt.begin()) &&
                (best == snaps_.end() || it->tokens.size() > best->tokens.size())) best = it;
        if (best == snaps_.end() && live > 0) {
            engine_.rollback(static_cast<int>(seen_.size() - live));
            undo_ -= seen_.size() - live;
            seen_.resize(live);
            return live;
        }
        if (best != snaps_.end()) std::rotate(best, best + 1, snaps_.end()); // newest last, so that it is evicted last
        const bool found = best != snaps_.end();
        // Keep the live conversation for later, unless this prompt continues it from an earlier point
        if (!found || common < snaps_.back().tokens.size()) snapshot();
        undo_ = 0;
        const auto hit = !found ? snaps_.end() : std::max_element(snaps_.begin(), snaps_.end(), [&](const Snapshot& a, const Snapshot& b) { return usable(a, prompt) < usable(b, prompt); });
        if (hit == snaps_.end() || usable(*hit, prompt) == 0) {
            engine_.reset();
            seen_.clear();
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        engine_.load_state(hit->data.get(), static_cast<int>(hit->tokens.size()));
        seen_ = hit->tokens;
        std::printf("  [cache] restored a %zu-token conversation in %.0f ms\n", seen_.size(), ms_since(t0));
        return seen_.size();
    }

    uint32_t read_prompt(const Tokens& prompt, size_t start, bool) override {
        const auto read_to = [&](size_t end) {
            const uint32_t next = engine_.prefill(prompt.data() + seen_.size(), end - seen_.size());
            seen_.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(end));
            return next;
        };
        undo_ = 0;
        // Another question about the same material can start from before the last user message, and a repeated request or a
        // follow-up without this turn's reasoning from the end of the prompt.
        size_t last = prompt.size() - 1;
        while (last > 0 && prompt[last] != user_) --last;
        if (last >= start + kMinTokens) { read_to(last); snapshot(); }
        if (prompt.size() - 1 >= seen_.size() + kMinTokens || (prompt.size() > kMinTokens && prompt.size() - 1 > seen_.size())) { read_to(prompt.size() - 1); snapshot(); }
        const uint32_t next = read_to(prompt.size());
        s0_ = engine_.stats();
        drafted_ = accepted_ = 0;
        return next;
    }

    Tokens next(const Tokens& seq) override {
        const size_t room = static_cast<size_t>(std::max(0, engine_.max_ctx() - engine_.pos() - 1));
        const Tokens draft = repeat_draft(seq, kMinMatch, std::min<size_t>(room, fermi::Inkling2Engine::kMaxStep - 1));
        Tokens in{seq.back()};
        in.insert(in.end(), draft.begin(), draft.end());
        Tokens out = engine_.step(in);
        size_t ok = 0;
        while (ok < draft.size() && draft[ok] == out[ok]) ++ok;
        engine_.rollback(static_cast<int>(draft.size() - ok));
        out.resize(ok + 1);
        seen_.insert(seen_.end(), in.begin(), in.begin() + static_cast<std::ptrdiff_t>(ok + 1));
        undo_ = ok;
        drafted_ += draft.size();
        accepted_ += ok;
        return out;
    }
    int pos() const override { return engine_.pos(); }
    void end_turn(const Tokens&, size_t) override { engine_.save_profile(); }

    void print_stats(int generated, double ms) const override {
        const auto& s = engine_.stats();
        const double steps = static_cast<double>(s.steps - s0_.steps), gpu = static_cast<double>(s.expert_gpu - s0_.expert_gpu), cpu = static_cast<double>(s.expert_cpu - s0_.expert_cpu);
        if (steps < 1.0) return;
        std::printf("  [decode] %d tok %.1f tok/s | %.2f tok/step, %zu of %zu drafted tokens kept | experts on GPU %.1f%% | ms/step: %.1f (gpu-wait=%.1f cpu-experts=%.1f) | %.1f swaps/step\n",
                    generated, generated * 1000.0 / ms, generated / steps, accepted_, drafted_, 100.0 * gpu / std::max(1.0, gpu + cpu),
                    (s.ms_step - s0_.ms_step) / steps, (s.ms_wait - s0_.ms_wait) / steps, (s.ms_cold - s0_.ms_cold) / steps, static_cast<double>(s.swaps - s0_.swaps) / steps);
    }

    void score(const Tokens& ids, size_t start, bool verify, const std::function<void(const float*)>& report) override {
        snapshot();
        engine_.reset();
        seen_.clear();
        undo_ = 0;
        std::vector<float> logits;
        const auto put = [&](int row) {
            engine_.copy_logits(row, logits);
            for (float& x : logits) x = 30.0f * std::tanh(x / 30.0f);
            report(logits.data());
        };
        engine_.prefill(ids.data(), start);
        put(0);
        const size_t width = verify ? 3 : 1;
        for (size_t fed = start; fed + 1 < ids.size(); ) {
            const size_t n = std::min(width, ids.size() - 1 - fed);
            engine_.step({ids.begin() + static_cast<std::ptrdiff_t>(fed), ids.begin() + static_cast<std::ptrdiff_t>(fed + n)});
            for (size_t i = 0; i < n; ++i) put(static_cast<int>(i));
            fed += n;
        }
        engine_.reset();
    }

private:
    static constexpr size_t kMinTokens = 1024;             // shorter prompts are quick to read again
    static constexpr uint64_t kMinFreeRam = 2ULL << 30;    // left for other programs
    static constexpr size_t kMinMatch = 3;
    struct Snapshot { Tokens tokens; std::unique_ptr<uint8_t[]> data; size_t bytes = 0; };

    static double ms_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
    static size_t usable(const Snapshot& s, const Tokens& prompt) {
        return s.tokens.size() < prompt.size() && std::equal(s.tokens.begin(), s.tokens.end(), prompt.begin()) ? s.tokens.size() : 0;
    }
    // Copies the live state to RAM, dropping the oldest copies to make room.
    void snapshot() {
        if (seen_.size() < kMinTokens || std::any_of(snaps_.begin(), snaps_.end(), [&](const Snapshot& s) { return s.tokens == seen_; })) return;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t bytes = engine_.state_bytes();
        size_t used = 0;
        for (const Snapshot& s : snaps_) used += s.bytes;
        if (bytes > budget_ || free_ram() + used < kMinFreeRam + bytes) return; // dropping the others would not help
        while (!snaps_.empty() && (used + bytes > budget_ || free_ram() < kMinFreeRam + bytes)) {
            used -= snaps_.front().bytes;
            snaps_.erase(snaps_.begin());
        }
        if (bytes > budget_ || free_ram() < kMinFreeRam + bytes) return;
        Snapshot s{seen_, std::make_unique_for_overwrite<uint8_t[]>(bytes), bytes};
        engine_.save_state(s.data.get());
        snaps_.push_back(std::move(s));
        std::printf("  [cache] kept a %zu-token state (%.0f MiB) in %.0f ms; %zu kept\n", seen_.size(), bytes / 1048576.0, ms_since(t0), snaps_.size());
    }

    const fermi::BpeTokenizer& tok_;
    size_t budget_;
    uint32_t user_, endoftext_;
    fermi::Inkling2Engine engine_;
    Tokens seen_;                 // the tokens in the engine's state
    size_t undo_ = 0;             // how many of the newest it can still drop
    std::vector<Snapshot> snaps_; // least recently used first
    fermi::Inkling2Stats s0_;     // when the reply began
    size_t drafted_ = 0, accepted_ = 0;
};
