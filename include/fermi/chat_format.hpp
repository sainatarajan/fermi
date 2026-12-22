#pragma once

#include "fermi/bpe_tokenizer.hpp"
#include "fermi/json.hpp"

#include <string>
#include <vector>

namespace fermi {

struct ToolCall {
    std::string name;
    std::string arguments; // JSON object text, as OpenAI clients expect
};

// Renders an OpenAI chat request with Qwen4's own chat template and tokenizes it. `effort` is off, low, high or xhigh.
// Control tokens come only from the template: the same text inside a message stays plain text.
// Throws std::runtime_error if the messages can't be represented.
std::vector<uint32_t> render_chat(const BpeTokenizer& tok, const Json& messages, const Json* tools, const std::string& effort);

// Parses the text between <tool_call> and </tool_call>. Values are typed by the tool's JSON schema.
// Returns false if the text isn't a well-formed call.
bool parse_tool_call(const std::string& text, const Json* tools, std::vector<ToolCall>& out);

} // namespace fermi
