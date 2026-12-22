# Fermi

A local inference engine for one model on one kind of machine: `Qwen4-35B-A3B UD-IQ4_XS` (29.8 GB) on a laptop with an 8 GB RTX 4060 and 32 GB of RAM. It splits the MoE experts between GPU and CPU, reads long prompts at about 1,250 tok/s, and serves an OpenAI-compatible API. C++20 and CUDA, with no third-party libraries.

## Results

Measured on 2026-12-22 with a Ryzen 9 8945HS, greedy decoding, thinking off and a 16K context.

### 10K-token prompt, 256 generated tokens

| Metric | llama.cpp `b13533` (1 run) | Strata `0.1.84` (3 runs) | **Fermi (2 runs)** |
| :--- | ---: | ---: | ---: |
| Cold prefill | 222 tok/s | 999–1,008 tok/s | **1,244–1,284 tok/s** |
| Cold TTFT | 45.2 s | 9.9–10.0 s | **7.8–8.1 s** |
| Cold decode | 18.0 tok/s | 32.5–34.4 tok/s | **41.9–44.6 tok/s** |
| Warm TTFT (follow-up on the cached prompt) | 2.70 s | 0.89–1.19 s | **0.49–0.55 s** |
| Warm decode | 26.1 tok/s | 40.9–48.1 tok/s | **53.0–53.4 tok/s** |
| Peak VRAM | **6,336 MiB** | 6,654 MiB | 6,942 MiB |
| Peak RAM | 19.1 GiB | **16.2 GiB** | 17.9 GiB |

- Fermi's record of which experts are used most was learned from this same prompt, which may help it here.
- llama.cpp trades prefill against decode. In an earlier test on 16K+ prompts, other settings gave it about 1,020–1,050 tok/s prefill and 20–26 tok/s decode.
- The Fermi runs predate its latest accuracy fixes. Prefill time was unchanged in a direct comparison.

### Agent-style workloads

| Workload | Fermi | Strata |
| :--- | ---: | ---: |
| Bug fixing: tasks solved | 12/12 (1 run) | 24/24 (2 runs) |
| Bug fixing: time for 12 tasks | 153 s | 145–213 s |
| Growing chat, 8K to 14.5K tokens: median TTFT | **1.10–1.16 s** (2 runs) | 1.46–1.72 s (3 runs) |
| Growing chat: total time | **43.4–44.4 s** | 47.2–59.5 s |
| Returning to a 10K chat after another request: TTFT | **0.7–0.9 s** (1 run) | 7.0–10.7 s (2 runs) |
| Recall at 13K tokens: right file and function | 50/50 (1 run) | 50/50 and 49/50 (2 runs) |
| Recall: right line number | 36/50 | 38/50 and 40/50 |
| Peak VRAM | 7,072 MiB | **6,654 MiB** |

Strata varies between runs, so treat small differences as ties. It ran with its default conversation-cache settings.

### Accuracy

Compared with llama.cpp (f16 KV) on the same 3,446 next-token predictions, after prompts of 300 to 14,000 tokens:

- **Loss:** differs by +0.001 ± 0.003 NLL, so none is measurable.
- **Top token:** the same 98.7% of the time.
- **KL divergence:** 0.012. llama.cpp differs from itself by 0.005–0.035 depending on how it is run.

## Requirements

- Windows, with Visual Studio (C++ x64 tools and CMake) and CUDA 12.9
- An RTX 40-series GPU (`sm_89`) with 8 GB of VRAM, and a CPU with AVX-512 VNNI
- 32 GB of RAM, with most of it free
- Both GGUF shards of `Qwen4-35B-A3B-UD-IQ4_XS`, by default in `C:\models\Qwen4-35B-A3B-UD-IQ4_XS\`

## Quick start

```powershell
# Build
powershell -ExecutionPolicy Bypass -File scripts/build.ps1

# Start the server
.\build\fermi_server.exe --ctx 16384

# Try it
Invoke-RestMethod http://127.0.0.1:8095/v1/chat/completions -Method Post -ContentType application/json `
  -Body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--port` | `8095` | HTTP port (localhost) |
| `--ctx` | `4096` | Maximum context in tokens |
| `--threads` | `8` | CPU threads for experts |
| `--cache-mib` | `1024` | RAM for parked conversations |
| `--shard1`, `--shard2` | paths under `C:\models\` | GGUF shards |

## API

- `POST /v1/chat/completions`: streaming or not, with `tools`, `max_tokens`, `enable_thinking` and `reasoning_effort`. Without `max_tokens`, a reply can run to the end of the context. A prompt that doesn't fit returns a 400 error.
- `GET /v1/models` and `GET /health`
- `POST /fermi/score`: scores given token IDs, for accuracy tests.

## How it works

- **Placement:** dense weights and the roughly 1,800 most-used of 10,240 experts live in VRAM. The rest stay in RAM as far as it allows, and the per-layer embeddings are read from the SSD.
- **Prefill:** prompts over 1,024 tokens run one layer at a time, streaming missing experts over PCIe while the GPU does attention. For shorter ones, the CPU runs the less-used experts.
- **Decode:** the model's MTP head drafts 2 tokens and one pass verifies 3. Hot experts run on the GPU and cold ones on the CPU with AVX-512 VNNI. Experts are swapped as usage shifts.
- **Conversation cache:** the live conversation stays in VRAM and others are parked in RAM, so returning to one doesn't mean reading it again.

## Limitations

- Greedy decoding only; sampling settings have no effect.
- `tool_choice` supports `none`, but `required` and named functions are not enforced.
- The same prompt can give slightly different text, because experts move between GPU and CPU and the two round differently.
- Past 2,048 tokens the model is meant to attend only to positions chosen by its indexer. Fermi attends to all of them, with no measured loss in accuracy.
- If Windows runs short of RAM and reclaims expert pages, decode slows down.

## Source guide

| File | Contents |
| :--- | :--- |
| `src/fermi_server.cpp` | HTTP server and conversation cache |
| `src/qwen4_hybrid.cu` | Engine: placement, prefill, decode, expert swaps |
| `src/cuda_*.cu` | GPU kernels |
| `src/cpu_quant_vnni.cpp` | CPU expert kernels and thread pool |
| `src/gguf.cpp`, `src/qwen4_model.cpp` | Model loading |
| `src/bpe_tokenizer.cpp`, `src/chat_format.cpp` | Tokenizer, chat template and tool calls |
| `src/qwen4_engine.cpp` | CPU-only reference engine |
