# Fermi

A custom, hardware-specialized local LLM inference engine (inspired by Strata, Halogen, and oMLX) engineered specifically for hybrid GPU+CPU+NVMe MoE inference on an **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, SM 8.9)** paired with an **AMD Ryzen 9 8945HS (AVX-512)** and **32 GB RAM**.

---

## Current Results (2026-12-22)

`Qwen4-35B-A3B UD-IQ4_XS`, greedy, thinking off, 16K context, on the laptop below.

### Single 10K-token prompt, 256 generated tokens

| Metric | llama.cpp `b13533` (1 run) | Strata `0.1.84` (3 runs) | **Fermi (2 runs)** |
| :--- | ---: | ---: | ---: |
| **Cold prefill** | 222 tok/s | 999–1,008 tok/s | **1,244–1,284 tok/s** |
| **Cold TTFT** | 45.2 s | 9.9–10.0 s | **7.8–8.1 s** |
| **Cold decode** | 18.0 tok/s | 32.5–34.4 tok/s | **41.9–44.6 tok/s** |
| **Warm TTFT** (follow-up on the cached prefix) | 2.70 s | 0.89–1.19 s | **0.49–0.55 s** |
| **Warm decode** | 26.1 tok/s | 40.9–48.1 tok/s | **53.0–53.4 tok/s** |
| **Peak VRAM** | **6,336 MiB** | 6,654 MiB | 6,942 MiB |
| **Peak RAM** | 19.1 GiB | **16.2 GiB** | 17.9 GiB |

Strata ran earlier the same day, not alternating with these Fermi runs. The prompt is `benchmarks/prompts/code_10k.txt`; Fermi's `fermi_expert_profile.bin` was learned from it. These Fermi runs predate the accuracy fixes below; run back to back, the old and new builds read the prompt equally fast (8.0–8.1 s).

### Agentic suites

| Suite | Fermi | Strata |
| :--- | ---: | ---: |
| **Bug fixing:** tasks solved | 12/12 (1 run) | 24/24 (2 runs) |
| Bug fixing: valid tool calls | 72/72 | 130/130 |
| Bug fixing: total time for 12 tasks | 153 s | 145–213 s; a third, unfinished run did 10 tasks in 101 s (Fermi: 109 s) |
| **Growing chat** (8K to 14.5K tokens): median TTFT per turn | **1.10–1.16 s** (2 runs) | 1.46–1.72 s (3 runs) |
| Growing chat: median decode | 46.5–49.5 tok/s | 35.3–49.3 tok/s |
| Growing chat: total time | **43.4–44.4 s** | 47.2–59.5 s |
| **Side request:** TTFT on returning to a 10K chat | **0.7–0.9 s** (1 run) | 7.0–10.7 s (2 runs) |
| **Recall** at 13K tokens: right file and function | 50/50 (1 run) | 50/50 and 49/50 (2 runs) |
| Recall: right line number | 36/50 | 38/50 and 40/50 |
| Recall: TTFT for later questions | **0.51 s** | 8.9–11.8 s |
| Peak VRAM over all suites | 7,072 MiB | **6,654 MiB** |

- **Strata varies between runs**, so treat small differences, including bug-fix time, as ties.
- **Strata ran with its default conversation-cache settings.** They keep a RAM reserve, which may be why it re-reads long chats here; that is not confirmed.

### Accuracy against llama.cpp

Both engines were scored on the same real next tokens after prompts of 300 to 14,000 tokens (3,446 positions):

- **Loss:** Fermi's NLL differs from llama.cpp's (f16 KV) by +0.001 ± 0.003, so no loss is measurable.
- **Top choice:** both pick the same top token 98.7% of the time.
- **KL divergence:** 0.012. On three of the texts, llama.cpp differs from itself by 0.005–0.035 when run as a server, in one batch or on the CPU.

Two bugs were fixed on 2026-12-22; before that, KL was 0.041 and the top token matched 96.4% of the time:

- **Q6_K weights during decoding:** a borrow between packed bytes made many weights off by one, in every layer's gates and in the output matrix.
- **PLE convolution:** it read the last 4 tokens instead of every third token (t, t-3, t-6, t-9).

One known difference remains. Past 2,048 tokens the model is meant to attend only to the positions its indexer picks, and Fermi attends to all of them. Making llama.cpp do the same at 14,000 tokens did not raise its loss (-0.011 ± 0.007, 450 positions).

Raw data is in `benchmarks/results/` (`bench_10k_all3_*`, `agentic/`, `score_parity/`). In the 10K reports from before 12:40 on 2026-12-22, Strata was thinking even though they say it wasn't.

---

## Quick Start

```powershell
# Build (MSVC C++20 /arch:AVX512 + CUDA 12.9, sm_89)
powershell -ExecutionPolicy Bypass -File scripts/build.ps1

# Start the OpenAI-compatible server with a 16K context (the default is 4096)
.\build\fermi_server.exe --port 8095 --ctx 16384

# Try it
Invoke-RestMethod http://127.0.0.1:8095/v1/chat/completions -Method Post -ContentType application/json `
  -Body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

| Server option | Default | Meaning |
| :--- | :--- | :--- |
| `--port` | `8095` | HTTP port (localhost) |
| `--ctx` | `4096` | Maximum context in tokens |
| `--threads` | `8` | CPU threads for experts |
| `--cache-mib` | `1024` | RAM for parked conversations |
| `--shard1`, `--shard2` | paths under `C:\models\` | GGUF shards |

Endpoints:

- `GET /health`, `GET /v1/models`
- `POST /v1/chat/completions`: streaming or not. Supports `tools`, `tool_choice: "none"`, `max_tokens`, `enable_thinking` and `reasoning_effort`. Without `max_tokens`, a reply can run to the end of the context. A prompt that doesn't fit gets a 400 error with code `context_length_exceeded`.
- `POST /fermi/score`: scores given token IDs; used by `score_parity.py`.

After each reply the server prints decode speed, MTP acceptance, expert hit rate and time per step.

### Benchmarking

```powershell
# All three engines on the same ~10K-token prompt
uv run benchmarks/bench_10k_all3.py --no-kill-stray

# Fermi only, on a fixed ~10,000-token prompt
uv run benchmarks/bench_10k_all3.py --engines fermi --no-kill-stray --prompt-file benchmarks/prompts/code_10k.txt

# Agentic suites: repair, growth, side, recall
uv run benchmarks/bench_agentic.py run --engine fermi --suite growth
uv run benchmarks/bench_agentic.py report

# Next-token accuracy against llama.cpp
uv run benchmarks/score_parity.py fermi
uv run benchmarks/score_parity.py llama
uv run benchmarks/score_parity.py report
```

- Without `--no-kill-stray`, the script kills engine processes that are already running.
- Without `--prompt-file`, the prompt is trimmed to 10,000 tokens with llama.cpp's tokenizer, so a run without llama.cpp uses the untrimmed prompt (~12,150 tokens).
- The engines need 14–20 GB of RAM each. Close other large programs first.

---

## How It Works

- **Placement:** dense weights (~2.0 GB) and about 1,800 of the 10,240 trunk experts, the most used ones (~3 GB at 16K context), live in VRAM. Experts are also loaded into RAM at startup as far as free memory allows. Those pages stay file-backed, so Windows can reclaim them.
- **Short prefill (up to 1,024 tokens):** experts missing from VRAM are split by how many of the new tokens use them. Busy ones are streamed to the GPU while the CPU runs the rest.
- **Longer prefill:** runs one layer at a time over the whole prompt. Experts missing from VRAM are packed into pinned memory while the GPU runs the attention half, then streamed over PCIe.
- **GDN recurrence:** handled 16 tokens per pass over the state, as an exact rearrangement of the per-token loop. The kernel is 5.3× faster than the per-token version (1.6 vs 8.5 ms per 1,024 tokens).
- **Decode:** MTP drafts 2 tokens and one fused pass verifies 3. Hot experts run on the GPU in 4 launches per layer, cold ones on 8 Zen 4 cores with AVX-512 VNNI. CUDA graphs cover the GDN layers and shared experts.
- **Conversation cache:** the live conversation stays in VRAM. When another prompt arrives, a conversation of 1,024 tokens or more is parked in RAM (up to ~390 MiB at 10K tokens, ~40–60 ms). Checkpoints are also saved after each reply, so the next turn does not read it again, and before the last message of a long prompt, so another question about the same material is quick. Parking stops when less than 2 GB of RAM would stay free.
- **Expert swaps:** a decaying decode-time heat map picks up to 48 swaps per step, uploaded while the next step runs. The hit rate on the 10K benchmark is 70–74% cold and 74–79% warm.
- **Tokenizer and chat template:** token IDs match llama.cpp on the four files tested (up to 60,786 tokens). Prompts with tools, tool calls and reasoning match the model's own Jinja template token for token on the four cases tested.

### Known Limits

- **Follow-up turns:** 380–870 new tokens take about 1.0–1.5 s to read.
- **RAM:** about 4 GB stays available on this 32 GB machine while Fermi runs. It fell to 1.2 GB once, before the conversation cache was made to leave 2 GB free. If Windows reclaims expert pages, decode slows down.
- **VRAM:** the highest peak measured was 7,072 MiB, at 13K tokens, against a 7,200 MiB target.
- **Repeatability:** the same prompt can give slightly different text, because experts move between GPU and CPU and the two round differently.
- **Rounding sensitivity:** in long prefill, a one-in-a-million change in GDN output changed about half of the last layer's top-8 expert picks. The next token didn't change. BF16 storage between layers is the main suspect, but that is untested.
- **Tool choice:** `required` and named functions are not enforced.
- **Sampling:** output is greedy only.
- **Hardware:** built only for `sm_89` and AVX-512 VNNI.

---

## Phase 0: Hardware & Environment Audit

Audited on `2026-12-20`:

| Component | Specification / Measured Value |
| :--- | :--- |
| **OS** | Windows NT `10.0.26300.10251` (`26H2`, Home) |
| **CPU** | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (8C / 16T, 4.0 GHz base, AVX-512) |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (SM 8.9 Ada Lovelace, 32 MB L2, 256 GB/s GDDR6) |
| **VRAM** | `8,188 MiB` total (`7,723 MiB` free at idle) |
| **GPU Power / Clocks** | `55 W` default / `90 W` max (Dynamic Boost) · Max `3,105 MHz` core / `8,001 MHz` mem |
| **PCIe Link** | Gen 4 x8 |
| **NVIDIA Driver** | `617.42` |
| **CUDA Toolkit** | `12.9` (`V12.9.86`, `nvcc` in `PATH`) |
| **System RAM** | `31.29 GB` usable (`32 GB` installed; `16.84 GB` free at audit; `36.54 GB` pagefile) |
| **NVMe Storage** | `C:\` `631.35 GB` total / **`296.35 GB` free** · `D:\` `292.97 GB` total / **`60.71 GB` free** |
| **Python / uv** | `uv 0.14.0` (`C:\Users\saina\.local\bin\uv.exe`) + Python `3.12.10` |
| **llama.cpp** | `C:\llama\llama-server.exe` — **build `b13533`** (`1.2.0-dev`, commit `1e74fb875`, CUDA 12, `--moe-cache-fit` enabled; previous `b13378` backed up at `C:\llama-b13378`) |
| **Strata** | `0.1.84` (installed after the audit; used as the main baseline) |

### Verified Local Model Shards

Path: `C:\models\Qwen4-35B-A3B-UD-IQ4_XS\`

| Shard | Size | Purpose |
| :--- | ---: | :--- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `19.107 GB` | Main MoE + attention weights |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | `10.729 GB` | Per-Layer Embeddings (PLE) / Engram shard |
| **Total** | **`29.836 GB`** | Hybrid VRAM + RAM + lazy NVMe mmap |

> **Memory Budget Note:** With 31.29 GB usable RAM and 8 GB VRAM, the combined 29.84 GB model cannot be fully locked into RAM alongside Windows + apps without paging. Using `--load-mode mmap --lazy-mode on --moe-cache-fit` (without mixing `-ot per_layer_token_embd=CPU`) lets `llama.cpp` fit hot experts/attention in VRAM+RAM while lazily reading Shard 2 PLE/Engram tensors on demand.

---

## Installing `llama.cpp` `b13435+` (Windows CUDA)

The baselines need `--moe-cache-fit`, added in `b13435`. This machine already runs `b13533`. To upgrade an older install such as `b13378` without compiling:

```powershell
# 1. Back up existing C:\llama
Rename-Item C:\llama C:\llama-b13378

# 2. Download the latest llama.cpp Windows CUDA 12.x release (>= b13435) from:
#    https://github.com/ggml-org/llama.cpp/releases
#    Files needed:
#      - llama-b<BUILD>-bin-win-cuda-12.4-x64.zip  (or cuda-12.x)
#      - cudart-llama-bin-win-cuda-12.4-x64.zip    (if not using system CUDA 12.9 DLLs)
#    Extract both into C:\llama\

# 3. Verify build >= b13435 and --moe-cache-fit support
& "C:\llama\llama-server.exe" --version
& "C:\llama\llama-server.exe" --help | Select-String "moe-cache-fit"
```

---

## Workspace Layout

```text
fermi/
├── README.md
├── CMakeLists.txt
├── fermi_expert_profile.bin     # Expert popularity, rewritten by the server after long prompts
├── scripts/build.ps1            # Configure + build everything
├── include/fermi/               # Public headers
├── src/
│   ├── fermi_server.cpp         # OpenAI-compatible HTTP server + prefix cache
│   ├── qwen4_hybrid.cu          # Hybrid engine: placement, prefill, MTP decode, expert swaps
│   ├── cuda_prefill_ops.cu      # Prefill kernels (GEMM, blocked GDN, QSA, PLE)
│   ├── cuda_engine_ops.cu       # Decode/verify kernels
│   ├── cuda_quant.cu            # Quantized GEMV + fused hot-expert kernels
│   ├── cuda_dev_load.hpp        # Aligned loads and lookups for quant blocks
│   ├── cpu_quant_vnni.cpp       # AVX-512 VNNI experts + thread pool
│   ├── qwen4_model.cpp, gguf.cpp  # GGUF mapping, direct-IO PLE reads, RAM preload
│   ├── bpe_tokenizer.cpp        # Tokenizer
│   ├── chat_format.cpp          # Chat template, tool-call rendering and parsing
│   ├── qwen4_engine.cpp         # All-CPU reference engine
│   └── main.cpp, phase2..4_test.cpp  # Verification binaries
└── benchmarks/
    ├── bench_10k_all3.py        # 10K llama.cpp / Strata / Fermi comparison
    ├── bench_agentic.py         # Bug-fix, growing-chat, side-request and recall suites
    ├── agentic_repo/, agentic_tasks.py  # Bug-fix project and its planted bugs
    ├── score_parity.py          # Next-token accuracy against llama.cpp
    ├── run_baseline.py          # Phase 0 llama.cpp baselines
    ├── run_strata_baseline.py   # Phase 0 Strata baselines
    ├── arena_ui.py, arena_ui.html  # Arena UI
    ├── prompts/                 # Deterministic prompts
    └── results/                 # Timestamped JSON + Markdown reports
```

---

## Running Phase 0 Baselines

```powershell
# Full Phase 0 suite (Prefill/Decode 4K/16K/32K, MTP off vs n-max=2, Warm Agent Turn, Telemetry, 5-min Thermal)
uv run benchmarks/run_baseline.py

# Quick smoke run (skips 32K and 5-minute thermal run)
uv run benchmarks/run_baseline.py --quick

# Run specific suites only
uv run benchmarks/run_baseline.py --suites prefill_decode mtp warm_turn

# Allow running on build < b13435 without --moe-cache-fit (for comparison only)
uv run benchmarks/run_baseline.py --allow-legacy-build --quick
```

Results are saved to `benchmarks/results/baseline_<timestamp>.json` and `benchmarks/results/baseline_<timestamp>.md`.

---

## Phase 0 Measured Baselines (`Qwen4-35B-A3B UD-IQ4_XS`, RTX 4060 Laptop 8 GB + Ryzen 9 8945HS 32 GB LPDDR5X-6400)

| Metric | `llama.cpp b13533` Auto (`cpu_share=0.0`) | `llama.cpp b13533` Tuned (`cpu_share=1.0, mib=3200`) | **Strata `v0.2.33 / 0.1.84`** (`INT8` KV, Full Perf) |
| :--- | ---: | ---: | ---: |
| **Cold Prefill (16K / 32K–45K)** | 1,021 / 1,051 tok/s | 255 / 262 tok/s | **1,008 / 1,072 tok/s** |
| **Decode @ 4K / 16K / 32K** | 20.1 / 25.7 / 22.2 tok/s | 31.3 / 28.5 / 31.0 tok/s | **32.9 / 32.5 / 33.8 tok/s** |
| **`fresh_gen` Decode (MTP)** | 23.12 tok/s (`0.86×`) | 32.07 tok/s (`1.02×`) | **35.0 tok/s** |
| **`multi_tool_turn` Decode (MTP)** | 26.77 tok/s (`1.08×`) | **37.60 tok/s (`1.24×`)** | 35.9 tok/s |
| **Warm Agent Turn TTFT (16K+)** | 1,719 ms | 1,547 ms | **1,094 ms** |
| **5-Min Sustained Thermal** | 28.57 tok/s mean (`+1.66%` drift, 45.3 W, 69 °C) | — | — |
| **Peak VRAM** | 6,645 MiB | 6,613 MiB | 6,782 MiB |
| **Peak RAM RSS** | 19.2 GiB | 20.1 GiB | **12.1 GiB** *(WDDM cap)* |
| **Peak Disk Read (16K / 32K)** | 503 / 102 MB/s | 3,438 / 64 MB/s | **1,924 / 1,961 MB/s** *(SSD expert streaming)* |

### Phase 0 Takeaways for Fermi Phase 1
1. **`llama.cpp` forces a 4× prefill vs. decode trade-off** (static `--moe-cache-cpu-share`), whereas Strata gets both `1,072 tok/s` prefill and `33–36 tok/s` decode.
2. **Strata hits a 32 GB Windows WDDM RAM wall (`12.1 GiB` RSS)** and streams **~2 GB/s from NVMe** on every run — which is why `llama.cpp` with `cpu_share=1.0` (`19.6 GiB` RAM, zero SSD expert faults) actually beat Strata on `multi_tool_turn` (**37.6 vs. 35.9 tok/s**).
3. **Fermi's concrete Phase 1 target:** Combine Strata's phase-aware GPU prefill (`>1,070 tok/s`) + parallel GPU/CPU decode with **100% RAM-resident experts on 32 GB Windows** (zero SSD expert faults), **Zen 4 AVX-512 multi-token (`T=2..4`) `IQ4_XS` kernels**, and **zero-copy 2-shard GGUF loading** to push sustained decode into the **45–55+ tok/s** range and warm TTFT **< 1,000 ms**.

---

## Verification Binaries

`scripts/build.ps1` also builds these:

```powershell
.\build\fermi_phase1.exe   # Zero-copy 2-shard GGUF + Direct-IO PLE + AVX-512 + WDDM mailbox
.\build\fermi_phase2.exe   # Real-weight CUDA & 512-bit ZMM VNNI parity + blk.0 MoE test
.\build\fermi_phase3.exe   # Full 40-layer CPU-reference greedy generation
.\build\fermi_phase4.exe   # Hybrid RTX 4060 + Ryzen 9 8945HS decode benchmark
```

## Engine Progression

### 10K-prompt benchmark (all on 2026-12-22)

| Build | Prefill | Cold decode | Warm decode | Runs |
| :--- | ---: | ---: | ---: | ---: |
| Q-scale and tokenizer fixes | 665 tok/s | 25.2 tok/s | 30.1 tok/s | 1 |
| RAM preload, fused hot experts, async swaps | 827–848 tok/s | 28.3–30.9 tok/s | 36.8 tok/s | 2 |
| Blocked GDN recurrence | 1,137–1,169 tok/s | 29.4–29.7 tok/s | 33.4–35.7 tok/s | 2 |
| Faster quant kernels, RAM trimming, 48 swaps per step | 1,278–1,303 tok/s | 44.5–48.2 tok/s | 53.2–59.6 tok/s | 4 |
| Tool calls, conversation cache, VRAM held under 7,200 MiB at 16K | 1,178–1,232 tok/s | 41.5–43.2 tok/s | 52.0–53.2 tok/s | 3 |
| **Fast follow-ups** (growing-chat wait per turn: 2.44 s to 1.15 s) | **1,244–1,284 tok/s** | **41.9–44.6 tok/s** | **53.0–53.4 tok/s** | 2 |

### Early phases (no MTP)

| Milestone | Decode (`T=1`, No MTP) | VRAM Used | Key Achievement |
| :--- | ---: | ---: | :--- |
| **Phase 3 (All-CPU Reference)** | `0.63 tok/s` | `0 MiB` | Exact 40-layer `qwen4exp` (GDN + QSA + mHC + Direct-IO PLE + MoE) |
| **Phase 4A (First Hybrid GPU+CPU)** | `2.82 tok/s` | `5,108 MiB` | All `1,950 MiB` dense + `1,880` hot experts in VRAM |
| **Phase 4B (`__dp4a` + Warm)** | `6.92 tok/s` | `6,018 MiB` | SM 8.9 `__dp4a` `Q8_0`/`Q4_K`/`IQ4_XS` + 8-core `SpinPool` |
| **Phase 4C (Parallel Cold VNNI + Adaptive Cache)** | **`12.77–14.47 tok/s`** | `5,993–6,018 MiB` | 1-core-per-expert VNNI, `__dp4a` `Q5_K`/`Q6_K` (`LM-Head = 2.33 ms`, `179 GB/s`), **`70.5%` online VRAM hit rate** |
| **Phase 5 (`fermi_server.exe`)** | **`14.47 tok/s`** (streaming SSE) | `5,993 MiB` | Full 248K BPE tokenizer, Qwen4 chat template, GDN+KV prefix cache, Winsock2 OpenAI API |
