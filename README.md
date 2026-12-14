![Grayskull e150 Banner](diagrams/logo.png)

# `grayskull-e150-qwen3` — Native `ttnn` Qwen3 & DeepSeek-R1-7B Inference Engine for Tenstorrent Grayskull `e150`

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](VERSION)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Tenstorrent-Grayskull%20e150%20(108%20cores%20%40%201202MHz)-teal.svg)](BENCHMARKS.md)
[![tt-metal](https://img.shields.io/badge/tt--metal-v0.55.0-brightgreen.svg)](TROUBLESHOOTING.md)
[![Tests](https://img.shields.io/badge/pytest-26%2F26%20passing-success.svg)](tests/)
[![NIAH](https://img.shields.io/badge/Live%20NIAH%202K--40K-18%2F18%20(100%25)-brightgreen.svg)](LONG-CONTEXT-OFFLOAD.md)

A self-contained, standalone native `ttnn` LLM inference engine built specifically for **Tenstorrent Grayskull `e150`** (`/dev/tenstorrent/0`, `device_id=0`, **`12×9 = 108` Tensix worker cores**, **`1202 MHz` AICLK**, **`8.0 GiB` LPDDR4-3700 DRAM**, **`PCIe Gen4 x16`**, `170 W` TDP) running `tt-metal v0.55.0`.

Supports **Qwen3-4B** (`qwen3:4b-q4_K_M`, `bfp8`), **Qwen3-0.6B** (`bfp8`), and **DeepSeek-R1-Distill-Qwen-7B** (`7.62B`, `bfp4_mlp` in [`deepseek-r1-7b/`](deepseek-r1-7b/README.md)) — from **`4K–16K` native on-device DRAM** up to **`32K–40K` (Qwen3-4B)** and **`32K–64K` (DeepSeek-R1-7B)** via exact online-softmax Host-RAM ("system VRAM") paged KV-cache offloading.

**Standalone Native `ttnn` Serving — Zero Ollama Runtime Required:**
- **First-class OpenAI-compatible HTTP server:** `e150_server.py` listens on **`127.0.0.1:11437`** (refusing `11434`) exposing `POST /v1/chat/completions`, `POST /v1/chat/completions_batch`, `GET /v1/models`, and `GET /health` (plus an optional `/api/chat` shim for legacy clients).
- **Direct HuggingFace `safetensors` + GGUF v3 Loaders (Zero External Deps):** Pass `--model-path /path/to/hf_safetensors_dir` (`config.json` + single or sharded `*.safetensors` + `tokenizer.json`, pure-Python `mmap` reader with zero `safetensors`/`transformers` packages!) **or** any local `.gguf` file / cached blob.

---

## Headline Empirical Results on Grayskull `e150` vs `e75` vs CPU

| Model & Profile | Workload | 8T CPU Ollama | Grayskull `e75` (`88c @ 1000 MHz`) | **Grayskull `e150` (`108c @ 1202 MHz`)** | `e150` vs `e75` | `e150` vs CPU |
|---|---|---:|---:|---:|---:|---:|
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Prefill (`S=256`) | `30.1 tok/s` | `826.2 tok/s` | **`1,216.4 tok/s`** (`210.5 ms`) | **`1.47×`** | **`40.4×`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Decode (`B=1`) | `5.37 tok/s` | `4.44 tok/s` | **`6.62 tok/s`** (`151.0 ms/tok`) | **`1.49×`** | **`1.23×`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Batched Decode (`B=32`) | `5.37 tok/s` | `111.31 tok/s` | **`151.27 tok/s`** (`0.344 J/tok`) | **`1.36×`** | **`28.2×`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | `4K` / `8K` / `16K` Native Prefill | — | `968` / `844` / `666 tok/s` | **`1,206` / `1,069` / `844 tok/s`** | **`1.25–1.27×`** | — |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | `32K` / `40K` Host-RAM Prefill | — | `341` / `307 tok/s` | **`442` / `401 tok/s`** (`4.61 GB` DRAM) | **`1.30–1.31×`** | — |
| **`qwen3:0.6b`** (`bfp8`) | Prefill (`S=256`) / Decode (`B=32`) | — | `2,036` / `209.5 tok/s` | **`3,728` / `337.5 tok/s`** (`0.151 J/tok`) | **`1.83×` / `1.61×`** | — |
| **`deepseek-r1:7b`** (`bfp4_mlp`) | Prefill (`S=256`) / Decode (`B=1`) | `34.7` / `2.56` | `670.6` / `3.30 tok/s` | **`894.1` / `4.61 tok/s`** | **`1.33×` / `1.40×`** | **`25.8×` / `1.80×`** |
| **`deepseek-r1:7b`** (`bfp4_mlp`) | Batched Decode (`B=32`) | `2.56 tok/s` | `95.35 tok/s` | **`132.43 tok/s`** (`0.393 J/tok`) | **`1.39×`** | **`51.7×`** |
| **`deepseek-r1:7b`** (`fp32_lse`) | `32K` / `64K` Host-RAM Decode | — | `0.35` / `0.24 tok/s` | **`1.69` / `1.05 tok/s`** (`4.45 GB` DRAM) | **`4.85×` / `4.38×`** | — |

- **100% Live Needle-in-a-Haystack Retrieval (`18 / 18`):** `12/12` Qwen3-4B across `2K, 4K, 8K, 16K, 32K, 40K` (`40,804` tokens in cold Host RAM), `4/4` concurrent batched `B=4, ctx=4K`, and `2/2` DeepSeek-R1-7B `4K` on-device & Host-RAM offload.
- **PCIe Gen4 x16 Offload Discovery:** Upgrading from `e75` PCIe Gen3 x4 to `e150` PCIe Gen4 x16 accelerates `pcie_stream` by `1.42×–1.56×` (`7,279` vs `11,361 ms/tok` at `32K`), yet **`host_avx512` (`1,702 ms/tok`, `0.588 tok/s`, `PCC = 0.9965`) still beats `pcie_stream` by `4.28×`** because host tile-packing + dispatch dominate over wire DMA — while PCIe Gen4 x16 slashes warm weight load times by `2.4×` (`4.1–6.6 s`) and boosts DeepSeek-R1-7B `fp32_lse` `32K–64K` decode by **`4.4×–4.9×`**!
- **Thermal & Power Headroom:** Measured `52–66 W` mean (`73 W` peak) out of `170 W` TDP — ASIC stays **under `40 °C`** (`35–39.6 °C`) even during `40K` prefill and `B=32` decode!

---

## Architecture & Empirical Charts

![Grayskull e150 Architecture](diagrams/e150_architecture.png)

![e150 vs e75 vs CPU Throughput](diagrams/e150_vs_e75_vs_cpu_throughput.png)

![Long-Context & PCIe Gen4 x16 Offload](diagrams/e150_long_context_and_gen4x16_offload.png)

![Power, Energy & Live NIAH](diagrams/e150_power_energy_and_niah.png)

---

## Quick Install

### One-Line Preflight & Install
```bash
curl -fsSL https://raw.githubusercontent.com/danindiana/grayskull-e150-qwen3/main/install.sh | bash
```

### Manual Setup (Existing `tt-metal v0.55.0` Grayskull Environment)
```bash
git clone https://github.com/danindiana/grayskull-e150-qwen3.git
cd grayskull-e150-qwen3
bash install.sh --skip-clone

# Activate your pinned Grayskull tt-metal v0.55.0 environment
source /path/to/tenstorrent-grayskull-build-env/env.sh
```

> **Pinned Grayskull Stack (NEVER Upgrade):** `tt-kmd 1.33`, firmware `fw_pack-80.17.0.0.fwbundle`, `tt-metal v0.55.0` (`ARCH_NAME=grayskull`), `tt-smi 3.0.34`. Never open two concurrent `ttnn` processes on the same host.

---

## Standalone Usage (No Ollama Daemon Needed)

### 1. Start the Standalone OpenAI-Compatible Server (`127.0.0.1:11437`)
```bash
source ../env.sh

# Option A: Direct HuggingFace safetensors directory (config.json + *.safetensors + tokenizer.json)
python3 e150_server.py \
  --model-path /path/to/Qwen3-4B \
  --profile bfp8 --max-seq-len 8192 --kv-offload auto

# Option B: Local GGUF v3 file or cached blob (8K native DRAM, auto-offload ready)
python3 e150_server.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 8192 --kv-offload auto

# Option C: Full 32K–40K working context with tiered Host-RAM paged KV offload
python3 e150_server.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 32768 --kv-offload auto

# Option D: High-throughput B=32 batched serving (151.27 aggregate tok/s!)
python3 e150_server.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --batch-size 32 --max-seq-len 512
```

### 2. Query via Standard OpenAI API (`curl` or any OpenAI SDK)
```bash
# List models & check live e150 DRAM telemetry
curl -s http://127.0.0.1:11437/v1/models | jq .
curl -s http://127.0.0.1:11437/health | jq .

# Standard OpenAI chat completion
curl -s http://127.0.0.1:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:4b-q4_K_M",
    "max_tokens": 64,
    "temperature": 0.0,
    "enable_thinking": false,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with ONLY the integer."}]
  }' | jq .

# High-throughput batched OpenAI completions (/v1/chat/completions_batch)
curl -s http://127.0.0.1:11437/v1/chat/completions_batch \
  -H "Content-Type: application/json" \
  -d '{
    "max_tokens": 32,
    "temperature": 0.0,
    "enable_thinking": false,
    "requests": [
      {"messages": [{"role": "user", "content": "Capital of France?"}]},
      {"messages": [{"role": "user", "content": "What is 17 * 23?"}]}
    ]
  }' | jq .
```

### 3. Direct CLI Inference & Benchmarks
```bash
# Direct CLI on Qwen3-4B (warm load ~4.1 s from .tt_weight_cache_e150)
python3 qwen3_e150_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 8192 --kv-offload auto \
  --no-think --prompt "Explain FlashAttention online-softmax in two sentences."

# Companion DeepSeek-R1-Distill-Qwen-7B server on 127.0.0.1:11438
python3 deepseek-r1-7b/e150_deepseek_server.py --profile bfp4_mlp --max-seq-len 16384 --kv-offload auto

# Run full pytest suite (26/26 unit + HF safetensors + OpenAI HTTP + live e150 tests)
pytest -v tests/ deepseek-r1-7b/tests/

# Reproduce all live e150 benchmarks (use python3 -u for unbuffered progress)
python3 -u benchmark_e150_suite.py --phase all
```

---

## Documentation Index

| Document | Contents |
|---|---|
| [`BENCHMARKS.md`](BENCHMARKS.md) | Complete `e150` vs `e75` vs CPU throughput, PyTorch FP32 PCC parity, `B=1..32` scaling, `tt-smi` power & `J/tok` tables |
| [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) | `4K–16K` native DRAM, `32K–64K` Host-RAM paged KV offload, PCIe Gen4 x16 vs Gen3 x4 shootout, and `18/18` live NIAH |
| [`KV-CACHE-MEMORY-MATH.md`](KV-CACHE-MEMORY-MATH.md) | Exact `8.0 GiB` DRAM equations, `108`-core `fill_cache` ceilings (`864` tok DS-7B), and `max_safe_ctx_e150()` auto-sizing |
| [`deepseek-r1-7b/README.md`](deepseek-r1-7b/README.md) | Companion `7.62B` DeepSeek-R1-Distill-Qwen-7B engine (`132.43 tok/s` `B=32`, `1.69 tok/s` @ `32K`, `1.05 tok/s` @ `64K`) |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | Every verified Grayskull `v0.55.0` pitfall (`_safe_slice`, `#12931`, `fill_cache`, Qwen2 softmax overflow, hugepages, pinning) |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history (`v0.1.0`) |

---

## License

Released under the [MIT License](LICENSE).
