# DeepSeek-R1-Distill-Qwen-7B (`7.62B`) on Tenstorrent Grayskull `e150`

Companion native `ttnn` inference engine running **`deepseek-r1:7b-qwen-distill-q8_0`** (Qwen2 architecture: `28` layers, `hidden=3,584`, `intermediate=18,944`, `28Q/4KV` GQA, `head_dim=128`, `vocab=152,064`, QKV projection biases, untied LM head) directly on **Tenstorrent Grayskull `e150`** (`device_id=0`, `12×9 = 108` Tensix worker cores, `1202 MHz`, `8.0 GiB` LPDDR4-3700 DRAM, `PCIe Gen4 x16`).

**Zero Ollama Runtime Required:** Supports both direct HuggingFace `safetensors` directories (`--model-path /path/to/DeepSeek-R1-Distill-Qwen-7B`) and local GGUF v3 files/blobs, serving a standalone OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/chat/completions_batch`, `/v1/models`, `/health`) on **`127.0.0.1:11438`** (refusing `11434`).

---

## Headline Measured Results on Grayskull `e150` (`bfp4_mlp`, `4.36 GiB` Weights)

| Metric | CPU Ollama (8T) | Grayskull `e75` (88c @ 1000 MHz) | **Grayskull `e150` (108c @ 1202 MHz)** | `e150` vs `e75` | `e150` vs CPU |
|---|---:|---:|---:|---:|---:|
| **Prefill (`S=256`)** | `34.7 tok/s` | `670.6 tok/s` | **`894.1 tok/s`** (`286.3 ms`) | **`1.33×`** | **`25.8×`** |
| **Decode (`B=1`, on-device)** | `2.56 tok/s` | `3.30 tok/s` | **`4.61 tok/s`** (`216.9 ms/tok`) | **`1.40×`** | **`1.80×`** |
| **Batched Decode (`B=32`)** | `2.56 tok/s` | `95.35 tok/s` | **`132.43 tok/s`** (`241.6 ms/step`) | **`1.39×`** | **`51.7×`** |
| **Loaded Board Power (`B=32`)** | — | `37.0 W` (`57.6 °C`) | **`52.0 W` (`35.9 °C` vs `170 W` TDP)** | `0.393 J/tok` | `2.55 tok/s/W` |
| **`4K` NIAH (`on_device`, `fp32_lse`)** | — | `59.1` / `1.05 tok/s` | **`144.0` / `3.51 tok/s` (PASS)** | **`3.34×` dec** | `4.58 GiB` DRAM |
| **`4K` NIAH (`host_ram`, `fp32_lse`)** | — | `60.0` / `0.85 tok/s` | **`150.8` / `3.50 tok/s` (PASS)** | **`4.12×` dec** | `4.47 GiB` DRAM |
| **`32K` Host-RAM Decode (`fp32_lse`)** | — | `0.347 tok/s` (`2,882 ms`) | **`1.685 tok/s`** (`593.6 ms/tok`) | **`4.85×`** | `4.45 GiB` + `1.70 GiB` Host |
| **`64K` Host-RAM Decode (`fp32_lse`)** | — | `0.239 tok/s` (`4,190 ms`) | **`1.045 tok/s`** (`957.3 ms/tok`) | **`4.38×`** | `4.45 GiB` + `3.45 GiB` Host |

### Key `e150` Architectural & Hardware Adaptations
- **Compact KV Footprint (`56 KiB/tok`):** `2.57×` smaller than Qwen3-4B (`144 KiB/tok`), enabling `16K–32K` native DRAM context and `32K–64K` Host-RAM offload with only `3.45 GiB` Host DDR5 RAM at `64K`.
- **`108`-Core `fill_cache` Ceiling (`864` Tokens):** `108 // 4 = 27` tiles (`864` tokens vs `704` on `e75`), with automatic `ttnn.concat` padding for partial page tails `896..992` tokens and `_safe_slice()` protection against `tt-metal v0.55.0` full-shape zero-copy aliasing.
- **Numeric-Stable Softmax & Exact FP32 Online-LSE:** Handles Qwen2's large QKV biases (`|b_k|=178`) without NaNs (`mean_layer_pcc = 0.9942`, `final_norm_pcc = 0.9177`, `top1_match = True` on `<think>`).

---

## Quick Usage

```bash
source ../../env.sh
cd deepseek-r1-7b

# 1. Direct CLI reasoning inference (auto-caches pre-tilized weights to .tt_weight_cache_e150)
python3 deepseek_r1_7b_e150_ttnn.py \
  --profile bfp4_mlp --attn-mode fp32_lse --max-seq-len 16384 --kv-offload auto \
  --prompt "Solve for x: 3x + 7 = 28. Think briefly and state the final integer."

# 2. Standalone OpenAI-compatible HTTP server on 127.0.0.1:11438 (exposes reasoning_content + content)
python3 e150_deepseek_server.py --profile bfp4_mlp --max-seq-len 16384 --kv-offload auto

# 3. High-throughput B=32 batched server (132.43 aggregate tok/s!)
python3 e150_deepseek_server.py --profile bfp4_mlp --batch-size 32 --max-seq-len 512 --attn-mode on_device

# 4. Run full DeepSeek-R1-7B e150 test suite & benchmarks
pytest -v tests/test_deepseek_r1_7b_e150.py
python3 -u benchmark_deepseek_e150.py
```

Raw results: [`results/e150_deepseek_r1_7b_benchmark.json`](results/e150_deepseek_r1_7b_benchmark.json).
