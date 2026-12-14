# Changelog

All notable changes to `grayskull-e150-qwen3` are documented in this file.

## [0.1.0] — 2026-12-14

Initial standalone public release for **Tenstorrent Grayskull `e150`** (`device_id=0`, `12×9 = 108` Tensix worker cores, `1202 MHz`, `8.0 GiB` LPDDR4-3700 DRAM, `PCIe Gen4 x16`, `170 W` TDP / `300 A` TDC), rehypothecating and advancing all Qwen3, DeepSeek-R1-7B, and Long-Context Host-RAM KV offloading engineering onto `e150`.

### Added
- **Zero-Dependency Dual Weight Loader (`gguf_loader.py`):**
  - Pure-Python `mmap` **HuggingFace `safetensors` directory loader** (`HFSafetensorsReader` + `open_model_reader`) supporting `config.json` + single or sharded `*.safetensors` (`F32`, `F16`, `BF16`) + `tokenizer.json` with zero `safetensors`/`transformers`/Ollama dependencies.
  - Self-contained GGUF v3 reader with vectorized `F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K` dequantizers.
- **Native Grayskull `e150` Qwen3 Engine (`qwen3_e150_ttnn.py`):**
  - Hardware-guarded for `device_id=0` and `12×9 = 108` Tensix worker cores (`1202 MHz`), pre-tilized disk cache `.tt_weight_cache_e150` (`4.1–6.6 s` warm loads over PCIe Gen4 x16).
  - Full `qwen3:4b-q4_K_M` (`1,216.4 tok/s` prefill `S=256`, `6.62 tok/s` `B=1`, `151.27 tok/s` `B=32`, `6/6` CLAR diagnostics) and `qwen3:0.6b` (`3,727.8 tok/s` prefill, `22.19 tok/s` `B=1`, `337.45 tok/s` `B=32`).
  - Chunked FlashAttention-2 prefill (`4K–16K` native DRAM, `844–1,206 tok/s`) + tiered Host-RAM paged KV offloading (`32K–40K`, `401–442 tok/s`, `12/12 = 100%` live NIAH `2K–40K` + `4/4` batched `B=4 ctx=4K`).
  - Empirical PCIe Gen4 x16 vs Gen3 x4 shootout (`host_avx512` `4.28×` faster than Gen4 x16 `pcie_stream` at `32K`, `PCC = 0.9965`).
- **Companion DeepSeek-R1-Distill-Qwen-7B Engine (`deepseek-r1-7b/`):**
  - Native `7.62B` Qwen2 inference on `e150` (`bfp4_mlp`, `4.36 GiB` weights, `56 KiB/tok` KV cache, `108`-core `fill_cache` ceiling `27 tiles = 864 tokens`, `_safe_slice` zero-copy alias guard, numeric-stable softmax + exact FP32 online-LSE).
  - `894.1 tok/s` prefill `S=256`, `4.61 tok/s` `B=1`, `132.43 tok/s` `B=32` (`51.7×` vs CPU), `2/2` live `4K` NIAH (`3.50 tok/s`), and **`1.685 tok/s` at `32K` / `1.045 tok/s` at `64K`** Host-RAM offload (`4.4×–4.9×` faster than `e75`).
- **Standalone OpenAI-Compatible HTTP Servers (Zero Ollama Required):**
  - `e150_server.py` (default `127.0.0.1:11437`) and `deepseek-r1-7b/e150_deepseek_server.py` (default `127.0.0.1:11438`) exposing `/v1/chat/completions`, `/v1/chat/completions_batch`, `/v1/models`, `/health`, and optional `/api/chat` shim (strictly refusing port `11434`).
- **Full Verification & Publication Assets:**
  - `26/26` `pytest` unit + HF safetensors + OpenAI HTTP + live `e150` tests.
  - `benchmark_e150_suite.py`, `generate_diagrams.py`, 4 empirical 300 DPI diagrams, `BENCHMARKS.md`, `KV-CACHE-MEMORY-MATH.md`, `LONG-CONTEXT-OFFLOAD.md`, `TROUBLESHOOTING.md`, and idempotent `install.sh`.
