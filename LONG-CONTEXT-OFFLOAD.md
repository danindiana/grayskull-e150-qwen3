# Long-Context (`4K–16K` Native DRAM) & Tiered Host-RAM Paged KV Offloading (`32K–64K`) on Grayskull `e150`

This document details the architecture, exact log-sum-exp (LSE) mathematics, and **live empirical PCIe Gen4 x16 vs PCIe Gen3 x4** benchmarks of long-context inference on **Tenstorrent Grayskull `e150`** (`device_id=0`, `12×9 = 108` cores @ `1202 MHz`, `8.0 GiB` LPDDR4-3700, `PCIe Gen4 x16`, paired with `61.95 GiB` Host DDR5 RAM on AMD Ryzen 7 7700 AVX-512).

![Grayskull e150 Long-Context Scaling & PCIe Gen4 x16 Offload](diagrams/e150_long_context_and_gen4x16_offload.png)

---

## 1. Two-Tier Memory Architecture ("System VRAM")

1. **Native On-Device Tier (`4K–16K` Qwen3-4B / `4K–32K` DeepSeek-R1-7B):**
   - Chunked FlashAttention-2 prefill (`C = 256`, `exp_approx_mode=False`) via `ttnn.experimental.paged_fill_cache` + `ttnn.transformer.chunked_scaled_dot_product_attention`, keeping per-core L1 SRAM strictly under `1 MiB`.
   - RoPE tables extended cleanly up to `40,960` tokens (Qwen3 `theta=1e6`) and `65,536` tokens (Qwen2 `theta=1e4`).
2. **Tiered Host-RAM Paged KV Offload (`32K–40K` Qwen3-4B / `32K–64K` DeepSeek-R1-7B):**
   - **100% of model weights remain permanently resident in `e150` DRAM** (`3.99 GiB` Qwen3-4B `bfp8`, `4.36 GiB` DeepSeek-R1-7B `bfp4_mlp`).
   - A compact **hot KV window** (`4,096` tokens) stays in `e150` DRAM (`0.60 GiB` for Qwen3-4B, `0.22 GiB` for DeepSeek-7B).
   - Older KV tokens are evicted **once per layer** as contiguous `bfloat16` pages (`512` or `1,024` tokens/page) into `HostColdPageStore` in `61.95 GiB` Host DDR5 RAM.
   - During decode, exact online-softmax statistics from the hot on-device window `(O_hot, m_hot, l_hot)` and cold Host-RAM pages `(O_cold, m_cold, l_cold)` are fused in FP32:

$$m = \max(m_{\mathrm{cold}}, m_{\mathrm{hot}}), \quad \alpha_1 = l_{\mathrm{cold}} e^{m_{\mathrm{cold}} - m}, \quad \alpha_2 = l_{\mathrm{hot}} e^{m_{\mathrm{hot}} - m}$$
$$O_{\mathrm{merged}} = \frac{\alpha_1 O_{\mathrm{cold}} + \alpha_2 O_{\mathrm{hot}}}{\alpha_1 + \alpha_2}$$

**Verified Mathematical Exactness (`results/e150_long_context_benchmark.json`):**
- CPU chunked causal vs monolithic FP32 SDPA (`S=1,050`, `C=256`): **`PCC = 1.000000`**, `max_abs_err = 1.79e-6`.
- CPU hybrid Host-RAM (`3,072` cold `bf16` + `1,024` hot) vs monolithic FP32: **`PCC = 0.999986`**, `max_abs_err = 5.56e-4`.
- Live `e150` `qwen3:4b-q4_K_M` `host_ram` vs `on_device` logits: **`PCC = 1.000000`**, `max_abs_err = 0.0`, `100%` greedy token match!

---

## 2. Empirical PCIe Gen4 x16 (`e150`) vs PCIe Gen3 x4 (`e75`) Offload Shootout

A key open question when moving from `e75` (`PCIe Gen3 x4`, `~3.2 GB/s`) to `e150` (`PCIe Gen4 x16`, `~31.5 GB/s` theoretical — **`~8×` higher link bandwidth**) was whether streaming cold KV pages over PCIe onto Grayskull (`pcie_stream`) would catch up to evaluating cold pages in Host DDR5 RAM (`host_avx512`).

We ran a controlled head-to-head shootout on identical cold pages (`qwen3:4b-q4_K_M`, `bfp8`, `4,096` hot window):

| Context | Cold KV Size | `e75` `pcie_stream` (Gen3 x4) | `e150` `pcie_stream` (Gen4 x16) | Gen4 x16 Speedup | `e150` `host_avx512` (DDR5 AVX-512) | **`host_avx512` vs `pcie_stream` (`e150`)** | Logits `PCC` & Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---|
| **`8,192`** (`4K` cold) | `0.56 GB` | `2,568.2 ms/tok` (`0.389 tok/s`) | `1,814.5 ms/tok` (`0.551 tok/s`) | **`1.42×`** | **`1,092.3 ms/tok` (`0.915 tok/s`)** | **`1.66×` faster** | `0.9962` / **`True`** |
| **`32,768`** (`28K` cold) | `3.94 GB` | `11,360.5 ms/tok` (`0.088 tok/s`) | `7,279.0 ms/tok` (`0.137 tok/s`) | **`1.56×`** | **`1,702.0 ms/tok` (`0.588 tok/s`)** | **`4.28×` faster** | `0.9965` / **`True`** |

### Key Systems Engineering Takeaway
1. **PCIe Gen4 x16 gives a real `1.42×–1.56×` speedup on `pcie_stream`**, far below the `8×` wire ratio because streaming `3.94 GB` per token requires hundreds of host-side `ttnn.from_torch` tile-pack conversions and `36`-layer kernel dispatches in `tt-metal v0.55.0`.
2. **`host_avx512` remains the decisive winner by `4.28×` at `32K` even on PCIe Gen4 x16** because it moves only tiny query/output vectors (`0.58 MiB/tok`, `6,800×` less PCIe traffic!) and executes cold GQA directly in Host DDR5 RAM at `~55–65 GB/s` using AVX-512 BF16.
3. **Where PCIe Gen4 x16 DOES shine hugely:**
   - **Warm weight upload:** `4.08–6.62 s` on `e150` vs `10.45–15.37 s` on `e75` (**`2.3×–2.6×` faster startup**).
   - **DeepSeek-R1-7B `fp32_lse` Host-RAM offload decode:** **`4.12×–4.85×` faster on `e150`** (`3.50 tok/s` at `4K`, **`1.685 tok/s` at `32K`**, **`1.045 tok/s` at `64K`** vs `0.239 tok/s` on `e75`!), where per-layer `Q`/`O` transfers over Gen4 x16 + `108`-core `1202 MHz` projections combine for dramatic end-to-end acceleration!

---

## 3. Full Context-Length Scaling Table (`qwen3:4b-q4_K_M`, `bfp8`, `e150` vs `e75`)

| Context | Mode | `e150` Prefill | `e75` Prefill | Speedup | `e150` Decode | `e75` Decode | `e150` DRAM | Host KV | `e150` Power / Peak Temp |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1,024`** | `on_device` | **`1,322.0 tok/s`** (`0.76s`) | `1,049.0 tok/s` | `1.26×` | **`2.185 tok/s`** (`458 ms`) | `1.941 tok/s` | `4.18 GB` | `0.00 GB` | `53.7 W` / `36.2 °C` |
| **`2,048`** | `on_device` | **`1,306.9 tok/s`** (`1.55s`) | `1,036.0 tok/s` | `1.26×` | **`1.943 tok/s`** (`515 ms`) | `1.574 tok/s` | `4.32 GB` | `0.00 GB` | `56.6 W` / `35.8 °C` |
| **`4,096`** | `on_device` | **`1,205.8 tok/s`** (`3.38s`) | `967.7 tok/s` | `1.25×` | **`1.127 tok/s`** (`887 ms`) | `0.915 tok/s` | `4.60 GB` | `0.00 GB` | `57.7 W` / `37.4 °C` |
| **`8,192`** | `on_device` | **`1,068.7 tok/s`** (`7.64s`) | `843.9 tok/s` | `1.27×` | **`0.612 tok/s`** (`1,633 ms`) | `0.498 tok/s` | `5.16 GB` | `0.00 GB` | `58.2 W` / `37.2 °C` |
| **`16,384`** | `on_device` | **`843.7 tok/s`** (`19.39s`) | `666.5 tok/s` | `1.27×` | **`0.320 tok/s`** (`3,122 ms`) | `0.261 tok/s` | `6.29 GB` | `0.00 GB` | `59.5 W` / `38.2 °C` |
| **`16,384`** | `host_ram` | **`562.2 tok/s`** (`29.10s`) | `440.5 tok/s` | `1.28×` | **`0.759 tok/s`** (`1,318 ms`) | `0.672 tok/s` | **`4.61 GB`** | `1.69 GB` | `58.7 W` / `37.6 °C` |
| **`32,768`** | `host_ram` | **`442.4 tok/s`** (`74.02s`) | `341.0 tok/s` | `1.30×` | **`0.587 tok/s`** (`1,703 ms`) | `0.527 tok/s` | **`4.61 GB`** | `3.94 GB` | `63.0 W` / `38.3 °C` |
| **`40,960`** | `host_ram` | **`400.7 tok/s`** (`101.84s`) | `306.9 tok/s` | `1.31×` | **`0.529 tok/s`** (`1,889 ms`) | `0.473 tok/s` | **`4.61 GB`** | `5.06 GB` | `66.0 W` / `39.6 °C` |

> **Tip:** At `16K` context, `--kv-offload host_ram` (`4K` hot + `12K` cold) decodes **`2.37×` faster** than `16K on_device` (`1,318 ms/tok` vs `3,122 ms/tok`) while saving `1.68 GB` of `e150` DRAM!

---

## 4. Live Needle-in-a-Haystack Retrieval Verification (`18 / 18 = 100.0%`)

- **`qwen3:4b-q4_K_M` (`12 / 12 = 100%`):**
  - `2K` (`middle`): **PASS** (`739104`)
  - `4K` (`start`, `middle`, `end`): **`3/3` PASS** (`904271`, `391847`, `625038`)
  - `8K` (`middle`): **PASS** (`840519`)
  - `16K` (`start`, `middle`, `end`, on-device): **`3/3` PASS** (`619384`, `407295`, `852173`)
  - `32K` (`start`, `middle`, `end`, Host-RAM): **`3/3` PASS** (`538912`, `294608`, `716459`)
  - **`40K` (`40,804` tokens, start in cold Host RAM):** **PASS** (`914268`, `400.7 tok/s` prefill)
- **`qwen3:4b-q4_K_M` Batched `B=4, ctx=4,096`:** **`4 / 4 (100%)` PASS** (`1,249.3 tok/s` prefill, `3.37 tok/s` agg decode).
- **`deepseek-r1:7b` `4K` On-Device & `4K` Host-RAM Offload:** **`2 / 2 (100%)` PASS** (`BLUE-FALCON-7492` & `CRIMSON-ORBIT-4096` at `3.50 tok/s`).
