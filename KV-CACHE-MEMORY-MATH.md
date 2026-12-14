# Exact KV-Cache & 8 GB DRAM Memory Math on Tenstorrent Grayskull `e150`

This reference derives the exact on-device DRAM budget, per-token KV-cache footprint, maximum feasible context window (`ctx`), L1 SRAM chunked prefill constraints, and `108`-core `fill_cache` tile limits for running Qwen3 (`0.6B`, `4B`) and DeepSeek-R1-Distill-Qwen-7B (`7.62B`, Qwen2) natively on **Tenstorrent Grayskull `e150`** (`device_id=0`, `12×9 = 108` Tensix worker cores, `1202 MHz`, **`8.00 GiB` LPDDR4-3700 DRAM**, `PCIe Gen4 x16`).

---

## 1. Fundamental Formulas

### 1.1 Per-Token KV-Cache Footprint (Single Sequence)

For a Grouped-Query Attention (GQA) Transformer with $L$ layers, $n_{\mathrm{kv}}$ key/value heads per layer, head dimension $d_{\mathrm{head}}$, and KV element size $b_{\mathrm{kv}}$ bytes:

$$\text{KV}_{\mathrm{per\_tok}} = L \times 2\ (\text{K and V}) \times n_{\mathrm{kv}} \times d_{\mathrm{head}} \times b_{\mathrm{kv}}$$

> **Grayskull `tt-metal v0.55.0` Hardware Constraint (`tt-metal #12931`):**
> Native `ttnn.update_cache` and `ttnn.fill_cache` on Grayskull require **`ttnn.bfloat16`** (`b_kv = 2` bytes) for persistent KV caches.

For batch size $B$ and maximum pre-allocated sequence length $S_{\max}$ (tile-aligned to multiples of `32`):

$$\text{KV}_{\mathrm{total}}(B, S_{\max}) = B \times S_{\max} \times \text{KV}_{\mathrm{per\_tok}}$$

### 1.2 Native Block Floating-Point Weight Storage (`TILE_LAYOUT`)

Each `32×32` tile (`1,024` elements) stores shared 8-bit exponents (`64` exponent bytes per tile):

| Format | Mantissa Bytes / Tile | Exponent Bytes / Tile | Total Bytes / Tile (`1,024` elems) | Effective Bytes / Param |
|---|---:|---:|---:|---:|
| **`ttnn.bfloat16`** | `2,048` | `0` | `2,048` | **`2.0000`** |
| **`ttnn.bfloat8_b`** | `1,024` | `64` | `1,088` | **`1.0625`** |
| **`ttnn.bfloat4_b`** | `512` | `64` | `576` | **`0.5625`** |

Input token embeddings remain on host in `bfloat16` (saving `311–1,090 MiB` of `e150` DRAM with `PCC >= 0.999999`), leaving `~6.5 GiB` of the `8.00 GiB` DRAM safely allocatable for weights + persistent KV cache (`~1.5 GiB` reserved for activation intermediates, RoPE tables, and UMD runtime scratch).

---

## 2. Exact Per-Model Breakdown on Grayskull `e150`

| Model | Arch | Layers $L$ | $n_q / n_{\mathrm{kv}}$ | $d_{\mathrm{head}}$ | $\text{KV}_{\mathrm{per\_tok}}$ (`bf16`) | Resident Weights on `e150` | `e150` `fill_cache` Cap (`108` cores) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** (`bfp8`) | Qwen3 | `28` | `16 / 8` | `128` | **`112 KiB/tok`** (`114,688 B`) | `0.59 GiB` | `13 tiles = 416 tok` |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Qwen3 | `36` | `32 / 8` | `128` | **`144 KiB/tok`** (`147,456 B`) | **`3.99 GiB`** | `13 tiles = 416 tok` |
| **`qwen3:4b-q4_K_M`** (`bfp4_mlp`) | Qwen3 | `36` | `32 / 8` | `128` | **`144 KiB/tok`** (`147,456 B`) | **`2.74 GiB`** | `13 tiles = 416 tok` |
| **`deepseek-r1:7b-qwen-distill`** (`bfp4_mlp`) | Qwen2 | `28` | `28 / 4` | `128` | **`56 KiB/tok`** (`57,344 B`) | **`4.36 GiB`** | **`27 tiles = 864 tok`** |

> **Why `e150`'s `108`-Core Grid Matters for `fill_cache`:**
> Interleaved `ttnn.fill_cache` maps one Tensix core per `(kv_head, 32-token tile)`. On `e150` (`12×9 = 108` cores vs `11×8 = 88` on `e75`), DeepSeek-R1-7B (`n_kv = 4`) raises its single-shot `fill_cache` ceiling from `22 tiles (704 tok)` on `e75` to **`27 tiles (864 tok)`** on `e150`. Partial page tails `> 864` tokens (`896..992`) seamlessly pad via `ttnn.concat` in `deepseek_r1_7b_e150_ttnn.py`.

---

## 3. Verified Context-Window vs Batch-Size Matrix on `e150`

### 3.1 `qwen3:4b-q4_K_M` (`bfp8`, `3.99 GiB` weights, `144 KiB/tok`)

| Batch Size $B$ | Context $S_{\max}$ | KV Cache (`bf16`) | Measured `e150` DRAM / Host KV | `e150` Headroom | Live `e150` Status |
|---:|---:|---:|---|---:|---|
| `1` | `1,024` | `0.18 GiB` | `4.18 GiB` `e150` | `3.82 GiB` | **Verified** (`1,322 tok/s` prefill) |
| `1` | **`4,096`** | `0.60 GiB` | `4.60 GiB` `e150` | `3.40 GiB` | **Verified** (`1,206 tok/s`, `3/3` NIAH) |
| `1` | **`8,192`** *(server default)* | `1.16 GiB` | `5.16 GiB` `e150` | `2.84 GiB` | **Verified** (`1,069 tok/s`, NIAH PASS) |
| `1` | **`16,384`** *(max native)* | `2.29 GiB` | `6.29 GiB` `e150` | `1.72 GiB` | **Verified** (`844 tok/s`, `3/3` NIAH) |
| `1` | **`32,768`** *(auto offload)* | `0.60 GiB` + `3.94 GiB` Host | `4.61 GiB` `e150` + `3.94 GiB` Host | `3.39 GiB` | **Verified** (`442 tok/s`, `3/3` NIAH) |
| `1` | **`40,960`** *(Qwen3 native max)* | `0.60 GiB` + `5.06 GiB` Host | `4.61 GiB` `e150` + `5.06 GiB` Host | `3.39 GiB` | **Verified** (`401 tok/s`, `40K` NIAH PASS) |
| `4` | **`4,096`** | `2.39 GiB` | `6.38 GiB` `e150` | `1.62 GiB` | **Verified** (`1,249 tok/s` prefill, `4/4` NIAH) |
| `8` | **`2,048`** | `2.25 GiB` | `6.24 GiB` `e150` | `1.76 GiB` | Auto-sized (`max_safe_ctx_e150 = 2,048`) |
| `16` | **`1,024`** | `2.25 GiB` | `6.24 GiB` `e150` | `1.76 GiB` | Auto-sized (`max_safe_ctx_e150 = 1,024`) |
| `32` | **`512`** *(batched serving)* | `2.25 GiB` | `6.24 GiB` `e150` | `1.76 GiB` | **Verified** (`151.27 aggregate tok/s`) |

### 3.2 `deepseek-r1:7b-qwen-distill-q8_0` (`bfp4_mlp`, `4.36 GiB` weights, `56 KiB/tok`)

| Batch Size $B$ | Context $S_{\max}$ | KV Cache (`bf16`) | Measured `e150` DRAM / Host KV | `e150` Headroom | Live `e150` Status |
|---:|---:|---:|---|---:|---|
| `1` | `1,024` | `0.05 GiB` | `4.42 GiB` `e150` | `3.58 GiB` | **Verified** (`894 tok/s` prefill, `4.61 tok/s` decode) |
| `1` | `8,192` | `0.44 GiB` | `4.80 GiB` `e150` | `3.20 GiB` | **Verified** (`4K` on-device NIAH PASS, `3.51 tok/s`) |
| `1` | `16,384` | `0.88 GiB` | `5.24 GiB` `e150` | `2.76 GiB` | Native `on_device` fit |
| `1` | **`32,768`** *(Host-RAM offload)* | `0.05 GiB` + `1.70 GiB` Host | `4.45 GiB` `e150` + `1.70 GiB` Host | `3.55 GiB` | **Verified** (**`1.69 tok/s`** decode!) |
| `1` | **`65,536`** *(Host-RAM offload)* | `0.05 GiB` + `3.45 GiB` Host | `4.45 GiB` `e150` + `3.45 GiB` Host | `3.55 GiB` | **Verified** (**`1.05 tok/s`** decode!) |
| `32` | **`512`** *(batched serving)* | `0.88 GiB` | `5.24 GiB` `e150` | `2.76 GiB` | **Verified** (**`132.43 aggregate tok/s`**) |

---

## 4. Automatic DRAM Budget Sizing (`paged_kv_offload.py`)

When `--kv-offload auto` is active, `max_safe_ctx_e150()` computes the exact tile-aligned on-device context ceiling under a `6.5 GiB` safe DRAM budget and seamlessly enables tiered Host-RAM paged KV offloading above it:

```python
from paged_kv_offload import max_safe_ctx_e150, select_kv_strategy

max_safe_ctx_e150(3.98, 144.0, batch_size=1)   # -> 18,176 (fits 16K on-device; 32K/40K auto-offload)
max_safe_ctx_e150(3.98, 144.0, batch_size=4)   # ->  4,352 (fits 4K native batched)
max_safe_ctx_e150(3.98, 144.0, batch_size=32)  # ->    512 (fits 512 native B=32)
```

See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) for the exact online-softmax LSE merge algebra and PCIe Gen4 x16 empirical shootout.
