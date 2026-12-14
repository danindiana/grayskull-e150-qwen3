# Troubleshooting Guide — Tenstorrent Grayskull `e150` LLM Engine (`tt-metal v0.55.0`)

This guide documents every verified hardware, UMD, kernel-compiler, memory-layout, and quantization pitfall encountered across Qwen3 (`0.6B`, `4B`) and DeepSeek-R1-Distill-Qwen-7B (`7.62B`, Qwen2) on **Tenstorrent Grayskull `e150`** (`device_id=0`, `12×9 = 108` Tensix cores, `1202 MHz`, `8.0 GiB` LPDDR4-3700 DRAM, `PCIe Gen4 x16`, `170 W` TDP).

---

## 1. Hugepage Allocation & Multi-Channel Host DMA

### Symptom
```text
WARNING | SiliconDriver - NumHostMemChannels: 1 used for device_id: 0xfaca less than target: 2.
Workload will fail if it exceeds NumHostMemChannels. Increase Number of Hugepages.
```

### Root Cause
Tenstorrent UMD maps 1 GB hugepages under `/dev/hugepages-1G/` (`tenstorrent` for `device_id=0`, `device_1_tenstorrent` for `device_id=1`). Each Grayskull card targets 2 host-memory channels (`2× 1 GB` hugepages per card). With only `2× 1 GB` hugepages host-wide on a dual-card host (`e150 + e75`), each card falls back to 1 channel.

### Fix
```bash
# Inspect current 1 GB hugepages
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages

# Allocate 4x 1 GB hugepages for dual-card (e150 + e75) multi-channel DMA:
echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
```

---

## 2. Single-Process UMD Ownership & Multi-Card Isolation

### Symptom
Opening two concurrent `ttnn` processes on the same host hangs or fails during UMD `SiliconDriver` initialization.

### Root Cause (`tt-metal v0.55.0`)
In `tt-metal v0.55.0`, the legacy Grayskull UMD driver enumerates **all** PCIe devices (`[0, 1]`) and acquires PCI BAR0 / hugepage locks on init.

### Fixes & Guardrails
1. **Always pin `device_id=0`** for `e150` and keep `verify_e150_grid=True` enabled in `Qwen3E150Engine` and `DeepSeekR1E150Engine` — this asserts the `12×9 = 108` core `e150` grid and aborts immediately if an `11×8 = 88` core `e75` is opened accidentally.
2. **Never run two uncoordinated `tt-metal v0.55.0` processes simultaneously** on the same host. Verify no stale process holds `/dev/tenstorrent/*`:
   ```bash
   fuser -v /dev/tenstorrent/0 /dev/tenstorrent/1
   ```
3. To reset `e150` cleanly after an interrupted run (leaving `e75` untouched):
   ```bash
   source ../env.sh
   tt-smi -r 0
   ```

---

## 3. Grayskull `v0.55.0` Kernel Pitfalls (Handled Automatically in This Repo)

### 3.1 `scaled_dot_product_attention_decode` JIT Compile Failure
`sdpa_flash_decode` fails to compile on Grayskull `v0.55.0` due to a `TILE_HEIGHT` macro collision between `tt_llk_grayskull/common/inc/ckernel_defs.h` (`#define TILE_HEIGHT (32)`) and `constants.hpp`.
- **Handled:** Prefill uses `scaled_dot_product_attention` / `chunked_scaled_dot_product_attention`; decode uses `group_attn_matmul` (`B=2..32`), `matmul` (`B=1` compact), and blockwise online-softmax LSE (`4K–64K`).

### 3.2 Persistent KV Cache Must Be `bfloat16` (`tt-metal #12931`)
`ttnn.update_cache` and `ttnn.fill_cache` assert `cache_tensor.get_dtype() == DataType::BFLOAT16` on Grayskull.
- **Handled:** All on-device persistent K/V caches are strictly `ttnn.bfloat16`.

### 3.3 `ttnn.slice` Full-Shape Zero-Copy Aliasing Corruption (CRITICAL `v0.55.0` Bug)
Calling `ttnn.slice(tensor, starts=(0,0,0,0), ends=tensor.shape)` in `v0.55.0` returns a **zero-copy alias** of the input tensor; calling `.deallocate(True)` on the slice return value destroys the persistent KV cache buffer in-place!
- **Handled:** Both `qwen3_e150_ttnn.py` and `deepseek_r1_7b_e150_ttnn.py` route every persistent-buffer slice through `_safe_slice()`, returning `(tensor, owns_buffer)` so aliases are never deallocated.

### 3.4 `ttnn.fill_cache` Core-Count Limit on `e150` (`108` Worker Cores)
Interleaved `ttnn.fill_cache` maps one Tensix core per `(kv_head, 32-token tile)`, asserting `n_kv * (S_pad / 32) <= 108` on `e150`:
- **Qwen3 (`n_kv = 8`):** `108 // 8 = 13` tiles → max `416` tokens single-shot (vs `352` on `e75`). Handled automatically via `C = 256` chunked `paged_fill_cache` + `chunked_scaled_dot_product_attention` up to `40,960` tokens.
- **DeepSeek-R1-7B (`n_kv = 4`):** `108 // 4 = 27` tiles → max **`864` tokens** (vs `704` on `e75`). For partial page tails `> 864` tokens (`896..992`), `deepseek_r1_7b_e150_ttnn.py` pads via `ttnn.concat` cleanly without hitting `fill_cache`.

### 3.5 Qwen2 / DeepSeek-R1-7B Giant QKV Biases & Softmax Overflow
DeepSeek-R1-Distill-Qwen-7B has large QKV projection biases (`|b_k| ~ 178`, `|b_q| ~ 50`) that push pre-softmax `Q·Kᵀ / √128` logits past `+3,240`, overflowing Grayskull's non-stable `scale_mask_softmax_in_place` into NaNs (`PCC = 0.05`).
- **Handled:** `deepseek_r1_7b_e150_ttnn.py` uses explicit `ttnn.mul + ttnn.add + ttnn.softmax(..., numeric_stable=True)` on-device AND exact FP32 online-softmax LSE (`--attn-mode fp32_lse`) for long-context / Host-RAM offload.

### 3.6 `ttnn.max` / `ttnn.sum` Along `dim=0` (`>1,000×` Slowdown) & `ttnn.div` Width-Broadcast
- Reducing along `dim=0` triggers a `>13 s` fallback path; `_compute_kv_batch_stats_on_device()` concatenates up to `8` blocks (`2,048` tokens) along `dim=2` so softmax reductions stay along the fast width axis (`dim=3`).
- `ttnn.div` fails to width-broadcast `[1, 32, 32, 128] / [1, 32, 32, 1]`; handled via `ttnn.mul(num_acc, ttnn.reciprocal(l_acc))`.
- `SDPAProgramConfig` sets `exp_approx_mode=False` and `math_approx_mode=False` to avoid online-softmax drift at `16K–40K`.

### 3.7 Host CPU Thread Oversubscription for `host_avx512`
On an 8-core / 16-thread AMD Zen4 CPU (Ryzen 7 7700), forcing `OMP_NUM_THREADS=16` degrades small BF16 `torch.bmm` cold-KV attention by `>20×`. Keep `torch.set_num_threads(8)` (physical cores).

---

## 4. Direct HuggingFace `safetensors` vs GGUF Loading (Zero Ollama Required)

Both `qwen3_e150_ttnn.py` / `e150_server.py` and `deepseek-r1-7b/deepseek_r1_7b_e150_ttnn.py` / `e150_deepseek_server.py` use `open_model_reader()` from `gguf_loader.py`:
- **HuggingFace `safetensors` directory:** Pass `--model-path /path/to/Qwen3-4B` (requires `config.json`, `model.safetensors` or sharded `model.safetensors.index.json` + `*.safetensors`, and `tokenizer.json`). Zero external `safetensors` or `transformers` pip packages required!
- **Local `.gguf` file or cached Ollama blob:** Pass `--model /path/to/model.gguf` or `--model qwen3:4b-q4_K_M`. Opened strictly read-only (`mmap.ACCESS_READ`); **the Ollama runtime daemon does NOT need to be installed or running**.

---

## 5. Cold Load Time vs Pre-Tilized Disk Cache

First-time weight tilization (`ttnn.from_torch(..., dtype=bfloat8_b/bfloat4_b, layout=TILE_LAYOUT)`) runs single-threaded on host CPU (~2 min for Qwen3-4B, ~3 min for DeepSeek-7B). Always pass `--cache-dir .tt_weight_cache_e150` (enabled by default in all servers and benchmarks) so subsequent loads stream pre-tilized `.bin` files straight into `e150` DRAM in **~5–15 seconds**.

---

## 6. Pinned Firmware & Driver Versions (NEVER Upgrade on Grayskull)

| Component | Required Pinned Version | Warning |
|---|---|---|
| **TT-KMD** | `1.33` | Do **not** upgrade to `tt-kmd >= 2.2.0` (Grayskull support dropped). |
| **Firmware** | `fw_pack-80.17.0.0.fwbundle` (ARC `1.7.0.0`) | Do **not** flash Wormhole/Blackhole bundles onto Grayskull. |
| **tt-metal** | `v0.55.0` (`ARCH_NAME=grayskull`) | Last Grayskull-verified `ttnn` release. |
| **tt-smi / tt-flash** | `tt-smi 3.0.34` / `tt-flash 3.4.3` | Required for Grayskull ARC SMBus telemetry. |

---

## 7. Port Allocation (Standalone Serving)

| Service | Default Bind | Refuses `11434`? |
|---|---|---|
| Host Ollama (optional, not required) | `127.0.0.1:11434` | — |
| `e150_server.py` (Qwen3 on `e150`) | **`127.0.0.1:11437`** | **Yes** |
| `e150_deepseek_server.py` (DeepSeek-R1-7B on `e150`) | **`127.0.0.1:11438`** | **Yes** |
