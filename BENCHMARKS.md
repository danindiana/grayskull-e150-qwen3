# Empirical Benchmarks — Tenstorrent Grayskull `e150` vs `e75` vs CPU

All numbers below were measured live on **Tenstorrent Grayskull `e150`** (`device_id=0`, `bus_id=0000:01:00.0`, `12×9 = 108` Tensix cores, `1202 MHz`, `8.0 GiB` LPDDR4-3700, `PCIe Gen4 x16`, `170 W` TDP / `300 A` TDC, `tt-metal v0.55.0`, `tt-kmd 1.33`, firmware `80.17.0.0`) on Ubuntu 22.04.5 LTS (`AMD Ryzen 7 7700`, `61.95 GiB` DDR5).

Raw machine-readable JSON artifacts:
- [`results/e150_qwen3_benchmark.json`](results/e150_qwen3_benchmark.json)
- [`results/e150_long_context_benchmark.json`](results/e150_long_context_benchmark.json)
- [`deepseek-r1-7b/results/e150_deepseek_r1_7b_benchmark.json`](deepseek-r1-7b/results/e150_deepseek_r1_7b_benchmark.json)

![Grayskull e150 vs e75 vs CPU Throughput](diagrams/e150_vs_e75_vs_cpu_throughput.png)

---

## 1. Hardware Comparison: Grayskull `e150` vs `e75`

| Spec | Grayskull `e75` (`device_id=1`) | Grayskull `e150` (`device_id=0`) | Ratio (`e150 / e75`) |
|---|---:|---:|---:|
| Worker Grid / Tensix Cores | `11×8 = 88` | **`12×9 = 108`** | **`+22.7%`** |
| Peak AICLK | `1000 MHz` | **`1202 MHz`** | **`+20.2%`** (`~1.48×` peak compute) |
| On-Device DRAM | `8 GB` LPDDR4X-3200 | **`8 GB` LPDDR4-3700** | **`+15.6%`** mem bandwidth |
| Host PCIe Link | `PCIe Gen3 x4` (`~3.2 GB/s`) | **`PCIe Gen4 x16` (`~31.5 GB/s`)** | **`~8×`** theoretical |
| Thermal / Power Envelope | `56 W` TDP | **`170 W` TDP / `300 A` TDC** | **`3.04×`** headroom |
| Observed Loaded ASIC Temp | `55–68 °C` | **`34.8–39.6 °C`** | **`~20–28 °C` cooler!** |

---

## 2. Headline Throughput: `e150` vs `e75` vs 8-Thread CPU Ollama

| Model & Profile | Metric | CPU Ollama (8T Ryzen 7 7700) | Grayskull `e75` (88c @ 1000 MHz) | **Grayskull `e150` (108c @ 1202 MHz)** | `e150` vs `e75` | `e150` vs CPU |
|---|---|---:|---:|---:|---:|---:|
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Prefill `S=256` | `30.1 tok/s` | `826.2 tok/s` | **`1,216.4 tok/s`** (`210.5 ms`) | **`1.47×`** | **`40.4×`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Decode `B=1` | `5.37 tok/s` | `4.44 tok/s` | **`6.62 tok/s`** (`151.0 ms/tok`) | **`1.49×`** | **`1.23×`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Batched Decode `B=32` | `5.37 tok/s` | `111.31 tok/s` | **`151.27 tok/s`** (`211.6 ms/step`) | **`1.36×`** | **`28.2×`** |
| **`qwen3:0.6b`** (`bfp8`) | Prefill `S=256` | — | `2,036.4 tok/s` | **`3,727.8 tok/s`** (`68.7 ms`) | **`1.83×`** | — |
| **`qwen3:0.6b`** (`bfp8`) | Decode `B=1` | — | `10.96 tok/s` | **`22.19 tok/s`** (`45.1 ms/tok`) | **`2.02×`** | — |
| **`qwen3:0.6b`** (`bfp8`) | Batched Decode `B=32` | — | `209.46 tok/s` | **`337.45 tok/s`** (`94.8 ms/step`) | **`1.61×`** | — |
| **`deepseek-r1:7b`** (`bfp4_mlp`) | Prefill `S=256` | `34.7 tok/s` | `670.6 tok/s` | **`894.1 tok/s`** (`286.3 ms`) | **`1.33×`** | **`25.8×`** |
| **`deepseek-r1:7b`** (`bfp4_mlp`) | Decode `B=1` | `2.56 tok/s` | `3.30 tok/s` | **`4.61 tok/s`** (`216.9 ms/tok`) | **`1.40×`** | **`1.80×`** |
| **`deepseek-r1:7b`** (`bfp4_mlp`) | Batched Decode `B=32` | `2.56 tok/s` | `95.35 tok/s` | **`132.43 tok/s`** (`241.6 ms/step`) | **`1.39×`** | **`51.7×`** |
| **`deepseek-r1:7b`** (`fp32_lse`) | `32K` Host-RAM Decode | — | `0.347 tok/s` | **`1.685 tok/s`** (`593.6 ms/tok`) | **`4.85×`** | — |
| **`deepseek-r1:7b`** (`fp32_lse`) | `64K` Host-RAM Decode | — | `0.239 tok/s` | **`1.045 tok/s`** (`957.3 ms/tok`) | **`4.38×`** | — |

---

## 3. Numerical Parity vs PyTorch FP32 Reference

| Model & Profile | Mean Layer PCC | Final Norm PCC | Logits PCC | Top-1 Match | Top-5 Overlap | Diagnostics / Notes |
|---|---:|---:|---:|---|---:|---|
| **`qwen3:4b-q4_K_M`** (`bfp8`) | **`0.995926`** (36L) | `0.963093` | `0.959476` | **Yes** (`4/4` exact tokens) | **`1.00`** | **`6/6 (100%)`** CLAR diagnostics PASS |
| **`qwen3:0.6b`** (`bfp8`) | **`0.998821`** (28L) | `0.977650` | `0.982570` | Top-2 tie flip\* | `0.80` | `ref_top1_in_tt_top5 = True` (`e150` emitted correct `PORT_ALREADY_BOUND`!) |
| **`deepseek-r1:7b`** (`bfp4_mlp`, `on_device`) | `0.993898` (28L) | `0.880265` | `0.696764` | **Yes** (`<think>`) | `0.40` | Use `on_device` for `B=32` throughput (`132.4 tok/s`) |
| **`deepseek-r1:7b`** (`bfp4_mlp`, `fp32_lse`) | **`0.994195`** (28L) | **`0.917743`** | **`0.750226`** | **Yes** (`<think>`) | **`0.60`** | Recommended for `B=1` reasoning & `4K–64K` Host-RAM offload |

*\*Honest note on `qwen3:0.6b` parity prompt: PyTorch FP32 reference on the tiny `0.6B` model picked the wrong label (`DNS_RESOLUTION_FAILURE.`) on the close `bind: address already in use` tie, whereas `e150` (`logits_pcc = 0.9826`) selected the correct label (`PORT_ALREADY_BOUND`). On standard prompts (e.g., `"The capital of France is"` in `pytest`), `qwen3:0.6b` achieves exact top-1 and 5/5 greedy token match.*

---

## 4. Batched Decode Scaling, Power (`tt-smi`), and Energy per Token

![Grayskull e150 Power, Energy & NIAH](diagrams/e150_power_energy_and_niah.png)

### 4.1 `qwen3:4b-q4_K_M` (`bfp8`, `ctx=512`, `6.24 GiB` DRAM)

| Batch `B` | Step Latency | Per-User `tok/s` | Aggregate `tok/s` | Mean Power (`tt-smi`) | Peak Temp | Energy (`J/tok`) | Efficiency (`tok/s/W`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` *(compact)* | `151.0 ms` | `6.62` | `6.62` | `52.9 W` | `35.4 °C` | `7.981` | `0.125` |
| `4` | `203.6 ms` | `4.91` | `19.65` | `52.0 W` | `35.4 °C` | `2.647` | `0.378` |
| `8` | `203.9 ms` | `4.90` | `39.24` | `52.0 W` | `35.8 °C` | `1.325` | `0.755` |
| `16` | `206.4 ms` | `4.85` | `77.54` | `52.0 W` | `35.6 °C` | `0.671` | `1.491` |
| **`32`** | **`211.6 ms`** | **`4.73`** | **`151.27`** | **`52.0 W`** | **`35.6 °C`** | **`0.344`** | **`2.909`** |

### 4.2 `deepseek-r1:7b-qwen-distill-q8_0` (`bfp4_mlp`, `ctx=512`, `5.24 GiB` DRAM)

| Batch `B` | Step Latency | Per-User `tok/s` | Aggregate `tok/s` | Mean Power (`tt-smi`) | Peak Temp | Energy (`J/tok`) | Efficiency (`tok/s/W`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` *(compact)* | `216.9 ms` | `4.61` | `4.61` | `52.0 W` | `35.9 °C` | `11.277` | `0.089` |
| `8` | `234.8 ms` | `4.26` | `34.07` | `52.0 W` | `35.9 °C` | `1.526` | `0.655` |
| `16` | `236.5 ms` | `4.23` | `67.65` | `52.0 W` | `36.1 °C` | `0.769` | `1.301` |
| **`32`** | **`241.6 ms`** | **`4.14`** | **`132.43`** | **`52.0 W`** | **`35.9 °C`** | **`0.393`** | **`2.547`** |

> **Thermal & Energy Insight:** At `B=32`, batching amortizes static board power (`52 W` out of `170 W` TDP — `118 W` headroom!) across 32 concurrent streams, slashing energy per token by **`23.2×`** on Qwen3-4B (`7.98 -> 0.344 J/tok`) and **`28.7×`** on DeepSeek-R1-7B (`11.28 -> 0.393 J/tok`) while the ASIC runs whisper-cool at `35.6–35.9 °C`.
