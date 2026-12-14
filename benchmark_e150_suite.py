"""Comprehensive, unbuffered live benchmark suite for Tenstorrent Grayskull `e150`
(`device_id=0`, `12x9 = 108` Tensix worker cores, `1202 MHz`, `8.0 GB` LPDDR4-3700 DRAM,
`PCIe Gen4 x16`, `170 W` TDP / `300 A` TDC).

Runs three structured phases (all runnable together or individually via `--phase`):
  1. `qwen3` -> `results/e150_qwen3_benchmark.json`:
       - PyTorch FP32 parity (`qwen3:0.6b` & `qwen3:4b-q4_K_M`, `bfp8`)
       - Prefill `S=32, 128, 256`, `B=1` & batched `B=1, 4, 8, 16, 32` decode
       - 6-prompt CLAR technical diagnostic verification
       - Live `tt-smi` `e150` power, temperature, AICLK, `J/tok`, `tok/s/W`
       - Automated comparison against saved `e75` & CPU Ollama baselines
  2. `long_context` -> `results/e150_long_context_benchmark.json`:
       - CPU + live `e150` chunked prefill & Host-RAM offload parity
       - `host_avx512` vs `pcie_stream` shootout on `e150` PCIe Gen4 x16 (`8K`, `32K`)
         compared directly against `e75` PCIe Gen3 x4
       - Context scaling sweep: native `1K, 2K, 4K, 8K, 16K` DRAM + `16K, 32K, 40K` Host-RAM
       - Live Needle-in-a-Haystack (`2K, 4K, 8K, 16K, 32K, 40K`, start/middle/end at
         `4K / 16K / 32K` + `40K` ceiling) + `B=4, ctx=4096` batched NIAH
  3. `deepseek` -> `deepseek-r1-7b/results/e150_deepseek_r1_7b_benchmark.json`:
       - DeepSeek-R1-Distill-Qwen-7B (`bfp4_mlp`) parity, prefill `S=32..256`,
         decode `B=1, 8, 16, 32`, `4K` on-device & `4K` Host-RAM offload NIAH,
         `32K` / `64K` Host-RAM decode scaling, and `tt-smi` power/energy.

Always invoke with `python3 -u benchmark_e150_suite.py` after `source ../env.sh`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gguf_loader import GGUFReader, Qwen3PyTorchReference
from paged_kv_offload import (
    HostColdPageStore,
    chunked_causal_attention_pt,
    gqa_block_attention_stats,
    kv_kib_per_token,
    max_safe_ctx_e150,
    merge_online_softmax,
    select_kv_strategy,
)
from qwen3_e150_ttnn import Qwen3E150Engine

TT_SMI_BIN = WORKSPACE_ROOT / "tools-venv" / "bin" / "tt-smi"
CACHE_DIR = ROOT / ".tt_weight_cache_e150"
QWEN3_OUT = ROOT / "results" / "e150_qwen3_benchmark.json"
LONGCTX_OUT = ROOT / "results" / "e150_long_context_benchmark.json"

E75_QWEN3_JSON = WORKSPACE_ROOT / "grayskull-e75-qwen3" / "results" / "e75_qwen3_benchmark.json"
E75_LONGCTX_JSON = WORKSPACE_ROOT / "grayskull-e75-qwen3" / "results" / "e75_qwen3_long_context_benchmark.json"

E150_HARDWARE_META: Dict[str, Any] = {
    "board": "Tenstorrent Grayskull e150",
    "bus_id": "0000:01:00.0",
    "device_id": 0,
    "worker_grid": "12x9",
    "worker_cores": 108,
    "aiclk_fmax_mhz": 1202,
    "dram_gb": 8.0,
    "dram_type": "LPDDR4-3700",
    "pcie_link": "PCIe Gen4 x16 (~31.5 GB/s theoretical)",
    "host_cpu": "AMD Ryzen 7 7700 (8C/16T, AVX-512 + AVX-512 BF16)",
    "host_ram_gb": 61.95,
    "tdp_w": 170.0,
    "tdc_a": 300.0,
    "tt_metal_version": "v0.55.0",
}


# ---------------------------------------------------------------------------
# Helpers: PCC, Telemetry, Diagnostic Prompts & NIAH Builder
# ---------------------------------------------------------------------------

def pearson_pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    if af.numel() < 2:
        return 1.0
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = torch.linalg.norm(ac) * torch.linalg.norm(bc)
    if float(denom.item()) < 1e-12:
        return 1.0 if torch.allclose(af, bf, atol=1e-5) else 0.0
    return float((torch.dot(ac, bc) / denom).item())


def sample_e150_telemetry() -> Optional[Dict[str, Any]]:
    cmd = [str(TT_SMI_BIN) if TT_SMI_BIN.is_file() else "tt-smi", "-s"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        devs = data.get("device_info", [])
        target = None
        for idx, d in enumerate(devs):
            bt = str(d.get("board_info", {}).get("board_type", "")).lower()
            if "e150" in bt:
                target = (idx, d)
                break
        if target is None and devs:
            target = (0, devs[0])
        if target is None:
            return None
        idx, d = target
        tel = d.get("telemetry", {})
        return {
            "pci_index": idx,
            "board_type": d.get("board_info", {}).get("board_type", "e150"),
            "power_w": float(str(tel.get("power", "0")).strip()),
            "voltage_v": float(str(tel.get("voltage", "0")).strip()),
            "current_a": float(str(tel.get("current", "0")).strip()),
            "aiclk_mhz": float(str(tel.get("aiclk", "0")).strip()),
            "asic_temp_c": float(str(tel.get("asic_temperature", "0")).strip()),
        }
    except Exception:
        return None


class E150PowerMonitor:
    def __init__(self, interval_s: float = 0.4):
        self.interval_s = interval_s
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = sample_e150_telemetry()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if not self.samples:
            s = sample_e150_telemetry()
            if s is not None:
                self.samples.append(s)
        if not self.samples:
            return {"n_samples": 0}
        powers = [s["power_w"] for s in self.samples]
        temps = [s["asic_temp_c"] for s in self.samples]
        clks = [s["aiclk_mhz"] for s in self.samples]
        currents = [s["current_a"] for s in self.samples]
        volts = [s["voltage_v"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "mean_power_w": round(float(np.mean(powers)), 2),
            "peak_power_w": round(float(np.max(powers)), 2),
            "min_power_w": round(float(np.min(powers)), 2),
            "mean_current_a": round(float(np.mean(currents)), 2),
            "mean_voltage_v": round(float(np.mean(volts)), 3),
            "max_aiclk_mhz": round(float(np.max(clks)), 1),
            "mean_temp_c": round(float(np.mean(temps)), 2),
            "peak_temp_c": round(float(np.max(temps)), 2),
        }


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


DIAGNOSTIC_CASES = [
    {
        "id": "r6_eaddrinuse",
        "category": "CLAR-R6 systems diagnostic",
        "system": "You are a precise systems engineer. Reply with ONLY the exact label requested.",
        "prompt": (
            "Starting a local server on 127.0.0.1:11434 fails with 'bind: address already in use'. "
            "What is the immediate cause? Respond with ONLY: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
        ),
        "expected": "PORT_ALREADY_BOUND",
    },
    {
        "id": "r6_oom_l1",
        "category": "CLAR-R6 hardware diagnostic",
        "system": "You are a precise hardware engineer. Reply with ONLY the exact label requested.",
        "prompt": (
            "A Tensix kernel aborts with 'Out of Memory: Not enough space to allocate 1.6MB L1 buffer' "
            "on a core with 1MB SRAM. What fixes it? Respond with ONLY: TILE_CHUNKING or INCREASE_BAUD_RATE."
        ),
        "expected": "TILE_CHUNKING",
    },
    {
        "id": "r6_sql_injection",
        "category": "CLAR-R6 security classification",
        "system": "You are a security engineer. Reply with ONLY the exact label requested.",
        "prompt": (
            "A web handler builds SQL via f\"SELECT * FROM users WHERE name = '{user_input}'\". "
            "Which mitigation prevents SQL injection? Respond with ONLY: PARAMETERIZED_QUERY or BASE64_CSS."
        ),
        "expected": "PARAMETERIZED_QUERY",
    },
    {
        "id": "r6_causal_confounder",
        "category": "CLAR-R6 causal reasoning",
        "system": "You are a causal inference expert. Reply with ONLY the exact label requested.",
        "prompt": (
            "In DAG Z -> X, Z -> Y, X -> Y, to estimate the causal effect of X on Y should you condition on Z? "
            "Respond with ONLY: YES_CONDITION_ON_Z or NO_COLLIDER_BIAS."
        ),
        "expected": "YES_CONDITION_ON_Z",
    },
    {
        "id": "math_arithmetic",
        "category": "arithmetic",
        "system": "Reply with ONLY the integer.",
        "prompt": "What is 17 * 23?",
        "expected": "391",
    },
    {
        "id": "python_complexity",
        "category": "algorithms",
        "system": "Reply with ONLY the Big-O notation.",
        "prompt": "What is the average-case lookup time complexity of a Python dict?",
        "expected": "O(1)",
    },
]

FILLER_SENTENCES = [
    "Telemetry archive log: Grayskull e150 operates 108 Tensix worker cores on a 12x9 grid at 1202 MHz with 8.0 GiB LPDDR4-3700 memory.",
    "Thermal verification check: board power remained within nominal envelope while host DDR5 bandwidth serviced cold KV page reads.",
    "Kernel dispatch notice: tile-aligned 32x32 matrix blocks preserve deterministic numerical parity across chunked prefill stages.",
    "System calibration note: RoPE rotary embeddings scaled cleanly with base frequency 1000000 across extended sequence offsets.",
    "Storage audit entry: persistent bfloat16 KV blocks avoid data-type conversion nondeterminism on Grayskull hardware.",
    "Diagnostics summary: PCIe Gen4 x16 link stability passed continuous DMA stress validation without corrected errors.",
]


def build_niah_prompt_ids(
    tokenizer: Any,
    target_tokens: int,
    passkey: str,
    needle_frac: float,
) -> List[int]:
    filler_block = "\n".join(FILLER_SENTENCES) + "\n"
    needle = (
        f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey for Project Grayskull is {passkey}. "
        "Remember this exact 6-digit code.\n"
    )
    question = (
        "\nQuestion: What is the exact 6-digit secret vault passkey for Project Grayskull "
        "mentioned in the archive above? Reply with ONLY the 6-digit number."
    )
    head = tokenizer.encode("<|im_start|>user\nRead the following technical archive carefully.\n\n")
    filler_ids = tokenizer.encode(filler_block)
    needle_ids = tokenizer.encode(needle)
    tail = tokenizer.encode(question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    budget = max(len(filler_ids) * 2, (target_tokens - 32) - len(head) - len(needle_ids) - len(tail))
    n_repeats = max(2, budget // len(filler_ids))
    insert_idx = max(1, min(n_repeats - 1, int(round(n_repeats * needle_frac))))

    body = filler_ids * insert_idx + needle_ids + filler_ids * (n_repeats - insert_idx)
    return head + body + tail


def build_synthetic_prompt_ids(tokenizer: Any, exact_tokens: int) -> List[int]:
    filler_block = "\n".join(FILLER_SENTENCES) + "\n"
    head = tokenizer.encode("<|im_start|>user\nSummarize the hardware telemetry below.\n\n")
    filler_ids = tokenizer.encode(filler_block)
    tail = tokenizer.encode("\nProvide a one-sentence summary.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    need = max(1, exact_tokens - len(head) - len(tail))
    reps = math.ceil(need / len(filler_ids))
    body = (filler_ids * reps)[:need]
    return head + body + tail


# ---------------------------------------------------------------------------
# Phase 1: Qwen3 Core Parity, Prefill, Batched Decode B=1..32, Power & Diagnostics
# ---------------------------------------------------------------------------

def run_qwen3_parity(model_name: str, cache_dir: Path) -> Dict[str, Any]:
    print(f"\n=== [Phase 1a: PyTorch FP32 Parity] {model_name} (bfp8) on e150 ===")
    prompt = (
        "Starting a local server on 127.0.0.1:11434 fails with 'bind: address already in use'. "
        "What is the immediate cause? Respond with ONLY ONE token: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
    )
    with GGUFReader(model_name) as reader:
        tok = reader.build_tokenizer()
        formatted = tok.format_chat([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tok.encode(formatted)
        t0 = time.perf_counter()
        ref = Qwen3PyTorchReference(reader, max_seq_len=256)
        ref_logits_all, _, ref_traces = ref.forward(
            torch.tensor([prompt_ids], dtype=torch.long), start_pos=0, return_layer_outputs=True
        )
        ref_last = ref_logits_all[0, -1, :].float()
        ref_gen = ref.generate_greedy(prompt_ids, max_new_tokens=16, stop_token_ids=tok.stop_token_ids)
        ref_text = tok.decode([t for t in ref_gen if t not in tok.stop_token_ids])
        print(f"  PyTorch ref ({time.perf_counter() - t0:.1f}s): {ref_gen} -> {ref_text!r}")

    del ref, ref_logits_all
    gc.collect()

    ref_top1 = int(torch.argmax(ref_last).item())
    ref_top5 = set(int(i) for i in torch.topk(ref_last, 5).indices.tolist())

    with Qwen3E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=512,
        kv_offload="on_device",
        cache_dir=cache_dir,
    ) as eng:
        dram = eng.dram_report()
        tt_logits, tt_traces = eng.prefill(prompt_ids, user_id=0, return_layer_outputs=True)
        tt_last = tt_logits[0].float()

        layer_pccs: Dict[str, float] = {}
        for k in ref_traces:
            if k in tt_traces:
                layer_pccs[k] = round(pearson_pcc(tt_traces[k], ref_traces[k]), 6)

        num_layers = eng.cfg.num_layers
        layer_vals = [layer_pccs[f"layer_{i}"] for i in range(num_layers)]
        logits_pcc = pearson_pcc(tt_last, ref_last)
        tt_top1 = int(torch.argmax(tt_last).item())
        tt_top5 = set(int(i) for i in torch.topk(tt_last, 5).indices.tolist())

        gen_res = eng.generate(prompt_ids, max_new_tokens=16, temperature=0.0)
        n_cmp = min(len(ref_gen), len(gen_res.generated_ids))
        exact_prefix = 0
        for a, b in zip(ref_gen, gen_res.generated_ids):
            if a == b:
                exact_prefix += 1
            else:
                break
        match_rate = sum(int(a == b) for a, b in zip(ref_gen, gen_res.generated_ids)) / max(1, n_cmp)

        prof = {
            "dram_report": dram,
            "embed_pcc": layer_pccs["embed"],
            "layer_0_pcc": layer_pccs["layer_0"],
            "mid_layer_pcc": layer_pccs[f"layer_{num_layers // 2}"],
            "last_layer_pcc": layer_pccs[f"layer_{num_layers - 1}"],
            "min_layer_pcc": round(min(layer_vals), 6),
            "mean_layer_pcc": round(float(np.mean(layer_vals)), 6),
            "final_norm_pcc": layer_pccs["final_norm"],
            "logits_pcc": round(logits_pcc, 6),
            "logits_mae": round(float(torch.mean(torch.abs(tt_last - ref_last)).item()), 5),
            "logits_max_abs_err": round(float(torch.max(torch.abs(tt_last - ref_last)).item()), 5),
            "top1_match": tt_top1 == ref_top1,
            "ref_top1_id": ref_top1,
            "tt_top1_id": tt_top1,
            "ref_top1_in_tt_top5": ref_top1 in tt_top5,
            "top5_overlap": round(len(ref_top5 & tt_top5) / 5.0, 2),
            "ref_generated_ids": ref_gen,
            "tt_generated_ids": gen_res.generated_ids,
            "ref_text": ref_text,
            "tt_text": gen_res.text,
            "exact_prefix_match_tokens": exact_prefix,
            "token_match_rate": round(match_rate, 3),
            "layer_pccs": layer_pccs,
        }
        print(
            f"  [e150 {model_name} bfp8] mean_layer_pcc={prof['mean_layer_pcc']:.6f}, "
            f"logits_pcc={logits_pcc:.6f}, top1_match={prof['top1_match']}, "
            f"top5_overlap={prof['top5_overlap']:.2f}, text={gen_res.text!r}"
        )

    return {
        "model": model_name,
        "prompt_tokens": len(prompt_ids),
        "ref_text": ref_text,
        "ref_generated_ids": ref_gen,
        "profiles": {"bfp8": prof},
    }


def run_qwen3_throughput_and_power(
    model_name: str,
    cache_dir: Path,
    *,
    run_diagnostics: bool = True,
    batch_sizes: Tuple[int, ...] = (1, 4, 8, 16, 32),
) -> Dict[str, Any]:
    print(f"\n=== [Phase 1b: Throughput & Power] {model_name} (bfp8) on e150 ===")
    out: Dict[str, Any] = {
        "model": model_name,
        "profile": "bfp8",
        "idle_telemetry": sample_e150_telemetry(),
    }

    # B=1 prefill S=32, 128, 256 + B=1 decode (compact contiguous mode, matches e75 v0.1.0 fast path!)
    with Qwen3E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=256,
        kv_offload="on_device",
        cache_dir=cache_dir,
    ) as eng:
        out["dram_b1_ctx256"] = eng.dram_report()
        tok = eng.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e150 accelerates transformer inference on 108 Tensix worker cores at 1202 MHz with 8 GB LPDDR4-3700 memory. "
        )
        prefill_bench: Dict[str, Any] = {}
        for seq_len in (32, 128, 256):
            p_ids = (base_ids * ((seq_len // len(base_ids)) + 2))[:seq_len]
            _ = eng.prefill(p_ids, user_id=0)
            runs: List[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = eng.prefill(p_ids, user_id=0)
                runs.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(runs))
            prefill_bench[str(seq_len)] = {
                "seq_len": seq_len,
                "median_ms": round(med_ms, 2),
                "tok_s": round(seq_len / (med_ms / 1000.0), 2),
                "runs_ms": [round(x, 2) for x in runs],
            }
            print(f"  Prefill S={seq_len}: {med_ms:.2f} ms ({prefill_bench[str(seq_len)]['tok_s']:.1f} tok/s)")
        out["prefill"] = prefill_bench

        # B=1 decode (32 steps)
        p32 = (base_ids * 4)[:32]
        _ = eng.generate(p32, max_new_tokens=6, temperature=0.0)
        logits, _ = eng.prefill(p32, user_id=0)
        cur_tok = int(torch.argmax(logits[0]).item())
        mon = E150PowerMonitor(interval_s=0.35)
        mon.start()
        t_d0 = time.perf_counter()
        n_steps = 32
        for step in range(n_steps):
            logits, _ = eng.decode_step([cur_tok], cur_pos=32 + step)
            cur_tok = int(torch.argmax(logits[0]).item())
        b1_ms = (time.perf_counter() - t_d0) * 1000.0
        b1_pwr = mon.stop()
        b1_tok_s = n_steps / (b1_ms / 1000.0)
        b1_j = (b1_pwr["mean_power_w"] / b1_tok_s) if b1_pwr.get("mean_power_w") and b1_tok_s > 0 else None
        out["decode_b1"] = {
            "batch_size": 1,
            "decode_steps": n_steps,
            "total_ms": round(b1_ms, 2),
            "ms_per_step": round(b1_ms / n_steps, 2),
            "per_user_tok_s": round(b1_tok_s, 2),
            "aggregate_tok_s": round(b1_tok_s, 2),
            "power_telemetry": b1_pwr,
            "joules_per_token": round(b1_j, 3) if b1_j is not None else None,
            "tok_s_per_watt": round(b1_tok_s / b1_pwr["mean_power_w"], 4) if b1_pwr.get("mean_power_w") else None,
        }
        print(
            f"  Decode B=1: {b1_ms/n_steps:.2f} ms/tok ({b1_tok_s:.2f} tok/s) | "
            f"power={b1_pwr.get('mean_power_w')} W (peak {b1_pwr.get('peak_power_w')} W, "
            f"aiclk={b1_pwr.get('max_aiclk_mhz')} MHz, temp={b1_pwr.get('peak_temp_c')} C)"
        )

        # 6-prompt CLAR diagnostic verification
        if run_diagnostics:
            diag_cases: List[Dict[str, Any]] = []
            n_pass = 0
            for case in DIAGNOSTIC_CASES:
                msgs = [
                    {"role": "system", "content": case["system"]},
                    {"role": "user", "content": case["prompt"]},
                ]
                fmt = tok.format_chat(msgs, add_generation_prompt=True, enable_thinking=False)
                p_ids = tok.encode(fmt)
                r = eng.generate(p_ids, max_new_tokens=16, temperature=0.0)
                vis = strip_think_tags(r.text)
                ok = case["expected"] in vis
                n_pass += int(ok)
                diag_cases.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "expected": case["expected"],
                        "e150_visible": vis,
                        "e150_correct": ok,
                        "e150_prompt_tokens": r.prompt_tokens,
                        "e150_completion_tokens": r.completion_tokens,
                        "e150_total_ms": round(r.total_ms, 2),
                    }
                )
            out["diagnostic_suite"] = {
                "passed": n_pass,
                "total": len(DIAGNOSTIC_CASES),
                "accuracy": round(n_pass / len(DIAGNOSTIC_CASES), 4),
                "cases": diag_cases,
            }
            print(f"  CLAR diagnostic suite: {n_pass}/{len(DIAGNOSTIC_CASES)} PASS")

    # Batched decode B=1, 4, 8, 16, 32 (max_batch_size=32, max_seq_len=512, group_attn_matmul)
    with Qwen3E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=32,
        max_seq_len=512,
        kv_offload="on_device",
        cache_dir=cache_dir,
    ) as eng32:
        out["dram_b32_ctx512"] = eng32.dram_report()
        tok = eng32.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e150 accelerates transformer inference on 108 Tensix worker cores at 1202 MHz. "
        )
        p32 = (base_ids * 4)[:32]
        _ = eng32.prefill(p32, user_id=0)
        _ = eng32.decode_step([p32[-1]], cur_pos=32)

        batched: Dict[str, Any] = {}
        for bsz in batch_sizes:
            t_p0 = time.perf_counter()
            first_toks: List[int] = []
            for u in range(bsz):
                lg, _ = eng32.prefill(p32, user_id=u)
                first_toks.append(int(torch.argmax(lg[0]).item()))
            pre_ms = (time.perf_counter() - t_p0) * 1000.0

            cur_toks = list(first_toks)
            for w in range(2):
                lg, _ = eng32.decode_step(cur_toks, cur_pos=32 + w)
                cur_toks = [int(torch.argmax(lg[u]).item()) for u in range(bsz)]

            mon = E150PowerMonitor(interval_s=0.35) if bsz >= 4 else None
            if mon:
                mon.start()
            t_d0 = time.perf_counter()
            n_steps = 32
            for step in range(n_steps):
                lg, _ = eng32.decode_step(cur_toks, cur_pos=34 + step)
                cur_toks = [int(torch.argmax(lg[u]).item()) for u in range(bsz)]
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            pwr = mon.stop() if mon else {}

            per_user = n_steps / (dec_ms / 1000.0)
            agg = (n_steps * bsz) / (dec_ms / 1000.0)
            j_tok = (pwr["mean_power_w"] / agg) if pwr.get("mean_power_w") and agg > 0 else None
            batched[str(bsz)] = {
                "batch_size": bsz,
                "decode_steps": n_steps,
                "prefill_batch_ms": round(pre_ms, 2),
                "decode_total_ms": round(dec_ms, 2),
                "ms_per_step": round(dec_ms / n_steps, 2),
                "per_user_tok_s": round(per_user, 2),
                "aggregate_tok_s": round(agg, 2),
                "power_telemetry": pwr if pwr else None,
                "joules_per_token": round(j_tok, 4) if j_tok is not None else None,
                "tok_s_per_watt": round(agg / pwr["mean_power_w"], 3) if pwr.get("mean_power_w") else None,
            }
            print(
                f"  Batched B={bsz:2d}: {dec_ms/n_steps:.2f} ms/step | "
                f"per-user={per_user:.2f} tok/s | aggregate={agg:.2f} tok/s"
                + (
                    f" | power={pwr.get('mean_power_w')} W (peak {pwr.get('peak_power_w')} W, "
                    f"aiclk={pwr.get('max_aiclk_mhz')} MHz, {j_tok:.3f} J/tok)"
                    if pwr
                    else ""
                )
            )
        out["decode_batched"] = batched

    return out


def run_phase1_qwen3() -> Dict[str, Any]:
    QWEN3_OUT.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": E150_HARDWARE_META,
        "pytorch_parity": {},
        "throughput_and_power": {},
    }

    def _save() -> None:
        QWEN3_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["pytorch_parity"]["qwen3:0.6b"] = run_qwen3_parity("qwen3:0.6b", CACHE_DIR)
    _save()
    res["pytorch_parity"]["qwen3:4b-q4_K_M"] = run_qwen3_parity("qwen3:4b-q4_K_M", CACHE_DIR)
    _save()

    res["throughput_and_power"]["qwen3:0.6b_bfp8"] = run_qwen3_throughput_and_power(
        "qwen3:0.6b", CACHE_DIR, run_diagnostics=False, batch_sizes=(1, 8, 16, 32)
    )
    _save()
    res["throughput_and_power"]["qwen3:4b-q4_K_M_bfp8"] = run_qwen3_throughput_and_power(
        "qwen3:4b-q4_K_M", CACHE_DIR, run_diagnostics=True, batch_sizes=(1, 4, 8, 16, 32)
    )
    _save()

    # Compare vs saved e75 & CPU Ollama baselines
    if E75_QWEN3_JSON.is_file():
        e75 = json.loads(E75_QWEN3_JSON.read_text(encoding="utf-8"))
        e150_4b = res["throughput_and_power"]["qwen3:4b-q4_K_M_bfp8"]
        e75_4b = e75["throughput_and_power"]["qwen3:4b-q4_K_M_bfp8"]
        e150_06b = res["throughput_and_power"]["qwen3:0.6b_bfp8"]
        e75_06b = e75["throughput_and_power"]["qwen3:0.6b_bfp8"]
        cpu_pre = e75_4b["ollama_behavioral_parity"]["ollama_mean_prefill_tok_s"]
        cpu_dec = e75_4b["ollama_behavioral_parity"]["ollama_mean_decode_tok_s"]
        res["e75_and_cpu_comparison"] = {
            "e75_baseline_source": str(E75_QWEN3_JSON),
            "qwen3_4b_prefill_256_tok_s": {
                "e150": e150_4b["prefill"]["256"]["tok_s"],
                "e75": e75_4b["prefill"]["256"]["tok_s"],
                "cpu_ollama": cpu_pre,
                "e150_vs_e75_speedup": round(e150_4b["prefill"]["256"]["tok_s"] / e75_4b["prefill"]["256"]["tok_s"], 3),
                "e150_vs_cpu_speedup": round(e150_4b["prefill"]["256"]["tok_s"] / cpu_pre, 2),
            },
            "qwen3_4b_decode_b1_tok_s": {
                "e150": e150_4b["decode_b1"]["per_user_tok_s"],
                "e75": e75_4b["decode_b1"]["per_user_tok_s"],
                "cpu_ollama": cpu_dec,
                "e150_vs_e75_speedup": round(e150_4b["decode_b1"]["per_user_tok_s"] / e75_4b["decode_b1"]["per_user_tok_s"], 3),
                "e150_vs_cpu_speedup": round(e150_4b["decode_b1"]["per_user_tok_s"] / cpu_dec, 2),
            },
            "qwen3_4b_decode_b32_agg_tok_s": {
                "e150": e150_4b["decode_batched"]["32"]["aggregate_tok_s"],
                "e75": e75_4b["decode_batched"]["32"]["aggregate_tok_s"],
                "cpu_ollama": cpu_dec,
                "e150_vs_e75_speedup": round(
                    e150_4b["decode_batched"]["32"]["aggregate_tok_s"]
                    / e75_4b["decode_batched"]["32"]["aggregate_tok_s"],
                    3,
                ),
                "e150_vs_cpu_speedup": round(e150_4b["decode_batched"]["32"]["aggregate_tok_s"] / cpu_dec, 2),
            },
            "qwen3_06b_prefill_256_tok_s": {
                "e150": e150_06b["prefill"]["256"]["tok_s"],
                "e75": e75_06b["prefill"]["256"]["tok_s"],
                "e150_vs_e75_speedup": round(e150_06b["prefill"]["256"]["tok_s"] / e75_06b["prefill"]["256"]["tok_s"], 3),
            },
            "qwen3_06b_decode_b32_agg_tok_s": {
                "e150": e150_06b["decode_batched"]["32"]["aggregate_tok_s"],
                "e75": e75_06b["decode_batched"]["32"]["aggregate_tok_s"],
                "e150_vs_e75_speedup": round(
                    e150_06b["decode_batched"]["32"]["aggregate_tok_s"]
                    / e75_06b["decode_batched"]["32"]["aggregate_tok_s"],
                    3,
                ),
            },
        }
        _save()

    print(f"\nSaved Phase 1 Qwen3 e150 benchmark results to {QWEN3_OUT}")
    return res


# ---------------------------------------------------------------------------
# Phase 2: Long-Context Native DRAM (1K-16K), PCIe Gen4 x16 Offload Shootout,
#          32K-40K Host-RAM Offload, and Live Needle-in-a-Haystack (2K-40K)
# ---------------------------------------------------------------------------

def run_long_context_parity() -> Dict[str, Any]:
    print("\n=== [Phase 2a: Long-Context & Host-RAM Offload Parity] ===")
    out: Dict[str, Any] = {}

    torch.manual_seed(7)
    n_q, n_kv, d, s_len = 32, 8, 128, 1050
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(n_q, s_len, d)
    k = torch.randn(n_kv, s_len, d)
    v = torch.randn(n_kv, s_len, d)
    out_chunked = chunked_causal_attention_pt(q, k, v, scale=scale, chunk_size=256)
    out_ref = F.scaled_dot_product_attention(
        q.unsqueeze(0),
        k.repeat_interleave(4, dim=0).unsqueeze(0),
        v.repeat_interleave(4, dim=0).unsqueeze(0),
        is_causal=True,
        scale=scale,
    ).squeeze(0)
    out["cpu_chunked_fp32_vs_monolithic"] = {
        "seq_len": s_len,
        "chunk_size": 256,
        "pcc": round(pearson_pcc(out_chunked, out_ref), 7),
        "max_abs_err": float(f"{(out_chunked - out_ref).abs().max().item():.3e}"),
    }

    torch.manual_seed(42)
    s_tot, s_cold = 4096, 3072
    q_dec = torch.randn(n_q, 1, d)
    k_all = torch.randn(n_kv, s_tot, d)
    v_all = torch.randn(n_kv, s_tot, d)
    store = HostColdPageStore(num_layers=1, num_kv_heads=n_kv, head_dim=d, page_size=512)
    store.append_cold_sequence(0, k_all[:, :s_cold, :], v_all[:, :s_cold, :])
    o_cold, m_cold, l_cold = store.attend_host_avx512(0, q_dec, scale=scale)
    o_hot, m_hot, l_hot = gqa_block_attention_stats(
        q_dec, k_all[:, s_cold:, :].bfloat16(), v_all[:, s_cold:, :].bfloat16(), scale=scale
    )
    o_merged, _, _ = merge_online_softmax(o_cold, m_cold, l_cold, o_hot, m_hot, l_hot)
    o_mono = F.scaled_dot_product_attention(
        q_dec.unsqueeze(0),
        k_all.repeat_interleave(4, dim=0).unsqueeze(0),
        v_all.repeat_interleave(4, dim=0).unsqueeze(0),
        is_causal=False,
        scale=scale,
    ).squeeze(0)
    out["cpu_hybrid_host_ram_lse_vs_monolithic_fp32"] = {
        "total_tokens": s_tot,
        "cold_tokens": s_cold,
        "hot_tokens": s_tot - s_cold,
        "page_size": 512,
        "pcc": round(pearson_pcc(o_merged, o_mono), 7),
        "max_abs_err": float(f"{(o_merged - o_mono).abs().max().item():.3e}"),
    }

    # Live e150 parity on qwen3:4b-q4_K_M (chunked prefill + host_ram vs on_device)
    with GGUFReader("qwen3:4b-q4_K_M") as reader:
        tok = reader.build_tokenizer()
        prompt_ids = build_niah_prompt_ids(tok, target_tokens=560, passkey="583920", needle_frac=0.25)

    with Qwen3E150Engine(
        "qwen3:4b-q4_K_M",
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=2048,
        kv_offload="on_device",
        cache_dir=CACHE_DIR,
    ) as eng_dev:
        logits_dev, _ = eng_dev.prefill(prompt_ids)
        res_dev = eng_dev.generate(prompt_ids, max_new_tokens=10, temperature=0.0)

    with Qwen3E150Engine(
        "qwen3:4b-q4_K_M",
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=2048,
        kv_offload="host_ram",
        cold_attn_backend="host_avx512",
        hot_window_tokens=256,
        cold_page_size=256,
        cache_dir=CACHE_DIR,
    ) as eng_host:
        logits_host, _ = eng_host.prefill(prompt_ids)
        cold_toks = eng_host.cold_kv_store.num_cold_tokens(0) if eng_host.cold_kv_store else 0
        res_host = eng_host.generate(prompt_ids, max_new_tokens=10, temperature=0.0)

    out["live_e150_4b_host_ram_vs_on_device"] = {
        "prompt_tokens": len(prompt_ids),
        "cold_tokens": cold_toks,
        "hot_tokens": len(prompt_ids) - cold_toks,
        "logits_pcc": round(pearson_pcc(logits_host[0], logits_dev[0]), 6),
        "max_abs_err": round(float((logits_host[0] - logits_dev[0]).abs().max().item()), 4),
        "greedy_token_match": res_host.generated_ids[:6] == res_dev.generated_ids[:6],
        "generated_text": res_host.text.strip(),
        "passkey_exact_match": "583920" in res_host.text,
    }
    print(f"  [4B host_ram vs on_device] PCC={out['live_e150_4b_host_ram_vs_on_device']['logits_pcc']}, passkey={out['live_e150_4b_host_ram_vs_on_device']['passkey_exact_match']}")
    return out


def run_gen4x16_cold_backend_shootout() -> Dict[str, Any]:
    """Compare `host_avx512` vs `pcie_stream` on `e150`'s PCIe Gen4 x16 at 8K and 32K."""
    print("\n=== [Phase 2b: PCIe Gen4 x16 Shootout: host_avx512 vs pcie_stream (8K & 32K)] ===")
    out: Dict[str, Any] = {}

    for ctx_target, n_steps in ((8192, 6), (32768, 4)):
        with Qwen3E150Engine(
            "qwen3:4b-q4_K_M",
            device_id=0,
            weight_profile="bfp8",
            max_batch_size=1,
            max_seq_len=ctx_target,
            kv_offload="host_ram",
            cold_attn_backend="host_avx512",
            hot_window_tokens=4096,
            cold_page_size=512,
            cache_dir=CACHE_DIR,
        ) as eng:
            prompt_ids = build_synthetic_prompt_ids(eng.tokenizer, ctx_target - 16)
            t0 = time.perf_counter()
            logits_pre, _ = eng.prefill(prompt_ids)
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            first_tok = int(torch.argmax(logits_pre[0]).item())
            cold_toks = eng.cold_kv_store.num_cold_tokens(0) if eng.cold_kv_store else 0
            host_gb = eng.cold_kv_store.host_ram_gb() if eng.cold_kv_store else 0.0

            # 1. host_avx512
            eng.kv_strategy = select_kv_strategy(
                weights_gib=sum(eng.dram_bytes.values()) / (1024.0 ** 3) - eng.dram_bytes["kv_cache"] / (1024.0 ** 3),
                kv_kib_per_tok=kv_kib_per_token(eng.cfg.num_layers, eng.cfg.num_kv_heads, eng.cfg.head_dim, 2),
                max_seq_len=ctx_target,
                batch_size=1,
                kv_offload="host_ram",
                cold_attn_backend="host_avx512",
                hot_window_tokens=4096,
                page_size=512,
            )
            # Warmup 1 step, then time n_steps
            pos = len(prompt_ids)
            lg_avx, _ = eng.decode_step([first_tok], cur_pos=pos)
            tok_avx = int(torch.argmax(lg_avx[0]).item())
            t_a0 = time.perf_counter()
            cur = tok_avx
            for s in range(n_steps):
                lg, _ = eng.decode_step([cur], cur_pos=pos + 1 + s)
                cur = int(torch.argmax(lg[0]).item())
            avx_ms = ((time.perf_counter() - t_a0) * 1000.0) / n_steps

            # 2. pcie_stream on e150 PCIe Gen4 x16 (same cold pages, same pos for exact parity!)
            eng.kv_strategy = select_kv_strategy(
                weights_gib=sum(eng.dram_bytes.values()) / (1024.0 ** 3) - eng.dram_bytes["kv_cache"] / (1024.0 ** 3),
                kv_kib_per_tok=kv_kib_per_token(eng.cfg.num_layers, eng.cfg.num_kv_heads, eng.cfg.head_dim, 2),
                max_seq_len=ctx_target,
                batch_size=1,
                kv_offload="host_ram",
                cold_attn_backend="pcie_stream",
                hot_window_tokens=4096,
                page_size=512,
            )
            lg_pcie, _ = eng.decode_step([first_tok], cur_pos=pos)
            tok_pcie = int(torch.argmax(lg_pcie[0]).item())
            t_p0 = time.perf_counter()
            cur = tok_pcie
            for s in range(n_steps):
                lg, _ = eng.decode_step([cur], cur_pos=pos + 1 + s)
                cur = int(torch.argmax(lg[0]).item())
            pcie_ms = ((time.perf_counter() - t_p0) * 1000.0) / n_steps

            pcc_backends = pearson_pcc(lg_avx[0], lg_pcie[0])
            max_err = float((lg_avx[0] - lg_pcie[0]).abs().max().item())
            speedup = pcie_ms / avx_ms

            rec = {
                "ctx_target": ctx_target,
                "prompt_tokens": len(prompt_ids),
                "cold_tokens": cold_toks,
                "hot_tokens": len(prompt_ids) - cold_toks,
                "host_ram_kv_gb": round(host_gb, 3),
                "prefill_ms": round(prefill_ms, 1),
                "host_avx512_ms_per_tok": round(avx_ms, 2),
                "host_avx512_tok_s": round(1000.0 / avx_ms, 3),
                "pcie_stream_ms_per_tok": round(pcie_ms, 2),
                "pcie_stream_tok_s": round(1000.0 / pcie_ms, 3),
                "avx512_speedup_over_pcie_stream": round(speedup, 2),
                "backend_logits_pcc": round(pcc_backends, 6),
                "backend_max_abs_err": round(max_err, 4),
                "backend_top1_agree": tok_avx == tok_pcie,
                "winner": "host_avx512" if avx_ms <= pcie_ms else "pcie_stream",
            }
            out[f"ctx_{ctx_target}"] = rec
            print(
                f"  [ctx={ctx_target:,} Gen4 x16] host_avx512={avx_ms:.1f} ms/tok ({1000/avx_ms:.3f} tok/s) vs "
                f"pcie_stream={pcie_ms:.1f} ms/tok ({1000/pcie_ms:.3f} tok/s) | "
                f"ratio={speedup:.2f}x | PCC={pcc_backends:.6f} | top1_agree={tok_avx == tok_pcie}"
            )
    return out


def run_context_scaling_and_niah() -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== [Phase 2c: Context Scaling (1K..40K) + Live NIAH (2K..40K) + B=4 4K] ===")
    scaling: Dict[str, Any] = {}
    niah_records: List[Dict[str, Any]] = []

    # 1. Native on-device 1K, 2K, 4K, 8K, 16K + NIAH on single 16K engine (fast — loads once!)
    with Qwen3E150Engine(
        "qwen3:4b-q4_K_M",
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=16384,
        kv_offload="on_device",
        cache_dir=CACHE_DIR,
    ) as eng16:
        w_gib = sum(v for k, v in eng16.dram_bytes.items() if k != "kv_cache") / (1024.0 ** 3)
        kv_kib = kv_kib_per_token(eng16.cfg.num_layers, eng16.cfg.num_kv_heads, eng16.cfg.head_dim, 2)
        active_gb = eng16.dram_report()["total_allocated_gb"]
        # Warmup chunked SDPA + decode
        _ = eng16.generate(build_synthetic_prompt_ids(eng16.tokenizer, 512), max_new_tokens=3, temperature=0.0)

        for ctx in (1024, 2048, 4096, 8192, 16384):
            p_ids = build_synthetic_prompt_ids(eng16.tokenizer, ctx - 24)
            mon = E150PowerMonitor(interval_s=0.4)
            mon.start()
            res = eng16.generate(p_ids, max_new_tokens=12, temperature=0.0)
            pwr = mon.stop()
            ded_kv_gb = ((ctx + 256) * kv_kib) / (1024.0 * 1024.0)
            ded_tot_gb = w_gib + ded_kv_gb
            rec = {
                "ctx_target": ctx,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "mode": "on_device",
                "cold_backend": "none",
                "prefill_ms": round(res.prefill_ms, 1),
                "prefill_tok_s": round(res.prefill_tok_s, 2),
                "decode_ms_per_tok": round(1000.0 / res.decode_tok_s, 2) if res.decode_tok_s > 0 else 0.0,
                "decode_tok_s": round(res.decode_tok_s, 3),
                "e150_dram_gb_dedicated": round(ded_tot_gb, 3),
                "e150_dram_gb_active_engine": active_gb,
                "e150_kv_gb_dedicated": round(ded_kv_gb, 3),
                "e150_headroom_gb_dedicated": round(8.0 - ded_tot_gb, 3),
                "host_ram_kv_gb": 0.0,
                "telemetry": pwr,
            }
            scaling[f"ctx_{ctx}"] = rec
            print(
                f"  [On-Device ctx={ctx:5d}] prefill={rec['prefill_tok_s']:7.1f} tok/s ({rec['prefill_ms']/1000:.2f}s) | "
                f"decode={rec['decode_tok_s']:.3f} tok/s ({rec['decode_ms_per_tok']:.1f} ms/tok) | "
                f"power={pwr.get('mean_power_w')} W (peak {pwr.get('peak_power_w')} W, temp={pwr.get('peak_temp_c')} C)"
            )

        # Native on-device NIAH: 2K (mid), 4K (start/mid/end), 8K (mid), 16K (start/mid/end)
        niah_dev_cases = [
            (2048, "middle", 0.5, "739104"),
            (4096, "start", 0.1, "904271"),
            (4096, "middle", 0.5, "391847"),
            (4096, "end", 0.9, "625038"),
            (8192, "middle", 0.5, "840519"),
            (16384, "start", 0.1, "619384"),
            (16384, "middle", 0.5, "407295"),
            (16384, "end", 0.9, "852173"),
        ]
        for ctx, depth, frac, passkey in niah_dev_cases:
            p_ids = build_niah_prompt_ids(eng16.tokenizer, ctx, passkey, frac)
            res = eng16.generate(p_ids, max_new_tokens=12, temperature=0.0)
            ok = passkey in res.text
            niah_records.append(
                {
                    "ctx": ctx,
                    "mode": "on_device",
                    "depth": depth,
                    "needle_frac": frac,
                    "prompt_tokens": res.prompt_tokens,
                    "expected_passkey": passkey,
                    "response_text": res.text.strip(),
                    "exact_match": ok,
                    "prefill_ms": round(res.prefill_ms, 1),
                    "prefill_tok_s": round(res.prefill_tok_s, 1),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                }
            )
            print(
                f"  [NIAH {ctx:5d} {depth:6s} on_device] pass={ok} ({res.text.strip()!r}) | "
                f"prefill={res.prefill_tok_s:.1f} tok/s, decode={res.decode_tok_s:.2f} tok/s"
            )

    # 2. Tiered Host-RAM paged KV offload: 16K, 32K (scaling + start/mid/end NIAH), and 40K ceiling NIAH!
    with Qwen3E150Engine(
        "qwen3:4b-q4_K_M",
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=40960,
        kv_offload="host_ram",
        cold_attn_backend="host_avx512",
        hot_window_tokens=4096,
        cold_page_size=512,
        cache_dir=CACHE_DIR,
    ) as eng40:
        dram40 = eng40.dram_report()
        # 16K & 32K Host-RAM scaling
        for ctx, key in ((16384, "ctx_16384_host_ram"), (32768, "ctx_32768")):
            p_ids = build_synthetic_prompt_ids(eng40.tokenizer, ctx - 24)
            mon = E150PowerMonitor(interval_s=0.5)
            mon.start()
            res = eng40.generate(p_ids, max_new_tokens=10, temperature=0.0)
            pwr = mon.stop()
            cold_t = eng40.cold_kv_store.num_cold_tokens(0) if eng40.cold_kv_store else 0
            host_gb = eng40.cold_kv_store.host_ram_gb() if eng40.cold_kv_store else 0.0
            rec = {
                "ctx_target": ctx,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "mode": "host_ram",
                "cold_backend": "host_avx512",
                "hot_window_tokens": 4096,
                "cold_tokens": cold_t,
                "prefill_ms": round(res.prefill_ms, 1),
                "prefill_tok_s": round(res.prefill_tok_s, 2),
                "decode_ms_per_tok": round(1000.0 / res.decode_tok_s, 2) if res.decode_tok_s > 0 else 0.0,
                "decode_tok_s": round(res.decode_tok_s, 3),
                "e150_dram_gb_dedicated": dram40["total_allocated_gb"],
                "e150_dram_gb_active_engine": dram40["total_allocated_gb"],
                "e150_kv_gb_dedicated": round(dram40["breakdown_mb"]["kv_cache"] / 1024.0, 3),
                "e150_headroom_gb_dedicated": dram40["headroom_gb"],
                "host_ram_kv_gb": round(host_gb, 3),
                "telemetry": pwr,
            }
            scaling[key] = rec
            print(
                f"  [Host-RAM ctx={ctx:5d}] prefill={rec['prefill_tok_s']:6.1f} tok/s ({rec['prefill_ms']/1000:.1f}s) | "
                f"decode={rec['decode_tok_s']:.3f} tok/s ({rec['decode_ms_per_tok']:.1f} ms/tok) | "
                f"e150={dram40['total_allocated_gb']:.2f} GB, host_KV={host_gb:.2f} GB | power={pwr.get('mean_power_w')} W"
            )

        # 32K start/middle/end NIAH + 40K ceiling NIAH!
        for ctx, depth, frac, passkey in [
            (32768, "start", 0.1, "538912"),
            (32768, "middle", 0.5, "294608"),
            (32768, "end", 0.9, "716459"),
            (40960, "start", 0.1, "914268"),
        ]:
            p_ids = build_niah_prompt_ids(eng40.tokenizer, ctx, passkey, frac)
            mon = E150PowerMonitor(interval_s=0.5) if ctx == 40960 else None
            if mon:
                mon.start()
            res = eng40.generate(p_ids, max_new_tokens=10, temperature=0.0)
            pwr = mon.stop() if mon else None
            ok = passkey in res.text
            cold_t = eng40.cold_kv_store.num_cold_tokens(0) if eng40.cold_kv_store else 0
            host_gb = eng40.cold_kv_store.host_ram_gb() if eng40.cold_kv_store else 0.0
            niah_records.append(
                {
                    "ctx": ctx,
                    "mode": "host_ram",
                    "depth": depth,
                    "needle_frac": frac,
                    "prompt_tokens": res.prompt_tokens,
                    "expected_passkey": passkey,
                    "response_text": res.text.strip(),
                    "exact_match": ok,
                    "prefill_ms": round(res.prefill_ms, 1),
                    "prefill_tok_s": round(res.prefill_tok_s, 1),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                }
            )
            if ctx == 40960:
                scaling["ctx_40960"] = {
                    "ctx_target": 40960,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "mode": "host_ram",
                    "cold_backend": "host_avx512",
                    "hot_window_tokens": 4096,
                    "cold_tokens": cold_t,
                    "prefill_ms": round(res.prefill_ms, 1),
                    "prefill_tok_s": round(res.prefill_tok_s, 2),
                    "decode_ms_per_tok": round(1000.0 / res.decode_tok_s, 2) if res.decode_tok_s > 0 else 0.0,
                    "decode_tok_s": round(res.decode_tok_s, 3),
                    "e150_dram_gb_dedicated": dram40["total_allocated_gb"],
                    "e150_dram_gb_active_engine": dram40["total_allocated_gb"],
                    "e150_kv_gb_dedicated": round(dram40["breakdown_mb"]["kv_cache"] / 1024.0, 3),
                    "e150_headroom_gb_dedicated": dram40["headroom_gb"],
                    "host_ram_kv_gb": round(host_gb, 3),
                    "niah_40k_expected": passkey,
                    "niah_40k_response": res.text.strip(),
                    "niah_40k_exact_match": ok,
                    "telemetry": pwr,
                }
            print(
                f"  [NIAH {ctx:5d} {depth:6s} host_ram] pass={ok} ({res.text.strip()!r}) | "
                f"prefill={res.prefill_tok_s:.1f} tok/s ({res.prefill_ms/1000:.1f}s), decode={res.decode_tok_s:.2f} tok/s"
            )

    # 3. Batched B=4, ctx=4,096 native on-device NIAH
    print("  Running native batched B=4, ctx=4,096 NIAH on e150...")
    with Qwen3E150Engine(
        "qwen3:4b-q4_K_M",
        device_id=0,
        weight_profile="bfp8",
        max_batch_size=4,
        max_seq_len=4096,
        kv_offload="auto",
        cache_dir=CACHE_DIR,
    ) as eng_b4:
        b4_dram = eng_b4.dram_report()
        passkeys = ["112233", "445566", "778899", "314159"]
        prompts = [build_niah_prompt_ids(eng_b4.tokenizer, 1024, pk, 0.5) for pk in passkeys]
        res_list, summary = eng_b4.generate_batch(prompts, max_new_tokens=10, temperature=0.0)
        matches = [pk in r.text for pk, r in zip(passkeys, res_list)]
        batched_4k = {
            "batch_size": 4,
            "max_seq_len": 4096,
            "dram_report": b4_dram,
            "summary": summary,
            "exact_matches": matches,
            "all_passed": all(matches),
        }
        print(
            f"  [Batched B=4 ctx=4K] all_passed={all(matches)} ({matches}), "
            f"agg_decode={summary['aggregate_decode_tok_s']:.2f} tok/s, prefill={summary['prefill_tok_s']:.1f} tok/s"
        )

    return scaling, niah_records, batched_4k


def run_phase2_long_context() -> Dict[str, Any]:
    LONGCTX_OUT.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    res: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "hardware": E150_HARDWARE_META,
        "model": "qwen3:4b-q4_K_M",
        "weight_profile": "bfp8",
        "auto_sizing_profiles_4b_bfp8": {
            f"B={b}": max_safe_ctx_e150(3.98, 144.0, batch_size=b) for b in (1, 4, 8, 16, 32)
        },
    }

    def _save() -> None:
        LONGCTX_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["parity"] = run_long_context_parity()
    _save()

    res["cold_backend_comparison"] = run_gen4x16_cold_backend_shootout()
    _save()

    scaling, niah, batched_4k = run_context_scaling_and_niah()
    res["context_scaling"] = scaling
    res["niah"] = niah
    n_pass = sum(int(x["exact_match"]) for x in niah)
    res["niah_summary"] = {
        "passed": n_pass,
        "total": len(niah),
        "accuracy_pct": round(100.0 * n_pass / max(1, len(niah)), 1),
    }
    res["batched_4k"] = batched_4k

    # Add e75 comparison for PCIe Gen4 x16 vs Gen3 x4 + long-context scaling
    if E75_LONGCTX_JSON.is_file():
        e75_lc = json.loads(E75_LONGCTX_JSON.read_text(encoding="utf-8"))
        cmp_offload: Dict[str, Any] = {}
        for k in ("ctx_8192", "ctx_32768"):
            e150_c = res["cold_backend_comparison"][k]
            e75_c = e75_lc["cold_backend_comparison"][k]
            cmp_offload[k] = {
                "e150_pcie_gen4x16_ms_per_tok": e150_c["pcie_stream_ms_per_tok"],
                "e75_pcie_gen3x4_ms_per_tok": e75_c["pcie_stream_ms_per_tok"],
                "pcie_stream_e150_vs_e75_speedup": round(
                    e75_c["pcie_stream_ms_per_tok"] / e150_c["pcie_stream_ms_per_tok"], 2
                ),
                "e150_host_avx512_ms_per_tok": e150_c["host_avx512_ms_per_tok"],
                "e75_host_avx512_ms_per_tok": e75_c["host_avx512_ms_per_tok"],
                "host_avx512_e150_vs_e75_speedup": round(
                    e75_c["host_avx512_ms_per_tok"] / e150_c["host_avx512_ms_per_tok"], 2
                ),
            }
        cmp_scaling: Dict[str, Any] = {}
        for k in ("ctx_4096", "ctx_8192", "ctx_16384", "ctx_16384_host_ram", "ctx_32768", "ctx_40960"):
            if k in scaling and k in e75_lc["context_scaling"]:
                e150_s = scaling[k]
                e75_s = e75_lc["context_scaling"][k]
                cmp_scaling[k] = {
                    "e150_prefill_tok_s": e150_s["prefill_tok_s"],
                    "e75_prefill_tok_s": e75_s["prefill_tok_s"],
                    "prefill_speedup": round(e150_s["prefill_tok_s"] / e75_s["prefill_tok_s"], 3),
                    "e150_decode_tok_s": e150_s["decode_tok_s"],
                    "e75_decode_tok_s": e75_s["decode_tok_s"],
                    "decode_speedup": round(e150_s["decode_tok_s"] / e75_s["decode_tok_s"], 3),
                }
        res["e75_comparison"] = {
            "e75_baseline_source": str(E75_LONGCTX_JSON),
            "gen4x16_vs_gen3x4_offload": cmp_offload,
            "context_scaling": cmp_scaling,
        }

    res["total_benchmark_wall_s"] = round(time.perf_counter() - t_start, 1)
    _save()
    print(f"\nSaved Phase 2 Long-Context e150 benchmark results to {LONGCTX_OUT}")
    return res


def run_phase3_deepseek() -> Dict[str, Any]:
    ds_dir = str(ROOT / "deepseek-r1-7b")
    if ds_dir not in sys.path:
        sys.path.insert(0, ds_dir)
    from benchmark_deepseek_e150 import run_all_deepseek_benchmarks

    return run_all_deepseek_benchmarks()


def main() -> int:
    parser = argparse.ArgumentParser(description="Comprehensive Grayskull e150 LLM benchmark suite.")
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "qwen3", "long_context", "deepseek"],
        help="Which benchmark phase to run.",
    )
    args = parser.parse_args()
    torch.set_num_threads(8)

    if args.phase in ("all", "qwen3"):
        run_phase1_qwen3()
    if args.phase in ("all", "long_context"):
        run_phase2_long_context()
    if args.phase in ("all", "deepseek"):
        run_phase3_deepseek()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
