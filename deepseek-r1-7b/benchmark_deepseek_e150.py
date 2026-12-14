"""Verification, parity, throughput, power, long-context & Host-RAM KV offload benchmark
for DeepSeek-R1-Distill-Qwen-7B on Tenstorrent Grayskull `e150` (`device_id=0`).

Measures:
  1. CPU Online-Softmax LSE exactness vs monolithic FP32.
  2. Layer-by-layer PCC & top-1 parity vs streaming PyTorch FP32 reference (`bfp4_mlp`
     in both `on_device` and `fp32_lse` attention modes).
  3. Prefill (`S=32, 128, 256`), single-user decode (`B=1`), batched decode (`B=1, 8, 16, 32`)
     with live `tt-smi` `e150` board power, temperature, AICLK, `J/tok`, and `tok/s/W`.
  4. Native `<think>...</think>` reasoning check, `4K` on-device & `4K` Host-RAM offload
     Needle-in-a-Haystack retrieval, and `32K` / `64K` Host-RAM paged decode scaling.
  5. Direct comparison against saved `e75` & CPU Ollama baselines.

Saves JSON to `deepseek-r1-7b/results/e150_deepseek_r1_7b_benchmark.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepseek_r1_7b_e150_ttnn import (
    DeepSeekR1E150Engine,
    cpu_block_lse_attention,
    online_lse_merge,
)
from qwen2_gguf import (
    DEFAULT_DEEPSEEK_MODEL,
    DeepSeekR1Tokenizer,
    GGUFReader,
    streaming_pytorch_fp32_reference,
)

TT_SMI_BIN = WORKSPACE_ROOT / "tools-venv" / "bin" / "tt-smi"
DEFAULT_CACHE_DIR = SCRIPT_DIR / ".tt_weight_cache_e150"
DEFAULT_OUT_JSON = SCRIPT_DIR / "results" / "e150_deepseek_r1_7b_benchmark.json"
E75_BASELINE_JSON = WORKSPACE_ROOT / "grayskull-e75-qwen3" / "deepseek-r1-7b" / "results" / "e75_deepseek_r1_7b_benchmark.json"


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
    """Query `tt-smi -s` and return parsed telemetry for Grayskull `e150` (`device_info[0]`)."""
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
    """Background `tt-smi -s` sampler for Grayskull `e150` loaded power telemetry."""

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


def verify_online_lse_equivalence() -> Dict[str, Any]:
    torch.manual_seed(99)
    n_q, n_kv, hd, g = 28, 4, 128, 7
    page_sz, n_pages, q_len = 1024, 4, 256
    total_k = page_sz * n_pages
    scale = 1.0 / math.sqrt(hd)

    q = torch.randn(1, n_q, q_len, hd, dtype=torch.float32) * 6.0
    k_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16) * 6.0
    v_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16)

    k_rep = k_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    v_rep = v_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    sc_ref = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    q_pos = torch.arange(total_k - q_len, total_k)[:, None]
    k_pos = torch.arange(0, total_k)[None, :]
    sc_ref = sc_ref + torch.where(k_pos <= q_pos, 0.0, float("-inf"))[None, None]
    out_ref = torch.matmul(F.softmax(sc_ref, dim=-1), v_rep)

    state = None
    for p_idx in range(n_pages):
        kp = k_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        vp = v_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        cmask = None
        if p_idx == n_pages - 1:
            p_k_pos = torch.arange(p_idx * page_sz, (p_idx + 1) * page_sz)[None, :]
            cmask = torch.where(p_k_pos <= q_pos, 0.0, float("-inf"))[None, None]
        m_b, l_b, o_b = cpu_block_lse_attention(q, kp, vp, scale=scale, num_kv_groups=g, causal_mask=cmask)
        state = online_lse_merge(state, m_b, l_b, o_b)
    assert state is not None
    out_paged = state[2] / state[1]

    pcc = pearson_pcc(out_paged, out_ref)
    max_err = float(torch.max(torch.abs(out_paged - out_ref)).item())
    return {
        "total_kv_tokens": total_k,
        "page_size": page_sz,
        "num_pages": n_pages,
        "query_chunk_size": q_len,
        "pcc_vs_monolithic_fp32": round(pcc, 8),
        "max_abs_err": float(f"{max_err:.3e}"),
        "exact_equivalence_passed": bool(pcc >= 0.999999 and max_err < 1e-4),
    }


def run_pytorch_parity_suite(model_name: str, cache_dir: Path) -> Dict[str, Any]:
    print(f"\n=== [DeepSeek-R1-7B e150 Parity vs PyTorch FP32] ===")
    prompt = "What is 17 * 23? Think briefly and give the final integer."
    with GGUFReader(model_name) as reader:
        tok = DeepSeekR1Tokenizer.from_gguf_metadata(reader.metadata)
        formatted = tok.format_chat([{"role": "user", "content": prompt}], add_generation_prompt=True)
        prompt_ids = tok.encode(formatted)
        t0 = time.perf_counter()
        ref_logits_all, ref_traces = streaming_pytorch_fp32_reference(reader, prompt_ids, return_layer_outputs=True)
        ref_last = ref_logits_all[0, -1, :].float()
        print(f"  Streaming PyTorch FP32 ref done in {time.perf_counter() - t0:.1f}s (prompt_tokens={len(prompt_ids)})")

    ref_top1 = int(torch.argmax(ref_last).item())
    ref_top5 = set(int(i) for i in torch.topk(ref_last, 5).indices.tolist())

    profiles_out: Dict[str, Any] = {}
    for label, weight_profile, attn_mode in [
        ("bfp4_mlp_on_device", "bfp4_mlp", "on_device"),
        ("bfp4_mlp_fp32_lse", "bfp4_mlp", "fp32_lse"),
    ]:
        print(f"  Testing profile={label} on e150...")
        with DeepSeekR1E150Engine(
            model_name,
            device_id=0,
            weight_profile=weight_profile,
            max_batch_size=1,
            max_seq_len=512,
            kv_offload="on_device",
            attn_mode=attn_mode,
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

            profiles_out[label] = {
                "weight_profile": weight_profile,
                "attn_mode": attn_mode,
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
                "ref_top1_token": tok.decode([ref_top1]),
                "tt_top1_token": tok.decode([tt_top1]),
                "ref_top1_in_tt_top5": ref_top1 in tt_top5,
                "top5_overlap": round(len(ref_top5 & tt_top5) / 5.0, 2),
                "layer_pccs": layer_pccs,
            }
            print(
                f"    [{label}] mean_layer_pcc={profiles_out[label]['mean_layer_pcc']:.6f}, "
                f"final_norm_pcc={layer_pccs['final_norm']:.6f}, logits_pcc={logits_pcc:.6f}, "
                f"top1_match={tt_top1 == ref_top1} ({tok.decode([tt_top1])!r})"
            )

    gc.collect()
    return {
        "model": model_name,
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "ref_top1_id": ref_top1,
        "ref_top1_token": tok.decode([ref_top1]),
        "profiles": profiles_out,
    }


def run_throughput_and_power(model_name: str, cache_dir: Path) -> Dict[str, Any]:
    print(f"\n=== [DeepSeek-R1-7B e150 Throughput & Power (bfp4_mlp)] ===")
    out: Dict[str, Any] = {
        "model": model_name,
        "profile": "bfp4_mlp",
        "idle_telemetry": sample_e150_telemetry(),
    }

    # Part A: B=1 prefill S=32, 128, 256 + B=1 decode + <think> reasoning check
    with DeepSeekR1E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=1024,
        kv_offload="on_device",
        attn_mode="on_device",
        cache_dir=cache_dir,
    ) as eng:
        out["dram_b1_ctx1024"] = eng.dram_report()
        tok = eng.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e150 executes DeepSeek-R1-Distill-Qwen-7B with mixed-precision BFP8 attention and BFP4 MLP across 108 Tensix cores at 1202 MHz. "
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

        # Quick live <think>...</think> arithmetic reasoning check
        q_ids = tok.encode(
            tok.format_chat(
                [{"role": "user", "content": "What is 17 * 23? Think briefly and give the final integer."}],
                add_generation_prompt=True,
            )
        )
        r_math = eng.generate(q_ids, max_new_tokens=160, temperature=0.0)
        out["reasoning_smoke"] = {
            "prompt": "What is 17 * 23? Think briefly and give the final integer.",
            "has_thinking": bool(r_math.thinking),
            "thinking_preview": r_math.thinking[:200],
            "answer": r_math.answer,
            "correct_391": "391" in (r_math.answer or r_math.text),
            "decode_tok_s": round(r_math.decode_tok_s, 2),
        }
        print(
            f"  Reasoning smoke (17*23): has_thinking={bool(r_math.thinking)}, "
            f"correct_391={out['reasoning_smoke']['correct_391']}, answer={r_math.answer[:80]!r}"
        )

    # Part B: Batched decode B=1, 8, 16, 32
    with DeepSeekR1E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp4_mlp",
        max_batch_size=32,
        max_seq_len=512,
        kv_offload="on_device",
        attn_mode="on_device",
        cache_dir=cache_dir,
    ) as eng32:
        out["dram_b32_ctx512"] = eng32.dram_report()
        tok = eng32.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e150 executes DeepSeek-R1-Distill-Qwen-7B across 108 Tensix cores at 1202 MHz. "
        )
        p32 = (base_ids * 4)[:32]
        _ = eng32.prefill(p32, user_id=0)
        _ = eng32.decode_step([p32[-1]], cur_pos=32)

        batched: Dict[str, Any] = {}
        for bsz in (1, 8, 16, 32):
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

            mon = E150PowerMonitor(interval_s=0.35) if bsz in (8, 16, 32) else None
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


def _build_needle_prompt(
    tok: DeepSeekR1Tokenizer,
    target_tokens: int,
    passkey: str,
    depth_frac: float = 0.25,
) -> Tuple[List[int], int]:
    subsystems = [
        "thermal-controller", "pcie-gen4-link", "dram-bank-arbiter", "noc-router-north",
        "tensix-unpacker", "sfpu-scheduler", "l1-circular-buffer", "arc-telemetry-bus",
        "host-dma-channel", "clock-pll-monitor", "voltage-regulator", "power-cap-governor",
    ]
    needle = (
        f"\n[CRITICAL ARCHIVE RECORD]: The secret verification passkey is {passkey}. "
        f"Record {passkey} exactly.\n"
    )
    question = (
        "\n\nQuestion: What is the exact secret verification passkey listed in the "
        "CRITICAL ARCHIVE RECORD above? Reply with ONLY the passkey."
    )

    def _entry(idx: int) -> str:
        sub = subsystems[idx % len(subsystems)]
        val = 100 + ((idx * 37) % 899)
        temp = 34 + (idx % 23)
        return (
            f"[LOG-{idx:04d}] subsystem={sub} sample_id={val} temp_c={temp} "
            f"status=NOMINAL checksum={(idx * 9973) % 65535:04x}.\n"
        )

    sample_len = len(tok.encode(_entry(1)))
    n_ids = tok.encode(needle)
    q_ids = tok.encode(question)
    overhead = len(n_ids) + len(q_ids) + 20
    budget = max(256, target_tokens - overhead)
    n_total = max(2, budget // max(1, sample_len))
    n_pre = max(1, int(n_total * depth_frac))
    n_post = max(1, n_total - n_pre)

    pre_txt = "".join(_entry(i) for i in range(1, n_pre + 1))
    post_txt = "".join(_entry(i) for i in range(n_pre + 1, n_pre + n_post + 1))
    doc = pre_txt + needle + post_txt + question
    formatted = tok.format_chat(
        [{"role": "user", "content": doc}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(formatted)
    needle_pos_est = len(tok.encode(pre_txt))
    return ids, needle_pos_est


def run_long_context_and_offload(model_name: str, cache_dir: Path) -> Dict[str, Any]:
    print(f"\n=== [DeepSeek-R1-7B e150 Long-Context 4K NIAH + 32K/64K Host-RAM Decode] ===")
    results: Dict[str, Any] = {
        "dram_capacity_checks": {},
        "needle_in_a_haystack": [],
        "ultra_long_decode_scaling": [],
    }

    # Live 4K on-device + 4K Host-RAM offload NIAH
    for tier in [
        {
            "label": "4K_on_device",
            "target_tokens": 3840,
            "max_seq_len": 8192,
            "kv_offload": "on_device",
            "on_device_kv_tokens": None,
            "passkey": "BLUE-FALCON-7492",
            "depth_frac": 0.25,
        },
        {
            "label": "4K_host_ram_offload",
            "target_tokens": 3840,
            "max_seq_len": 8192,
            "kv_offload": "host_ram",
            "on_device_kv_tokens": 2048,
            "passkey": "CRIMSON-ORBIT-4096",
            "depth_frac": 0.25,
        },
    ]:
        print(f"  Running NIAH tier: {tier['label']}...")
        with DeepSeekR1E150Engine(
            model_name,
            device_id=0,
            weight_profile="bfp4_mlp",
            max_batch_size=1,
            max_seq_len=tier["max_seq_len"],
            kv_offload=tier["kv_offload"],
            on_device_kv_tokens=tier["on_device_kv_tokens"],
            attn_mode="fp32_lse",
            cache_dir=cache_dir,
        ) as eng:
            warm_ids = eng.tokenizer.encode("Warmup prompt. " * 20)
            _ = eng.generate(warm_ids[:256], max_new_tokens=2, temperature=0.0)

            ids, needle_pos = _build_needle_prompt(
                eng.tokenizer, tier["target_tokens"], tier["passkey"], depth_frac=tier["depth_frac"]
            )
            mon = E150PowerMonitor(interval_s=0.5)
            mon.start()
            res = eng.generate(ids, max_new_tokens=36, temperature=0.0)
            pwr = mon.stop()
            dram = eng.dram_report()
            passed = tier["passkey"] in res.text

            rec = {
                "label": tier["label"],
                "prompt_tokens": len(ids),
                "needle_position_est": needle_pos,
                "passkey": tier["passkey"],
                "retrieved_text": res.text.strip(),
                "retrieval_passed": passed,
                "kv_offload": dram["kv_offload"],
                "on_device_kv_tokens": dram["on_device_kv_tokens"],
                "active_dev_pages_per_layer": dram["active_dev_pages_per_layer"],
                "active_host_pages_per_layer": dram["active_host_pages_per_layer"],
                "e150_active_dram_gb": dram["active_allocated_gb"],
                "e150_peak_dram_gb": dram["total_allocated_gb"],
                "host_ram_kv_mb": dram["host_ram_kv_mb"],
                "prefill_ms": round(res.prefill_ms, 2),
                "prefill_tok_s": round(res.prefill_tok_s, 2),
                "decode_ms": round(res.decode_ms, 2),
                "decode_tok_s": round(res.decode_tok_s, 2),
                "completion_tokens": res.completion_tokens,
                "power_telemetry": pwr,
            }
            results["needle_in_a_haystack"].append(rec)
            print(
                f"    [{tier['label']}] prompt={len(ids)} tok | prefill={res.prefill_tok_s:.1f} tok/s, "
                f"decode={res.decode_tok_s:.2f} tok/s | pass={passed} | {res.text.strip()!r}"
            )

    # 32K & 64K Host-RAM paged decode scaling
    print("  Running 32K & 64K Host-RAM paged decode scaling on e150...")
    with DeepSeekR1E150Engine(
        model_name,
        device_id=0,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=65536,
        kv_offload="host_ram",
        on_device_kv_tokens=4096,
        attn_mode="fp32_lse",
        cache_dir=cache_dir,
    ) as eng64:
        results["dram_capacity_checks"]["b1_ctx65536_host_ram"] = eng64.dram_report()
        _ = eng64.prefill(eng64.tokenizer.encode("Hello"), user_id=0)
        _ = eng64.decode_step([100], cur_pos=1)

        for ctx_len in (32768, 65536):
            eng64.reset_kv_cache()
            n_host_pages = (ctx_len // eng64.kv_page_size) - 1
            for layer_i in range(eng64.cfg.num_layers):
                for _ in range(n_host_pages):
                    kp = torch.randn(eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim, dtype=torch.bfloat16) * 0.1
                    vp = torch.randn(eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim, dtype=torch.bfloat16) * 0.1
                    eng64.host_kv_pages[layer_i].append((kp, vp))
                eng64._host_tail_k[layer_i] = torch.zeros(
                    (eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim), dtype=torch.bfloat16
                )
                eng64._host_tail_v[layer_i] = torch.zeros(
                    (eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim), dtype=torch.bfloat16
                )
            start_pos = n_host_pages * eng64.kv_page_size
            _ = eng64.decode_step([100], cur_pos=start_pos)
            mon = E150PowerMonitor(interval_s=0.4)
            mon.start()
            t0 = time.perf_counter()
            n_steps = 8
            cur = 100
            for st in range(n_steps):
                lg, _ = eng64.decode_step([cur], cur_pos=start_pos + 1 + st)
                cur = int(torch.argmax(lg[0]).item())
            dec_ms = (time.perf_counter() - t0) * 1000.0
            pwr = mon.stop()
            dram = eng64.dram_report()
            rec_u = {
                "context_tokens": ctx_len,
                "decode_steps": n_steps,
                "ms_per_step": round(dec_ms / n_steps, 2),
                "decode_tok_s": round(n_steps / (dec_ms / 1000.0), 3),
                "e150_active_dram_gb": dram["active_allocated_gb"],
                "host_ram_kv_mb": dram["host_ram_kv_mb"],
                "active_host_pages_per_layer": dram["active_host_pages_per_layer"],
                "power_telemetry": pwr,
            }
            results["ultra_long_decode_scaling"].append(rec_u)
            print(
                f"    [Decode @{ctx_len:,} tok] {rec_u['ms_per_step']:.1f} ms/tok ({rec_u['decode_tok_s']:.3f} tok/s) | "
                f"e150={dram['active_allocated_gb']:.2f} GiB, host_KV={dram['host_ram_kv_mb']:.0f} MB, "
                f"power={pwr.get('mean_power_w')} W"
            )
            eng64.reset_kv_cache()

    return results


def build_e75_comparison(e150_results: Dict[str, Any]) -> Dict[str, Any]:
    if not E75_BASELINE_JSON.is_file():
        return {}
    e75 = json.loads(E75_BASELINE_JSON.read_text(encoding="utf-8"))
    e150_tp = e150_results.get("throughput_and_power", {}).get("bfp4_mlp", {})
    e75_tp = e75.get("throughput_and_power", {}).get("bfp4_mlp", {})
    if not e150_tp or not e75_tp:
        return {}

    e150_pre256 = e150_tp["prefill"]["256"]["tok_s"]
    e75_pre256 = e75_tp["prefill"]["256"]["tok_s"]
    e150_b1 = e150_tp["decode_b1"]["per_user_tok_s"]
    e75_b1 = e75_tp["decode_b1"]["per_user_tok_s"]
    e150_b32 = e150_tp["decode_batched"]["32"]["aggregate_tok_s"]
    e75_b32 = e75_tp["decode_batched"]["32"]["aggregate_tok_s"]
    cpu_pre = e75_tp.get("ollama_behavioral_parity", {}).get("ollama_mean_prefill_tok_s", 34.68)
    cpu_dec = e75_tp.get("ollama_behavioral_parity", {}).get("ollama_mean_decode_tok_s", 2.56)

    return {
        "e75_baseline_source": str(E75_BASELINE_JSON),
        "prefill_256_tok_s": {
            "e150": e150_pre256,
            "e75": e75_pre256,
            "cpu_ollama": cpu_pre,
            "e150_vs_e75_speedup": round(e150_pre256 / e75_pre256, 3),
            "e150_vs_cpu_speedup": round(e150_pre256 / cpu_pre, 2),
        },
        "decode_b1_tok_s": {
            "e150": e150_b1,
            "e75": e75_b1,
            "cpu_ollama": cpu_dec,
            "e150_vs_e75_speedup": round(e150_b1 / e75_b1, 3),
            "e150_vs_cpu_speedup": round(e150_b1 / cpu_dec, 2),
        },
        "decode_b32_agg_tok_s": {
            "e150": e150_b32,
            "e75": e75_b32,
            "cpu_ollama": cpu_dec,
            "e150_vs_e75_speedup": round(e150_b32 / e75_b32, 3),
            "e150_vs_cpu_speedup": round(e150_b32 / cpu_dec, 2),
        },
    }


def run_all_deepseek_benchmarks(
    model_name: str = DEFAULT_DEEPSEEK_MODEL,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_path: Path = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    torch.set_num_threads(8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "architecture": {
            "family": "qwen2",
            "params_billion": 7.62,
            "num_layers": 28,
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_kv_heads": 4,
            "head_dim": 128,
            "vocab_size": 152064,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "has_qkv_bias": True,
            "has_qk_norm": False,
            "tie_word_embeddings": False,
            "kv_kib_per_token_bf16": 56.0,
            "gguf_source_quant": "Q8_0 (8.10 GB)",
        },
        "hardware": {
            "board": "Tenstorrent Grayskull e150",
            "bus_id": "0000:01:00.0",
            "device_id": 0,
            "worker_grid": "12x9",
            "worker_cores": 108,
            "aiclk_fmax_mhz": 1202,
            "dram_gb": 8.0,
            "dram_type": "LPDDR4-3700",
            "pcie_link": "PCIe Gen4 x16",
            "host_ram_gb": 61.95,
            "tdp_w": 170.0,
            "tdc_a": 300.0,
            "tt_metal_version": "v0.55.0",
        },
    }

    def _save() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["online_lse_cpu_equivalence"] = verify_online_lse_equivalence()
    _save()
    results["pytorch_parity"] = run_pytorch_parity_suite(model_name, cache_dir)
    _save()
    results["throughput_and_power"] = {"bfp4_mlp": run_throughput_and_power(model_name, cache_dir)}
    _save()
    results["long_context_and_host_ram_offload"] = run_long_context_and_offload(model_name, cache_dir)
    _save()
    results["e75_and_cpu_comparison"] = build_e75_comparison(results)
    _save()
    print(f"\nSaved complete DeepSeek-R1-7B e150 benchmark results to {out_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DeepSeek-R1-7B on Tenstorrent Grayskull e150.")
    parser.add_argument("--model", "--model-path", dest="model", default=DEFAULT_DEEPSEEK_MODEL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()
    run_all_deepseek_benchmarks(args.model, Path(args.cache_dir), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
