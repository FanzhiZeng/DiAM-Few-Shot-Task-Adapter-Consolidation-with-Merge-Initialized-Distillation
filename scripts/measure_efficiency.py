#!/usr/bin/env python3
"""Efficiency measurement script for DiAM paper.

Measures:
  1. Merge time for parameter-based methods (Simple Avg, DARE, TIES, MDRE)
  2. Adapter parameter count (student vs expert)
  3. Inference latency (all methods share the same adapter architecture)
  4. Peak GPU memory during inference

Usage:
    uv run python scripts/measure_efficiency.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.adapter_utils import load_adapter_state_dict
from src.diam.init import dare_init, ties_merge, mdre_init

EXPERT_ROOT = Path("outputs/experts")
TASKS = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2"]
EXPERT_SEED = 42
N_REPEAT = 10  # repeats for timing stability


def load_experts() -> list[dict[str, torch.Tensor]]:
    state_dicts = []
    for task in TASKS:
        path = EXPERT_ROOT / task / f"seed{EXPERT_SEED}" / "adapter"
        state_dicts.append(load_adapter_state_dict(path, task_name=task))
    return state_dicts


def simple_average(state_dicts: list[dict]) -> dict:
    merged = {}
    for key in state_dicts[0]:
        merged[key] = torch.stack([sd[key].float() for sd in state_dicts]).mean(0)
    return merged


def measure_merge_time(fn, *args, n=N_REPEAT) -> float:
    """Return mean wall time in seconds over n repeats."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times)


def count_adapter_params(state_dict: dict) -> int:
    return sum(v.numel() for v in state_dict.values())


def measure_inference(model, tokenizer, device, n=50) -> tuple[float, float]:
    """Return (mean_latency_ms, peak_gpu_mb) over n forward passes."""
    from transformers import AutoTokenizer
    import adapters

    model.eval()
    model.set_active_adapters(TASKS[0])

    dummy = tokenizer(
        "The quick brown fox jumps over the lazy dog.",
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding="max_length",
    )
    dummy = {k: v.to(device) for k, v in dummy.items()}

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            model(**dummy)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    latencies = []
    with torch.no_grad():
        for _ in range(n):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(**dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    peak_mb = 0.0
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    return sum(latencies) / len(latencies), peak_mb


def main():
    print("=" * 60)
    print("DiAM Efficiency Analysis")
    print("=" * 60)

    # ── Load experts ─────────────────────────────────────────────
    print("\nLoading expert adapters...")
    state_dicts = load_experts()
    n_params = count_adapter_params(state_dicts[0])
    print(f"  Single expert adapter params: {n_params:,}")
    print(f"  Total expert params (×{len(TASKS)}): {n_params * len(TASKS):,}")

    # ── Merge time ───────────────────────────────────────────────
    print(f"\n--- Merge Time (mean over {N_REPEAT} runs) ---")

    t = measure_merge_time(simple_average, state_dicts)
    print(f"  Simple Average : {t*1000:.1f} ms")

    t = measure_merge_time(dare_init, state_dicts, 0.9, 42)
    print(f"  DARE (drop=0.9): {t*1000:.1f} ms")

    t = measure_merge_time(ties_merge, state_dicts, 0.2)
    print(f"  TIES (d=0.2)   : {t*1000:.1f} ms")

    t = measure_merge_time(mdre_init, state_dicts, 0.3, 0.15, 42)
    print(f"  MDRE (ΔP=0.3)  : {t*1000:.1f} ms")

    # ── Parameter count of merged/student adapter ─────────────────
    merged = mdre_init(state_dicts, 0.3, 0.15, 42)
    n_merged = count_adapter_params(merged)
    print(f"\n--- Parameter Count ---")
    print(f"  Student adapter (post-merge/training): {n_merged:,}")
    print(f"  Expert adapter (single task)          : {n_params:,}")
    assert n_merged == n_params, "Merged adapter should have same param count as expert"

    # ── Inference latency & GPU memory ───────────────────────────
    print("\n--- Inference Latency & GPU Memory (single adapter, bs=1, seq=128) ---")
    try:
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        model = AutoAdapterModel.from_pretrained("bert-base-uncased")

        # Load one expert adapter for inference benchmark
        from src.diam.model import build_model
        from src.adapter_utils import load_adapter_state_dict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")

        model = build_model(
            model_name="bert-base-uncased",
            tasks=TASKS,
            expert_root=EXPERT_ROOT,
            expert_seed=EXPERT_SEED,
            adapter_config="seq_bn",
            merged_student_state=merged,
        )
        model.to(device)

        # Count total model params
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total model params    : {total_params:,}")
        print(f"  Trainable params      : {trainable_params:,}")
        print(f"  Backbone frozen params: {total_params - trainable_params:,}")

        lat, peak_mb = measure_inference(model, tokenizer, device)
        print(f"  Inference latency     : {lat:.2f} ms/sample")
        if peak_mb > 0:
            print(f"  Peak GPU memory (inf) : {peak_mb:.1f} MB")

        # Training memory: estimate from CUDA peak during a forward+backward
        if device.type == "cuda":
            model.train()
            model.set_active_adapters("student")
            model.active_head = TASKS[0]
            dummy = tokenizer(
                "The quick brown fox jumps over the lazy dog.",
                return_tensors="pt", max_length=128, truncation=True, padding="max_length"
            )
            dummy = {k: v.repeat(32, 1).to(device) for k, v in dummy.items()}

            torch.cuda.reset_peak_memory_stats(device)
            out = model(**dummy, output_hidden_states=True)
            loss = out.logits.mean()
            loss.backward()
            train_peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            print(f"  Peak GPU memory (train, bs=32): {train_peak_mb:.1f} MB")

    except Exception as e:
        print(f"  [inference benchmark skipped: {e}]")

    print("\nDone.")


if __name__ == "__main__":
    main()
