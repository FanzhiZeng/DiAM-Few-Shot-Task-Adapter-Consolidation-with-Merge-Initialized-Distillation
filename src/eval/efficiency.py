"""What a method costs (the efficiency table, docs/experiments.md): what it stores and how
long a forward pass takes.

A method stores one adapter per distinct slot its tasks read (7 for Experts and Fewshot, 1
for a shared adapter) and the 7 task heads; parameters are counted from the model, and
bytes at fp32. A forward pass is timed with CUDA events after warm-up, on a batch already
on the GPU, under the slot the batch's task reads.

Three things the measurement has to work around. A model the caller has dropped can still
hold its CUDA memory through a reference cycle (the HF Trainer's) until the garbage collector
runs, which a method that does not train may never trigger, so a peak starts after a
collection, and leaves out what was live before it (``reset_peak``). At batch 1 a pass is
bound by the host launching kernels and an occasional host stall doubles one pass, so each
pass is timed on its own and the median kept. And the GPU slows as it warms up, by more than
the methods could differ, so the methods are timed in rounds, each round every method in
turn (``interleaved_ms``).
"""

from __future__ import annotations

import gc
from collections import defaultdict

import numpy as np
import torch

from src.modeling.encoder import EncoderClassifier

FP32_BYTES = 4
MB = 2 ** 20


def stored(model: EncoderClassifier, slots: dict[str, str]) -> dict[str, int]:
    """``{"adapters", "adapter_params", "head_params"}`` of the method whose task t reads
    ``slots[t]``."""
    names = sorted(set(slots.values()))
    return {"adapters": len(names),
            "adapter_params": sum(v.numel() for n in names for v in model.slots.get(n).values()),
            "head_params": sum(p.numel() for t in slots for p in model.heads[t].parameters())}


def megabytes(params: int) -> float:
    return params * FP32_BYTES / MB


def reset_peak() -> int:
    """Start a peak-memory measurement; returns the bytes still reachable, for ``peak_mb``
    to leave out."""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def peak_mb(base: int = 0) -> float:
    """Peak CUDA memory allocated since ``reset_peak``, less ``base`` bytes, MB."""
    return (torch.cuda.max_memory_allocated() - base) / MB


@torch.inference_mode()
def forward_ms(model: EncoderClassifier, slots: dict[str, str], batches: dict[str, dict],
               repeats: int, warmup: int) -> dict[str, float]:
    """Median milliseconds of one forward pass of ``batches[t]`` under ``slots[t]``, per task."""
    was_training = model.training
    model.eval()
    out = {}
    for t, batch in batches.items():
        batch = {k: v.to(model.device) for k, v in batch.items()}
        model.slots.activate(slots[t])
        for _ in range(warmup):
            model(batch)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(repeats)]
        torch.cuda.synchronize()
        for start, end in events:
            start.record()
            model(batch)
            end.record()
        torch.cuda.synchronize()
        out[t] = float(np.median([start.elapsed_time(end) for start, end in events]))
    model.train(was_training)
    return out


def interleaved_ms(models: dict[str, EncoderClassifier], slots: dict[str, dict[str, str]],
                   batches: dict[str, dict], rounds: int, repeats: int,
                   warmup: int) -> list[dict]:
    """Rows ``{method, round, task, ms}`` of ``forward_ms``: in each round every method in
    turn, the order starting one method later each round."""
    names, rows = list(models), []
    for r in range(rounds):
        for m in names[r % len(names):] + names[:r % len(names)]:
            rows += [{"method": m, "round": r, "task": t, "ms": v}
                     for t, v in forward_ms(models[m], slots[m], batches, repeats, warmup).items()]
    return rows


def _forward(latency: list[dict], method: str, batch: int) -> float:
    """The mean over the tasks of each task's median over the rounds."""
    per_task = defaultdict(list)
    for x in latency:
        if x["method"] == method and x["batch"] == batch:
            per_task[x["task"]].append(x["ms"])
    return float(np.mean([np.median(v) for v in per_task.values()]))


def table(costs: list[dict], latency: list[dict], display: dict[str, str],
          batches: tuple[int, ...]) -> str:
    """The README's Results from the rows of costs.csv and latency.csv; forward times are
    ``_forward``'s."""
    lines = ["| Method | Adapters | Adapter params | Head params | Storage (MB) | "
             + " | ".join(f"Forward, batch {b} (ms)" for b in batches)
             + f" | Inference peak, batch {batches[-1]} (MB) | Prepare (s) | Prepare peak (MB) |",
             "|---" * (8 + len(batches)) + "|"]
    for r in costs:
        ms = [_forward(latency, r["method"], b) for b in batches]
        lines.append(f"| {display[r['method']]} | {r['adapters']} | {r['adapter_params']:,} | "
                     f"{r['head_params']:,} | "
                     f"{megabytes(r['adapter_params'] + r['head_params']):.2f} | "
                     + " | ".join(f"{v:.2f}" for v in ms)
                     + f" | {r[f'infer_peak_mb_b{batches[-1]}']:.0f} | {r['prepare_s']:.0f} | "
                     f"{r['prepare_peak_mb']:.0f} |")
    return "\n".join(lines + [""])
