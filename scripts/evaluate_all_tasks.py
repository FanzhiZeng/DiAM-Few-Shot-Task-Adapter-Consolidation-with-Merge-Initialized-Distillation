#!/usr/bin/env python3
"""Evaluate an adapter on all (or selected) GLUE tasks and print a summary.

Wraps evaluate__05.py: dispatches one call per task, then aggregates results
into a macro-average table. No logic is duplicated from evaluate__05.py.

Usage — merged/distilled adapter (diam, dare, ties, simple_avg, …):
    uv run python scripts/evaluate_all_tasks.py \\
        --adapter-path outputs/diam/mdre_dp0.2_e0.1/adapter \\
        --method diam --exp-id mdre_dp0.2_e0.1

Usage — expert adapters (one adapter per task):
    uv run python scripts/evaluate_all_tasks.py \\
        --method expert --exp-id seed42

Usage — subset of tasks:
    uv run python scripts/evaluate_all_tasks.py \\
        --adapter-path outputs/diam/my_exp/adapter \\
        --method diam --exp-id my_exp \\
        --tasks cola rte sst2

For merged adapters the head is loaded from:
    <expert-root>/<task>/seed<expert-seed>/adapter
For expert adapters the adapter itself is loaded from the same path.

All other flags (--split, --k, --data-seed, --model-name, …) are forwarded
to evaluate__05.py unchanged.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASKS_DEFAULT = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2"]

TASK_MAIN_METRIC = {
    "cola": "matthews_correlation",
    "mnli": "accuracy",
    "mrpc": "combined_score",
    "qnli": "accuracy",
    "qqp": "combined_score",
    "rte": "accuracy",
    "sst2": "accuracy",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate an adapter on all GLUE tasks and print a summary.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Identity ──────────────────────────────────────────────────────────────
    p.add_argument("--method", required=True,
                   help="Method name, e.g. expert / diam / dare / ties.")
    p.add_argument("--exp-id", required=True,
                   help="Experiment identifier, e.g. seed42_k50.")

    # ── Adapter paths ─────────────────────────────────────────────────────────
    p.add_argument("--adapter-path", type=Path, default=None,
                   help="Shared adapter directory (for merged/distilled methods). "
                        "Omit for --method expert.")
    p.add_argument("--expert-root", type=Path, default=Path("outputs/experts"),
                   help="Root directory containing per-task expert adapters. "
                        "Used to derive per-task heads (and adapter paths for expert method).")
    p.add_argument("--expert-seed", type=int, default=42,
                   help="Seed used when training expert adapters.")

    # ── Task selection ────────────────────────────────────────────────────────
    p.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT,
                   choices=TASKS_DEFAULT, metavar="TASK",
                   help="Tasks to evaluate. Default: all 7.")

    # ── Pass-through args (forwarded to evaluate__05.py) ──────────────────────
    p.add_argument("--split", default="test")
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--output-root", type=Path, default=Path("outputs/eval"))
    p.add_argument("--model-name", default="bert-base-uncased")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--per-device-eval-batch-size", type=int, default=64)

    return p.parse_args()


def expert_adapter_path(expert_root: Path, task: str, expert_seed: int) -> Path:
    return expert_root / task / f"seed{expert_seed}" / "adapter"


def build_cmd(
    args: argparse.Namespace,
    task: str,
    adapter_path: Path,
    head_path: Path | None,
) -> list[str]:
    cmd = [
        sys.executable, str(Path(__file__).parent / "evaluate__05.py"),
        "--adapter-path", str(adapter_path),
        "--task", task,
        "--method", args.method,
        "--exp-id", args.exp_id,
        "--split", args.split,
        "--data-seed", str(args.data_seed),
        "--k", str(args.k),
        "--processed-root", str(args.processed_root),
        "--output-root", str(args.output_root),
        "--model-name", args.model_name,
        "--max-length", str(args.max_length),
        "--per-device-eval-batch-size", str(args.per_device_eval_batch_size),
    ]
    if head_path is not None:
        cmd += ["--head-path", str(head_path)]
    return cmd


def print_summary(
    results: dict[str, float | None],
    method: str,
    exp_id: str,
    split: str,
) -> None:
    print()
    print(f"{'─' * 52}")
    print(f"  {method}  |  {exp_id}  |  split={split}")
    print(f"{'─' * 52}")
    valid = []
    for task in TASKS_DEFAULT:
        metric = TASK_MAIN_METRIC[task]
        if task not in results:
            print(f"  {task:<6}  {'(skipped)':<25}  —")
        elif results[task] is not None:
            print(f"  {task:<6}  {metric:<25}  {results[task]:.4f}")
            valid.append(results[task])
        else:
            print(f"  {task:<6}  {'(failed)':<25}  —")
    print(f"{'─' * 52}")
    if valid:
        macro = sum(valid) / len(valid)
        print(f"  {'macro_avg':<32}  {macro:.4f}  (n={len(valid)}/7)")
    print(f"{'─' * 52}")
    print()


def main() -> None:
    args = parse_args()

    is_expert = args.method == "expert"

    if not is_expert and args.adapter_path is None:
        sys.exit(
            "error: --adapter-path is required for non-expert methods.\n"
            "       Use --method expert to evaluate per-task expert adapters."
        )

    results: dict[str, float | None] = {}

    for task in args.tasks:
        print(f"\n{'=' * 52}", flush=True)
        print(f"  Evaluating: {task}", flush=True)
        print(f"{'=' * 52}", flush=True)

        if is_expert:
            adapter_path = expert_adapter_path(args.expert_root, task, args.expert_seed)
            head_path = None
        else:
            adapter_path = args.adapter_path
            head_path = expert_adapter_path(args.expert_root, task, args.expert_seed)

        cmd = build_cmd(args, task, adapter_path, head_path)
        proc = subprocess.run(cmd)

        if proc.returncode != 0:
            print(f"[WARNING] evaluate__05.py failed for task={task} (exit {proc.returncode})")
            results[task] = None
            continue

        # Read the saved metrics to extract main_metric_value for summary.
        suffix = "" if args.split == "test" else f"_{args.split}"
        metrics_file = (
            args.output_root / args.method / task / args.exp_id / f"metrics{suffix}.json"
        )
        try:
            record = json.loads(metrics_file.read_text(encoding="utf-8"))
            results[task] = float(record["main_metric_value"])
        except Exception as e:
            print(f"[WARNING] Could not read metrics for {task}: {e}")
            results[task] = None

    print_summary(results, args.method, args.exp_id, args.split)


if __name__ == "__main__":
    main()
