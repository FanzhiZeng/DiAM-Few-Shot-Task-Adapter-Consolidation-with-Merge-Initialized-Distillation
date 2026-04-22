#!/usr/bin/env python3
"""DARE adapter merging baseline.

Merges M expert adapters using Drop And REscale (DARE), followed by simple
averaging.

Steps (per adapter):
  1. Drop    – randomly zero out parameters with probability drop_rate.
  2. Rescale – multiply remaining parameters by 1 / (1 - drop_rate) to
               preserve the expected magnitude.
Then average all rescaled adapters element-wise.

Reference: Yu et al., "Language Models are Super Mario: Absorbing Abilities
from Homologous Models as a Free Lunch", ICML 2024.

Example:
    uv run python baselines/dare.py \\
        --expert-root outputs/experts \\
        --tasks cola mnli mrpc qnli qqp rte sst2 \\
        --expert-seed 42 \\
        --exp-id seed42_drop0.9 \\
        --drop-rate 0.9 \\
        --seed 42

Evaluate afterwards (per task):
    for TASK in cola mnli mrpc qnli qqp rte sst2; do
      uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/merged/dare/seed42_drop0.9/adapter \\
        --head-path    outputs/experts/${TASK}/seed42/adapter \\
        --task ${TASK} --method dare --exp-id seed42_drop0.9
    done
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.adapter_utils import load_adapter_state_dict, save_merged_adapter


TASKS_DEFAULT = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge expert adapters via DARE.")
    parser.add_argument("--expert-root", type=Path, default=Path("outputs/experts"))
    parser.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT)
    parser.add_argument("--expert-seed", type=int, default=42)
    parser.add_argument("--exp-id", required=True,
                        help="Output experiment identifier, e.g. seed42_drop0.9.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/merged"))
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--drop-rate", type=float, default=0.9,
                        help="Fraction of parameters to drop per adapter.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the drop masks.")
    return parser.parse_args()


def dare_merge(
    state_dicts: list[dict[str, torch.Tensor]],
    drop_rate: float = 0.9,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)

    processed: list[dict[str, torch.Tensor]] = []
    for sd in state_dicts:
        proc: dict[str, torch.Tensor] = {}
        for key, v in sd.items():
            if v.dtype.is_floating_point:
                mask = torch.bernoulli(
                    torch.full(v.shape, 1.0 - drop_rate), generator=generator
                )
                proc[key] = v * mask / (1.0 - drop_rate)
            else:
                proc[key] = v.clone()
        processed.append(proc)

    # Simple average over all rescaled adapters.
    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        tensors = [p[key] for p in processed]
        if tensors[0].dtype.is_floating_point:
            merged[key] = torch.stack(tensors).mean(dim=0)
        else:
            merged[key] = tensors[0].clone()
    return merged


def main() -> None:
    args = parse_args()

    state_dicts = []
    expert_paths = []
    for task in args.tasks:
        adapter_path = args.expert_root / task / f"seed{args.expert_seed}" / "adapter"
        state_dicts.append(load_adapter_state_dict(adapter_path, task_name=task))
        expert_paths.append(str(adapter_path))
    print(f"Loaded {len(state_dicts)} expert adapters: {args.tasks}")

    merged = dare_merge(state_dicts, drop_rate=args.drop_rate, seed=args.seed)
    print(f"Merged via DARE (drop_rate={args.drop_rate}, seed={args.seed}).")

    output_adapter_path = args.output_root / "dare" / args.exp_id / "adapter"
    source_config_path = args.expert_root / args.tasks[0] / f"seed{args.expert_seed}" / "adapter"
    save_merged_adapter(merged, source_config_path, output_adapter_path, adapter_name="merged")

    config = {
        "method": "dare",
        "exp_id": args.exp_id,
        "tasks": args.tasks,
        "expert_seed": args.expert_seed,
        "expert_paths": expert_paths,
        "model_name": args.model_name,
        "hyperparams": {"drop_rate": args.drop_rate, "seed": args.seed},
    }
    config_path = output_adapter_path.parent / "config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Saved to: {output_adapter_path}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
