#!/usr/bin/env python3
"""TIES-Merging adapter baseline.

Merges M expert adapters using Trim, Elect Sign & Merge (TIES).

Steps:
  1. Trim   – for each adapter, zero out parameters outside the top-density
              fraction by absolute magnitude.
  2. Elect  – for each parameter position, elect the sign whose total trimmed
              magnitude is larger (sign of the sum).
  3. Merge  – keep only parameters that agree with the elected sign; average
              over contributing adapters. Positions where no adapter
              contributes become 0.

Reference: Yadav et al., "TIES-Merging: Resolving Interference When Merging
Models", NeurIPS 2023.

Example:
    uv run python baselines/ties.py \\
        --expert-root outputs/experts \\
        --tasks cola mnli mrpc qnli qqp rte sst2 \\
        --expert-seed 42 \\
        --exp-id seed42_density0.2 \\
        --density 0.2

Evaluate afterwards (per task):
    for TASK in cola mnli mrpc qnli qqp rte sst2; do
      uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/merged/ties/seed42_density0.2/adapter \\
        --head-path    outputs/experts/${TASK}/seed42/adapter \\
        --task ${TASK} --method ties --exp-id seed42_density0.2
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
    parser = argparse.ArgumentParser(description="Merge expert adapters via TIES-Merging.")
    parser.add_argument("--expert-root", type=Path, default=Path("outputs/experts"))
    parser.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT)
    parser.add_argument("--expert-seed", type=int, default=42)
    parser.add_argument("--exp-id", required=True,
                        help="Output experiment identifier, e.g. seed42_density0.2.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/merged"))
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--density", type=float, default=0.2,
                        help="Fraction of parameters to keep per adapter (top by magnitude).")
    return parser.parse_args()


def _trim(v: torch.Tensor, density: float) -> torch.Tensor:
    """Zero out parameters outside the top-density fraction by absolute value."""
    if v.numel() == 0:
        return v.clone()
    threshold = v.abs().flatten().quantile(1.0 - density)
    return v * (v.abs() >= threshold).to(v.dtype)


def ties_merge(
    state_dicts: list[dict[str, torch.Tensor]],
    density: float = 0.2,
) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        v0 = state_dicts[0][key]
        if not v0.dtype.is_floating_point:
            merged[key] = v0.clone()
            continue

        # Step 1: Trim each adapter independently.
        trimmed = torch.stack([_trim(sd[key], density) for sd in state_dicts])  # (M, ...)

        # Step 2: Elect sign — sign of the sum of all trimmed deltas.
        # Ties (sum == 0) default to +1.
        sign_sum = trimmed.sum(dim=0)
        elected = sign_sum.sign()
        elected = torch.where(elected == 0, torch.ones_like(elected), elected)

        # Step 3: Keep parameters that are non-zero after trimming AND agree
        # with the elected sign; average over contributors.
        agree = (trimmed.sign() == elected.unsqueeze(0)) & (trimmed != 0)  # (M, ...)
        sum_vals = (trimmed * agree.to(trimmed.dtype)).sum(dim=0)
        count = agree.float().sum(dim=0).clamp(min=1.0)
        merged[key] = sum_vals / count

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

    merged = ties_merge(state_dicts, density=args.density)
    print(f"Merged via TIES (density={args.density}).")

    output_adapter_path = args.output_root / "ties" / args.exp_id / "adapter"
    source_config_path = args.expert_root / args.tasks[0] / f"seed{args.expert_seed}" / "adapter"
    save_merged_adapter(merged, source_config_path, output_adapter_path, adapter_name="merged")

    config = {
        "method": "ties",
        "exp_id": args.exp_id,
        "tasks": args.tasks,
        "expert_seed": args.expert_seed,
        "expert_paths": expert_paths,
        "model_name": args.model_name,
        "hyperparams": {"density": args.density},
    }
    config_path = output_adapter_path.parent / "config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Saved to: {output_adapter_path}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
