#!/usr/bin/env python3
"""DiAM training entry point.

Lightweight CLI wrapper: parses arguments, constructs DiAMConfig, and
delegates all logic to src.diam.pipeline.run_diam().

Example — smoke test (5 steps):
    uv run python scripts/train_diam.py --exp-id smoke_check --max-steps 5 --bf16

Example — full run with defaults:
    uv run python scripts/train_diam.py --exp-id seed42_k50 --bf16

Example — hyperparameter sweep:
    uv run python scripts/train_diam.py \\
        --exp-id seed42_k50_tau0.5_lam2.0 \\
        --temperature 0.5 --lambda-sft 2.0 --bf16

Evaluate afterwards (per task):
    for TASK in cola mnli mrpc qnli qqp rte sst2; do
      uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/diam/seed42_k50/adapter \\
        --head-path    outputs/experts/${TASK}/seed42/adapter \\
        --task ${TASK} --method diam --exp-id seed42_k50
    done
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.diam.config import DiAMConfig, TASKS_DEFAULT
from src.diam.pipeline import run_diam


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train DiAM student adapter via multi-teacher distillation."
    )

    # ── Experiment identity ────────────────────────────────────────────────
    p.add_argument("--exp-id", required=True,
                   help="Output experiment identifier, e.g. seed42_k50.")

    # ── Paths ──────────────────────────────────────────────────────────────
    p.add_argument("--expert-root", type=Path, default=Path("outputs/experts"))
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--output-root", type=Path, default=Path("outputs/diam"))

    # ── Tasks ──────────────────────────────────────────────────────────────
    p.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT)

    # ── Model ──────────────────────────────────────────────────────────────
    p.add_argument("--model-name", default="bert-base-uncased")
    p.add_argument("--adapter-config", default="seq_bn")

    # ── Seeds ──────────────────────────────────────────────────────────────
    p.add_argument("--expert-seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)

    # ── Data ───────────────────────────────────────────────────────────────
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--max-length", type=int, default=256)

    # ── DiAM-specific hyperparams ──────────────────────────────────────────
    p.add_argument("--init-method", default="mdre",
                   choices=[
                       "dare_ties", "dare", "ties", "mdre", "random",
                       "mdre_no_magnitude_drop", "mdre_no_rescale", "mdre_no_elect",
                   ],
                   help="Student adapter initialisation method (default mdre).")
    p.add_argument("--dare-drop-rate", type=float, default=0.9,
                   help="DARE drop rate for student initialisation (default 0.9).")
    p.add_argument("--ties-density", type=float, default=0.2,
                   help="TIES density for student initialisation (default 0.2).")
    p.add_argument("--mdre-base-drop-rate", type=float, default=0.3,
                   help="MDRE base drop probability ΔP (default 0.3).")
    p.add_argument("--mdre-epsilon", type=float, default=0.15,
                   help="MDRE magnitude sensitivity ε (default 0.15). Needs ΔP ± ε ∈ [0, 1).")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Softmax temperature τ for teacher confidence weights.")
    p.add_argument("--lambda-kd", type=float, default=1.0,
                   help="Weight for KD loss. Set to 0 for w/o KD ablation (pure SFT).")
    p.add_argument("--lambda-sft", type=float, default=1.0,
                   help="Weight for SFT loss. Set to 0 for w/o SFT ablation (pure KD).")
    p.add_argument("--teacher-weight-mode", default="confidence",
                   choices=["confidence", "uniform", "top1"],
                   help="Teacher hidden-state fusion strategy: "
                        "confidence (per-sample softmax, default), "
                        "uniform (equal 1/M), "
                        "top1 (task-matched expert only).")

    # ── Training ───────────────────────────────────────────────────────────
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-train-epochs", type=float, default=30.0)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--per-device-train-batch-size", type=int, default=32)
    p.add_argument("--per-device-eval-batch-size", type=int, default=64)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--bf16", action="store_true")

    # ── Debug ──────────────────────────────────────────────────────────────
    p.add_argument("--max-steps", type=int, default=-1,
                   help="Override num-train-epochs. Use 5 for smoke testing.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    config = DiAMConfig(
        exp_id=args.exp_id,
        expert_root=args.expert_root,
        processed_root=args.processed_root,
        output_root=args.output_root,
        tasks=args.tasks,
        model_name=args.model_name,
        adapter_config=args.adapter_config,
        expert_seed=args.expert_seed,
        data_seed=args.data_seed,
        seed=args.seed,
        k=args.k,
        max_length=args.max_length,
        init_method=args.init_method,
        dare_drop_rate=args.dare_drop_rate,
        ties_density=args.ties_density,
        mdre_base_drop_rate=args.mdre_base_drop_rate,
        mdre_epsilon=args.mdre_epsilon,
        temperature=args.temperature,
        lambda_kd=args.lambda_kd,
        lambda_sft=args.lambda_sft,
        teacher_weight_mode=args.teacher_weight_mode,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        logging_steps=args.logging_steps,
        bf16=args.bf16,
        max_steps=args.max_steps,
    )

    run_diam(config)


if __name__ == "__main__":
    main()
