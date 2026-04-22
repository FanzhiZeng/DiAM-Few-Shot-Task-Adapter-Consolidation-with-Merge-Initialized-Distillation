"""DiAM training pipeline: orchestrates all phases end-to-end.

Usage:
    from src.diam.config import DiAMConfig
    from src.diam.pipeline import run_diam

    config = DiAMConfig(exp_id="seed42_k50", bf16=True)
    run_diam(config)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.adapter_utils import load_adapter_state_dict, save_merged_adapter
from src.diam.callback import DiAMBestEpochCallback
from src.diam.config import DiAMConfig
from src.diam.data import DiAMDataCollator, build_datasets
from src.diam.init import (
    dare_init,
    dare_ties_init,
    mdre_init,
    mdre_no_magnitude_drop_init,
    mdre_no_rescale_init,
    mdre_no_elect_init,
    ties_merge,
)
from src.diam.model import build_model
from src.diam.precompute import precompute_confidence_weights
from src.diam.trainer import DiAMTrainer


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def run_diam(config: DiAMConfig) -> None:
    """Run the full DiAM training pipeline.

    Phases:
        0. DARE-TIES initialisation of student adapter
        1. Offline confidence weight precomputation
        2. Multi-teacher distillation training

    Args:
        config: DiAMConfig with all hyperparameters and paths.
    """
    set_seed(config.seed)

    # ── Output directories ────────────────────────────────────────────────────
    run_dir = config.output_root / config.exp_id
    adapter_dir = run_dir / "adapter"
    init_adapter_dir = run_dir / "init_adapter"
    trainer_dir = run_dir / "trainer"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Building datasets...")
    train_dataset, train_datasets_per_task, val_datasets = build_datasets(
        tasks=config.tasks,
        processed_root=config.processed_root,
        data_seed=config.data_seed,
        k=config.k,
        tokenizer=tokenizer,
        max_length=config.max_length,
        shuffle_seed=config.seed,
    )
    print(
        f"Train: {len(train_dataset)} samples "
        f"({len(config.tasks)} tasks × {config.k})"
    )

    # ── Phase 0: Student adapter initialisation ───────────────────────────────
    print(f"Computing {config.init_method} initialisation...")
    expert_state_dicts = []
    for task in config.tasks:
        path = config.expert_root / task / f"seed{config.expert_seed}" / "adapter"
        expert_state_dicts.append(load_adapter_state_dict(path, task_name=task))

    if config.init_method == "dare_ties":
        merged_state = dare_ties_init(
            expert_state_dicts,
            drop_rate=config.dare_drop_rate,
            dare_seed=config.seed,
            density=config.ties_density,
        )
    elif config.init_method == "dare":
        merged_state = dare_init(
            expert_state_dicts,
            drop_rate=config.dare_drop_rate,
            dare_seed=config.seed,
        )
    elif config.init_method == "ties":
        merged_state = ties_merge(
            expert_state_dicts,
            density=config.ties_density,
        )
    elif config.init_method == "mdre":
        merged_state = mdre_init(
            expert_state_dicts,
            base_drop_rate=config.mdre_base_drop_rate,
            epsilon=config.mdre_epsilon,
            mdre_seed=config.seed,
        )
    elif config.init_method == "mdre_no_magnitude_drop":
        merged_state = mdre_no_magnitude_drop_init(
            expert_state_dicts,
            base_drop_rate=config.mdre_base_drop_rate,
            mdre_seed=config.seed,
        )
    elif config.init_method == "mdre_no_rescale":
        merged_state = mdre_no_rescale_init(
            expert_state_dicts,
            base_drop_rate=config.mdre_base_drop_rate,
            epsilon=config.mdre_epsilon,
            mdre_seed=config.seed,
        )
    elif config.init_method == "mdre_no_elect":
        merged_state = mdre_no_elect_init(
            expert_state_dicts,
            base_drop_rate=config.mdre_base_drop_rate,
            epsilon=config.mdre_epsilon,
            mdre_seed=config.seed,
        )
    elif config.init_method == "random":
        merged_state = None  # skip init; student adapter keeps default random weights
    else:
        raise ValueError(f"Unknown init_method: {config.init_method!r}")

    # Save init adapter for reproducibility / debug (skip for random init)
    source_config_path = (
        config.expert_root / config.tasks[0] / f"seed{config.expert_seed}" / "adapter"
    )
    if merged_state is not None:
        save_merged_adapter(
            merged_state, source_config_path, init_adapter_dir, adapter_name="student"
        )
        print(f"Init adapter saved to: {init_adapter_dir}")
    else:
        print("Random init: skipping merged state save.")

    # ── Build model ───────────────────────────────────────────────────────────
    print("Building model...")
    model = build_model(
        model_name=config.model_name,
        tasks=config.tasks,
        expert_root=config.expert_root,
        expert_seed=config.expert_seed,
        adapter_config=config.adapter_config,
        merged_student_state=merged_state,  # None → random init
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # ── Phase 1: Build teacher confidence weights ─────────────────────────────
    print("Computing teacher weights...")
    M = len(config.tasks)

    if config.teacher_weight_mode == "confidence":
        confidence_weights = precompute_confidence_weights(
            model=model,
            tasks=config.tasks,
            train_datasets_per_task=train_datasets_per_task,
            temperature=config.temperature,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            tokenizer=tokenizer,
            device=device,
        )
    elif config.teacher_weight_mode == "uniform":
        confidence_weights = {
            task: torch.full((len(train_datasets_per_task[task]), M), 1.0 / M)
            for task in config.tasks
        }
        print(f"  Uniform weights: 1/{M} = {1.0 / M:.4f} per teacher")
    elif config.teacher_weight_mode == "top1":
        confidence_weights = {}
        for i, task in enumerate(config.tasks):
            N_i = len(train_datasets_per_task[task])
            w = torch.zeros(N_i, M)
            w[:, i] = 1.0
            confidence_weights[task] = w
        print("  Top-1 weights: each task uses only its own expert")
    else:
        raise ValueError(f"Unknown teacher_weight_mode: {config.teacher_weight_mode!r}")

    torch.save(
        {
            "tasks": config.tasks,
            "temperature": config.temperature,
            "teacher_weight_mode": config.teacher_weight_mode,
            "weights": confidence_weights,
        },
        run_dir / "confidence_weights.pt",
    )
    print("Confidence weights saved.")

    # ── Phase 2: Distillation training ────────────────────────────────────────
    callback = DiAMBestEpochCallback(
        tasks=config.tasks,
        val_datasets=val_datasets,
        tokenizer=tokenizer,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
    )

    training_args = TrainingArguments(
        output_dir=str(trainer_dir),
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        eval_strategy="no",
        save_strategy="no",
        max_steps=config.max_steps,
        bf16=config.bf16,
        report_to=[],
        # task_id and sample_idx are not BERT input fields; must not be stripped.
        remove_unused_columns=False,
        seed=config.seed,
    )

    trainer = DiAMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=DiAMDataCollator(tokenizer),
        callbacks=[callback],
    )
    trainer.tasks = config.tasks
    trainer.confidence_weights = confidence_weights
    trainer.lambda_kd = config.lambda_kd
    trainer.lambda_sft = config.lambda_sft

    print("Training...")
    trainer.train()

    # ── Save outputs ──────────────────────────────────────────────────────────
    model.save_adapter(str(adapter_dir), "student", with_head=False)
    tokenizer.save_pretrained(run_dir / "tokenizer")

    config_dict = {
        "method": "diam",
        "exp_id": config.exp_id,
        "tasks": config.tasks,
        "expert_seed": config.expert_seed,
        "data_seed": config.data_seed,
        "k": config.k,
        "model_name": config.model_name,
        "adapter_config": config.adapter_config,
        "init_method": config.init_method,
        "dare_drop_rate": config.dare_drop_rate,
        "ties_density": config.ties_density,
        "mdre_base_drop_rate": config.mdre_base_drop_rate,
        "mdre_epsilon": config.mdre_epsilon,
        "temperature": config.temperature,
        "teacher_weight_mode": config.teacher_weight_mode,
        "lambda_kd": config.lambda_kd,
        "lambda_sft": config.lambda_sft,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "warmup_ratio": config.warmup_ratio,
        "seed": config.seed,
        "bf16": config.bf16,
    }
    (run_dir / "config.json").write_text(
        json.dumps(config_dict, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    best_record = (
        max(callback.epoch_records, key=lambda r: r["macro_avg"])
        if callback.epoch_records
        else {}
    )
    metrics_out = {
        "best_epoch": best_record.get("epoch"),
        "best_val_macro_avg": best_record.get("macro_avg"),
        "epochs": _to_jsonable(callback.epoch_records),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved to: {run_dir}")
    if best_record:
        print(
            f"Best epoch: {best_record['epoch']}  "
            f"val macro_avg: {best_record['macro_avg']:.4f}"
        )
    print(json.dumps(config_dict, ensure_ascii=False, indent=2))
