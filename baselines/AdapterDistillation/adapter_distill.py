#!/usr/bin/env python3
"""AdapterDistillation baseline — Stage 2 training.

Implements an adapted two-stage distillation baseline for static multi-task
few-shot adapter merging.  Stage 1 is reused from an existing MTL checkpoint;
this script trains Stage 2 only.

Stage 2 overview:
  - 8 frozen teachers: 7 expert adapters + 1 stage-1 (MTL) adapter copy
  - 1 trainable student adapter initialised from stage-1 weights
  - Per-batch: teacher [CLS] hidden states → FusionModule (Q/K/V attention)
    → fused target; student trained via L_kd (MSE) + L_sft (CE)
  - At inference: only student adapter is kept; FusionModule is discarded

Example — smoke test:
    uv run python baselines/AdapterDistillation/adapter_distill.py \\
        --exp-id smoke \\
        --stage1-adapter-path outputs/mtl/seed42_k50/adapter \\
        --max-steps 5 --bf16

Example — single-seed pilot:
    uv run python baselines/AdapterDistillation/adapter_distill.py \\
        --exp-id seed42_k50 \\
        --stage1-adapter-path outputs/mtl/seed42_k50/adapter \\
        --k 50 --seed 42 --bf16

Evaluate afterwards:
    uv run python scripts/evaluate_all_tasks.py \\
        --adapter-path outputs/adapter_distill/seed42_k50/adapter \\
        --method adapter_distill --exp-id seed42_k50
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from adapters import AdapterTrainer, AutoAdapterModel
from datasets import Dataset, concatenate_datasets, load_from_disk
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.metrics import TASK_MAIN_METRIC, compute_metrics
from baselines.AdapterDistillation.adapter_distill_model import FusionModule, build_model


TASKS_DEFAULT = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2"]

TASK_FIELDS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AdapterDistillation Stage-2 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--exp-id", required=True,
                   help="Output experiment identifier, e.g. seed42_k50.")
    p.add_argument("--stage1-adapter-path", type=Path, required=True,
                   help="Path to stage-1 (MTL) adapter dir, e.g. outputs/mtl/seed42_k50/adapter.")

    p.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT)
    p.add_argument("--expert-root", type=Path, default=Path("outputs/experts"))
    p.add_argument("--expert-seed", type=int, default=42)
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--output-root", type=Path, default=Path("outputs/adapter_distill"))
    p.add_argument("--model-name", default="bert-base-uncased")
    p.add_argument("--adapter-config", default="seq_bn")
    p.add_argument("--max-length", type=int, default=256)

    p.add_argument("--per-device-train-batch-size", type=int, default=32)
    p.add_argument("--per-device-eval-batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-train-epochs", type=float, default=30.0)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--lambda-kd", type=float, default=1.0,
                   help="Weight for hidden-state MSE distillation loss.")
    p.add_argument("--lambda-sft", type=float, default=1.0,
                   help="Weight for supervised cross-entropy loss.")
    p.add_argument("--fusion-d-k", type=int, default=64,
                   help="Bottleneck dimension for Q/K in FusionModule.")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1,
                   help="Override num-train-epochs. Use small values for smoke testing.")
    p.add_argument("--bf16", action="store_true")
    return p.parse_args()


# ── Data ──────────────────────────────────────────────────────────────────────

def _load_split(processed_root: Path, task: str, data_seed: int, k: int, split: str) -> Dataset:
    data_dir = processed_root / f"{task}_seed{data_seed}_k{k}"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {data_dir}\n"
            "Run scripts/preprocess_dataset__02.py first."
        )
    return load_from_disk(str(data_dir))[split]


def _tokenize_task(
    dataset: Dataset,
    task: str,
    task_idx: int,
    tokenizer,
    max_length: int,
) -> Dataset:
    text_a, text_b = TASK_FIELDS[task]

    def _fn(batch: dict[str, list]) -> dict[str, Any]:
        encoded = tokenizer(
            batch[text_a],
            batch[text_b] if text_b is not None else None,
            truncation=True,
            max_length=max_length,
        )
        encoded["labels"] = batch["label"]
        encoded["task_id"] = [task_idx] * len(batch[text_a])
        return encoded

    return dataset.map(
        _fn, batched=True, remove_columns=dataset.column_names,
        desc=f"Tokenizing {task}",
    )


def build_datasets(
    tasks: list[str],
    processed_root: Path,
    data_seed: int,
    k: int,
    tokenizer,
    max_length: int,
    shuffle_seed: int,
) -> tuple[Dataset, dict[str, Dataset]]:
    train_parts = []
    val_datasets: dict[str, Dataset] = {}
    for task_idx, task in enumerate(tasks):
        train_raw = _load_split(processed_root, task, data_seed, k, "train")
        val_raw   = _load_split(processed_root, task, data_seed, k, "val")
        train_parts.append(_tokenize_task(train_raw, task, task_idx, tokenizer, max_length))
        val_datasets[task] = _tokenize_task(val_raw, task, task_idx, tokenizer, max_length)
    train_dataset = concatenate_datasets(train_parts).shuffle(seed=shuffle_seed)
    return train_dataset, val_datasets


class MTLDataCollator:
    """Preserve task_id alongside padded model inputs (same as mtl.py)."""

    def __init__(self, tokenizer):
        self._inner = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features: list[dict]) -> dict[str, Any]:
        task_ids = [int(f.pop("task_id")) for f in features]
        batch = self._inner(features)
        batch["task_id"] = torch.tensor(task_ids, dtype=torch.long)
        return batch


# ── Val callback ──────────────────────────────────────────────────────────────

def _infer_task_val(
    model: AutoAdapterModel,
    task: str,
    val_dataset: Dataset,
    tokenizer,
    batch_size: int,
    device: torch.device,
) -> float:
    from torch.utils.data import DataLoader

    keep = [c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
            if c in val_dataset.column_names]
    ds = val_dataset.remove_columns(
        [c for c in val_dataset.column_names if c not in keep]
    )
    ds.set_format(type="torch", columns=keep)

    loader = DataLoader(ds, batch_size=batch_size,
                        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))
    model.set_active_adapters("student_ad")
    model.active_head = task
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            all_preds.append(model(**batch).logits.argmax(dim=-1).cpu().numpy())
            all_labels.append(labels)

    metrics = compute_metrics(task, np.concatenate(all_preds), np.concatenate(all_labels))
    return float(metrics[TASK_MAIN_METRIC[task]])


class BestEpochCallback(TrainerCallback):
    """Val macro-avg evaluation at epoch end; restores best state on train end.

    Saves and restores both the student adapter parameters and the FusionModule
    state dict, since both are optimised during Stage 2.
    """

    def __init__(
        self,
        tasks: list[str],
        val_datasets: dict[str, Dataset],
        tokenizer,
        per_device_eval_batch_size: int,
        fusion_module: FusionModule,
    ) -> None:
        self.tasks = tasks
        self.val_datasets = val_datasets
        self.tokenizer = tokenizer
        self.eval_batch_size = per_device_eval_batch_size
        self.fusion_module = fusion_module
        self.epoch_records: list[dict] = []
        self._best_model_state: dict[str, torch.Tensor] | None = None
        self._best_fusion_state: dict[str, torch.Tensor] | None = None
        self._best_macro: float = -1.0

    def _save_states(self, model: AutoAdapterModel):
        model_state = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        fusion_state = copy.deepcopy(self.fusion_module.state_dict())
        return model_state, fusion_state

    def _restore_states(
        self,
        model: AutoAdapterModel,
        model_state: dict[str, torch.Tensor],
        fusion_state: dict[str, torch.Tensor],
    ) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in model_state:
                    param.data.copy_(model_state[name].to(param.device))
        self.fusion_module.load_state_dict(fusion_state)

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: AutoAdapterModel,
        **kwargs,
    ) -> None:
        device = next(model.parameters()).device
        model.eval()

        task_scores: dict[str, float] = {}
        for task in self.tasks:
            task_scores[task] = _infer_task_val(
                model, task, self.val_datasets[task],
                self.tokenizer, self.eval_batch_size, device,
            )

        macro_avg = float(np.mean(list(task_scores.values())))
        epoch = int(state.epoch)
        self.epoch_records.append({"epoch": epoch, "task_scores": task_scores,
                                    "macro_avg": macro_avg})

        scores_str = "  ".join(f"{t}={v:.4f}" for t, v in task_scores.items())
        print(f"\n[BestEpochCallback] epoch={epoch}  val macro_avg={macro_avg:.4f}  {scores_str}")

        if macro_avg > self._best_macro:
            self._best_macro = macro_avg
            self._best_model_state, self._best_fusion_state = self._save_states(model)

        model.train()

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: AutoAdapterModel,
        **kwargs,
    ) -> None:
        if self._best_model_state is None:
            return
        best_epoch = max(self.epoch_records, key=lambda r: r["macro_avg"])["epoch"]
        print(f"\n[BestEpochCallback] Restoring best epoch={best_epoch}  "
              f"val macro_avg={self._best_macro:.4f}")
        self._restore_states(model, self._best_model_state, self._best_fusion_state)


# ── Trainer ───────────────────────────────────────────────────────────────────

class ADTrainer(AdapterTrainer):
    """AdapterTrainer for AdapterDistillation Stage 2.

    Required attributes (set after construction):
        tasks (list[str])
        fusion_module (FusionModule)
        lambda_kd (float)
        lambda_sft (float)
    """

    tasks: list[str]
    fusion_module: FusionModule
    lambda_kd: float
    lambda_sft: float

    def create_optimizer(self):
        """Include FusionModule parameters alongside the student adapter params."""
        super().create_optimizer()
        self.optimizer.add_param_group({
            "params": list(self.fusion_module.parameters()),
            "lr": self.args.learning_rate,
            "weight_decay": self.args.weight_decay,
        })
        return self.optimizer

    def compute_loss(
        self,
        model: AutoAdapterModel,
        inputs: dict,
        return_outputs: bool = False,
        **kwargs,
    ):
        task_ids = inputs.pop("task_id")   # (B,)
        labels   = inputs.pop("labels")    # (B,)
        device   = labels.device

        self.fusion_module.to(device)

        # ── Teacher forward passes (eval, no_grad) ────────────────────────────
        model.eval()
        all_teachers = list(self.tasks) + ["stage1_teacher"]
        teacher_cls_list: list[torch.Tensor] = []
        with torch.no_grad():
            for teacher_name in all_teachers:
                model.set_active_adapters(teacher_name)
                model.active_head = self.tasks[0]  # any head; logits discarded
                out = model(**inputs, output_hidden_states=True)
                # hidden_states[-1]: last transformer layer, shape (B, L, d_h)
                teacher_cls_list.append(out.hidden_states[-1][:, 0, :].detach())
        model.train()

        # Stack: (B, N, d_h)
        teacher_cls_stack = torch.stack(teacher_cls_list, dim=1)

        # ── Student forward + loss per task ───────────────────────────────────
        total_loss = torch.tensor(0.0, device=device)
        total_samples = 0

        for task_idx, task_name in enumerate(self.tasks):
            mask = task_ids == task_idx
            if not mask.any():
                continue
            n = int(mask.sum())
            task_inputs  = {k: v[mask] for k, v in inputs.items()}
            task_labels  = labels[mask]

            model.set_active_adapters("student_ad")
            model.active_head = task_name
            out = model(**task_inputs, output_hidden_states=True)
            student_cls = out.hidden_states[-1][:, 0, :]  # (n, d_h)

            # Fused teacher target via context-dependent attention
            fused = self.fusion_module(student_cls, teacher_cls_stack[mask])  # (n, d_h)

            # KD loss: MSE between student CLS and fused teacher CLS
            # F.mse_loss(reduction='mean') averages over both samples and d_h,
            # keeping the loss scale comparable to L_sft.
            l_kd  = F.mse_loss(student_cls, fused)
            l_sft = F.cross_entropy(out.logits, task_labels)

            total_loss   += (self.lambda_kd * l_kd + self.lambda_sft * l_sft) * n
            total_samples += n

        loss = total_loss / total_samples
        return (loss, None) if return_outputs else loss


# ── Helpers ───────────────────────────────────────────────────────────────────

def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir     = args.output_root / args.exp_id
    adapter_dir = run_dir / "adapter"
    trainer_dir = run_dir / "trainer"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # ── Data ───────────────────────────────────────────────────────────────────
    print("Building datasets...")
    train_dataset, val_datasets = build_datasets(
        tasks=args.tasks,
        processed_root=args.processed_root,
        data_seed=args.data_seed,
        k=args.k,
        tokenizer=tokenizer,
        max_length=args.max_length,
        shuffle_seed=args.seed,
    )
    print(f"Train: {len(train_dataset)} samples ({len(args.tasks)} tasks × {args.k})")

    # ── Model + FusionModule ───────────────────────────────────────────────────
    print("Building model...")
    model, fusion_module = build_model(
        model_name=args.model_name,
        tasks=args.tasks,
        expert_root=args.expert_root,
        expert_seed=args.expert_seed,
        adapter_config=args.adapter_config,
        stage1_adapter_path=args.stage1_adapter_path,
        fusion_d_k=args.fusion_d_k,
    )

    # ── Callback ───────────────────────────────────────────────────────────────
    callback = BestEpochCallback(
        tasks=args.tasks,
        val_datasets=val_datasets,
        tokenizer=tokenizer,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        fusion_module=fusion_module,
    )

    # ── TrainingArguments ──────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(trainer_dir),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy="no",
        save_strategy="no",
        max_steps=args.max_steps,
        bf16=args.bf16,
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
    )

    # ── Trainer ────────────────────────────────────────────────────────────────
    trainer = ADTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=MTLDataCollator(tokenizer),
        callbacks=[callback],
    )
    trainer.tasks         = args.tasks
    trainer.fusion_module = fusion_module
    trainer.lambda_kd     = args.lambda_kd
    trainer.lambda_sft    = args.lambda_sft

    print("Training (Stage 2)...")
    trainer.train()

    # ── Save student adapter (FusionModule is discarded at inference) ──────────
    model.save_adapter(str(adapter_dir), "student_ad", with_head=False)
    tokenizer.save_pretrained(run_dir / "tokenizer")

    config = {
        "method": "adapter_distill",
        "exp_id": args.exp_id,
        "stage1_adapter_path": str(args.stage1_adapter_path),
        "tasks": args.tasks,
        "expert_seed": args.expert_seed,
        "data_seed": args.data_seed,
        "k": args.k,
        "model_name": args.model_name,
        "adapter_config": args.adapter_config,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "warmup_ratio": args.warmup_ratio,
        "lambda_kd": args.lambda_kd,
        "lambda_sft": args.lambda_sft,
        "fusion_d_k": args.fusion_d_k,
        "seed": args.seed,
        "bf16": args.bf16,
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    best_record = (
        max(callback.epoch_records, key=lambda r: r["macro_avg"])
        if callback.epoch_records else {}
    )
    metrics_out = {
        "best_epoch": best_record.get("epoch"),
        "best_val_macro_avg": best_record.get("macro_avg"),
        "epochs": to_jsonable(callback.epoch_records),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nSaved to: {run_dir}")
    if best_record:
        print(f"Best epoch: {best_record['epoch']}  "
              f"val macro_avg: {best_record['macro_avg']:.4f}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
