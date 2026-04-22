#!/usr/bin/env python3
"""Multi-Task Learning adapter baseline.

Trains a single randomly-initialized seq_bn adapter on the concatenated
few-shot data from all 7 tasks.  Expert classification heads are loaded and
frozen (not retrained).  Checkpoint selection is by val macro-average of
per-task primary metrics, computed at the end of each epoch.

Example:
    uv run python baselines/mtl.py \\
        --tasks cola mnli mrpc qnli qqp rte sst2 \\
        --expert-root outputs/experts \\
        --expert-seed 42 \\
        --processed-root data/processed \\
        --data-seed 42 \\
        --k 50 \\
        --exp-id seed42_k50 \\
        --output-root outputs/mtl \\
        --bf16

Smoke test (5 steps, no epoch-end eval):
    uv run python baselines/mtl.py --exp-id smoke --max-steps 5

Evaluate afterwards (per task):
    for TASK in cola mnli mrpc qnli qqp rte sst2; do
      uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/mtl/seed42_k50/adapter \\
        --head-path    outputs/experts/${TASK}/seed42/adapter \\
        --task ${TASK} --method mtl --exp-id seed42_k50
    done
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import TASK_MAIN_METRIC, compute_metrics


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a multi-task adapter baseline.")
    p.add_argument("--tasks", nargs="+", default=TASKS_DEFAULT)
    p.add_argument("--expert-root", type=Path, default=Path("outputs/experts"))
    p.add_argument("--expert-seed", type=int, default=42)
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--exp-id", required=True, help="Output experiment identifier, e.g. seed42_k50.")
    p.add_argument("--output-root", type=Path, default=Path("outputs/mtl"))
    p.add_argument("--model-name", default="bert-base-uncased")
    p.add_argument("--adapter-config", default="seq_bn")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--per-device-train-batch-size", type=int, default=32)
    p.add_argument("--per-device-eval-batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-train-epochs", type=float, default=20.0)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1,
                   help="Override num-train-epochs. Useful for smoke testing.")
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
        _fn,
        batched=True,
        remove_columns=dataset.column_names,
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
    """Return (train_dataset_shuffled, {task: val_dataset})."""
    train_parts = []
    val_datasets: dict[str, Dataset] = {}

    for task_idx, task in enumerate(tasks):
        train_raw = _load_split(processed_root, task, data_seed, k, "train")
        val_raw = _load_split(processed_root, task, data_seed, k, "val")
        train_parts.append(_tokenize_task(train_raw, task, task_idx, tokenizer, max_length))
        val_datasets[task] = _tokenize_task(val_raw, task, task_idx, tokenizer, max_length)

    train_dataset = concatenate_datasets(train_parts).shuffle(seed=shuffle_seed)
    return train_dataset, val_datasets


# ── DataCollator ──────────────────────────────────────────────────────────────

class MTLDataCollator:
    """Preserve task_id alongside padded model inputs.

    DataCollatorWithPadding only handles standard tokenizer fields. We extract
    task_id before calling it, then reattach as a tensor.
    """

    def __init__(self, tokenizer):
        self._inner = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features: list[dict]) -> dict[str, Any]:
        task_ids = [int(f.pop("task_id")) for f in features]
        batch = self._inner(features)
        batch["task_id"] = torch.tensor(task_ids, dtype=torch.long)
        return batch


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(
    model_name: str,
    tasks: list[str],
    expert_root: Path,
    expert_seed: int,
    adapter_config: str,
) -> AutoAdapterModel:
    model = AutoAdapterModel.from_pretrained(model_name)

    # Load each expert's classification head and freeze it.
    # Heads are saved with with_head=True inside the adapter directory.
    for task in tasks:
        head_path = expert_root / task / f"seed{expert_seed}" / "adapter"
        model.load_head(str(head_path))
        for p in model.heads[task].parameters():
            p.requires_grad_(False)

    # Add a fresh, randomly-initialized multi-task adapter.
    model.add_adapter("mtl", config=adapter_config)
    # train_adapter freezes all parameters except the named adapter,
    # but heads.default (auto-created by from_pretrained) remains trainable.
    # Freeze all heads explicitly after train_adapter to ensure only the
    # mtl adapter parameters enter the optimizer.
    model.train_adapter("mtl")
    for head in model.heads.values():
        for p in head.parameters():
            p.requires_grad_(False)
    model.set_active_adapters("mtl")
    return model


# ── Epoch-end callback ────────────────────────────────────────────────────────

def _infer_task_val(
    model: AutoAdapterModel,
    task: str,
    val_dataset: Dataset,
    tokenizer,
    batch_size: int,
    device: torch.device,
) -> float:
    """Run inference on a val split and return the task's primary metric."""
    from torch.utils.data import DataLoader

    keep = [c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
            if c in val_dataset.column_names]
    ds = val_dataset.remove_columns([c for c in val_dataset.column_names if c not in keep])
    ds.set_format(type="torch", columns=keep)

    loader = DataLoader(ds, batch_size=batch_size,
                        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            model.active_head = task
            preds = model(**batch).logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels)

    metrics = compute_metrics(task, np.concatenate(all_preds), np.concatenate(all_labels))
    return float(metrics[TASK_MAIN_METRIC[task]])


class BestEpochCallback(TrainerCallback):
    """Val macro-avg evaluation at epoch end; restores best epoch on train end."""

    def __init__(
        self,
        tasks: list[str],
        val_datasets: dict[str, Dataset],
        tokenizer,
        per_device_eval_batch_size: int,
    ):
        self.tasks = tasks
        self.val_datasets = val_datasets
        self.tokenizer = tokenizer
        self.eval_batch_size = per_device_eval_batch_size
        self.epoch_records: list[dict] = []
        self._best_state: dict[str, torch.Tensor] | None = None
        self._best_macro: float = -1.0

    def _adapter_state(self, model: AutoAdapterModel) -> dict[str, torch.Tensor]:
        """Deep-copy trainable (adapter) parameters only."""
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _restore_adapter_state(
        self, model: AutoAdapterModel, state: dict[str, torch.Tensor]
    ) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in state:
                    param.data.copy_(state[name].to(param.device))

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
        self.epoch_records.append({"epoch": epoch, "task_scores": task_scores, "macro_avg": macro_avg})

        scores_str = "  ".join(f"{t}={v:.4f}" for t, v in task_scores.items())
        print(f"\n[BestEpochCallback] epoch={epoch}  val macro_avg={macro_avg:.4f}  {scores_str}")

        if macro_avg > self._best_macro:
            self._best_macro = macro_avg
            self._best_state = self._adapter_state(model)

        model.train()

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: AutoAdapterModel,
        **kwargs,
    ) -> None:
        if self._best_state is None:
            return
        best_epoch = max(self.epoch_records, key=lambda r: r["macro_avg"])["epoch"]
        print(f"\n[BestEpochCallback] Restoring best epoch={best_epoch}  "
              f"val macro_avg={self._best_macro:.4f}")
        self._restore_adapter_state(model, self._best_state)


# ── MTL Trainer ───────────────────────────────────────────────────────────────

class MTLTrainer(AdapterTrainer):
    """AdapterTrainer with per-task loss routing via task_id.

    Requires TrainingArguments(remove_unused_columns=False) so that task_id
    is not stripped by the Trainer before reaching compute_loss.
    """

    tasks: list[str]

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        task_ids = inputs.pop("task_id")
        labels = inputs.pop("labels")

        total_loss = torch.tensor(0.0, device=labels.device)
        total_samples = 0
        last_outputs = None

        for task_idx, task_name in enumerate(self.tasks):
            mask = task_ids == task_idx
            if not mask.any():
                continue
            task_inputs = {k: v[mask] for k, v in inputs.items()}
            model.active_head = task_name
            outputs = model(**task_inputs)
            # reduction='sum' + divide by total samples = per-sample CE mean,
            # consistent with concat+shuffle training semantics.
            total_loss = total_loss + F.cross_entropy(
                outputs.logits, labels[mask], reduction="sum"
            )
            total_samples += int(mask.sum().item())
            last_outputs = outputs

        loss = total_loss / total_samples
        return (loss, last_outputs) if return_outputs else loss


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

    run_dir = args.output_root / args.exp_id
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

    # ── Model ──────────────────────────────────────────────────────────────────
    print("Building model...")
    model = build_model(
        model_name=args.model_name,
        tasks=args.tasks,
        expert_root=args.expert_root,
        expert_seed=args.expert_seed,
        adapter_config=args.adapter_config,
    )

    # ── Callback ───────────────────────────────────────────────────────────────
    callback = BestEpochCallback(
        tasks=args.tasks,
        val_datasets=val_datasets,
        tokenizer=tokenizer,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
    )

    # ── Training arguments ─────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(trainer_dir),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy="no",   # val handled by BestEpochCallback
        save_strategy="no",   # no disk checkpoints; best epoch held in memory
        max_steps=args.max_steps,
        bf16=args.bf16,
        report_to=[],
        # Required: task_id is not a BERT forward-signature field; without this
        # flag, Trainer strips it before compute_loss ever sees it.
        remove_unused_columns=False,
        seed=args.seed,
    )

    # ── Trainer ────────────────────────────────────────────────────────────────
    trainer = MTLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=MTLDataCollator(tokenizer),
        callbacks=[callback],
    )
    trainer.tasks = args.tasks

    print("Training...")
    trainer.train()

    # ── Save ───────────────────────────────────────────────────────────────────
    model.save_adapter(str(adapter_dir), "mtl", with_head=False)
    tokenizer.save_pretrained(run_dir / "tokenizer")

    config = {
        "method": "mtl",
        "exp_id": args.exp_id,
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
