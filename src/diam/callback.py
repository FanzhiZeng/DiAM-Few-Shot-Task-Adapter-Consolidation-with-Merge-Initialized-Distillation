"""DiAM-specific best-epoch callback.

Evaluates the student adapter on all validation splits at epoch end,
tracks the best macro-average, and restores the best weights at train end.

Key difference from MTL's BestEpochCallback: adapter switching must be
explicit here because multiple adapters coexist in the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from adapters import AutoAdapterModel
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.metrics import TASK_MAIN_METRIC, compute_metrics


# ── Val inference ─────────────────────────────────────────────────────────────

def _infer_task_val(
    model: AutoAdapterModel,
    task: str,
    val_dataset: Dataset,
    tokenizer: AutoTokenizer,
    batch_size: int,
    device: torch.device,
) -> float:
    """Run student adapter inference on a val split, return primary metric."""
    # Explicitly activate student adapter + task head before inference.
    model.set_active_adapters("student")
    model.active_head = task

    keep = [c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
            if c in val_dataset.column_names]
    ds = val_dataset.remove_columns(
        [c for c in val_dataset.column_names if c not in keep]
    )
    ds = ds.with_format(type="torch", columns=keep)

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = model(**batch).logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels)

    metrics = compute_metrics(
        task, np.concatenate(all_preds), np.concatenate(all_labels)
    )
    return float(metrics[TASK_MAIN_METRIC[task]])


# ── Callback ──────────────────────────────────────────────────────────────────

class DiAMBestEpochCallback(TrainerCallback):
    """Epoch-end val evaluation for the student adapter; restores best epoch."""

    def __init__(
        self,
        tasks: list[str],
        val_datasets: dict[str, Dataset],
        tokenizer: AutoTokenizer,
        per_device_eval_batch_size: int,
    ) -> None:
        self.tasks = tasks
        self.val_datasets = val_datasets
        self.tokenizer = tokenizer
        self.eval_batch_size = per_device_eval_batch_size
        self.epoch_records: list[dict] = []
        self._best_state: dict[str, torch.Tensor] | None = None
        self._best_macro: float = -1.0

    def _student_state(self, model: AutoAdapterModel) -> dict[str, torch.Tensor]:
        """Snapshot trainable (student adapter) parameters."""
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _restore_student_state(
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
        self.epoch_records.append({
            "epoch": epoch,
            "task_scores": task_scores,
            "macro_avg": macro_avg,
        })

        scores_str = "  ".join(f"{t}={v:.4f}" for t, v in task_scores.items())
        print(
            f"\n[DiAMCallback] epoch={epoch}  "
            f"val macro_avg={macro_avg:.4f}  {scores_str}"
        )

        if macro_avg > self._best_macro:
            self._best_macro = macro_avg
            self._best_state = self._student_state(model)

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
        print(
            f"\n[DiAMCallback] Restoring best epoch={best_epoch}  "
            f"val macro_avg={self._best_macro:.4f}"
        )
        self._restore_student_state(model, self._best_state)
