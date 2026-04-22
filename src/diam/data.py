"""Data loading, tokenization, and collation for DiAM training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, concatenate_datasets, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding


TASK_FIELDS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_split(
    processed_root: Path,
    task: str,
    data_seed: int,
    k: int,
    split: str,
) -> Dataset:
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
    tokenizer: AutoTokenizer,
    max_length: int,
    include_sample_idx: bool = True,
) -> Dataset:
    """Tokenize a single-task dataset, adding task_id and optionally sample_idx."""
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
        if include_sample_idx:
            encoded["sample_idx"] = batch["sample_idx"]
        return encoded

    remove_cols = dataset.column_names
    return dataset.map(
        _fn,
        batched=True,
        remove_columns=remove_cols,
        desc=f"Tokenizing {task}",
    )


# ── Public API ────────────────────────────────────────────────────────────────

def build_datasets(
    tasks: list[str],
    processed_root: Path,
    data_seed: int,
    k: int,
    tokenizer: AutoTokenizer,
    max_length: int,
    shuffle_seed: int,
) -> tuple[Dataset, dict[str, Dataset], dict[str, Dataset]]:
    """Build all datasets needed for DiAM training.

    Returns:
        train_dataset: Concatenated, shuffled train dataset (all tasks).
        train_datasets_per_task: Per-task unshuffled tokenized train datasets,
            used for offline confidence weight precomputation. The i-th sample
            in train_datasets_per_task[task] always has sample_idx == i.
        val_datasets: Per-task tokenized val datasets for checkpoint selection.
    """
    train_parts: list[Dataset] = []
    train_datasets_per_task: dict[str, Dataset] = {}
    val_datasets: dict[str, Dataset] = {}

    for task_idx, task in enumerate(tasks):
        # Load raw splits
        train_raw = _load_split(processed_root, task, data_seed, k, "train")
        val_raw = _load_split(processed_root, task, data_seed, k, "val")

        # Add stable sample_idx BEFORE tokenization so the index is preserved.
        train_raw = train_raw.add_column("sample_idx", list(range(len(train_raw))))

        # Tokenize
        train_tok = _tokenize_task(train_raw, task, task_idx, tokenizer, max_length, include_sample_idx=True)
        val_tok = _tokenize_task(val_raw, task, task_idx, tokenizer, max_length, include_sample_idx=False)

        train_datasets_per_task[task] = train_tok
        val_datasets[task] = val_tok
        train_parts.append(train_tok)

    # Concatenate and shuffle for multi-task training
    train_dataset = concatenate_datasets(train_parts).shuffle(seed=shuffle_seed)

    return train_dataset, train_datasets_per_task, val_datasets


# ── DataCollator ──────────────────────────────────────────────────────────────

class DiAMDataCollator:
    """Padding collator that preserves task_id and sample_idx as LongTensors.

    DataCollatorWithPadding only handles tokenizer output fields. We extract
    task_id and sample_idx before calling it, then reattach as tensors.
    """

    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self._inner = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features: list[dict]) -> dict[str, Any]:
        task_ids = [int(f.pop("task_id")) for f in features]
        sample_indices = [int(f.pop("sample_idx")) for f in features]

        batch = self._inner(features)
        batch["task_id"] = torch.tensor(task_ids, dtype=torch.long)
        batch["sample_idx"] = torch.tensor(sample_indices, dtype=torch.long)
        return batch
