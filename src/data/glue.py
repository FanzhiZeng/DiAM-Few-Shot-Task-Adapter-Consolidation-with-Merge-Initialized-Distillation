"""GLUE splits on disk (dataset/README.md), tokenisation and batching.

Few-shot splits: ``dataset/processed/<task>_seed<s>_k<k>/{train,val}``. Test splits are
one per task, the same for every seed and budget: ``dataset/share/<split>/<task>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

from src.common.paths import DATASET
from src.constants import MAX_LENGTH, SHARED_SPLITS, TASK_FIELDS


def split_dir(task: str, split: str, seed: int | None = None, k: int | str | None = None,
              root: Path = DATASET) -> Path:
    if split in SHARED_SPLITS:
        return root / "share" / split / task
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}; known: train, val, {', '.join(SHARED_SPLITS)}.")
    if seed is None or k is None:
        raise ValueError(f"split {split!r} needs a seed and a budget k.")
    return root / "processed" / f"{task}_seed{seed}_k{k}"


def load_split(task: str, split: str, seed: int | None = None, k: int | str | None = None,
               root: Path = DATASET) -> Dataset:
    """One split of one task, as stored (raw text and ``label``)."""
    path = split_dir(task, split, seed, k, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist (dataset/README.md).")
    data = load_from_disk(str(path))
    return data if split in SHARED_SPLITS else data[split]


@dataclass
class Encoded:
    """A tokenised split: one feature dict per example, in the split's order."""

    task: str
    features: list[dict]

    @property
    def labels(self) -> np.ndarray:
        return np.array([f["labels"] for f in self.features], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.features)


def encode(task: str, data: Dataset, tokenizer: PreTrainedTokenizerBase,
           max_length: int = MAX_LENGTH) -> Encoded:
    """Tokenise without padding. Done in memory: ``Dataset.map`` would write cache files
    into dataset/, gigabytes of them."""
    text_a, text_b = TASK_FIELDS[task]
    # list(): datasets >= 4 returns lazy Column objects, which tokenizers refuse.
    enc = tokenizer(list(data[text_a]), list(data[text_b]) if text_b else None,
                    truncation=True, max_length=max_length)
    labels = list(data["label"])
    features = [{key: enc[key][i] for key in enc} | {"labels": labels[i]}
                for i in range(len(labels))]
    return Encoded(task, features)


def load_encoded(task: str, split: str, tokenizer: PreTrainedTokenizerBase,
                 seed: int | None = None, k: int | str | None = None, rows: int | None = None,
                 root: Path = DATASET) -> Encoded:
    """``load_split`` tokenised; ``rows`` keeps only the first rows (dry runs)."""
    data = load_split(task, split, seed, k, root)
    return encode(task, data.select(range(min(rows or len(data), len(data)))), tokenizer)


class Collator:
    """Pads a list of features and adds ``task_ids`` (indices into ``tasks``)."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, tasks: tuple[str, ...]) -> None:
        self._pad = DataCollatorWithPadding(tokenizer=tokenizer)
        self._index = {t: i for i, t in enumerate(tasks)}

    def __call__(self, features: list[dict], task: str | None = None) -> dict[str, torch.Tensor]:
        """``task`` labels a single-task batch; otherwise each feature carries its ``task``."""
        tasks = [task] * len(features) if task else [f["task"] for f in features]
        batch = self._pad([{k: v for k, v in f.items() if k != "task"} for f in features])
        batch["task_ids"] = torch.tensor([self._index[t] for t in tasks], dtype=torch.long)
        return dict(batch)
