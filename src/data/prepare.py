"""Build dataset/ from GLUE, and the checksums that say a build holds the paper's splits
(``dataset/checksums.json``).

From ``nyu-mll/glue`` at a fixed revision: each task's test split (GLUE's validation split;
MNLI's matched one, with the mismatched one beside it) and its test_mini, once, in
``share/``; each (task, seed, K) few-shot split in ``processed/``. K is the task's whole
labelled budget (docs/protocol.md 4): K rows drawn from GLUE's train split, stratified by
label, then ``round(0.2 K)`` of them held out as val. ``full`` takes the whole train split.
Every draw is ``Dataset.train_test_split`` seeded by the replicate's seed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from src.common.io import write_json
from src.common.paths import DATASET
from src.constants import SEEDS, TASKS
from src.data.glue import load_split, split_dir

GLUE, REVISION = "nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
#: The budgets the experiments read: table 8's K, and ``full`` for the experts.
BUDGETS: tuple[int | str, ...] = (10, 20, 50, 100, 200, 400, "full")
VAL_FRACTION = 0.2
MINI_SIZE, MINI_SEED = 1000, 20260918
CHECKSUMS = DATASET / "checksums.json"


def raw(task: str, root: Path = DATASET) -> DatasetDict:
    """GLUE's splits of ``task``, downloaded once into ``raw/``."""
    path = root / "raw" / GLUE.replace("/", "__") / task
    if not path.exists():
        load_dataset(GLUE, task, revision=REVISION).save_to_disk(str(path))
    return load_from_disk(str(path))


def shared_splits(data: DatasetDict, task: str) -> dict[str, Dataset]:
    """The test splits, the same for every seed and budget, and test_mini, drawn from test."""
    out = ({"test": data["validation_matched"], "test_mismatched": data["validation_mismatched"]}
           if task == "mnli" else {"test": data["validation"]})
    out["test_mini"] = out["test"].select(mini_indices(out["test"]["label"]))
    return out


def mini_indices(labels, size: int = MINI_SIZE, seed: int = MINI_SEED) -> np.ndarray:
    """Sorted indices of a label-stratified subset of ``size`` rows: quotas by largest
    remainder, every class kept, drawn by ``seed`` alone."""
    labels = np.asarray(labels)
    if size >= len(labels):
        return np.arange(len(labels))
    classes, counts = np.unique(labels, return_counts=True)
    exact = counts * (size / len(labels))
    quota = np.floor(exact).astype(np.int64)
    for i in np.argsort(-(exact - quota), kind="stable")[: size - int(quota.sum())]:
        quota[i] += 1
    if (quota == 0).any():
        raise ValueError(f"{size} rows leave classes {classes[quota == 0].tolist()} out.")
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), size=int(q),
                                              replace=False) for c, q in zip(classes, quota)]))


def budget(train: Dataset, k: int | str, seed: int) -> Dataset:
    """The task's K labelled rows, stratified by label."""
    if k == "full":
        return train
    return train.train_test_split(train_size=k, seed=seed, shuffle=True,
                                  stratify_by_column="label")["train"]


def split(data: Dataset, seed: int) -> tuple[Dataset, Dataset, bool]:
    """(train, val, stratified): ``round(0.2 K)`` rows held out as val. datasets' stratified
    split needs a row of every class on each side, so without one the split is random
    (MNLI at K = 10)."""
    k, classes = len(data), data.features["label"].num_classes
    n_val = max(1, min(round(VAL_FRACTION * k), k - 1))
    stratified = min(n_val, k - n_val) >= classes
    parts = data.train_test_split(test_size=n_val, seed=seed, shuffle=True,
                                  stratify_by_column="label" if stratified else None)
    return parts["train"], parts["test"], stratified


def build(task: str, seeds=SEEDS, budgets=BUDGETS, root: Path = DATASET) -> list[Path]:
    """Write the task's splits that are not on disk; return the directories written."""
    data, written = raw(task, root), []
    for name, d in shared_splits(data, task).items():
        if not (path := split_dir(task, name, root=root)).exists():
            d.save_to_disk(str(path))
            written.append(path)
    for seed in seeds:
        for k in budgets:
            if (path := split_dir(task, "train", seed, k, root)).exists():
                continue
            train, val, stratified = split(budget(data["train"], k, seed), seed)
            DatasetDict(train=train, val=val).save_to_disk(str(path))
            write_json(path / "meta.json", {"task": task, "seed": seed, "k": k, "train": len(train),
                                            "val": len(val), "stratified": stratified})
            written.append(path)
    return written


def digest(data: Dataset) -> str:
    """sha256 of the rows, every column, in order; not of the files that hold them."""
    text = json.dumps(data.to_dict(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def split_names(tasks=TASKS, seeds=SEEDS, budgets=BUDGETS) -> list[tuple]:
    """(task, split, seed, k) of every split the experiments read."""
    out = []
    for task in tasks:
        out += [(task, s, None, None) for s in ("test", "test_mismatched", "test_mini")
                if task == "mnli" or s != "test_mismatched"]
        out += [(task, s, seed, k) for seed in seeds for k in budgets for s in ("train", "val")]
    return out


def checksums(root: Path = DATASET, tasks=TASKS, seeds=SEEDS, budgets=BUDGETS) -> dict[str, str]:
    """Each split's digest, keyed by its path under ``root``: what checksums.json holds."""
    out = {}
    for task, s, seed, k in split_names(tasks, seeds, budgets):
        path = split_dir(task, s, seed, k, root).relative_to(root).as_posix()
        out[path if seed is None else f"{path}/{s}"] = digest(load_split(task, s, seed, k, root))
    return out
