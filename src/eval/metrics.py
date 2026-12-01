"""GLUE metrics (protocol 6). The class count comes from the task, not from the labels
present: at small K a class can be missing from a split."""

from __future__ import annotations

import math

import numpy as np

from src.constants import MAIN_METRIC, NUM_LABELS


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _counts(preds: np.ndarray, labels: np.ndarray, positive: int) -> tuple[int, int, int, int]:
    p, y = preds == positive, labels == positive
    return int(np.sum(p & y)), int(np.sum(~p & ~y)), int(np.sum(p & ~y)), int(np.sum(~p & y))


def binary_f1(preds: np.ndarray, labels: np.ndarray, positive: int = 1) -> float:
    tp, _, fp, fn = _counts(preds, labels, positive)
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return _div(2 * precision * recall, precision + recall)


def binary_mcc(preds: np.ndarray, labels: np.ndarray, positive: int = 1) -> float:
    tp, tn, fp, fn = _counts(preds, labels, positive)
    return _div(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))


def macro_f1(preds: np.ndarray, labels: np.ndarray, num_labels: int) -> float:
    return float(np.mean([binary_f1(preds, labels, c) for c in range(num_labels)]))


def compute_metrics(task: str, preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Accuracy and macro F1 for every task, plus the task's main metric."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    if preds.shape != labels.shape or preds.size == 0:
        raise ValueError(f"{task}: {preds.shape} predictions for {labels.shape} labels.")
    accuracy = float(np.mean(preds == labels))
    out = {"accuracy": accuracy, "f1_macro": macro_f1(preds, labels, NUM_LABELS[task])}
    if task in ("mrpc", "qqp"):
        out["f1"] = binary_f1(preds, labels)
        out["combined_score"] = (accuracy + out["f1"]) / 2
    if task == "cola":
        out["matthews_correlation"] = binary_mcc(preds, labels)
    out["main"] = out[MAIN_METRIC[task]]
    return out
