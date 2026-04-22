"""Shared metrics module for GLUE tasks.

Extracted from train_expert__04.py so that both training and evaluation
scripts share the exact same metric implementations.
"""

from __future__ import annotations

import math

import numpy as np

TASK_MAIN_METRIC: dict[str, str] = {
    "cola": "matthews_correlation",
    "mnli": "accuracy",
    "mrpc": "combined_score",
    "qnli": "accuracy",
    "qqp": "combined_score",
    "rte": "accuracy",
    "sst2": "accuracy",
}


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_macro_prf(
    preds: np.ndarray, labels: np.ndarray, num_labels: int
) -> tuple[float, float, float]:
    precisions, recalls, f1s = [], [], []
    for label in range(num_labels):
        tp = int(np.sum((preds == label) & (labels == label)))
        fp = int(np.sum((preds == label) & (labels != label)))
        fn = int(np.sum((preds != label) & (labels == label)))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def compute_binary_f1(
    preds: np.ndarray, labels: np.ndarray, positive_label: int = 1
) -> float:
    tp = int(np.sum((preds == positive_label) & (labels == positive_label)))
    fp = int(np.sum((preds == positive_label) & (labels != positive_label)))
    fn = int(np.sum((preds != positive_label) & (labels == positive_label)))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def compute_binary_mcc(
    preds: np.ndarray, labels: np.ndarray, positive_label: int = 1
) -> float:
    tp = int(np.sum((preds == positive_label) & (labels == positive_label)))
    tn = int(np.sum((preds != positive_label) & (labels != positive_label)))
    fp = int(np.sum((preds == positive_label) & (labels != positive_label)))
    fn = int(np.sum((preds != positive_label) & (labels == positive_label)))
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(safe_div(numerator, denominator))


def compute_metrics(task: str, preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute the full metric suite for a GLUE task.

    Returns accuracy, precision_macro, recall_macro, f1_macro for all tasks,
    plus task-specific metrics:
      - cola:      matthews_correlation
      - mrpc/qqp:  f1, combined_score
    """
    num_labels = int(labels.max()) + 1
    accuracy = float(np.mean(preds == labels))
    precision_macro, recall_macro, f1_macro = compute_macro_prf(preds, labels, num_labels)

    result: dict[str, float] = {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
    }

    if task in {"mrpc", "qqp"}:
        f1_binary = compute_binary_f1(preds, labels)
        result["f1"] = f1_binary
        result["combined_score"] = float((accuracy + f1_binary) / 2.0)

    if task == "cola":
        result["matthews_correlation"] = compute_binary_mcc(preds, labels)

    return result
