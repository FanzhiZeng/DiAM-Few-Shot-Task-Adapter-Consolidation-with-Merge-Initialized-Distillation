"""Scoring a classifier on one task's split.

Examples are batched in order of length (a stable sort), which cuts padding from ~60%
to ~1%, and the predictions are put back in the split's order. Shapes change logits by
~1e-5; on the 21 BERT experts this changed no test-set prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.constants import EVAL_BATCH_SIZE, NUM_LABELS
from src.data.glue import Collator, Encoded
from src.eval.metrics import compute_metrics
from src.modeling.encoder import EncoderClassifier


@dataclass
class TaskScore:
    task: str
    metrics: dict[str, float]
    preds: np.ndarray
    labels: np.ndarray


@torch.inference_mode()
def logits(model: EncoderClassifier, data: Encoded, collator: Collator,
           batch_size: int = EVAL_BATCH_SIZE) -> torch.Tensor:
    """(n, C) fp32 logits for ``data`` in its own order, under the active slot, in eval
    mode (no dropout). The teachers of KD are read the same way."""
    return _in_order(model, data, collator, batch_size, NUM_LABELS[data.task],
                     lambda batch: model(batch)[data.task].logits)


@torch.inference_mode()
def states(model: EncoderClassifier, data: Encoded, collator: Collator,
           batch_size: int = EVAL_BATCH_SIZE) -> torch.Tensor:
    """(n, D) fp32 [CLS] states, read as ``logits`` reads (AdapterDistil's teachers)."""
    return _in_order(model, data, collator, batch_size, model.backbone.config.hidden_size,
                     model.encode)


def _in_order(model: EncoderClassifier, data: Encoded, collator: Collator, batch_size: int,
              width: int, read) -> torch.Tensor:
    was_training = model.training
    model.eval()
    lengths = np.array([len(f["input_ids"]) for f in data.features])
    order = np.argsort(lengths, kind="stable")
    out = torch.empty(len(data), width)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = collator([data.features[i] for i in rows], task=data.task)
        out[torch.as_tensor(rows)] = read(batch).float().cpu()
    model.train(was_training)
    return out


def predict(model: EncoderClassifier, data: Encoded, collator: Collator,
            batch_size: int = EVAL_BATCH_SIZE) -> np.ndarray:
    """argmax predictions for ``data`` in its own order, under the active slot."""
    return logits(model, data, collator, batch_size).argmax(dim=-1).numpy()


def score(model: EncoderClassifier, data: Encoded, collator: Collator,
          batch_size: int = EVAL_BATCH_SIZE) -> TaskScore:
    preds = predict(model, data, collator, batch_size)
    labels = data.labels
    return TaskScore(data.task, compute_metrics(data.task, preds, labels), preds, labels)


def macro_score(model: EncoderClassifier, data: dict[str, Encoded], collator: Collator,
                batch_size: int = EVAL_BATCH_SIZE) -> float:
    """The selection score (protocol 6): the unweighted mean of the tasks' main metrics."""
    return float(np.mean([score(model, d, collator, batch_size).metrics["main"]
                          for d in data.values()]))
