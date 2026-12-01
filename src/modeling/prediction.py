"""What a task model returns per task."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class Prediction:
    """One task's slice of a batch."""

    logits: Tensor   # (B_t, C): C = the task's classes
    target: Tensor   # (B_t,)
    rows: Tensor     # (B_t,): this slice's rows in the batch
    cls: Tensor | None = None   # (B_t, D): the [CLS] state the head read (AdapterDistil)
