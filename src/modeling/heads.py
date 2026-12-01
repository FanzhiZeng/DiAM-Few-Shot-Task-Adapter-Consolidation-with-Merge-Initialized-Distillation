"""Task heads: the two-layer MLP the experts were trained with.

Layer for layer the ``adapters`` classification head (``layers=2``, ``tanh``, no pooler):
dropout, linear, tanh, dropout, linear; state keys ``1.weight, 1.bias, 4.weight, 4.bias``.
"""

from __future__ import annotations

from torch import nn


class ClassificationHead(nn.Sequential):
    def __init__(self, hidden: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )
