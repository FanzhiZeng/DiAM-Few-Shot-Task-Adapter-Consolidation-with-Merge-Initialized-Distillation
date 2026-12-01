"""Drop probability functions (docs/method.md 2.3, docs/notations.md 4.2).

Each maps one expert's task vector to a drop probability per entry, ``p^t_k``. Rows are
dim 0 of a tensor (one output unit each); a 1-D tensor is one row. A new drop function is
a new dataclass here, joined to the ``Drop`` union.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor

from src.common.params import ParamSet


def rows(t: Tensor) -> Tensor:
    """``t`` as (rows, row length), a view."""
    return t.reshape(t.shape[0], -1) if t.dim() > 1 else t.reshape(1, -1)


@dataclass(frozen=True)
class Uniform:
    """DARE: every entry dropped with probability ``p``."""

    KIND: ClassVar[str] = "uniform"
    p: float

    def __post_init__(self) -> None:
        if not 0 <= self.p < 1:
            raise ValueError(f"uniform drop needs 0 <= p < 1, got {self.p}.")

    def probs(self, tv: ParamSet) -> ParamSet:
        return {n: torch.full_like(t, self.p) for n, t in tv.items()}


@dataclass(frozen=True)
class TopK:
    """TIES: keep the largest-magnitude ``density`` share of the whole task vector, drop
    the rest. Threshold and ties as in the TIES reference ``kthvalue``."""

    KIND: ClassVar[str] = "topk"
    density: float

    def __post_init__(self) -> None:
        if not 0 < self.density < 1:
            raise ValueError(f"topk drop needs 0 < density < 1, got {self.density}.")

    def probs(self, tv: ParamSet) -> ParamSet:
        flat = torch.cat([t.abs().flatten() for t in tv.values()])
        d = flat.numel()
        threshold = flat.kthvalue(d - int(d * self.density)).values
        return {n: (t.abs() < threshold).to(t.dtype) for n, t in tv.items()}


@dataclass(frozen=True)
class _Modulated:
    """``p - epsilon * (nu - row mean of nu)``: every row's mean is ``p``, its span at most
    ``epsilon``. Subclasses give the magnitude score ``nu`` in [0, 1] per row."""

    p: float
    epsilon: float

    def __post_init__(self) -> None:
        if not (0 <= self.epsilon <= self.p and self.p + self.epsilon < 1):
            raise ValueError(f"{self.KIND} drop needs 0 <= epsilon <= p and p + epsilon < 1, "
                             f"got p={self.p}, epsilon={self.epsilon}.")

    def probs(self, tv: ParamSet) -> ParamSet:
        out = {}
        for n, t in tv.items():
            nu = self.score(rows(t).abs())
            out[n] = (self.p - self.epsilon * (nu - nu.mean(dim=1, keepdim=True))).reshape(t.shape)
        return out


@dataclass(frozen=True)
class Rank(_Modulated):
    """DELLA: ``nu = 1 - r / (|R| - 1)``, ``r = 0`` for the largest; equal magnitudes are
    ranked by position. A one-entry row is not modulated."""

    KIND: ClassVar[str] = "rank"

    @staticmethod
    def score(a: Tensor) -> Tensor:
        n = a.shape[1]
        if n == 1:
            return torch.zeros_like(a)
        order = a.argsort(dim=1, descending=True, stable=True)
        rank = torch.empty_like(order).scatter_(1, order, torch.arange(n).expand_as(order))
        return 1 - rank.to(a.dtype) / (n - 1)


@dataclass(frozen=True)
class Value(_Modulated):
    """MDRE: ``nu`` is the magnitude min-max normalised within its row. A row whose
    magnitudes are all equal (a one-entry row included) is not modulated."""

    KIND: ClassVar[str] = "value"

    @staticmethod
    def score(a: Tensor) -> Tensor:
        low = a.min(dim=1, keepdim=True).values
        span = a.max(dim=1, keepdim=True).values - low
        flat = span == 0
        return torch.where(flat, 0.0, (a - low) / torch.where(flat, 1.0, span))


Drop = Uniform | TopK | Rank | Value
