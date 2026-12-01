"""The conflict prior (docs/method.md 2.4, docs/notations.md 4.3): drop an expert's entry
more where it collides with another's.

For experts t != t' at entry k, with a = |delta| and q(0) = 1 - p(0) the prior-free keep
rate::

    c^{tt'}_k = 1[delta^t_k delta^{t'}_k < 0] * 4 a^t_k a^{t'}_k / ((a^t_k + a^{t'}_k)^2 + ETA)
    I^t_k     = 1/(T-1) * sum_{t' != t} c^{tt'}_k q^{t'}_k(0)
    p^t_k     = Proj_R( p^t_k(0) + beta * (I^t_k - mean_R I^t) )

``c`` is 1 for two opposite entries of equal size and falls towards 0 as one dominates; ``I``
is how much of that an entry meets among what the other experts keep. The shift is centred
within every row R of every expert (``drop.rows``), so each row keeps its expected drop
count. ``Proj_R`` (:func:`project_rows`) leaves a row whose entries all lie in [0, P_MAX] as
it is, and otherwise moves it to the nearest such row (Euclidean) with the same sum. The
prior is static: from the undropped task vectors and p(0). Computed in float64, returned in
the dtype of p(0). At ``beta = 0`` it returns p(0) itself; MDRE
runs it there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor

from src.common.params import ParamSet
from src.merging.drop import rows

#: Guards the division only: two entries of opposite sign are both non-zero.
ETA = 1e-30
#: The largest drop probability the projection gives.
P_MAX = 1.0 - 1e-6


def pairwise_conflict(stacked: Tensor) -> Tensor:
    """``c^{tt'}`` for every ordered pair of the T stacked experts, (T, T, ...) in float64;
    0 on the diagonal and wherever the two signs do not oppose."""
    d = stacked.double()
    a = d.abs()
    a_t, a_u = a.unsqueeze(1), a.unsqueeze(0)
    c = 4.0 * a_t * a_u / ((a_t + a_u) ** 2 + ETA)
    return torch.where(d.unsqueeze(1) * d.unsqueeze(0) < 0, c, 0.0)


def interference(stacked: Tensor, keep: Tensor) -> Tensor:
    """``I^t`` for each of the T stacked experts, (T, ...) in float64; ``keep`` is their
    q(0), stacked the same way. A single expert meets no one: 0."""
    n = stacked.shape[0]
    if n < 2:
        return torch.zeros(stacked.shape, dtype=torch.float64)
    return (pairwise_conflict(stacked) * keep.double().unsqueeze(0)).sum(dim=1) / (n - 1)


def centre_rows(x: Tensor) -> Tensor:
    """``x`` minus its row mean."""
    r = rows(x)
    return (r - r.mean(dim=1, keepdim=True)).reshape(x.shape)


def project_rows(y: Tensor, budget: Tensor, high: float = P_MAX, iterations: int = 100) -> Tensor:
    """Per row of ``y``, the nearest point with every entry in [0, high] and the row sum
    ``budget``: ``clip(y + mu, 0, high)``, ``mu`` found by bisection. A row already in
    [0, high] is returned as it is; the caller's shift is centred, so its sum is the budget
    already."""
    r = rows(y).clone()
    outside = ((r < 0.0) | (r > high)).any(dim=1)
    if outside.any():
        x, target = r[outside], budget.reshape(-1)[outside]
        lo = -x.max(dim=1).values           # every entry at or below 0: sum 0
        hi = high - x.min(dim=1).values     # every entry at or above high: sum n * high
        for _ in range(iterations):
            mid = (lo + hi) / 2
            below = (x + mid.unsqueeze(1)).clamp(0.0, high).sum(dim=1) < target
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        r[outside] = (x + ((lo + hi) / 2).unsqueeze(1)).clamp(0.0, high)
    return r.reshape(y.shape)


@dataclass(frozen=True)
class Conflict:
    """The conflict prior at strength ``beta``; ``beta > 0`` drops more where the experts
    collide, 0 leaves p(0) as it is."""

    KIND: ClassVar[str] = "conflict"
    beta: float

    def __call__(self, tvs: dict[str, ParamSet], probs: dict[str, ParamSet]) -> dict[str, ParamSet]:
        if self.beta == 0.0:
            return probs
        out: dict[str, ParamSet] = {t: {} for t in tvs}
        for n in next(iter(tvs.values())):
            base = torch.stack([probs[t][n] for t in tvs]).double()
            meets = interference(torch.stack([tvs[t][n] for t in tvs]), 1.0 - base)
            for i, t in enumerate(tvs):
                shifted = base[i] + self.beta * centre_rows(meets[i])
                out[t][n] = project_rows(shifted, rows(base[i]).sum(dim=1)).to(probs[t][n].dtype)
        return out


Prior = Conflict
