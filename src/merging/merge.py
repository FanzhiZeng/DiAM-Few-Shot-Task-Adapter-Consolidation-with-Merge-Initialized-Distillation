"""Merging: Drop -> Rescale -> Elect -> Merge on task vectors (docs/method.md 2).

    theta_m = theta_0 + lam * delta_m

Drop draws each expert's mask from its own named stream ``rng(seed, "drop", task)``, so
the mask does not depend on the other experts. A prior (``src/merging/prior.py``) moves the
drop probabilities between Drop and the masks. Rescale is ``1 / (1 - p)`` for every method:
it is 1 wherever ``p = 0``, as for TA and the entries TIES keeps.

With ``base: raw`` (appendix A) theta_0 is taken as 0, so the adapters themselves are
merged: ``theta_m = lam * delta_m`` of the raw weights. Only the entries where theta_0 is
non-zero differ from the task-vector merge (protocol.md 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from src.common.params import ParamSet, check_same_keys, sub
from src.common.rng import rng
from src.merging.drop import Drop, rows
from src.merging.prior import Prior


@dataclass(frozen=True)
class Merge:
    drop: Drop | None
    elect: Literal["none", "mass"]
    aggregate: Literal["sum", "disjoint_mean"]   # over the entries Elect selects
    lam: float                    # what merge() uses
    lam_grid: tuple[float, ...]   # the candidates lam is selected from on val
    base: Literal["raw"] | None = None   # None: task vectors (protocol.md 2)
    prior: Prior | None = None   # None: no prior (method.md 2.4)

    def __post_init__(self) -> None:
        grid = list(self.lam_grid)
        if any(x <= 0 for x in grid) or grid != sorted(set(grid)):
            raise ValueError(f"lam_grid must be positive and increasing, got {grid}.")
        if self.prior is not None and self.drop is None:
            raise ValueError("a prior adjusts drop probabilities; this merge drops nothing.")


def merge(theta0: ParamSet, experts: dict[str, ParamSet], spec: Merge, seed: int) -> ParamSet:
    """The merged adapter ``theta_0 + lam * delta_m`` of ``experts`` (task -> adapter)."""
    origin = theta0 if spec.base is None else {n: torch.zeros_like(v) for n, v in theta0.items()}
    tvs = {t: sub(experts[t], origin) for t in sorted(experts)}
    if spec.drop is None:
        kept = tvs
    else:
        probs = {t: spec.drop.probs(tv) for t, tv in tvs.items()}
        if spec.prior is not None:
            probs = _checked(spec.prior(tvs, probs), probs)
        kept = {t: drop_and_rescale(tvs[t], probs[t], seed, t) for t in tvs}
    return {n: origin[n] + spec.lam * _combine(torch.stack([kept[t][n] for t in kept]), spec)
            for n in sorted(origin)}


def drop_and_rescale(tv: ParamSet, probs: ParamSet, seed: int, task: str) -> ParamSet:
    """``(1 - m) * delta / (1 - p)`` with ``m ~ Bernoulli(p)`` (method.md eq. 2)."""
    g = rng(seed, "drop", task)
    out = {}
    for n in sorted(tv):
        p = probs[n]
        keep = torch.rand(p.shape, generator=g, dtype=p.dtype) >= p
        out[n] = torch.where(keep, tv[n] / (1 - p), 0.0)
    return out


def _combine(values: torch.Tensor, spec: Merge) -> torch.Tensor:
    """Elect and Merge at every position of one tensor; ``values`` is (experts, ...)."""
    selected = values != 0
    if spec.elect == "mass":
        sign = torch.where(values.sum(dim=0) >= 0, 1.0, -1.0)   # sgn(0) = +1
        selected &= torch.sign(values) == sign
    total = torch.where(selected, values, 0.0).sum(dim=0)
    if spec.aggregate == "sum":
        return total
    count = selected.sum(dim=0)
    return torch.where(count > 0, total / count.clamp_min(1), 0.0)


def _checked(new: dict[str, ParamSet], base: dict[str, ParamSet]) -> dict[str, ParamSet]:
    """Refuse a prior's output unless it is a probability that keeps every row's sum."""
    if new.keys() != base.keys():
        raise ValueError(f"the prior returned tasks {sorted(new)}, not {sorted(base)}.")
    for t in base:
        check_same_keys(new[t], base[t], f"prior output and drop probabilities of {t}")
        for n, p in new[t].items():
            if p.min() < 0 or p.max() > 1:
                raise ValueError(f"the prior gave {t}/{n} probabilities outside [0, 1].")
            if not torch.allclose(rows(p).sum(dim=1), rows(base[t][n]).sum(dim=1),
                                  rtol=1e-5, atol=1e-5):
                raise ValueError(f"the prior changed a row's expected drop count at {t}/{n}.")
    return new
