"""Choosing a hyperparameter from its candidates' val scores.

The best score wins; ties, frequent with 10 val examples per task, go to the smaller
candidate (a smaller lam stays nearer theta_0). A choice at either end of the grid is
flagged: the grid may be too narrow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    value: float
    scores: dict[float, float]   # candidate -> val score, in increasing candidate order
    at_edge: bool


def choose(scores: dict[float, float]) -> Choice:
    if not scores:
        raise ValueError("no candidates to choose from.")
    best = max(scores.values())
    value = min(c for c, s in scores.items() if math.isclose(s, best, rel_tol=0, abs_tol=1e-12))
    grid = sorted(scores)
    return Choice(value, {c: scores[c] for c in grid},
                  len(grid) > 1 and value in (grid[0], grid[-1]))
